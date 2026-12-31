//! Exercise the real child process boundary and Telegram delivery against
//! a synthetic CLI. No subscription sign-ins, files or live calls required.
use super::*;
use crate::runtime::tests::{
    GROUP, group_handles, group_message, model_answer, scripted_handles, sent_texts,
};
use crate::runtime::{handle_allowed_message, sync_menus};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::sync::atomic::AtomicBool;
use tellm_config::{Access, WireFormat};
use tellm_test_support::{MockHttpServer, MockResponse};

const CLI: &str = r#"#!/bin/sh
set -eu
cd "$(dirname "$0")"
test "$1" = --json
echo "$*" >> calls
case "$2" in
doctor)
    cat doctor
    if grep -q 'false' doctor; then exit 1; fi ;;
propose|run)
    if [ "$3" = - ]; then
        cat > question
    else
        test "$2" = run && test "$3" = --from && test "$4" = 1234567890abcdef || exit 10
    fi
    for option in "$@"; do
        if [ "${copy:-}" = yes ]; then
            cp "$option" source
            echo "$option" > path
            copy=no
        fi
        if [ "$option" = --file ]; then copy=yes; fi
    done
    case " $* " in
        *" --dry-run "*)
            test "$2" = run && test "$3" = - || exit 11
            test "$4" = --flow && test "$5" = deep && test "$6" = --by || exit 11
            mv question preview
            printf '{"ok":true,"flow":"deep","dry_run":true,"by":"%s","calls":%s,"upper_bound":true}\n' "$7" "$(cat estimate)"
            exit ;;
    esac
    if [ "$2" = propose ]; then
        if [ -e quota ]; then
            echo '{"ok":false,"error":"claude: quota or rate limit exceeded SECRET"}'
            exit 1
        fi
        if [ -e edits ]; then
            echo '{"ok":true,"id":"p1111111111111111","by":"claude","status":"ready","notes":"SECRET","files":[{}],"diff":"SECRET"}'
            exit
        fi
        cat single
        exit
    fi
    if [ -e preflight ]; then
        echo '{"ok":false,"error":"preflight failed: SECRET"}'
        exit 1
    fi
    echo 'session: 1234567890abcdef' >&2
    if [ -e stalled ]; then
        trap 'echo stopped > stopped; exit 1' TERM
        touch started
        while [ ! -e go ]; do sleep 0.05; done
    fi
    cp workflow show
    if [ -e failed ]; then cat failed; exit 1; fi
    cat show ;;
show)
    cat show ;;
*) exit 12 ;;
esac
"#;

struct Fixture {
    dir: tempfile::TempDir,
    handles: RuntimeHandles,
    telegram: MockHttpServer,
    provider: MockHttpServer,
}

impl Fixture {
    async fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("mock-council");
        fs::write(&binary, CLI).unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();
        let mut next = 99;
        let telegram = MockHttpServer::start_with(move |_| {
            next += 1;
            MockResponse::json(200, json!({"ok":true,"result":{"message_id":next}}))
        });
        let provider = MockHttpServer::start(vec![]);
        let mut handles = group_handles(&telegram, &provider, true).await;
        handles.council = Arc::new(Bridge {
            settings: Some(Settings {
                binary,
                chat_ids: vec![GROUP],
                owner_user_id: 7,
            }),
            ..Default::default()
        });
        let f = Self {
            dir,
            handles,
            telegram,
            provider,
        };
        f.ready(&[]);
        f.write(
            "single",
            json!({"ok":true,"id":"p1111111111111111","by":"claude",
            "status":"unchanged","notes":"NO CHANGES\nReview only","files":[],"diff":""}),
        );
        f
    }

    fn ready(&self, offline: &[&str]) {
        let mut participants = json!({});
        for (seat, name) in [
            ("codex", "alpha"),
            ("claude", "beta"),
            ("agy", "gamma-deep"),
        ] {
            let ok = !offline.contains(&seat);
            participants[seat] = json!({"ok":ok,"model":name,"effort":"deep","isolation_verified":ok,
                "problems":if ok {vec![]} else {vec!["not authenticated SECRET"]}});
        }
        let count = 3 - offline.len();
        self.write(
            "doctor",
            json!({"ok":offline.is_empty(),"participants":participants}),
        );
        self.workflow(count);
    }

    fn answers(&self, count: usize) {
        let rows = |labels: &str| {
            labels
                .chars()
                .take(count)
                .map(|c| json!({"label":c.to_string(),"text":format!("Text {c}")}))
                .collect::<Vec<_>>()
        };
        let mut show = json!({"ok":true,"id":"1234567890abcdef","status":"complete","answers":rows("ABC"),
            "discussion":{"status":"none"},"ignored":"SECRET"});
        self.write("show", show.clone());
        show["discussion"] = json!({"status":"complete","replies":rows("XYZ")});
        self.write("discussion", show);
    }

    fn write(&self, file: &str, value: Value) {
        fs::write(self.dir.path().join(file), value.to_string()).unwrap();
    }

    fn read(&self, file: &str) -> String {
        fs::read_to_string(self.dir.path().join(file)).unwrap_or_default()
    }

    fn json(&self, file: &str) -> Value {
        serde_json::from_str(&self.read(file)).unwrap()
    }

    fn buttons(&self) -> Vec<String> {
        let requests = self.telegram.requests();
        let panel = requests
            .iter()
            .rfind(|r| r.path.ends_with("/sendMessage"))
            .unwrap();
        panel.json_body()["reply_markup"]["inline_keyboard"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r[0]["text"].as_str().unwrap().to_string())
            .collect()
    }

    async fn select(&self, prefix: &str) {
        let buttons = self.buttons();
        let index = buttons
            .iter()
            .position(|b| b.starts_with(prefix))
            .unwrap_or_else(|| panic!("no {prefix} in {buttons:?}"));
        self.tap(index).await;
    }

    async fn wait(&self) {
        tokio::time::timeout(Duration::from_secs(8), async {
            loop {
                if self
                    .handles
                    .council
                    .state()
                    .job
                    .as_ref()
                    .is_none_or(|job| job.task.is_finished())
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("council job stuck");
        let job = self.handles.council.state().job.take();
        if let Some(job) = job {
            job.task.await.unwrap();
        }
    }

    async fn send(&self, message: IncomingMessage) {
        handle_allowed_message(GROUP, message, &self.handles, &AtomicBool::new(false))
            .await
            .unwrap();
        self.wait().await;
    }

    async fn ask(&self, text: &str) {
        let mut message = group_message(7, text);
        message.message_id = 1000 + self.telegram.requests().len() as i64;
        self.send(message).await;
    }

    fn panel_id(&self) -> i64 {
        self.handles
            .council
            .state()
            .panels
            .back()
            .expect("expected panel")
            .message_id
    }

    fn panel(&self) -> String {
        self.telegram
            .requests()
            .into_iter()
            .rev()
            .find(|r| r.path.ends_with("/sendMessage"))
            .expect("no panel")
            .json_body()["text"]
            .as_str()
            .unwrap()
            .into()
    }

    fn press(&self, id: i64, index: usize) -> IncomingMessage {
        let mut button = group_message(7, &format!("/council choice {index}"));
        button.message_id = id;
        button.button_press = Some(format!("callback-{id}-{index}"));
        button
    }

    async fn tap(&self, index: usize) {
        self.send(self.press(self.panel_id(), index)).await;
    }

    /// Starts a round whose members don't answer until the file `go` exists.
    async fn start_stalled(&self) {
        self.write("stalled", json!(true));
        let _ = fs::remove_file(self.dir.path().join("started"));
        let mut question = group_message(7, "/council decide");
        question.message_id = 500 + self.telegram.requests().len() as i64;
        self.send(question).await;
        let approval = self.press(self.panel_id(), 1);
        assert!(handle(&approval, &self.handles).await);
        tokio::time::timeout(Duration::from_secs(3), async {
            while !self.dir.path().join("started").exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the round did not start");
    }

    /// Sends a command without waiting for Council.
    async fn command(&self, text: &str) {
        let message = group_message(7, text);
        handle_allowed_message(GROUP, message, &self.handles, &AtomicBool::new(false))
            .await
            .unwrap();
    }

    fn sent(&self) -> String {
        let mut sent = sent_texts(&self.telegram);
        sent.extend(
            self.telegram
                .requests()
                .iter()
                .filter(|r| r.path.ends_with("/sendMessage"))
                .map(|r| r.json_body()["text"].as_str().unwrap().to_owned()),
        );
        sent.join("\n")
    }

    fn documents(&self) -> Vec<String> {
        self.telegram
            .requests()
            .into_iter()
            .filter(|r| r.path.ends_with("/sendDocument"))
            .map(|r| String::from_utf8(r.body).unwrap())
            .collect()
    }

    fn starts(&self) -> usize {
        self.read("calls")
            .lines()
            .filter(|l| l.contains(" run - ") && !l.contains("--dry-run"))
            .count()
    }

    fn review(&self, model: &str) -> IncomingMessage {
        let mut request = group_message(7, "/council");
        self.handles
            .council
            .track(GROUP, &request, Some(0), model, "Earlier answer")(17);
        let mut reply = group_message(99, "Earlier answer\n\nCost $1 · this chat $2");
        reply.message_id = 17;
        request.reply_to_message = Some(Box::new(reply));
        request
    }
}

#[tokio::test]
async fn only_the_command_from_the_designated_owner_in_a_designated_private_room() {
    let f = Fixture::new().await;
    let h = &f.handles;
    for text in [
        "Ask the council this",
        "ask the council",
        "/council@other_bot hi",
        "/councils",
    ] {
        assert!(!handle(&group_message(7, text), h).await);
    }
    h.config.lock().await.telegram.owner_user_ids.push(8);
    assert!(!handle(&group_message(8, "/council hi"), h).await);
    let mut anonymous = group_message(7, "/council hi");
    anonymous.sender_chat = Some(anonymous.chat.clone());
    assert!(!handle(&anonymous, h).await);
    let mut stale = group_message(7, "/council hi");
    stale.date = 1;
    f.send(stale).await;
    sync_menus(GROUP, h).await;
    let menus: Vec<_> = f
        .telegram
        .requests()
        .into_iter()
        .filter(|r| r.path.ends_with("/setMyCommands"))
        .map(|r| r.json_body())
        .filter(|v| v.to_string().contains("council"))
        .collect();
    assert_eq!(menus.len(), 1);
    assert_eq!(menus[0]["scope"]["user_id"], 7);
    h.config
        .lock()
        .await
        .telegram
        .set_access(GROUP, Access::Shared);
    assert!(!handle(&group_message(7, "/council hi"), h).await);
    assert_eq!(f.read("calls"), "");
    assert!(f.provider.requests().is_empty());
}

#[tokio::test]
async fn direct_uses_all_three_and_returns_only_one_conclusion_after_approval() {
    let f = Fixture::new().await;
    let q = "--file /private/secret\n$(exit 1) Оценка";
    f.ask(&format!("/council@tellm_bot {q}")).await;
    let preview = f.read("preview");
    assert!(preview.starts_with(q));
    assert!(preview.contains("500 words"));
    assert!(preview.contains("conclusion"));
    assert!(preview.contains("BEFORE the ASSIGNMENT block"));
    assert!(preview.contains("--- DETAILS ---"));
    assert!(!preview.lines().any(|line| line.trim() == "--- DETAILS ---"));
    assert_eq!(f.read("question"), "");
    assert_eq!(f.buttons(), ["Codex", "Claude", "Gemini", "Cancel"]);
    assert!(f.panel().contains("up to 13 calls"));
    assert_eq!(f.starts(), 0);
    let old = f.panel_id();
    f.select("Claude").await;
    assert_eq!(f.read("question"), f.read("preview"));
    assert_eq!(
        f.read("calls"),
        "--json doctor\n--json run - --flow deep --by codex --dry-run --participants codex,claude,agy\n--json doctor\n--json run - --flow deep --by claude --dry-run --participants codex,claude,agy\n--json run - --flow deep --by claude --participants codex,claude,agy\n"
    );
    assert!(f.panel().starts_with("A synthesis"));
    assert!(f.panel().contains("Unresolved objections · 1"));
    assert!(f.panel().contains("2 missing reviewer positions"));
    assert_eq!(
        f.buttons(),
        [
            "Full synthesis · txt",
            "Individual answers · txt",
            "Full debate · txt"
        ]
    );
    assert_eq!(
        f.telegram
            .requests()
            .iter()
            .filter(|r| r.path.ends_with("/sendMessage"))
            .count(),
        2
    );
    assert!(sent_texts(&f.telegram).is_empty());
    assert!(f.documents().is_empty());
    for hidden in [
        "Text A",
        "Text X",
        "Defense from C",
        "Follow-up from Y",
        "SECRET",
        "Choose what to accept",
        "DETAILS",
        "Extended evidence",
    ] {
        assert!(!f.sent().contains(hidden));
    }
    assert!(f.provider.requests().is_empty());
    assert!(
        f.handles
            .rooms
            .lock()
            .await
            .get(GROUP)
            .unwrap()
            .history
            .is_empty()
    );
    f.send(f.press(old, 1)).await;
    assert_eq!(f.starts(), 1);
}

#[tokio::test]
async fn download_buttons_use_only_blind_saved_text_and_do_not_replay() {
    let f = Fixture::new().await;
    f.ask("/council Answer this").await;
    f.select("Claude").await;
    let id = f.panel_id();
    let mut other = f.press(id, 1);
    other.is_topic_message = true;
    other.message_thread_id = Some(2);
    f.send(other).await;
    assert!(f.documents().is_empty());
    f.select("Full synthesis").await;
    f.send(f.press(id, 0)).await;
    f.select("Individual answers").await;
    f.select("Full debate").await;
    let docs = f.documents();
    assert_eq!(docs.len(), 3);
    assert!(docs[0].contains("council-synthesis.txt"));
    assert!(docs[0].contains("A synthesis") && docs[0].contains("Extended evidence"));
    assert!(!docs[0].contains("Text A"));
    assert!(docs[1].contains("council-answers.txt"));
    assert!(docs[1].contains("Answer A") && docs[1].contains("Text C"));
    assert!(!docs[1].contains("Text X"));
    assert!(docs[2].contains("council-debate.txt"));
    for part in [
        "Answer B",
        "Reviewer X",
        "Defense from C",
        "Reassessment Y",
        "Follow-up from Y",
    ] {
        assert!(docs[2].contains(part));
    }
    assert!(!docs.join("").contains("SECRET"));
    assert_eq!(f.read("calls").matches("--json show").count(), 3);
    assert_eq!(f.starts(), 1);
    assert_eq!(f.sent().matches("A synthesis").count(), 1);
    f.command("/new").await;
    f.send(f.press(id, 2)).await;
    assert_eq!(f.documents().len(), 3);
}

#[tokio::test]
async fn a_draft_uses_the_room_once_and_only_the_approved_brief_goes_to_all_three() {
    let mut f = Fixture::new().await;
    let (script, sent) =
        scripted_handles(&f.telegram, vec![model_answer("Neutral question?", 12, 5)]);
    f.handles.dispatch = script.dispatch;
    {
        let mut rooms = f.handles.rooms.lock().await;
        let room = rooms.get_or_default(GROUP);
        room.append_turn(
            WireFormat::Compat,
            vec![json!({"role":"user","content":"earlier context"})],
        );
        room.memory = Some("private facts".into());
        room.settings.web_search = true;
        room.settings.image_generation = true;
    }
    f.ask("/council").await;
    f.select("Draft from chat").await;
    assert!(f.panel().contains("Neutral question?"));
    assert_eq!(f.starts(), 0);
    assert_eq!(f.read("question"), "");
    f.select("Claude").await;
    assert!(f.read("question").starts_with("Neutral question?"));
    assert!(!f.read("question").contains("earlier context"));
    assert_eq!(f.starts(), 1);
    assert!(f.read("calls").contains("codex,claude,agy"));
    let room = f.handles.rooms.lock().await.get(GROUP).unwrap().clone();
    assert_eq!(room.history.len(), 1);
    assert_eq!(room.cost.replies, 1);
    let sent = sent.lock().unwrap();
    assert_eq!(sent.len(), 1);
    let req = &sent[0].1;
    assert_eq!(req.history.len(), 1);
    assert!(!req.web_search && !req.research && !req.image_generation && req.one_off);
    assert!(!req.system.as_deref().unwrap().contains("private facts"));
}

#[tokio::test]
async fn reviews_exclude_the_actual_author_even_when_the_room_has_changed() {
    for (model, expected) in [
        ("alpha", "claude,agy"),
        ("gamma", "codex,claude"),
        ("beta", "codex,agy"),
        ("beta-other", "codex,claude,agy"),
    ] {
        let f = Fixture::new().await;
        f.workflow(expected.split(',').count());
        let mut view = f.json("workflow");
        view["syntheses"][0]["by"] = json!(expected.split(',').next().unwrap());
        f.write("workflow", view);
        f.send(f.review(model)).await;
        assert_eq!(f.starts(), 0);
        f.tap(0).await;
        assert_eq!(f.starts(), 1);
        assert!(
            f.read("calls")
                .contains(&format!("--participants {expected} --file "))
        );
        assert_eq!(f.read("source"), "Earlier answer");
        assert!(!std::path::Path::new(f.read("path").trim()).exists());
        assert!(!f.sent().contains("Answer B"));
        assert!(f.panel().contains("A synthesis"));
    }
}

#[tokio::test]
async fn reduced_panel_requires_a_fresh_one_shot_approval_and_never_uses_an_old_choice() {
    let f = Fixture::new().await;
    f.ready(&["codex"]);
    f.ask("/council question").await;
    assert_eq!(f.starts(), 0);
    assert!(f.panel().contains("Codex unavailable"));
    assert!(!f.panel().contains("SECRET"));
    let old = f.panel_id();
    f.ready(&["agy"]);
    f.tap(0).await;
    assert!(
        f.panel()
            .contains("Availability or the call estimate changed")
    );
    assert_eq!(f.starts(), 0);
    let mut other_topic = f.press(f.panel_id(), 0);
    other_topic.is_topic_message = true;
    other_topic.message_thread_id = Some(2);
    f.send(other_topic).await;
    f.send(f.press(old, 0)).await;
    assert_eq!(f.starts(), 0);
    let approved = f.panel_id();
    f.tap(0).await;
    f.send(f.press(approved, 0)).await;
    assert_eq!(f.starts(), 1);
    assert!(f.read("calls").contains("codex,claude\n"));
}

#[tokio::test]
async fn one_remaining_reviewer_only_writes_notes_on_a_temporary_copy_after_consent() {
    let f = Fixture::new().await;
    f.ready(&["agy"]);
    f.send(f.review("alpha")).await;
    assert!(f.panel().contains("Only Claude"));
    assert!(!f.read("calls").contains("propose"));
    f.tap(0).await;
    assert!(f.read("calls").contains("propose - --by claude --file"));
    assert_eq!(f.panel(), "Review only\n\nSingle review by Claude");
    assert!(sent_texts(&f.telegram).is_empty());
    let delivery = f.telegram.requests().pop().unwrap().json_body();
    assert!(delivery.get("parse_mode").is_none());
    assert!(delivery.get("reply_markup").is_none());
    assert!(!f.read("calls").contains("apply"));
    assert_eq!(f.read("source"), "Earlier answer");
}

#[tokio::test]
async fn unknown_author_and_expired_or_forged_approvals_do_not_spend_quota() {
    let f = Fixture::new().await;
    let mut request = group_message(7, "/council review");
    request.reply_to_message = Some(Box::new(group_message(99, "older opinion")));
    f.send(request).await;
    assert!(f.panel().contains("Who wrote it"));
    let id = f.panel_id();
    f.ask("/council choice 0").await;
    f.ask("/council show 4444444444444444").await;
    f.handles.reset_all_histories().await;
    f.send(f.press(id, 0)).await;
    assert!(f.read("calls").is_empty());
}

#[tokio::test]
async fn retired_menu_commands_spend_nothing_and_cannot_share_a_session_id_or_task() {
    let f = Fixture::new().await;
    for args in [
        "full",
        "status",
        "review",
        "show",
        "show 4444444444444444",
        "brief my private task",
    ] {
        f.ask(&format!("/council {args}")).await;
    }
    assert!(f.read("calls").is_empty());
    assert!(f.provider.requests().is_empty());
    assert!(f.sent().contains("/council QUESTION"));
    assert!(!f.sent().contains("private task"));
    assert!(!f.sent().contains("4444444444444444"));
}

#[tokio::test]
async fn brief_questions_can_be_previewed_verbatim_and_replies_keep_the_focus() {
    let f = Fixture::new().await;
    f.ask("/council brief comparison of A and B").await;
    assert!(f.panel().contains("Nothing has been sent"));
    assert_eq!(f.buttons(), ["Preview question as written", "Cancel"]);
    assert!(f.read("calls").is_empty());
    f.select("Preview question").await;
    assert_eq!(f.starts(), 0);
    assert!(
        f.read("preview")
            .starts_with("brief comparison of A and B\n")
    );
    f.select("Cancel").await;
    let mut reply = f.review("alpha");
    reply.text = Some("/council brief summary".into());
    f.send(reply).await;
    assert!(f.read("preview").contains("\nbrief summary\n"));
    assert_eq!(f.read("source"), "Earlier answer");
    assert_eq!(f.buttons(), ["Claude", "Gemini", "Cancel"]);
    assert_eq!(f.starts(), 0);
    assert!(f.provider.requests().is_empty());
}

#[tokio::test]
async fn brief_focus_only_goes_to_the_room_model_on_an_explicit_draft_choice() {
    let mut f = Fixture::new().await;
    let (script, sent) =
        scripted_handles(&f.telegram, vec![model_answer("Neutral question?", 12, 5)]);
    f.handles.dispatch = script.dispatch;
    f.handles
        .rooms
        .lock()
        .await
        .get_or_default(GROUP)
        .append_turn(
            WireFormat::Compat,
            vec![json!({"role":"user","content":"earlier context"})],
        );
    f.ask("/council brief  my private task").await;
    assert!(sent.lock().unwrap().is_empty());
    assert!(f.read("calls").is_empty());
    f.select("Draft from chat").await;
    assert!(matches!(sent.lock().unwrap()[0].1.input.as_slice(),
        [tellm_core::ContentPart::Text { text }] if text == "my private task"));
    assert!(f.panel().contains("Neutral question?"));
    assert!(!f.read("preview").contains("private task"));
    assert!(!f.sent().contains("private task"));
    assert_eq!(f.starts(), 0);
}

#[tokio::test]
async fn a_question_with_only_one_ready_member_waits_and_never_uses_the_review_fallback() {
    let f = Fixture::new().await;
    f.ready(&["agy", "claude"]);
    f.ask("/council What should we do?").await;
    assert!(f.panel().contains("Too few"));
    f.ready(&["agy"]);
    f.tap(0).await;
    assert!(f.panel().contains("Codex, Claude"));
    assert_eq!(f.starts(), 0);
    f.tap(0).await;
    assert!(f.read("calls").contains("--participants codex,claude\n"));
}

#[tokio::test]
async fn single_review_rejects_proposed_edits_even_on_success() {
    let f = Fixture::new().await;
    f.ready(&["agy"]);
    f.write("edits", json!(true));
    f.send(f.review("alpha")).await;
    f.tap(0).await;
    assert!(f.sent().contains("No changes were applied"));
    assert!(!f.sent().contains("SECRET"));
    assert!(!f.read("calls").contains("apply"));
}

#[tokio::test]
async fn a_failed_single_review_says_why_and_rests_a_member_out_of_quota() {
    let f = Fixture::new().await;
    f.write("quota", json!(true));
    f.ready(&["agy"]);
    f.send(f.review("alpha")).await;
    f.tap(0).await;
    assert!(
        f.panel()
            .contains("Claude couldn’t finish the review (quota or rate limit)")
    );
    assert!(
        f.handles
            .council
            .state()
            .limited
            .contains_key(&Member::Claude)
    );
    f.tap(0).await;
    assert!(f.panel().contains("Too few"));
    assert_eq!(f.read("calls").matches("propose").count(), 1);
    assert!(!f.sent().contains("SECRET") && !f.panel().contains("SECRET"));
}

#[tokio::test]
async fn real_delivery_records_the_author_and_does_not_repeat_a_redelivered_request() {
    let mut f = Fixture::new().await;
    f.handles
        .config
        .lock()
        .await
        .models
        .get_mut("local")
        .unwrap()
        .model_name = "alpha".into();
    let (script, sent) = scripted_handles(
        &f.telegram,
        vec![model_answer("Actual full answer", 42, 30)],
    );
    f.handles.dispatch = script.dispatch;
    f.ask("Ordinary message mentioning Ask the council").await;
    assert_eq!(f.read("calls"), "");
    assert_eq!(sent.lock().unwrap().len(), 1);
    let id = f.handles.council.state().authors.back().unwrap().1;
    f.workflow(2);
    f.ask("/council").await;
    f.select("Review “").await;
    f.tap(0).await;
    assert_eq!(f.read("source"), "Actual full answer");
    assert!(f.read("calls").contains("claude,agy --file"));
    f.ask("/new").await;
    assert!(f.handles.council.state().latest.is_empty());
    let mut reply = group_message(99, "Select this part only");
    reply.message_id = id;
    let mut command = group_message(7, "/council critique the logic");
    command.reply_to_message = Some(Box::new(reply));
    f.send(command.clone()).await;
    f.select("Claude").await;
    f.send(command).await;
    assert_eq!(f.starts(), 2);
    assert_eq!(f.read("source"), "Select this part only");
    assert!(f.sent().contains("already handled"));
}

#[tokio::test]
async fn a_running_round_leaves_the_room_free_and_is_stopped_on_reset() {
    let f = Fixture::new().await;
    f.start_stalled().await;
    let mut next = group_message(7, "/council another");
    next.message_id = 2;
    assert!(handle(&next, &f.handles).await);
    assert!(f.sent().contains(BUSY));
    f.command("/id").await;
    assert!(f.sent().contains(&GROUP.to_string()));
    f.handles.reset_all_histories().await;
    f.wait().await;
    assert_eq!(f.read("stopped").trim(), "stopped");
    assert!(!f.read("calls").contains("show"));
    assert!(f.handles.council.state().sessions.is_empty());
}

#[tokio::test]
async fn a_round_outlives_another_model_role_or_mode_and_its_session_stays_open() {
    let f = Fixture::new().await;
    {
        let mut config = f.handles.config.lock().await;
        let model = config.models["local"].clone();
        config.models.insert("other".into(), model);
    }
    f.start_stalled().await;
    for command in ["/model other", "/role be brief", "/mode message"] {
        f.command(command).await;
    }
    f.write("go", json!(true));
    f.wait().await;
    assert_eq!(f.read("stopped"), "");
    assert!(f.panel().contains("A synthesis"));
    f.command("/model local").await;
    f.ask("/council").await;
    f.select("Last Council result").await;
    assert_eq!(f.sent().matches("A synthesis").count(), 2);
    assert_eq!(f.starts(), 1);
    assert!(!f.sent().contains("Text C"));
}

#[tokio::test]
async fn a_new_chat_says_that_it_stopped_a_running_round() {
    let f = Fixture::new().await;
    f.command("/new").await;
    assert!(!f.sent().contains(STOPPED));
    f.start_stalled().await;
    f.command("/new").await;
    f.wait().await;
    assert_eq!(f.read("stopped").trim(), "stopped");
    assert_eq!(f.sent().matches(STOPPED).count(), 1);
    f.ask("/council").await;
    assert!(f.handles.council.state().sessions.is_empty());
}

#[tokio::test]
async fn a_draft_of_a_chat_that_was_reset_meanwhile_is_dropped_with_a_word() {
    let mut f = Fixture::new().await;
    let rooms = f.handles.rooms.clone();
    f.handles.dispatch = Arc::new(move |_, _, _| {
        let rooms = rooms.clone();
        Box::pin(async move {
            rooms.lock().await.get_or_default(GROUP).reset_history();
            model_answer("Question about the old chat?", 12, 5)
        })
    });
    f.handles
        .rooms
        .lock()
        .await
        .get_or_default(GROUP)
        .append_turn(
            WireFormat::Compat,
            vec![json!({"role":"user","content":"old chat"})],
        );
    f.ask("/council").await;
    f.select("Draft from chat").await;
    assert!(f.sent().contains("the draft was dropped"));
    assert!(!f.sent().contains("Question about the old chat?"));
    assert_eq!(f.read("calls"), "");
    assert_eq!(
        f.handles
            .rooms
            .lock()
            .await
            .get(GROUP)
            .unwrap()
            .cost
            .replies,
        0
    );
}

#[tokio::test]
async fn a_reply_to_a_user_question_uses_all_seats_and_no_old_answer() {
    let f = Fixture::new().await;
    let mut question = group_message(7, "/council");
    question.reply_to_message = Some(Box::new(group_message(7, "What are our options?")));
    f.send(question).await;
    f.select("Claude").await;
    assert_eq!(f.read("source"), "What are our options?");
    assert!(f.read("calls").contains("codex,claude,agy --file"));
    f.ask("/council review these unrelated ideas").await;
    f.select("Claude").await;
    assert!(
        f.read("question")
            .starts_with("review these unrelated ideas")
    );
    assert_eq!(f.read("calls").matches("--file").count(), 3);
}

#[tokio::test]
async fn bare_menu_spends_nothing_and_a_review_stays_bound_to_the_answer_shown() {
    let f = Fixture::new().await;
    let earlier = format!("{}Earlier answer", "\n ".repeat(20));
    f.handles.council.track(
        GROUP,
        &group_message(7, "question"),
        Some(0),
        "alpha",
        &earlier,
    )(17);
    f.ask("/council").await;
    assert_eq!(f.read("calls"), "");
    assert_eq!(f.buttons(), ["Review “Earlier answer”"]);
    let menu = f.telegram.requests().pop().unwrap().json_body();
    assert!(menu["reply_markup"].to_string().contains("Earlier answer"));
    f.handles.council.track(
        GROUP,
        &group_message(7, "later"),
        Some(0),
        "beta",
        "New answer",
    )(19);
    f.workflow(2);
    f.tap(0).await;
    f.select("Claude").await;
    assert_eq!(f.read("source"), earlier);
    assert!(f.read("calls").contains("claude,agy --file"));
}

#[tokio::test]
async fn a_review_takes_the_newest_answer_even_if_another_member_asked_for_it() {
    let f = Fixture::new().await;
    for (from, model, answer, id) in [(7, "alpha", "To the owner", 17), (8, "beta", "Newest", 19)] {
        let question = group_message(from, "question");
        f.handles
            .council
            .track(GROUP, &question, Some(0), model, answer)(id);
    }
    f.workflow(2);
    f.ask("/council").await;
    f.select("Review “").await;
    f.tap(0).await;
    assert_eq!(f.read("source"), "Newest");
    assert!(f.read("calls").contains("codex,agy --file"));
}

#[tokio::test]
async fn only_selected_text_files_can_be_sent_and_file_names_are_data() {
    let mut f = Fixture::new().await;
    f.telegram = MockHttpServer::start_with(|req| {
        if req.path.ends_with("/getFile") {
            return MockResponse::json(200, json!({"ok":true,"result":{"file_path":"file.txt"}}));
        }
        if req.path.ends_with("/file.txt") {
            return MockResponse::bytes(200, "text/plain", "Chosen text");
        }
        MockResponse::json(200, json!({"ok":true,"result":{"message_id":50}}))
    });
    f.handles.telegram = tellm_telegram::Telegram::with_base_urls(
        "mock",
        f.telegram.base_url(),
        f.telegram.base_url(),
    );
    let mut request = group_message(7, "/council evaluate this");
    let mut document = group_message(7, "caption");
    document.document = Some(tellm_telegram::Document {
        file_id: "abc".into(),
        file_name: Some("../../untrusted.txt".into()),
        mime_type: Some("text/plain".into()),
        file_size: Some(11),
    });
    request.reply_to_message = Some(Box::new(document));
    f.send(request.clone()).await;
    f.select("Claude").await;
    assert!(f.read("source").contains("Chosen text"));
    assert!(!f.read("calls").contains("untrusted"));
    assert!(!std::path::Path::new(f.read("path").trim()).exists());
    request.message_id = 2;
    request
        .reply_to_message
        .as_mut()
        .unwrap()
        .document
        .as_mut()
        .unwrap()
        .file_size = Some(5_000_000);
    f.send(request).await;
    assert_eq!(f.starts(), 1);
    assert!(f.sent().contains("4 MiB"));
}

// Mirror the public --json views, including the distinction between an
// incomplete stage, a skipped stage and a completed subset of reviewers.
fn next_step(action: &str, calls: usize, finish: Option<usize>) -> Value {
    let by = action == "synthesize";
    let args = if by { " --by NAME" } else { "" };
    json!({
        "action":action, "reason":format!("Reason for {action}."),
        "question":format!("Proceed with {action}? {calls} model calls."),
        "calls":calls, "calls_max":null, "needs":if by { vec!["by"] } else { vec![] },
        "command":format!("council {action} 1234567890abcdef{args}"),
        "finish":finish.map(|n| json!({"command":"council run --from 1234567890abcdef --flow deep --by NAME",
                                       "calls_max":n,"needs":["by"]})),
    })
}

impl Fixture {
    fn workflow(&self, n: usize) {
        self.answers(n);
        self.write("estimate", json!(4 * n + 1));
        let mut view = self.json("show");
        view["next_step"] = next_step("discuss", n, Some(3 * n + 1));
        view["defense"] = json!({"status":"none"});
        view["reassessment"] = json!({"status":"none"});
        self.write("show", view.clone());
        view["discussion"] = self.json("discussion")["discussion"].take();
        view["discussion"]["tally"] = json!([
            {"claim":"A1","dispute":1,"unsure":0}, {"claim":"B1","dispute":0,"unsure":1}
        ]);
        view["coverage"] = json!({"warnings":[{"kind":"self_reported_truncation",
            "message":"Reviewer X reported truncated input."}],"discussion":{"missing_positions":2}});
        view["next_step"] = next_step("defend", n, Some(n + 2));
        self.write("discussion", view.clone());
        let replies: Vec<_> = "ABC"
            .chars()
            .take(n)
            .map(|c| json!({"label":c,"text":format!("Defense from {c}")}))
            .collect();
        view["defense"] = json!({"status":"complete","replies":replies});
        view["next_step"] = next_step("reassess", 1, Some(2));
        self.write("defense", view.clone());
        view["reassessment"] = json!({"status":"complete",
            "replies":[{"label":"Y","text":"Follow-up from Y"}],
            "evolution":[{"reviewer":"Y","claim":"A1","unresolved":false},
                         {"reviewer":"Y","claim":"B1","unresolved":true}]});
        view["next_step"] = next_step("synthesize", 1, None);
        self.write("reassessment", view.clone());
        view["syntheses"] = json!([{"by":"claude","text":"A synthesis\r\n\r\n--- DETAILS ---\r\nExtended evidence","stage":"reassessment"}]);
        view["next_step"] = json!({"action":"decide","calls":0,"reason":"Choose what to accept. To draft a change: council propose SECRET",
                                  "command":null,"needs":[],"finish":null});
        self.write("synthesized", view.clone());
        view["flow"] = json!("deep");
        view["stages"] = json!([{"stage":"synthesize","calls":1,"status":"ran"}]);
        self.write("workflow", view);
    }
}

#[tokio::test]
async fn changed_estimate_or_lineup_requires_new_consent_and_cancel_spends_nothing() {
    let f = Fixture::new().await;
    f.ask("/council evaluate this").await;
    f.write("estimate", json!(14));
    f.select("Gemini").await;
    assert!(f.panel().contains("up to 14 calls"));
    assert!(f.panel().contains("changed"));
    assert_eq!(f.starts(), 0);
    f.ready(&["agy"]);
    f.select("Gemini").await;
    assert!(f.panel().contains("Gemini unavailable"));
    assert!(f.panel().contains("up to 9 calls"));
    assert!(!f.buttons().contains(&"Gemini".to_owned()));
    f.select("Cancel").await;
    assert_eq!(f.starts(), 0);
    assert!(f.read("question").is_empty());
}

#[tokio::test]
async fn the_author_never_writes_the_review_even_when_effort_changes() {
    let f = Fixture::new().await;
    f.workflow(2);
    let mut request = f.review("alpha");
    request.text = Some("/council check the arithmetic".into());
    f.send(request).await;
    assert!(f.panel().contains("Codex wrote the answer"));
    assert_eq!(f.buttons(), ["Claude", "Gemini", "Cancel"]);
    let mut doctor = f.json("doctor");
    doctor["participants"]["claude"]["effort"] = json!("low");
    f.write("doctor", doctor);
    f.select("Claude").await;
    assert_eq!(f.starts(), 0);
    assert!(f.panel().contains("changed"));
    f.select("Claude").await;
    assert_eq!(f.starts(), 1);
    assert!(
        f.read("calls")
            .contains("run - --flow deep --by claude --participants claude,agy --file")
    );
    assert!(f.read("question").contains("check the arithmetic"));
    assert_eq!(f.read("source"), "Earlier answer");
    assert!(!std::path::Path::new(f.read("path").trim()).exists());
    assert!(f.panel().starts_with("A synthesis"));
    assert!(f.provider.requests().is_empty());
}

#[tokio::test]
async fn failed_preflight_keeps_the_question_but_requires_another_approval() {
    let f = Fixture::new().await;
    f.write("preflight", json!(true));
    f.ask("/council full cost of this option?").await;
    f.select("Claude").await;
    assert!(f.panel().contains("No calls made"));
    assert!(!f.sent().contains("SECRET"));
    assert!(f.handles.council.state().sessions.is_empty());
    fs::remove_file(f.dir.path().join("preflight")).unwrap();
    f.select("Check again").await;
    assert_eq!(f.starts(), 1);
    assert!(f.read("preview").starts_with("full cost of this option?"));
    f.select("Claude").await;
    assert_eq!(f.starts(), 2);
    assert!(f.panel().starts_with("A synthesis"));
}

#[test]
fn rate_limits_match_whole_words_across_diagnostic_separators() {
    for diagnostic in [
        "rate limit",
        "Rate-Limit",
        "RATE_LIMIT",
        "rate_limit_exceeded",
        "rate-limited",
        "usage_limit",
    ] {
        assert_eq!(
            client::reason(diagnostic),
            Some(client::QUOTA),
            "{diagnostic}"
        );
    }
    assert_eq!(client::reason("generate_limit"), None);
    assert_eq!(client::reason("separate-limit"), None);
}

#[test]
fn stage_errors_do_not_confuse_author_or_quotation_with_sign_in_or_quota() {
    assert_eq!(client::reason("author response missing"), None);
    assert_eq!(client::reason("invalid quotation"), None);
    assert_eq!(client::reason("request timed out"), Some("timed out"));
    assert_eq!(client::reason("not authenticated"), Some("sign-in needed"));
}

#[tokio::test]
async fn mid_round_failures_report_only_current_public_diagnostics() {
    for (stage, before) in [
        ("discussion", "show"),
        ("defense", "discussion"),
        ("reassessment", "defense"),
    ] {
        let f = Fixture::new().await;
        let mut partial = f.json(before);
        partial[stage] = json!({"status":"incomplete"});
        partial["next_step"] = next_step("resume", 1, Some(4));
        // Stale answer diagnostics are unrelated to the interrupted round.
        partial["participants"] = json!([{"name":"codex","state":"failed","error":"quota SECRET"}]);
        f.write("workflow", partial);
        match stage {
            "discussion" => f.write(
                "failed",
                json!({
                    "ok":false, "stage":stage, "error":"quota exceeded SECRET"
                }),
            ),
            "defense" => fs::write(f.dir.path().join("failed"), "").unwrap(),
            _ => f.write(
                "failed",
                json!({
                    "ok":false, "stage":stage, "error":"quota SECRET",
                    "participants":[{"name":"agy","state":"failed","error":"quota SECRET"}]
                }),
            ),
        }
        f.ask("/council check").await;
        f.select("Claude").await;
        let panel = f.panel();
        assert!(panel.contains(&format!("stopped during {stage}")));
        assert_eq!(panel.contains("quota or rate limit"), stage == "discussion");
        assert!(!panel.contains("Codex") && !panel.contains("Gemini"));
        assert!(!f.sent().contains("SECRET"));
        assert!(f.handles.council.state().limited.is_empty());
        assert!(!f.read("calls").contains("run --from"));
    }
}

#[tokio::test]
async fn partial_reviews_hide_all_replies_and_finish_in_one_approved_continuation() {
    for (stage, before) in [("defense", "discussion"), ("reassessment", "defense")] {
        let f = Fixture::new().await;
        let mut partial = f.json(before);
        partial[stage] = json!({"status":"incomplete","replies":[{"text":"SECRET"}]});
        partial["next_step"] = next_step("resume", 1, Some(3));
        partial["syntheses"] = json!([{"stage":before,"by":"claude","text":"STALE"}]);
        f.write("workflow", partial);
        f.write(
            "failed",
            json!({"ok":false,"id":"1234567890abcdef","flow":"deep",
            "stage":stage,"error":"SECRET","hint":"SECRET"}),
        );
        f.ask("/council check this").await;
        f.select("Claude").await;
        assert!(f.panel().contains("stopped"));
        assert!(!f.read("calls").contains("run --from"));
        assert!(!f.sent().contains("Text X"));
        assert!(!f.sent().contains("SECRET") && !f.sent().contains("STALE"));
        f.select("Full debate").await;
        assert!(f.documents()[0].contains("Text X"));
        assert!(!f.documents()[0].contains("SECRET"));
        f.write("workflow", f.json("synthesized"));
        fs::remove_file(f.dir.path().join("failed")).unwrap();
        f.select("Finish review · up to 3 calls").await;
        assert_eq!(
            f.read("calls")
                .matches("run --from 1234567890abcdef --flow deep --by claude")
                .count(),
            1
        );
        assert!(f.panel().starts_with("A synthesis"));
        assert_eq!(f.starts(), 1);
        assert!(!f.sent().contains("Follow-up"));
    }
}

#[tokio::test]
async fn failed_final_synthesis_only_offers_the_one_remaining_call() {
    let f = Fixture::new().await;
    f.write("workflow", f.json("reassessment"));
    f.write(
        "failed",
        json!({"ok":false,"id":"1234567890abcdef","flow":"deep",
        "stage":"synthesize","error":"RATE_LIMIT_EXCEEDED SECRET","hint":"SECRET"}),
    );
    f.ask("/council decide").await;
    f.select("Claude").await;
    assert!(
        f.panel()
            .contains("Synthesis unavailable (quota or rate limit)")
    );
    assert!(
        f.handles
            .council
            .state()
            .limited
            .contains_key(&Member::Claude)
    );
    assert!(!f.sent().contains("SECRET"));
    assert!(!f.sent().contains("Follow-up from Y"));
    assert_eq!(
        f.buttons(),
        [
            "Finish with Codex · 1 call",
            "Finish with Claude · 1 call",
            "Finish with Gemini · 1 call",
            "Individual answers · txt",
            "Full debate · txt",
        ]
    );
    assert!(!f.read("calls").contains("run --from"));
    // An external run completed the session during approval. Read the
    // saved conclusion instead of making even the one approved call.
    f.write("show", f.json("synthesized"));
    f.select("Finish with Gemini").await;
    assert!(!f.read("calls").contains("run --from"));
    assert!(f.panel().starts_with("A synthesis"));
}

#[tokio::test]
async fn a_new_writer_can_finish_alone_and_remains_bound_to_the_saved_result() {
    let f = Fixture::new().await;
    f.workflow(2);
    f.write("workflow", f.json("reassessment"));
    f.write(
        "failed",
        json!({"ok":false,"id":"1234567890abcdef","flow":"deep",
            "stage":"synthesize","error":"quota SECRET"}),
    );
    f.send(f.review("alpha")).await;
    f.select("Claude").await;
    assert_eq!(
        f.buttons(),
        [
            "Finish with Claude · 1 call",
            "Finish with Gemini · 1 call",
            "Individual answers · txt",
            "Full debate · txt",
        ]
    );
    let mut doctor = f.json("doctor");
    doctor["ok"] = json!(false);
    doctor["participants"]["claude"]["ok"] = json!(false);
    doctor["participants"]["agy"]["effort"] = json!("changed");
    f.write("doctor", doctor.clone());
    f.select("Finish with Gemini").await;
    assert!(f.panel().contains("No calls made"));
    assert!(!f.read("calls").contains("run --from"));

    doctor["participants"]["agy"]["effort"] = json!("deep");
    f.write("doctor", doctor);
    fs::remove_file(f.dir.path().join("failed")).unwrap();
    let mut done = f.json("synthesized");
    done["syntheses"][0]["by"] = json!("agy");
    f.write("workflow", done);
    let id = f.panel_id();
    f.select("Finish with Gemini").await;
    assert!(f.panel().contains("Council · Gemini"));
    f.send(f.press(id, 1)).await;
    f.ask("/council").await;
    f.select("Last Council result").await;
    assert!(f.panel().contains("Council · Gemini"));
    f.select("Full synthesis").await;
    assert!(f.documents()[0].contains("Extended evidence"));
    assert_eq!(f.starts(), 1);
    assert_eq!(f.read("calls").matches("run --from").count(), 1);
    assert!(
        f.read("calls")
            .contains("run --from 1234567890abcdef --flow deep --by agy")
    );
    assert!(!f.sent().contains("SECRET"));
}

#[tokio::test]
async fn a_fixed_writer_supersedes_an_earlier_open_choice_without_spending() {
    let f = Fixture::new().await;
    let mut saved = f.json("reassessment");
    f.write("workflow", saved.clone());
    f.ask("/council test").await;
    f.select("Claude").await;
    saved["next_step"]["needs"] = json!([]);
    saved["next_step"]["command"] = json!("council synthesize 1234567890abcdef --by claude");
    f.write("show", saved.clone());
    f.select("Finish with Gemini").await;
    assert!(f.panel().contains("No calls made"));
    assert_eq!(f.buttons()[0], "Finish with Claude · 1 call");
    assert_eq!(
        f.buttons()
            .iter()
            .filter(|b| b.starts_with("Finish"))
            .count(),
        1
    );
    saved["next_step"]["command"] = json!("council synthesize 1234567890abcdef --by agy");
    f.write("show", saved);
    f.select("Finish with Claude").await;
    assert!(!f.buttons().iter().any(|b| b.starts_with("Finish")));
    assert!(!f.read("calls").contains("run --from"));
}

#[tokio::test]
async fn interrupted_run_recovers_early_id_and_rechecks_estimate_and_models() {
    let f = Fixture::new().await;
    let mut partial = json!({
        "ok":true,"id":"1234567890abcdef","status":"incomplete","stage":"answers",
        "participants":[{"name":"codex","state":"saved"},
                        {"name":"claude","state":"failed","error":"quota SECRET"},
                        {"name":"agy","state":"saved"}],
        "next_step":next_step("resume",1,Some(11))
    });
    f.write("workflow", partial.clone());
    fs::write(f.dir.path().join("failed"), "").unwrap();
    f.ask("/council check this").await;
    f.select("Claude").await;
    assert!(f.panel().contains("1234567890abcdef"));
    assert!(f.panel().contains("quota or rate limit"));
    assert!(!f.sent().contains("SECRET"));
    assert_eq!(f.buttons(), ["Finish review · up to 11 calls"]);
    partial["next_step"]["finish"]["calls_max"] = json!(10);
    f.write("show", partial);
    f.select("Finish review").await;
    assert!(f.panel().contains("estimate changed"));
    let mut doctor = f.json("doctor");
    doctor["participants"]["codex"]["model"] = json!("other");
    f.write("doctor", doctor);
    f.select("Finish review · up to 10 calls").await;
    assert!(f.panel().contains("original members"));
    assert!(!f.read("calls").contains("run --from"));
    assert_eq!(f.starts(), 1);
}

#[tokio::test]
async fn commands_in_a_view_cannot_switch_writer_session_or_operation() {
    let f = Fixture::new().await;
    f.workflow(2);
    let mut view = f.json("show");
    view["next_step"]["command"] = json!("council delete 1111111111111111 --yes SECRET");
    view["next_step"]["finish"] = json!({"calls_max":7,"needs":[],
        "command":"council run --from 1234567890abcdef --flow deep --by codex"});
    f.write("workflow", view);
    f.send(f.review("alpha")).await;
    f.select("Claude").await;
    assert_eq!(f.buttons(), ["Individual answers · txt"]);
    assert!(!f.panel().contains("SECRET"));
    for action in [
        "apply",
        "propose_again",
        "start_over",
        "unknown",
        "retry_truncated",
    ] {
        let mut view = f.json("discussion");
        view["next_step"] = next_step(action, 1, Some(3));
        f.write("show", view);
        f.ask("/council").await;
        f.select("Last Council result").await;
        assert!(!f.buttons().iter().any(|b| b.starts_with("Finish")));
    }
    for op in ["delete", "apply", "propose", "reveal", "run --from"] {
        assert!(!f.read("calls").contains(op));
    }
}

#[tokio::test]
async fn skipped_stages_use_the_chosen_writers_latest_synthesis_only() {
    let f = Fixture::new().await;
    let mut view = f.json("discussion");
    view["discussion"]["tally"] = json!([]);
    view["defense"]["status"] = json!("skipped");
    view["reassessment"]["status"] = json!("skipped");
    view["next_step"] = json!({"action":"decide"});
    view["syntheses"] = json!([
        {"by":"claude","stage":"answers","text":"STALE"},
        {"by":"codex","stage":"discussion","text":"OTHER"},
        {"by":"claude","stage":"discussion","text":"Кратък отговор."}
    ]);
    f.write("workflow", view);
    f.ask("/council test").await;
    f.select("Claude").await;
    assert!(f.panel().starts_with("Кратък отговор."));
    assert!(!f.sent().contains("STALE") && !f.sent().contains("OTHER"));
    assert!(!f.panel().contains("Unresolved"));
    let mut changed = f.json("show");
    changed["syntheses"].as_array_mut().unwrap().pop();
    f.write("show", changed);
    f.select("Full synthesis").await;
    assert!(f.documents().is_empty());
    assert!(f.sent().contains(round::BAD));
    assert_eq!(f.starts(), 1);
}

#[tokio::test]
async fn formatted_details_stay_in_the_download_even_when_the_conclusion_is_empty() {
    let f = Fixture::new().await;
    for (answer, marker) in [
        ("Кратък отговор.", "--- Details ---"),
        ("Кратък отговор.", "**--- DETAILS ---**"),
        ("Кратък отговор.", "## ---  details  ---"),
        ("Кратък отговор.", "  _`--- DETAILS ---`_  "),
        ("Кратък отговор.", "\"--- DETAILS ---\""),
        ("Кратък отговор.", "„--- DETAILS ---“"),
        ("Кратък отговор.", "“--- Details ---”"),
        ("  ", "--- DETAILS ---"),
    ] {
        let mut view = f.json("workflow");
        let synthesis = format!("{answer}\r\n{marker}\r\nPrivate detail");
        view["syntheses"][0]["text"] = json!(synthesis);
        view["coverage"]["discussion"]["missing_positions"] = json!(1);
        f.write("workflow", view);
        f.ask("/council test").await;
        f.select("Claude").await;
        let panel = f.panel();
        if answer.trim().is_empty() {
            assert!(panel.contains("No short conclusion"));
        } else {
            assert!(panel.starts_with("Кратък отговор.\n\nCouncil"));
        }
        assert!(panel.contains("1 missing reviewer position."));
        assert!(!panel.contains("Private detail"));
        f.select("Full synthesis").await;
        assert!(f.documents().last().unwrap().contains(&synthesis));
    }
}

#[tokio::test]
async fn details_must_be_a_standalone_marker_and_long_details_never_supply_the_excerpt_tail() {
    let f = Fixture::new().await;
    let mut view = f.json("workflow");
    let answer = "Discuss --- DETAILS --- inline.\n## Details\nFinal recommendation.";
    let synthesis = format!(
        "{answer}\n## --- Details ---\n{}\nHidden evidence.",
        "word ".repeat(600)
    );
    view["syntheses"][0]["text"] = json!(synthesis);
    f.write("workflow", view);
    f.ask("/council test").await;
    f.select("Claude").await;
    assert!(f.panel().starts_with(answer));
    assert!(!f.panel().contains("excerpt"));
    assert!(!f.panel().contains("Hidden evidence"));
}

#[tokio::test]
async fn large_reports_and_unstructured_syntheses_never_flood_the_chat() {
    let f = Fixture::new().await;
    let mut view = f.json("workflow");
    view["claims"] = json!([{"id":"A1","text":"x".repeat(16 * 1024 * 1024)}]);
    view["answers"][0]["text"] = json!("w".repeat(160_000));
    view["coverage"]["warnings"] = json!(vec![json!({"message":"🌐".repeat(3000)}); 10]);
    let synthesis = format!(
        "First conclusion.\n{}\nFinal recommendation.",
        "🌐 words ".repeat(6000)
    );
    view["syntheses"][0]["text"] = json!(synthesis);
    f.write("workflow", view);
    f.ask("/council test").await;
    f.select("Claude").await;
    let panel = f.panel();
    assert!(panel.starts_with("First conclusion."));
    assert!(panel.contains("excerpt") && panel.contains("Final recommendation."));
    assert!(panel.encode_utf16().count() < tellm_telegram::TEXT_CHUNK_SIZE);
    assert!(panel.split_whitespace().count() <= 500);
    assert!(sent_texts(&f.telegram).is_empty());
    assert!(f.documents().is_empty());
    f.select("Full synthesis").await;
    assert!(f.documents()[0].contains(&synthesis));
}

#[test]
fn compact_caps_both_words_and_utf16_even_without_spaces() {
    for text in ["a ".repeat(501), "🌐".repeat(1750), "д".repeat(3501)] {
        let (short, clipped) = view::compact(&text, "");
        assert!(clipped);
        assert!(short.encode_utf16().count() <= 3400);
        assert!(short.split_whitespace().count() <= 500);
    }
    assert_eq!(view::compact("Ясно.", ""), ("Ясно.".to_owned(), false));
}

#[tokio::test]
async fn single_review_also_keeps_oversize_notes_in_a_file() {
    let f = Fixture::new().await;
    f.ready(&["agy"]);
    let mut response = f.json("single");
    let notes = "Много дълъг отговор. ".repeat(400);
    response["notes"] = json!(format!("NO CHANGES\n{notes}"));
    f.write("single", response);
    f.send(f.review("alpha")).await;
    f.select("Request one review").await;
    assert!(f.panel().contains("excerpt"));
    assert!(f.panel().encode_utf16().count() < tellm_telegram::TEXT_CHUNK_SIZE);
    f.select("Full review · txt").await;
    assert!(f.documents()[0].contains(notes.trim()));
    assert_eq!(f.read("calls").matches("propose").count(), 1);
}

#[tokio::test]
async fn missing_defenses_cannot_authorize_synthesis() {
    let f = Fixture::new().await;
    let mut invalid = f.json("reassessment");
    invalid["defense"]["replies"].as_array_mut().unwrap().pop();
    f.write("workflow", invalid);
    f.ask("/council test").await;
    f.select("Claude").await;
    assert!(f.sent().contains(round::BAD));
    assert!(!f.read("calls").contains("run --from"));
    assert!(f.handles.council.state().panels.is_empty());
}

#[tokio::test]
async fn stale_or_invalid_reassessment_labels_cannot_unblind_or_continue_a_session() {
    let f = Fixture::new().await;
    f.workflow(2);
    let mut invalid = f.json("workflow");
    invalid["reassessment"]["replies"] = json!([{"label":"Z","text":"SECRET"}]);
    f.write("workflow", invalid);
    f.send(f.review("alpha")).await;
    f.select("Claude").await;
    assert!(f.sent().contains(round::BAD));
    assert!(!f.sent().contains("SECRET"));
    assert!(!f.read("calls").contains("reveal"));
    assert!(f.documents().is_empty());
}
