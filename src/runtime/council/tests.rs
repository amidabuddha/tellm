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
compare|propose)
    test "$3" = -
    cat > question
    for option in "$@"; do
        if [ "${copy:-}" = yes ]; then
            cp "$option" source
            echo "$option" > path
            copy=no
        fi
        if [ "$option" = --file ]; then copy=yes; fi
    done
    if [ "$2" = propose ]; then
        if [ -e quota ]; then
            echo '{"ok":false,"error":"claude: quota or rate limit exceeded SECRET"}'
            exit 1
        fi
        if [ -e edits ]; then
            echo '{"ok":true,"id":"p1111111111111111","by":"claude","status":"ready","notes":"SECRET","files":[{}],"diff":"SECRET"}'
            exit
        fi
        echo '{"ok":true,"id":"p1111111111111111","by":"claude","status":"unchanged","notes":"NO CHANGES\nReview only","files":[],"diff":""}'
        exit
    fi
    echo 'session: 1234567890abcdef' >&2
    if [ -e stalled ]; then
        trap 'echo stopped > stopped; exit 1' TERM
        touch started
        while [ ! -e go ]; do sleep 0.05; done
    fi
    if [ -e late ]; then
        echo '{"ok":false,"id":"1234567890abcdef","status":"incomplete","participants":[{"name":"codex","state":"failed","error":"quota or rate limit exceeded SECRET"},{"name":"claude","state":"saved"}]}'
        exit 1
    fi
    echo '{"ok":true,"id":"1234567890abcdef","status":"complete","answers_dir":"/do/not/open"}' ;;
show)
    cat show ;;
discuss)
    cp discussion show
    echo '{"ok":true,"id":"1234567890abcdef","discussion":"complete"}' ;;
resume)
    echo '{"ok":true,"id":"1234567890abcdef","status":"complete"}' ;;
synthesize)
    if [ -e quota ]; then
        echo '{"ok":false,"id":"1234567890abcdef","by":"claude","error":"claude: quota or rate limit exceeded SECRET"}'
        exit 1
    fi
    echo '{"ok":true,"id":"1234567890abcdef","by":"claude","text":"A synthesis"}' ;;
reveal)
    echo '{"ok":true,"id":"1234567890abcdef","participants":[{"label":"A","participant":"agy","served_model":"unverified"},{"label":"B","participant":"codex"},{"label":"C","participant":"claude"}]}' ;;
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
        self.answers(count);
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
        button.button_press = Some("callback".to_string());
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
        assert!(handle(&question, &self.handles).await);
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
        sent_texts(&self.telegram).join("\n")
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
async fn direct_uses_all_three_and_keeps_stdin_and_blind_results_separate() {
    let f = Fixture::new().await;
    let q = "--file /private/secret\n$(exit 1) Оценка";
    f.ask(&format!("/council@tellm_bot {q}")).await;
    assert_eq!(f.read("question"), q);
    assert_eq!(
        f.read("calls"),
        "--json doctor\n--json compare - --claims --participants codex,claude,agy\n--json show 1234567890abcdef\n"
    );
    assert!(f.sent().contains("Text C"));
    assert!(!f.sent().contains("SECRET"));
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
    f.tap(0).await;
    assert!(f.sent().contains("Text X"));
    assert_eq!(f.sent().matches("Text A").count(), 1);
    f.tap(1).await;
    assert!(f.sent().contains("A synthesis"));
    assert!(!f.read("calls").contains("reveal"));
    f.ask("/council show").await;
    f.tap(3).await;
    assert!(f.sent().contains("A · Gemini (model unverified)"));
}

#[tokio::test]
async fn a_discussion_after_a_reveal_can_have_its_reviewers_revealed_too() {
    let f = Fixture::new().await;
    let reveal_offered = || {
        let requests = f.telegram.requests();
        let panel = requests
            .iter()
            .rfind(|r| r.path.ends_with("/sendMessage"))
            .unwrap();
        panel.json_body()["reply_markup"]
            .to_string()
            .contains("Reveal authors")
    };
    f.ask("/council hi").await;
    assert!(reveal_offered());
    f.tap(4).await;
    assert!(!reveal_offered());
    for file in ["show", "discussion"] {
        let mut view: Value = serde_json::from_str(&f.read(file)).unwrap();
        view["status"] = json!("revealed");
        f.write(file, view);
    }
    f.ask("/council show").await;
    assert!(!reveal_offered());
    f.tap(0).await;
    assert!(f.sent().contains("Text X"));
    assert!(reveal_offered());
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
    f.ask("/council brief assess our options").await;
    assert!(f.panel().contains("Neutral question?"));
    assert_eq!(f.read("calls"), "--json doctor\n");
    f.tap(0).await;
    assert_eq!(f.read("question"), "Neutral question?");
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
        f.answers(expected.split(',').count());
        f.send(f.review(model)).await;
        assert!(
            f.read("calls")
                .contains(&format!("--participants {expected} --file "))
        );
        assert_eq!(f.read("source"), "Earlier answer");
        assert!(!std::path::Path::new(f.read("path").trim()).exists());
        assert!(f.sent().contains("Answer B"));
    }
}

#[tokio::test]
async fn reduced_panel_requires_a_fresh_one_shot_approval_and_never_uses_an_old_choice() {
    let f = Fixture::new().await;
    f.ready(&["codex"]);
    f.ask("/council question").await;
    assert_eq!(f.read("calls"), "--json doctor\n");
    assert!(f.panel().contains("Codex unavailable"));
    assert!(!f.panel().contains("SECRET"));
    let old = f.panel_id();
    f.ready(&["agy"]);
    f.tap(0).await;
    assert!(f.panel().contains("Availability changed"));
    assert!(!f.read("calls").contains("compare"));
    let mut other_topic = f.press(f.panel_id(), 0);
    other_topic.is_topic_message = true;
    other_topic.message_thread_id = Some(2);
    f.send(other_topic).await;
    f.send(f.press(old, 0)).await;
    assert!(!f.read("calls").contains("compare"));
    let approved = f.panel_id();
    f.tap(0).await;
    f.send(f.press(approved, 0)).await;
    assert_eq!(f.read("calls").matches("compare").count(), 1);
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
    assert!(f.sent().contains("Single review by Claude"));
    assert!(!f.read("calls").contains("apply"));
    assert_eq!(f.read("source"), "Earlier answer");
}

#[tokio::test]
async fn late_quota_failure_preserves_successes_and_only_resumes_on_request() {
    let f = Fixture::new().await;
    f.write("late", json!(true));
    f.ask("/council hi").await;
    assert!(f.panel().contains("quota or rate limit"));
    assert!(!f.panel().contains("SECRET"));
    assert!(!f.read("calls").contains("resume"));
    assert!(!f.sent().contains("Text A"));
    f.tap(0).await;
    assert_eq!(f.read("calls").matches("compare").count(), 1);
    assert_eq!(f.read("calls").matches("resume").count(), 1);
    assert!(f.sent().contains("Text A"));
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
async fn pause_and_recheck_never_start_a_round_without_an_approval() {
    let f = Fixture::new().await;
    f.ask("/council status").await;
    f.tap(0).await;
    assert!(f.panel().contains("Codex · paused"));
    f.ask("/council how?").await;
    assert!(f.panel().contains("Claude, Gemini"));
    f.handles.council.state().limited.clear();
    f.tap(1).await;
    assert!(f.panel().contains("Codex, Claude, Gemini"));
    assert!(!f.read("calls").contains("compare"));
    f.tap(2).await;
    assert!(!f.read("calls").contains("compare"));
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
    assert_eq!(f.read("calls"), "--json doctor\n--json doctor\n");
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
async fn a_failed_single_review_or_synthesis_says_why_and_rests_a_member_out_of_quota() {
    let f = Fixture::new().await;
    f.write("quota", json!(true));
    f.ask("/council hi").await;
    f.tap(2).await;
    assert!(
        f.panel()
            .contains("Synthesis unavailable (quota or rate limit)")
    );
    let limited = || {
        f.handles
            .council
            .state()
            .limited
            .contains_key(&Member::Claude)
    };
    assert!(limited());
    f.handles.council.state().limited.clear();
    f.ready(&["agy"]);
    f.send(f.review("alpha")).await;
    f.tap(0).await;
    assert!(
        f.panel()
            .contains("Claude couldn’t finish the review (quota or rate limit)")
    );
    assert!(limited());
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
    f.answers(2);
    f.ask("/council review").await;
    assert_eq!(f.read("source"), "Actual full answer");
    assert!(f.read("calls").contains("claude,agy --file"));
    f.ask("/new").await;
    assert!(f.handles.council.state().latest.is_empty());
    let mut reply = group_message(99, "Select this part only");
    reply.message_id = id;
    let mut command = group_message(7, "/council critique the logic");
    command.reply_to_message = Some(Box::new(reply));
    f.send(command.clone()).await;
    f.send(command).await;
    assert_eq!(f.read("calls").matches("claude,agy --file").count(), 2);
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
    assert!(f.sent().contains("Text C"));
    f.command("/model local").await;
    f.tap(0).await;
    assert!(f.sent().contains("Text X"));
    f.ask("/council show").await;
    assert_eq!(f.sent().matches("Text C").count(), 2);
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
    f.ask("/council show").await;
    assert!(f.sent().contains("No such Council session"));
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
    f.ask("/council brief assess our options").await;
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
    assert_eq!(f.read("source"), "What are our options?");
    assert!(f.read("calls").contains("codex,claude,agy --file"));
    f.ask("/council review these unrelated ideas").await;
    assert_eq!(f.read("question"), "review these unrelated ideas");
    assert_eq!(f.read("calls").matches("--file").count(), 1);
}

#[tokio::test]
async fn bare_menu_spends_nothing_and_a_review_stays_bound_to_the_answer_shown() {
    let f = Fixture::new().await;
    f.review("alpha");
    f.ask("/council").await;
    assert_eq!(f.read("calls"), "");
    assert!(f.panel().contains("/council brief"));
    let menu = f.telegram.requests().pop().unwrap().json_body();
    assert!(menu["reply_markup"].to_string().contains("Earlier answer"));
    f.handles.council.track(
        GROUP,
        &group_message(7, "later"),
        Some(0),
        "beta",
        "New answer",
    )(19);
    f.answers(2);
    f.tap(0).await;
    assert_eq!(f.read("source"), "Earlier answer");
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
    f.answers(2);
    f.ask("/council review").await;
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
    assert_eq!(f.read("calls").matches("compare").count(), 1);
    assert!(f.sent().contains("4 MiB"));
}
