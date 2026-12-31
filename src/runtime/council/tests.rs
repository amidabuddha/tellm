//! Exercise the real child process boundary and Telegram delivery against a
//! synthetic CLI. No subscription sign-ins, files or live calls required.
//! What it prints comes from `contract`, samples that Council generates and
//! keeps equal to its real output.
use super::*;
use crate::runtime::tests::{
    GROUP, group_handles, group_message, model_answer, scripted_handles, sent_texts,
};
use crate::runtime::{handle_allowed_message, sync_menus};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use tellm_config::{Access, WireFormat};
use tellm_test_support::{MockHttpServer, MockResponse};

const ID: &str = "1234567890abcdef";

const CLI: &str = r#"#!/bin/sh
set -eu
cd "$(dirname "$0")"
test "$1" = --json
echo "$*" >> calls
case "$2" in
doctor)
    cat doctor
    if grep -q '"ok":false' doctor; then exit 1; fi ;;
run)
    if [ "$3" = - ]; then
        cat > question
    else
        test "$3" = --from && test "$4" = 1234567890abcdef || exit 10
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
            test "$3" = - || exit 11
            test "$4" = --flow && test "$5" = deep && test "$6" = --by || exit 11
            mv question preview
            sed "s/\"by\": \"claude\"/\"by\": \"$7\"/; s/\"calls\": 13/\"calls\": $(cat estimate)/" dry-run
            exit ;;
    esac
    if [ -e preflight ]; then
        echo '{"ok":false,"error":"preflight failed: SECRET"}'
        exit 1
    fi
    head -n "$(cat lines)" progress >&2
    echo 'warning: SECRET' >&2
    if [ -e stalled ]; then
        trap 'echo yes > stopped; cat cancelled; exit 1' TERM
        if [ -e deaf ]; then trap '' TERM; fi
        echo $$ > started
        while [ ! -e go ] && [ -e doctor ]; do sleep 0.02; done
    fi
    cat result
    if [ -e failed ]; then exit 1; fi ;;
show)
    cat show ;;
*) exit 12 ;;
esac
"#;

/// The chat as its members see it: every message in its latest form.
#[derive(Default)]
struct Chat {
    messages: Vec<Shown>,
    /// Refuse this method with this code, that many times.
    refuse: Option<(&'static str, u16, usize)>,
}

#[derive(Clone, Debug, Default)]
struct Shown {
    id: i64,
    text: String,
    /// Label and data of each button.
    buttons: Vec<Vec<(String, String)>>,
    reply_to: Option<i64>,
}

fn rows(body: &Value) -> Vec<Vec<(String, String)>> {
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let text = |v: &Value| v.as_str().unwrap().to_owned();
    list(&body["reply_markup"]["inline_keyboard"])
        .iter()
        .map(|row| {
            let row = list(row);
            row.iter()
                .map(|b| (text(&b["text"]), text(&b["callback_data"])))
                .collect()
        })
        .collect()
}

impl Chat {
    fn answer(&mut self, path: &str, body: impl Fn() -> Value) -> MockResponse {
        let method = path.rsplit('/').next().unwrap_or_default();
        if let Some((refused, code, times)) = &mut self.refuse
            && *refused == method
            && *times > 0
        {
            *times -= 1;
            let error =
                json!({"ok":false,"error_code":*code,"description":"message to edit not found"});
            return MockResponse::json(*code, error);
        }
        let id = 100 + self.messages.len() as i64;
        match method {
            "sendMessage" => {
                let body = body();
                assert!(body.get("parse_mode").is_none());
                self.messages.push(Shown {
                    id,
                    text: body["text"].as_str().unwrap().into(),
                    buttons: rows(&body),
                    reply_to: body["reply_parameters"]["message_id"].as_i64(),
                });
            }
            "editMessageText" | "editMessageReplyMarkup" => {
                let body = body();
                let shown = self
                    .messages
                    .iter_mut()
                    .find(|m| body["message_id"] == m.id)
                    .expect("an edit of a sent message");
                if let Some(text) = body["text"].as_str() {
                    shown.text = text.into();
                }
                shown.buttons = rows(&body);
            }
            _ => {}
        }
        MockResponse::json(200, json!({"ok":true,"result":{"message_id":id}}))
    }
}

struct Fixture {
    dir: tempfile::TempDir,
    handles: RuntimeHandles,
    telegram: MockHttpServer,
    provider: MockHttpServer,
    chat: Arc<Mutex<Chat>>,
    pressed: Mutex<usize>,
}

fn sample(name: &str) -> Value {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/runtime/council/contract");
    serde_json::from_str(&fs::read_to_string(dir.join(name)).unwrap()).unwrap()
}

/// The same review by two members instead of three.
fn pair(mut view: Value) -> Value {
    for part in ["answers", "discussion", "defense", "reassessment"] {
        let rows = match part {
            "answers" => &mut view[part],
            _ => &mut view[part]["replies"],
        };
        if let Some(rows) = rows.as_array_mut() {
            rows.retain(|row| row["label"] != "C" && row["label"] != "Z");
        }
    }
    view
}

impl Fixture {
    async fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("mock-council");
        fs::write(&binary, CLI).unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();
        fs::create_dir(dir.path().join("state")).unwrap();
        let chat = Arc::new(Mutex::new(Chat::default()));
        let shown = chat.clone();
        let telegram = MockHttpServer::start_with(move |r| {
            shown.lock().unwrap().answer(&r.path, || r.json_body())
        });
        let provider = MockHttpServer::start(vec![]);
        let handles = group_handles(&telegram, &provider, true).await;
        let mut f = Self {
            dir,
            handles,
            telegram,
            provider,
            chat,
            pressed: Mutex::default(),
        };
        f.handles.council = f.bridge();
        for name in ["dry-run", "progress"] {
            let from = format!(
                "{}/src/runtime/council/contract",
                env!("CARGO_MANIFEST_DIR")
            );
            let extension = if name == "progress" { "txt" } else { "json" };
            fs::copy(format!("{from}/{name}.{extension}"), f.path(name)).unwrap();
        }
        f.write("lines", json!(100));
        let mut cancelled = sample("run-discussion.json");
        cancelled["error"] = json!("cancelled");
        f.write("cancelled", cancelled);
        f.ready(&[]);
        f.ends("complete");
        // Who wrote the conclusion in the samples.
        f.handles.council.state().saved.writer = Some(Member::Claude);
        f
    }

    /// Council's side of tellm as the next start finds it.
    fn bridge(&self) -> Arc<Bridge> {
        let dir = self.path("state");
        Arc::new(Bridge {
            settings: Some(Settings {
                binary: self.path("mock-council"),
                chat_ids: vec![GROUP, 7],
                owner_user_id: 7,
            }),
            state: Mutex::new(State {
                saved: saved::Saved::load(&dir),
                ..State::default()
            }),
            dir,
            ..Bridge::default()
        })
    }

    async fn stop_tellm(&mut self) {
        self.handles.council.shutdown().await;
        self.handles.council = self.bridge();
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
                "problems":if ok {vec![]} else {vec!["not authenticated SECRET"]},
                "quota":{"reached":false,"windows":[
                    {"minutes":300,"left_percent":80,"resets_unix":saved::now() + 3600},
                    {"minutes":10080,"left_percent":44,"resets_unix":saved::now() + 3 * 86_400}]}});
        }
        self.write(
            "doctor",
            json!({"ok":offline.is_empty(),"format":1,"participants":participants}),
        );
        self.write("estimate", json!(4 * (3 - offline.len()) + 1));
    }

    /// The provider reports that a limit is reached until then.
    fn limit(&self, seat: &str, resets: Option<u64>) {
        self.change("doctor", |d| {
            d["participants"][seat]["quota"] = json!({"reached":true,"windows":[
                {"minutes":300,"left_percent":0,"resets_unix":resets},
                {"minutes":10080,"left_percent":70,"resets_unix":saved::now() + 9 * 86_400}]});
        });
    }

    /// A review that ran into a limit, which resets in an hour.
    async fn limited() -> Self {
        let f = Self::new().await;
        f.ends("defense");
        f.start_stalled().await;
        f.limit("claude", Some(saved::now() + 3600));
        f.mark("go", true);
        f.done().await;
        f.mark("stalled", false);
        resume(&f.handles);
        f
    }

    fn waits(&self) -> Option<saved::Later> {
        self.handles.council.state().saved.waits(ID).cloned()
    }

    /// Lets the time come that a review waits for.
    fn due(&self) {
        self.handles.council.change(|state| {
            let mut later = state.saved.waits(ID).cloned().unwrap();
            (later.at, later.check) = (saved::now(), 0);
            state.saved.wait(ID, Some(later));
        });
    }

    /// How the next run ends: `complete`, or failing in the named stage.
    fn ends(&self, stage: &str) {
        self.write("result", sample(&format!("run-{stage}.json")));
        self.write("show", sample(&format!("show-{stage}.json")));
        self.mark("failed", stage != "complete");
    }

    fn change(&self, file: &str, change: impl FnOnce(&mut Value)) {
        let mut value = serde_json::from_str(&self.read(file)).unwrap();
        change(&mut value);
        self.write(file, value);
    }

    fn mark(&self, file: &str, set: bool) {
        if set {
            self.write(file, json!(true));
        } else {
            let _ = fs::remove_file(self.path(file));
        }
    }

    fn path(&self, file: &str) -> PathBuf {
        self.dir.path().join(file)
    }

    fn write(&self, file: &str, value: Value) {
        fs::write(self.path(file), value.to_string()).unwrap();
    }

    fn read(&self, file: &str) -> String {
        fs::read_to_string(self.path(file)).unwrap_or_default()
    }

    async fn until(&self, what: &str, done: impl Fn() -> bool) {
        tokio::time::timeout(Duration::from_secs(8), async {
            while !done() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{what}, but the chat shows {:#?}", self.messages()));
    }

    /// Waits until no short request is being worked on.
    async fn idle(&self) {
        let state = || self.handles.council.state();
        self.until("a request got stuck", || {
            state().job.as_ref().is_none_or(|j| j.task.is_finished())
        })
        .await;
    }

    /// Waits until the review is over and everything about it was said.
    async fn done(&self) {
        self.idle().await;
        let state = || self.handles.council.state();
        self.until("the review did not end", || {
            state().saved.run.is_none() && state().follower.as_ref().is_none_or(|f| f.is_finished())
        })
        .await;
    }

    async fn send(&self, message: IncomingMessage) {
        handle_allowed_message(GROUP, message, &self.handles, &AtomicBool::new(false))
            .await
            .unwrap();
        self.idle().await;
    }

    async fn ask(&self, text: &str) {
        let mut message = group_message(7, text);
        message.message_id = 1000 + self.telegram.requests().len() as i64;
        self.send(message).await;
    }

    fn messages(&self) -> Vec<Shown> {
        self.chat.lock().unwrap().messages.clone()
    }

    fn last(&self) -> Shown {
        self.messages().pop().expect("no message")
    }

    /// The text of the newest message.
    fn text(&self) -> String {
        self.last().text
    }

    fn labels(&self) -> Vec<Vec<String>> {
        let label = |row: Vec<(String, String)>| row.into_iter().map(|(label, _)| label).collect();
        self.last().buttons.into_iter().map(label).collect()
    }

    /// The newest button with a label that starts like this.
    fn press(&self, label: &str) -> IncomingMessage {
        let messages = self.messages();
        let found = messages.iter().rev().find_map(|m| {
            let mut buttons = m.buttons.iter().flatten();
            let (_, data) = buttons.find(|(l, _)| l.starts_with(label))?;
            Some((m.id, data.clone()))
        });
        let (id, data) = found.unwrap_or_else(|| panic!("no {label} in {messages:#?}"));
        assert!(data.len() <= 64, "{data}");
        let mut press = group_message(7, &data);
        press.message_id = id;
        let mut pressed = self.pressed.lock().unwrap();
        *pressed += 1;
        press.button_press = Some(format!("press-{pressed}"));
        press
    }

    async fn tap(&self, label: &str) {
        self.send(self.press(label)).await;
    }

    /// Asks for a review and lets it end.
    async fn review(&self, text: &str) {
        self.ask(text).await;
        self.tap("Start review").await;
        self.done().await;
    }

    /// Starts a review whose replies don't come until the file `go` exists.
    async fn start_stalled(&self) {
        self.mark("stalled", true);
        self.write("lines", json!(12));
        self.ask("/council decide").await;
        self.tap("Start review").await;
        self.until("the review did not start", || {
            self.path("started").exists() && self.text().contains("Step 3 of 5")
        })
        .await;
    }

    /// All text the chat ever got, also what was edited later.
    fn sent(&self) -> String {
        let mut sent = sent_texts(&self.telegram);
        for r in self.telegram.requests() {
            if ["/sendMessage", "/editMessageText"]
                .iter()
                .any(|m| r.path.ends_with(m))
            {
                sent.push(r.json_body()["text"].as_str().unwrap().to_owned());
            }
        }
        sent.join("\n")
    }

    fn notices(&self) -> Vec<String> {
        let requests = self.telegram.requests();
        let answers = requests
            .iter()
            .filter(|r| r.path.ends_with("/answerCallbackQuery"));
        answers
            .filter_map(|r| r.json_body()["text"].as_str().map(str::to_owned))
            .collect()
    }

    fn documents(&self) -> Vec<String> {
        self.telegram
            .requests()
            .into_iter()
            .filter(|r| r.path.ends_with("/sendDocument"))
            .map(|r| String::from_utf8(r.body).unwrap())
            .collect()
    }

    /// The runs that ask models.
    fn runs(&self) -> Vec<String> {
        self.read("calls")
            .lines()
            .filter(|l| l.contains(" run ") && !l.contains("--dry-run"))
            .map(str::to_owned)
            .collect()
    }

    fn answered(&self, from: i64, model: &str, answer: &str, id: i64) {
        let question = group_message(from, "question");
        self.handles
            .council
            .track(GROUP, &question, Some(0), model, answer)(id);
    }

    /// A request to review an answer of this model.
    fn reviewing(&self, model: &str) -> IncomingMessage {
        self.answered(7, model, "Earlier answer", 17);
        let mut request = group_message(7, "/council");
        request.message_id = 1000 + self.telegram.requests().len() as i64;
        let mut reply = group_message(99, "Earlier answer\n\nCost $1 · this chat $2");
        reply.message_id = 17;
        request.reply_to_message = Some(Box::new(reply));
        request
    }
}

#[test]
fn the_samples_are_the_ones_council_generates() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let theirs = root.join("../council/tests/contract");
    if !theirs.exists() {
        return;
    }
    let ours = root.join("src/runtime/council/contract");
    let names = |dir: &Path| {
        let files = fs::read_dir(dir).unwrap();
        let mut names: Vec<_> = files.map(|f| f.unwrap().file_name()).collect();
        names.sort();
        names
    };
    assert_eq!(names(&ours), names(&theirs));
    for name in names(&ours) {
        let read = |dir: &Path| fs::read_to_string(dir.join(&name)).unwrap();
        assert!(read(&ours) == read(&theirs), "copy {name:?} from Council");
    }
}

#[test]
fn buttons_carry_their_whole_meaning_within_telegrams_limit() {
    for data in [
        format!("open {ID}"),
        format!("file synthesis claude {ID}"),
        format!("continue claude 13 {ID}"),
        format!("later claude 13 1767200000 {ID}"),
        format!("call-off {ID}"),
        "stop 1767200000".into(),
        "stop-now 1767200000".into(),
        "keep-running 1767200000".into(),
    ] {
        let action = Action::parse(&data).expect("a button");
        let full = action.data().unwrap();
        assert_eq!(full, format!("/council {data}"));
        assert!(full.len() <= 64);
    }
    for forged in [
        "open ../../etc",
        "open",
        "file prompts claude 1234567890abcdef",
        "file answers me 1234567890abcdef",
        "continue claude x 1234567890abcdef",
        "continue claude 1 1234567890abcdef --yes",
        "later claude 13 soon 1234567890abcdef",
        "call-off",
        "stop",
        "delete 1234567890abcdef",
    ] {
        assert!(Action::parse(forged).is_none(), "{forged}");
    }
}

#[test]
fn progress_comes_from_public_lines_only() {
    let text = include_str!("contract/progress.txt");
    let mut lines: Vec<_> = text.lines().collect();
    let seen = |lines: &[&str]| process::Progress::parse(&lines.join("\n"));
    assert_eq!(seen(&lines).id.as_deref(), Some(ID));
    assert_eq!(seen(&lines).stage.as_deref(), Some("synthesize"));
    assert_eq!(seen(&lines).step, Some((5, 5)));
    assert_eq!(seen(&lines).replies, None);
    lines.truncate(4);
    lines.push("error: stage 9 of 9: SECRET");
    lines.push("replies: many of 3");
    assert_eq!(seen(&lines).step, Some((1, 5)));
    assert_eq!(seen(&lines).replies, Some((2, 3)));
    for stage in text.lines().filter_map(|l| l.strip_prefix("stage ")) {
        let name = stage.split_whitespace().nth(3).unwrap();
        assert!(
            name == "synthesize" || view::Stage::parse(name).is_some(),
            "{name}"
        );
    }
}

#[test]
fn past_reviews_say_how_long_one_takes() {
    let mut saved = saved::Saved::default();
    assert!(saved.usual_time().contains("half an hour or more"));
    saved.took(0);
    assert_eq!(saved.usual_time(), "The latest review took a minute.");
    saved.took(35);
    assert_eq!(
        saved.usual_time(),
        "The latest reviews took 1 to 35 minutes."
    );
    for _ in 0..10 {
        saved.took(12);
    }
    assert_eq!(saved.usual_time(), "The latest review took 12 minutes.");
    assert!(saved.unusual(13) && !saved.unusual(12));
    assert!(!saved::Saved::default().unusual(600));
}

#[test]
fn a_state_file_of_an_earlier_version_keeps_its_reviews() {
    let dir = tempfile::tempdir().unwrap();
    let old = json!({"limited":{"agy":1},"minutes":[20],"reviews":[{"scope":{"chat":7,"topic":null},
        "title":"old","session":{"id":ID,"members":["codex","agy"],"models":[["a","b"],["c","d"]],"writer":"agy"}}]});
    fs::write(dir.path().join("council-state.json"), old.to_string()).unwrap();
    let saved = saved::Saved::load(dir.path());
    assert_eq!(saved.reviews.len(), 1);
    assert!(saved.waits(ID).is_none() && !saved.rests(Member::Agy));
}

#[test]
fn limits_come_from_the_public_report() {
    let checks = client::checks(&sample("doctor.json")).unwrap();
    assert!(checks.values().all(|check| check.ready()));
    let mut saved = saved::Saved::default();
    saved.learn(&checks);
    let resets = Some(1_900_400_000);
    assert_eq!(saved.resets(&ALL), resets);
    assert_eq!(saved.resets(&[Member::Codex, Member::Claude]), None);
    let left = |m: Member| checks[&m].quota.as_ref().unwrap().tightest(1_899_000_000);
    let codex = left(Member::Codex).unwrap();
    assert!(codex.starts_with("44% of the week, resets on "), "{codex}");
    assert!(
        left(Member::Claude)
            .unwrap()
            .starts_with("73% of 5 hours, resets on ")
    );
    // Two used up windows are both in the way.
    let quota: client::Quota = serde_json::from_value(json!({"reached":true,"windows":[
        {"minutes":300,"left_percent":0,"resets_unix":5},{"minutes":10080,"left_percent":0,"resets_unix":9},
        {"minutes":60,"left_percent":7,"resets_unix":99}]}))
    .unwrap();
    assert_eq!(quota.resets(), Some(9));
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
    let requests = f.telegram.requests();
    let menus: Vec<_> = requests
        .iter()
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
async fn one_message_leads_to_the_approval_and_the_result_is_a_new_one() {
    let f = Fixture::new().await;
    let question = "--file /private/secret\n$(exit 1) Оценка";
    f.handles.council.state().saved.writer = None;
    f.ask(&format!("/council@tellm_bot {question}")).await;
    assert!(f.sent().starts_with("Checking the reviewers…"));
    assert_eq!(f.messages().len(), 1);
    assert!(f.text().starts_with(question));
    assert!(
        f.text()
            .contains("Codex, Claude and Gemini answer on their own")
    );
    assert!(f.text().contains("Codex writes the conclusion"));
    assert!(f.text().contains("up to 13 calls"));
    assert!(f.text().contains("half an hour or more"));
    let plan = [
        vec!["Start review"],
        vec!["✓ Codex", "Claude", "Gemini"],
        vec!["Cancel"],
    ];
    assert_eq!(f.labels(), plan);
    // What the models get is the question alone.
    assert_eq!(f.read("preview"), question);

    let start = f.press("Start review");
    f.tap("Claude").await;
    assert!(f.text().contains("Claude writes the conclusion"));
    assert_eq!(f.labels()[1], ["Codex", "✓ Claude", "Gemini"]);
    assert_eq!(f.messages().len(), 1);
    assert!(f.runs().is_empty() && f.read("question").is_empty());

    f.tap("Start review").await;
    f.done().await;
    assert_eq!(f.read("question"), question);
    let everyone = "--participants codex,claude,agy";
    let run = format!("--json run - --flow deep --by claude {everyone}");
    assert_eq!(f.runs(), [run]);
    let messages = f.messages();
    assert_eq!(messages.len(), 2);
    assert!(
        messages[0]
            .text
            .starts_with("Council review · finished after 0 min")
    );
    assert!(messages[0].buttons.is_empty());
    assert_eq!(messages[1].reply_to, Some(messages[0].id));
    assert!(
        messages[1]
            .text
            .starts_with("Use the first option because it costs less.")
    );
    assert!(
        messages[1]
            .text
            .contains("Council · Claude\n⚠ Unresolved objections · 3")
    );
    let files = [
        vec!["Full conclusion · file"],
        vec!["Answers · file", "Debate · file"],
    ];
    assert_eq!(f.labels(), files);
    assert!(f.documents().is_empty());
    for hidden in [
        "CLAIMS",
        "DISPUTE",
        "MAINTAIN",
        "SECRET",
        "DETAILS",
        "agree on the price",
    ] {
        assert!(!f.sent().contains(hidden), "{hidden}");
    }
    assert!(!f.path("state/council-run").exists());

    // A second tap on what was approved changes nothing.
    f.send(start).await;
    assert_eq!(f.runs().len(), 1);
    assert_eq!(f.notices().last().unwrap(), EXPIRED);
    let rooms = f.handles.rooms.lock().await;
    assert!(rooms.get(GROUP).unwrap().history.is_empty());
    assert!(f.provider.requests().is_empty());
    drop(rooms);
    // The next plan remembers the writer and how long this one took.
    f.ask("/council next").await;
    assert_eq!(f.labels()[1], ["Codex", "✓ Claude", "Gemini"]);
    assert!(f.text().contains("The latest review took a minute."));
}

#[tokio::test]
async fn files_stay_available_after_a_restart_and_a_new_chat_without_naming_anyone() {
    let mut f = Fixture::new().await;
    f.review("/council Answer this").await;
    f.ask("/new").await;
    f.stop_tellm().await;
    let mut elsewhere = f.press("Answers");
    elsewhere.is_topic_message = true;
    elsewhere.message_thread_id = Some(2);
    f.send(elsewhere).await;
    assert!(f.documents().is_empty());
    assert!(f.sent().contains("no longer knows this review"));
    let press = f.press("Full conclusion");
    f.send(press.clone()).await;
    f.send(press).await;
    f.tap("Answers").await;
    f.tap("Debate").await;
    let docs = f.documents();
    assert_eq!(docs.len(), 3);
    assert!(docs[0].contains("council-synthesis.txt") && docs[0].contains("agree on the price"));
    assert!(!docs[0].contains("Answer A\n"));
    assert!(docs[1].contains("council-answers.txt") && docs[1].contains("Answer C"));
    assert!(!docs[1].contains("DISPUTE"));
    assert!(docs[2].contains("council-debate.txt"));
    for part in ["Answer B", "Reviewer X", "Defense C", "Reassessment Y"] {
        assert!(docs[2].contains(part), "{part}");
    }
    for name in [
        "Codex", "Claude", "Gemini", "codex", "claude", "agy", "SECRET",
    ] {
        assert!(!docs.join("").contains(name), "{name}");
    }
    assert_eq!(f.runs().len(), 1);
}

#[tokio::test]
async fn a_review_survives_a_restart_and_reports_as_if_nothing_happened() {
    let mut f = Fixture::new().await;
    f.start_stalled().await;
    let running = f.path("state/council-run");
    let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&running), 0o700);
    for file in fs::read_dir(&running).unwrap() {
        assert_eq!(mode(&file.unwrap().path()), 0o600);
    }
    assert_eq!(mode(&f.path("state/council-state.json")), 0o600);
    f.stop_tellm().await;
    assert!(f.handles.council.files().running());
    let before = f.messages().len();
    resume(&f.handles);
    f.mark("go", true);
    f.done().await;
    assert_eq!(f.read("stopped"), "");
    assert_eq!(f.runs().len(), 1);
    assert_eq!(f.messages().len(), before + 1);
    assert!(f.text().starts_with("Use the first option"));

    // One that ends while tellm is off is delivered at the next start.
    fs::remove_file(f.path("go")).unwrap();
    fs::remove_file(f.path("started")).unwrap();
    f.start_stalled().await;
    f.stop_tellm().await;
    f.mark("go", true);
    let files = f.handles.council.files();
    f.until("the review did not end", || !files.running()).await;
    let before = f.messages().len();
    resume(&f.handles);
    f.done().await;
    assert_eq!(f.messages().len(), before + 1);
    assert!(f.text().starts_with("Use the first option"));
    assert_eq!(f.runs().len(), 2);
}

#[tokio::test]
async fn a_review_that_died_offers_to_continue_and_never_does_so_alone() {
    let mut f = Fixture::new().await;
    f.start_stalled().await;
    f.stop_tellm().await;
    let pid: i32 = f.read("started").trim().parse().unwrap();
    // SAFETY: the mock CLI this test started, which still holds its lock.
    unsafe { libc::kill(pid, libc::SIGKILL) };
    let files = f.handles.council.files();
    f.until("the review did not end", || !files.running()).await;
    f.write("show", sample("show-defense.json"));
    resume(&f.handles);
    f.done().await;
    assert!(
        f.text()
            .starts_with("The review ended unexpectedly while the reviewers replied")
    );
    assert_eq!(f.labels()[0], ["Continue · up to 5 calls"]);
    assert_eq!(f.runs().len(), 1);
}

#[tokio::test]
async fn stopping_asks_first_and_keeps_what_is_finished() {
    let f = Fixture::new().await;
    f.start_stalled().await;
    let status = f.text();
    assert!(status.starts_with("Council review · 0 min\ndecide\n\nStep 3 of 5: they reply"));
    assert!(status.contains("2 of 3 replies are in."), "{status}");
    let stop = f.press("Stop");
    f.tap("Stop").await;
    f.until("no question", || f.text().contains("Stop this review?"))
        .await;
    assert!(
        f.text()
            .contains("The reply still being written is lost, and its call is spent.")
    );
    assert_eq!(f.labels(), [["Stop now"], ["Keep running"]]);
    f.tap("Keep running").await;
    f.until("still asking", || f.labels() == [["Stop"]]).await;
    assert_eq!(f.read("stopped"), "");
    f.tap("Stop").await;
    f.until("no question", || f.text().contains("Stop this review?"))
        .await;
    f.write("show", sample("show-discussion.json"));
    f.tap("Stop now").await;
    f.done().await;
    assert_eq!(f.read("stopped").trim(), "yes");
    assert!(
        f.text()
            .starts_with("You stopped the review while the reviewers checked")
    );
    assert!(!f.text().contains('⚠'));
    assert_eq!(f.labels()[0], ["Continue · up to 8 calls"]);
    let messages = f.messages();
    assert!(
        messages[0]
            .text
            .starts_with("Council review · stopped after 0 min")
    );
    assert!(messages[0].buttons.is_empty());
    let mut late = stop;
    late.button_press = Some("late".into());
    f.send(late).await;
    assert_eq!(f.notices().last().unwrap(), ENDED);

    f.mark("stalled", false);
    f.ends("complete");
    f.tap("Continue").await;
    // The offer was for a review that has a conclusion by now.
    assert!(f.text().starts_with("Use the first option"));
    assert_eq!(f.runs().len(), 1);
}

#[tokio::test]
async fn a_review_is_stopped_at_its_time_limit() {
    let f = Fixture::new().await;
    f.start_stalled().await;
    f.write("show", sample("show-discussion.json"));
    // Hours asleep are no reason to stop one, only hours of work.
    assert!(!f.text().contains("longer than"));
    let started = |change: i64| {
        f.handles.council.change(|state| {
            state.saved.minutes = [20, 35, 30].into();
            let run = state.saved.run.as_mut().unwrap();
            run.started = run.started.saturating_add_signed(change);
        });
    };
    started(-600 * 60);
    f.until("no elapsed time", || f.text().contains("600 min"))
        .await;
    assert!(
        f.text()
            .contains("taking longer than the latest reviews did")
    );
    started(600 * 60);
    f.handles.council.state().watched = Duration::from_secs(150 * 60);
    f.done().await;
    assert_eq!(f.read("stopped").trim(), "yes");
    assert!(
        f.text()
            .contains("took longer than 150 minutes while the reviewers checked")
    );
}

#[tokio::test]
async fn a_review_that_ignores_the_stop_is_ended_with_its_children() {
    let f = Fixture::new().await;
    f.mark("deaf", true);
    f.start_stalled().await;
    f.write("show", sample("show-discussion.json"));
    let pid: i32 = f.read("started").trim().parse().unwrap();
    f.tap("Stop").await;
    f.until("no question", || f.text().contains("Stop this review?"))
        .await;
    f.tap("Stop now").await;
    f.until("no reaction", || f.text().contains("Stopping…"))
        .await;
    f.done().await;
    // SAFETY: signal 0 only asks whether anything is left of the group.
    f.until("a child survived", || unsafe { libc::kill(-pid, 0) } == -1)
        .await;
    assert!(f.text().starts_with("You stopped the review"));
}

#[tokio::test]
async fn a_failed_check_leaves_continue_in_place_and_an_unknown_run_is_not_touched() {
    let mut f = Fixture::new().await;
    f.ends("defense");
    f.review("/council check").await;
    let doctor = f.read("doctor");
    f.write("doctor", json!({}));
    f.tap("Continue").await;
    assert!(f.text().contains("Check its"));
    fs::write(f.path("doctor"), doctor).unwrap();
    f.ends("complete");
    f.write("show", sample("show-defense.json"));
    f.tap("Continue").await;
    f.done().await;
    assert!(f.text().starts_with("Use the first option"));

    f.start_stalled().await;
    f.stop_tellm().await;
    fs::remove_file(f.path("state/council-state.json")).unwrap();
    f.handles.council = f.bridge();
    f.ask("/council another").await;
    f.tap("Start review").await;
    assert!(f.text().contains("nothing was spent"));
    assert!(f.handles.council.files().running());
    f.mark("go", true);
}

#[tokio::test]
async fn a_running_review_ignores_changes_of_the_chat_and_moves_down_on_request() {
    let f = Fixture::new().await;
    {
        let mut config = f.handles.config.lock().await;
        let model = config.models["local"].clone();
        config.models.insert("other".into(), model);
    }
    f.start_stalled().await;
    for command in ["/model other", "/role be brief", "/mode message", "/new"] {
        f.ask(command).await;
    }
    assert_eq!(f.sent().matches(NEW_CHAT_RUNNING).count(), 1);
    f.handles.reset_all_histories().await;

    f.ask("/council").await;
    let messages = f.messages();
    assert!(messages[0].text.contains("Its progress is shown below."));
    assert!(messages[0].buttons.is_empty());
    assert!(f.text().contains("Step 3 of 5") && !f.text().contains("one review runs"));
    assert_eq!(f.labels(), [["Stop"]]);
    f.ask("/council another question").await;
    assert!(f.text().contains("Only one review runs at a time"));
    assert_eq!(f.labels(), [["Stop"]]);
    assert!(!f.read("calls").contains("show"));

    // Another chat learns that one is running, but not where or what.
    let mut elsewhere = group_message(7, "/council another");
    elsewhere.message_id = 1;
    elsewhere.is_topic_message = true;
    elsewhere.message_thread_id = Some(2);
    f.send(elsewhere).await;
    assert_eq!(f.text(), RUNNING);
    f.mark("go", true);
    f.done().await;
    assert_eq!(f.read("stopped"), "");
    assert!(f.text().starts_with("Use the first option"));
    assert_eq!(f.runs().len(), 1);
    f.ask("/council").await;
    f.tap("Result: decide").await;
    assert!(f.text().starts_with("Use the first option"));
    assert_eq!(f.runs().len(), 1);
}

#[tokio::test]
async fn a_room_that_loses_its_access_hears_nothing_more() {
    let f = Fixture::new().await;
    f.review("/council first").await;
    f.start_stalled().await;
    let before = f.messages().len();
    f.handles.council.forget(GROUP);
    f.done().await;
    assert_eq!(f.read("stopped").trim(), "yes");
    assert_eq!(f.messages().len(), before);
    let saved = saved::Saved::load(&f.path("state"));
    assert!(saved.run.is_none() && saved.reviews.is_empty());
    assert!(!f.path("state/council-run").exists());

    // The same when the change was made while nobody was looking.
    fs::remove_file(f.path("stopped")).unwrap();
    fs::remove_file(f.path("started")).unwrap();
    f.start_stalled().await;
    let before = f.messages().len();
    f.handles
        .config
        .lock()
        .await
        .telegram
        .set_access(GROUP, Access::Shared);
    f.done().await;
    assert_eq!(f.read("stopped").trim(), "yes");
    assert_eq!(f.messages().len(), before);
}

#[tokio::test]
async fn a_result_is_kept_until_telegram_takes_it_and_a_lost_status_comes_back() {
    let mut f = Fixture::new().await;
    f.start_stalled().await;
    let first = f.last().id;
    f.chat.lock().unwrap().refuse = Some(("editMessageText", 400, 1));
    f.tap("Stop").await;
    f.until("no new status", || f.last().id != first).await;
    assert!(f.text().contains("Stop this review?"));
    f.tap("Keep running").await;
    f.until("still asking", || f.labels() == [["Stop"]]).await;

    f.chat.lock().unwrap().refuse = Some(("sendMessage", 500, usize::MAX));
    f.mark("go", true);
    let files = f.handles.council.files();
    f.until("the review did not end", || !files.running()).await;
    f.until("no attempt to deliver", || {
        let left = f.chat.lock().unwrap().refuse;
        left.is_some_and(|(.., left)| left < usize::MAX)
    })
    .await;
    assert!(f.handles.council.state().saved.run.is_some());
    f.stop_tellm().await;
    f.chat.lock().unwrap().refuse = Some(("sendMessage", 500, 2));
    resume(&f.handles);
    f.done().await;
    assert!(f.text().starts_with("Use the first option"));
    assert_eq!(
        f.sent().matches("⚠ Unresolved").count(),
        f.telegram
            .requests()
            .iter()
            .filter(|r| r.path.ends_with("/sendMessage")
                && r.json_body()["text"]
                    .as_str()
                    .unwrap()
                    .contains("⚠ Unresolved"))
            .count()
    );
    assert_eq!(f.runs().len(), 1);
}

#[tokio::test]
async fn a_refused_result_is_tried_again_unless_the_chat_is_closed() {
    let mut f = Fixture::new().await;
    f.start_stalled().await;
    // A revoked token says nothing about the chat.
    f.chat.lock().unwrap().refuse = Some(("sendMessage", 401, 2));
    f.mark("go", true);
    f.done().await;
    assert!(f.text().starts_with("Use the first option"));

    fs::remove_file(f.path("go")).unwrap();
    f.start_stalled().await;
    f.chat.lock().unwrap().refuse = Some(("sendMessage", 403, usize::MAX));
    f.mark("go", true);
    f.done().await;
    assert!(
        f.text()
            .ends_with("Telegram didn’t take the result. Send /council to open it.")
    );
    f.chat.lock().unwrap().refuse = None;
    f.stop_tellm().await;
    f.ask("/council").await;
    f.tap("Result: decide").await;
    assert!(f.text().starts_with("Use the first option"));
    assert_eq!(f.runs().len(), 2);
}

#[tokio::test]
async fn a_retry_that_asked_nobody_does_not_repeat_an_old_reason() {
    let f = Fixture::new().await;
    f.ends("answers");
    f.review("/council check").await;
    assert!(f.text().contains("Claude: usage limit reached"));
    f.write(
        "result",
        json!({"ok":false,"id":ID,"stage":"answers","status":"incomplete",
            "error":"preflight failed: claude: no binary"}),
    );
    f.ready(&[]);
    f.tap("Continue").await;
    f.done().await;
    assert_eq!(f.runs().len(), 2);
    let text = f.text();
    assert!(text.contains("a reviewer wasn’t ready"), "{text}");
    assert!(!text.contains("usage limit"), "{text}");
}

#[tokio::test]
async fn a_failure_says_where_and_why_and_one_tap_continues() {
    for (stage, place, calls) in [
        ("answers", "were answering", 11),
        ("discussion", "checked each other’s answers", 8),
        ("defense", "replied to the objections", 5),
        ("reassessment", "reconsidered what was disputed", 2),
    ] {
        let f = Fixture::new().await;
        f.ends(stage);
        // Without a report, a limit is only remembered for a while.
        f.change("doctor", |d| {
            d["participants"]["claude"]["quota"] = json!(null)
        });
        f.ask("/council check this").await;
        f.tap("Start review").await;
        f.done().await;
        let text = f.text();
        assert!(text.contains(place), "{text}");
        assert!(text.contains("usage limit reached"), "{text}");
        // Who failed to reassess would tell who objected.
        let named = stage != "reassessment";
        assert_eq!(
            text.contains("⚠ Claude: usage limit reached"),
            named,
            "{text}"
        );
        assert_eq!(f.handles.council.state().saved.rests(Member::Claude), named);
        assert!(!text.contains("Codex") && !text.contains("Gemini"));
        assert_eq!(f.runs().len(), 1);
        assert_eq!(f.labels()[0], [format!("Continue · up to {calls} calls")]);

        f.write("result", sample("run-complete.json"));
        f.mark("failed", false);
        f.tap("Continue").await;
        f.done().await;
        let run = format!("--json run --from {ID} --flow deep --by claude");
        assert_eq!(f.runs()[1..], [run]);
        assert!(f.text().starts_with("Use the first option"), "{}", f.text());
        assert!(!f.sent().contains("SECRET"));
    }
}

#[tokio::test]
async fn a_missing_conclusion_can_come_from_any_original_reviewer() {
    let mut f = Fixture::new().await;
    f.ends("synthesize");
    f.change("doctor", |d| {
        d["participants"]["claude"]["quota"] = json!(null)
    });
    f.ask("/council decide").await;
    f.tap("Start review").await;
    f.done().await;
    assert!(
        f.text()
            .contains("before the conclusion was written (usage limit reached)")
    );
    // Whoever just ran out of quota is the least likely to succeed.
    let offers: Vec<_> = f.labels().into_iter().take(3).flatten().collect();
    assert_eq!(
        offers,
        ["Codex · 1 call", "Gemini · 1 call", "Claude · 1 call"]
    );
    f.stop_tellm().await;
    f.change("doctor", |d| {
        d["ok"] = json!(false);
        d["participants"]["claude"]["ok"] = json!(false);
        d["participants"]["agy"]["effort"] = json!("changed");
    });
    f.tap("Gemini").await;
    assert!(f.text().starts_with("This reviewer isn’t ready"));
    assert_eq!(f.runs().len(), 1);

    // Only the writer has to be ready, with the settings of the review.
    f.change("doctor", |d| {
        d["participants"]["agy"]["effort"] = json!("deep")
    });
    f.mark("failed", false);
    f.write("result", sample("run-complete.json"));
    f.change("result", |r| r["syntheses"][0]["by"] = json!("agy"));
    f.tap("Gemini").await;
    f.done().await;
    assert_eq!(
        f.runs()[1..],
        [format!("--json run --from {ID} --flow deep --by agy")]
    );
    assert!(f.text().contains("Council · Gemini"));
    fs::copy(f.path("result"), f.path("show")).unwrap();
    f.tap("Full conclusion").await;
    assert!(f.documents()[0].contains("agree on the price"));
    f.ask("/council").await;
    f.tap("Result: decide").await;
    assert!(f.text().contains("Council · Gemini"));
}

#[tokio::test]
async fn continuing_costs_what_the_button_said_or_nothing() {
    let f = Fixture::new().await;
    f.ends("defense");
    f.review("/council check").await;
    let old = f.press("Continue · up to 5");
    f.change("show", |s| s["next_step"]["finish"]["calls_max"] = json!(6));
    f.send(old).await;
    assert!(f.text().starts_with("Something changed"));
    assert_eq!(f.labels()[0], ["Continue · up to 6 calls"]);
    f.change("doctor", |d| {
        d["participants"]["codex"]["model"] = json!("other")
    });
    f.tap("Continue").await;
    assert!(
        f.text()
            .starts_with("The original reviewers aren’t all ready")
    );
    assert_eq!(f.runs().len(), 1);
}

#[tokio::test]
async fn commands_in_a_saved_review_cannot_switch_writer_session_or_operation() {
    let f = Fixture::new().await;
    f.ends("defense");
    let hostile = |s: &mut Value| {
        s["next_step"]["command"] = json!("council delete 1111111111111111 --yes SECRET");
        s["next_step"]["finish"] = json!({"calls_max":7,"needs":[],
            "command":format!("council run --from {ID} --flow deep --by codex")});
    };
    f.change("show", hostile);
    f.review("/council check").await;
    assert_eq!(f.labels(), [["Answers · file", "Debate · file"]]);
    for action in [
        "apply",
        "propose_again",
        "start_over",
        "unknown",
        "retry_truncated",
    ] {
        f.change("show", |s| s["next_step"]["action"] = json!(action));
        f.ask("/council").await;
        f.tap("Result: check").await;
        assert_eq!(
            f.labels(),
            [["Answers · file", "Debate · file"]],
            "{action}"
        );
    }
    for op in ["delete", "apply", "propose", "reveal", "run --from"] {
        assert!(!f.read("calls").contains(op));
    }
    assert!(!f.sent().contains("SECRET"));
}

#[tokio::test]
async fn a_view_that_does_not_add_up_shows_nothing_of_itself() {
    for damage in [
        |r: &mut Value| r["reassessment"]["replies"] = json!([{"label":"Q","text":"SECRET"}]),
        |r: &mut Value| drop(r["defense"]["replies"].as_array_mut().unwrap().pop()),
        |r: &mut Value| r["id"] = json!("4444444444444444"),
        |r: &mut Value| r["answers"][0]["text"] = json!(" "),
    ] {
        let f = Fixture::new().await;
        f.change("result", damage);
        f.review("/council test").await;
        assert!(f.text().starts_with(round::BAD));
        assert_eq!(f.labels(), [["Check the saved review"]]);
        assert!(!f.sent().contains("SECRET"));
        assert_eq!(f.runs().len(), 1);
    }
}

#[tokio::test]
async fn only_the_chosen_writers_latest_conclusion_counts() {
    let f = Fixture::new().await;
    f.change("result", |r| {
        r["syntheses"] = json!([
            {"by":"claude","stage":"answers","text":"STALE","summary":"STALE"},
            {"by":"codex","stage":"reassessment","text":"OTHER","summary":"OTHER"},
            {"by":"claude","stage":"reassessment","text":"Кратък отговор.","summary":null}
        ]);
    });
    f.review("/council test").await;
    assert!(f.text().starts_with("Кратък отговор.\n\nCouncil · Claude"));
    assert!(!f.sent().contains("STALE") && !f.sent().contains("OTHER"));
    f.change("show", |s| s["syntheses"] = json!([]));
    f.tap("Full conclusion").await;
    assert!(f.documents().is_empty());
    assert_eq!(f.text(), round::BAD);
}

#[tokio::test]
async fn a_large_report_without_a_short_answer_never_floods_the_chat() {
    let f = Fixture::new().await;
    let text = format!(
        "First conclusion.\n{}\nFinal advice.",
        "🌐 words ".repeat(6000)
    );
    f.change("result", |r| {
        r["claims"][0]["text"] = json!("x".repeat(16 * 1024 * 1024));
        r["coverage"]["warnings"] = json!(vec![json!({"message":"🌐".repeat(3000)}); 10]);
        r["syntheses"][0]["summary"] = json!(null);
        r["syntheses"][0]["text"] = json!(text);
    });
    fs::copy(f.path("result"), f.path("show")).unwrap();
    f.review("/council test").await;
    let shown = f.text();
    assert!(shown.starts_with("First conclusion.") && shown.contains("Final advice."));
    assert!(shown.contains("excerpt") && shown.contains("coverage may be incomplete"));
    assert!(shown.encode_utf16().count() < tellm_telegram::TEXT_CHUNK_SIZE);
    assert!(shown.split_whitespace().count() <= 500);
    f.tap("Full conclusion").await;
    assert!(f.documents()[0].contains(&text));
}

#[test]
fn compact_caps_both_words_and_utf16_even_without_spaces() {
    for text in ["a ".repeat(501), "🌐".repeat(1750), "д".repeat(3501)] {
        let short = view::compact(&text, "");
        assert!(short.contains("excerpt"));
        assert!(short.encode_utf16().count() <= 3400);
        assert!(short.split_whitespace().count() <= 500);
    }
    assert_eq!(view::compact("Ясно.", ""), "Ясно.");
}

#[tokio::test]
async fn a_changed_plan_needs_its_own_approval_and_cancel_spends_nothing() {
    let f = Fixture::new().await;
    f.ask("/council evaluate this").await;
    f.write("estimate", json!(14));
    let early = f.press("Start review");
    f.tap("Start review").await;
    assert!(f.text().starts_with("Something changed") && f.text().contains("up to 14 calls"));
    // A late tap meant for the plan that was replaced under the same message.
    let mut late = early;
    late.button_press = Some("late".into());
    f.send(late).await;
    f.ready(&["agy"]);
    f.tap("Start review").await;
    assert!(
        f.text()
            .contains("⚠ Gemini can’t take part (sign-in needed on the Mac).")
    );
    assert!(f.text().contains("up to 9 calls"));
    assert_eq!(
        f.labels()[1..],
        [vec!["Codex", "✓ Claude"], vec!["Check again", "Cancel"]]
    );
    f.change("doctor", |d| {
        d["participants"]["codex"]["effort"] = json!("low")
    });
    f.tap("Start review").await;
    assert!(f.text().starts_with("Something changed"));
    f.ready(&[]);
    f.tap("Check again").await;
    assert_eq!(f.labels()[1].len(), 3);
    f.tap("Cancel").await;
    assert!(f.text().contains("Nothing was sent"));
    assert_eq!(f.messages().len(), 1);
    assert!(f.runs().is_empty() && f.read("question").is_empty());
    assert!(!f.sent().contains("SECRET"));
}

#[tokio::test]
async fn a_start_button_counts_for_the_writer_it_was_shown_with() {
    let f = Fixture::new().await;
    f.ask("/council verify the plan").await;
    assert!(f.text().contains("Claude writes the conclusion"));
    let old = f.press("Start review");
    f.tap("Codex").await;
    assert!(f.text().contains("Codex writes the conclusion"));
    f.send(old).await;
    assert_eq!(f.notices(), [REPLACED]);
    assert!(f.runs().is_empty());
    // The plan itself is still there.
    f.tap("Start review").await;
    f.done().await;
    assert!(f.runs()[0].contains("--by codex"));
}

#[tokio::test]
async fn a_review_excludes_the_actual_author_even_when_the_room_has_changed() {
    for (model, expected, writer) in [
        ("alpha", "claude,agy", "claude"),
        ("gamma", "codex,claude", "claude"),
        ("beta", "codex,agy", "codex"),
        ("beta-other", "codex,claude,agy", "claude"),
    ] {
        let f = Fixture::new().await;
        if expected.split(',').count() == 2 {
            f.write("estimate", json!(9));
            f.write("result", pair(sample("run-complete.json")));
        }
        f.change("result", |r| r["syntheses"][0]["by"] = json!(writer));
        let mut request = f.reviewing(model);
        request.text = Some("/council check the arithmetic".into());
        f.send(request).await;
        assert!(
            f.text()
                .contains("check the arithmetic\n\nAbout “Earlier answer”")
        );
        assert_eq!(
            f.text().contains("wrote the answer, so it won’t"),
            expected.len() < 16
        );
        assert!(f.runs().is_empty());
        f.tap("Start review").await;
        f.done().await;
        assert!(f.runs()[0].contains(&format!("--by {writer} --participants {expected} --file ")));
        assert_eq!(f.read("source"), "Earlier answer");
        assert!(f.read("question").contains("check the arithmetic"));
        assert!(!Path::new(f.read("path").trim()).exists());
        assert!(f.text().starts_with("Use the first option"));
    }
}

#[tokio::test]
async fn the_plan_shows_what_is_left_and_who_is_out_of_quota_until_when() {
    let f = Fixture::new().await;
    f.ask("/council decide").await;
    let text = f.text();
    assert!(text.contains("\n\nLeft of each plan\nCodex: 44% of the week, resets on "));
    assert!(text.contains("\nGemini: 44% of the week"), "{text}");
    // That number changes all the time, so an approval doesn't depend on it.
    f.change("doctor", |d| {
        d["participants"]["agy"]["quota"]["windows"][1]["left_percent"] = json!(2);
        d["participants"]["codex"]["quota"] = json!(null);
    });
    f.tap("Start review").await;
    f.done().await;
    assert_eq!(f.runs().len(), 1);

    f.ask("/council decide").await;
    assert!(f.text().contains("Codex: unknown\nClaude: 44%"));
    assert!(f.text().contains("\nGemini: 2% of the week"));
    f.write("estimate", json!(9));
    f.limit("agy", Some(saved::now() + 9 * 86_400));
    f.tap("Start review").await;
    assert!(f.text().starts_with("Something changed"));
    let out = "⚠ Gemini can’t take part (usage limit reached, resets on ";
    assert!(f.text().contains(out), "{}", f.text());
    assert!(!f.text().contains("Gemini: "));
    // A reset that has passed without effect says no more than none.
    for resets in [None, Some(saved::now() - 60)] {
        f.limit("agy", resets);
        f.tap("Check again").await;
        assert!(f.text().contains("(usage limit reached recently)"));
        assert_eq!(f.labels()[1].len(), 2);
    }
    // As soon as the provider says so, the member is back.
    f.ready(&[]);
    f.tap("Check again").await;
    assert_eq!(f.labels()[1].len(), 3);
    assert_eq!(f.runs().len(), 1);
}

#[tokio::test]
async fn another_version_of_council_is_named_before_anything_is_spent() {
    let f = Fixture::new().await;
    for (format, hint) in [
        (json!(2), "Update tellm"),
        (json!(0), "Update Council"),
        (json!(null), "Update Council"),
    ] {
        f.change("doctor", |d| d["format"] = format);
        f.ask("/council decide").await;
        assert!(f.text().contains(hint), "{}", f.text());
        assert!(f.last().buttons.is_empty());
    }
    assert!(!f.read("calls").contains("run"));
}

#[tokio::test]
async fn a_review_continues_by_itself_after_the_reset_that_was_chosen() {
    let mut f = Fixture::limited().await;
    assert!(f.text().contains("⚠ Claude: usage limit reached"));
    assert!(f.text().contains("until it resets"), "{}", f.text());
    assert!(f.text().contains("with up to 5 calls"));
    let label = f.labels()[0][0].clone();
    assert!(!label.contains('·') && label.contains(" at "), "{label}");
    let asked = f.last().id;
    f.tap("Continue").await;
    assert!(f.text().contains("It continues by itself "));
    assert!(
        f.text()
            .contains("Claude writes the conclusion. This takes up to 5 calls.")
    );
    assert_eq!(f.labels()[0], ["Don’t continue by itself"]);
    let waiting = f.last().id;
    assert_eq!(f.waits().unwrap().message, Some(waiting));
    let messages = f.messages();
    let old = messages.iter().find(|m| m.id == asked).unwrap();
    assert!(old.buttons.is_empty());

    // The menu shows the same state, and a restart changes nothing.
    f.ask("/council").await;
    f.tap("Result: decide").await;
    assert_eq!(f.labels()[0], ["Don’t continue by itself"]);
    f.stop_tellm().await;
    resume(&f.handles);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(f.runs().len(), 1);

    f.ready(&[]);
    f.ends("complete");
    f.write("show", sample("show-defense.json"));
    f.due();
    f.until("it did not continue", || f.runs().len() == 2).await;
    f.done().await;
    let run = format!("--json run --from {ID} --flow deep --by claude");
    assert_eq!(f.runs()[1], run);
    assert!(f.waits().is_none());
    assert!(f.text().starts_with("Use the first option"));
    // The message that waited showed the progress.
    let messages = f.messages();
    let progress = messages.iter().find(|m| m.id == waiting).unwrap();
    assert!(progress.text.starts_with("Council review · finished"));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(f.runs().len(), 2);
}

#[tokio::test]
async fn a_wait_can_be_called_off_and_ends_with_the_rooms_access() {
    let f = Fixture::limited().await;
    f.tap("Continue").await;
    let off = f.press("Don’t continue");
    f.send(off.clone()).await;
    assert!(f.text().starts_with("It won’t continue by itself."));
    assert!(f.labels()[0][0].starts_with("Continue "));
    assert!(f.waits().is_none());

    f.tap("Continue").await;
    // Not while another review runs.
    f.mark("stalled", true);
    fs::remove_file(f.path("go")).unwrap();
    f.due();
    f.ready(&[]);
    f.until("it did not continue", || f.runs().len() == 2).await;
    let mut late = off;
    late.button_press = Some("late".into());
    f.send(late).await;
    assert_eq!(f.text(), "This review already continues.");
    f.mark("go", true);
    f.done().await;

    let f = Fixture::limited().await;
    f.tap("Continue").await;
    let before = f.messages().len();
    let mut config = f.handles.config.lock().await;
    config.telegram.set_access(GROUP, Access::Shared);
    drop(config);
    f.ready(&[]);
    f.due();
    f.until("still known", || {
        f.handles.council.state().saved.reviews.is_empty()
    })
    .await;
    assert_eq!((f.messages().len(), f.runs().len()), (before, 1));
}

#[tokio::test]
async fn nothing_but_what_was_approved_continues_by_itself() {
    type Change = fn(&Fixture);
    let cases: [(Change, &str, &str); 5] = [
        (
            |f| f.limit("claude", Some(saved::now() + 2 * 86_400)),
            "The usage limit resets later than you approved.",
            "Continue on ",
        ),
        (
            |f| {
                f.ready(&[]);
                f.change("show", |s| s["next_step"]["finish"]["calls_max"] = json!(6));
            },
            "Something changed",
            "Continue · up to 6 calls",
        ),
        (
            |f| f.limit("claude", None),
            "The usage limit still isn’t over.",
            "Continue · up to 5 calls",
        ),
        (
            |f| {
                f.ready(&[]);
                f.change("doctor", |d| {
                    d["participants"]["agy"]["quota"] = json!(null)
                });
            },
            "The usage limits can’t be checked.",
            "Continue · up to 5 calls",
        ),
        (
            |f| f.write("doctor", json!({})),
            "Council returned an unexpected response.",
            "Continue at ",
        ),
    ];
    for (change, note, button) in cases {
        let f = Fixture::limited().await;
        f.tap("Continue").await;
        let waiting = f.last().id;
        change(&f);
        f.due();
        f.until("no word about it", || f.last().id != waiting).await;
        f.until("still waiting", || f.waits().is_none()).await;
        assert!(f.text().starts_with(note), "{}", f.text());
        assert!(f.labels()[0][0].starts_with(button), "{:?}", f.labels());
        assert_eq!(f.runs().len(), 1);
        let unclear = note.starts_with("The usage limit still") || note.contains("can’t be");
        assert_eq!(f.sent().contains("so tellm keeps checking"), unclear);
        f.until("the old button is left", || {
            let messages = f.messages();
            let old = messages.iter().find(|m| m.id == waiting).unwrap();
            old.buttons.is_empty()
        })
        .await;
    }
}

#[tokio::test]
async fn an_approval_is_used_up_on_disk_before_anything_starts() {
    let mut f = Fixture::limited().await;
    f.tap("Continue").await;
    f.ready(&[]);
    f.ends("complete");
    f.write("show", sample("show-defense.json"));
    f.due();
    f.until("it did not continue", || f.runs().len() == 2).await;
    f.done().await;

    // What a crash would leave right before the running review is saved.
    let versions = f.handles.council.state().saved.versions.clone();
    let runs = |text: &String| !serde_json::from_str::<Value>(text).unwrap()["run"].is_null();
    let started = versions.iter().rposition(|v| !runs(v)).unwrap();
    let first = versions[..started].iter().rposition(runs).unwrap();
    let before = versions[..first].iter().rposition(|v| !runs(v)).unwrap();
    f.stop_tellm().await;
    fs::write(
        f.path("state").join("council-state.json"),
        &versions[before],
    )
    .unwrap();
    f.handles.council = f.bridge();
    assert!(f.waits().unwrap().ended.is_some());
    resume(&f.handles);
    f.until("no word about it", || {
        f.text().starts_with("tellm was interrupted")
    })
    .await;
    f.until("still waiting", || f.waits().is_none()).await;
    f.done().await;
    assert_eq!(f.runs().len(), 2);
}

#[tokio::test]
async fn an_ended_wait_only_has_its_message_left_to_send() {
    for restart in [false, true] {
        let mut f = Fixture::limited().await;
        f.tap("Continue").await;
        let waiting = f.last().id;
        f.limit("claude", Some(saved::now() + 2 * 86_400));
        f.chat.lock().unwrap().refuse = Some(("sendMessage", 500, usize::MAX));
        f.due();
        f.until("the wait goes on", || {
            f.waits().is_some_and(|later| later.ended.is_some())
        })
        .await;
        if restart {
            f.stop_tellm().await;
            resume(&f.handles);
        }
        // By now it could continue, but that isn't what was approved.
        f.ready(&[]);
        f.chat.lock().unwrap().refuse = None;
        f.until("no word about it", || f.last().id != waiting).await;
        f.until("still waiting", || f.waits().is_none()).await;
        f.done().await;
        assert!(f.text().contains("later than you approved"));
        assert_eq!(f.runs().len(), 1);
    }
}

#[tokio::test]
async fn nothing_starts_or_is_called_off_unnoticed_if_it_cannot_be_saved() {
    let mut f = Fixture::limited().await;
    let state = f.path("state");
    let writable = |yes| {
        let mode = if yes { 0o700 } else { 0o500 };
        fs::set_permissions(&state, fs::Permissions::from_mode(mode)).unwrap();
    };
    writable(false);
    f.tap("Continue").await;
    assert!(f.text().contains("can’t save its state"), "{}", f.text());
    assert!(f.waits().is_none());
    f.ask("/council another question").await;
    f.tap("Start review").await;
    assert!(f.text().contains("can’t save its state"), "{}", f.text());
    assert_eq!(f.runs().len(), 1);

    writable(true);
    f.ask("/council").await;
    f.tap("Result: decide").await;
    f.tap("Continue").await;
    assert!(f.waits().is_some());
    writable(false);
    f.tap("Don’t continue").await;
    let text = f.text();
    assert!(text.starts_with("It won’t continue as long as tellm runs."));
    assert!(text.contains("A restart before that would bring the wait back"));
    assert!(f.waits().is_none());
    // It is saved as soon as that works, here at the latest when tellm ends.
    writable(true);
    f.stop_tellm().await;
    assert!(f.waits().is_none());

    // The same goes for a wait that ends by itself.
    resume(&f.handles);
    f.ask("/council").await;
    f.tap("Result: decide").await;
    f.tap("Continue").await;
    let waiting = f.last().id;
    f.limit("claude", Some(saved::now() + 2 * 86_400));
    f.due();
    writable(false);
    f.until("no word about it", || f.last().id != waiting).await;
    f.until("still waiting", || f.waits().is_none()).await;
    f.until("never saved", || {
        writable(true);
        !f.handles.council.state().saved.unsaved
    })
    .await;
    f.stop_tellm().await;
    assert!(f.waits().is_none());
    assert_eq!(f.runs().len(), 1);
}

#[tokio::test]
async fn a_conclusion_waits_for_its_writer_or_comes_from_another() {
    let f = Fixture::new().await;
    f.ends("synthesize");
    f.start_stalled().await;
    f.limit("claude", Some(saved::now() + 3600));
    f.mark("go", true);
    f.done().await;
    let labels: Vec<_> = f.labels().into_iter().take(3).flatten().collect();
    assert_eq!(labels[..2], ["Codex · 1 call", "Gemini · 1 call"]);
    assert!(labels[2].starts_with("Claude ") && labels[2].contains(" at "));
    assert!(
        f.text()
            .contains("which takes 1 call. Who should write it?")
    );
    f.tap("Claude ").await;
    assert!(f.text().contains("The conclusion follows by itself "));
    assert!(
        f.text()
            .contains("Claude writes the conclusion. This takes 1 call.")
    );
    assert_eq!(f.runs().len(), 1);
}

#[tokio::test]
async fn a_limit_that_is_gone_early_lets_the_review_continue_at_once() {
    let f = Fixture::limited().await;
    f.ready(&[]);
    f.ends("complete");
    f.write("show", sample("show-defense.json"));
    f.tap("Continue").await;
    f.done().await;
    assert_eq!(f.runs().len(), 2);
    assert!(f.text().starts_with("Use the first option"));
}

#[tokio::test]
async fn a_question_for_one_ready_member_waits_for_a_second() {
    let f = Fixture::new().await;
    f.ready(&["agy", "claude"]);
    f.ask("/council What should we do?").await;
    let alone = "Only Codex can take part, and Council needs at least two";
    assert!(f.text().contains(alone));
    // A source to review makes no difference.
    let mut source = group_message(7, "/council");
    source.reply_to_message = Some(Box::new(group_message(7, "A plan")));
    f.send(source).await;
    assert!(f.text().contains(alone));
    assert_eq!(f.labels(), [["Check again", "Cancel"]]);
    f.ready(&["agy"]);
    f.tap("Check again").await;
    assert!(f.text().contains("Codex and Claude answer on their own"));
    assert!(f.runs().is_empty());
}

#[tokio::test]
async fn a_failure_before_the_first_call_says_that_nothing_was_spent() {
    let mut f = Fixture::new().await;
    f.mark("preflight", true);
    f.review("/council full cost of this option?").await;
    assert!(f.text().contains("nothing was spent"));
    assert!(f.last().buttons.is_empty());
    assert!(!f.sent().contains("SECRET"));
    let saved = saved::Saved::load(&f.path("state"));
    assert!(saved.reviews.is_empty() && saved.minutes.is_empty());
    f.handles.council = {
        let mut bridge = Arc::into_inner(f.bridge()).unwrap();
        bridge.settings.as_mut().unwrap().binary = f.path("missing");
        Arc::new(bridge)
    };
    f.ask("/council again").await;
    assert!(f.text().contains("Check its setup"));
}

#[tokio::test]
async fn an_unknown_author_is_asked_for_and_a_forged_choice_does_nothing() {
    let mut f = Fixture::new().await;
    let mut request = group_message(7, "/council");
    request.reply_to_message = Some(Box::new(group_message(99, "older opinion")));
    f.send(request).await;
    assert!(f.text().contains("Who wrote this older answer?"));
    let gone = f.press("Claude");
    f.write("estimate", json!(9));
    f.tap("Gemini").await;
    assert_eq!(f.labels()[1], ["Codex", "✓ Claude"]);
    let mut forged = f.press("Start review");
    forged.text = Some("/council choice 99 0".into());
    f.send(forged).await;
    f.send(gone).await;
    let start = f.press("Start review");
    f.stop_tellm().await;
    f.send(start).await;
    assert_eq!(f.notices(), [EXPIRED, REPLACED, EXPIRED]);
    assert!(f.runs().is_empty());
}

#[tokio::test]
async fn any_other_word_is_a_question_and_waits_for_approval() {
    let f = Fixture::new().await;
    for args in [
        "status",
        "brief comparison of A and B",
        "choice 1 0",
        "stop 1",
    ] {
        f.ask(&format!("/council {args}")).await;
        assert!(f.text().starts_with(args));
        assert_eq!(f.read("preview"), args);
    }
    f.ask("/council help").await;
    assert_eq!(f.text(), HELP);
    assert!(f.runs().is_empty() && f.provider.requests().is_empty());
}

#[tokio::test]
async fn a_draft_uses_the_room_once_and_only_the_approved_question_goes_out() {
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
    assert!(sent.lock().unwrap().is_empty());
    f.tap("Draft from chat").await;
    assert!(f.text().starts_with("Drafted question") && f.text().contains("Neutral question?"));
    assert!(f.runs().is_empty());
    f.tap("Start review").await;
    f.done().await;
    assert_eq!(f.read("question"), "Neutral question?");
    assert!(f.runs()[0].contains("codex,claude,agy"));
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
async fn a_draft_of_a_chat_that_started_over_is_dropped_with_a_word() {
    for by_command in [false, true] {
        let mut f = Fixture::new().await;
        let rooms = f.handles.rooms.clone();
        f.handles.dispatch = Arc::new(move |_, _, _| {
            let rooms = rooms.clone();
            Box::pin(async move {
                if by_command {
                    std::future::pending::<()>().await;
                }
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
        let draft = f.press("Draft from chat");
        if by_command {
            assert!(handle(&draft, &f.handles).await);
            f.until("no draft", || f.text().starts_with("Drafting"))
                .await;
            f.ask("/new").await;
            assert!(f.sent().contains(NEW_CHAT_NO_DRAFT));
            assert_eq!(f.messages()[0].text, DROPPED);
        } else {
            f.send(draft).await;
            assert!(f.text().contains("the draft was dropped"));
        }
        assert!(!f.sent().contains("Question about the old chat?"));
        assert_eq!(f.read("calls"), "");
        let rooms = f.handles.rooms.lock().await;
        assert_eq!(rooms.get(GROUP).unwrap().cost.replies, 0);
    }
}

#[tokio::test]
async fn a_delivered_answer_is_known_by_its_model_and_a_request_counts_once() {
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
    f.write("estimate", json!(9));
    f.ask("/council").await;
    f.tap("Review “").await;
    assert!(f.text().starts_with("Review of “Actual full answer”"));
    assert!(
        f.read("calls").contains("claude,agy --dry-run --file")
            || f.read("calls").contains("claude,agy --file")
    );
    assert_eq!(f.read("source"), "Actual full answer");
    f.ask("/new").await;
    assert!(f.handles.council.state().latest.is_empty());
    let mut reply = group_message(99, "Select this part only");
    reply.message_id = id;
    let mut command = group_message(7, "/council critique the logic");
    command.reply_to_message = Some(Box::new(reply));
    f.send(command.clone()).await;
    assert!(f.text().contains("Codex wrote the answer"));
    assert_eq!(f.read("source"), "Select this part only");
    f.send(command).await;
    assert!(f.sent().contains("already handled"));
}

#[tokio::test]
async fn a_review_from_the_menu_stays_bound_to_the_answer_shown() {
    let f = Fixture::new().await;
    f.write("estimate", json!(9));
    let earlier = format!("{}Earlier answer", "\n ".repeat(20));
    f.answered(7, "alpha", &earlier, 17);
    f.ask("/council").await;
    assert_eq!(f.read("calls"), "");
    assert_eq!(f.labels(), [["Review “Earlier answer”"]]);
    // The newest answer counts for the next menu, whoever asked for it.
    f.answered(8, "beta", "New answer", 19);
    f.tap("Review “").await;
    assert_eq!(f.read("source"), earlier);
    assert!(f.read("calls").contains("claude,agy"));
    f.ask("/council").await;
    f.tap("Review “New").await;
    assert_eq!(f.read("source"), "New answer");
    assert!(f.read("calls").contains("codex,agy"));
}

#[tokio::test]
async fn a_reply_to_a_users_message_uses_all_seats_and_no_old_answer() {
    let f = Fixture::new().await;
    f.answered(7, "alpha", "Old answer", 17);
    let mut question = group_message(7, "/council");
    question.reply_to_message = Some(Box::new(group_message(7, "What are our options?")));
    f.send(question).await;
    assert_eq!(f.read("source"), "What are our options?");
    assert!(f.read("calls").contains("codex,claude,agy"));
    f.ask("/council review these unrelated ideas").await;
    assert_eq!(f.read("preview"), "review these unrelated ideas");
    assert_eq!(f.read("calls").matches("--file").count(), 1);
}

#[tokio::test]
async fn only_selected_text_files_can_be_sent_and_file_names_are_data() {
    let mut f = Fixture::new().await;
    let chat = f.chat.clone();
    f.telegram = MockHttpServer::start_with(move |req| {
        if req.path.ends_with("/getFile") {
            return MockResponse::json(200, json!({"ok":true,"result":{"file_path":"file.txt"}}));
        }
        if req.path.ends_with("/file.txt") {
            return MockResponse::bytes(200, "text/plain", "Chosen text");
        }
        chat.lock().unwrap().answer(&req.path, || req.json_body())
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
    f.tap("Start review").await;
    f.done().await;
    assert!(f.read("source").contains("Chosen text"));
    assert!(!f.read("calls").contains("untrusted"));
    assert!(!Path::new(f.read("path").trim()).exists());
    request.message_id = 2;
    let reply = request.reply_to_message.as_mut().unwrap();
    reply.document.as_mut().unwrap().file_size = Some(5_000_000);
    f.send(request).await;
    assert_eq!(f.runs().len(), 1);
    assert!(f.text().contains("4 MiB"));
}

#[test]
fn diagnostics_are_matched_by_whole_words_only() {
    for diagnostic in [
        "rate limit",
        "Rate-Limit",
        "RATE_LIMIT",
        "rate_limit_exceeded",
        "rate-limited",
        "usage_limit",
    ] {
        let reason = client::reason(diagnostic);
        assert_eq!(reason, Some(client::QUOTA), "{diagnostic}");
    }
    for unrelated in [
        "generate_limit",
        "separate-limit",
        "author response missing",
        "invalid quotation",
    ] {
        assert_eq!(client::reason(unrelated), None, "{unrelated}");
    }
    assert_eq!(client::reason("request timed out"), Some("took too long"));
    let sign_in = Some("sign-in needed on the Mac");
    assert_eq!(client::reason("not authenticated"), sign_in);
}
