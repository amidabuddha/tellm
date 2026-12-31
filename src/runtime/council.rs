//! Private Telegram front end for the separately installed Council CLI.
//! The sole entry point is an explicit request by the configured user.
//! Authorization, approval, the choice of reviewers and follow-ups are
//! handled here, never by a model or by parsing the text of its answers.
mod client;
mod follow;
mod input;
mod later;
mod process;
mod round;
mod saved;
#[cfg(all(test, unix))]
mod tests;
mod view;

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tellm_config::Config;
use tellm_telegram::{Button, IncomingMessage, Target, TelegramError};
use tokio::sync::{Notify, watch};
use tokio::task::JoinHandle;

pub(super) use self::follow::resume;
use super::{CommandAction, RuntimeHandles, chat_is_allowed, forum_topic, remove_buttons};
use crate::{buttons, commands, groups, model_turn};

const EXPIRED: &str = "This choice has expired. Send /council again.";
const REPLACED: &str = "This just changed. Look at it again, then tap.";
const DROPPED: &str = "This request was dropped. Send /council again.";
const BUSY: &str = "Council is still working on the last request. Try again in a moment.";
const RUNNING: &str =
    "Another review is still running. Only one runs at a time, so try again when it’s done.";
const ENDED: &str = "This review has already ended.";
const HELP: &str = "Send /council with a question, or reply to a message or text file with /council. Codex, Claude and Gemini answer on their own and check each other, then one of them writes the conclusion. You see the plan before anything starts.";
const NEW_CHAT_NO_DRAFT: &str = "Started a new chat and dropped the Council draft.";
const NEW_CHAT_RUNNING: &str =
    "Started a new chat. The Council review keeps running and its result will arrive here.";

type Result<T> = std::result::Result<T, &'static str>;

#[derive(Debug, Deserialize, Serialize, Clone, Copy, PartialEq, Eq, Ord, PartialOrd)]
#[serde(rename_all = "lowercase")]
enum Member {
    Codex,
    Claude,
    Agy,
}

const ALL: [Member; 3] = [Member::Codex, Member::Claude, Member::Agy];

impl Member {
    fn key(self) -> &'static str {
        match self {
            Self::Codex => "codex",
            Self::Claude => "claude",
            Self::Agy => "agy",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Codex => "Codex",
            Self::Claude => "Claude",
            Self::Agy => "Gemini",
        }
    }

    fn parse(key: &str) -> Option<Self> {
        ALL.into_iter().find(|m| m.key() == key)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    binary: PathBuf,
    owner_user_id: i64,
    chat_ids: Vec<i64>,
}

impl Settings {
    fn allowed(&self, config: &Config, chat: i64, user: Option<i64>) -> bool {
        user == Some(self.owner_user_id)
            && config.telegram.owner_user_ids.contains(&self.owner_user_id)
            && config.telegram.is_allowed(chat)
            && self.chat_ids.contains(&chat)
            && (chat == self.owner_user_id
                || groups::chat_kind(config, chat) == groups::ChatKind::PrivateGroup)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct Scope {
    chat: i64,
    topic: Option<i64>,
}

#[derive(Clone)]
struct Assignment {
    question: String,
    source: Option<String>,
    author: Author,
    /// The request as its owner sees it, before and during the review.
    about: String,
    /// What precedes a question drafted by the room's model.
    draft: Option<String>,
}

#[derive(Clone, Debug)]
enum Author {
    Question,
    Model(String),
    Unknown,
    Chosen(Option<Member>),
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Session {
    id: String,
    members: Vec<Member>,
    models: Vec<(String, String)>,
    writer: Member,
}

#[derive(Clone)]
enum Action {
    Request(Box<IncomingMessage>, String),
    /// `/council` in the room of the running review, with a new question?
    Status(bool),

    // These need the question or a fresh check, so they stay in memory and
    // belong to the one message that offers them.
    Draft,
    Review(Arc<Assignment>),
    Identify(Arc<Assignment>, Option<Member>),
    Writer(Arc<Assignment>, round::Plan, Member),
    Start(Arc<Assignment>, round::Plan, Member),
    Cancel,

    // These say all there is to know in the button itself, so they work
    // for as long as the message exists, also after a restart.
    Open(String),
    File(view::Document, Member, String),
    Continue(Member, u64, String),
    /// The same calls, but once a usage limit resets at this time.
    Later(Member, u64, u64, String),
    CallOff(String),
    Stop(u64),
    StopNow(u64),
    KeepRunning(u64),
}

impl Action {
    fn data(&self) -> Option<String> {
        Some(match self {
            Self::Open(id) => format!("/council open {id}"),
            Self::File(which, by, id) => {
                format!("/council file {} {} {id}", which.key(), by.key())
            }
            Self::Continue(by, calls, id) => {
                format!("/council continue {} {calls} {id}", by.key())
            }
            Self::Later(by, calls, at, id) => {
                format!("/council later {} {calls} {at} {id}", by.key())
            }
            Self::CallOff(id) => format!("/council call-off {id}"),
            Self::Stop(run) => format!("/council stop {run}"),
            Self::StopNow(run) => format!("/council stop-now {run}"),
            Self::KeepRunning(run) => format!("/council keep-running {run}"),
            _ => return None,
        })
    }

    fn parse(args: &str) -> Option<Self> {
        let id = |id: &str| client::valid_id(id).then(|| id.to_owned());
        let words: Vec<_> = args.split(' ').collect();
        Some(match words[..] {
            ["open", session] => Self::Open(id(session)?),
            ["file", which, by, session] => Self::File(
                view::Document::parse(which)?,
                Member::parse(by)?,
                id(session)?,
            ),
            ["continue", by, calls, session] => {
                Self::Continue(Member::parse(by)?, calls.parse().ok()?, id(session)?)
            }
            ["later", by, calls, at, session] => Self::Later(
                Member::parse(by)?,
                calls.parse().ok()?,
                at.parse().ok()?,
                id(session)?,
            ),
            ["call-off", session] => Self::CallOff(id(session)?),
            ["stop", run] => Self::Stop(run.parse().ok()?),
            ["stop-now", run] => Self::StopNow(run.parse().ok()?),
            ["keep-running", run] => Self::KeepRunning(run.parse().ok()?),
            _ => return None,
        })
    }

    /// The running review this press is about.
    fn steers(&self) -> Option<u64> {
        match self {
            Self::Stop(run) | Self::StopNow(run) | Self::KeepRunning(run) => Some(*run),
            _ => None,
        }
    }
}

type Rows = Vec<Vec<(String, Action)>>;

/// The buttons, and the actions among them that only memory can hold.
fn keyboard(rows: Rows, nonce: u64) -> (Vec<Vec<Button>>, Vec<Action>) {
    let mut kept = Vec::new();
    let rows = rows
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|(label, action)| {
                    let data = action.data().unwrap_or_else(|| {
                        kept.push(action);
                        format!("/council choice {nonce} {}", kept.len() - 1)
                    });
                    buttons::choice(&label, &data, false)
                })
                .collect()
        })
        .collect();
    (rows, kept)
}

struct Panel {
    scope: Scope,
    message_id: i64,
    /// Tells this set of choices from an earlier one on the same message, so
    /// a late tap can't approve a plan that replaced the one it was meant for.
    nonce: u64,
    actions: Vec<Action>,
}

struct Job {
    chat: i64,
    drafts: bool,
    stop: watch::Sender<bool>,
    task: JoinHandle<()>,
}

#[derive(Default)]
struct State {
    saved: saved::Saved,
    /// Whether the running review's message asks to confirm the stop.
    asking: bool,
    /// Whether another question came in meanwhile, which it then declines.
    asked: bool,
    /// How long tellm has followed it. Time the computer sleeps through
    /// doesn't count, because the review sleeps then too.
    watched: Duration,
    follower: Option<JoinHandle<()>>,
    /// Continues the reviews that wait for a usage limit.
    watcher: Option<JoinHandle<()>>,
    job: Option<Job>,
    panels: VecDeque<Panel>,
    nonce: u64,
    // Store only ids and actual model names for older replies. Keep one
    // complete answer per room, with the conversation it belongs to, for a
    // review requested without a quote.
    authors: VecDeque<(i64, i64, String)>,
    latest: BTreeMap<i64, (Scope, u64, String, Arc<str>)>,
    // Telegram can redeliver the same typed command or button press.
    seen: VecDeque<(i64, i64)>,
    presses: VecDeque<String>,
}

#[derive(Default)]
pub(super) struct Bridge {
    settings: Option<Settings>,
    /// Where the running review and what is known of earlier ones are kept.
    dir: PathBuf,
    state: Mutex<State>,
    /// Makes the follower of the running review look at it right away.
    wake: Notify,
    closing: watch::Sender<bool>,
}

impl Bridge {
    pub fn load() -> std::result::Result<Arc<Self>, Box<dyn std::error::Error>> {
        let dir = tellm_config::config_dir()?;
        let text = match std::fs::read_to_string(dir.join("council.toml")) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Arc::default()),
            Err(e) => return Err(e.into()),
        };
        let settings: Settings = toml::from_str(&text).map_err(|_| "invalid council.toml")?;
        if !settings.binary.is_absolute()
            || settings.owner_user_id <= 0
            || settings.chat_ids.is_empty()
        {
            return Err(
                "council.toml needs an absolute binary path, owner_user_id and chat_ids".into(),
            );
        }
        Ok(Arc::new(Self {
            settings: Some(settings),
            state: Mutex::new(State {
                saved: saved::Saved::load(&dir),
                ..State::default()
            }),
            dir,
            ..Self::default()
        }))
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Changes what has to survive a restart. If it can't be saved now, that
    /// is tried again.
    fn change<T>(&self, change: impl FnOnce(&mut State) -> T) -> T {
        let mut state = self.state();
        let result = change(&mut state);
        state.saved.store(&self.dir);
        result
    }

    fn files(&self) -> process::Files {
        process::Files::new(&self.dir)
    }

    pub fn allowed(&self, config: &Config, chat: i64, user: Option<i64>) -> bool {
        self.settings
            .as_ref()
            .is_some_and(|s| s.allowed(config, chat, user))
    }

    /// Starts one room or all of them over. A review and its results do not
    /// depend on the conversation, unlike a draft of it, which is dropped.
    /// Returns whether there was one.
    pub fn end_conversation(&self, chat: Option<i64>) -> bool {
        let mut state = self.state();
        let ends = |id| chat.is_none_or(|chat| chat == id);
        state.latest.retain(|id, _| !ends(*id));
        state
            .job
            .as_ref()
            .filter(|job| job.drafts && ends(job.chat) && !job.task.is_finished())
            .is_some_and(|job| !job.stop.send_replace(true))
    }

    /// Ends all of Council's work in a room that lost its access, silently.
    pub fn forget(&self, chat: i64) {
        let mut state = self.state();
        if let Some(job) = state.job.as_ref().filter(|job| job.chat == chat) {
            job.stop.send_replace(true);
        }
        state.panels.retain(|p| p.scope.chat != chat);
        state.authors.retain(|(id, ..)| *id != chat);
        state.latest.remove(&chat);
        let known = state.saved.reviews.len();
        state.saved.reviews.retain(|r| r.scope.chat != chat);
        let mut changed = state.saved.reviews.len() != known;
        if let Some(run) = state.saved.run.as_mut().filter(|r| r.scope.chat == chat) {
            run.quiet = true;
            run.stopped.get_or_insert_with(saved::now);
            self.files().stop(run.pid, false);
            changed = true;
        }
        if changed {
            state.saved.store(&self.dir);
            self.wake.notify_one();
        }
    }

    /// Leaves a running review alone. The next start picks it up again.
    pub async fn shutdown(&self) {
        self.closing.send_replace(true);
        let tasks = {
            let mut state = self.state();
            if state.saved.unsaved {
                state.saved.store(&self.dir);
            }
            if state.saved.run.is_some() {
                log::info!(target: "tellm::council", "the review keeps running without tellm");
            }
            let job = state.job.take().map(|job| {
                job.stop.send_replace(true);
                job.task
            });
            [job, state.follower.take(), state.watcher.take()]
        };
        for mut task in tasks.into_iter().flatten() {
            if tokio::time::timeout(Duration::from_secs(5), &mut task)
                .await
                .is_err()
            {
                task.abort();
            }
        }
    }

    /// Handles the buttons under a running review. Its follower changes the
    /// message, so that only one task ever edits it.
    fn steer(&self, scope: Scope, action: &Action) -> Result<Option<&'static str>> {
        let mut state = self.state();
        let State { saved, asking, .. } = &mut *state;
        let run = saved
            .run
            .as_mut()
            .filter(|r| r.scope == scope && Some(r.started) == action.steers())
            .ok_or(ENDED)?;
        let files = self.files();
        let notice = if run.stopped.is_some() {
            Some("Already stopping.")
        } else if !files.running() {
            Some("The review just ended. Its result is on the way.")
        } else {
            *asking = matches!(action, Action::Stop(_));
            if matches!(action, Action::StopNow(_)) {
                run.stopped = Some(saved::now());
                files.stop(run.pid, false);
                saved.store(&self.dir);
            }
            None
        };
        self.wake.notify_one();
        Ok(notice)
    }

    /// Remembers who wrote a reply of the room's conversation, whoever in a
    /// private group asked for it, so a review gets the answer last seen.
    pub fn track<'a>(
        &'a self,
        chat: i64,
        message: &IncomingMessage,
        conversation: Option<u64>,
        model: &str,
        text: &str,
    ) -> impl FnMut(i64) + use<'a> {
        let scope = Scope {
            chat,
            topic: forum_topic(message),
        };
        let answer = conversation
            .filter(|_| {
                self.settings
                    .as_ref()
                    .is_some_and(|s| s.chat_ids.contains(&chat) && !text.trim().is_empty())
            })
            .map(|conversation| (conversation, model.to_owned(), Arc::<str>::from(text)));
        move |id| {
            if let Some((conversation, model, text)) = &answer {
                let mut state = self.state();
                state.authors.push_back((chat, id, model.clone()));
                if state.authors.len() > 256 {
                    state.authors.pop_front();
                }
                state
                    .latest
                    .insert(chat, (scope, *conversation, model.clone(), text.clone()));
            }
        }
    }
}

struct Context {
    handles: RuntimeHandles,
    scope: Scope,
    /// The room's conversation when the request came in. Only its latest
    /// answer and a draft depend on it.
    conversation: u64,
    /// The bot's message that shows this request. It changes along the way
    /// instead of leaving a trail of messages.
    message: Option<i64>,
    reply_to: Option<i64>,
    stop: watch::Receiver<bool>,
}

impl Context {
    fn bridge(&self) -> &Bridge {
        &self.handles.council
    }

    /// Whether this room may still see anything of Council.
    async fn permitted(&self) -> bool {
        let chat = self.scope.chat;
        if !chat_is_allowed(chat, &self.handles).await {
            return false;
        }
        let config = self.handles.config.lock().await;
        self.bridge()
            .settings
            .as_ref()
            .is_some_and(|s| s.allowed(&config, chat, Some(s.owner_user_id)))
    }

    async fn current(&self) -> bool {
        !*self.stop.borrow() && self.permitted().await
    }

    async fn call(&self, call: client::Call<'_>) -> Result<serde_json::Value> {
        if !self.current().await {
            return Err(DROPPED);
        }
        let settings = self.bridge().settings.as_ref().ok_or(DROPPED)?;
        client::invoke(&settings.binary, call, &mut self.stop.clone()).await
    }

    /// Sends a new message, which notifies the user, unlike an edit.
    async fn send(
        &self,
        text: &str,
        rows: &[Vec<Button>],
    ) -> std::result::Result<Option<i64>, TelegramError> {
        let target = Target {
            chat_id: self.scope.chat,
            reply_to: self.reply_to,
        };
        let telegram = &self.handles.telegram;
        if rows.is_empty() {
            return telegram.send_plain_message(target, text).await;
        }
        let fallback = format!("{text}\n\nButtons unavailable. Open /council to try again.");
        telegram
            .send_buttons_with_fallback(target, text, rows, &fallback)
            .await
    }

    /// Shows the next step of this request in its message.
    async fn show(&mut self, text: &str, rows: Rows) -> Result<()> {
        if !self.current().await {
            return Err(DROPPED);
        }
        let nonce = {
            let mut state = self.bridge().state();
            state.nonce += 1;
            state.nonce
        };
        let (rows, actions) = keyboard(rows, nonce);
        let mut shown = None;
        if let Some(id) = self.message {
            match self
                .handles
                .telegram
                .edit_plain_message(self.scope.chat, id, text, &rows)
                .await
            {
                Ok(()) => shown = Some(id),
                // The message can be deleted or too old to change.
                Err(error) => log::debug!(
                    target: "tellm::council",
                    "editing the request failed error=\"{error}\""
                ),
            }
        }
        if shown.is_none() {
            shown = self.send(text, &rows).await.map_err(|error| {
                log::warn!(target: "tellm::council", "sending failed error=\"{error}\"");
                "Couldn’t show the Council message. Send /council again."
            })?;
        }
        self.message = shown;
        let mut state = self.bridge().state();
        state
            .panels
            .retain(|p| (p.scope.chat, Some(p.message_id)) != (self.scope.chat, shown));
        if let Some(message_id) = shown
            && !actions.is_empty()
        {
            state.panels.push_back(Panel {
                scope: self.scope,
                message_id,
                nonce,
                actions,
            });
            if state.panels.len() > 16 {
                state.panels.pop_front();
            }
        }
        Ok(())
    }

    fn choose(
        &mut self,
        state: &mut State,
        message: &IncomingMessage,
        args: &str,
    ) -> Result<Action> {
        let Some(query) = &message.button_press else {
            let key = (message.chat.id, message.message_id);
            if message.message_id <= 0 || state.seen.contains(&key) {
                return Err("This Council request was already handled.");
            }
            state.seen.push_back(key);
            if state.seen.len() > 256 {
                state.seen.pop_front();
            }
            let here = state
                .saved
                .run
                .as_ref()
                .is_some_and(|r| r.scope == self.scope);
            return Ok(if here {
                Action::Status(!args.is_empty() || message.replied_to_here().is_some())
            } else {
                Action::Request(Box::new(message.clone()), args.into())
            });
        };
        if state.presses.contains(query) {
            return Err("This button press was already handled.");
        }
        state.presses.push_back(query.clone());
        if state.presses.len() > 64 {
            state.presses.pop_front();
        }
        if let Some(action) = Action::parse(args) {
            if matches!(action, Action::Open(_) | Action::CallOff(_)) {
                self.message = Some(message.message_id);
            }
            return Ok(action);
        }
        let (nonce, choice) = args
            .strip_prefix("choice ")
            .and_then(|rest| rest.split_once(' '))
            .and_then(|(nonce, i)| Some((nonce.parse::<u64>().ok()?, i.parse::<usize>().ok()?)))
            .ok_or(EXPIRED)?;
        let index = state
            .panels
            .iter()
            .position(|p| (p.scope, p.message_id) == (self.scope, message.message_id))
            .ok_or(EXPIRED)?;
        // A tap counts for what its message showed, and only once.
        match state.panels[index].nonce {
            shown if nonce < shown => return Err(REPLACED),
            shown if nonce > shown => return Err(EXPIRED),
            _ => {}
        }
        let mut panel = state.panels.remove(index).ok_or(EXPIRED)?;
        if choice >= panel.actions.len() {
            return Err(EXPIRED);
        }
        let action = panel.actions.swap_remove(choice);
        self.message = Some(message.message_id);
        Ok(action)
    }

    async fn run(mut self, action: Action, button: Option<String>) {
        if let Some(query) = button {
            // Stops the button's loading indicator before any slow work.
            let _ = self
                .handles
                .telegram
                .answer_button(&query, None, false)
                .await;
        }
        let result = match action {
            Action::Request(message, args) => self.request(&message, &args).await,
            Action::Status(asked) => self.repost(asked).await,
            Action::Draft => self.draft().await,
            Action::Review(assignment) => self.plan(assignment, None).await,
            Action::Identify(mut assignment, author) => {
                Arc::make_mut(&mut assignment).author = Author::Chosen(author);
                self.plan(assignment, None).await
            }
            Action::Writer(assignment, plan, by) => self.screen(assignment, plan, by, "").await,
            Action::Start(assignment, plan, by) => self.plan(assignment, Some((plan, by))).await,
            Action::Cancel => {
                self.show("Cancelled. Nothing was sent to Council.", vec![])
                    .await
            }
            Action::Open(id) => self.open(&id, "").await,
            Action::File(which, by, id) => self.download(which, by, &id).await,
            Action::Continue(by, calls, id) => self.resume(by, calls, &id, None).await,
            Action::Later(by, calls, at, id) => self.resume(by, calls, &id, Some(at)).await,
            Action::CallOff(id) => self.call_off(&id).await,
            Action::Stop(_) | Action::StopNow(_) | Action::KeepRunning(_) => Ok(()),
        };
        if let Err(note) = result {
            // A request that was dropped says so too, if the room may know.
            self.stop = watch::channel(false).1;
            let _ = self.show(note, vec![]).await;
        }
    }
}

/// What to say when a command starts a new chat. Another model, role or
/// mode clears the room's history too, but says so itself.
pub(super) fn started_over(
    action: &CommandAction,
    chat: i64,
    handles: &RuntimeHandles,
) -> &'static str {
    let new_chat = match action {
        CommandAction::ResetHistory => true,
        CommandAction::AnswerInNewChat => handles.waiting_conversation.is_some(),
        _ => false,
    };
    if !new_chat {
        return super::STARTED_OVER;
    }
    let bridge = &handles.council;
    if bridge.end_conversation(Some(chat)) {
        return NEW_CHAT_NO_DRAFT;
    }
    let state = bridge.state();
    if state
        .saved
        .run
        .as_ref()
        .is_some_and(|r| r.scope.chat == chat)
    {
        NEW_CHAT_RUNNING
    } else {
        super::STARTED_OVER
    }
}

/// A second press cannot race the first past the in-memory offer. Never
/// interpret a button as free text, even when its callback data is stale.
pub(super) async fn handle(message: &IncomingMessage, handles: &RuntimeHandles) -> bool {
    let Some(text) = model_turn::message_text(message) else {
        return false;
    };
    let Some(args) = commands::council_args(text, handles.bot_username.as_deref()) else {
        return false;
    };
    let chat = message.chat.id;
    let user = message.sender_user_id();
    let bridge = &handles.council;
    let config = handles.config.lock().await;
    if !bridge.allowed(&config, chat, user) {
        // The normal router refuses unknown slash commands and stale buttons.
        return false;
    }
    drop(config);
    let kind = if message.button_press.is_some() {
        super::UpdateKind::ButtonPress
    } else {
        super::UpdateKind::Message
    };
    super::log_update_route(message, kind, super::UpdateRoute::Command);
    let access = handles.access.lock().await;
    let allowed = access.is_chat_allowed(chat)
        && access.check_privileged(
            user,
            message.date.try_into().unwrap_or_default(),
            super::now_access_time(),
        ) == crate::access::PrivilegedAccess::Allowed;
    drop(access);
    let scope = Scope {
        chat,
        topic: forum_topic(message),
    };
    let steering = message
        .button_press
        .as_ref()
        .and_then(|_| Action::parse(args))
        .filter(|action| action.steers().is_some());
    let result = if !allowed {
        Err("This Council request is too old. Send it again.")
    } else if let Some(action) = steering {
        bridge.steer(scope, &action)
    } else {
        let conversation = handles
            .rooms
            .lock()
            .await
            .get_or_default(chat)
            .conversation();
        let (stop, rx) = watch::channel(false);
        let mut ctx = Context {
            handles: handles.clone(),
            scope,
            conversation,
            message: None,
            reply_to: Some(message.message_id),
            stop: rx,
        };
        let mut state = bridge.state();
        if state.job.as_ref().is_some_and(|j| !j.task.is_finished()) {
            Err(BUSY)
        } else {
            match ctx.choose(&mut state, message, args) {
                Ok(action) => {
                    let drafts = matches!(action, Action::Draft);
                    let task = tokio::spawn(ctx.run(action, message.button_press.clone()));
                    state.job = Some(Job {
                        chat,
                        drafts,
                        stop,
                        task,
                    });
                    return true;
                }
                Err(note) => Err(note),
            }
        }
    };
    let note = match result {
        Ok(note) => note,
        Err(note) => Some(note),
    };
    if let Some(query) = &message.button_press {
        let _ = handles.telegram.answer_button(query, note, false).await;
    } else if let Some(note) = note
        && chat_is_allowed(chat, handles).await
    {
        let _ = handles.telegram.send_message(chat, note).await;
    }
    true
}
