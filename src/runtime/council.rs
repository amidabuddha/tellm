//! Private Telegram front end for the separately installed Council CLI.
//! The sole entry point is an explicit request by the configured user.
//! Authorization, draft approval, participant selection and follow-ups are
//! handled here, never by a model or by parsing the text of its answers.
mod client;
mod input;
mod round;
#[cfg(all(test, unix))]
mod tests;
mod view;

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Deserialize;
use tellm_config::Config;
use tellm_telegram::{IncomingMessage, Target};
use tokio::sync::watch;
use tokio::task::JoinHandle;

use super::{CommandAction, RuntimeHandles, chat_is_allowed, forum_topic, remove_buttons};
use crate::{buttons, commands, groups, model_turn};

const EXPIRED: &str = "This Council choice has expired.";
const STOPPED: &str = "Started a new chat and stopped the running Council request. Council keeps any replies it already saved on the Mac.";
const BUSY: &str = "Council is busy. Wait for the current request to finish.";
const HELP: &str = "Ask independently with /council QUESTION. Reply with /council to have an answer or text document reviewed.

/council review uses the last answer.
/council full QUESTION or a reply with /council full previews a full review. Choose who writes the synthesis to approve it. Use /council full alone to continue the latest session.
/council brief TASK asks the room model to draft a question from the chat for approval (one request).
/council status checks availability and lets you pause a member.
/council show [ID] reopens the review with Council’s suggested next step and call estimate.";
const PANEL_LIFE: Duration = Duration::from_secs(30 * 60);

type Result<T> = std::result::Result<T, &'static str>;

#[derive(Debug, Deserialize, Clone, Copy, PartialEq, Eq, Ord, PartialOrd)]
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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Scope {
    chat: i64,
    topic: Option<i64>,
}

#[derive(Clone)]
struct Assignment {
    question: String,
    source: Option<String>,
    author: Author,
    draft: bool,
    full: bool,
}

#[derive(Clone, Debug)]
enum Author {
    Question,
    Model(String),
    Unknown,
    Chosen(Option<Member>),
}

#[derive(Clone)]
struct Session {
    id: String,
    members: Vec<Member>,
    models: Vec<(String, String)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Step {
    Discuss,
    Defend,
    Reassess,
    Resume,
    Synthesize(Member),
    Full(Member),
}

#[derive(Clone)]
enum Action {
    Request(Box<IncomingMessage>, String),
    Draft,
    Review(Arc<Assignment>),
    FullReview(Arc<Assignment>),
    Status,
    Identify(Arc<Assignment>, Option<Member>),
    Recheck(Arc<Assignment>),
    Availability(Member, bool),
    Start(Arc<Assignment>, round::Plan, Option<Member>),
    Show(Session),
    Options(Session),
    Continue(Session, view::Offer),
    Reveal(Session),
    Cancel,
}

struct Panel {
    scope: Scope,
    message_id: i64,
    opened: Instant,
    actions: Vec<Action>,
}

struct Job {
    chat: i64,
    stop: watch::Sender<bool>,
    task: JoinHandle<()>,
}

#[derive(Default)]
struct State {
    job: Option<Job>,
    panels: VecDeque<Panel>,
    sessions: VecDeque<(Scope, Session)>,
    // Store only ids and actual model names for older replies. Keep one
    // complete answer per room, with the conversation it belongs to, for a
    // review requested without a quote.
    authors: VecDeque<(i64, i64, String)>,
    latest: BTreeMap<i64, (Scope, u64, String, Arc<str>)>,
    limited: BTreeMap<Member, Instant>,
    // Telegram can redeliver the same update. Only fresh typed commands
    // need a replay guard. Buttons already consume a single-use panel.
    seen: VecDeque<(i64, i64)>,
}

#[derive(Default)]
pub(super) struct Bridge {
    settings: Option<Settings>,
    state: Mutex<State>,
}

impl Bridge {
    pub fn load() -> std::result::Result<Arc<Self>, Box<dyn std::error::Error>> {
        let path = tellm_config::config_dir()?.join("council.toml");
        let text = match std::fs::read_to_string(path) {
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
            ..Self::default()
        }))
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn allowed(&self, config: &Config, chat: i64, user: Option<i64>) -> bool {
        self.settings
            .as_ref()
            .is_some_and(|s| s.allowed(config, chat, user))
    }

    /// Whether this stopped a request that was still running.
    fn end_conversation(&self, chat: i64) -> bool {
        // Keep only the author index so replying to a specific old message
        // still identifies the writer.
        self.clear(Some(chat), true)
    }

    pub fn forget(&self, chat: Option<i64>) {
        self.clear(chat, false);
    }

    fn clear(&self, chat: Option<i64>, keep_authors: bool) -> bool {
        let mut state = self.state();
        let remove = |id| chat.is_none_or(|chat| chat == id);
        let mut stopped = false;
        if let Some(job) = &state.job
            && remove(job.chat)
        {
            stopped = !job.stop.send_replace(true) && !job.task.is_finished();
        }
        state.panels.retain(|p| !remove(p.scope.chat));
        state.sessions.retain(|(scope, _)| !remove(scope.chat));
        if !keep_authors {
            state.authors.retain(|(id, ..)| !remove(*id));
        }
        state.latest.retain(|id, _| !remove(*id));
        stopped
    }

    pub async fn shutdown(&self) {
        self.forget(None);
        let job = self.state().job.take();
        if let Some(job) = job {
            let _ = job.task.await;
        }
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
    /// answer depends on it. A round goes on when the room changes its
    /// model, role or mode, and ends through `stop`.
    conversation: u64,
    reply_to: i64,
    stop: watch::Receiver<bool>,
}

impl Context {
    fn bridge(&self) -> &Bridge {
        &self.handles.council
    }

    fn target(&self) -> Target {
        Target::reply(self.scope.chat, self.reply_to)
    }

    async fn current(&self) -> bool {
        let chat = self.scope.chat;
        if *self.stop.borrow() || !chat_is_allowed(chat, &self.handles).await {
            return false;
        }
        let config = self.handles.config.lock().await;
        self.bridge()
            .settings
            .as_ref()
            .is_some_and(|s| s.allowed(&config, chat, Some(s.owner_user_id)))
    }

    async fn call(&self, call: client::Call<'_>) -> Result<client::Output> {
        if !self.current().await {
            return Err(EXPIRED);
        }
        let settings = self.bridge().settings.as_ref().ok_or(EXPIRED)?;
        client::invoke(&settings.binary, call, &mut self.stop.clone()).await
    }

    async fn say(&self, text: &str) -> Result<()> {
        if !self.current().await {
            return Err(EXPIRED);
        }
        let mut stop = self.stop.clone();
        tokio::select! {
            biased;
            _ = stop.changed() => Err(EXPIRED),
            result = self.handles.telegram.send_message(self.target(), text) =>
                result.map_err(|_| "Council delivery failed. Use /council show to recover a saved round."),
        }
    }

    async fn panel(&self, text: &str, choices: Vec<(String, Action)>) -> Result<()> {
        if !self.current().await {
            return Err(EXPIRED);
        }
        let mut actions = Vec::new();
        let rows = choices
            .into_iter()
            .enumerate()
            .map(|(i, (label, action))| {
                actions.push(action);
                vec![buttons::choice(
                    &label,
                    &format!("/council choice {i}"),
                    false,
                )]
            })
            .collect::<Vec<_>>();
        let mut stop = self.stop.clone();
        let fallback = format!("{text}\nButtons unavailable. No further calls made.");
        let sent = tokio::select! {
            biased;
            _ = stop.changed() => return Err(EXPIRED),
            result = self.handles.telegram.send_buttons_with_fallback(self.target(), text, &rows,
                &fallback) => result,
        };
        if let Some(message_id) = sent.map_err(|_| "Could not send Council choices.")?
            && self.current().await
        {
            let mut state = self.bridge().state();
            if *self.stop.borrow() {
                return Err(EXPIRED);
            }
            state
                .panels
                .retain(|p| p.scope != self.scope && p.opened.elapsed() < PANEL_LIFE);
            state.panels.push_back(Panel {
                scope: self.scope,
                message_id,
                opened: Instant::now(),
                actions,
            });
            if state.panels.len() > 16 {
                state.panels.pop_front();
            }
        }
        Ok(())
    }

    fn choose(&self, state: &mut State, message: &IncomingMessage, args: &str) -> Result<Action> {
        if message.button_press.is_some() {
            let choice = args
                .strip_prefix("choice ")
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or(EXPIRED)?;
            let index = state
                .panels
                .iter()
                .position(|p| {
                    p.scope == self.scope
                        && p.message_id == message.message_id
                        && p.opened.elapsed() < PANEL_LIFE
                })
                .ok_or(EXPIRED)?;
            let action = state.panels[index]
                .actions
                .get(choice)
                .cloned()
                .ok_or(EXPIRED)?;
            state.panels.remove(index);
            return Ok(action);
        }
        let key = (message.chat.id, message.message_id);
        if message.message_id <= 0 || state.seen.contains(&key) {
            return Err("This Council request was already handled.");
        }
        state.seen.push_back(key);
        if state.seen.len() > 256 {
            state.seen.pop_front();
        }
        if args.starts_with("choice ") {
            return Err(EXPIRED);
        }
        let continue_last = args == "full"
            && message.replied_to().is_none()
            && !model_turn::has_any_attachment(message);
        if continue_last || args == "show" || args.starts_with("show ") {
            let id = args.strip_prefix("show ").map(str::trim);
            return state
                .sessions
                .iter()
                .rev()
                .find(|(scope, session)| {
                    *scope == self.scope && id.is_none_or(|id| id == session.id)
                })
                .map(|(_, session)| {
                    if continue_last {
                        Action::Options(session.clone())
                    } else {
                        Action::Show(session.clone())
                    }
                })
                .ok_or("No such Council session here since the last /new.");
        }
        if args == "review"
            && message.replied_to().is_none()
            && !model_turn::has_any_attachment(message)
        {
            let assignment = self
                .latest(state)
                .ok_or("Reply to the answer you want reviewed. I have no recent answer here.")?;
            return Ok(Action::Review(assignment));
        }
        Ok(Action::Request(Box::new(message.clone()), args.into()))
    }

    async fn run(self, action: Action, button: Option<String>) {
        if let Some(query) = button {
            let _ = self
                .handles
                .telegram
                .answer_button(&query, None, false)
                .await;
            remove_buttons(self.scope.chat, self.reply_to, &self.handles).await;
        }
        let result = match action {
            Action::Request(message, args) => self.request(&message, &args).await,
            Action::Draft => self.draft("").await,
            Action::Review(assignment) => self.plan(assignment, round::Consent::Direct).await,
            Action::FullReview(mut assignment) => {
                Arc::make_mut(&mut assignment).full = true;
                self.plan(assignment, round::Consent::Preview).await
            }
            Action::Status => self.availability(None).await,
            Action::Identify(mut assignment, author) => {
                Arc::make_mut(&mut assignment).author = Author::Chosen(author);
                self.plan(assignment, round::Consent::Preview).await
            }
            Action::Recheck(assignment) => self.plan(assignment, round::Consent::Preview).await,
            Action::Start(assignment, plan, by) => {
                self.plan(assignment, round::Consent::Approved(plan, by))
                    .await
            }
            Action::Availability(member, pause) => self.availability(Some((member, pause))).await,
            Action::Cancel => Ok(()),
            other => self.follow_up(other).await,
        };
        if let Err(message) = result {
            let _ = self.say(message).await;
        }
    }
}

/// Ends Council's work here when the command starts a new chat, and returns
/// what to say about that chat. Another model, role or mode clears the
/// room's history too, but no round depends on them and its calls are
/// already spent.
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
    if new_chat && handles.council.end_conversation(chat) {
        STOPPED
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
    let result = if !allowed {
        Err("This Council request is too old. Send it again.")
    } else {
        let conversation = handles
            .rooms
            .lock()
            .await
            .get_or_default(chat)
            .conversation();
        let scope = Scope {
            chat,
            topic: forum_topic(message),
        };
        let (stop, rx) = watch::channel(false);
        let ctx = Context {
            handles: handles.clone(),
            scope,
            conversation,
            reply_to: message.message_id,
            stop: rx,
        };
        let mut state = bridge.state();
        if state.job.as_ref().is_some_and(|j| !j.task.is_finished()) {
            Err(BUSY)
        } else {
            ctx.choose(&mut state, message, args).map(|action| {
                let task = tokio::spawn(ctx.run(action, message.button_press.clone()));
                state.job = Some(Job { chat, stop, task });
            })
        }
    };
    if let Err(note) = result {
        if let Some(query) = &message.button_press {
            let _ = handles
                .telegram
                .answer_button(query, Some(note), false)
                .await;
        } else if chat_is_allowed(chat, handles).await {
            let _ = handles.telegram.send_message(chat, note).await;
        }
    }
    true
}
