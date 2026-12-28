#[cfg(feature = "council")]
mod council;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant as StdInstant, SystemTime, UNIX_EPOCH};

use tellm_config::{Access, ChatConfig, Config, ModelConfig, WireFormat, secrets};
use tellm_core::{ChatRequest, ChatResponse, ContentPart};
use tellm_telegram::{
    CommandScope, IncomingMessage, PollConflict, Target, Telegram, TelegramError,
};
use tokio::sync::{Mutex, Notify, mpsc, oneshot};
use tokio::task::{JoinHandle, spawn_blocking};
use tokio::time::{sleep, timeout};

use crate::access::{
    AccessConfig, AccessControl, AccessTime, ChatAccess, MAX_FAILED_PAIRINGS_PER_PROCESS,
    PAIRING_CODE_TTL, PairingAttempt,
};
use crate::attachments;
use crate::buttons;
use crate::commands::{self, CommandAction, CommandContext, CommandReject, KnownCommand, Route};
use crate::cost;
use crate::groups::{self, ChatKind};
use crate::memory::{self, ConversationMemory};
use crate::menu;
use crate::model_turn::{self, ChatShare, PreparedChatRequest};
use crate::ollama;
use crate::pause::{self, Pause};
use crate::persistence::{self, Persistence};
use crate::prompts::{self, Prompt};
use crate::research;
use crate::rooms::{self, Asked, ChatMode, RoomState, RoomStates, SummaryOffer};
use crate::summary::{self, FullChat, Stopped, Waits};
use crate::window::{self, Window};

const LONG_POLL_TIMEOUT_S: u32 = 20;
const POLL_BACKOFF_INITIAL: Duration = Duration::from_secs(2);
const POLL_BACKOFF_MAX: Duration = Duration::from_secs(30);
const GET_UPDATES_FAILURE_LOG_INTERVAL: Duration = Duration::from_secs(30);
const CHAT_QUEUE_SIZE: usize = 32;
const CHAT_TASK_IDLE_TIMEOUT: Duration = Duration::from_secs(10 * 60);
/// How long the worker waits for an album's next item before treating the
/// album as complete. Telegram creates an album's messages together, so the
/// items reach the queue back to back; the wait only bounds a straggler.
const ALBUM_SETTLE: Duration = Duration::from_secs(1);
/// Telegram's album size limit (sendMediaGroup takes 2-10 items).
const MAX_ALBUM_ITEMS: usize = 10;
/// A text message at least this long, in UTF-16 code units as Telegram
/// counts text, may be a part of a long text that a Telegram app split into
/// several messages. The apps cut near the message length limit (checked
/// 2026-11-28 against their source): Telegram Desktop at the best break in
/// the second half of its limit, 4,096 or 8,192 with Premium (lib_ui
/// `TextUtilities::CutPart`, tdesktop `data_premium_limits.cpp`); Android
/// at most 300 characters before 4,096
/// (`ChatActivityEnterView.processSendingText`); iOS at the last line break
/// or full stop before 4,096 (`breakChatInputText`). So every part but the
/// last is longer than 2,048, unless iOS found no line break or full stop in
/// the second half. Nobody types this much and sends again within
/// [`SPLIT_TEXT_GAP_S`], and shorter messages never wait.
const SPLIT_TEXT_MIN_PART: usize = 2_000;
/// How long the worker waits for the next part of a split text, and the
/// largest gap between two parts' Telegram timestamps (whole seconds). The
/// app sends the parts back to back; the timestamps keep messages that only
/// queued up together while the room was busy from joining.
const SPLIT_TEXT_GAP_S: u64 = 2;
const TYPING_INTERVAL: Duration = Duration::from_secs(4);
const TERMINAL_SECRET_PROMPT_TIMEOUT: Duration = Duration::from_secs(5 * 60);
static NEXT_CHAT_WORKER_ID: AtomicU64 = AtomicU64::new(1);

pub struct Runtime {
    telegram: Telegram,
    config: Arc<Mutex<Config>>,
    rooms: Arc<Mutex<RoomStates>>,
    access: Arc<Mutex<AccessControl>>,
    terminal_prompts: TerminalSecretPrompts,
    terminal_rx: mpsc::Receiver<TerminalCommand>,
    shutdown_tx: mpsc::Sender<ShutdownReason>,
    shutdown_rx: mpsc::Receiver<ShutdownReason>,
}

#[derive(Clone)]
struct RuntimeHandles {
    #[cfg(feature = "council")]
    council: Arc<council::Bridge>,
    telegram: Telegram,
    config: Arc<Mutex<Config>>,
    rooms: Arc<Mutex<RoomStates>>,
    access: Arc<Mutex<AccessControl>>,
    terminal_prompts: TerminalSecretPrompts,
    bot_username: Option<String>,
    /// The bot's own user id, from getMe, to tell replies to its messages.
    bot_user_id: Option<i64>,
    /// Whether the bot's privacy mode is on, from getMe: then groups where
    /// it isn't an admin send it only commands and replies to it.
    privacy_mode: Option<bool>,
    shutdown_tx: mpsc::Sender<ShutdownReason>,
    persistence: Persistence,
    /// The owner's saved facts, memory.md in the config directory.
    memory_file: Arc<Path>,
    workers: WorkerRegistry,
    queue_full_notices: Arc<StdMutex<BTreeSet<i64>>>,
    /// The command menus tellm last set, so an unchanged one isn't sent
    /// again.
    menus: MenuCache,
    /// Sends one request to a model: [`provider_dispatcher`] in production,
    /// mock providers in tests.
    dispatch: Dispatcher,
    window: WindowLookup,
    /// The conversation a full chat's waiting message belongs to. Bind
    /// both the choice and the replay to it across Telegram round trips.
    waiting_conversation: Option<u64>,
    /// Reads and writes secrets through the secret facade (mockable in tests).
    secrets: RuntimeSecrets,
    /// Monotonic counter incremented under the `rooms` lock on terminal
    /// `reset`, suppressing unstarted retries for pre-reset sends without
    /// cancelling chat workers or reordering queued Telegram commands.
    reset_epoch: Arc<tokio::sync::watch::Sender<u64>>,
    #[cfg(test)]
    worker_hooks: Arc<WorkerTestHooks>,
}

type SecretExistsFn = Arc<dyn Fn(&str) -> bool + Send + Sync>;
type SetSecretFn =
    Arc<dyn Fn(&str, &str) -> Result<Option<secrets::SecretDestination>, String> + Send + Sync>;

#[derive(Clone)]
struct RuntimeSecrets {
    has_secret: SecretExistsFn,
    set_nonempty: SetSecretFn,
}

impl Default for RuntimeSecrets {
    fn default() -> Self {
        Self {
            has_secret: Arc::new(|name| secrets::get(name).is_some()),
            set_nonempty: Arc::new(|name, value| {
                secrets::set_nonempty(name, value).map_err(|error| error.to_string())
            }),
        }
    }
}

#[cfg(test)]
struct TestBarrier {
    reached: tokio::sync::Notify,
    release: tokio::sync::Notify,
    arrived: AtomicBool,
    released: AtomicBool,
}

#[cfg(test)]
impl TestBarrier {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            reached: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
            arrived: AtomicBool::new(false),
            released: AtomicBool::new(false),
        })
    }

    async fn arrive_and_wait(&self) {
        self.arrived.store(true, Ordering::Release);
        self.reached.notify_waiters();
        while !self.released.load(Ordering::Acquire) {
            let notified = self.release.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.released.load(Ordering::Acquire) {
                break;
            }
            notified.await;
        }
    }

    async fn wait_until_arrived(&self) {
        while !self.arrived.load(Ordering::Acquire) {
            let notified = self.reached.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.arrived.load(Ordering::Acquire) {
                break;
            }
            notified.await;
        }
    }

    fn release(&self) {
        self.released.store(true, Ordering::Release);
        self.release.notify_waiters();
    }
}

#[cfg(test)]
struct WorkerTestHooks {
    idle_timeout: Duration,
    usage_retry_every: Duration,
    before_idle_close: StdMutex<Option<Arc<TestBarrier>>>,
}

#[cfg(test)]
impl Default for WorkerTestHooks {
    fn default() -> Self {
        Self {
            idle_timeout: CHAT_TASK_IDLE_TIMEOUT,
            usage_retry_every: pause::RETRY_EVERY,
            before_idle_close: StdMutex::new(None),
        }
    }
}

#[cfg(test)]
impl WorkerTestHooks {
    fn with_timeouts(idle_timeout: Duration, usage_retry_every: Duration) -> Arc<Self> {
        Arc::new(Self {
            idle_timeout,
            usage_retry_every,
            before_idle_close: StdMutex::new(None),
        })
    }

    fn arm_before_idle_close(&self, barrier: Arc<TestBarrier>) {
        *self.before_idle_close.lock().unwrap() = Some(barrier);
    }

    fn take_before_idle_close(&self) -> Option<Arc<TestBarrier>> {
        self.before_idle_close.lock().unwrap().take()
    }
}

/// Each scope's command list as tellm last set it: (name, description).
type MenuCache = Arc<StdMutex<BTreeMap<CommandScope, Vec<(String, String)>>>>;

/// A model request in flight, owned so that research calls can run as tasks.
type ModelReply = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<ChatResponse, model_turn::TurnError>> + Send>,
>;
type Dispatcher = Arc<
    dyn Fn(ModelConfig, ChatRequest, tokio::sync::watch::Receiver<u64>) -> ModelReply + Send + Sync,
>;

/// Sends requests to the providers themselves.
fn provider_dispatcher() -> Dispatcher {
    Arc::new(|model, request, reset| {
        Box::pin(async move { model_turn::dispatch_provider(&model, &request, reset).await })
    })
}

type WindowReply =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<Option<Window>, String>> + Send>>;
type WindowLookup = Arc<dyn Fn(ModelConfig, bool) -> WindowReply + Send + Sync>;

/// Finds out how much a model takes in at once, which may load a local one.
fn window_lookup() -> WindowLookup {
    Arc::new(|model, needs_vision| Box::pin(async move { window::of(&model, needs_vision).await }))
}

/// Reject unsupported local requests before the lookup can start a server.
/// Checking vision needs the server, but precedes loading the model.
async fn request_window(
    prepared: &PreparedChatRequest,
    handles: &RuntimeHandles,
) -> Result<Option<Window>, String> {
    let model = &prepared.model_config;
    let mut needs_vision = false;
    if model.wire_format == WireFormat::Compat
        && model.base_url.as_deref().is_some_and(ollama::is_local)
    {
        let request = &prepared.request;
        tellm_compat::validate_supported(request).map_err(|error| error.to_string())?;
        ollama::check_images(&request.input).map_err(|error| error.to_string())?;
        needs_vision = request
            .input
            .iter()
            .any(|part| matches!(part, ContentPart::Image { .. }));
    }
    (handles.window)(model.clone(), needs_vision).await
}

/// The forum topic a message was sent in. A message in a forum's General
/// topic, or in a group without topics, has none; a reply's thread id
/// doesn't count.
fn forum_topic(message: &IncomingMessage) -> Option<i64> {
    message
        .message_thread_id
        .filter(|_| message.is_topic_message)
}

/// The dispatcher as the plain function [`research::complete_turn`] takes.
fn dispatch_fn(
    handles: &RuntimeHandles,
) -> impl Fn(ModelConfig, ChatRequest) -> ModelReply + Clone + Send + 'static {
    let dispatch = handles.dispatch.clone();
    // Subscribe before complete_turn checks the generation. Every request
    // of this turn, including parallel research and provider-internal
    // continuations, observes the same reset boundary.
    let reset = handles.reset_epoch.subscribe();
    move |model, request| dispatch(model, request, reset.clone())
}

impl RuntimeHandles {
    /// The handles to answer `message` with: for a message in a forum topic,
    /// everything sent to its chat goes to that topic.
    fn for_message(&self, message: &IncomingMessage) -> Self {
        let mut handles = self.clone();
        if let Some(topic_id) = forum_topic(message) {
            handles.telegram = self.telegram.in_topic(message.chat.id, topic_id);
        }
        handles
    }

    fn bot(&self) -> groups::Bot<'_> {
        groups::Bot {
            user_id: self.bot_user_id,
            username: self.bot_username.as_deref(),
        }
    }

    /// Clears every room's in-memory history and bumps `reset_epoch` while
    /// holding the `rooms` lock so any pre-reset delivery subscribed under
    /// that lock immediately suppresses unstarted retries.
    async fn reset_all_histories(&self) {
        let mut rooms = self.rooms.lock().await;
        rooms.reset_all_history();
        #[cfg(feature = "council")]
        self.council.forget(None);
        self.reset_epoch
            .send_modify(|epoch| *epoch = epoch.wrapping_add(1));
    }
}

#[derive(Clone)]
struct ChatInbox {
    state: Arc<StdMutex<ChatInboxState>>,
    notify: Arc<Notify>,
}

struct ChatInboxState {
    queue: VecDeque<IncomingMessage>,
    /// Messages queued for the worker that it hasn't started handling yet,
    /// including one read ahead while gathering an album or a split text.
    waiting: usize,
    /// `true` while this inbox's worker owns the chat. Cleared atomically
    /// under this mutex when the worker retires on an empty queue or exits.
    worker_active: bool,
}

#[derive(Debug)]
enum EnqueueError {
    Full,
    Closed(Box<IncomingMessage>),
}

impl ChatInbox {
    fn new(initial: Option<IncomingMessage>) -> Self {
        let mut queue = VecDeque::new();
        let mut waiting = 0;
        if let Some(message) = initial {
            queue.push_back(message);
            waiting = 1;
        }
        Self {
            state: Arc::new(StdMutex::new(ChatInboxState {
                queue,
                waiting,
                worker_active: true,
            })),
            notify: Arc::new(Notify::new()),
        }
    }

    fn try_enqueue(&self, message: IncomingMessage) -> Result<(), EnqueueError> {
        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !state.worker_active {
                return Err(EnqueueError::Closed(Box::new(message)));
            }
            if state.queue.len() >= CHAT_QUEUE_SIZE {
                return Err(EnqueueError::Full);
            }
            state.queue.push_back(message);
            state.waiting = state.waiting.saturating_add(1);
        }
        self.notify.notify_one();
        Ok(())
    }

    /// Atomically retires the worker if and only if no message is queued.
    fn try_retire_if_empty(&self) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.queue.is_empty() {
            state.worker_active = false;
            true
        } else {
            false
        }
    }

    fn close(&self) {
        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.worker_active = false;
            state.queue.clear();
            state.waiting = 0;
        }
        self.notify.notify_waiters();
    }

    fn consume_waiting(&self, parts: usize) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.waiting = state.waiting.saturating_sub(parts);
    }

    fn waiting_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .waiting
    }

    async fn recv(&self) -> Option<IncomingMessage> {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            // Register before inspecting the queue so a concurrent enqueue
            // cannot miss this waiter.
            notified.as_mut().enable();
            {
                let mut state = self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if let Some(message) = state.queue.pop_front() {
                    return Some(message);
                }
                if !state.worker_active {
                    return None;
                }
            }
            notified.await;
        }
    }
}

struct ChatInboxCloseGuard(ChatInbox);

impl Drop for ChatInboxCloseGuard {
    fn drop(&mut self) {
        self.0.close();
    }
}

trait MessageQueue {
    async fn recv_message(&mut self) -> Option<IncomingMessage>;
}

impl MessageQueue for mpsc::Receiver<IncomingMessage> {
    async fn recv_message(&mut self) -> Option<IncomingMessage> {
        self.recv().await
    }
}

impl MessageQueue for ChatInbox {
    async fn recv_message(&mut self) -> Option<IncomingMessage> {
        self.recv().await
    }
}

struct ChatDispatcher {
    inbox: ChatInbox,
    handle: JoinHandle<()>,
    worker_id: u64,
    cancelled: Arc<AtomicBool>,
    /// Resolves when this worker's task ends, however it ends. A worker
    /// that replaces this one waits for it.
    done: Option<oneshot::Receiver<()>>,
    /// Any earlier workers replaced for this chat that had not yet finished.
    /// Kept so shutdown aborts and joins every live worker task.
    previous: Vec<JoinHandle<()>>,
}

type WorkerRegistry = Arc<StdMutex<BTreeMap<i64, Vec<WorkerRegistration>>>>;

struct WorkerRegistration {
    worker_id: u64,
    cancelled: Arc<AtomicBool>,
    abort_requested: bool,
    abort_handle: Option<tokio::task::AbortHandle>,
    inbox: ChatInbox,
}

struct WorkerRegistryGuard {
    chat_id: i64,
    worker_id: u64,
    workers: WorkerRegistry,
}

impl Drop for WorkerRegistryGuard {
    fn drop(&mut self) {
        remove_worker_registration(&self.workers, self.chat_id, self.worker_id);
    }
}

struct AbortOnDrop(JoinHandle<()>);

impl AbortOnDrop {
    fn abort(&self) {
        self.0.abort();
    }
}

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

struct QueueFullNoticeGuard {
    chat_id: i64,
    pending: Arc<StdMutex<BTreeSet<i64>>>,
}

impl Drop for QueueFullNoticeGuard {
    fn drop(&mut self) {
        self.pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&self.chat_id);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpdateKind {
    Message,
    EditedMessage,
    ButtonPress,
}

impl UpdateKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Message => "message",
            Self::EditedMessage => "edited_message",
            Self::ButtonPress => "callback_query",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpdateRoute {
    Command,
    Model,
    Ignored,
}

impl UpdateRoute {
    fn as_str(self) -> &'static str {
        match self {
            Self::Command => "command",
            Self::Model => "model",
            Self::Ignored => "ignored",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TerminalCommand {
    Reset,
    Shutdown,
}

type TerminalSecretPrompts = Arc<StdMutex<TerminalPromptSlot>>;

/// The one terminal secret prompt that may be waiting, and whether the
/// terminal can still answer it.
#[derive(Default)]
struct TerminalPromptSlot {
    pending: Option<TerminalSecretPrompt>,
    /// Set when the stdin reader stops: at end of input (tellm started
    /// without a terminal, or Ctrl-D) or after `exit`. No prompt can be
    /// answered from then on.
    input_closed: bool,
}

#[derive(Clone)]
struct TerminalSecretPrompt {
    secret_name: String,
    line_tx: mpsc::UnboundedSender<String>,
    /// The room whose worker waits on this prompt; its later messages queue
    /// behind it until the prompt ends.
    chat_id: i64,
    /// Whether that room was already told its messages are waiting.
    wait_notice_sent: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShutdownReason {
    Telegram,
}

#[derive(Debug, Clone)]
struct PollBackoff {
    initial: Duration,
    max: Duration,
    failures: u32,
}

impl PollBackoff {
    fn new(initial: Duration, max: Duration) -> Self {
        Self {
            initial,
            max,
            failures: 0,
        }
    }

    fn reset(&mut self) {
        self.failures = 0;
    }

    fn next_delay(&mut self) -> Duration {
        self.next_delay_with_sample(random_unit_f64())
    }

    /// Exponential backoff `initial * 2^failures` capped at `max`, jittered in
    /// `[0.75 * base, 1.0 * base]` using `sample` in `[0.0, 1.0]`.
    fn next_delay_with_sample(&mut self, sample: f64) -> Duration {
        let shift = self.failures.min(20);
        self.failures = self.failures.saturating_add(1);
        let multiplier = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
        let base = self.initial.saturating_mul(multiplier).min(self.max);
        let factor = 0.75 + 0.25 * sample.clamp(0.0, 1.0);
        Duration::from_secs_f64((base.as_secs_f64() * factor).max(0.001))
    }
}

fn random_unit_f64() -> f64 {
    let mut bytes = [0u8; 8];
    if getrandom::fill(&mut bytes).is_err() {
        return 0.5;
    }
    (u64::from_le_bytes(bytes) >> 11) as f64 / ((1u64 << 53) as f64)
}

#[derive(Debug, PartialEq, Eq)]
enum PollErrorDecision {
    /// Actionable non-recoverable polling failure: exit cleanly and report.
    Stop(String),
    /// Retry `getUpdates` after `delay`, keeping terminal controls & shutdown
    /// responsive during the wait.
    RetryAfter {
        delay: Duration,
        flood_control: bool,
    },
}

fn classify_poll_error(error: &TelegramError, backoff: &mut PollBackoff) -> PollErrorDecision {
    if error.is_unauthorized() {
        return PollErrorDecision::Stop(format!(
            "Telegram rejected the bot token ({error}). It may have been revoked; update it \
             with `tellm secret set {}` and restart tellm.",
            secrets::TELEGRAM_BOT_TOKEN
        ));
    }
    if let Some(conflict) = error.poll_conflict() {
        let reason = match conflict {
            PollConflict::Webhook => format!(
                "Telegram polling conflict ({error}): a webhook is active for this bot token. \
                 Delete the webhook (Telegram Bot API deleteWebhook) or remove the webhook \
                 integration before running tellm."
            ),
            PollConflict::OtherPoller => format!(
                "Telegram polling conflict ({error}): another tellm instance or bot process is \
                 polling with this bot token. Stop the other instance (or wait for its poll \
                 lease to expire) and restart tellm."
            ),
            PollConflict::Unknown => format!(
                "Telegram polling conflict ({error}): either another process is polling with \
                 this bot token or a webhook is configured for it. Stop any other poller and \
                 ensure no webhook is active, then restart tellm."
            ),
        };
        return PollErrorDecision::Stop(reason);
    }
    if let Some(wait) = error.retry_after() {
        return PollErrorDecision::RetryAfter {
            delay: wait,
            flood_control: true,
        };
    }
    PollErrorDecision::RetryAfter {
        delay: backoff.next_delay(),
        flood_control: false,
    }
}

#[derive(Debug, Default)]
struct GetUpdatesLogState {
    consecutive_failures: u64,
    started_at: Option<StdInstant>,
    last_reported_at: Option<StdInstant>,
    last_reported_failure: u64,
    last_error: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GetUpdatesFailureReport {
    consecutive_failures: u64,
    elapsed: Duration,
    suppressed: u64,
    first: bool,
    error_changed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GetUpdatesRecovery {
    failures: u64,
    downtime: Duration,
}

impl GetUpdatesLogState {
    fn record_failure(&mut self, error: &str, now: StdInstant) -> Option<GetUpdatesFailureReport> {
        self.consecutive_failures += 1;
        let started_at = *self.started_at.get_or_insert(now);
        let first = self.consecutive_failures == 1;
        let error_changed = !first && self.last_error.as_deref() != Some(error);
        let report_interval_elapsed = self.last_reported_at.is_some_and(|last_reported| {
            now.duration_since(last_reported) >= GET_UPDATES_FAILURE_LOG_INTERVAL
        });
        self.last_error = Some(error.to_string());

        if !first && !error_changed && !report_interval_elapsed {
            return None;
        }

        let suppressed = self
            .consecutive_failures
            .saturating_sub(self.last_reported_failure)
            .saturating_sub(1);
        self.last_reported_at = Some(now);
        self.last_reported_failure = self.consecutive_failures;
        Some(GetUpdatesFailureReport {
            consecutive_failures: self.consecutive_failures,
            elapsed: now.duration_since(started_at),
            suppressed,
            first,
            error_changed,
        })
    }

    fn record_success(&mut self, now: StdInstant) -> Option<GetUpdatesRecovery> {
        if self.consecutive_failures == 0 {
            return None;
        }

        let recovery = GetUpdatesRecovery {
            failures: self.consecutive_failures,
            downtime: self
                .started_at
                .map_or(Duration::ZERO, |started_at| now.duration_since(started_at)),
        };
        *self = Self::default();
        Some(recovery)
    }
}

impl Runtime {
    pub fn new(config: Config) -> Result<Self, Box<dyn std::error::Error>> {
        let token = secrets::get(secrets::TELEGRAM_BOT_TOKEN).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "missing Telegram bot token secret \"{}\"",
                    secrets::TELEGRAM_BOT_TOKEN
                ),
            )
        })?;
        let room_settings = rooms::load_settings()?;
        let access = AccessControl::new(AccessConfig::from_config(&config));
        model_turn::warm_configured_provider_secrets(&config);
        print_startup_notice(access.startup_notice());

        let (shutdown_tx, shutdown_rx) = mpsc::channel(4);
        let terminal_prompts = Arc::default();

        Ok(Self {
            telegram: Telegram::new(token),
            config: Arc::new(Mutex::new(config)),
            rooms: Arc::new(Mutex::new(RoomStates::from_settings(room_settings))),
            access: Arc::new(Mutex::new(access)),
            terminal_prompts: Arc::clone(&terminal_prompts),
            terminal_rx: spawn_terminal_controls(terminal_prompts),
            shutdown_tx,
            shutdown_rx,
        })
    }

    pub async fn run(mut self) -> Result<(), Box<dyn std::error::Error>> {
        let _ollama_cleanup = ollama::CleanupGuard;
        let bot = self.telegram.get_me().await?;
        let bot_username = bot.username;
        if let Some(username) = &bot_username {
            log::info!(
                target: "tellm",
                "version={} bot=@{username} status=running terminal_commands=reset,exit,quit",
                env!("CARGO_PKG_VERSION"),
            );
        } else {
            log::info!(
                target: "tellm",
                "version={} status=running terminal_commands=reset,exit,quit",
                env!("CARGO_PKG_VERSION"),
            );
        }

        if bot.can_read_all_group_messages == Some(false) {
            let config = self.config.lock().await;
            print_group_privacy_hints(&allowed_group_chat_ids(&AccessConfig::from_config(&config)));
        }

        let workers = Arc::new(StdMutex::new(BTreeMap::new()));
        let (persistence, persistence_thread) = persistence::spawn()?;
        let handles = RuntimeHandles {
            telegram: self.telegram.clone(),
            config: Arc::clone(&self.config),
            rooms: Arc::clone(&self.rooms),
            access: Arc::clone(&self.access),
            terminal_prompts: Arc::clone(&self.terminal_prompts),
            bot_username,
            bot_user_id: Some(bot.id),
            privacy_mode: bot.can_read_all_group_messages.map(|reads_all| !reads_all),
            shutdown_tx: self.shutdown_tx.clone(),
            persistence,
            memory_file: memory::path()?.into(),
            workers: Arc::clone(&workers),
            queue_full_notices: Arc::new(StdMutex::new(BTreeSet::new())),
            menus: Arc::default(),
            dispatch: provider_dispatcher(),
            window: window_lookup(),
            secrets: RuntimeSecrets::default(),
            #[cfg(feature = "council")]
            council: council::Bridge::load()?,
            waiting_conversation: None,
            reset_epoch: Arc::new(tokio::sync::watch::channel(0).0),
            #[cfg(test)]
            worker_hooks: Arc::default(),
        };
        tokio::spawn(sync_all_menus(handles.clone()));
        let mut dispatchers = BTreeMap::new();
        let mut backoff = PollBackoff::new(POLL_BACKOFF_INITIAL, POLL_BACKOFF_MAX);
        let poll_result = self
            .run_poll_loop(
                &handles,
                &mut dispatchers,
                LONG_POLL_TIMEOUT_S,
                &mut backoff,
            )
            .await;

        stop_chat_workers(dispatchers, &workers).await;
        #[cfg(feature = "council")]
        handles.council.shutdown().await;
        if let Err(error) = handles.persistence.shutdown().await {
            log::error!(target: "tellm::persistence", "shutdown flush failed error={error:?}");
        }
        match spawn_blocking(move || persistence_thread.join()).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) => {
                log::error!(target: "tellm::persistence", "writer panicked during shutdown")
            }
            Err(error) => {
                log::error!(target: "tellm::persistence", "writer join failed error={error:?}")
            }
        }
        ollama::stop_started().await;
        poll_result.map_err(Into::into)
    }

    async fn run_poll_loop(
        &mut self,
        handles: &RuntimeHandles,
        dispatchers: &mut BTreeMap<i64, ChatDispatcher>,
        poll_timeout_s: u32,
        backoff: &mut PollBackoff,
    ) -> Result<(), String> {
        let mut offset = 0_i64;
        let mut get_updates_log = GetUpdatesLogState::default();
        let mut terminal_controls_open = true;
        let mut retry_deadline: Option<tokio::time::Instant> = None;
        let mut fatal_error: Option<String> = None;
        let shutdown_signal = shutdown_signal();
        tokio::pin!(shutdown_signal);

        loop {
            tokio::select! {
                signal = &mut shutdown_signal => {
                    log::info!(target: "tellm", "shutdown requested source={signal}");
                    break;
                }
                command = self.terminal_rx.recv(), if terminal_controls_open => {
                    match command {
                        Some(TerminalCommand::Reset) => {
                            handles.reset_all_histories().await;
                            log::info!(target: "tellm::terminal", "all in-memory chat histories cleared; room settings kept");
                        }
                        Some(TerminalCommand::Shutdown) => {
                            log::info!(target: "tellm", "shutdown requested source=terminal");
                            break;
                        }
                        None => {
                            terminal_controls_open = false;
                            log::warn!(target: "tellm::terminal", "input closed; terminal controls disabled");
                        }
                    }
                }
                reason = self.shutdown_rx.recv() => {
                    match reason {
                        Some(ShutdownReason::Telegram) => log::info!(target: "tellm", "shutdown requested source=telegram"),
                        None => log::info!(target: "tellm", "shutdown requested source=internal"),
                    }
                    break;
                }
                _ = async {
                    if let Some(deadline) = retry_deadline {
                        tokio::time::sleep_until(deadline).await;
                    }
                }, if retry_deadline.is_some() => {
                    retry_deadline = None;
                }
                updates = self.telegram.get_updates(offset, poll_timeout_s), if retry_deadline.is_none() => {
                    match updates {
                        Ok(updates) => {
                            backoff.reset();
                            if let Some(recovery) = get_updates_log.record_success(StdInstant::now()) {
                                log::info!(
                                    target: "tellm::telegram",
                                    "getUpdates recovered failures={} downtime={}",
                                    recovery.failures,
                                    format_log_duration(recovery.downtime),
                                );
                            }
                            for mut update in updates {
                                offset = offset.max(update.update_id + 1);
                                if let Some(membership) = update.my_chat_member.take() {
                                    handle_membership_change(membership, handles).await;
                                } else if let Some(press) = update.callback_query.take() {
                                    handle_button_press(press, handles, dispatchers).await;
                                } else if let Some(message) = dispatchable_message(&mut update) {
                                    self.handle_update(message, handles, dispatchers).await;
                                } else if let Some(message) = update.edited_message {
                                    // Updates already queued before edited messages were removed
                                    // from allowed_updates can still arrive. Never turn an edit
                                    // into a second billed provider call.
                                    log_update_route(
                                        &message,
                                        UpdateKind::EditedMessage,
                                        UpdateRoute::Ignored,
                                    );
                                }
                            }
                        }
                        Err(error) => {
                            match classify_poll_error(&error, backoff) {
                                PollErrorDecision::Stop(reason) => {
                                    log::error!(
                                        target: "tellm::telegram",
                                        "getUpdates stopped reason={reason:?}"
                                    );
                                    fatal_error = Some(reason);
                                    break;
                                }
                                PollErrorDecision::RetryAfter {
                                    delay,
                                    flood_control,
                                } => {
                                    let error_text = error.to_string();
                                    if let Some(report) =
                                        get_updates_log.record_failure(&error_text, StdInstant::now())
                                    {
                                        let retry_in = format_log_duration(delay);
                                        let cause = if flood_control {
                                            "flood_control"
                                        } else {
                                            "transient"
                                        };
                                        if report.first {
                                            log::warn!(
                                                target: "tellm::telegram",
                                                "getUpdates failed cause={cause} consecutive_failures=1 error={error_text:?} retry_in={retry_in}",
                                            );
                                        } else {
                                            let status = if report.error_changed {
                                                "failure changed"
                                            } else {
                                                "still failing"
                                            };
                                            log::warn!(
                                                target: "tellm::telegram",
                                                "getUpdates {status} cause={cause} consecutive_failures={} elapsed={} suppressed={} error={error_text:?} retry_in={retry_in}",
                                                report.consecutive_failures,
                                                format_log_duration(report.elapsed),
                                                report.suppressed,
                                            );
                                        }
                                    }
                                    retry_deadline = Some(tokio::time::Instant::now() + delay);
                                }
                            }
                        }
                    }
                }
            }

            // A worker that closed its queue but is still running is
            // finishing queued messages; keep it until it ends, so the next
            // message's worker can wait for it and shutdown can join it.
            dispatchers.retain(|chat_id, dispatcher| {
                dispatcher.previous.retain(|handle| !handle.is_finished());
                if dispatcher.handle.is_finished() {
                    remove_worker_registration(&handles.workers, *chat_id, dispatcher.worker_id);
                }
                !dispatcher.handle.is_finished() || !dispatcher.previous.is_empty()
            });
        }

        match fatal_error {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    async fn handle_update(
        &self,
        message: IncomingMessage,
        handles: &RuntimeHandles,
        dispatchers: &mut BTreeMap<i64, ChatDispatcher>,
    ) {
        let chat_id = message.chat.id;
        if let Some((old, new)) = migration(&message) {
            handle_migration(old, new, handles).await;
            return;
        }
        let access = {
            let mut access = self.access.lock().await;
            access.check_chat(chat_id)
        };

        match access {
            ChatAccess::Allowed => {
                send_to_chat_worker(chat_id, message, handles, dispatchers);
            }
            ChatAccess::Unknown { .. } if is_owner_direct_chat(&message, handles).await => {
                // An owner writing to the bot directly needs no code, as a
                // group an owner adds it to doesn't.
                match approve_chat(chat_id, handles).await {
                    Ok(_) => {
                        log::info!(
                            target: "tellm::access",
                            "owner's direct chat auto-approved chat_id={chat_id}"
                        );
                        let setup = room_setup_reply(chat_id, false, handles).await;
                        let setup_handles = handles.clone();
                        tokio::spawn(async move {
                            let _ = send_room_setup(chat_id, setup, &setup_handles).await;
                        });
                        send_to_chat_worker(chat_id, message, handles, dispatchers);
                    }
                    Err(error) => log::error!(
                        target: "tellm::persistence",
                        "auto-approved chat save failed chat_id={chat_id} error={error:?}"
                    ),
                }
            }
            ChatAccess::Unknown { send_hint } => {
                // Arm (or refresh) this room's pairing code on any contact;
                // print it to the console only when newly issued.
                {
                    let mut access = self.access.lock().await;
                    if let Some(pairing) = access.arm_room(chat_id, now_access_time())
                        && pairing.newly_issued
                    {
                        log::info!(
                            target: "tellm::access",
                            "pairing code issued chat_id={chat_id} pairing_code={} action=\"send /pair {} in that chat\"",
                            pairing.code,
                            pairing.code,
                        );
                    }
                }
                if let Some(code) =
                    pair_code_from_message(&message, handles.bot_username.as_deref())
                {
                    log_update_route(&message, UpdateKind::Message, UpdateRoute::Command);
                    let pairer = message.sender_user_id();
                    drop(start_pair_attempt(chat_id, &code, pairer, handles).await);
                } else if send_hint {
                    log_update_route(&message, UpdateKind::Message, UpdateRoute::Ignored);
                    let telegram = self.telegram.clone();
                    tokio::spawn(async move {
                        let _ = telegram
                            .send_message(chat_id, &unknown_chat_hint(chat_id))
                            .await;
                    });
                } else {
                    log_update_route(&message, UpdateKind::Message, UpdateRoute::Ignored);
                }
            }
        }
    }
}

/// The bot's own membership changed in a chat. Being added by an owner
/// approves the chat; being added by anyone else arms a pairing code and
/// announces it on the console. Being removed ends the chat's access as
/// `/deny` does, so adding the bot back starts over. Any other change,
/// such as becoming an admin, changes nothing.
async fn handle_membership_change(
    membership: tellm_telegram::ChatMemberUpdated,
    handles: &RuntimeHandles,
) {
    let chat_id = membership.chat.id;
    let label = membership.chat.label();
    let was_in = membership.old_chat_member.is_present();
    let is_in = membership.new_chat_member.is_present();
    if was_in && !is_in {
        handle_removed(chat_id, &label, handles).await;
        return;
    }
    if was_in || !is_in {
        log::debug!(
            target: "tellm::access",
            "membership changed chat={label:?} status={}",
            membership.new_chat_member.status
        );
        return;
    }

    // A bot never counts as an owner, like the placeholder user Telegram
    // puts in `from` for a message sent on behalf of a chat.
    let adder = membership
        .from
        .as_ref()
        .filter(|user| !user.is_bot)
        .map(|user| user.id);
    let trusted_adder = match adder {
        Some(user_id) => {
            let config = handles.config.lock().await;
            config.telegram.owner_user_ids.contains(&user_id)
        }
        None => false,
    };
    if let Some(user_id) = adder.filter(|_| trusted_adder) {
        let changed = match approve_chat(chat_id, handles).await {
            Ok(changed) => changed,
            Err(error) => {
                log::error!(
                    target: "tellm::persistence",
                    "auto-approved chat save failed chat_id={chat_id} error={error:?}"
                );
                return;
            }
        };
        log::info!(
            target: "tellm::access",
            "chat auto-approved chat={label:?} owner_user_id={user_id} changed={changed}"
        );
        warn_privacy_mode(chat_id, handles);
        let setup = room_setup_reply(chat_id, false, handles).await;
        let handles = handles.clone();
        tokio::spawn(async move {
            let _ = send_room_setup(chat_id, setup, &handles).await;
        });
        return;
    }

    let pairing = {
        let mut access = handles.access.lock().await;
        access.arm_room(chat_id, now_access_time())
    };
    match pairing {
        Some(pairing) => {
            log::info!(
                target: "tellm::access",
                "added to chat chat={label:?} pairing_code={} action=\"send /pair {} in that chat, or /allow {chat_id} from an owner, within {} minutes, or the bot leaves\"",
                pairing.code,
                pairing.code,
                PAIRING_CODE_TTL.as_secs() / 60,
            );
            warn_privacy_mode(chat_id, handles);
            if chat_id < 0 {
                tokio::spawn(leave_unless_approved(
                    chat_id,
                    handles.clone(),
                    PAIRING_CODE_TTL,
                ));
            }
        }
        None => log::info!(
            target: "tellm::access",
            "added to already-allowed chat chat={label:?}"
        ),
    }
}

/// Someone who isn't an owner added the bot to a group. Unless the group is
/// approved within `wait`, one pairing code's lifetime, the bot leaves
/// rather than stay in a group nobody claimed.
async fn leave_unless_approved(chat_id: i64, handles: RuntimeHandles, wait: Duration) {
    sleep(wait).await;
    if chat_is_allowed(chat_id, &handles).await {
        return;
    }
    match handles.telegram.leave_chat(chat_id).await {
        Ok(()) => log::info!(
            target: "tellm::access",
            "left a group nobody approved chat_id={chat_id}"
        ),
        Err(error) => log::warn!(
            target: "tellm::access",
            "leaving a group nobody approved failed chat_id={chat_id} error=\"{error}\""
        ),
    }
}

/// The bot left or was removed from a chat: it can't read or answer
/// there any more, and a chat it is added back to should start over
/// rather than come back approved or marked private.
async fn handle_removed(chat_id: i64, label: &str, handles: &RuntimeHandles) {
    if !chat_is_allowed(chat_id, handles).await {
        log::info!(target: "tellm::access", "removed from chat chat={label:?}");
        return;
    }
    match revoke_chat(chat_id, true, handles).await {
        Ok(_) => log::info!(
            target: "tellm::access",
            "removed from chat; access and room settings cleared chat={label:?}"
        ),
        Err(error) => log::error!(
            target: "tellm::access",
            "removed from chat; clearing it failed chat={label:?} error={error:?}"
        ),
    }
}

/// Approves a chat: config.toml, then the live access check. Returns
/// whether it was newly approved.
async fn approve_chat(chat_id: i64, handles: &RuntimeHandles) -> Result<bool, String> {
    let changed = update_config(handles, move |config| {
        let changed = config.telegram.allow(chat_id);
        (changed, changed)
    })
    .await?;
    handles.access.lock().await.allow_chat(chat_id);
    Ok(changed)
}

/// A message from an owner in their own direct chat with the bot, whose id
/// is their user id.
async fn is_owner_direct_chat(message: &IncomingMessage, handles: &RuntimeHandles) -> bool {
    let chat_id = message.chat.id;
    chat_id > 0
        && message.sender_user_id() == Some(chat_id)
        && handles
            .config
            .lock()
            .await
            .telegram
            .owner_user_ids
            .contains(&chat_id)
}

/// (old id, new id) when the message says a group became a supergroup.
fn migration(message: &IncomingMessage) -> Option<(i64, i64)> {
    message
        .migrate_to_chat_id
        .map(|new| (message.chat.id, new))
        .or_else(|| {
            message
                .migrate_from_chat_id
                .map(|old| (old, message.chat.id))
        })
}

/// A group became a supergroup with a new id, as when topics are turned
/// on. Telegram tells both chats; whichever message arrives first moves
/// what tellm keeps for the group to the new id: its approval, private
/// marking and model pin in config.toml, its room, and its menus. The
/// second finds the old id no longer approved and does nothing.
async fn handle_migration(old: i64, new: i64, handles: &RuntimeHandles) {
    if !chat_is_allowed(old, handles).await {
        log::debug!(
            target: "tellm::access",
            "group became a supergroup; nothing to move old_chat_id={old} new_chat_id={new}"
        );
        return;
    }
    let persisted = update_config(handles, move |config| {
        let changed = config.telegram.move_chat(old, new);
        (changed, changed)
    })
    .await;
    if let Err(error) = persisted {
        log::error!(
            target: "tellm::persistence",
            "moving a group to its new id failed old_chat_id={old} new_chat_id={new} error={error:?}"
        );
        return;
    }
    {
        let mut access = handles.access.lock().await;
        access.allow_chat(new);
        access.deny_chat(old);
    }
    // The old chat can't be written to any more.
    cancel_chat_worker(&handles.workers, old, true);
    #[cfg(feature = "council")]
    handles.council.forget(Some(old));
    if let Err(error) = handles
        .persistence
        .move_room(&handles.rooms, old, new)
        .await
    {
        log::error!(
            target: "tellm::persistence",
            "moving a group's room failed old_chat_id={old} new_chat_id={new} error={error:?}"
        );
    }
    clear_menus(old, handles).await;
    sync_menus(new, handles).await;
    log::info!(
        target: "tellm::access",
        "group became a supergroup; its room moved old_chat_id={old} new_chat_id={new}"
    );
}

fn dispatchable_message(update: &mut tellm_telegram::Update) -> Option<IncomingMessage> {
    update.message.take()
}

/// Queue the update for its chat worker without ever blocking the poll
/// loop: awaiting a full queue would stall dispatch for every chat behind
/// one slow room, so a full queue drops the message with a busy notice.
/// Gathers an album into its first message so the model sees every photo
/// or file in one turn and replies once. Telegram delivers an album as one
/// message per item, all sharing a `media_group_id`; the items that follow
/// the first in the room's queue within `settle` of each other join it.
/// Returns the first queued message that isn't part of the album, if one was
/// read, so the caller handles it next.
async fn gather_album(
    first: IncomingMessage,
    receiver: &mut impl MessageQueue,
    settle: Duration,
) -> (IncomingMessage, Option<IncomingMessage>) {
    let Some(group) = first.media_group_id.clone() else {
        return (first, None);
    };
    let mut items = vec![first];
    let read_ahead = loop {
        if items.len() >= MAX_ALBUM_ITEMS {
            break None;
        }
        match timeout(settle, receiver.recv_message()).await {
            Ok(Some(next)) if next.media_group_id.as_deref() == Some(group.as_str()) => {
                items.push(next);
            }
            Ok(Some(next)) => break Some(next),
            Ok(None) | Err(_) => break None,
        }
    };
    (merge_album(items), read_ahead)
}

/// One message for a whole album: the first item, carrying every item's
/// caption (usually there is one) and the other items in `album`.
fn merge_album(mut items: Vec<IncomingMessage>) -> IncomingMessage {
    let mut rest = items.split_off(1);
    let Some(mut first) = items.pop() else {
        unreachable!("gather_album always passes the first item");
    };
    let captions: Vec<String> = std::iter::once(&first)
        .chain(&rest)
        .filter_map(model_turn::message_text)
        .map(str::trim)
        .filter(|caption| !caption.is_empty())
        .map(str::to_string)
        .collect();
    if !captions.is_empty() {
        first.text = None;
        first.caption = Some(captions.join("\n\n"));
    }
    for item in &mut rest {
        item.text = None;
        item.caption = None;
    }
    first.album = rest;
    first
}

/// Gathers a long text that a Telegram app split into several messages back
/// into its first part, so the model answers it once. The Bot API marks
/// nothing about a split, so a part is recognized by length, sender and
/// timestamp: a text message from the same sender, dated within
/// [`SPLIT_TEXT_GAP_S`] of the part before it, joins while every part so far
/// is at least [`SPLIT_TEXT_MIN_PART`] long. Returns the first queued
/// message that doesn't join, if one was read, so the caller handles it
/// next.
async fn gather_split_text(
    first: IncomingMessage,
    receiver: &mut impl MessageQueue,
    settle: Duration,
) -> (IncomingMessage, Option<IncomingMessage>) {
    let mut parts = vec![first];
    let read_ahead = loop {
        let Some(last) = parts.last().filter(|last| is_long_text(last)) else {
            break None;
        };
        match timeout(settle, receiver.recv_message()).await {
            Ok(Some(next)) if continues_split_text(last, &next) => parts.push(next),
            Ok(Some(next)) => break Some(next),
            Ok(None) | Err(_) => break None,
        }
    };
    (merge_split_text(parts), read_ahead)
}

fn is_long_text(message: &IncomingMessage) -> bool {
    message.button_press.is_none()
        && message.media_group_id.is_none()
        && message
            .text
            .as_deref()
            .is_some_and(|text| text.encode_utf16().count() >= SPLIT_TEXT_MIN_PART)
}

/// Whether `next` is the part of a split text that follows `last`. A
/// message without a sender is never joined, since its parts can't be told
/// from another member's message: that includes one sent on behalf of a
/// chat, whose placeholder `from` every anonymous admin shares. Neither is
/// one in another forum topic, which is a reply to another question.
fn continues_split_text(last: &IncomingMessage, next: &IncomingMessage) -> bool {
    let same_sender = matches!(
        (last.sender_user_id(), next.sender_user_id()),
        (Some(last), Some(next)) if last == next
    );
    let gap = next
        .date
        .checked_sub(last.date)
        .and_then(|gap| u64::try_from(gap).ok());
    same_sender
        && forum_topic(last) == forum_topic(next)
        && next.button_press.is_none()
        && next.text.is_some()
        && next.media_group_id.is_none()
        && gap.is_some_and(|gap| gap <= SPLIT_TEXT_GAP_S)
}

/// One message for a split text: the first part, carrying every part's text
/// joined by line breaks. The apps cut at a line break, a space or after a
/// full stop and trim it from both parts, so a line break restores the most
/// common cut and keeps words apart at the others.
fn merge_split_text(parts: Vec<IncomingMessage>) -> IncomingMessage {
    let count = parts.len();
    let mut parts = parts.into_iter();
    let Some(mut first) = parts.next() else {
        unreachable!("gather_split_text always passes the first part");
    };
    if count > 1 {
        let mut text = first.text.take().unwrap_or_default();
        for part in parts {
            text.push('\n');
            text.push_str(part.text.as_deref().unwrap_or_default());
        }
        first.text = Some(text);
        first.split_parts = count;
    }
    first
}

fn send_to_chat_worker(
    chat_id: i64,
    message: IncomingMessage,
    handles: &RuntimeHandles,
    dispatchers: &mut BTreeMap<i64, ChatDispatcher>,
) {
    let message = match dispatchers.get(&chat_id) {
        Some(dispatcher) if !dispatcher.cancelled.load(Ordering::Acquire) => {
            match dispatcher.inbox.try_enqueue(message) {
                Ok(()) => {
                    maybe_send_prompt_wait_notice(handles, chat_id);
                    return;
                }
                Err(EnqueueError::Full) => {
                    log::warn!(
                        target: "tellm::dispatcher",
                        "chat queue full; dropping message chat_id={chat_id}"
                    );
                    let should_send_notice =
                        reserve_queue_full_notice(&handles.queue_full_notices, chat_id);
                    if should_send_notice {
                        let telegram = handles.telegram.clone();
                        let pending = Arc::clone(&handles.queue_full_notices);
                        tokio::spawn(async move {
                            let _guard = QueueFullNoticeGuard { chat_id, pending };
                            let _ = telegram
                                .send_message(
                                    chat_id,
                                    "Too many queued messages in this chat; this one was dropped. \
                                     Resend it after the current reply.",
                                )
                                .await;
                        });
                    }
                    return;
                }
                // The worker retired on an empty queue; respawn below.
                Err(EnqueueError::Closed(message)) => *message,
            }
        }
        _ => message,
    };

    let (previous_handles, previous_done) = match dispatchers.remove(&chat_id) {
        Some(mut old) => {
            let mut handles_vec: Vec<JoinHandle<()>> = old
                .previous
                .into_iter()
                .filter(|handle| !handle.is_finished())
                .collect();
            if !old.handle.is_finished() {
                handles_vec.push(old.handle);
            }
            (handles_vec, old.done.take())
        }
        None => (Vec::new(), None),
    };
    let dispatcher = spawn_chat_worker(
        chat_id,
        handles.clone(),
        Some(message),
        previous_handles,
        previous_done,
    );
    maybe_send_prompt_wait_notice(handles, chat_id);
    dispatchers.insert(chat_id, dispatcher);
}

fn maybe_send_prompt_wait_notice(handles: &RuntimeHandles, chat_id: i64) {
    if let Some(secret_name) = reserve_prompt_wait_notice(&handles.terminal_prompts, chat_id) {
        let telegram = handles.telegram.clone();
        tokio::spawn(async move {
            let _ = telegram
                .send_message(chat_id, &prompt_wait_notice(&secret_name))
                .await;
        });
    }
}

/// Claims the one notice for a message that reaches the room whose worker is
/// waiting on the terminal key prompt. The message is kept and answered after
/// the prompt ends; without the notice the room looks unresponsive, then
/// answers everything sent meanwhile in a burst.
fn reserve_prompt_wait_notice(
    secret_prompts: &TerminalSecretPrompts,
    chat_id: i64,
) -> Option<String> {
    let mut slot = secret_prompts
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let prompt = slot
        .pending
        .as_mut()
        .filter(|prompt| prompt.chat_id == chat_id && !prompt.wait_notice_sent)?;
    prompt.wait_notice_sent = true;
    Some(prompt.secret_name.clone())
}

fn prompt_wait_notice(secret_name: &str) -> String {
    format!(
        "This chat is waiting for {secret_name} in the tellm terminal. Messages sent here \
         meanwhile are answered once that prompt ends."
    )
}

fn reserve_queue_full_notice(pending: &Arc<StdMutex<BTreeSet<i64>>>, chat_id: i64) -> bool {
    pending
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(chat_id)
}

fn spawn_chat_worker(
    chat_id: i64,
    handles: RuntimeHandles,
    initial_message: Option<IncomingMessage>,
    previous: Vec<JoinHandle<()>>,
    previous_done: Option<oneshot::Receiver<()>>,
) -> ChatDispatcher {
    let inbox = ChatInbox::new(initial_message);
    let mut worker_inbox = inbox.clone();
    let (done_tx, done_rx) = oneshot::channel::<()>();
    let worker_id = NEXT_CHAT_WORKER_ID.fetch_add(1, Ordering::Relaxed);
    let cancelled = Arc::new(AtomicBool::new(false));
    let worker_cancelled = Arc::clone(&cancelled);
    let workers = Arc::clone(&handles.workers);
    // Construct the cleanup guards BEFORE tokio::spawn and move them into the
    // future capture state so dropping the task before its first poll still
    // resolves `done`, closes/clears the inbox, and removes the registration.
    // Register before spawning without holding the workers lock across
    // tokio::spawn so synchronous drop during runtime shutdown cannot deadlock.
    let close_guard = ChatInboxCloseGuard(inbox.clone());
    let registry_guard = WorkerRegistryGuard {
        chat_id,
        worker_id,
        workers: Arc::clone(&workers),
    };
    {
        let mut workers_guard = workers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        workers_guard
            .entry(chat_id)
            .or_default()
            .push(WorkerRegistration {
                worker_id,
                cancelled: Arc::clone(&cancelled),
                abort_requested: false,
                abort_handle: None,
                inbox: inbox.clone(),
            });
    }
    let handle = tokio::spawn(async move {
        let _done = done_tx;
        let _close_guard = close_guard;
        let _registry_guard = registry_guard;
        if let Some(previous_done) = previous_done {
            let _ = previous_done.await;
        }
        // A message read while gathering an album that isn't part of it; it
        // is handled next, so the room's order holds.
        let mut read_ahead: Option<IncomingMessage> = None;
        // Messages already taken from the queue that a pause held or handed
        // back; they go first, in order.
        let mut ready: VecDeque<IncomingMessage> = VecDeque::new();
        let mut pause: Option<Pause> = None;
        loop {
            // A self-deny does not abort the task so it can send the command
            // confirmation. Observe its flag before waiting for another item
            // instead of retaining the denied room until the idle timeout.
            if worker_cancelled.load(Ordering::Acquire) || !chat_is_allowed(chat_id, &handles).await
            {
                break;
            }
            // Only this worker changes the group's marking. While shared,
            // neither run the private retry timer nor add to its queue.
            let shared = if pause.is_some() && chat_id < 0 {
                let config = handles.config.lock().await;
                groups::chat_kind(&config, chat_id) == ChatKind::SharedGroup
            } else {
                false
            };
            let message = if let Some(message) = ready.pop_front() {
                message
            } else {
                // A paused chat waits for its next try, or for the user,
                // instead of idling out.
                let next_try = pause
                    .as_ref()
                    .map(|paused| if shared { None } else { paused.next_try() });
                let received = match (read_ahead.take(), next_try) {
                    (Some(message), _) => Ok(Some(message)),
                    (None, Some(None)) => Ok(worker_inbox.recv().await),
                    (None, Some(Some(next_try))) => {
                        match tokio::time::timeout_at(next_try, worker_inbox.recv()).await {
                            Ok(received) => Ok(received),
                            Err(_) => {
                                let paused = pause.take().expect("a pause set next_try");
                                pause = try_paused_message(
                                    chat_id,
                                    paused,
                                    &handles,
                                    &worker_cancelled,
                                    &mut ready,
                                )
                                .await;
                                continue;
                            }
                        }
                    }
                    (None, None) => {
                        #[cfg(test)]
                        let idle_timeout = handles.worker_hooks.idle_timeout;
                        #[cfg(not(test))]
                        let idle_timeout = CHAT_TASK_IDLE_TIMEOUT;
                        timeout(idle_timeout, worker_inbox.recv()).await
                    }
                };
                match received {
                    Ok(Some(message)) => {
                        if worker_cancelled.load(Ordering::Acquire)
                            || !chat_is_allowed(chat_id, &handles).await
                        {
                            break;
                        }
                        let (message, next) = if message.media_group_id.is_some() {
                            gather_album(message, &mut worker_inbox, ALBUM_SETTLE).await
                        } else {
                            let settle = Duration::from_secs(SPLIT_TEXT_GAP_S);
                            gather_split_text(message, &mut worker_inbox, settle).await
                        };
                        read_ahead = next;
                        let parts = message_parts(&message);
                        worker_inbox.consume_waiting(parts);
                        message
                    }
                    Ok(None) => break,
                    Err(_) => {
                        #[cfg(test)]
                        if let Some(barrier) = handles.worker_hooks.take_before_idle_close() {
                            barrier.arrive_and_wait().await;
                        }
                        // Retire atomically only if no message arrived since
                        // the idle timeout fired. If a message arrived, keep
                        // owning the chat so in-flight turns, queued messages,
                        // cancellation handles, and usage pauses stay intact.
                        if worker_inbox.try_retire_if_empty() {
                            log::debug!(
                                target: "tellm::dispatcher",
                                "idle task reaped chat_id={chat_id}"
                            );
                            break;
                        }
                        continue;
                    }
                }
            };
            // A terminal reset bypasses this queue. Retire the old pause
            // before it can swallow a fresh message or act on a new command.
            if let Some(paused) = pause.take() {
                let origin = handles.for_message(&paused.stopped);
                pause =
                    reconcile_pause(chat_id, paused, &origin, &worker_cancelled, &mut ready).await;
            }
            if let Some(paused) = pause.as_mut()
                && !shared
                && !pause::runs_while_paused(&message, handles.bot())
            {
                let handles = handles.for_message(&message);
                if let Some(notice) = paused.hold(message) {
                    notify(chat_id, &handles, &worker_cancelled, &notice).await;
                }
                continue;
            }
            pause = process_message(
                chat_id,
                message,
                pause,
                &handles,
                &worker_cancelled,
                &mut ready,
            )
            .await;
        }
    });

    let should_abort = {
        let mut workers_guard = workers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        workers_guard
            .get_mut(&chat_id)
            .and_then(|list| list.iter_mut().find(|reg| reg.worker_id == worker_id))
            .map(|reg| {
                reg.abort_handle = Some(handle.abort_handle());
                reg.abort_requested
            })
            .unwrap_or(false)
    };
    if should_abort {
        handle.abort();
    }

    ChatDispatcher {
        inbox,
        handle,
        worker_id,
        cancelled,
        done: Some(done_rx),
        previous,
    }
}

/// What handling a message led to. Only a delivered model reply demonstrates
/// that a paused chat recovered.
#[derive(Debug)]
enum MessageOutcome {
    Handled,
    Answered,
    Superseded,
    Failed(FailedTurn),
    Summarized(SummaryEnd),
    /// The message that waits in a full chat comes next, in a new one.
    AnswerWaiting {
        conversation: u64,
    },
    /// That message isn't to be answered.
    DropWaiting,
}

#[derive(Debug)]
struct FailedTurn {
    error: model_turn::TurnError,
    /// The conversation it was in, so that a terminal reset right after it is
    /// noticed.
    conversation: u64,
    /// Whether the chat leaves the message no room, or may not.
    full_chat: bool,
}

/// Handles one message in its chat's worker; a failure that escaped the
/// handler is logged and told to the chat.
async fn handle_worker_message(
    chat_id: i64,
    message: IncomingMessage,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
) -> MessageOutcome {
    match handle_allowed_message(chat_id, message, handles, cancelled).await {
        Ok(outcome) => outcome,
        Err(error) => {
            report_failure(chat_id, handles, cancelled, &error).await;
            MessageOutcome::Handled
        }
    }
}

async fn report_failure(
    chat_id: i64,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
    error: &str,
) {
    log::warn!(
        target: "tellm::dispatcher",
        "chat dispatch failed chat_id={chat_id} error={error:?}"
    );
    let text = format!("tellm error: {error}");
    notify(chat_id, handles, cancelled, &text).await;
}

async fn notify(chat_id: i64, handles: &RuntimeHandles, cancelled: &AtomicBool, text: &str) {
    if worker_can_reply(chat_id, handles, cancelled).await {
        let _ = handles.telegram.send_message(chat_id, text).await;
    }
}

/// The room's model and conversation, which a pause compares with the ones
/// it stopped in.
async fn room_conversation(chat_id: i64, handles: &RuntimeHandles) -> (String, u64, ChatKind) {
    let config = handles.config.lock().await;
    let mut rooms = handles.rooms.lock().await;
    let room = rooms.get_or_default(chat_id);
    (
        selected_model_key(&config, room, chat_id),
        room.conversation(),
        groups::chat_kind(&config, chat_id),
    )
}

/// Handles a new message or command, and what a command means for a message
/// that waits in a full chat.
async fn process_message(
    chat_id: i64,
    message: IncomingMessage,
    pause: Option<Pause>,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
    ready: &mut VecDeque<IncomingMessage>,
) -> Option<Pause> {
    let mut asked_in = handles.for_message(&message);
    asked_in.waiting_conversation = pause
        .as_ref()
        .filter(|paused| paused.is_for_full_chat())
        .map(|paused| paused.conversation);
    let question = open_question(chat_id, handles).await;
    let outcome = handle_worker_message(chat_id, message.clone(), &asked_in, cancelled).await;
    match (outcome, pause) {
        (MessageOutcome::Failed(failed), None) => {
            pause_or_report(chat_id, message, ready, failed, &asked_in, cancelled).await
        }
        (_, None) => None,
        (outcome, Some(mut paused)) => {
            if let MessageOutcome::AnswerWaiting { conversation } = outcome {
                // Only the reset requested by this choice carries the queue
                // across. A later terminal reset still retires it.
                paused.conversation = conversation;
            }
            let resumed = matches!(outcome, MessageOutcome::AnswerWaiting { .. });
            let paused = reconcile_pause(chat_id, paused, &asked_in, cancelled, ready).await;
            // A reset or switch clears the room's offer. A typed command
            // doesn't go through the button handler that strips the keyboard.
            if (resumed || paused.is_none())
                && let Some(id) = question
                && !(message.button_press.is_some() && message.message_id == id)
            {
                remove_buttons(chat_id, id, &asked_in).await;
            }
            let paused = paused?;
            if !paused.is_for_full_chat() {
                return Some(paused);
            }
            match outcome {
                MessageOutcome::AnswerWaiting { .. } => {
                    return answer_waiting(chat_id, paused, 0, handles, cancelled, ready).await;
                }
                MessageOutcome::Summarized(SummaryEnd::MadeRoom { requests_left }) => {
                    return answer_waiting(
                        chat_id,
                        paused,
                        requests_left,
                        handles,
                        cancelled,
                        ready,
                    )
                    .await;
                }
                MessageOutcome::DropWaiting => {
                    ready.extend(paused.into_messages().1);
                    return None;
                }
                _ => {}
            }
            // The press that took the buttons away settled nothing.
            if question.is_some() && open_question(chat_id, handles).await.is_none() {
                let origin = handles.for_message(&paused.stopped);
                let question = Question {
                    about: paused.stopped.message_id,
                    conversation: paused.conversation,
                    waits: Waits::Still,
                };
                ask_about_full_chat(chat_id, question, &origin, cancelled).await;
            }
            Some(paused)
        }
    }
}

async fn open_question(chat_id: i64, handles: &RuntimeHandles) -> Option<i64> {
    let rooms = handles.rooms.lock().await;
    match rooms.get(chat_id)?.summary_offer {
        SummaryOffer::Open { message_id, .. } => Some(message_id),
        _ => None,
    }
}

/// Keeps a message that may be answered later, and with it those in `ready`,
/// or tells the chat why it wasn't answered.
async fn pause_or_report(
    chat_id: i64,
    message: IncomingMessage,
    ready: &mut VecDeque<IncomingMessage>,
    failed: FailedTurn,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
) -> Option<Pause> {
    let error = &failed.error;
    if !error.usage_limit && !failed.full_chat {
        let reply = model_turn::provider_error_reply(error);
        notify(chat_id, handles, cancelled, &reply).await;
        return None;
    }
    let (model_key, conversation, _) = room_conversation(chat_id, handles).await;
    if failed.conversation != conversation {
        return None;
    }
    let held = std::mem::take(ready);
    if error.usage_limit {
        log::info!(
            target: "tellm::model",
            "usage limit; chat paused chat_id={chat_id} model={model_key}"
        );
        let notice = pause::paused_notice(&error.message);
        notify(chat_id, handles, cancelled, &notice).await;
        #[cfg(test)]
        let every = handles.worker_hooks.usage_retry_every;
        #[cfg(not(test))]
        let every = pause::RETRY_EVERY;
        return Some(Pause::for_plan_limit(
            message,
            held,
            model_key,
            conversation,
            every,
        ));
    }
    log::info!(
        target: "tellm::model",
        "no room for a message; asking the user chat_id={chat_id} model={model_key}"
    );
    let reply = model_turn::provider_error_reply(error);
    let question = Question {
        about: message.message_id,
        conversation,
        waits: if error.context_window {
            Waits::NoRoom {
                error: &error.message,
                ran: !error.answered.is_empty(),
            }
        } else {
            Waits::Refused(&reply)
        },
    };
    ask_about_full_chat(chat_id, question, handles, cancelled).await;
    Some(Pause::for_full_chat(message, held, model_key, conversation))
}

/// What to ask about a message that waits in a full chat.
struct Question<'a> {
    /// The message's id.
    about: i64,
    /// The conversation it waits in.
    conversation: u64,
    waits: Waits<'a>,
}

/// Asks what to do about a message that its chat has no room for, in a reply
/// to it. The buttons work like those of an offer to summarize, and only the
/// latest of the two has any. When the question can't be delivered, the
/// message waits all the same, and the notice about the next one names the
/// commands.
async fn ask_about_full_chat(
    chat_id: i64,
    question: Question<'_>,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
) {
    if !worker_can_reply(chat_id, handles, cancelled).await {
        return;
    }
    let model = {
        let config = handles.config.lock().await;
        let mut rooms = handles.rooms.lock().await;
        let key = selected_model_key(&config, rooms.get_or_default(chat_id), chat_id);
        config.models.get(&key).cloned()
    };
    let window = match model {
        Some(model) => (handles.window)(model, false).await.unwrap_or_default(),
        None => None,
    };
    let (text, earlier, reset_rx) = {
        let mut rooms = handles.rooms.lock().await;
        let room = rooms.get_or_default(chat_id);
        if room.conversation() != question.conversation {
            return;
        }
        let text = FullChat {
            waits: question.waits,
            no_summary: match room.can_be_summarized(window) {
                true => None,
                false if room.turn_count() == 0 => Some(summary::ONLY_NOTES),
                false => Some(summary::NO_ROOM),
            },
            kept: room.kept_by_summary(),
            files: room.holds_files(),
            leaves_out: room
                .left_out_by_summary(window)
                .map(|asked| asked.name.clone()),
        };
        let earlier = room.summary_offer.close();
        (text, earlier, handles.reset_epoch.subscribe())
    };
    if let Some(message_id) = earlier {
        remove_buttons(chat_id, message_id, handles).await;
    }
    let sent = handles
        .telegram
        .with_retry_cancel(reset_rx)
        .send_buttons_with_fallback(
            Target::reply(chat_id, question.about),
            &text.question(),
            &buttons::full_chat(text.no_summary.is_none()),
            &text.fallback(),
        )
        .await;
    match sent {
        Ok(Some(message_id)) => {
            let mut rooms = handles.rooms.lock().await;
            let room = rooms.get_mut(chat_id);
            if let Some(room) = room.filter(|room| room.conversation() == question.conversation) {
                room.summary_offer = SummaryOffer::Open {
                    chat_id,
                    message_id,
                };
            }
        }
        Ok(None) => {}
        Err(error) => log::warn!(
            target: "tellm::telegram",
            "question about a full chat not delivered chat_id={chat_id} error={error:?}"
        ),
    }
}

/// Sends the message that waited in a full chat, which has room for it now. If
/// it hasn't, and the summary that made room has a request left, the exchanges
/// it kept are summarized too, once.
async fn answer_waiting(
    chat_id: i64,
    paused: Pause,
    mut requests_left: usize,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
    ready: &mut VecDeque<IncomingMessage>,
) -> Option<Pause> {
    let mut origin = handles.for_message(&paused.stopped);
    origin.waiting_conversation = Some(paused.conversation);
    loop {
        let message = paused.stopped.clone();
        let failed = match handle_worker_message(chat_id, message, &origin, cancelled).await {
            MessageOutcome::Failed(failed) => failed,
            MessageOutcome::Superseded => {
                notify(chat_id, &origin, cancelled, &paused.reset_notice()).await;
                return None;
            }
            _ => {
                ready.extend(paused.into_messages().1);
                return None;
            }
        };
        let no_room = failed.full_chat && failed.error.only_input_too_large();
        if !no_room || requests_left == 0 || !has_turns(chat_id, handles).await {
            let (stopped, held) = paused.into_messages();
            ready.extend(held);
            return pause_or_report(chat_id, stopped, ready, failed, &origin, cancelled).await;
        }
        let scope = SummaryScope {
            keeps_newest: false,
            requests: requests_left,
        };
        requests_left = 0;
        let rest = summarize_into_new_chat(chat_id, scope, &origin, cancelled).await;
        if let Err(error) = &rest {
            report_failure(chat_id, &origin, cancelled, error).await;
        }
        if !matches!(rest, Ok(SummaryEnd::MadeRoom { .. })) {
            let paused = reconcile_pause(chat_id, paused, &origin, cancelled, ready).await?;
            let question = Question {
                about: paused.stopped.message_id,
                conversation: paused.conversation,
                waits: Waits::Still,
            };
            ask_about_full_chat(chat_id, question, &origin, cancelled).await;
            return Some(paused);
        }
    }
}

async fn has_turns(chat_id: i64, handles: &RuntimeHandles) -> bool {
    let rooms = handles.rooms.lock().await;
    rooms.get(chat_id).is_some_and(|room| room.turn_count() > 0)
}

/// Ends a pause whose room changed under it: another model answers the
/// stopped message, and a new conversation drops what waits. Returns the
/// pause when nothing changed.
async fn reconcile_pause(
    chat_id: i64,
    paused: Pause,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
    ready: &mut VecDeque<IncomingMessage>,
) -> Option<Pause> {
    let (model_key, conversation, kind) = room_conversation(chat_id, handles).await;
    if model_key != paused.model_key {
        if kind == ChatKind::SharedGroup {
            // A model switch resets the room. Never replay a private
            // message as a standalone question in a shared group.
            notify(chat_id, handles, cancelled, &paused.reset_notice()).await;
            return None;
        }
        let notice = paused.switched_notice(&model_key);
        notify(chat_id, handles, cancelled, &notice).await;
        let others_follow = paused.is_for_full_chat();
        let (stopped, held) = paused.into_messages();
        if others_follow {
            ready.extend(held);
        }
        ready.push_front(stopped);
        return None;
    }
    if conversation != paused.conversation {
        notify(chat_id, handles, cancelled, &paused.reset_notice()).await;
        return None;
    }
    Some(paused)
}

/// A temporary failure keeps the stopped message and its queue on the
/// same bounded timer. Never send an already committed turn a second time.
async fn try_paused_message(
    chat_id: i64,
    paused: Pause,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
    ready: &mut VecDeque<IncomingMessage>,
) -> Option<Pause> {
    // Notices go where the stopped message was asked, such as its topic.
    let handles = &handles.for_message(&paused.stopped);
    // A terminal `reset` reaches the room without a message in this chat.
    let mut paused = reconcile_pause(chat_id, paused, handles, cancelled, ready).await?;
    match handle_worker_message(chat_id, paused.stopped.clone(), handles, cancelled).await {
        MessageOutcome::Answered => {
            log::info!(target: "tellm::model", "usage limit passed; chat resumed chat_id={chat_id}");
            let notice = pause::resumed_notice(paused.held_count());
            notify(chat_id, handles, cancelled, &notice).await;
        }
        MessageOutcome::Failed(failed) if failed.error.usage_limit || failed.error.temporary => {
            if paused.tried() == pause::AfterTry::Wait {
                return Some(paused);
            }
            log::info!(target: "tellm::model", "plan retry limit reached chat_id={chat_id}");
            let notice = pause::gave_up_notice(paused.held_count());
            notify(chat_id, handles, cancelled, &notice).await;
            return None;
        }
        MessageOutcome::Superseded => {
            notify(chat_id, handles, cancelled, &paused.reset_notice()).await;
            return None;
        }
        MessageOutcome::Failed(failed) => {
            let (stopped, held) = paused.into_messages();
            ready.extend(held);
            return pause_or_report(chat_id, stopped, ready, failed, handles, cancelled).await;
        }
        _ => {}
    }
    ready.extend(paused.into_messages().1);
    None
}

/// How many queued messages one handled message stands for: an album's
/// items, or the parts of a text a Telegram app split.
fn message_parts(message: &IncomingMessage) -> usize {
    (1 + message.album.len()).max(message.split_parts)
}

/// Whether the chat has messages queued behind the one being answered.
fn messages_waiting(handles: &RuntimeHandles, chat_id: i64) -> bool {
    handles
        .workers
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&chat_id)
        .is_some_and(|list| list.iter().any(|worker| worker.inbox.waiting_count() > 0))
}

fn remove_worker_registration(workers: &WorkerRegistry, chat_id: i64, worker_id: u64) {
    let mut workers = workers
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(list) = workers.get_mut(&chat_id) {
        list.retain(|worker| worker.worker_id != worker_id);
        if list.is_empty() {
            workers.remove(&chat_id);
        }
    }
}

fn cancel_chat_worker(workers: &WorkerRegistry, chat_id: i64, abort: bool) {
    let abort_handles: Vec<_> = {
        let mut workers = workers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        workers
            .get_mut(&chat_id)
            .into_iter()
            .flatten()
            .filter_map(|worker| {
                worker.cancelled.store(true, Ordering::Release);
                if abort {
                    worker.abort_requested = true;
                    worker.abort_handle.clone()
                } else {
                    None
                }
            })
            .collect()
    };
    for abort_handle in abort_handles {
        abort_handle.abort();
    }
}

fn reactivate_chat_worker(workers: &WorkerRegistry, chat_id: i64) {
    let workers = workers
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for worker in workers.get(&chat_id).into_iter().flatten() {
        worker.cancelled.store(false, Ordering::Release);
    }
}

async fn stop_chat_workers(dispatchers: BTreeMap<i64, ChatDispatcher>, workers: &WorkerRegistry) {
    let mut handles = Vec::with_capacity(dispatchers.len());
    for (chat_id, dispatcher) in dispatchers {
        dispatcher.cancelled.store(true, Ordering::Release);
        dispatcher.inbox.close();
        dispatcher.handle.abort();
        remove_worker_registration(workers, chat_id, dispatcher.worker_id);
        handles.push((chat_id, dispatcher.handle));
        for previous in dispatcher.previous {
            previous.abort();
            handles.push((chat_id, previous));
        }
    }
    for (chat_id, handle) in handles {
        if let Err(error) = handle.await
            && !error.is_cancelled()
        {
            log::error!(
                target: "tellm::dispatcher",
                "worker join failed during shutdown chat_id={chat_id} error={error:?}"
            );
        }
    }
}

async fn chat_is_allowed(chat_id: i64, handles: &RuntimeHandles) -> bool {
    let access = handles.access.lock().await;
    access.is_chat_allowed(chat_id)
}

async fn worker_can_reply(chat_id: i64, handles: &RuntimeHandles, cancelled: &AtomicBool) -> bool {
    !cancelled.load(Ordering::Acquire) && chat_is_allowed(chat_id, handles).await
}

/// A caption that is a command runs as one, so its file goes nowhere.
const COMMAND_WITH_FILE_NOTICE: &str = "The photo or file sent with this command was not used. \
     Send it again without the command.";

async fn handle_allowed_message(
    chat_id: i64,
    message: IncomingMessage,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
) -> Result<MessageOutcome, String> {
    #[cfg(feature = "council")]
    if council::handle(&message, handles).await {
        return Ok(MessageOutcome::Handled);
    }
    if let Some(query_id) = message.button_press.clone() {
        return handle_button(chat_id, message, &query_id, handles, cancelled).await;
    }
    let message = match prompts::answered_command(&message, handles.bot_user_id) {
        Some(command) => IncomingMessage {
            text: Some(command),
            ..message
        },
        None => message,
    };
    if let Some(text) = model_turn::message_text(&message) {
        match route_command(
            chat_id,
            text,
            message.date,
            message.sender_user_id(),
            handles,
        )
        .await?
        {
            Route::Command(action) => {
                log_update_route(&message, UpdateKind::Message, UpdateRoute::Command);
                let asked_in = Some(&message);
                let mention_file = !matches!(
                    action,
                    CommandAction::Reject { .. } | CommandAction::Shutdown
                ) && model_turn::has_any_attachment(&message);
                let handled = handle_command(chat_id, action, asked_in, handles, cancelled).await;
                if mention_file {
                    notify(chat_id, handles, cancelled, COMMAND_WITH_FILE_NOTICE).await;
                }
                if worker_can_reply(chat_id, handles, cancelled).await {
                    sync_menus(chat_id, handles).await;
                }
                return handled;
            }
            Route::Ignore => {
                log_update_route(&message, UpdateKind::Message, UpdateRoute::Ignored);
                return Ok(MessageOutcome::Handled);
            }
            Route::UserMessage => {}
        }
    }

    let kind = {
        let config = handles.config.lock().await;
        groups::chat_kind(&config, chat_id)
    };
    if !model_turn::message_has_input(&message) {
        log_update_route(&message, UpdateKind::Message, UpdateRoute::Ignored);
        if kind == ChatKind::PrivateGroup {
            announce_newcomers(chat_id, &message, handles, cancelled).await;
        }
        return Ok(MessageOutcome::Handled);
    }
    if kind == ChatKind::SharedGroup {
        if !groups::is_addressed(&message, handles.bot()) {
            log_update_route(&message, UpdateKind::Message, UpdateRoute::Ignored);
            return Ok(MessageOutcome::Handled);
        }
        log_update_route(&message, UpdateKind::Message, UpdateRoute::Model);
        let message = groups::standalone(message, handles.bot());
        return run_model_turn(chat_id, message, handles, cancelled, TurnKind::Standalone).await;
    }
    log_update_route(&message, UpdateKind::Message, UpdateRoute::Model);
    handle_model_message(chat_id, message, handles, cancelled).await
}

/// Tells a group marked private that someone who isn't an owner joined, so
/// the owner can make it shared. Nothing changes on its own.
async fn announce_newcomers(
    chat_id: i64,
    message: &IncomingMessage,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
) {
    let owners = handles.config.lock().await.telegram.owner_user_ids.clone();
    let names = groups::newcomers(message, handles.bot(), &owners);
    if names.is_empty() {
        return;
    }
    log::info!(
        target: "tellm::access",
        "someone who isn't an owner joined a private group chat_id={chat_id} joined={}",
        names.len()
    );
    if worker_can_reply(chat_id, handles, cancelled).await {
        send_best_effort(handles, chat_id, &groups::join_notice(&names)).await;
    }
}

/// A button press, queued as a message carrying the button's command. It
/// runs as if its presser had typed the command, but answers in the press
/// itself where it can: a refusal shows only to the presser. A choice that
/// changes something removes the buttons, which would be stale, and replies
/// as the command does; pressing the checked choice keeps it and removes
/// the buttons too, with only a brief note to the presser.
async fn handle_button(
    chat_id: i64,
    message: IncomingMessage,
    query_id: &str,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
) -> Result<MessageOutcome, String> {
    let route = match message.text.as_deref() {
        Some(command) => {
            let presser = message.sender_user_id();
            route_command(chat_id, command, message.date, presser, handles).await?
        }
        None => Route::Ignore,
    };
    log_update_route(&message, UpdateKind::ButtonPress, UpdateRoute::Command);
    let no_longer = || ("This button no longer works.".to_string(), false);
    let (answer, alert) = match route {
        Route::Command(action) => {
            if answers_summary_offer(&action)
                && !close_summary_offer(chat_id, message.chat.id, message.message_id, handles).await
            {
                no_longer()
            } else if let Some(note) = kept_choice(chat_id, &action, handles).await {
                remove_buttons(chat_id, message.message_id, handles).await;
                (note, false)
            } else if let Some(note) =
                outdated_choice(chat_id, &action, message.message_id, handles).await
            {
                remove_buttons(chat_id, message.message_id, handles).await;
                (note, true)
            } else if makes_choice(&action) {
                let _ = handles.telegram.answer_button(query_id, None, false).await;
                remove_buttons(chat_id, message.message_id, handles).await;
                let handled = handle_command(chat_id, action, None, handles, cancelled).await;
                if worker_can_reply(chat_id, handles, cancelled).await {
                    sync_menus(chat_id, handles).await;
                }
                return handled;
            } else if let CommandAction::Reject { reason } = action {
                (button_reject_text(reason), true)
            } else {
                no_longer()
            }
        }
        _ => no_longer(),
    };
    handles
        .telegram
        .answer_button(query_id, Some(&answer), alert)
        .await
        .map(|()| MessageOutcome::Handled)
        .map_err(|error| error.to_string())
}

/// Whether a button's command answers tellm's offer to summarize or its
/// question about a full chat: only those have buttons for these commands.
fn answers_summary_offer(action: &CommandAction) -> bool {
    matches!(
        action,
        CommandAction::SummarizeChat
            | CommandAction::ResetHistory
            | CommandAction::KeepChat
            | CommandAction::AnswerInNewChat
    )
}

/// Closes the room's open offer to summarize, for a press on the message
/// that carries that offer's buttons. `false` when no offer is open for
/// `(chat_id, message_id)`: it was answered already, delivered without
/// buttons, belongs to an earlier conversation or another chat, or came
/// from before a restart, so an old button never acts on a newer
/// conversation.
async fn close_summary_offer(
    chat_id: i64,
    message_chat_id: i64,
    message_id: i64,
    handles: &RuntimeHandles,
) -> bool {
    if message_chat_id != chat_id {
        return false;
    }
    let mut rooms = handles.rooms.lock().await;
    let Some(room) = rooms.get_mut(chat_id) else {
        return false;
    };
    if room.summary_offer
        != (SummaryOffer::Open {
            chat_id,
            message_id,
        })
    {
        return false;
    }
    room.summary_offer = SummaryOffer::Closed;
    true
}

/// Whether a button's command makes a choice, which ends the choosing: the
/// buttons under the message go away and the command replies as typed.
fn makes_choice(action: &CommandAction) -> bool {
    answers_summary_offer(action)
        || matches!(
            action,
            CommandAction::SetModel { .. }
                | CommandAction::SetGroupPrivate { .. }
                | CommandAction::SetMode { .. }
                | CommandAction::SetReasoning { .. }
                | CommandAction::SetCostLine { .. }
                | CommandAction::SetMemory { .. }
                | CommandAction::ForgetFact { .. }
                | CommandAction::SetRole { role: None }
        )
}

/// For a button that stands for the room's current choice, the brief note
/// that pressing it keeps that choice; the press then only closes the
/// buttons.
async fn kept_choice(
    chat_id: i64,
    action: &CommandAction,
    handles: &RuntimeHandles,
) -> Option<String> {
    let settings = match action {
        CommandAction::ModelUnchanged { model_key } => {
            return Some(format!("Keeping {model_key}."));
        }
        CommandAction::SetMode { .. }
        | CommandAction::SetReasoning { .. }
        | CommandAction::SetRole { role: None } => handles
            .rooms
            .lock()
            .await
            .get_or_default(chat_id)
            .settings
            .clone(),
        _ => return None,
    };
    match *action {
        CommandAction::SetMode { mode } if mode == settings.mode => {
            Some(format!("Keeping {} mode.", mode_name(mode)))
        }
        CommandAction::SetReasoning { thinking } if thinking == settings.thinking => {
            Some(match thinking {
                Some(level) => format!("Keeping reasoning at {}.", buttons::level_name(level)),
                None => "Keeping the model's default reasoning.".to_string(),
            })
        }
        CommandAction::SetRole { role: None } if settings.role.is_none() => {
            Some("No role is set.".to_string())
        }
        _ => None,
    }
}

/// For a button that no longer stands for what it did when tellm sent it,
/// how to go on: one that would clear a conversation that went on after its
/// menu, or a role set after it, and a numbered `/forget` button of an
/// earlier version, whose number another fact may have by now.
async fn outdated_choice(
    chat_id: i64,
    action: &CommandAction,
    menu_id: i64,
    handles: &RuntimeHandles,
) -> Option<String> {
    let mut rooms = handles.rooms.lock().await;
    let room = rooms.get_or_default(chat_id);
    let chat = "the chat as it is";
    let (command, loses, what) = match action {
        CommandAction::Forget { .. } => {
            return Some("This list is out of date. Send /forget for a new one.".to_string());
        }
        CommandAction::SetModel { .. } => ("/model", room.has_conversation(), chat),
        CommandAction::SetMode {
            mode: ChatMode::Message,
        } => ("/mode", room.has_conversation(), chat),
        // Another role may be set by now, with or without a conversation.
        CommandAction::SetRole { role: None } => {
            ("/role", true, "the role and the chat as they are")
        }
        _ => return None,
    };
    (loses && !room.is_current_menu(menu_id)).then(|| {
        format!(
            "This menu is from earlier, and this button would clear {what} now. \
             Send {command} for a new menu."
        )
    })
}

/// Removes the buttons under a message once its choice is made. A failure
/// can leave an old keyboard visible. Closed summary offers still reject it.
async fn remove_buttons(chat_id: i64, message_id: i64, handles: &RuntimeHandles) {
    if let Err(error) = handles
        .telegram
        .edit_buttons(chat_id, message_id, &[])
        .await
    {
        log::debug!(
            target: "tellm::telegram",
            "removing pressed buttons failed chat_id={chat_id} error=\"{error}\""
        );
    }
}

fn button_reject_text(reason: CommandReject) -> String {
    match reason {
        CommandReject::SharedGroupOwnerOnly
        | CommandReject::OwnerNotAllowed
        | CommandReject::OwnerStale => "Only the bot's owner can use these buttons.".to_string(),
        reason => format_reject(reason),
    }
}

/// Queues a button press for its chat's worker, so it runs in order with
/// the chat's messages. A press in a chat that isn't approved, or of a button
/// its message doesn't show (any more), is answered right away.
async fn handle_button_press(
    press: tellm_telegram::CallbackQuery,
    handles: &RuntimeHandles,
    dispatchers: &mut BTreeMap<i64, ChatDispatcher>,
) {
    let valid = match (&press.message, &press.data) {
        (Some(pressed), Some(data)) => {
            pressed.shows_button(data) && chat_is_allowed(pressed.chat.id, handles).await
        }
        _ => false,
    };
    let Some(pressed) = press.message.filter(|_| valid) else {
        let telegram = handles.telegram.clone();
        tokio::spawn(async move {
            let _ = telegram
                .answer_button(&press.id, Some("This button no longer works."), false)
                .await;
        });
        return;
    };
    let chat_id = pressed.chat.id;
    let message = IncomingMessage {
        message_id: pressed.message_id,
        chat: pressed.chat,
        from: Some(press.from),
        date: unix_now(),
        text: press.data,
        button_press: Some(press.id),
        message_thread_id: pressed.message_thread_id,
        is_topic_message: pressed.is_topic_message,
        ..IncomingMessage::default()
    };
    send_to_chat_worker(chat_id, message, handles, dispatchers);
}

async fn route_command(
    chat_id: i64,
    text: &str,
    message_date: i64,
    sender_user_id: Option<i64>,
    handles: &RuntimeHandles,
) -> Result<Route, String> {
    if !chat_is_allowed(chat_id, handles).await {
        return Err("chat access was revoked".to_string());
    }
    let (command, args) = match commands::parse(text, handles.bot_username.as_deref()) {
        commands::ParsedRoute::Command { command, args } => (command, args),
        // Telegram sends /start when someone first opens a direct chat with
        // the bot. In a group it is most likely another bot's.
        commands::ParsedRoute::Unknown { name: "start" } if chat_id > 0 => (KnownCommand::Help, ""),
        commands::ParsedRoute::Unknown { name } => {
            // In a shared group a command tellm doesn't know is most likely
            // another bot's, and a reply to each would only add noise.
            let shared = {
                let config = handles.config.lock().await;
                groups::chat_kind(&config, chat_id) == ChatKind::SharedGroup
            };
            if shared {
                return Ok(Route::Ignore);
            }
            return Ok(Route::Command(commands::unknown_command(name)));
        }
        commands::ParsedRoute::UserMessage => return Ok(Route::UserMessage),
        commands::ParsedRoute::Ignore => return Ok(Route::Ignore),
    };
    let privileged_access = {
        let access = handles.access.lock().await;
        access.check_privileged(
            sender_user_id,
            u64::try_from(message_date).unwrap_or_default(),
            now_access_time(),
        )
    };
    let action = {
        let config = handles.config.lock().await;
        let mut rooms = handles.rooms.lock().await;
        let room = rooms.get_or_default(chat_id);
        let model_key = selected_model_key(&config, room, chat_id);
        let model_thinking = config
            .models
            .get(&model_key)
            .map(|model| model.thinking)
            .unwrap_or_default();
        let capabilities = room_capabilities(&config, room, chat_id);
        let model_keys = config.models.keys().cloned().collect::<BTreeSet<_>>();
        let context = CommandContext {
            settings: &room.settings,
            default_model: &config.default_model,
            model_keys: &model_keys,
            pinned_model_key: config.telegram.pinned_model(chat_id),
            model_thinking,
            privileged_access,
            capabilities,
            chat_kind: groups::chat_kind(&config, chat_id),
        };
        commands::resolve(command, args, &context)
    };
    Ok(Route::Command(action))
}

/// Runs a command. `asked_in` is the message that sent it, which a prompt
/// for the command's argument answers.
async fn handle_command(
    chat_id: i64,
    action: CommandAction,
    origin: Option<&IncomingMessage>,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
) -> Result<MessageOutcome, String> {
    let asked_in = origin.map(|m| m.message_id);
    let handled = |()| MessageOutcome::Handled;
    #[cfg(feature = "council")]
    if matches!(
        action,
        CommandAction::ResetHistory
            | CommandAction::SetMode {
                mode: ChatMode::Message
            }
            | CommandAction::SetRole { .. }
            | CommandAction::SetModel { .. }
            | CommandAction::PinModel { .. }
            | CommandAction::UnpinModel
    ) || matches!(action, CommandAction::AnswerInNewChat)
        && handles.waiting_conversation.is_some()
    {
        handles.council.end_conversation(chat_id);
    }
    let done = match action {
        CommandAction::ResetHistory => {
            start_over(chat_id, handles).await;
            send_command_reply(handles, chat_id, STARTED_OVER).await
        }
        CommandAction::AnswerInNewChat if handles.waiting_conversation.is_some() => {
            let Some(conversation) = start_over(chat_id, handles).await else {
                return Ok(MessageOutcome::Superseded);
            };
            send_best_effort(handles, chat_id, STARTED_OVER).await;
            return Ok(MessageOutcome::AnswerWaiting { conversation });
        }
        CommandAction::AnswerInNewChat => {
            send_command_reply(handles, chat_id, summary::NOTHING_WAITS).await
        }
        CommandAction::SummarizeChat => {
            let scope = SummaryScope::OLDER_PART;
            let end = summarize_into_new_chat(chat_id, scope, handles, cancelled).await;
            return end.map(MessageOutcome::Summarized);
        }
        CommandAction::KeepChat => {
            let keyboard = {
                let mut rooms = handles.rooms.lock().await;
                rooms.get_or_default(chat_id).summary_offer.close()
            };
            if let Some(id) = keyboard {
                remove_buttons(chat_id, id, handles).await;
            }
            if handles.waiting_conversation.is_some() {
                send_best_effort(handles, chat_id, summary::NOT_SENT).await;
                return Ok(MessageOutcome::DropWaiting);
            }
            send_command_reply(handles, chat_id, summary::KEPT_GOING).await
        }
        CommandAction::ShowChatId => {
            send_command_reply(handles, chat_id, &chat_id_reply(chat_id)).await
        }
        CommandAction::ShowMode { current } => {
            let status = format!("Mode: {}.", mode_name(current));
            let shared = {
                let config = handles.config.lock().await;
                groups::chat_kind(&config, chat_id) == ChatKind::SharedGroup
            };
            if shared {
                // Always message mode there: nothing to choose.
                return send_command_reply(handles, chat_id, &status)
                    .await
                    .map(handled);
            }
            send_choices(
                handles,
                chat_id,
                &format!("{status}\n\n{}", buttons::MODE_CHOICES),
                &buttons::mode(current),
            )
            .await
        }
        CommandAction::SetMode { mode } => {
            handles
                .persistence
                .mutate_room(&handles.rooms, chat_id, |room| {
                    room.settings.mode = mode;
                    if mode == ChatMode::Message {
                        room.reset_history();
                    }
                })
                .await?;
            send_command_reply(
                handles,
                chat_id,
                &format!("Mode set to {}.", mode_name(mode)),
            )
            .await
        }
        CommandAction::ShowModel {
            selected,
            effective,
            pinned,
            available,
        } => {
            let show_picker = pinned.is_none();
            let current = effective.clone();
            let reply = format_model_status(selected, effective, pinned, available.clone());
            if show_picker {
                let sent = handles
                    .telegram
                    .send_model_picker(chat_id, &reply, &available, Some(&current))
                    .await;
                note_menu(handles, chat_id, sent).await
            } else {
                send_command_reply(handles, chat_id, &reply).await
            }
        }
        CommandAction::ModelUnchanged { model_key } => {
            send_command_reply(handles, chat_id, &model_unchanged_reply(&model_key)).await
        }
        CommandAction::SetModel { model_key } => {
            let capabilities = {
                let config = handles.config.lock().await;
                model_capabilities(&config, model_key.clone())
            };
            let mut settings_note = None;
            handles
                .persistence
                .mutate_room(&handles.rooms, chat_id, |room| {
                    room.settings.model_key = Some(model_key.clone());
                    reset_room_model_context(room);
                    settings_note = drop_unsupported_settings(room, &capabilities);
                })
                .await?;
            let reply = with_settings_note(model_set_reply(&model_key), settings_note);
            send_command_reply(handles, chat_id, &reply).await
        }
        CommandAction::PinModel { model_key } => {
            let pinned_key = model_key.clone();
            update_config(handles, move |config| {
                if config.models.contains_key(&pinned_key) {
                    config.telegram.pin(chat_id, &pinned_key);
                }
                (true, ())
            })
            .await
            .map_err(|error| format!("failed to persist model pin: {error}"))?;
            let capabilities = {
                let config = handles.config.lock().await;
                model_capabilities(&config, model_key.clone())
            };
            let mut settings_note = None;
            handles
                .persistence
                .mutate_room(&handles.rooms, chat_id, |room| {
                    reset_room_model_context(room);
                    settings_note = drop_unsupported_settings(room, &capabilities);
                })
                .await?;
            let reply = with_settings_note(
                format!(
                    "Room pinned to {model_key}. Chat history reset. /model unpin releases it."
                ),
                settings_note,
            );
            send_command_reply(handles, chat_id, &reply).await
        }
        CommandAction::UnpinModel => {
            let was_pinned = update_config(handles, move |config| {
                // The chat stays approved: unpinning only clears its model.
                let was_pinned = config.telegram.unpin(chat_id).is_some();
                (was_pinned, was_pinned)
            })
            .await
            .map_err(|error| format!("failed to persist model unpin: {error}"))?;
            let reply = if was_pinned {
                // The room falls back to its stored selection or the default
                // model, which may not support what the pinned one did.
                let capabilities = {
                    let config = handles.config.lock().await;
                    let mut rooms = handles.rooms.lock().await;
                    room_capabilities(&config, rooms.get_or_default(chat_id), chat_id)
                };
                let mut settings_note = None;
                handles
                    .persistence
                    .mutate_room(&handles.rooms, chat_id, |room| {
                        reset_room_model_context(room);
                        settings_note = drop_unsupported_settings(room, &capabilities);
                    })
                    .await?;
                with_settings_note(
                    "Room unpinned. Chat history reset. /model KEY now switches models here."
                        .to_string(),
                    settings_note,
                )
            } else {
                "This room isn't pinned.".to_string()
            };
            send_command_reply(handles, chat_id, &reply).await
        }
        CommandAction::ShowModelCatalog => {
            let configured: BTreeSet<String> = {
                let config = handles.config.lock().await;
                config.models.keys().cloned().collect()
            };
            let reply = model_catalog_reply_async(configured, &handles.secrets).await?;
            send_command_reply(handles, chat_id, &reply).await
        }
        CommandAction::AddModel { preset_key } => {
            if let Some(model_key) = {
                let config = handles.config.lock().await;
                configured_model_key(&config, &preset_key)
            } {
                return handle_configured_model_secret(chat_id, model_key, handles)
                    .await
                    .map(handled);
            }

            let Some(preset) = crate::wizard::preset_by_key(&preset_key) else {
                return handle_configured_model_secret(chat_id, preset_key, handles)
                    .await
                    .map(handled);
            };

            // On disk, an entry the owner added by hand since startup wins
            // over the preset: the change only inserts a missing key.
            let already = update_config(handles, move |config| {
                if config.models.contains_key(preset.key) {
                    (false, true)
                } else {
                    config.models.insert(
                        preset.key.to_string(),
                        crate::wizard::model_config_from_preset(preset),
                    );
                    (true, false)
                }
            })
            .await
            .map_err(|error| format!("failed to persist added model: {error}"))?;

            let base_reply = model_add_base_reply(already, preset);
            if secret_is_set(preset.api_key_secret, &handles.secrets).await? {
                let reply = model_key_ready_reply(&base_reply, preset.key);
                send_command_reply(handles, chat_id, &reply).await
            } else {
                prompt_for_model_secret(
                    handles,
                    chat_id,
                    preset.key,
                    preset.api_key_secret,
                    &base_reply,
                )
                .await
            }
        }
        CommandAction::ShowRole { current } => {
            // The Clear button rides on an inline keyboard that asks for
            // the reply itself and can't single out the asker, so a shared
            // group, where everyone would get the reply interface, types
            // `clear` instead.
            let shared = {
                let config = handles.config.lock().await;
                groups::chat_kind(&config, chat_id) == ChatKind::SharedGroup
            };
            let rows = match &current {
                Some(_) if !shared => buttons::clear_role(),
                _ => Vec::new(),
            };
            let role = current.unwrap_or_else(|| "(none)".to_string());
            let status = format!("Role: {role}");
            ask(
                handles,
                chat_id,
                asked_in,
                Some(&status),
                Prompt::Role,
                &rows,
            )
            .await
        }
        CommandAction::Ask { prompt } => ask(handles, chat_id, asked_in, None, prompt, &[]).await,
        CommandAction::SetRole { role } => {
            let cleared = role.is_none();
            handles
                .persistence
                .mutate_room(&handles.rooms, chat_id, |room| {
                    room.settings.role = role.clone();
                    room.reset_history();
                })
                .await?;
            let reply = if cleared {
                "Role cleared. Chat history reset.".to_string()
            } else {
                "Role updated. Chat history reset.".to_string()
            };
            send_command_reply(handles, chat_id, &reply).await
        }
        CommandAction::ShowReasoning {
            override_level,
            model_default,
        } => {
            send_choices(
                handles,
                chat_id,
                &format_reasoning_status(override_level, model_default),
                &buttons::reasoning(override_level, model_default),
            )
            .await
        }
        CommandAction::SetReasoning { thinking } => {
            handles
                .persistence
                .mutate_room(&handles.rooms, chat_id, |room| {
                    room.settings.thinking = thinking;
                })
                .await?;
            send_command_reply(handles, chat_id, &reasoning_set_reply(thinking)).await
        }
        CommandAction::ShowWebSearch { enabled } => {
            let state = web_search_state(enabled, chat_id, handles).await;
            send_command_reply(handles, chat_id, &format!("Web search: {state}.")).await
        }
        CommandAction::SetWebSearch { enabled } => {
            handles
                .persistence
                .mutate_room(&handles.rooms, chat_id, |room| {
                    room.set_web_search(enabled);
                })
                .await?;
            let state = web_search_state(enabled, chat_id, handles).await;
            send_command_reply(handles, chat_id, &format!("Web search set to {state}.")).await
        }
        CommandAction::ShowImageGeneration { enabled } => {
            let state = if enabled { "on" } else { "off" };
            send_command_reply(handles, chat_id, &format!("Image generation: {state}.")).await
        }
        CommandAction::SetImageGeneration { enabled } => {
            handles
                .persistence
                .mutate_room(&handles.rooms, chat_id, |room| {
                    room.settings.image_generation = enabled;
                })
                .await?;
            let state = if enabled { "on" } else { "off" };
            send_command_reply(
                handles,
                chat_id,
                &format!("Image generation set to {state}."),
            )
            .await
        }
        CommandAction::ShowCost => {
            let (summary, shown) = {
                let config = handles.config.lock().await;
                let mut rooms = handles.rooms.lock().await;
                let room = rooms.get_or_default(chat_id);
                let model_key = selected_model_key(&config, room, chat_id);
                let model = config.models.get(&model_key);
                let researcher_key = model.and_then(|model| model.researcher.as_deref());
                let shared = groups::chat_kind(&config, chat_id) == ChatKind::SharedGroup;
                let shown = room.settings.shows_cost(shared);
                let summary = cost::summary(
                    &room.cost,
                    shown,
                    cost::PricedModel::new(&model_key, model),
                    researcher_key.map(|key| cost::PricedModel::new(key, config.models.get(key))),
                    room.context_size(),
                );
                (summary, shown)
            };
            send_choices(handles, chat_id, &summary, &buttons::cost(shown)).await
        }
        CommandAction::SetCostLine { enabled } => {
            handles
                .persistence
                .mutate_room(&handles.rooms, chat_id, |room| {
                    room.settings.show_cost = Some(enabled);
                })
                .await?;
            let state = if enabled { "on" } else { "off" };
            send_command_reply(handles, chat_id, &format!("Cost line set to {state}.")).await
        }
        CommandAction::ShowMemory => {
            let enabled = memory_enabled_in(chat_id, handles).await;
            let loaded = memory::load(&handles.memory_file).await;
            let path = handles.memory_file.display().to_string();
            let reply = memory::status_reply(&loaded, enabled, &path);
            if loaded.is_err() {
                return send_command_reply(handles, chat_id, &reply)
                    .await
                    .map(handled);
            }
            send_choices(handles, chat_id, &reply, &buttons::memory(enabled)).await
        }
        CommandAction::SetMemory { enabled } => {
            handles
                .persistence
                .mutate_room(&handles.rooms, chat_id, |room| {
                    room.settings.memory = Some(enabled);
                })
                .await?;
            send_command_reply(handles, chat_id, &memory::toggle_reply(enabled)).await
        }
        CommandAction::Remember { fact } => {
            let remembered =
                memory::edit(&handles.memory_file, move |memory| memory.remember(&fact)).await;
            let reply = match remembered {
                Ok(outcome) => {
                    let enabled = memory_enabled_in(chat_id, handles).await;
                    memory::remember_reply(&outcome, enabled)
                }
                Err(error) => format!("Not saved: {error}"),
            };
            send_command_reply(handles, chat_id, &reply).await
        }
        CommandAction::Forget { number } => {
            let forgotten =
                memory::edit(&handles.memory_file, move |memory| memory.forget(number)).await;
            let reply = match forgotten {
                Ok(outcome) => memory::forget_reply(number, &outcome),
                Err(error) => format!("Memory not changed: {error}"),
            };
            send_command_reply(handles, chat_id, &reply).await
        }
        CommandAction::ForgetFact { id } => {
            // Found and removed in one edit, so nothing changes in between.
            let forgotten =
                memory::edit(&handles.memory_file, move |memory| memory.forget_id(&id)).await;
            let reply = match forgotten {
                Ok(fact) => memory::forget_id_reply(fact.as_deref()),
                Err(error) => format!("Memory not changed: {error}"),
            };
            send_command_reply(handles, chat_id, &reply).await
        }
        CommandAction::PickFactToForget => {
            let memory = match memory::load(&handles.memory_file).await {
                Ok(memory) => memory,
                Err(error) => {
                    let reply = format!("Memory can't be read: {error}");
                    return send_command_reply(handles, chat_id, &reply)
                        .await
                        .map(handled);
                }
            };
            if memory.facts().is_empty() {
                return send_command_reply(handles, chat_id, "Memory is empty.")
                    .await
                    .map(handled);
            }
            let question = "Which fact should I forget?";
            handles
                .telegram
                .send_buttons_with_fallback(
                    chat_id,
                    question,
                    &buttons::forget(&memory),
                    &format!(
                        "{question} Send /forget with its number.\n\n{}",
                        memory.numbered()
                    ),
                )
                .await
                .map(|_| ())
                .map_err(|error| error.to_string())
        }
        CommandAction::AllowChat {
            chat_id: target_chat_id,
        } => handle_allow_chat(chat_id, target_chat_id, handles).await,
        CommandAction::DenyChat {
            chat_id: target_chat_id,
        } => handle_deny_chat(chat_id, target_chat_id, handles).await,
        CommandAction::Pair { code } => handle_pair_attempt(chat_id, code, None, handles).await,
        CommandAction::UnloadOllama => {
            let summary = ollama::unload_models().await;
            send_command_reply(handles, chat_id, &ollama::unload_reply(&summary)).await
        }
        CommandAction::Shutdown => {
            send_command_reply(handles, chat_id, "Shutting down.").await?;
            handles
                .shutdown_tx
                .send(ShutdownReason::Telegram)
                .await
                .map_err(|error| error.to_string())
        }
        CommandAction::ShowGroup { kind } => {
            let reply = groups::status_reply(kind, false);
            if kind == ChatKind::Direct {
                return send_command_reply(handles, chat_id, &reply)
                    .await
                    .map(handled);
            }
            send_choices(handles, chat_id, &reply, &groups::group_buttons(kind)).await
        }
        CommandAction::SetGroupPrivate { private } => {
            #[cfg(feature = "council")]
            if !private {
                handles.council.forget(Some(chat_id));
            }
            // The room's conversation is kept either way: a shared group never
            // reads or writes it, so it continues if the group turns private.
            let access = if private {
                Access::Private
            } else {
                Access::Shared
            };
            let changed = update_config(handles, move |config| {
                let changed = config.telegram.set_access(chat_id, access);
                (changed, changed)
            })
            .await
            .map_err(|error| format!("failed to persist group setting: {error}"))?;
            let kind = if private {
                ChatKind::PrivateGroup
            } else {
                ChatKind::SharedGroup
            };
            send_command_reply(handles, chat_id, &groups::status_reply(kind, changed)).await
        }
        CommandAction::Help { owner } => {
            let context = menu_context(
                chat_id,
                owner,
                origin.and_then(IncomingMessage::sender_user_id),
                handles,
            )
            .await;
            send_command_reply(handles, chat_id, &menu::help_text(&context)).await
        }
        CommandAction::Reject { reason } => {
            send_command_reply(handles, chat_id, &format_reject(reason)).await
        }
    };
    done.map(handled)
}

const STARTED_OVER: &str = "Started a new chat.";

async fn start_over(chat_id: i64, handles: &RuntimeHandles) -> Option<u64> {
    let mut rooms = handles.rooms.lock().await;
    let room = rooms.get_or_default(chat_id);
    if handles
        .waiting_conversation
        .is_some_and(|id| id != room.conversation())
    {
        return None;
    }
    room.reset_history();
    Some(room.conversation())
}

/// What decides a room's command list for one viewer.
async fn menu_context(
    chat_id: i64,
    owner: bool,
    _viewer: Option<i64>,
    handles: &RuntimeHandles,
) -> menu::Context {
    let config = handles.config.lock().await;
    let mut rooms = handles.rooms.lock().await;
    let room = rooms.get_or_default(chat_id);
    let kind = groups::chat_kind(&config, chat_id);
    let capabilities = room_capabilities(&config, room, chat_id);
    let ollama = config
        .models
        .get(&selected_model_key(&config, room, chat_id))
        .is_some_and(|model| {
            model.wire_format == WireFormat::Compat
                && model.base_url.as_deref().is_some_and(ollama::is_local)
        });
    menu::Context {
        #[cfg(feature = "council")]
        council: handles.council.allowed(&config, chat_id, _viewer),
        kind,
        owner,
        pinned: config.telegram.pinned_model(chat_id).map(str::to_string),
        mode: room.settings.mode,
        memory: kind != ChatKind::SharedGroup
            && memory::enabled_in(
                room.settings.memory,
                chat_id,
                &config.telegram.owner_user_ids,
            ),
        web_search: capabilities.web_search,
        image_generation: capabilities.image_generation,
        ollama,
    }
}

/// The menus a chat needs: one for everyone in it, and in a group one for
/// each owner, who can do more. In a direct chat the only viewer is the
/// person it is with.
fn menu_scopes(chat_id: i64, owners: &[i64]) -> Vec<(CommandScope, bool)> {
    if chat_id > 0 {
        return vec![(CommandScope::Chat(chat_id), owners.contains(&chat_id))];
    }
    std::iter::once((CommandScope::Chat(chat_id), false))
        .chain(
            owners
                .iter()
                .map(|&user_id| (CommandScope::ChatMember { chat_id, user_id }, true)),
        )
        .collect()
}

/// Brings the chat's command menus in line with the room, sending only the
/// ones that changed. A failure is logged and retried with the next change.
async fn sync_menus(chat_id: i64, handles: &RuntimeHandles) {
    let owners = handles.config.lock().await.telegram.owner_user_ids.clone();
    for (scope, owner) in menu_scopes(chat_id, &owners) {
        let viewer = match scope {
            CommandScope::ChatMember { user_id, .. } => Some(user_id),
            CommandScope::Chat(id) if id > 0 => Some(id),
            _ => None,
        };
        let context = menu_context(chat_id, owner, viewer, handles).await;
        let commands = menu::commands(&context)
            .into_iter()
            .map(|command| (command.name.to_string(), command.menu.to_string()))
            .collect::<Vec<_>>();
        set_menu(scope, commands, handles).await;
    }
}

async fn set_menu(scope: CommandScope, commands: Vec<(String, String)>, handles: &RuntimeHandles) {
    let unchanged = handles
        .menus
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&scope)
        .is_some_and(|current| *current == commands);
    if unchanged {
        return;
    }
    match handles.telegram.set_commands(scope, &commands).await {
        Ok(()) => {
            handles
                .menus
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(scope, commands);
        }
        Err(error) => log::warn!(
            target: "tellm::telegram",
            "command menu update failed scope={scope:?} error=\"{error}\""
        ),
    }
}

/// A revoked chat falls back to the menu for chats tellm hasn't approved.
/// After the bot was removed, Telegram may refuse to change the chat's
/// menus, which no longer matter, so that is only logged quietly.
async fn clear_menus(chat_id: i64, handles: &RuntimeHandles) {
    let owners = handles.config.lock().await.telegram.owner_user_ids.clone();
    for (scope, _) in menu_scopes(chat_id, &owners) {
        handles
            .menus
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&scope);
        if let Err(error) = handles.telegram.set_commands(scope, &[]).await {
            log::debug!(
                target: "tellm::telegram",
                "command menu removal failed scope={scope:?} error=\"{error}\""
            );
        }
    }
}

/// At startup: the menu for unapproved chats, then each approved chat's.
async fn sync_all_menus(handles: RuntimeHandles) {
    let unapproved = menu::UNAPPROVED
        .iter()
        .map(|(name, description)| (name.to_string(), description.to_string()))
        .collect();
    set_menu(CommandScope::Default, unapproved, &handles).await;
    let chat_ids = {
        let config = handles.config.lock().await;
        config.telegram.chats.keys().copied().collect::<Vec<_>>()
    };
    for chat_id in chat_ids {
        sync_menus(chat_id, &handles).await;
    }
}

fn reset_room_model_context(room: &mut RoomState) {
    room.settings.thinking = None;
    room.wire_format = None;
    room.reset_history();
}

/// Whether a model turn belongs to the room's conversation or stands alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnKind {
    /// A turn of the room's conversation (in chat or message mode): it
    /// reads and stores the room's history and memory, and the chat may be
    /// offered a summary after it.
    Conversation,
    /// A shared group's turn: no history, memory or summary goes out, and
    /// nothing of the room's conversation changes; only its cost is counted.
    Standalone,
}

async fn handle_model_message(
    chat_id: i64,
    message: IncomingMessage,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
) -> Result<MessageOutcome, String> {
    run_model_turn(chat_id, message, handles, cancelled, TurnKind::Conversation).await
}

async fn run_model_turn(
    chat_id: i64,
    message: IncomingMessage,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
    kind: TurnKind,
) -> Result<MessageOutcome, String> {
    if let Some(notice) = model_turn::unreadable_notice(&message) {
        notify(chat_id, handles, cancelled, &notice).await;
        return Ok(MessageOutcome::Handled);
    }
    let asked = Asked {
        message_id: message.message_id,
        name: model_turn::message_name(&message),
    };
    let message_id = message.message_id;
    let input =
        model_turn::content_parts_from_message(&handles.telegram, &message, handles.bot_user_id)
            .await?;
    if input.is_empty() {
        return Ok(MessageOutcome::Handled);
    }
    if !worker_can_reply(chat_id, handles, cancelled).await {
        return Ok(MessageOutcome::Superseded);
    }
    let mut prepared = match kind {
        TurnKind::Conversation => {
            let Some(request) = build_chat_request(chat_id, input, handles).await? else {
                return Ok(MessageOutcome::Superseded);
            };
            request
        }
        TurnKind::Standalone => build_standalone_request(chat_id, input, handles).await?,
    };
    for notice in [&prepared.reset_notice, &prepared.memory_notice]
        .into_iter()
        .flatten()
    {
        if worker_can_reply(chat_id, handles, cancelled).await {
            let _ = handles.telegram.send_message(chat_id, notice).await;
        }
    }

    let typing = AbortOnDrop(spawn_typing_indicator(handles.telegram.clone(), chat_id));
    // One turn may take several requests when the model calls research; it
    // is stored and billed as one, and only once every call is answered.
    let generation = prepared.generation;
    let window = request_window(&prepared, handles).await;
    let chat_share = prepared.chat_share(window.clone().unwrap_or_default());
    let completed = match refuse_a_cut_request(&prepared, window) {
        Ok(()) => {
            research::complete_turn(
                &prepared.model_config,
                std::mem::take(&mut prepared.request),
                prepared.researcher.as_ref(),
                research::Limits::MESSAGE,
                dispatch_fn(handles),
                || turn_still_wanted(chat_id, generation, handles, cancelled),
            )
            .await
        }
        Err(error) => Err(error),
    };
    typing.abort();
    let (response, research_spend) = match completed {
        Ok(Some(done)) => (
            model_turn::require_reply_content(done.response),
            done.research,
        ),
        // The chat was reset, revoked or shut down during research.
        Ok(None) => return Ok(MessageOutcome::Superseded),
        Err(error) => (Err(error), None),
    };

    match response {
        Ok(mut response) => {
            if !worker_can_reply(chat_id, handles, cancelled).await {
                return Ok(MessageOutcome::Superseded);
            }
            let turn_items = std::mem::take(&mut response.turn_items);
            let mut reply_cost = cost::ReplyCost::for_response(&response, &prepared.model_config);
            if let (Some(spend), Some(researcher)) = (research_spend, &prepared.researcher) {
                reply_cost = reply_cost
                    .with_research(cost::ResearchCost::for_spend(&spend, &researcher.config));
            }
            // The cost joins the room's total only with the turn it paid for,
            // so a reply dropped by a reset never counts toward the new chat.
            let (committed, reset_rx, _conversation) = {
                let mut rooms = handles.rooms.lock().await;
                let committed = rooms.get_mut(chat_id).and_then(|room| match kind {
                    TurnKind::Conversation => room
                        .append_turn_if_generation(
                            prepared.generation,
                            prepared.model_config.wire_format,
                            turn_items,
                        )
                        .then(|| {
                            room.record_context(
                                prepared.model_config.wire_format,
                                reply_cost.usage.as_ref(),
                            );
                            room.record_question(asked);
                            room.memory = prepared.memory.clone();
                            room.cost.record_reply(
                                &reply_cost,
                                &prepared.model_config,
                                room.settings.shows_cost(false),
                                room.context_size(),
                            )
                        }),
                    // No conversation grows, so the cost line has no chat size;
                    // a standalone turn runs only in a shared group.
                    TurnKind::Standalone => (room.generation() == prepared.generation).then(|| {
                        room.cost.record_reply(
                            &reply_cost,
                            &prepared.model_config,
                            room.settings.shows_cost(true),
                            None,
                        )
                    }),
                });
                let reset_rx = committed.is_some().then(|| handles.reset_epoch.subscribe());
                let conversation = rooms.get(chat_id).map(RoomState::conversation);
                (committed, reset_rx, conversation)
            };
            match (committed, reset_rx) {
                (Some(cost_line), Some(reset_rx))
                    if worker_can_reply(chat_id, handles, cancelled).await =>
                {
                    // In a shared group the answer shows whose question it
                    // answers; elsewhere only when newer messages wait or it
                    // comes late, so it is clear which one it answers.
                    let quote = match kind {
                        TurnKind::Standalone => true,
                        TurnKind::Conversation => {
                            handles.waiting_conversation.is_some()
                                || messages_waiting(handles, chat_id)
                        }
                    };
                    let target = if quote {
                        Target::reply(chat_id, message_id)
                    } else {
                        Target::from(chat_id)
                    };
                    let storage = match kind {
                        TurnKind::Conversation => model_turn::ReplyStorage::Saved,
                        TurnKind::Standalone => model_turn::ReplyStorage::Standalone,
                    };
                    let delivery_telegram = handles.telegram.with_retry_cancel(reset_rx);
                    #[cfg(feature = "council")]
                    let track = handles.council.track(
                        chat_id,
                        &message,
                        _conversation.filter(|_| kind == TurnKind::Conversation),
                        &prepared.model_config.model_name,
                        &response.text,
                    );
                    #[cfg(not(feature = "council"))]
                    let track = |_| {};
                    let delivered = model_turn::send_response(
                        &delivery_telegram,
                        target,
                        response,
                        cost_line,
                        storage,
                        track,
                    )
                    .await;
                    if matches!(delivered, Err(model_turn::DeliveryError::Suppressed)) {
                        return Ok(MessageOutcome::Superseded);
                    }
                    let delivered = delivered.map_err(|error| match error {
                        model_turn::DeliveryError::Failed(message) => message,
                        model_turn::DeliveryError::Suppressed => unreachable!(),
                    });
                    if kind == TurnKind::Standalone {
                        return delivered.map(|()| MessageOutcome::Answered);
                    }
                    // Even an undelivered reply was committed, so the
                    // conversation may have reached its budget either way.
                    // A failed follow-up offer is logged and leaves the room
                    // un-offered, without turning an already-delivered reply
                    // into a turn error or breaking usage-pause recovery.
                    if let Err(error) = offer_summary_when_due(
                        chat_id,
                        handles,
                        cancelled,
                        prepared.model_config.auth,
                        prepared.model_config.summary_token_threshold(),
                    )
                    .await
                    {
                        log::warn!(
                            target: "tellm::telegram",
                            "summary offer not delivered chat_id={chat_id} error={error:?}"
                        );
                    }
                    delivered.map(|()| MessageOutcome::Answered)
                }
                _ => Ok(MessageOutcome::Superseded),
            }
        }
        Err(error) => {
            let restored = {
                let mut rooms = handles.rooms.lock().await;
                rooms.get_mut(chat_id).and_then(|room| {
                    let restored = room.restore_failed_turn(prepared.generation, prepared.rollback);
                    if restored && kind == TurnKind::Conversation && error.context_window {
                        room.at_limit = true;
                    }
                    restored.then(|| room.conversation())
                })
            };
            log::warn!(
                target: "tellm::model",
                "call failed chat_id={chat_id} context_window={} error={:?}",
                error.context_window,
                error.message
            );
            match (kind, restored) {
                (_, None) => Ok(MessageOutcome::Superseded),
                (TurnKind::Conversation, Some(conversation)) => {
                    let full_chat = match chat_share {
                        ChatShare::None => false,
                        ChatShare::Small => error.context_window,
                        ChatShare::Large => error.context_window || error.refused,
                    };
                    Ok(MessageOutcome::Failed(FailedTurn {
                        error,
                        conversation,
                        full_chat,
                    }))
                }
                (TurnKind::Standalone, Some(_)) => {
                    notify(
                        chat_id,
                        handles,
                        cancelled,
                        &model_turn::provider_error_reply(&error),
                    )
                    .await;
                    Ok(MessageOutcome::Handled)
                }
            }
        }
    }
}

/// Fails for a request that the model's server would cut to its window and
/// then answer as if nothing was missing, and when that window can't be found
/// out.
fn refuse_a_cut_request(
    prepared: &PreparedChatRequest,
    window: Result<Option<Window>, String>,
) -> Result<(), model_turn::TurnError> {
    let Some(window) = window? else {
        return Ok(());
    };
    let model_name = &prepared.model_config.model_name;
    let (chat, prompt) = (prepared.chat_tokens, prepared.prompt_words);
    match window.loss(chat, prompt, &prepared.request.input) {
        Some(loss) => Err(model_turn::cut_request(model_name, window, loss)),
        None => Ok(()),
    }
}

/// "on" or "off", naming the research model when the room's model searches
/// through one.
async fn web_search_state(enabled: bool, chat_id: i64, handles: &RuntimeHandles) -> String {
    if !enabled {
        return "off".to_string();
    }
    let config = handles.config.lock().await;
    let mut rooms = handles.rooms.lock().await;
    let room = rooms.get_or_default(chat_id);
    let model_key = selected_model_key(&config, room, chat_id);
    match config
        .models
        .get(&model_key)
        .and_then(|model| model.researcher.as_deref())
    {
        Some(researcher) => format!("on (research by {researcher})"),
        None => "on".to_string(),
    }
}

/// Whether a turn in progress should go on: the worker may still reply, and
/// the room's conversation is the one the turn started in (a terminal
/// `reset` or `/new` starts another without cancelling the worker).
async fn turn_still_wanted(
    chat_id: i64,
    generation: u64,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
) -> bool {
    if !worker_can_reply(chat_id, handles, cancelled).await {
        return false;
    }
    let rooms = handles.rooms.lock().await;
    rooms
        .get(chat_id)
        .is_some_and(|room| room.generation() == generation)
}

/// Runs after each committed reply. A chat that reached its budget gets a
/// one-time offer: a message with buttons to summarize it into a new one, start
/// a new chat, or keep going. Nothing goes to the model until "Summarize" is
/// pressed, since a summary is one more request over the whole conversation. An
/// offer that couldn't be sent leaves the chat un-offered, so it is made again
/// after a later reply if the chat is still at its budget.
async fn offer_summary_when_due(
    chat_id: i64,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
    auth: tellm_config::ModelAuth,
    summary_tokens: u64,
) -> Result<(), String> {
    if !worker_can_reply(chat_id, handles, cancelled).await {
        return Ok(());
    }
    let (due, reset_rx) = {
        let rooms = handles.rooms.lock().await;
        let due = rooms.get(chat_id).and_then(|room| {
            let trigger = room.summary_offer_due(auth, summary_tokens)?;
            let (kept, files) = (room.kept_by_summary(), room.holds_files());
            let offer = trigger.offer(kept, files);
            let fallback = trigger.offer_fallback(kept, files);
            Some((offer, fallback, room.generation()))
        });
        let reset_rx = due.is_some().then(|| handles.reset_epoch.subscribe());
        (due, reset_rx)
    };
    let (Some((offer, fallback, generation)), Some(reset_rx)) = (due, reset_rx) else {
        return Ok(());
    };
    let message_id = match handles
        .telegram
        .with_retry_cancel(reset_rx)
        .send_buttons_with_fallback(chat_id, &offer, &buttons::summary_offer(), &fallback)
        .await
    {
        Ok(message_id) => message_id,
        Err(error) if error.is_retry_suppressed() => return Ok(()),
        Err(error) => return Err(error.to_string()),
    };
    let still_current = if cancelled.load(Ordering::Acquire) {
        false
    } else {
        let mut rooms = handles.rooms.lock().await;
        if let Some(room) = rooms.get_mut(chat_id).filter(|room| {
            room.generation() == generation && room.summary_offer == SummaryOffer::NotMade
        }) {
            room.summary_offer = match message_id {
                Some(message_id) => SummaryOffer::Open {
                    chat_id,
                    message_id,
                },
                None => SummaryOffer::Closed,
            };
            true
        } else {
            false
        }
    };
    if !still_current
        && let Some(message_id) = message_id
        && worker_can_reply(chat_id, handles, cancelled).await
    {
        remove_buttons(chat_id, message_id, handles).await;
    }
    Ok(())
}

/// Sends a notice whose loss must not stop the work around it; a failure
/// is logged instead.
async fn send_best_effort(handles: &RuntimeHandles, chat_id: i64, text: &str) {
    if let Err(error) = send_command_reply(handles, chat_id, text).await {
        log::warn!(
            target: "tellm::telegram",
            "notice not delivered chat_id={chat_id} error={error:?}"
        );
    }
}

/// Asks the room's model for notes on the older part of the conversation and
/// starts a new conversation that carries them and the newest turns
/// (`/summary`, also the "Summarize" button under the offer). A part that
/// one request can't take in is split over two. The summary is the old
/// conversation's last reply: what its requests cost, failed ones included,
/// joins that conversation's total. One that fails, or runs out of requests
/// before it covered that part, leaves the rest of the conversation as it
/// was, after the notes it has so far.
async fn summarize_into_new_chat(
    chat_id: i64,
    scope: SummaryScope,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
) -> Result<SummaryEnd, String> {
    let start = {
        let mut rooms = handles.rooms.lock().await;
        let room = rooms.get_or_default(chat_id);
        match room.settings.mode {
            ChatMode::Message => Err(summary::NOTHING_TO_SUMMARIZE_IN_MESSAGE_MODE),
            ChatMode::Chat if room.history.is_empty() => Err(match room.summary {
                Some(_) => summary::NOTHING_NEW_TO_SUMMARIZE,
                None => summary::NOTHING_TO_SUMMARIZE,
            }),
            ChatMode::Chat => {
                let kept = match scope.keeps_newest {
                    true => room.kept_by_summary(),
                    false => 0,
                };
                room.plan_summary(kept);
                Ok((room.generation(), room.largest_turn()))
            }
        }
    };
    let (mut generation, largest) = match start {
        Ok(start) => start,
        Err(reply) => {
            send_command_reply(handles, chat_id, reply).await?;
            return Ok(SummaryEnd::Failed);
        }
    };

    let typing = AbortOnDrop(spawn_typing_indicator(handles.telegram.clone(), chat_id));
    let mut spent = SummarySpend::default();
    let mut stored_parts = 0;
    let mut most_turns = usize::MAX;
    // Why the provider turned down the oldest exchange on its own.
    let mut refusal = None;
    let mut left_out = None;
    let unfinished = loop {
        let part = PartLimits {
            most_turns,
            refused_oldest: refusal.is_some(),
            largest,
            requests: scope.requests.saturating_sub(spent.answered.len()),
        };
        let part = summarize_part(chat_id, generation, part, &mut spent, handles, cancelled);
        let part = match part.await {
            Ok(part) => part,
            // Such as a model that was removed from the config meanwhile.
            Err(error) if stored_parts > 0 => SummaryPart::Failed {
                error: SummaryError {
                    turn: error.into(),
                    incomplete: false,
                },
                turns: 0,
            },
            Err(error) => return Err(error),
        };
        match part {
            SummaryPart::Stored {
                generation: stored,
                finished,
                without,
            } => {
                generation = stored;
                stored_parts += 1;
                most_turns = usize::MAX;
                refusal = None;
                left_out = left_out.or(without);
                if finished {
                    break None;
                }
            }
            SummaryPart::Failed { error, turns }
                if error.turn.only_input_too_large() && turns > 1 =>
            {
                log::info!(
                    target: "tellm::model",
                    "summary input over the context window; sending half of it turns={turns}"
                );
                most_turns = turns / 2;
            }
            SummaryPart::Failed { error, turns: 1 }
                if error.turn.only_input_too_large() && refusal.is_none() =>
            {
                most_turns = usize::MAX;
                refusal = Some(error);
            }
            SummaryPart::NoRoom => {
                break Some(refusal.map_or(Unfinished::NoRoom, Unfinished::Failed));
            }
            SummaryPart::OutOfRequests => break Some(Unfinished::OutOfRequests),
            SummaryPart::Failed { error, .. } => {
                log::warn!(
                    target: "tellm::model",
                    "summary failed chat_id={chat_id} stored_parts={stored_parts} error={:?}",
                    error.turn.message
                );
                break Some(Unfinished::Failed(error));
            }
            SummaryPart::NothingToReplay => {
                send_command_reply(handles, chat_id, summary::NOTHING_TO_SUMMARIZE).await?;
                return Ok(SummaryEnd::Failed);
            }
            // A reset, revocation or shutdown: nothing failed, so nothing is
            // counted or said.
            SummaryPart::Superseded => return Ok(SummaryEnd::Failed),
        }
    };
    typing.abort();
    if !worker_can_reply(chat_id, handles, cancelled).await {
        return Ok(SummaryEnd::Failed);
    }

    let requests_left = scope.requests.saturating_sub(spent.answered.len());
    let end = match &unfinished {
        Some(Unfinished::Failed(_)) => SummaryEnd::Failed,
        Some(Unfinished::NoRoom) if stored_parts == 0 => SummaryEnd::Failed,
        None | Some(Unfinished::NoRoom | Unfinished::OutOfRequests) => {
            SummaryEnd::MadeRoom { requests_left }
        }
    };
    let (reply, reset_rx, keyboard) = {
        let mut rooms = handles.rooms.lock().await;
        let Some(room) = rooms
            .get_mut(chat_id)
            .filter(|room| room.generation() == generation)
        else {
            return Ok(SummaryEnd::Failed);
        };
        let answered = spent.model_config.as_ref();
        let answered = answered.filter(|_| !spent.answered.is_empty());
        let cost_line = answered.and_then(|model_config| {
            let shown = room.settings.shows_cost(false);
            let cost = cost::ReplyCost::for_summary(&spent.answered, model_config);
            room.cost.record_reply(&cost, model_config, shown, None)
        });
        let notes = room.summary.as_deref().unwrap_or_default();
        let mut reply = match &unfinished {
            // All there was to do was to leave an exchange out.
            None if answered.is_none() => String::new(),
            None => summary::carried_reply(notes, room.turn_count()),
            Some(Unfinished::NoRoom) if stored_parts == 0 => summary::no_room_reply(),
            Some(Unfinished::Failed(error)) if stored_parts == 0 => match error.incomplete {
                true => summary::incomplete_reply(),
                false => summary::failed_reply(&error.turn.message),
            },
            Some(stopped) => {
                let stopped = match stopped {
                    Unfinished::Failed(error) => Stopped::Failed(&error.turn.message),
                    Unfinished::OutOfRequests => Stopped::OutOfRequests,
                    Unfinished::NoRoom => Stopped::NoRoom,
                };
                summary::partly_done_reply(notes, stopped)
            }
        };
        if let Some(line) = cost_line {
            reply = model_turn::with_cost_line(&reply, &line);
        }
        // A typed summary can change history without completing the
        // plan. Retire the old question before a fresh budget can start.
        let keyboard =
            if stored_parts > 0 && matches!(room.summary_offer, SummaryOffer::Open { .. }) {
                room.summary_offer.close()
            } else {
                None
            };
        match (&unfinished, &spent.model_config) {
            (None, Some(model)) => {
                room.start_from_summary(model.auth, model.summary_token_threshold());
            }
            (Some(Unfinished::Failed(error)), _) => room.at_limit |= error.turn.context_window,
            (Some(Unfinished::OutOfRequests | Unfinished::NoRoom), _) | (None, None) => {}
        }
        (reply, handles.reset_epoch.subscribe(), keyboard)
    };
    if let Some(id) = keyboard {
        remove_buttons(chat_id, id, handles).await;
    }
    let telegram = handles.telegram.with_retry_cancel(reset_rx);
    let mut delivered = match reply.is_empty() {
        true => Ok(()),
        false => telegram.send_message(chat_id, &reply).await,
    };
    // What is gone gets named even when the notes didn't arrive.
    if let Some(asked) = left_out {
        let notice = summary::left_out_notice(&asked.name);
        let target = Target::reply(chat_id, asked.message_id);
        let named = match telegram.send_message(target, &notice).await {
            // Telegram won't let it be a reply. The notice names the message.
            Err(TelegramError::Api { code: 400, .. }) => {
                telegram.send_message(chat_id, &notice).await
            }
            named => named,
        };
        delivered = delivered.and(named);
    }
    match delivered {
        Err(error) if !error.is_retry_suppressed() => {
            // The notes are in place all the same.
            report_failure(chat_id, handles, cancelled, &error.to_string()).await;
        }
        _ => {}
    }
    Ok(end)
}

/// Which part of the conversation a summary covers, and in how many requests.
struct SummaryScope {
    /// Whether the newest quarter stays word for word.
    keeps_newest: bool,
    requests: usize,
}

impl SummaryScope {
    const OLDER_PART: Self = Self {
        keeps_newest: true,
        requests: summary::MAX_REQUESTS,
    };
}

/// What a summary did for a message that waits for room in the chat.
#[derive(Debug, PartialEq, Eq)]
enum SummaryEnd {
    /// The chat is smaller now, and nothing failed. The summary could have
    /// made this many more requests.
    MadeRoom { requests_left: usize },
    /// It failed, whether or not it had stored notes on a part by then, or
    /// there was nothing it could do.
    Failed,
}

/// Why a summary ended before it covered all it was to cover.
enum Unfinished {
    Failed(SummaryError),
    /// It has no room for the next turn and can't leave that one out.
    NoRoom,
    /// Its requests are used up; the last one stored its notes.
    OutOfRequests,
}

/// What the requests of one summary used together, whether or not their
/// replies were any use.
#[derive(Default)]
struct SummarySpend {
    /// What each request the model answered reported.
    answered: Vec<Option<tellm_core::Usage>>,
    /// The model they went to.
    model_config: Option<ModelConfig>,
}

/// What one summary request led to.
enum SummaryPart {
    /// Its notes replaced the turns it covered. `finished` when only the
    /// turns that stay are left. `without` is the question of a turn that had
    /// no room and is gone with them.
    Stored {
        generation: u64,
        finished: bool,
        without: Option<Asked>,
    },
    /// The conversation is as it was before this request of `turns` turns.
    Failed { error: SummaryError, turns: usize },
    /// The oldest turn is too large for a summary and can't be left out.
    NoRoom,
    /// It would have been one request too many.
    OutOfRequests,
    /// The room's model uses another wire format than the history was
    /// written in, so there is nothing this model can replay.
    NothingToReplay,
    /// The conversation isn't the one being summarized any more.
    Superseded,
}

#[derive(Debug)]
struct SummaryError {
    turn: model_turn::TurnError,
    incomplete: bool,
}

/// How far one part of a summary may go.
struct PartLimits {
    /// The most turns to take in.
    most_turns: usize,
    /// Whether the provider turned down the oldest turn on its own.
    refused_oldest: bool,
    /// The one turn that may be left out (see [`RoomState::largest_turn`]).
    largest: Option<usize>,
    /// The requests the summary has left.
    requests: usize,
}

/// Asks for the notes of one part: a request with as many of the
/// conversation's oldest turns as leave room for them. It is built exactly
/// like a turn in the room (model, system prompt, history, tools and
/// effort), so only its user message differs from what the provider has
/// cached. The notes are stored at once, so that a failure of the next
/// request neither loses them nor bills them again, and `spent` counts
/// whatever the model answered. An oldest turn that is too large for a
/// summary goes only together with what the notes cover, so a request that
/// fails loses nothing.
async fn summarize_part(
    chat_id: i64,
    generation: u64,
    limits: PartLimits,
    spent: &mut SummarySpend,
    handles: &RuntimeHandles,
    cancelled: &AtomicBool,
) -> Result<SummaryPart, String> {
    let input = vec![ContentPart::Text {
        text: summary::SUMMARY_REQUEST.to_string(),
    }];
    let Some(mut prepared) = build_chat_request(chat_id, input, handles).await? else {
        return Ok(SummaryPart::Superseded);
    };
    if prepared.rollback.is_some() {
        // Preparing the request took the history out for the new wire format.
        // The next ordinary turn announces that reset.
        let mut rooms = handles.rooms.lock().await;
        let restored = rooms
            .get_mut(chat_id)
            .is_some_and(|room| room.restore_failed_turn(prepared.generation, prepared.rollback));
        return Ok(if restored {
            SummaryPart::NothingToReplay
        } else {
            SummaryPart::Superseded
        });
    }
    if prepared.generation != generation {
        return Ok(SummaryPart::Superseded);
    }
    let window = match request_window(&prepared, handles).await {
        Ok(window) => window,
        Err(error) => {
            let error = SummaryError {
                turn: error.into(),
                incomplete: false,
            };
            return Ok(SummaryPart::Failed { error, turns: 0 });
        }
    };
    let model_config = prepared.model_config;
    spent.model_config = Some(model_config.clone());
    let (turns, without) = {
        let mut rooms = handles.rooms.lock().await;
        let room = rooms.get_mut(chat_id);
        let Some(room) = room.filter(|room| room.generation() == generation) else {
            return Ok(SummaryPart::Superseded);
        };
        let rest = room.rest_to_summarize(window, limits.refused_oldest, limits.largest);
        let Some(rest) = rest else {
            return Ok(SummaryPart::NoRoom);
        };
        let without = (rest.turn_count() < room.turn_count()).then(|| room.oldest_question());
        if rest.turns_to_summarize() == 0 {
            // Nothing is left to write notes on.
            *room = rest;
            return Ok(SummaryPart::Stored {
                generation: room.generation(),
                finished: true,
                without: without.flatten(),
            });
        }
        if limits.requests == 0 {
            return Ok(SummaryPart::OutOfRequests);
        }
        let turns = rest.next_summary_part(window).min(limits.most_turns);
        prepared.request.history = rest.oldest_turns(turns);
        (turns, without)
    };

    // The request keeps the conversation's tools, research included, so the
    // provider's cache still matches; a research call is refused.
    let done = research::complete_turn(
        &model_config,
        prepared.request,
        None,
        research::Limits::summary(limits.requests),
        dispatch_fn(handles),
        || turn_still_wanted(chat_id, generation, handles, cancelled),
    )
    .await;
    let response = match done {
        Ok(Some(done)) => done.response,
        Ok(None) => return Ok(SummaryPart::Superseded),
        Err(turn) => {
            spent.answered.extend(turn.answered.iter().copied());
            let error = SummaryError {
                turn,
                incomplete: false,
            };
            return Ok(SummaryPart::Failed { error, turns });
        }
    };
    spent.answered.extend(response.answered_requests());
    let notes = response.text.trim().to_string();
    if response.incomplete || notes.is_empty() {
        let message = if response.incomplete {
            summary::INCOMPLETE_SUMMARY_ERROR
        } else {
            summary::EMPTY_SUMMARY_ERROR
        };
        let error = SummaryError {
            turn: message.to_string().into(),
            incomplete: response.incomplete,
        };
        return Ok(SummaryPart::Failed { error, turns });
    }
    if !worker_can_reply(chat_id, handles, cancelled).await {
        return Ok(SummaryPart::Superseded);
    }
    let mut rooms = handles.rooms.lock().await;
    let Some(room) = rooms
        .get_mut(chat_id)
        .filter(|room| room.generation() == generation)
    else {
        return Ok(SummaryPart::Superseded);
    };
    room.condense(turns + usize::from(without.is_some()), notes);
    Ok(SummaryPart::Stored {
        generation: room.generation(),
        finished: room.turns_to_summarize() == 0,
        without: without.flatten(),
    })
}

async fn build_chat_request(
    chat_id: i64,
    input: Vec<ContentPart>,
    handles: &RuntimeHandles,
) -> Result<Option<PreparedChatRequest>, String> {
    if !chat_is_allowed(chat_id, handles).await {
        return Err("chat access was revoked".to_string());
    }
    // Read before taking the room locks. Commands and turns for this chat
    // share its queue, so the room's memory setting can't change meanwhile.
    let fresh_memory = if memory_enabled_in(chat_id, handles).await {
        memory::for_new_conversation(Some(memory::load(&handles.memory_file).await))
    } else {
        ConversationMemory::default()
    };
    let config = handles.config.lock().await;
    let mut rooms = handles.rooms.lock().await;
    let room = rooms.get_or_default(chat_id);
    // A reset can also land during an attachment or memory read. Check
    // under the same lock that captures the new turn's generation.
    if handles
        .waiting_conversation
        .is_some_and(|id| id != room.conversation())
    {
        return Ok(None);
    }
    let model_key = selected_model_key(&config, room, chat_id);
    let model_config = config
        .models
        .get(&model_key)
        .cloned()
        .ok_or_else(|| format!("configured model \"{model_key}\" was not found"))?;
    // Resolved before the turn begins: preparing it may already reset the
    // room's history for a new wire format, and nothing after that may fail.
    let researcher = model_turn::research_model_for(&config, &model_config)?;
    Ok(Some(model_turn::prepare_chat_request(
        room,
        model_config,
        researcher,
        input,
        fresh_memory,
    )))
}

/// A shared group's request: the room's model and settings, without its
/// history, memory or summary.
async fn build_standalone_request(
    chat_id: i64,
    input: Vec<ContentPart>,
    handles: &RuntimeHandles,
) -> Result<PreparedChatRequest, String> {
    if !chat_is_allowed(chat_id, handles).await {
        return Err("chat access was revoked".to_string());
    }
    let config = handles.config.lock().await;
    let mut rooms = handles.rooms.lock().await;
    let room = rooms.get_or_default(chat_id);
    let model_key = selected_model_key(&config, room, chat_id);
    let model_config = config
        .models
        .get(&model_key)
        .cloned()
        .ok_or_else(|| format!("configured model \"{model_key}\" was not found"))?;
    let researcher = model_turn::research_model_for(&config, &model_config)?;
    Ok(model_turn::prepare_standalone_request(
        room,
        model_config,
        researcher,
        input,
    ))
}

async fn memory_enabled_in(chat_id: i64, handles: &RuntimeHandles) -> bool {
    let config = handles.config.lock().await;
    let rooms = handles.rooms.lock().await;
    let setting = rooms.get(chat_id).and_then(|room| room.settings.memory);
    memory::enabled_in(setting, chat_id, &config.telegram.owner_user_ids)
}

#[cfg(unix)]
async fn shutdown_signal() -> &'static str {
    use tokio::signal::unix::{SignalKind, signal};

    let mut sigint = signal(SignalKind::interrupt()).expect("install SIGINT handler");
    let mut sigterm = signal(SignalKind::terminate()).expect("install SIGTERM handler");
    tokio::select! {
        _ = sigint.recv() => "SIGINT",
        _ = sigterm.recv() => "SIGTERM",
    }
}

#[cfg(not(unix))]
async fn shutdown_signal() -> &'static str {
    let _ = tokio::signal::ctrl_c().await;
    "Ctrl-C"
}

async fn handle_allow_chat(
    requester_chat_id: i64,
    target_chat_id: i64,
    handles: &RuntimeHandles,
) -> Result<(), String> {
    let changed = update_config(handles, move |config| {
        let changed = config.telegram.allow(target_chat_id);
        (changed, changed)
    })
    .await
    .map_err(|error| format!("failed to persist allowed chat {target_chat_id}: {error}"))?;

    {
        let mut access = handles.access.lock().await;
        access.allow_chat(target_chat_id);
    }

    warn_privacy_mode(target_chat_id, handles);

    // The approved room gets the setup prompt too — approval via /allow must
    // feel the same as approval via /pair (best-effort: the bot may not be a
    // member of the target chat yet).
    if changed && target_chat_id != requester_chat_id {
        let setup = room_setup_reply(target_chat_id, false, handles).await;
        let _ = send_room_setup(target_chat_id, setup, handles).await;
    }

    let reply = if changed {
        format!("Allowed chat {target_chat_id}.")
    } else {
        format!("Chat {target_chat_id} is already allowed.")
    };
    send_command_reply(handles, requester_chat_id, &reply).await
}

async fn handle_deny_chat(
    requester_chat_id: i64,
    target_chat_id: i64,
    handles: &RuntimeHandles,
) -> Result<(), String> {
    // A command that denies its own chat is allowed to finish the
    // confirmation reply; its worker exits before dequeuing anything else.
    let removed = revoke_chat(target_chat_id, target_chat_id != requester_chat_id, handles).await?;
    send_command_reply(
        handles,
        requester_chat_id,
        &format_deny_chat_reply(target_chat_id, removed.as_ref()),
    )
    .await
}

/// Ends a chat's access: its config entry (approval, access and model
/// pin), the live access check, its worker, and its room. `abort_worker` is
/// false only when the chat's own worker is running this, so it can still
/// reply. Returns the config entry it removed.
async fn revoke_chat(
    target_chat_id: i64,
    abort_worker: bool,
    handles: &RuntimeHandles,
) -> Result<Option<ChatConfig>, String> {
    let removed = {
        let mut config = handles.config.lock().await;
        let before = config.clone();
        let removed = config.telegram.remove(target_chat_id);

        // Revocation is a live safety boundary, not a consequence of disk
        // latency. Close it before waiting behind any older persistence work
        // so an in-flight provider result cannot commit or send in the gap.
        let was_allowed = {
            let mut access = handles.access.lock().await;
            let was_allowed = access.is_chat_allowed(target_chat_id);
            access.deny_chat(target_chat_id);
            was_allowed
        };
        // Flip the cancellation flag before aborting so even a provider future
        // racing its final commit sees revocation synchronously.
        cancel_chat_worker(&handles.workers, target_chat_id, abort_worker);
        #[cfg(feature = "council")]
        handles.council.forget(Some(target_chat_id));

        // The file gets the same change, applied to it as it is on disk.
        if removed.is_some()
            && let Err(error) = handles
                .persistence
                .update_config(move |config| {
                    config.telegram.remove(target_chat_id);
                })
                .await
        {
            *config = before;
            if was_allowed {
                handles.access.lock().await.allow_chat(target_chat_id);
            }
            // Only a self-deny leaves the task alive. Restore its flag so
            // the normal worker error reply can report the failed save;
            // an aborted target worker and its queued work stay dropped.
            if !abort_worker {
                reactivate_chat_worker(&handles.workers, target_chat_id);
            }
            return Err(format!(
                "failed to persist denied chat {target_chat_id}: {error}"
            ));
        }
        removed
    };

    clear_menus(target_chat_id, handles).await;
    if let Err(error) = handles
        .persistence
        .remove_room(&handles.rooms, target_chat_id)
        .await
    {
        // Access remains denied and the in-memory room remains absent. A
        // later settings save retries the complete snapshot; never recreate a
        // denied room merely because cleanup persistence failed.
        return Err(format!(
            "chat {target_chat_id} was denied, but its room cleanup could not be persisted: {error}"
        ));
    }
    Ok(removed)
}

async fn handle_pair_attempt(
    chat_id: i64,
    code: String,
    pairer_user_id: Option<i64>,
    handles: &RuntimeHandles,
) -> Result<(), String> {
    let attempt = check_pair_code(chat_id, &code, handles).await;
    finish_pair_attempt(chat_id, attempt, pairer_user_id, handles).await
}

/// `/pair CODE` from a chat that is not allowed yet, run by the poll loop.
/// The code is checked here, in update order, so every attempt counts once
/// and in sequence. Saving and replying run on their own task: a slow
/// Telegram call or disk write must not hold up updates for every other
/// chat, and a stranger's chat can send `/pair` as often as it likes.
async fn start_pair_attempt(
    chat_id: i64,
    code: &str,
    pairer_user_id: Option<i64>,
    handles: &RuntimeHandles,
) -> tokio::task::JoinHandle<()> {
    let attempt = check_pair_code(chat_id, code, handles).await;
    let handles = handles.clone();
    tokio::spawn(async move {
        if let Err(error) = finish_pair_attempt(chat_id, attempt, pairer_user_id, &handles).await {
            log::warn!(
                target: "tellm::access",
                "pairing attempt failed chat_id={chat_id} error={error:?}"
            );
        }
    })
}

async fn check_pair_code(chat_id: i64, code: &str, handles: &RuntimeHandles) -> PairingAttempt {
    handles
        .access
        .lock()
        .await
        .attempt_pair(chat_id, code, now_access_time())
}

/// Saves a successful pairing and sends the reply for any attempt.
async fn finish_pair_attempt(
    chat_id: i64,
    attempt: PairingAttempt,
    pairer_user_id: Option<i64>,
    handles: &RuntimeHandles,
) -> Result<(), String> {
    match attempt {
        PairingAttempt::Paired => {
            let became_owner = match persist_provisional_pair(chat_id, pairer_user_id, handles)
                .await
            {
                Ok(became_owner) => became_owner,
                Err(error) => {
                    let _ = handles
                        .telegram
                        .send_message(
                            chat_id,
                            "Pairing could not be saved, so this chat remains denied. Contact the bot owner after fixing local config storage.",
                        )
                        .await;
                    return Err(error);
                }
            };
            if let Some(user_id) = pairer_user_id.filter(|_| became_owner) {
                // Apply to the live access set too, or the new owner is
                // rejected until restart.
                let mut access = handles.access.lock().await;
                access.add_owner(user_id);
            }
            warn_privacy_mode(chat_id, handles);
            let mut setup = room_setup_reply(chat_id, became_owner, handles).await;
            if pairer_user_id.is_none() {
                setup.text.push_str("\n\n");
                setup.text.push_str(NO_OWNER_FROM_PAIRING);
            }
            send_room_setup(chat_id, setup, handles).await
        }
        PairingAttempt::AlreadyAllowed => {
            send_command_reply(handles, chat_id, "This chat is already paired.").await
        }
        PairingAttempt::Rejected { attempts_remaining } => {
            let current_code = {
                let access = handles.access.lock().await;
                access.room_code(chat_id).map(str::to_string)
            };
            if let Some(code) = current_code {
                log::info!(
                    target: "tellm::access",
                    "current pairing code chat_id={chat_id} pairing_code={code}"
                );
            }
            send_command_reply(
                handles,
                chat_id,
                &format!("Pairing code rejected. Attempts remaining: {attempts_remaining}."),
            )
            .await
        }
        PairingAttempt::LockedOut { until } => {
            send_command_reply(
                handles,
                chat_id,
                &format!(
                    "Too many pairing attempts. Try again after Unix time {}.",
                    until.as_unix_seconds()
                ),
            )
            .await
        }
        PairingAttempt::Disabled { just_disabled } => {
            if just_disabled {
                log::error!(
                    target: "tellm::access",
                    "pairing disabled after {MAX_FAILED_PAIRINGS_PER_PROCESS} wrong codes across all chats; last chat_id={chat_id} action=\"restart tellm to pair a new chat; owners can still add the bot to groups\""
                );
            }
            send_command_reply(handles, chat_id, PAIRING_DISABLED_REPLY).await
        }
    }
}

const PAIRING_DISABLED_REPLY: &str = "Pairing is turned off after too many wrong codes. The bot owner can restart tellm to turn it back on.";

/// Added to the room setup when the `/pair` that approved the chat came from
/// no person's own account, such as an anonymous admin's.
const NO_OWNER_FROM_PAIRING: &str = "No owner was registered: this /pair was sent \
     on behalf of the chat, not from your own account. To become the bot's owner, \
     pair a direct chat with the bot.";

async fn persist_provisional_pair(
    chat_id: i64,
    pairer_user_id: Option<i64>,
    handles: &RuntimeHandles,
) -> Result<bool, String> {
    match persist_paired_chat(chat_id, pairer_user_id, handles).await {
        Ok(became_owner) => Ok(became_owner),
        Err(error) => {
            // attempt_pair grants live access after a constant-time code
            // match. Revoke that provisional grant if durability fails, or
            // the room would remain usable until restart.
            handles.access.lock().await.deny_chat(chat_id);
            Err(format!(
                "pairing matched but could not be persisted; access was revoked: {error}"
            ))
        }
    }
}

fn pair_code_from_message(message: &IncomingMessage, bot_username: Option<&str>) -> Option<String> {
    let text = model_turn::message_text(message)?;
    commands::pair_code(text, bot_username).map(str::to_string)
}

/// Compute what the room's effective model can honor. Statically
/// knowable from the wire format plus endpoint checks; model-level variation
/// inside a capable format stays a request-time error.
fn room_capabilities(
    config: &Config,
    room: &RoomState,
    chat_id: i64,
) -> commands::RoomCapabilities {
    model_capabilities(config, selected_model_key(config, room, chat_id))
}

fn model_capabilities(config: &Config, model_key: String) -> commands::RoomCapabilities {
    let Some(model) = config.models.get(&model_key) else {
        return commands::RoomCapabilities::permissive();
    };

    let (web_search, image_generation, endpoint) = match model.wire_format {
        WireFormat::Anthropic => (true, false, "Anthropic Messages"),
        // The plan route runs web search but not image generation
        // (DESIGN.md § ChatGPT sign-in).
        WireFormat::Responses if model.auth == tellm_config::ModelAuth::ChatGpt => {
            (true, false, "ChatGPT plan")
        }
        WireFormat::Responses => {
            if tellm_openai::is_xai_endpoint(model.base_url.as_deref(), &model.model_name) {
                (true, true, "xAI Responses")
            } else if tellm_openai::is_meta_model_api_endpoint(
                model.base_url.as_deref(),
                &model.model_name,
            ) {
                (true, false, "Meta Model API Responses")
            } else {
                (true, true, "OpenAI Responses")
            }
        }
        WireFormat::Compat => (false, false, "chat-completions endpoint"),
        WireFormat::Gemini => (
            true,
            tellm_gemini::is_image_generation_model(&model.model_name),
            "Gemini Interactions",
        ),
    };

    commands::RoomCapabilities {
        web_search,
        image_generation,
        model_key,
        endpoint: endpoint.to_string(),
    }
}

/// Turns off the room settings its model can't use. A setting chosen under
/// the old model would otherwise make every message after a model switch
/// fail with a capability error. Returns the line that says so, if any.
fn drop_unsupported_settings(
    room: &mut RoomState,
    capabilities: &commands::RoomCapabilities,
) -> Option<String> {
    let web_search = room.settings.web_search && !capabilities.web_search;
    let image_generation = room.settings.image_generation && !capabilities.image_generation;
    if web_search {
        room.set_web_search(false);
    }
    if image_generation {
        room.settings.image_generation = false;
    }
    let (what, pronoun) = match (web_search, image_generation) {
        (true, true) => ("Web search and image generation are", "them"),
        (true, false) => ("Web search is", "it"),
        (false, true) => ("Image generation is", "it"),
        (false, false) => return None,
    };
    Some(format!(
        "{what} now off: {} doesn't support {pronoun}.",
        capabilities.model_key
    ))
}

fn with_settings_note(reply: String, note: Option<String>) -> String {
    match note {
        Some(note) => format!("{reply}\n{note}"),
        None => reply,
    }
}

/// Persist a newly paired chat and register the pairing user as an owner.
/// Privileged commands are user-gated, so a fresh install gets a fully
/// empowered owner from the first successful /pair. Returns whether a new
/// owner was recorded.
async fn persist_paired_chat(
    chat_id: i64,
    pairer_user_id: Option<i64>,
    handles: &RuntimeHandles,
) -> Result<bool, String> {
    update_config(handles, move |config| {
        let mut changed = config.telegram.allow(chat_id);
        // Code pairing proves console access: record the pairing USER as an
        // owner. Owners are the sole privilege concept; chats never confer it.
        let mut became_owner = false;
        if let Some(user_id) = pairer_user_id
            && !config.telegram.owner_user_ids.contains(&user_id)
        {
            config.telegram.owner_user_ids.push(user_id);
            became_owner = true;
            changed = true;
        }
        (changed, became_owner)
    })
    .await
}

/// Changes the runtime's config and config.toml together. `change` runs on
/// the in-memory copy and, when it reports a change, again on the file as it
/// is on disk, so edits the owner made to the file since startup are kept. A
/// failed write restores the in-memory copy. Returns what `change` returned
/// for the in-memory copy.
async fn update_config<T>(
    handles: &RuntimeHandles,
    change: impl Fn(&mut Config) -> (bool, T) + Send + Sync + 'static,
) -> Result<T, String> {
    let change = Arc::new(change);
    let mut config = handles.config.lock().await;
    let before = config.clone();
    let (changed, value) = change(&mut config);
    if changed {
        let on_disk = Arc::clone(&change);
        let saved = handles
            .persistence
            .update_config(move |config| {
                on_disk(config);
            })
            .await;
        if let Err(error) = saved {
            *config = before;
            return Err(error);
        }
    }
    Ok(value)
}

/// Runs synchronous secret presence check off Tokio worker threads.
async fn secret_is_set(secret_name: &str, secrets: &RuntimeSecrets) -> Result<bool, String> {
    let secret_name = secret_name.to_string();
    let secrets = secrets.clone();
    spawn_blocking(move || (secrets.has_secret)(&secret_name))
        .await
        .map_err(|error| format!("secret lookup task failed: {error}"))
}

/// Builds the `/model add` provider catalog off Tokio worker threads so
/// keychain reads never stall other chats.
async fn model_catalog_reply_async(
    configured: BTreeSet<String>,
    secrets: &RuntimeSecrets,
) -> Result<String, String> {
    let secrets = secrets.clone();
    spawn_blocking(move || model_catalog_reply(&configured, &secrets))
        .await
        .map_err(|error| format!("secret lookup task failed: {error}"))
}

/// The provider catalog for /model add: every preset as a tappable command,
/// with configured/key status.
fn model_catalog_reply(configured: &BTreeSet<String>, secrets: &RuntimeSecrets) -> String {
    let mut reply = "Provider catalog:\n\n".to_string();
    for preset in crate::wizard::provider_presets() {
        let status = if configured.contains(preset.key) {
            "configured"
        } else if (secrets.has_secret)(preset.api_key_secret) {
            "key ready"
        } else {
            "needs key"
        };
        reply.push_str(&format!(
            "- /model add {} — {} ({status})\n",
            preset.key, preset.label
        ));
    }
    reply.push_str(
        "\nUse /model add KEY to add a preset, or to enter the api_key_secret for a custom model already in config.toml. If its key is missing, tellm asks for it in this terminal.",
    );
    reply
}

async fn handle_configured_model_secret(
    chat_id: i64,
    model_key: String,
    handles: &RuntimeHandles,
) -> Result<(), String> {
    let configured_model_secret = {
        let config = handles.config.lock().await;
        config.models.get(&model_key).map(|model| match model.auth {
            tellm_config::ModelAuth::ApiKey => Ok(model.api_key_secret.clone()),
            tellm_config::ModelAuth::ChatGpt => Err(()),
        })
    };
    let configured_model_secret = match configured_model_secret {
        Some(Err(())) => {
            let reply = configured_plan_model_reply(&model_key);
            return send_command_reply(handles, chat_id, &reply).await;
        }
        Some(Ok(secret)) => Some(secret),
        None => None,
    };

    match configured_model_secret {
        Some(Some(secret_name)) => {
            let base_reply = configured_model_base_reply(&model_key);
            if secret_is_set(&secret_name, &handles.secrets).await? {
                let reply = model_key_ready_reply(&base_reply, &model_key);
                send_command_reply(handles, chat_id, &reply).await
            } else {
                prompt_for_model_secret(handles, chat_id, &model_key, &secret_name, &base_reply)
                    .await
            }
        }
        Some(None) => {
            let reply = configured_model_has_no_secret_reply(&model_key);
            send_command_reply(handles, chat_id, &reply).await
        }
        None => {
            let configured: BTreeSet<String> = {
                let config = handles.config.lock().await;
                config.models.keys().cloned().collect()
            };
            let catalog = model_catalog_reply_async(configured, &handles.secrets).await?;
            let reply = format!(
                "Unknown provider preset or configured model \"{model_key}\".\n\n{catalog}"
            );
            send_command_reply(handles, chat_id, &reply).await
        }
    }
}

async fn prompt_for_model_secret(
    handles: &RuntimeHandles,
    chat_id: i64,
    model_key: &str,
    secret_name: &str,
    base_reply: &str,
) -> Result<(), String> {
    let prompt_notice = model_key_prompt_reply(base_reply, secret_name);

    let reply = match prompt_and_store_secret(handles, chat_id, &prompt_notice, secret_name).await {
        Ok(Some(destination)) => model_key_stored_reply(model_key, destination),
        Ok(None) => model_key_skipped_reply(model_key),
        Err(error) => model_key_prompt_failed_reply(model_key, secret_name, &error),
    };
    send_command_reply(handles, chat_id, &reply).await
}

async fn prompt_and_store_secret(
    handles: &RuntimeHandles,
    chat_id: i64,
    prompt_notice: &str,
    secret_name: impl Into<String>,
) -> Result<Option<secrets::SecretDestination>, String> {
    let secret_name = secret_name.into();
    let (mut lines, _guard) =
        reserve_terminal_secret_prompt(&handles.terminal_prompts, chat_id, secret_name.clone())?;

    send_command_reply(handles, chat_id, prompt_notice).await?;
    log::info!(
        target: "tellm::secrets",
        "secret requested from Telegram key={secret_name} action=\"enter it in this terminal; press Enter to skip\""
    );
    print_terminal_secret_prompt(&secret_name);

    loop {
        let line = match timeout(TERMINAL_SECRET_PROMPT_TIMEOUT, lines.recv()).await {
            Ok(Some(line)) => line,
            Ok(None) => {
                return Err("terminal input closed before a value was entered".to_string());
            }
            Err(_) => {
                return Err("terminal prompt expired; run /model add again".to_string());
            }
        };
        match store_prompted_secret_async(&secret_name, &line, &handles.secrets).await? {
            PromptedSecret::Stored(destination) => return Ok(Some(destination)),
            PromptedSecret::Skipped => return Ok(None),
            PromptedSecret::Retry(message) => {
                log::warn!(target: "tellm::secrets", "{message}");
                print_terminal_secret_prompt(&secret_name);
            }
        }
    }
}

fn model_add_base_reply(already: bool, preset: &crate::wizard::ProviderPreset) -> String {
    if already {
        format!("{} is already configured.", preset.key)
    } else {
        format!("Added {} ({}).", preset.key, preset.label)
    }
}

fn configured_model_base_reply(model_key: &str) -> String {
    format!("{model_key} is already configured.")
}

fn configured_plan_model_reply(model_key: &str) -> String {
    format!(
        "{model_key} runs on your ChatGPT plan and needs no API key. If you haven't signed in, run tellm chatgpt login in a terminal on the computer running tellm. Select it here with /model {model_key}."
    )
}

fn configured_model_has_no_secret_reply(model_key: &str) -> String {
    format!(
        "{model_key} is already configured with no API key prompt. Select it here with /model {model_key}. If this endpoint needs a key, add api_key_secret = \"...\" under [models.{model_key}] in config.toml and restart tellm."
    )
}

fn model_key_ready_reply(base_reply: &str, model_key: &str) -> String {
    format!("{base_reply}\n\nAPI key found. Select it here with /model {model_key}.")
}

fn model_key_prompt_reply(base_reply: &str, secret_name: &str) -> String {
    format!(
        "{base_reply}\n\nAPI key missing. A terminal prompt is waiting for {secret_name}. Enter it there; it is visible locally and never goes through Telegram. Press Enter there to skip."
    )
}

fn model_key_stored_reply(model_key: &str, destination: secrets::SecretDestination) -> String {
    format!(
        "{model_key} key stored in {}. Select it here with /model {model_key}.",
        destination.location_label(),
    )
}

fn model_key_skipped_reply(model_key: &str) -> String {
    format!(
        "No key stored for {model_key}. Run /model add {model_key} again when you're ready to enter it in the tellm terminal."
    )
}

fn model_key_prompt_failed_reply(model_key: &str, secret_name: &str, error: &str) -> String {
    format!(
        "Could not complete the terminal prompt for {model_key}: {error}. Fallback: run tellm secret set {secret_name} in a separate terminal; the running bot uses the key from the next message without a restart."
    )
}

struct RoomSetupReply {
    text: String,
    model_keys: Option<Vec<String>>,
    /// The room's model, checked in the picker.
    model_key: String,
    /// A shared group is asked who will use it.
    ask_group: bool,
}

/// The in-room setup prompt after a room is approved (via /pair or /allow):
/// current model plus the actual picker, not just a pointer to it. Pinned
/// rooms have no picker because every alternative would be rejected.
async fn room_setup_reply(
    chat_id: i64,
    became_owner: bool,
    handles: &RuntimeHandles,
) -> RoomSetupReply {
    let (model_key, pinned, available, kind) = {
        let config = handles.config.lock().await;
        let mut rooms = handles.rooms.lock().await;
        let room = rooms.get_or_default(chat_id);
        (
            selected_model_key(&config, room, chat_id),
            config.telegram.pinned_model(chat_id).map(str::to_string),
            config.models.keys().cloned().collect::<Vec<_>>(),
            groups::chat_kind(&config, chat_id),
        )
    };
    let mut setup = build_room_setup_reply(&model_key, pinned.as_deref(), available, became_owner);
    setup.ask_group = kind == ChatKind::SharedGroup;
    if chat_id < 0 && handles.privacy_mode == Some(true) {
        setup.text.push_str("\n\n");
        setup.text.push_str(PRIVACY_MODE_NOTE);
    }
    setup
}

fn build_room_setup_reply(
    model_key: &str,
    pinned: Option<&str>,
    available: Vec<String>,
    became_owner: bool,
) -> RoomSetupReply {
    let mut reply = if let Some(pinned) = pinned {
        format!(
            "Room approved. This room is pinned to {pinned}. Use /model unpin before switching models."
        )
    } else {
        format!(
            "Room approved. Current model: {model_key}. Pick a model below, lock it with /model pin KEY, add providers with /model add, or just start chatting."
        )
    };
    if became_owner {
        reply.push_str(
            "\n\nYou are registered as this bot's owner: /allow, /deny, /shutdown, and \
             /model pin work for you from any chat, and rooms you add the bot to are \
             approved automatically.",
        );
    }
    RoomSetupReply {
        text: reply,
        model_keys: pinned.is_none().then_some(available),
        model_key: model_key.to_string(),
        ask_group: false,
    }
}

async fn send_room_setup(
    chat_id: i64,
    setup: RoomSetupReply,
    handles: &RuntimeHandles,
) -> Result<(), String> {
    if !chat_is_allowed(chat_id, handles).await {
        return Ok(());
    }
    match setup.model_keys {
        Some(model_keys) => {
            let sent = handles
                .telegram
                .send_model_picker(chat_id, &setup.text, &model_keys, Some(&setup.model_key))
                .await;
            note_menu(handles, chat_id, sent).await?;
        }
        None => send_command_reply(handles, chat_id, &setup.text).await?,
    }
    if setup.ask_group {
        handles
            .telegram
            .send_buttons(
                chat_id,
                groups::GROUP_QUESTION,
                &groups::group_buttons(ChatKind::SharedGroup),
            )
            .await
            .map_err(|error| error.to_string())?;
    }
    sync_menus(chat_id, handles).await;
    Ok(())
}

async fn send_command_reply(
    handles: &RuntimeHandles,
    chat_id: i64,
    text: &str,
) -> Result<(), String> {
    handles
        .telegram
        .send_message(chat_id, text)
        .await
        .map_err(|error| error.to_string())
}

/// Asks for a command's argument in a reply, after `status` when there is
/// one, with `rows` of buttons under it. A status too long to share the
/// prompt's message, such as a long role, goes first in a message of its
/// own. In a group the prompt answers the command that asked, so without
/// buttons the reply interface opens only for its sender.
async fn ask(
    handles: &RuntimeHandles,
    chat_id: i64,
    asked_in: Option<i64>,
    status: Option<&str>,
    prompt: Prompt,
    rows: &[Vec<tellm_telegram::Button>],
) -> Result<(), String> {
    let question = prompt.question();
    let text = match status {
        Some(status) => {
            let text = format!("{status}\n\n{question}");
            if text.encode_utf16().count() <= tellm_telegram::TEXT_CHUNK_SIZE {
                text
            } else {
                send_command_reply(handles, chat_id, status).await?;
                question.to_string()
            }
        }
        None => question.to_string(),
    };
    let target = match asked_in {
        Some(message_id) if chat_id < 0 => Target::reply(chat_id, message_id),
        _ => Target::from(chat_id),
    };
    let sent = handles
        .telegram
        .send_prompt(target, &text, prompt.placeholder(), rows)
        .await;
    note_menu(handles, chat_id, sent).await
}

/// A command reply with its choices as buttons under it.
async fn send_choices(
    handles: &RuntimeHandles,
    chat_id: i64,
    text: &str,
    rows: &[Vec<tellm_telegram::Button>],
) -> Result<(), String> {
    let sent = handles.telegram.send_buttons(chat_id, text, rows).await;
    note_menu(handles, chat_id, sent).await
}

/// Remembers a menu just sent, if it went out with its buttons, as one for
/// the chat as it is now (see [`outdated_choice`]).
async fn note_menu(
    handles: &RuntimeHandles,
    chat_id: i64,
    sent: Result<Option<i64>, TelegramError>,
) -> Result<(), String> {
    if let Some(message_id) = sent.map_err(|error| error.to_string())? {
        let mut rooms = handles.rooms.lock().await;
        rooms.get_or_default(chat_id).menu_sent(message_id);
    }
    Ok(())
}

fn spawn_typing_indicator(telegram: Telegram, chat_id: i64) -> JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            let result: Result<(), TelegramError> = telegram.send_chat_action(chat_id).await;
            if let Err(error) = result {
                log::warn!(
                    target: "tellm::telegram",
                    "sendChatAction failed chat_id={chat_id} error={error:?}"
                );
            }
            sleep(TYPING_INTERVAL).await;
        }
    })
}

fn spawn_terminal_controls(
    secret_prompts: TerminalSecretPrompts,
) -> mpsc::Receiver<TerminalCommand> {
    let (sender, receiver) = mpsc::channel(8);
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let line = match line {
                Ok(line) => line,
                Err(error) => {
                    log::warn!(
                        target: "tellm::terminal",
                        "input read failed; ignoring line error={error:?}"
                    );
                    continue;
                }
            };
            if let Some(prompt) = current_terminal_secret_prompt(&secret_prompts) {
                if prompt.line_tx.send(line).is_err() {
                    clear_terminal_secret_prompt(&secret_prompts, &prompt.secret_name);
                }
                continue;
            }
            match line.trim().to_ascii_lowercase().as_str() {
                "reset" => {
                    let _ = sender.blocking_send(TerminalCommand::Reset);
                }
                "exit" | "quit" => {
                    let _ = sender.blocking_send(TerminalCommand::Shutdown);
                    break;
                }
                "" => {}
                _ => log::info!(
                    target: "tellm::terminal",
                    "available commands: reset, exit, quit"
                ),
            }
        }
        close_terminal_input(&secret_prompts);
    });
    receiver
}

struct TerminalPromptGuard {
    secret_prompts: TerminalSecretPrompts,
    secret_name: String,
}

impl Drop for TerminalPromptGuard {
    fn drop(&mut self) {
        clear_terminal_secret_prompt(&self.secret_prompts, &self.secret_name);
    }
}

fn reserve_terminal_secret_prompt(
    secret_prompts: &TerminalSecretPrompts,
    chat_id: i64,
    secret_name: String,
) -> Result<(mpsc::UnboundedReceiver<String>, TerminalPromptGuard), String> {
    let (line_tx, line_rx) = mpsc::unbounded_channel();
    {
        let mut slot = secret_prompts
            .lock()
            .map_err(|_| "terminal prompt lock poisoned".to_string())?;
        if slot.input_closed {
            return Err(TERMINAL_INPUT_CLOSED.to_string());
        }
        if slot.pending.is_some() {
            return Err(
                "another terminal prompt is already waiting; complete it first".to_string(),
            );
        }
        slot.pending = Some(TerminalSecretPrompt {
            secret_name: secret_name.clone(),
            line_tx,
            chat_id,
            wait_notice_sent: false,
        });
    }

    Ok((
        line_rx,
        TerminalPromptGuard {
            secret_prompts: Arc::clone(secret_prompts),
            secret_name,
        },
    ))
}

const TERMINAL_INPUT_CLOSED: &str =
    "tellm's terminal input is closed, so no key can be entered there";

fn current_terminal_secret_prompt(
    secret_prompts: &TerminalSecretPrompts,
) -> Option<TerminalSecretPrompt> {
    secret_prompts.lock().ok()?.pending.clone()
}

/// Called when the stdin reader stops. Dropping a waiting prompt's sender
/// ends that prompt; the flag fails every later one at once instead of
/// leaving it to wait out its timeout for input that cannot come.
fn close_terminal_input(secret_prompts: &TerminalSecretPrompts) {
    let mut slot = secret_prompts
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    slot.input_closed = true;
    slot.pending = None;
}

fn clear_terminal_secret_prompt(secret_prompts: &TerminalSecretPrompts, secret_name: &str) {
    let Ok(mut slot) = secret_prompts.lock() else {
        return;
    };
    if slot
        .pending
        .as_ref()
        .is_some_and(|prompt| prompt.secret_name == secret_name)
    {
        slot.pending = None;
    }
}

enum PromptedSecret {
    Stored(secrets::SecretDestination),
    Skipped,
    Retry(&'static str),
}

async fn store_prompted_secret_async(
    secret_name: &str,
    value: &str,
    secrets: &RuntimeSecrets,
) -> Result<PromptedSecret, String> {
    let value = value.trim();
    if value.is_empty() {
        log::info!(
            target: "tellm::secrets",
            "no value entered; secret unchanged key={secret_name}"
        );
        return Ok(PromptedSecret::Skipped);
    }
    if is_terminal_command_word(value) {
        return Ok(PromptedSecret::Retry(
            "That looks like a terminal command, not an API key. It was not stored. Enter the key, or press Enter to skip.",
        ));
    }
    let secret_name = secret_name.to_string();
    let value = value.to_string();
    let secrets = secrets.clone();
    spawn_blocking(move || {
        (secrets.set_nonempty)(&secret_name, &value)
            .map(|destination| destination.expect("trimmed non-empty secret should be stored"))
            .map(PromptedSecret::Stored)
    })
    .await
    .map_err(|error| format!("secret store task failed: {error}"))?
}

fn is_terminal_command_word(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "reset" | "exit" | "quit"
    )
}

fn print_terminal_secret_prompt(secret_name: &str) {
    eprintln!("Value for {secret_name} (visible; blank skips):");
    let _ = std::io::stderr().flush();
}

fn print_startup_notice(notice: crate::access::StartupNotice) {
    match notice {
        crate::access::StartupNotice::PairingMode => {
            log::info!(
                target: "tellm::access",
                "allowed_chats=0 mode=pairing action=\"approve the console pairing code with /pair CODE in that chat\""
            );
        }
        crate::access::StartupNotice::Restricted { allowed_chat_count } => {
            log::info!(
                target: "tellm::access",
                "allowed_chats={allowed_chat_count} source=\"allowlist + model room pins\" new_chat_access=\"pairing code or owner /allow\""
            );
        }
    }
}

/// Privacy mode is on: name the groups it limits, once at startup.
fn print_group_privacy_hints(chat_ids: &BTreeSet<i64>) {
    if chat_ids.is_empty() {
        return;
    }

    log::warn!(
        target: "tellm::telegram",
        "privacy mode is on groups={} action=\"{PRIVACY_MODE_ACTION}\"",
        chat_ids.len(),
    );
    log::debug!(
        target: "tellm::telegram",
        "group_chat_ids=[{}]",
        chat_ids
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(","),
    );
}

const PRIVACY_MODE_ACTION: &str = "unless the bot is an admin in a group, it gets only commands and replies to its messages there; make it an admin in each group, or turn privacy mode off with BotFather /setprivacy, which reaches only groups the bot is added to afterwards";

/// The group-chat line in the room setup message while privacy mode is on.
const PRIVACY_MODE_NOTE: &str = "My privacy mode is on, so unless I'm an admin here I only see \
commands and replies to my messages, not @mentions or anything else. To fix it, make me an \
admin in this group.";

/// Logs that a group the bot joined is limited by privacy mode, when getMe
/// said it is on.
fn warn_privacy_mode(chat_id: i64, handles: &RuntimeHandles) {
    if chat_id < 0 && handles.privacy_mode == Some(true) {
        log::warn!(target: "tellm::telegram", "{}", group_privacy_hint(chat_id));
    }
}

fn group_privacy_hint(chat_id: i64) -> String {
    format!("privacy mode is on chat_id={chat_id} action=\"{PRIVACY_MODE_ACTION}\"")
}

fn unknown_chat_hint(chat_id: i64) -> String {
    format!(
        "This bot is private. Chat id: {chat_id}. If you own it, send /pair CODE here with the \
         code printed in the tellm terminal, or ask a registered owner to send /allow {chat_id} \
         from any chat they are in."
    )
}

fn allowed_group_chat_ids(config: &AccessConfig) -> BTreeSet<i64> {
    config
        .allowed_chat_ids
        .iter()
        .copied()
        .filter(|chat_id| *chat_id < 0)
        .collect()
}

fn log_update_route(message: &IncomingMessage, kind: UpdateKind, route: UpdateRoute) {
    log::debug!(
        target: "tellm::telegram",
        "{}",
        update_log_line(
            message.chat.id,
            message.message_id,
            message.from.as_ref().map(|user| user.id),
            kind,
            &input_shape(message),
            route,
        )
    );
}

/// The message id tells a second message from the same one delivered twice,
/// the sender tells the user's own messages from another group member's, and
/// the input shape tells which message a model reply answered once the
/// message itself is deleted from the chat.
fn update_log_line(
    chat_id: i64,
    message_id: i64,
    sender_id: Option<i64>,
    kind: UpdateKind,
    input: &str,
    route: UpdateRoute,
) -> String {
    let sender = sender_id.map_or_else(|| "none".to_string(), |id| id.to_string());
    format!(
        "update chat_id={chat_id} message_id={message_id} from={sender} kind={} input={input} route={}",
        kind.as_str(),
        route.as_str()
    )
}

/// What a message carries, never its content: `text(8)`, `photo+caption(12)`,
/// `photos(7)` for an album, `text(5100,2 parts)` for a text a Telegram app
/// split, `rich(40)` for a rich message, `document`, or `none`. Text starting
/// with `/` is flagged, so a slash command tellm doesn't know shows up as
/// `route=model` with `slash`. A reply adds the shape of what it replies to,
/// as in `text(12)+reply(rich(40))`, when that carries anything.
fn input_shape(message: &IncomingMessage) -> String {
    let own = own_input_shape(message);
    match message.replied_to().as_deref().map(own_input_shape) {
        Some(replied) if replied != "none" => format!("{own}+reply({replied})"),
        _ => own,
    }
}

fn own_input_shape(message: &IncomingMessage) -> String {
    let mut counts: Vec<(&str, usize)> = Vec::new();
    for item in std::iter::once(message).chain(&message.album) {
        let photo = model_turn::has_photo(item).then_some("photo");
        let files = attachments::files(item).map(|(kind, _)| kind.label());
        for label in photo.into_iter().chain(files) {
            match counts.iter_mut().find(|(counted, _)| *counted == label) {
                Some((_, count)) => *count += 1,
                None => counts.push((label, 1)),
            }
        }
    }
    if let Some(other) = message.other {
        counts.push((other.name(), 1));
    }
    let mut parts: Vec<String> = counts
        .into_iter()
        .map(|(label, count)| match count {
            1 => label.replace(' ', "_"),
            count => format!("{}s({count})", label.replace(' ', "_")),
        })
        .collect();
    if let Some(text) = model_turn::quotable_text(message)
        .map(str::trim)
        .filter(|text| !text.is_empty())
    {
        let label = match (&message.text, &message.caption) {
            (Some(_), _) => "text",
            (None, Some(_)) => "caption",
            (None, None) => "rich",
        };
        let mut details = vec![text.chars().count().to_string()];
        if message.split_parts > 1 {
            details.push(format!("{} parts", message.split_parts));
        }
        if text.starts_with('/') {
            details.push("slash".to_string());
        }
        parts.push(format!("{label}({})", details.join(",")));
    }
    if parts.is_empty() {
        "none".to_string()
    } else {
        parts.join("+")
    }
}

fn format_log_duration(duration: Duration) -> String {
    let millis = duration.as_millis();
    if millis < 1_000 {
        return format!("{millis}ms");
    }
    if millis.is_multiple_of(1_000) {
        return format!("{}s", millis / 1_000);
    }
    format!("{}.{:03}s", millis / 1_000, millis % 1_000)
}

fn unix_now() -> i64 {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    i64::try_from(seconds).unwrap_or(i64::MAX)
}

fn now_access_time() -> AccessTime {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    AccessTime::from_unix_seconds(seconds)
}

/// The room's model: its pin, else its own selection while that model is
/// still configured, else the default. A selection whose model was removed
/// from or renamed in config.toml falls back to the default rather than
/// failing every message; it applies again if the model comes back.
fn selected_model_key(config: &Config, room: &RoomState, chat_id: i64) -> String {
    config
        .telegram
        .pinned_model(chat_id)
        .map(str::to_string)
        .or_else(|| {
            room.settings
                .model_key
                .clone()
                .filter(|key| config.models.contains_key(key))
        })
        .unwrap_or_else(|| config.default_model.clone())
}

fn configured_model_key(config: &Config, requested: &str) -> Option<String> {
    config
        .models
        .keys()
        .find(|key| key.eq_ignore_ascii_case(requested))
        .cloned()
}

fn mode_name(mode: ChatMode) -> &'static str {
    match mode {
        ChatMode::Chat => "chat",
        ChatMode::Message => "message",
    }
}

fn format_reasoning_status(
    override_level: Option<tellm_core::ThinkingLevel>,
    model_default: tellm_core::ThinkingLevel,
) -> String {
    match override_level {
        Some(level) => {
            format!("Reasoning: {level:?} (room override; model default is {model_default:?}).")
        }
        None => format!("Reasoning: {model_default:?} (model default)."),
    }
}

fn reasoning_set_reply(thinking: Option<tellm_core::ThinkingLevel>) -> String {
    match thinking {
        Some(thinking) => format!("Reasoning set to {thinking:?} for this room."),
        None => "Reasoning reset to this model's configured default.".to_string(),
    }
}

fn format_model_status(
    selected: Option<String>,
    effective: String,
    pinned: Option<String>,
    available: Vec<String>,
) -> String {
    let available = available.join(", ");
    match pinned {
        Some(pinned) => {
            let selected = selected.unwrap_or_else(|| "(default)".to_string());
            format!(
                "Model: {effective} (pinned room: {pinned}; selected: {selected} ignored). Available: {available}."
            )
        }
        None => match selected {
            Some(_) => format!("Model: {effective}. Available: {available}."),
            None => format!("Model: {effective} (default). Available: {available}."),
        },
    }
}

fn model_set_reply(model_key: &str) -> String {
    format!(
        "Model set to {model_key}. Chat history reset. This room now uses the model's configured reasoning default; /reasoning can override it. Owners can lock it into config.toml with /model pin {model_key}."
    )
}

fn model_unchanged_reply(model_key: &str) -> String {
    format!("Already using {model_key}. Nothing changed.")
}

fn chat_id_reply(chat_id: i64) -> String {
    format!("Chat id: {chat_id}.")
}

/// `removed` is the chat's config entry that /deny removed, if it had one.
fn format_deny_chat_reply(chat_id: i64, removed: Option<&ChatConfig>) -> String {
    match removed {
        Some(ChatConfig {
            model: Some(model_key),
            ..
        }) => format!("Denied chat {chat_id}. Room state cleared. Removed model pin: {model_key}."),
        Some(_) => format!("Denied chat {chat_id}. Room state cleared."),
        None => format!("Chat {chat_id} was not allowed. Room state cleared."),
    }
}

fn format_reject(reason: CommandReject) -> String {
    match reason {
        CommandReject::SharedGroupOwnerOnly => {
            "In a shared group only the bot's owner can use commands, except /help and /id. \
             Mention me or reply to me to ask something."
                .to_string()
        }
        CommandReject::StandaloneInSharedGroup => {
            "This group is shared, so every message stands alone: there is no conversation to \
             change or summarize. /group private makes it a private room."
                .to_string()
        }
        CommandReject::MemoryInSharedGroup => {
            "Memory stays off in a shared group, and I don't list or change your facts where \
             others can read them. Use the memory commands in a private group."
                .to_string()
        }
        CommandReject::UnknownGroupOption { value } => format!(
            "Unknown /group option \"{value}\". Use /group, /group private or /group shared."
        ),
        CommandReject::UnknownCommand { name } => {
            format!("Unknown command /{name}. Send /help for the list.")
        }
        CommandReject::UnknownNewOption { value } => format!(
            "Unknown /new option \"{value}\". Use /new to start over, or /summary to carry a summary of this chat into the new one."
        ),
        CommandReject::MissingPairingCode => "Usage: /pair CODE.".to_string(),
        CommandReject::InvalidMemoryNumber { value } => {
            format!("\"{value}\" isn't a fact number. /forget alone shows a button for each fact.")
        }
        CommandReject::UnknownMode { value } => {
            format!("Unknown mode \"{value}\". Use chat or message.")
        }
        CommandReject::UnknownModel { value, available } => {
            format!(
                "Unknown model \"{value}\". Available: {}.",
                available.join(", ")
            )
        }
        CommandReject::UnknownReasoning { value } => {
            format!(
                "Unknown reasoning level \"{value}\". Use default, off, low, medium, high, or max."
            )
        }
        CommandReject::UnknownBoolean { value } => {
            format!("Unknown on/off value \"{value}\". Use on, off, or status.")
        }
        CommandReject::InvalidChatId { value } => {
            format!("Invalid chat id \"{value}\". Use a numeric Telegram chat id.")
        }
        CommandReject::UnknownOllamaAction { value } => {
            format!("Unknown Ollama action \"{value}\". /ollama unloads the local models.")
        }
        CommandReject::PinnedModel { model_key } => {
            format!("This room is pinned to {model_key}; /model changes are disabled.")
        }
        CommandReject::OwnerNotAllowed => "Only the bot owner can use this command.".to_string(),
        CommandReject::OwnerStale => "Ignoring stale owner command.".to_string(),
        CommandReject::ShutdownNotOwner => "Only the bot owner can use /shutdown.".to_string(),
        CommandReject::ShutdownStale => "Ignoring stale /shutdown command.".to_string(),
        CommandReject::CapabilityUnsupported {
            feature,
            model_key,
            endpoint,
        } => {
            format!(
                "{feature} isn't supported by this room's model \"{model_key}\" ({endpoint}). \
                 Switch models with /model, or leave it off."
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc as std_mpsc;

    use tellm_config::ModelConfig;
    use tellm_core::shared;
    use tellm_test_support::{MockHttpServer, MockResponse};

    use super::*;
    use crate::access::MAX_PAIRING_ATTEMPTS;
    use crate::rooms::HistoryReset;

    #[tokio::test]
    async fn config_writes_apply_their_change_to_the_file_as_it_is_on_disk() {
        let startup = Config {
            default_model: "openai".to_string(),
            models: BTreeMap::from([("openai".to_string(), test_model(WireFormat::Responses))]),
            telegram: tellm_config::TelegramConfig::default(),
        };
        // Since startup the owner added a model to config.toml by hand.
        let mut edited = startup.clone();
        edited
            .models
            .insert("added-by-hand".to_string(), test_model(WireFormat::Compat));
        let disk = Arc::new(StdMutex::new(edited));
        let writer_disk = Arc::clone(&disk);
        let (persistence, thread) = persistence::spawn_with(
            move |change: persistence::ConfigChange| {
                change(&mut writer_disk.lock().unwrap());
                Ok(())
            },
            |_settings| Ok(()),
        )
        .expect("spawn persistence writer");
        let config = Arc::new(Mutex::new(startup));
        let (shutdown_tx, _shutdown_rx) = mpsc::channel(1);
        let handles = RuntimeHandles {
            telegram: Telegram::new("test-token"),
            config: Arc::clone(&config),
            rooms: Arc::new(Mutex::new(RoomStates::default())),
            access: Arc::new(Mutex::new(AccessControl::new(AccessConfig::default()))),
            terminal_prompts: Arc::default(),
            bot_username: None,
            bot_user_id: None,
            privacy_mode: None,
            shutdown_tx,
            persistence: persistence.clone(),
            memory_file: no_memory_file(),
            workers: Arc::new(StdMutex::new(BTreeMap::new())),
            queue_full_notices: Arc::new(StdMutex::new(BTreeSet::new())),
            menus: Arc::default(),
            dispatch: provider_dispatcher(),
            window: window_lookup(),
            secrets: RuntimeSecrets::default(),
            #[cfg(feature = "council")]
            council: Arc::default(),
            waiting_conversation: None,
            reset_epoch: Arc::new(tokio::sync::watch::channel(0).0),
            #[cfg(test)]
            worker_hooks: Arc::default(),
        };

        assert!(persist_paired_chat(42, Some(7), &handles).await.unwrap());

        let on_disk = disk.lock().unwrap().clone();
        assert!(
            on_disk.models.contains_key("added-by-hand"),
            "the hand edit survives the runtime's write"
        );
        assert_eq!(allowed(&on_disk), [42]);
        assert_eq!(on_disk.telegram.owner_user_ids, vec![7]);
        let in_memory = config.lock().await.clone();
        assert_eq!(allowed(&in_memory), [42]);
        assert!(!in_memory.models.contains_key("added-by-hand"));

        // A change that reports nothing new writes nothing.
        let written_before = disk.lock().unwrap().clone();
        assert!(
            !update_config(&handles, |config| {
                let changed = config.telegram.allow(42);
                (changed, changed)
            })
            .await
            .unwrap()
        );
        assert_eq!(
            disk.lock().unwrap().telegram.chats,
            written_before.telegram.chats
        );

        persistence
            .shutdown()
            .await
            .expect("writer should shut down");
        spawn_blocking(move || thread.join())
            .await
            .expect("join persistence thread")
            .expect("persistence thread should not panic");
    }

    #[tokio::test]
    async fn failed_pair_persistence_revokes_live_access_and_rearms_the_room() {
        let mut codes = ["123456", "654321"].into_iter();
        let mut access = AccessControl::new_with_generator(AccessConfig::default(), move || {
            codes.next().expect("enough test pairing codes").to_string()
        });
        let now = now_access_time();
        let first = access.arm_room(42, now).expect("room should arm");
        assert_eq!(
            access.attempt_pair(42, &first.code, now),
            PairingAttempt::Paired
        );
        assert_eq!(access.check_chat(42), ChatAccess::Allowed);

        let config = Config {
            default_model: "openai".to_string(),
            models: BTreeMap::from([("openai".to_string(), test_model(WireFormat::Responses))]),
            telegram: tellm_config::TelegramConfig::default(),
        };
        let config = Arc::new(Mutex::new(config));
        let (persistence, thread) = persistence::spawn_with(
            |_change| Err("injected config failure".to_string()),
            |_settings| Ok(()),
        )
        .expect("spawn persistence writer");
        let (shutdown_tx, _shutdown_rx) = mpsc::channel(1);
        let handles = RuntimeHandles {
            telegram: Telegram::new("test-token"),
            config: Arc::clone(&config),
            rooms: Arc::new(Mutex::new(RoomStates::default())),
            access: Arc::new(Mutex::new(access)),
            terminal_prompts: Arc::default(),
            bot_username: None,
            bot_user_id: None,
            privacy_mode: None,
            shutdown_tx,
            persistence: persistence.clone(),
            memory_file: no_memory_file(),
            workers: Arc::new(StdMutex::new(BTreeMap::new())),
            queue_full_notices: Arc::new(StdMutex::new(BTreeSet::new())),
            menus: Arc::default(),
            dispatch: provider_dispatcher(),
            window: window_lookup(),
            secrets: RuntimeSecrets::default(),
            #[cfg(feature = "council")]
            council: Arc::default(),
            waiting_conversation: None,
            reset_epoch: Arc::new(tokio::sync::watch::channel(0).0),
            #[cfg(test)]
            worker_hooks: Arc::default(),
        };

        let error = persist_provisional_pair(42, Some(7), &handles)
            .await
            .unwrap_err();

        assert!(error.contains("access was revoked"), "{error}");
        assert!(config.lock().await.telegram.chats.is_empty());
        let mut access = handles.access.lock().await;
        assert!(matches!(access.check_chat(42), ChatAccess::Unknown { .. }));
        let rearmed = access
            .arm_room(42, now)
            .expect("failed persistence should permit a new pairing attempt");
        assert_eq!(rearmed.code, "654321");
        drop(access);

        persistence
            .shutdown()
            .await
            .expect("writer should shut down");
        spawn_blocking(move || thread.join())
            .await
            .expect("join persistence thread")
            .expect("persistence thread should not panic");
    }

    #[test]
    fn unpin_reset_drops_history_even_when_next_model_uses_same_wire_format() {
        let mut room = RoomState::new(crate::rooms::RoomSettings {
            thinking: Some(tellm_core::ThinkingLevel::High),
            ..crate::rooms::RoomSettings::default()
        });
        room.append_turn(
            WireFormat::Responses,
            vec![serde_json::json!({ "provider": "xai", "opaque": true })],
        );

        reset_room_model_context(&mut room);
        let reset = room.begin_turn(WireFormat::Responses).reset;

        assert!(room.history.is_empty());
        assert!(room.settings.thinking.is_none());
        assert!(matches!(reset, HistoryReset::WireFormatChanged { .. }));
    }

    #[tokio::test]
    async fn cancellation_registry_marks_and_aborts_in_flight_worker() {
        let workers: WorkerRegistry = Arc::new(StdMutex::new(BTreeMap::new()));
        let cancelled = Arc::new(AtomicBool::new(false));
        let handle = tokio::spawn(std::future::pending::<()>());
        workers.lock().unwrap().insert(
            42,
            vec![WorkerRegistration {
                worker_id: 1,
                cancelled: Arc::clone(&cancelled),
                abort_requested: false,
                abort_handle: Some(handle.abort_handle()),
                inbox: ChatInbox::new(None),
            }],
        );

        cancel_chat_worker(&workers, 42, true);

        assert!(cancelled.load(Ordering::Acquire));
        assert!(handle.await.unwrap_err().is_cancelled());
    }

    #[tokio::test]
    async fn deny_revokes_and_cancels_before_config_persistence_finishes() {
        let config = Config {
            default_model: "openai".to_string(),
            models: BTreeMap::from([("openai".to_string(), test_model(WireFormat::Responses))]),
            telegram: telegram_config(&[42], &[7]),
        };
        let access = AccessControl::new(AccessConfig::from_config(&config));
        let config = Arc::new(Mutex::new(config));
        let rooms = Arc::new(Mutex::new(RoomStates::default()));
        rooms.lock().await.get_or_default(42).settings.role = Some("preserve me".to_string());

        let release_save = Arc::new(std::sync::Barrier::new(2));
        let writer_release = Arc::clone(&release_save);
        let (save_started_tx, save_started_rx) = std_mpsc::channel();
        let (persistence, writer_thread) = persistence::spawn_with(
            move |_change| {
                let _ = save_started_tx.send(());
                writer_release.wait();
                Err("injected config failure".to_string())
            },
            |_settings| Ok(()),
        )
        .expect("spawn persistence writer");

        let workers: WorkerRegistry = Arc::new(StdMutex::new(BTreeMap::new()));
        let cancelled = Arc::new(AtomicBool::new(false));
        let target_worker = tokio::spawn(std::future::pending::<()>());
        workers.lock().unwrap().insert(
            42,
            vec![WorkerRegistration {
                worker_id: 1,
                cancelled: Arc::clone(&cancelled),
                abort_requested: false,
                abort_handle: Some(target_worker.abort_handle()),
                inbox: ChatInbox::new(None),
            }],
        );
        let (shutdown_tx, _shutdown_rx) = mpsc::channel(1);
        let handles = RuntimeHandles {
            telegram: Telegram::new("test-token"),
            config: Arc::clone(&config),
            rooms: Arc::clone(&rooms),
            access: Arc::new(Mutex::new(access)),
            terminal_prompts: Arc::default(),
            bot_username: None,
            bot_user_id: None,
            privacy_mode: None,
            shutdown_tx,
            persistence: persistence.clone(),
            memory_file: no_memory_file(),
            workers,
            queue_full_notices: Arc::new(StdMutex::new(BTreeSet::new())),
            menus: Arc::default(),
            dispatch: provider_dispatcher(),
            window: window_lookup(),
            secrets: RuntimeSecrets::default(),
            #[cfg(feature = "council")]
            council: Arc::default(),
            waiting_conversation: None,
            reset_epoch: Arc::new(tokio::sync::watch::channel(0).0),
            #[cfg(test)]
            worker_hooks: Arc::default(),
        };

        let task_handles = handles.clone();
        let deny = tokio::spawn(async move { handle_deny_chat(7, 42, &task_handles).await });
        spawn_blocking(move || save_started_rx.recv())
            .await
            .expect("join save-start wait")
            .expect("config save should start");

        assert!(cancelled.load(Ordering::Acquire));
        assert!(!handles.access.lock().await.is_chat_allowed(42));

        spawn_blocking(move || release_save.wait())
            .await
            .expect("release failed config save");
        let error = deny
            .await
            .expect("deny task should run")
            .expect_err("injected save failure should be returned");
        assert!(error.contains("injected config failure"), "{error}");

        // A failed config transaction restores durable/live policy, while
        // already-aborted provider work and its queue remain dropped.
        assert!(config.lock().await.telegram.is_allowed(42));
        assert!(handles.access.lock().await.is_chat_allowed(42));
        assert_eq!(
            rooms.lock().await.get(42).unwrap().settings.role.as_deref(),
            Some("preserve me")
        );
        assert!(target_worker.await.unwrap_err().is_cancelled());

        persistence
            .shutdown()
            .await
            .expect("writer should shut down");
        spawn_blocking(move || writer_thread.join())
            .await
            .expect("join persistence writer")
            .expect("persistence writer should not panic");
    }

    #[tokio::test]
    async fn abort_on_drop_cancels_owned_background_task() {
        struct NotifyOnDrop(Option<tokio::sync::oneshot::Sender<()>>);
        impl Drop for NotifyOnDrop {
            fn drop(&mut self) {
                if let Some(sender) = self.0.take() {
                    let _ = sender.send(());
                }
            }
        }

        let (dropped_tx, dropped_rx) = tokio::sync::oneshot::channel();
        let handle = tokio::spawn(async move {
            let _notify = NotifyOnDrop(Some(dropped_tx));
            std::future::pending::<()>().await;
        });
        tokio::task::yield_now().await;

        drop(AbortOnDrop(handle));

        timeout(Duration::from_secs(1), dropped_rx)
            .await
            .expect("background task should be aborted")
            .expect("drop notification should arrive");
    }

    #[test]
    fn queue_full_notice_is_coalesced_per_room_until_send_finishes() {
        let pending = Arc::new(StdMutex::new(BTreeSet::new()));
        assert!(reserve_queue_full_notice(&pending, 42));
        assert!(!reserve_queue_full_notice(&pending, 42));
        assert!(reserve_queue_full_notice(&pending, 7));

        drop(QueueFullNoticeGuard {
            chat_id: 42,
            pending: Arc::clone(&pending),
        });

        assert!(reserve_queue_full_notice(&pending, 42));
    }

    #[test]
    fn edited_updates_are_never_dispatchable_as_model_or_command_messages() {
        let edited = IncomingMessage {
            message_id: 1,
            chat: tellm_telegram::Chat {
                id: 42,
                title: None,
            },
            date: 1000,
            text: Some("edited prompt".to_string()),
            ..IncomingMessage::default()
        };
        let mut update = tellm_telegram::Update {
            update_id: 7,
            message: None,
            edited_message: Some(edited),
            my_chat_member: None,
            callback_query: None,
        };

        assert!(dispatchable_message(&mut update).is_none());
        assert!(update.edited_message.is_some());
    }

    #[test]
    fn pinned_chat_uses_pinned_model_over_room_selection() {
        let mut models = BTreeMap::new();
        models.insert("claude".to_string(), test_model(WireFormat::Anthropic));
        models.insert("gpt".to_string(), test_model(WireFormat::Responses));
        let mut config = Config {
            default_model: "claude".to_string(),
            models,
            telegram: tellm_config::TelegramConfig::default(),
        };
        config.telegram.pin(42, "gpt");
        let room = RoomState::new(crate::rooms::RoomSettings {
            model_key: Some("claude".to_string()),
            ..crate::rooms::RoomSettings::default()
        });

        assert_eq!(selected_model_key(&config, &room, 42), "gpt");
        assert_eq!(selected_model_key(&config, &room, 7), "claude");

        let stale = RoomState::new(crate::rooms::RoomSettings {
            model_key: Some("renamed-since".to_string()),
            ..crate::rooms::RoomSettings::default()
        });
        assert_eq!(
            selected_model_key(&config, &stale, 7),
            "claude",
            "a selection whose model is gone falls back to the default"
        );
    }

    #[test]
    fn the_deny_reply_names_the_pin_it_removed() {
        let pinned = ChatConfig {
            access: Access::Private,
            model: Some("gpt".to_string()),
        };
        assert_eq!(
            format_deny_chat_reply(-100, Some(&pinned)),
            "Denied chat -100. Room state cleared. Removed model pin: gpt."
        );
        assert_eq!(
            format_deny_chat_reply(-100, Some(&ChatConfig::new(-100))),
            "Denied chat -100. Room state cleared."
        );
        assert_eq!(
            format_deny_chat_reply(-100, None),
            "Chat -100 was not allowed. Room state cleared."
        );
    }

    #[tokio::test]
    async fn denying_a_chat_removes_its_entry_and_leaves_owner_users_intact() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, true).await;
        handles.config.lock().await.telegram.pin(GROUP, "local");
        handles.config.lock().await.telegram.allow(7);

        let removed = revoke_chat(GROUP, true, &handles).await.unwrap();
        assert_eq!(
            removed,
            Some(ChatConfig {
                access: Access::Private,
                model: Some("local".to_string()),
            })
        );
        assert_eq!(revoke_chat(GROUP, true, &handles).await.unwrap(), None);

        revoke_chat(7, true, &handles).await.unwrap();
        let config = handles.config.lock().await;
        assert_eq!(allowed(&config), [42]);
        // Privilege belongs to users, so denying the chat with the same
        // numeric id cannot strand the bot without an owner.
        assert_eq!(config.telegram.owner_user_ids, vec![7]);
    }

    #[test]
    fn model_set_reply_distinguishes_selection_from_pin() {
        let reply = model_set_reply("openai");

        assert!(reply.contains("configured reasoning default"), "{reply}");
        assert!(reply.contains("/reasoning can override"), "{reply}");
        assert!(reply.contains("/model pin openai"), "{reply}");
        assert!(reply.contains("config.toml"), "{reply}");
    }

    #[test]
    fn model_add_missing_key_reply_prompts_terminal_not_telegram_secret_entry() {
        let preset = crate::wizard::preset_by_key("openai").unwrap();
        let base = model_add_base_reply(false, preset);
        let prompt = model_key_prompt_reply(&base, preset.api_key_secret);
        let skipped = model_key_skipped_reply(preset.key);
        let stored =
            model_key_stored_reply(preset.key, secrets::SecretDestination::CredentialsFile);

        assert!(prompt.contains("terminal prompt"), "{prompt}");
        assert!(prompt.contains("visible locally"), "{prompt}");
        assert!(prompt.contains(preset.api_key_secret), "{prompt}");
        assert!(!prompt.contains("tellm secret set"), "{prompt}");
        assert!(skipped.contains("/model add openai"), "{skipped}");
        assert!(stored.contains("/model openai"), "{stored}");
        assert!(stored.contains("credentials.toml"), "{stored}");
    }

    #[test]
    fn configured_model_key_reply_uses_model_secret_name() {
        let base = configured_model_base_reply("mistral");
        let prompt = model_key_prompt_reply(&base, "mistral_api_key");
        let skipped = model_key_skipped_reply("mistral");
        let stored = model_key_stored_reply("mistral", secrets::SecretDestination::CredentialsFile);
        let plan = configured_plan_model_reply("astra");
        assert!(
            plan.contains("tellm chatgpt login") && plan.contains("/model astra"),
            "{plan}"
        );
        assert!(!plan.contains("api_key_secret"), "{plan}");
        let no_secret = configured_model_has_no_secret_reply("ollama");

        assert!(base.contains("mistral is already configured"), "{base}");
        assert!(prompt.contains("mistral_api_key"), "{prompt}");
        assert!(prompt.contains("visible locally"), "{prompt}");
        assert!(skipped.contains("/model add mistral"), "{skipped}");
        assert!(stored.contains("/model mistral"), "{stored}");
        assert!(no_secret.contains("no API key prompt"), "{no_secret}");
        assert!(no_secret.contains("/model ollama"), "{no_secret}");
        assert!(no_secret.contains("api_key_secret"), "{no_secret}");
        assert!(no_secret.contains("[models.ollama]"), "{no_secret}");
    }

    #[tokio::test]
    async fn prompted_secret_storage_writes_only_trimmed_non_command_keys() {
        let writes: Arc<StdMutex<Vec<(String, String)>>> = Arc::new(StdMutex::new(Vec::new()));
        let writes_clone = Arc::clone(&writes);
        let fake_secrets = RuntimeSecrets {
            has_secret: Arc::new(|_| false),
            set_nonempty: Arc::new(move |name, value| {
                writes_clone
                    .lock()
                    .unwrap()
                    .push((name.to_string(), value.to_string()));
                Ok(Some(secrets::SecretDestination::OsKeychain))
            }),
        };

        for blank in ["", "   ", "\t\n "] {
            assert!(
                matches!(
                    store_prompted_secret_async("openai_api_key", blank, &fake_secrets)
                        .await
                        .unwrap(),
                    PromptedSecret::Skipped
                ),
                "blank input {blank:?} should skip"
            );
        }
        assert!(
            writes.lock().unwrap().is_empty(),
            "blank and whitespace inputs must not write"
        );

        for cmd in ["exit", " reset ", "QUIT"] {
            assert!(
                matches!(
                    store_prompted_secret_async("openai_api_key", cmd, &fake_secrets)
                        .await
                        .unwrap(),
                    PromptedSecret::Retry(_)
                ),
                "terminal command {cmd:?} should ask to retry"
            );
        }
        assert!(
            writes.lock().unwrap().is_empty(),
            "terminal command words must not write"
        );

        let stored =
            store_prompted_secret_async("openai_api_key", "  sk-test-key-123  ", &fake_secrets)
                .await
                .unwrap();
        assert!(matches!(
            stored,
            PromptedSecret::Stored(secrets::SecretDestination::OsKeychain)
        ));
        assert_eq!(
            *writes.lock().unwrap(),
            vec![("openai_api_key".to_string(), "sk-test-key-123".to_string())],
            "normal key must write once with trimmed value"
        );
    }

    #[test]
    fn a_message_during_a_key_prompt_gets_one_wait_notice_in_that_chat() {
        let prompts: TerminalSecretPrompts = Arc::default();
        assert_eq!(
            reserve_prompt_wait_notice(&prompts, 7),
            None,
            "no prompt waiting"
        );

        let (_lines, guard) =
            reserve_terminal_secret_prompt(&prompts, 7, "gemini_api_key".to_string()).unwrap();
        assert_eq!(
            reserve_prompt_wait_notice(&prompts, 8),
            None,
            "other rooms are not held by the prompt"
        );
        assert_eq!(
            reserve_prompt_wait_notice(&prompts, 7).as_deref(),
            Some("gemini_api_key")
        );
        assert_eq!(
            reserve_prompt_wait_notice(&prompts, 7),
            None,
            "one notice per prompt"
        );

        drop(guard);
        assert_eq!(
            reserve_prompt_wait_notice(&prompts, 7),
            None,
            "prompt ended"
        );
        assert!(prompt_wait_notice("gemini_api_key").contains("gemini_api_key"));
    }

    #[test]
    fn terminal_prompts_fail_at_once_after_terminal_input_closes() {
        let prompts: TerminalSecretPrompts = Arc::default();
        let (mut waiting, _guard) =
            reserve_terminal_secret_prompt(&prompts, 7, "first_key".to_string()).unwrap();

        close_terminal_input(&prompts);

        assert!(
            matches!(
                waiting.try_recv(),
                Err(mpsc::error::TryRecvError::Disconnected)
            ),
            "a prompt that was waiting ends with the input"
        );
        let error = reserve_terminal_secret_prompt(&prompts, 7, "second_key".to_string())
            .err()
            .expect("no new prompt once input is closed");
        assert_eq!(error, TERMINAL_INPUT_CLOSED);
        let reply = model_key_prompt_failed_reply("claude", "anthropic_api_key", &error);
        assert!(
            reply.contains("tellm secret set anthropic_api_key"),
            "{reply}"
        );
    }

    #[test]
    fn configured_model_lookup_is_case_insensitive() {
        let mut models = BTreeMap::new();
        models.insert("Mistral".to_string(), test_model(WireFormat::Compat));
        let config = Config {
            default_model: "Mistral".to_string(),
            models,
            telegram: tellm_config::TelegramConfig::default(),
        };

        assert_eq!(
            configured_model_key(&config, "mistral"),
            Some("Mistral".to_string())
        );
    }

    #[test]
    fn pinned_model_status_and_help_name_the_pin() {
        assert_eq!(
            format_model_status(
                Some("claude".to_string()),
                "gpt".to_string(),
                Some("gpt".to_string()),
                vec!["claude".to_string(), "gpt".to_string()],
            ),
            "Model: gpt (pinned room: gpt; selected: claude ignored). Available: claude, gpt."
        );
        assert_eq!(
            format_reject(CommandReject::PinnedModel {
                model_key: "gpt".to_string()
            }),
            "This room is pinned to gpt; /model changes are disabled."
        );
    }

    #[test]
    fn room_setup_uses_a_picker_only_when_model_switching_is_allowed() {
        let available = vec!["claude".to_string(), "openai".to_string()];
        let unpinned = build_room_setup_reply("claude", None, available.clone(), false);
        assert_eq!(unpinned.model_keys, Some(available));
        assert!(unpinned.text.contains("Current model: claude"));

        let pinned = build_room_setup_reply(
            "openai",
            Some("openai"),
            vec!["claude".to_string(), "openai".to_string()],
            false,
        );
        assert!(pinned.model_keys.is_none());
        assert!(pinned.text.contains("pinned to openai"));
    }

    #[test]
    fn update_log_line_contains_only_metadata() {
        assert_eq!(
            update_log_line(
                -100,
                17,
                Some(7),
                UpdateKind::Message,
                "text(8)",
                UpdateRoute::Model
            ),
            "update chat_id=-100 message_id=17 from=7 kind=message input=text(8) route=model"
        );
        assert_eq!(
            update_log_line(
                42,
                3,
                None,
                UpdateKind::EditedMessage,
                "none",
                UpdateRoute::Ignored
            ),
            "update chat_id=42 message_id=3 from=none kind=edited_message input=none route=ignored"
        );
    }

    fn album_item(message_id: i64, group: &str, caption: Option<&str>) -> IncomingMessage {
        let mut item = text_message("");
        item.message_id = message_id;
        item.text = None;
        item.caption = caption.map(str::to_string);
        item.photo = Some(vec![tellm_telegram::PhotoSize {
            file_id: format!("photo-{message_id}"),
            width: 1,
            height: 1,
            file_size: None,
        }]);
        item.media_group_id = Some(group.to_string());
        item
    }

    #[tokio::test]
    async fn an_album_is_one_message_and_a_message_after_it_waits_its_turn() {
        let (sender, mut receiver) = mpsc::channel(CHAT_QUEUE_SIZE);
        for id in 2..=7 {
            sender.send(album_item(id, "g", None)).await.unwrap();
        }
        sender.send(text_message("what do you see?")).await.unwrap();

        let (album, next) = gather_album(
            album_item(1, "g", Some("my trip")),
            &mut receiver,
            Duration::from_millis(50),
        )
        .await;

        assert_eq!(album.message_id, 1);
        assert_eq!(
            album
                .album
                .iter()
                .map(|item| item.message_id)
                .collect::<Vec<_>>(),
            vec![2, 3, 4, 5, 6, 7]
        );
        assert_eq!(album.caption.as_deref(), Some("my trip"));
        assert_eq!(input_shape(&album), "photos(7)+caption(7)");
        assert_eq!(
            next.and_then(|message| message.text).as_deref(),
            Some("what do you see?"),
            "the next message is handed back, not dropped or reordered"
        );
    }

    #[tokio::test]
    async fn album_gathering_stops_at_telegrams_limit_and_on_a_quiet_queue() {
        let (sender, mut receiver) = mpsc::channel(CHAT_QUEUE_SIZE);
        for id in 2..=11 {
            sender.send(album_item(id, "g", None)).await.unwrap();
        }
        let (album, next) = gather_album(
            album_item(1, "g", None),
            &mut receiver,
            Duration::from_millis(50),
        )
        .await;
        assert_eq!(album.album.len(), MAX_ALBUM_ITEMS - 1);
        assert!(next.is_none());
        assert_eq!(
            receiver.try_recv().unwrap().message_id,
            11,
            "an item past the limit stays queued"
        );

        let (album, next) = gather_album(
            album_item(20, "h", None),
            &mut receiver,
            Duration::from_millis(20),
        )
        .await;
        assert!(album.album.is_empty() && next.is_none());

        let (single, next) = timeout(
            Duration::from_secs(1),
            gather_album(text_message("hi"), &mut receiver, Duration::from_secs(60)),
        )
        .await
        .expect("a message outside an album is not held back");
        assert_eq!(single.text.as_deref(), Some("hi"));
        assert!(next.is_none());
    }

    #[test]
    fn an_albums_captions_all_reach_the_model() {
        let album = merge_album(vec![
            album_item(1, "g", Some("first")),
            album_item(2, "g", None),
            album_item(3, "g", Some(" third ")),
        ]);
        assert_eq!(album.caption.as_deref(), Some("first\n\nthird"));
        assert!(album.album.iter().all(|item| item.caption.is_none()));
    }

    /// A text message from user 7, as one part of what they sent.
    fn text_part(message_id: i64, date: i64, text: &str) -> IncomingMessage {
        let mut part = text_message(text);
        part.message_id = message_id;
        part.date = date;
        part.from = Some(tellm_telegram::User {
            id: 7,
            is_bot: false,
            first_name: "Ana".to_string(),
            username: None,
            can_read_all_group_messages: None,
        });
        part
    }

    #[tokio::test]
    async fn a_split_text_is_one_message_up_to_its_short_last_part() {
        let first = "a".repeat(SPLIT_TEXT_MIN_PART + 1_000);
        let second = "b".repeat(SPLIT_TEXT_MIN_PART);
        // A cut can leave a part starting with `/`; it is still text.
        let last = "/usr/bin ends it.";
        let (sender, mut receiver) = mpsc::channel(CHAT_QUEUE_SIZE);
        sender.send(text_part(2, 1000, &second)).await.unwrap();
        sender.send(text_part(3, 1001, last)).await.unwrap();
        sender.send(text_part(4, 1001, "thanks")).await.unwrap();

        let (text, next) = timeout(
            Duration::from_secs(1),
            gather_split_text(
                text_part(1, 1000, &first),
                &mut receiver,
                Duration::from_secs(60),
            ),
        )
        .await
        .expect("a short part ends the text without waiting");

        assert_eq!(text.message_id, 1);
        assert_eq!(
            text.text.as_deref(),
            Some(format!("{first}\n{second}\n{last}").as_str())
        );
        assert_eq!(text.split_parts, 3);
        assert_eq!(
            input_shape(&text),
            format!(
                "text({},3 parts)",
                first.len() + second.len() + last.len() + 2
            )
        );
        assert!(next.is_none());
        assert_eq!(
            receiver.try_recv().unwrap().message_id,
            4,
            "a message after the short last part stays queued"
        );
    }

    #[tokio::test]
    async fn only_a_long_text_waits_for_another_part() {
        let (sender, mut receiver) = mpsc::channel(CHAT_QUEUE_SIZE);
        sender.send(text_part(2, 1000, "and more")).await.unwrap();
        for short in ["hi".to_string(), "a".repeat(SPLIT_TEXT_MIN_PART - 1)] {
            let (text, next) = timeout(
                Duration::from_secs(1),
                gather_split_text(
                    text_part(1, 1000, &short),
                    &mut receiver,
                    Duration::from_secs(60),
                ),
            )
            .await
            .expect("a shorter message is not held back");
            assert_eq!(text.text, Some(short));
            assert_eq!(text.split_parts, 0);
            assert!(next.is_none(), "the queue is left alone");
        }

        // Telegram counts UTF-16 code units, two for each of these emoji.
        let emoji = "😀".repeat(SPLIT_TEXT_MIN_PART / 2);
        let (text, next) = gather_split_text(
            text_part(1, 1000, &emoji),
            &mut receiver,
            Duration::from_millis(50),
        )
        .await;
        assert_eq!(text.text, Some(format!("{emoji}\nand more")));
        assert_eq!(text.split_parts, 2);
        assert!(next.is_none());
    }

    #[tokio::test]
    async fn a_long_text_never_joins_another_sender_a_later_message_or_media() {
        let long = "a".repeat(SPLIT_TEXT_MIN_PART);
        let mut other_sender = text_part(2, 1000, "me too");
        other_sender.from.as_mut().unwrap().id = 8;
        // Queued while the room was busy: back to back in the queue, but sent
        // later than any part of a split.
        let later = text_part(2, 1003, "and another thing");
        // A button command travels in the text field too. The worker must
        // still receive the callback so it can act on it and answer it.
        let mut press = text_part(2, 1001, "/summary later");
        press.button_press = Some("callback".to_string());
        let mut photo = album_item(2, "g", None);
        photo.media_group_id = None;
        photo.from = text_part(2, 1000, "").from;
        let mut anonymous = text_part(1, 1000, &long);
        anonymous.from = None;
        let mut anonymous_next = text_part(2, 1000, "who sent this?");
        anonymous_next.from = None;
        // Two anonymous admins: the group in `sender_chat`, the same
        // placeholder bot in `from`.
        let on_behalf = |message_id, text: &str| {
            let mut part = text_part(message_id, 1000, text);
            part.sender_chat = Some(tellm_telegram::Chat {
                id: -5,
                title: None,
            });
            part.from.as_mut().unwrap().is_bot = true;
            part
        };
        let in_topic = |message_id, topic: Option<i64>, text: &str| {
            let mut part = text_part(message_id, 1000, text);
            part.message_thread_id = topic;
            part.is_topic_message = topic.is_some();
            part
        };

        for (first, next) in [
            (text_part(1, 1000, &long), other_sender),
            (text_part(1, 1000, &long), later),
            (text_part(1, 1000, &long), press),
            (text_part(1, 1000, &long), photo),
            (anonymous, anonymous_next),
            (on_behalf(1, &long), on_behalf(2, "another admin")),
            (
                in_topic(1, Some(15), &long),
                in_topic(2, Some(16), "elsewhere"),
            ),
            (
                in_topic(1, Some(15), &long),
                in_topic(2, None, "in General"),
            ),
        ] {
            let (sender, mut receiver) = mpsc::channel(CHAT_QUEUE_SIZE);
            sender.send(next).await.unwrap();
            let (text, next) =
                gather_split_text(first, &mut receiver, Duration::from_millis(50)).await;
            assert_eq!(text.text.as_deref(), Some(long.as_str()));
            assert_eq!(text.split_parts, 0);
            assert_eq!(
                next.map(|message| message.message_id),
                Some(2),
                "the message is handed back to be handled next"
            );
        }

        let (_sender, mut receiver) = mpsc::channel(CHAT_QUEUE_SIZE);
        let (text, next) = gather_split_text(
            text_part(1, 1000, &long),
            &mut receiver,
            Duration::from_millis(20),
        )
        .await;
        assert_eq!(text.split_parts, 0, "a quiet queue ends the wait");
        assert!(next.is_none());

        // Parts in the same topic join; a reply's thread id is no topic.
        let mut reply = text_part(2, 1000, "rest");
        reply.message_thread_id = Some(30);
        assert!(continues_split_text(
            &in_topic(1, Some(15), &long),
            &in_topic(2, Some(15), "rest")
        ));
        assert!(continues_split_text(&text_part(1, 1000, &long), &reply));
    }

    #[tokio::test]
    async fn the_worker_answers_a_split_text_once() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![completion("One answer.", 10, 5)]);
        let handles = mock_handles(&telegram, &provider);
        let first = "a".repeat(SPLIT_TEXT_MIN_PART);

        let mut dispatchers = BTreeMap::new();
        send_to_chat_worker(42, text_part(1, 1000, &first), &handles, &mut dispatchers);
        send_to_chat_worker(
            42,
            text_part(2, 1000, "the rest"),
            &handles,
            &mut dispatchers,
        );
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while sent_texts(&telegram).is_empty() {
            assert!(tokio::time::Instant::now() < deadline, "no reply sent");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let requests = provider.requests();
        assert_eq!(requests.len(), 1, "one turn for both parts");
        let messages = requests[0].json_body()["messages"].clone();
        assert_eq!(
            messages.as_array().unwrap().last().unwrap()["content"],
            format!("{first}\nthe rest")
        );
        assert_eq!(sent_texts(&telegram).len(), 1);
        tokio::time::timeout(
            Duration::from_secs(3),
            stop_chat_workers(dispatchers, &handles.workers),
        )
        .await
        .expect("the worker is joined");
    }

    pub(super) const GROUP: i64 = -5;

    /// Handles where chat -5 is an allowed group, private or shared, user 7
    /// is the owner, and the bot is @tellm_bot with user id 99. The room
    /// shows no cost line, so the chat holds only the replies.
    pub(super) async fn group_handles(
        telegram: &MockHttpServer,
        provider: &MockHttpServer,
        private: bool,
    ) -> RuntimeHandles {
        let mut handles = mock_handles(telegram, provider);
        let mut config = handles.config.lock().await.clone();
        config.telegram.allow(GROUP);
        config.telegram.owner_user_ids = vec![7];
        if private {
            config.telegram.set_access(GROUP, Access::Private);
        }
        handles.access = Arc::new(Mutex::new(AccessControl::new(AccessConfig::from_config(
            &config,
        ))));
        handles.config = Arc::new(Mutex::new(config));
        handles.bot_username = Some("tellm_bot".to_string());
        handles.bot_user_id = Some(99);
        handles
            .rooms
            .lock()
            .await
            .get_or_default(GROUP)
            .settings
            .show_cost = Some(false);
        handles
    }

    /// A message just sent in the group by user `from`.
    pub(super) fn group_message(from: i64, text: &str) -> IncomingMessage {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let mut message = text_part(1, i64::try_from(now).unwrap(), text);
        message.chat.id = GROUP;
        let sender = message.from.as_mut().unwrap();
        sender.id = from;
        sender.first_name = if from == 99 { "tellm" } else { "Ivo" }.to_string();
        message
    }

    #[tokio::test]
    async fn a_shared_group_never_queues_messages_behind_a_private_pause() {
        let telegram = telegram_mock_with_offer_ids(30);
        let provider = MockHttpServer::start(vec![]);
        let mut handles = group_handles(&telegram, &provider, true).await;
        let (script, sent) = scripted_handles(
            &telegram,
            vec![
                Err(too_long()),
                model_answer("Standalone", 100, 5),
                model_answer("Private", 110, 5),
            ],
        );
        handles.dispatch = script.dispatch;
        handles
            .rooms
            .lock()
            .await
            .get_or_default(GROUP)
            .append_turn(
                WireFormat::Compat,
                compat_turn("First question", "First answer"),
            );
        let worker = spawn_chat_worker(GROUP, handles, None, vec![], None);
        let send = |id, from, text| {
            let mut message = group_message(from, text);
            message.message_id = id;
            worker.inbox.try_enqueue(message).ok().unwrap();
        };
        send(10, 7, "Full chat");
        send(11, 7, "Private follow-up");
        send(12, 7, "/group shared");
        send(13, 8, "Anyone free tonight?");
        send(14, 8, "@tellm_bot which option?");
        send(15, 7, "/group private");
        send(16, 7, "/summary later");
        send(17, 7, "/id");
        timeout(Duration::from_secs(3), async {
            while !sent_texts(&telegram).contains(&chat_id_reply(GROUP)) {
                sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the worker processed the queue");
        worker.handle.abort();
        assert_eq!(
            requests(&sent),
            [
                "First question > Full chat",
                " > which option?",
                "First question > Private follow-up",
            ]
        );
    }

    #[tokio::test]
    async fn a_shared_group_answers_only_mentions_and_replies_each_on_its_own() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![
            completion("Option B.", 10, 5),
            completion("It is cheaper.", 10, 5),
        ]);
        let handles = group_handles(&telegram, &provider, false).await;
        {
            let mut rooms = handles.rooms.lock().await;
            let room = rooms.get_or_default(GROUP);
            room.settings.role = Some("Be brief.".to_string());
            room.summary = Some("- The owner moves in May.".to_string());
            room.append_turn(WireFormat::Compat, compat_turn("I move in May.", "Noted."));
        }
        let cancelled = AtomicBool::new(false);

        for text in ["anyone free tonight?", "/start"] {
            handle_allowed_message(GROUP, group_message(8, text), &handles, &cancelled)
                .await
                .unwrap();
        }
        assert!(
            provider.requests().is_empty() && telegram.requests().is_empty(),
            "a message not meant for the bot, or another bot's command, gets nothing"
        );

        handle_allowed_message(
            GROUP,
            group_message(8, "@tellm_bot which option?"),
            &handles,
            &cancelled,
        )
        .await
        .unwrap();
        // The bot's answer as Telegram sends it back: a rich message, with
        // the cost line an owner may have turned on.
        let mut answer = group_message(99, "");
        answer.text = None;
        answer.rich_message = Some(
            serde_json::from_value(serde_json::json!({ "blocks": [
                { "type": "paragraph", "text": "Option B." },
                { "type": "paragraph", "text": "Cost ≈ $0.010 · this chat ≈ $0.020" }
            ] }))
            .unwrap(),
        );
        let mut follow_up = group_message(8, "why?");
        follow_up.reply_to_message = Some(Box::new(answer));
        handle_allowed_message(GROUP, follow_up, &handles, &cancelled)
            .await
            .unwrap();

        // The role only: no history, memory or summary of the room's own
        // conversation.
        let requests = provider.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].json_body()["messages"],
            serde_json::json!([
                { "role": "system", "content": "Be brief." },
                { "role": "user", "content": "which option?" }
            ])
        );
        assert_eq!(
            requests[1].json_body()["messages"],
            serde_json::json!([
                { "role": "system", "content": "Be brief." },
                {
                    "role": "user",
                    "content": "Replying to your earlier message:\n> Option B.\n\nwhy?"
                }
            ])
        );
        assert_eq!(sent_texts(&telegram), vec!["Option B.", "It is cheaper."]);
        for request in sent_message_bodies(&telegram) {
            assert_eq!(
                request["reply_parameters"]["message_id"],
                serde_json::json!(1),
                "each answer quotes the question it answers"
            );
        }

        let rooms = handles.rooms.lock().await;
        let room = rooms.get(GROUP).unwrap();
        assert_eq!(
            room.history,
            shared(compat_turn("I move in May.", "Noted.")),
            "the room's conversation is untouched"
        );
        assert_eq!(room.summary.as_deref(), Some("- The owner moves in May."));
        assert_eq!(room.context_tokens, None);
    }

    /// Telegram's answers to downloading these files one after another, then
    /// to everything else.
    fn telegram_serving(files: &[&[u8]]) -> MockHttpServer {
        let mut responses = Vec::new();
        for bytes in files {
            responses.push(MockResponse::json(
                200,
                serde_json::json!({ "ok": true, "result": { "file_path": "files/q" } }),
            ));
            responses.push(MockResponse::bytes(
                200,
                "application/octet-stream",
                bytes.to_vec(),
            ));
        }
        responses.extend(
            (0..12).map(|_| {
                MockResponse::json(200, serde_json::json!({ "ok": true, "result": true }))
            }),
        );
        MockHttpServer::start(responses)
    }

    /// A message that carries one file, with a caption.
    fn file_message(name: &str, mime_type: Option<&str>, caption: &str) -> IncomingMessage {
        let mut message = text_message("");
        message.text = None;
        message.caption = Some(caption.to_string());
        message.document = Some(tellm_telegram::Document {
            file_id: "f".to_string(),
            file_name: Some(name.to_string()),
            mime_type: mime_type.map(str::to_string),
            file_size: None,
        });
        message
    }

    #[tokio::test]
    async fn text_files_of_any_kind_and_encoding_reach_the_model_as_text() {
        let cases: [(&str, Option<&str>, &[u8], &str); 5] = [
            (
                "list.txt",
                Some("text/plain"),
                // "мляко, хляб, сирене" in Windows-1251.
                b"\xec\xeb\xff\xea\xee, \xf5\xeb\xff\xe1, \xf1\xe8\xf0\xe5\xed\xe5",
                "File list.txt, read as windows-1251:\n\nмляко, хляб, сирене",
            ),
            (
                "plan.md",
                Some("text/markdown"),
                b"# Plan\n- one",
                "File plan.md:\n\n# Plan\n- one",
            ),
            (
                "sums.csv",
                Some("text/csv"),
                b"a;b\n1;2",
                "File sums.csv:\n\na;b\n1;2",
            ),
            (
                "Makefile",
                Some("application/octet-stream"),
                b"all:\n\ttrue",
                "File Makefile:\n\nall:\n\ttrue",
            ),
            (
                "logo.svg",
                Some("image/svg+xml"),
                b"<svg/>",
                "File logo.svg:\n\n<svg/>",
            ),
        ];
        for (name, mime_type, bytes, expected) in cases {
            let telegram = telegram_serving(&[bytes]);
            let provider = MockHttpServer::start(vec![completion("Read.", 10, 5)]);
            let handles = mock_handles(&telegram, &provider);

            let message = file_message(name, mime_type, "What is this?");
            handle_allowed_message(42, message, &handles, &AtomicBool::new(false))
                .await
                .unwrap();

            let requests = provider.requests();
            assert_eq!(requests.len(), 1, "{name}");
            assert_eq!(
                requests[0].json_body()["messages"],
                serde_json::json!([
                    { "role": "user", "content": format!("What is this?\n\n{expected}") }
                ]),
                "{name}"
            );
        }
    }

    #[tokio::test]
    async fn a_file_the_model_cannot_read_never_sends_its_caption_alone() {
        let telegram = telegram_serving(&[b"PK\x03\x04"]);
        let provider = MockHttpServer::start(vec![completion("Billed.", 10, 5)]);
        let handles = mock_handles(&telegram, &provider);

        let message = file_message("cv.docx", None, "Is this good?");
        let mut ready = VecDeque::new();
        process_message(
            42,
            message,
            None,
            &handles,
            &AtomicBool::new(false),
            &mut ready,
        )
        .await;

        assert!(provider.requests().is_empty(), "nothing is billed");
        let said = sent_texts(&telegram).join("\n");
        assert!(said.contains("(cv.docx)"), "{said}");
        assert!(said.contains("/model"), "{said}");
        let rooms = handles.rooms.lock().await;
        assert!(rooms.get(42).unwrap().history.is_empty(), "nothing is kept");
    }

    /// A message that carries one recording and nothing else.
    fn recording(kind: &str) -> IncomingMessage {
        let mut message = text_message("");
        message.text = None;
        let file = Some(tellm_telegram::Document {
            file_id: "r".to_string(),
            file_name: None,
            mime_type: None,
            file_size: None,
        });
        match kind {
            "voice note" => message.voice = file,
            "video message" => message.video_note = file,
            _ => message.video = file,
        }
        message
    }

    #[tokio::test]
    async fn a_recording_the_model_cannot_take_never_sends_the_words_around_it() {
        let mut captioned = recording("video");
        captioned.caption = Some("Who is this?".to_string());
        let mut answer = text_message("What does he say?");
        answer.reply_to_message = Some(Box::new(recording("voice note")));
        let mut album = file_message("notes.txt", None, "Sum these up");
        album.album = vec![recording("video message")];
        for (message, files, named) in [
            (captioned, vec![b"rec".as_slice()], "(video)"),
            (answer, vec![b"rec".as_slice()], "(voice note)"),
            (
                album,
                vec![b"text".as_slice(), b"rec".as_slice()],
                "(video message)",
            ),
        ] {
            let telegram = telegram_serving(&files);
            let provider = MockHttpServer::start(vec![completion("Billed.", 10, 5)]);
            let handles = mock_handles(&telegram, &provider);
            let mut ready = VecDeque::new();

            process_message(
                42,
                message,
                None,
                &handles,
                &AtomicBool::new(false),
                &mut ready,
            )
            .await;

            assert!(provider.requests().is_empty(), "{named}: nothing is billed");
            let said = sent_texts(&telegram).join("\n");
            assert!(said.contains(named), "{said}");
            assert!(said.contains("Gemini models take"), "{said}");
        }
    }

    /// A message with these fields besides its id, chat, sender and date.
    fn received(fields: serde_json::Value) -> IncomingMessage {
        let mut message = serde_json::json!({
            "message_id": 1,
            "date": 1000,
            "chat": { "id": 42 },
            "from": { "id": 7, "is_bot": false, "first_name": "Ana" },
        });
        message
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        serde_json::from_value(message).unwrap()
    }

    #[tokio::test]
    async fn content_no_model_can_get_is_answered_and_never_billed() {
        let poll = serde_json::json!({
            "message_id": 1,
            "date": 1000,
            "chat": { "id": 42 },
            "poll": { "question": "When?" }
        });
        for (fields, expected) in [
            (
                serde_json::json!({ "sticker": { "file_id": "s" } }),
                "I can't read this sticker, so nothing was sent to the model.",
            ),
            // Its caption alone would be billed without what it is about.
            (
                serde_json::json!({ "caption": "What is this?", "paid_media": {} }),
                "I can't read this paid post, so nothing was sent to the model.",
            ),
            (
                serde_json::json!({
                    "text": "Sum it up",
                    "external_reply": { "origin": { "type": "hidden_user" } }
                }),
                "Telegram doesn't show me the message you replied to, so nothing was sent to the \
                 model. Forward it here instead.",
            ),
            (
                serde_json::json!({
                    "text": "Which one?",
                    "external_reply": { "origin": { "type": "hidden_user" }, "poll": {} },
                    // The first message of the topic the reply was sent in.
                    "reply_to_message": { "message_id": 1, "date": 0, "chat": { "id": 42 } }
                }),
                "I can't read the poll you replied to, so nothing was sent to the model. \
                 Ask again without replying to it.",
            ),
            (
                serde_json::json!({ "text": "Nice!", "reply_to_story": { "id": 3 } }),
                "I can't read the story you replied to, so nothing was sent to the model. \
                 Ask again without replying to it.",
            ),
            (
                serde_json::json!({ "text": "Which one?", "reply_to_message": poll }),
                "I can't read the poll you replied to, so nothing was sent to the model. \
                 Ask again without replying to it.",
            ),
        ] {
            let telegram = telegram_mock();
            let provider = MockHttpServer::start(vec![completion("Billed.", 10, 5)]);
            let handles = mock_handles(&telegram, &provider);

            handle_allowed_message(42, received(fields), &handles, &AtomicBool::new(false))
                .await
                .unwrap();

            assert_eq!(sent_texts(&telegram), vec![expected]);
            assert!(provider.requests().is_empty(), "{expected}");
        }
    }

    #[tokio::test]
    async fn a_file_sent_with_a_command_is_not_dropped_without_a_word() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![completion("Billed.", 10, 5)]);
        let handles = mock_handles(&telegram, &provider);
        let file = file_message("notes.txt", Some("text/plain"), "/websearch off");
        let alone = text_message("/websearch on");
        for (message, about_the_file) in [(file, true), (alone, false)] {
            handle_allowed_message(42, message, &handles, &AtomicBool::new(false))
                .await
                .unwrap();
            let last = sent_texts(&telegram).pop().unwrap();
            assert_eq!(last.contains("was not used"), about_the_file, "{last}");
        }
        assert!(provider.requests().is_empty());
    }

    #[tokio::test]
    async fn a_rejected_caption_or_shutdown_has_no_follow_up_about_the_file() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![]);
        let mut handles = group_handles(&telegram, &provider, false).await;
        let (shutdown_tx, mut shutdown_rx) = mpsc::channel(1);
        handles.shutdown_tx = shutdown_tx;
        for from in [8, 7] {
            let mut message = group_message(from, "");
            message.text = None;
            message.caption = Some("/shutdown".to_string());
            message.document = file_message("notes.txt", Some("text/plain"), "").document;
            handle_allowed_message(GROUP, message, &handles, &AtomicBool::new(false))
                .await
                .unwrap();
        }
        assert!(matches!(
            shutdown_rx.try_recv(),
            Ok(ShutdownReason::Telegram)
        ));
        assert_eq!(
            sent_texts(&telegram),
            [
                format_reject(CommandReject::SharedGroupOwnerOnly),
                "Shutting down.".to_string(),
            ]
        );
        assert!(provider.requests().is_empty());
        assert!(request_bodies(&telegram, "getFile").is_empty());
    }

    #[tokio::test]
    async fn a_shared_group_hears_about_unreadable_content_only_when_it_asks_the_bot() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![completion("Billed.", 10, 5)]);
        let handles = group_handles(&telegram, &provider, false).await;
        let from_member = group_message(8, "hi all");
        let mut from_bot = group_message(99, "Option B.");
        from_bot.from.as_mut().unwrap().is_bot = true;
        for (answered, notices) in [(from_member, 0), (from_bot, 1)] {
            let mut message = received(serde_json::json!({
                "chat": { "id": GROUP },
                "sticker": { "file_id": "s" }
            }));
            message.reply_to_message = Some(Box::new(answered));
            handle_allowed_message(GROUP, message, &handles, &AtomicBool::new(false))
                .await
                .unwrap();
            assert_eq!(sent_texts(&telegram).len(), notices);
        }
        assert!(provider.requests().is_empty());
    }

    #[tokio::test]
    async fn a_service_message_is_still_ignored_without_a_word() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![completion("Billed.", 10, 5)]);
        let handles = mock_handles(&telegram, &provider);
        for fields in [
            serde_json::json!({ "new_chat_title": "Trip" }),
            serde_json::json!({ "pinned_message": { "message_id": 3 } }),
        ] {
            handle_allowed_message(42, received(fields), &handles, &AtomicBool::new(false))
                .await
                .unwrap();
        }
        assert!(sent_texts(&telegram).is_empty());
        assert!(provider.requests().is_empty());
    }

    #[tokio::test]
    async fn a_voice_note_is_a_turn_of_its_own_on_gemini() {
        let telegram = telegram_serving(&[b"speech"]);
        let provider = MockHttpServer::start(vec![MockResponse::json(
            200,
            serde_json::json!({
                "status": "completed",
                "steps": [{
                    "type": "model_output",
                    "content": [{ "type": "text", "text": "Hello to you too." }]
                }]
            }),
        )]);
        let mut handles = mock_handles(&telegram, &provider);
        handles.dispatch = dummy_key_provider_dispatcher();
        {
            let mut config = handles.config.lock().await;
            let mut model = test_model(WireFormat::Gemini);
            model.base_url = Some(provider.base_url().to_string());
            config.models.insert("local".to_string(), model);
        }

        handle_allowed_message(
            42,
            recording("voice note"),
            &handles,
            &AtomicBool::new(false),
        )
        .await
        .unwrap();

        let voice = serde_json::json!({
            "type": "user_input",
            "content": [{ "type": "audio", "data": "c3BlZWNo", "mime_type": "audio/ogg" }]
        });
        assert_eq!(
            provider.requests()[0].json_body()["input"],
            serde_json::json!([voice])
        );
        assert!(sent_texts(&telegram)[0].starts_with("Hello to you too."));
        let rooms = handles.rooms.lock().await;
        assert_eq!(*rooms.get(42).unwrap().history[0], voice, "kept for later");
    }

    #[tokio::test]
    async fn unsupported_inputs_never_load_a_local_ollama_model() {
        // Checked 2026-12-26 against docs.ollama.com/api-reference/show-model-details.
        for (name, kind, expected) in [
            ("notes.pdf", "application/pdf", vec![]),
            ("drawing.tiff", "image/tiff", vec![]),
            ("photo.jpg", "image/jpeg", vec!["/api/show"]),
        ] {
            let telegram = telegram_serving(&[b"mock file"]);
            let server = MockHttpServer::start(vec![MockResponse::json(
                200,
                serde_json::json!({"capabilities":["completion"]}),
            )]);
            let (mut handles, sent) = scripted_handles(&telegram, vec![]);
            handles
                .config
                .lock()
                .await
                .models
                .get_mut("local")
                .unwrap()
                .base_url = Some("http://127.0.0.1:11434/v1".to_string());
            // Route the lookup to the mock after local endpoint detection,
            // without touching a real Ollama process or the unload list.
            let addr = server.base_url().to_string();
            handles.window = Arc::new(move |model, vision| {
                let addr = addr.clone();
                Box::pin(async move {
                    ollama::window_for_input(&addr, &addr, &model.model_name, vision).await
                })
            });
            let message = file_message(name, Some(kind), "Read this");
            let mut ready = VecDeque::new();
            assert!(process(&handles, message, None, &mut ready).await.is_none());
            let paths = server
                .requests()
                .into_iter()
                .map(|request| request.path)
                .collect::<Vec<_>>();
            assert_eq!(paths, expected, "{name}");
            assert!(sent.lock().unwrap().is_empty());
            assert_eq!(sent_texts(&telegram).len(), 1);
        }
    }

    #[tokio::test]
    async fn a_text_file_that_cannot_be_read_never_sends_its_caption_alone() {
        let telegram = telegram_serving(&[b"\xec\xeb\x00\x01\xff"]);
        let provider = MockHttpServer::start(vec![completion("Billed.", 10, 5)]);
        let handles = mock_handles(&telegram, &provider);

        let message = file_message("dump.txt", Some("text/plain"), "What is this?");
        let outcome = handle_worker_message(42, message, &handles, &AtomicBool::new(false)).await;

        assert!(matches!(outcome, MessageOutcome::Handled));
        assert!(provider.requests().is_empty(), "nothing is billed");
        let said = sent_texts(&telegram).join("\n");
        assert!(said.contains("dump.txt"), "{said}");
        assert!(said.contains("nothing was sent to the model"), "{said}");
    }

    #[tokio::test]
    async fn a_reply_carries_the_quoted_photo_in_every_kind_of_chat_and_mode() {
        for (kind, mode) in [
            (ChatKind::Direct, ChatMode::Chat),
            (ChatKind::Direct, ChatMode::Message),
            (ChatKind::PrivateGroup, ChatMode::Chat),
            (ChatKind::PrivateGroup, ChatMode::Message),
            (ChatKind::SharedGroup, ChatMode::Message),
        ] {
            let case = format!("{kind:?} in {mode:?} mode");
            let telegram = telegram_serving(&[b"quoted"]);
            let provider = MockHttpServer::start(vec![completion("It shows 5G.", 10, 5)]);
            let (handles, chat_id, text) = match kind {
                ChatKind::Direct => {
                    let mut handles = mock_handles(&telegram, &provider);
                    handles.bot_user_id = Some(99);
                    (handles, 42, "Check please")
                }
                ChatKind::PrivateGroup => (
                    group_handles(&telegram, &provider, true).await,
                    GROUP,
                    "Check please",
                ),
                ChatKind::SharedGroup => (
                    group_handles(&telegram, &provider, false).await,
                    GROUP,
                    "@tellm_bot Check please",
                ),
            };
            handles
                .rooms
                .lock()
                .await
                .get_or_default(chat_id)
                .settings
                .mode = mode;
            let mut photo = group_message(7, "");
            photo.chat.id = chat_id;
            photo.text = None;
            photo.caption = Some("Anything about mobile internet speed here?".to_string());
            photo.photo = Some(vec![tellm_telegram::PhotoSize {
                file_id: "q".to_string(),
                width: 1,
                height: 1,
                file_size: Some(6),
            }]);
            let mut reply = group_message(7, text);
            reply.chat.id = chat_id;
            reply.message_id = 2;
            reply.reply_to_message = Some(Box::new(photo));

            handle_allowed_message(chat_id, reply, &handles, &AtomicBool::new(false))
                .await
                .unwrap();

            assert_eq!(
                telegram.requests()[0].json_body(),
                serde_json::json!({ "file_id": "q" }),
                "{case}"
            );
            let requests = provider.requests();
            assert_eq!(requests.len(), 1, "{case}");
            let sent = requests[0].json_body()["messages"]
                .as_array()
                .and_then(|messages| messages.last().cloned());
            let quoted_turn = serde_json::json!({
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Replying to my earlier message:\n\
                                 > Anything about mobile internet speed here?"
                    },
                    {
                        "type": "image_url",
                        "image_url": { "url": "data:image/jpeg;base64,cXVvdGVk" }
                    },
                    { "type": "text", "text": "Check please" }
                ]
            });
            assert_eq!(sent.as_ref(), Some(&quoted_turn), "{case}");
            let rooms = handles.rooms.lock().await;
            let history = &rooms.get(chat_id).unwrap().history;
            if kind == ChatKind::SharedGroup {
                assert!(history.is_empty(), "{case}: a shared group keeps nothing");
            } else {
                assert_eq!(
                    history.first().map(Arc::as_ref),
                    Some(&quoted_turn),
                    "{case}: the quote is part of the stored turn"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_private_group_answers_every_message_in_its_conversation() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![
            completion("In May.", 10, 5),
            completion("Sofia.", 10, 5),
        ]);
        let handles = group_handles(&telegram, &provider, true).await;
        handles
            .rooms
            .lock()
            .await
            .get_or_default(GROUP)
            .append_turn(WireFormat::Compat, compat_turn("I move soon.", "Noted."));

        handle_allowed_message(
            GROUP,
            group_message(8, "when again?"),
            &handles,
            &AtomicBool::new(false),
        )
        .await
        .unwrap();

        assert_eq!(
            provider.requests()[0].json_body()["messages"],
            serde_json::json!([
                { "role": "user", "content": "I move soon." },
                { "role": "assistant", "content": "Noted." },
                { "role": "user", "content": "when again?" }
            ])
        );
        assert_eq!(sent_texts(&telegram), vec!["In May."]);
        assert!(
            sent_message_bodies(&telegram)[0]
                .get("reply_parameters")
                .is_none(),
            "nothing else waits, so the answer needs no quote"
        );

        // Another message waits behind this one: the answer quotes its
        // question so it is clear which one it answers.
        let worker = tokio::spawn(std::future::pending::<()>());
        handles.workers.lock().unwrap().insert(
            GROUP,
            vec![WorkerRegistration {
                worker_id: 1,
                cancelled: Arc::default(),
                abort_requested: false,
                abort_handle: Some(worker.abort_handle()),
                inbox: ChatInbox::new(Some(text_message("waiting"))),
            }],
        );
        let mut question = group_message(8, "and where?");
        question.message_id = 5;
        handle_allowed_message(GROUP, question, &handles, &AtomicBool::new(false))
            .await
            .unwrap();
        worker.abort();
        assert_eq!(
            sent_message_bodies(&telegram)[1]["reply_parameters"]["message_id"],
            serde_json::json!(5)
        );
    }

    #[tokio::test]
    async fn in_a_shared_group_only_an_owner_changes_anything_and_group_marks_it() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, false).await;
        let cancelled = AtomicBool::new(false);
        let send = |from, text| {
            let message = group_message(from, text);
            let handles = &handles;
            let cancelled = &cancelled;
            async move {
                handle_allowed_message(GROUP, message, handles, cancelled)
                    .await
                    .unwrap();
            }
        };

        send(8, "/new").await;
        send(7, "/group private").await;
        assert_eq!(
            handles.config.lock().await.telegram.access(GROUP),
            Some(Access::Private)
        );
        send(7, "/group shared").await;
        assert_eq!(
            handles.config.lock().await.telegram.access(GROUP),
            Some(Access::Shared)
        );
        send(7, "/group shared").await;

        assert_eq!(
            sent_texts(&telegram),
            vec![
                format_reject(CommandReject::SharedGroupOwnerOnly),
                groups::status_reply(ChatKind::PrivateGroup, true),
                groups::status_reply(ChatKind::SharedGroup, true),
                groups::status_reply(ChatKind::SharedGroup, false),
            ]
        );
    }

    #[tokio::test]
    async fn a_private_group_says_when_someone_who_isnt_an_owner_joins() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let joined = |members: &[(i64, &str)]| {
            let mut message = group_message(7, "");
            message.text = None;
            message.new_chat_members = members
                .iter()
                .map(|(id, name)| tellm_telegram::User {
                    id: *id,
                    is_bot: *id == 99,
                    first_name: (*name).to_string(),
                    username: None,
                    can_read_all_group_messages: None,
                })
                .collect();
            message
        };
        let cancelled = AtomicBool::new(false);

        let private = group_handles(&telegram, &provider, true).await;
        for members in [&[(99, "tellm"), (7, "Owner")][..], &[(8, "Ivo")][..]] {
            handle_allowed_message(GROUP, joined(members), &private, &cancelled)
                .await
                .unwrap();
        }
        let shared = group_handles(&telegram, &provider, false).await;
        handle_allowed_message(GROUP, joined(&[(9, "Mia")]), &shared, &cancelled)
            .await
            .unwrap();

        assert_eq!(sent_texts(&telegram), vec![groups::join_notice(&["Ivo"])]);
        assert!(provider.requests().is_empty());
    }

    #[tokio::test]
    async fn start_shows_help_in_a_direct_chat_and_model_keeps_the_same_model() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = mock_handles(&telegram, &provider);
        handles
            .rooms
            .lock()
            .await
            .get_or_default(42)
            .append_turn(WireFormat::Compat, compat_turn("Hi.", "Hello."));
        let cancelled = AtomicBool::new(false);

        for text in ["/start", "/model local"] {
            handle_allowed_message(42, text_message(text), &handles, &cancelled)
                .await
                .unwrap();
        }

        let sent = sent_texts(&telegram);
        assert_eq!(sent.len(), 2, "{sent:?}");
        assert!(
            sent[0].contains("- /new - start a new chat\n- /summary"),
            "{}",
            sent[0]
        );
        assert_eq!(sent[1], "Already using local. Nothing changed.");
        assert_eq!(
            handles.rooms.lock().await.get_or_default(42).history.len(),
            2,
            "the conversation goes on"
        );
    }

    fn membership(from: i64, old: &str, new: &str) -> tellm_telegram::ChatMemberUpdated {
        serde_json::from_value(serde_json::json!({
            "chat": { "id": GROUP, "title": "Family" },
            "from": { "id": from, "is_bot": false, "first_name": "Ana" },
            "old_chat_member": { "status": old },
            "new_chat_member": { "status": new },
        }))
        .unwrap()
    }

    async fn wait_for_sent(telegram: &MockHttpServer, count: usize) -> Vec<String> {
        for _ in 0..200 {
            let sent = sent_requests(telegram);
            if sent.len() >= count {
                return sent;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        sent_requests(telegram)
    }

    /// Every message-sending request, by method name.
    fn sent_requests(telegram: &MockHttpServer) -> Vec<String> {
        telegram
            .requests()
            .iter()
            .filter(|request| request.path.contains("/send"))
            .map(|request| {
                request
                    .path
                    .rsplit('/')
                    .next()
                    .unwrap_or_default()
                    .to_string()
            })
            .collect()
    }

    #[tokio::test]
    async fn the_bot_removed_from_a_group_forgets_it_and_a_promotion_changes_nothing() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, true).await;
        handles
            .rooms
            .lock()
            .await
            .get_or_default(GROUP)
            .settings
            .role = Some("Be brief.".to_string());

        handle_membership_change(membership(7, "member", "administrator"), &handles).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            telegram.requests().is_empty(),
            "becoming an admin sends no second welcome"
        );
        assert!(chat_is_allowed(GROUP, &handles).await);

        handle_membership_change(membership(7, "administrator", "kicked"), &handles).await;
        {
            let config = handles.config.lock().await;
            assert!(!config.telegram.is_allowed(GROUP));
        }
        assert!(!chat_is_allowed(GROUP, &handles).await);
        assert_eq!(
            handles.rooms.lock().await.get_or_default(GROUP).settings,
            rooms::RoomSettings::default(),
            "the room starts over"
        );

        handle_membership_change(membership(7, "left", "member"), &handles).await;
        assert_eq!(
            wait_for_sent(&telegram, 2).await,
            ["sendMessage", "sendMessage"]
        );
        assert!(chat_is_allowed(GROUP, &handles).await);
        assert_eq!(
            request_bodies(&telegram, "sendMessage")[1]["text"],
            serde_json::json!(groups::GROUP_QUESTION),
            "added back, the group starts shared and is asked again"
        );
    }

    #[tokio::test]
    async fn a_new_group_gets_a_model_picker_and_is_asked_who_uses_it() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let shared = group_handles(&telegram, &provider, false).await;
        let setup = room_setup_reply(GROUP, false, &shared).await;
        send_room_setup(GROUP, setup, &shared).await.unwrap();

        let requests = request_bodies(&telegram, "sendMessage");
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0]["reply_markup"]["inline_keyboard"][0][0],
            serde_json::json!({ "text": "✓ local", "callback_data": "/model local" })
        );
        assert_eq!(
            requests[1],
            serde_json::json!({
                "chat_id": GROUP,
                "text": groups::GROUP_QUESTION,
                "link_preview_options": { "is_disabled": true },
                "reply_markup": { "inline_keyboard": [[
                    { "text": "Just me", "callback_data": "/group private" },
                    { "text": "✓ Others too", "callback_data": "/group shared" }
                ]] }
            })
        );

        let private = group_handles(&telegram, &provider, true).await;
        assert!(!room_setup_reply(GROUP, false, &private).await.ask_group);
        assert!(
            !room_setup_reply(42, false, &private).await.ask_group,
            "a direct chat isn't a group"
        );
    }

    #[tokio::test]
    async fn a_group_a_stranger_added_is_left_unless_approved_in_time() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, false).await;

        leave_unless_approved(GROUP, handles.clone(), Duration::ZERO).await;
        assert!(telegram.requests().is_empty(), "an approved group is kept");

        handles.access.lock().await.deny_chat(GROUP);
        leave_unless_approved(GROUP, handles.clone(), Duration::ZERO).await;
        assert_eq!(
            request_bodies(&telegram, "leaveChat"),
            [serde_json::json!({ "chat_id": GROUP })]
        );
    }

    #[tokio::test]
    async fn each_group_member_gets_the_menu_that_applies_and_it_follows_the_room() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, false).await;
        let menu_names = |body: &serde_json::Value| {
            body["commands"]
                .as_array()
                .unwrap()
                .iter()
                .map(|command| command["command"].as_str().unwrap().to_string())
                .collect::<Vec<_>>()
        };

        sync_menus(GROUP, &handles).await;
        let menus = request_bodies(&telegram, "setMyCommands");
        assert_eq!(menus.len(), 2);
        assert_eq!(
            menus[0]["scope"],
            serde_json::json!({ "type": "chat", "chat_id": GROUP })
        );
        assert_eq!(
            menu_names(&menus[0]),
            ["id", "help"],
            "members of a shared group"
        );
        assert_eq!(
            menus[1]["scope"],
            serde_json::json!({ "type": "chat_member", "chat_id": GROUP, "user_id": 7 })
        );
        assert!(menu_names(&menus[1]).contains(&"group".to_string()));
        assert!(!menu_names(&menus[1]).contains(&"new".to_string()));

        sync_menus(GROUP, &handles).await;
        assert_eq!(
            request_bodies(&telegram, "setMyCommands").len(),
            2,
            "unchanged menus aren't sent again"
        );

        // A command that changes the room updates its menus.
        handle_allowed_message(
            GROUP,
            group_message(7, "/group private"),
            &handles,
            &AtomicBool::new(false),
        )
        .await
        .unwrap();
        let menus = request_bodies(&telegram, "setMyCommands");
        assert_eq!(menus.len(), 4);
        assert!(menu_names(&menus[2]).contains(&"new".to_string()));
        assert!(menu_names(&menus[3]).contains(&"new".to_string()));

        clear_menus(GROUP, &handles).await;
        assert_eq!(request_bodies(&telegram, "deleteMyCommands").len(), 2);
    }

    #[tokio::test]
    async fn help_lists_what_applies_to_its_sender() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, false).await;
        let cancelled = AtomicBool::new(false);

        handle_allowed_message(GROUP, group_message(8, "/help"), &handles, &cancelled)
            .await
            .unwrap();
        handle_allowed_message(GROUP, group_message(7, "/help"), &handles, &cancelled)
            .await
            .unwrap();

        let sent = sent_texts(&telegram);
        assert_eq!(
            sent[0],
            "- /id - show this Telegram chat id\n- /help - show commands"
        );
        assert!(sent[1].contains("- /group private|shared"), "{}", sent[1]);
    }

    #[tokio::test]
    async fn a_group_that_becomes_a_supergroup_keeps_its_room_under_the_new_id() {
        const SUPERGROUP: i64 = -1_009;
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, true).await;
        handles.config.lock().await.telegram.pin(GROUP, "local");
        handles
            .rooms
            .lock()
            .await
            .get_or_default(GROUP)
            .settings
            .role = Some("Be brief.".to_string());

        let mut moved = group_message(7, "");
        moved.text = None;
        moved.migrate_to_chat_id = Some(SUPERGROUP);
        assert_eq!(migration(&moved), Some((GROUP, SUPERGROUP)));
        let mut arrived = group_message(7, "");
        arrived.chat.id = SUPERGROUP;
        arrived.migrate_from_chat_id = Some(GROUP);
        assert_eq!(migration(&arrived), Some((GROUP, SUPERGROUP)));

        handle_migration(GROUP, SUPERGROUP, &handles).await;
        handle_migration(GROUP, SUPERGROUP, &handles).await;

        {
            let config = handles.config.lock().await;
            assert_eq!(allowed(&config), [SUPERGROUP, 42]);
            assert_eq!(
                config.telegram.chats[&SUPERGROUP],
                ChatConfig {
                    access: Access::Private,
                    model: Some("local".to_string()),
                }
            );
        }
        assert!(chat_is_allowed(SUPERGROUP, &handles).await);
        assert!(!chat_is_allowed(GROUP, &handles).await);
        let rooms = handles.rooms.lock().await;
        assert!(rooms.get(GROUP).is_none());
        assert_eq!(
            rooms.get(SUPERGROUP).unwrap().settings.role.as_deref(),
            Some("Be brief.")
        );
    }

    #[tokio::test]
    async fn an_owner_writing_directly_needs_no_pairing_code() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, false).await;
        let mut message = group_message(7, "hi");
        message.chat.id = 7;
        assert!(is_owner_direct_chat(&message, &handles).await);
        message.from.as_mut().unwrap().id = 8;
        assert!(
            !is_owner_direct_chat(&message, &handles).await,
            "someone else in the owner's chat id"
        );
        let mut stranger = group_message(8, "hi");
        stranger.chat.id = 8;
        assert!(!is_owner_direct_chat(&stranger, &handles).await);

        assert!(approve_chat(7, &handles).await.unwrap());
        assert!(chat_is_allowed(7, &handles).await);
        assert_eq!(
            handles.config.lock().await.telegram.access(7),
            Some(Access::Private)
        );
    }

    /// The placeholder user Telegram puts in `from` when a message is sent
    /// on behalf of a chat; it is the same in every chat.
    const PLACEHOLDER: i64 = 500;

    /// A message an anonymous admin sends in group `chat_id`: the group is
    /// in `sender_chat` and the shared placeholder bot in `from`.
    fn anonymous_admin_message(chat_id: i64, text: &str) -> IncomingMessage {
        let mut message = group_message(PLACEHOLDER, text);
        message.chat.id = chat_id;
        message.sender_chat = Some(tellm_telegram::Chat {
            id: chat_id,
            title: None,
        });
        message.from.as_mut().unwrap().is_bot = true;
        message
    }

    #[tokio::test]
    async fn an_anonymous_admins_pairing_approves_the_group_without_an_owner() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, false).await;
        let code = handles
            .access
            .lock()
            .await
            .arm_room(-6, now_access_time())
            .unwrap()
            .code;
        let message = anonymous_admin_message(-6, &format!("/pair {code}"));
        let code = pair_code_from_message(&message, handles.bot_username.as_deref()).unwrap();

        handle_pair_attempt(-6, code, message.sender_user_id(), &handles)
            .await
            .unwrap();

        assert!(chat_is_allowed(-6, &handles).await);
        assert_eq!(handles.config.lock().await.telegram.owner_user_ids, [7]);
        // The setup reply goes out with the model picker under it.
        assert!(
            telegram
                .requests()
                .iter()
                .any(|request| String::from_utf8_lossy(&request.body)
                    .contains(NO_OWNER_FROM_PAIRING))
        );
    }

    #[tokio::test]
    async fn a_placeholder_saved_as_owner_grants_no_privilege() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, true).await;
        // A pairing before this check could have saved the placeholder.
        handles
            .config
            .lock()
            .await
            .telegram
            .owner_user_ids
            .push(PLACEHOLDER);
        handles.access.lock().await.add_owner(PLACEHOLDER);
        let cancelled = AtomicBool::new(false);

        let anonymous = anonymous_admin_message(GROUP, "/allow -1234");
        handle_allowed_message(GROUP, anonymous, &handles, &cancelled)
            .await
            .unwrap();
        assert!(!chat_is_allowed(-1234, &handles).await);

        // The same id posting as a person is an owner.
        let person = group_message(PLACEHOLDER, "/allow -1234");
        handle_allowed_message(GROUP, person, &handles, &cancelled)
            .await
            .unwrap();
        assert!(chat_is_allowed(-1234, &handles).await);
    }

    #[tokio::test]
    async fn a_message_in_a_forum_topic_is_answered_in_that_topic() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![completion("In May.", 10, 5)]);
        let handles = group_handles(&telegram, &provider, true).await;
        let mut question = group_message(7, "when?");
        question.message_thread_id = Some(12);
        question.is_topic_message = true;

        let scoped = handles.for_message(&question);
        handle_allowed_message(GROUP, question, &scoped, &AtomicBool::new(false))
            .await
            .unwrap();

        let answers = sent_message_bodies(&telegram);
        assert_eq!(answers.len(), 1);
        assert_eq!(answers[0]["message_thread_id"], serde_json::json!(12));
        for typing in request_bodies(&telegram, "sendChatAction") {
            assert_eq!(typing["message_thread_id"], serde_json::json!(12));
        }

        let mut reply = group_message(7, "and?");
        reply.message_thread_id = Some(3);
        assert!(
            handles
                .for_message(&reply)
                .telegram
                .clone()
                .send_message(GROUP, "x")
                .await
                .is_ok()
        );
        assert!(
            sent_message_bodies(&telegram)[1]
                .get("message_thread_id")
                .is_none(),
            "a reply thread outside a forum topic isn't a topic"
        );
    }

    #[test]
    fn the_waiting_count_stops_at_zero() {
        let inbox = ChatInbox::new(Some(text_message("1")));
        inbox.try_enqueue(text_message("2")).unwrap();
        inbox.try_enqueue(text_message("3")).unwrap();
        assert_eq!(inbox.waiting_count(), 3);
        inbox.consume_waiting(2);
        assert_eq!(inbox.waiting_count(), 1);
        inbox.consume_waiting(2);
        assert_eq!(inbox.waiting_count(), 0);
    }

    /// A press of a button under message 30, as the worker gets it.
    fn button_press(from: i64, command: &str) -> IncomingMessage {
        let mut press = group_message(from, command);
        press.message_id = 30;
        press.button_press = Some(format!("query-{from}"));
        press
    }

    fn request_bodies(telegram: &MockHttpServer, method: &str) -> Vec<serde_json::Value> {
        telegram
            .requests()
            .iter()
            .filter(|request| request.path.ends_with(&format!("/{method}")))
            .map(|request| request.json_body())
            .collect()
    }

    #[tokio::test]
    async fn a_button_runs_its_command_as_its_presser_and_answers_in_the_press() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, false).await;
        let cancelled = AtomicBool::new(false);

        handle_allowed_message(
            GROUP,
            button_press(8, "/group private"),
            &handles,
            &cancelled,
        )
        .await
        .unwrap();
        assert_eq!(
            handles.config.lock().await.telegram.access(GROUP),
            Some(Access::Shared)
        );
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery"),
            [serde_json::json!({
                "callback_query_id": "query-8",
                "text": "Only the bot's owner can use these buttons.",
                "show_alert": true
            })],
            "a member who isn't an owner gets a dialog, and the chat gets nothing"
        );
        assert!(sent_texts(&telegram).is_empty());

        handle_allowed_message(GROUP, button_press(7, "/model local"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery")[1]["text"],
            serde_json::json!("Keeping local.")
        );
        assert_eq!(
            request_bodies(&telegram, "editMessageReplyMarkup").len(),
            1,
            "pressing the checked model keeps it and closes the picker"
        );
        assert!(sent_texts(&telegram).is_empty());

        handle_allowed_message(
            GROUP,
            button_press(7, "/group private"),
            &handles,
            &cancelled,
        )
        .await
        .unwrap();
        assert_eq!(
            handles.config.lock().await.telegram.access(GROUP),
            Some(Access::Private)
        );
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery")[2],
            serde_json::json!({ "callback_query_id": "query-7" })
        );
        assert_eq!(
            request_bodies(&telegram, "editMessageReplyMarkup")[1],
            serde_json::json!({
                "chat_id": GROUP,
                "message_id": 30,
                "reply_markup": { "inline_keyboard": [] }
            }),
            "the chosen buttons go away"
        );
        assert_eq!(
            sent_texts(&telegram),
            [groups::status_reply(ChatKind::PrivateGroup, true)]
        );
    }

    /// A press as Telegram sends it: `shown` are the buttons its message still
    /// has, and `None` is a deleted message.
    fn raw_press(data: &str, shown: Option<&[&str]>) -> tellm_telegram::CallbackQuery {
        let mut pressed = serde_json::json!({
            "message_id": 30,
            "chat": { "id": GROUP, "type": "group" },
            "date": 0
        });
        if let Some(shown) = shown {
            let buttons: Vec<_> = shown
                .iter()
                .map(|data| serde_json::json!([{ "text": "Choice", "callback_data": data }]))
                .collect();
            pressed["date"] = serde_json::json!(1_000);
            pressed["reply_markup"] = serde_json::json!({ "inline_keyboard": buttons });
        }
        serde_json::from_value(serde_json::json!({
            "id": "query",
            "from": { "id": 7, "is_bot": false, "first_name": "Ivo" },
            "message": pressed,
            "data": data
        }))
        .unwrap()
    }

    /// Waits until the mock has answered `count` button presses.
    async fn answers(telegram: &MockHttpServer, count: usize) -> Vec<serde_json::Value> {
        for _ in 0..400 {
            let answers = request_bodies(telegram, "answerCallbackQuery");
            if answers.len() >= count {
                return answers;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("the press got no answer");
    }

    #[tokio::test]
    async fn a_press_counts_only_while_its_message_shows_the_button() {
        for (case, shown) in [
            ("data no button of the message has", Some(&["/cost on"][..])),
            ("buttons already removed", Some(&[][..])),
            ("a deleted message", None),
        ] {
            let telegram = telegram_mock();
            let provider = MockHttpServer::start(Vec::new());
            let handles = group_handles(&telegram, &provider, true).await;
            let mut dispatchers = BTreeMap::new();

            handle_button_press(
                raw_press("/group shared", shown),
                &handles,
                &mut dispatchers,
            )
            .await;

            assert_eq!(
                answers(&telegram, 1).await[0]["text"],
                "This button no longer works.",
                "{case}"
            );
            assert!(dispatchers.is_empty(), "{case}: nothing is queued");
        }

        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, true).await;
        let mut dispatchers = BTreeMap::new();
        handle_button_press(
            raw_press("/group shared", Some(&["/group private", "/group shared"])),
            &handles,
            &mut dispatchers,
        )
        .await;
        assert_eq!(answers(&telegram, 1).await[0].get("text"), None);
        stop_chat_workers(dispatchers, &handles.workers).await;
        assert_eq!(
            handles.config.lock().await.telegram.access(GROUP),
            Some(Access::Shared),
            "a button the message shows runs its command"
        );
    }

    /// A private group whose owner saved `facts`, and the commands that the
    /// buttons of a `/forget` sent there carry.
    async fn with_saved_facts(
        telegram: &MockHttpServer,
        facts: &str,
    ) -> (RuntimeHandles, Vec<String>) {
        let handles = group_handles(telegram, &MockHttpServer::start(Vec::new()), true).await;
        memory::save_to(&handles.memory_file, &memory::Memory::parse(facts)).unwrap();
        handle_allowed_message(
            GROUP,
            group_message(7, "/forget"),
            &handles,
            &AtomicBool::new(false),
        )
        .await
        .unwrap();
        let menu = request_bodies(telegram, "sendMessage").remove(0);
        let commands = menu["reply_markup"]["inline_keyboard"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row[0]["callback_data"].as_str().unwrap().to_string())
            .collect();
        (handles, commands)
    }

    async fn saved_facts(handles: &RuntimeHandles) -> Vec<String> {
        let memory = memory::load(&handles.memory_file).await.unwrap();
        memory.facts().into_iter().map(str::to_string).collect()
    }

    async fn press(handles: &RuntimeHandles, command: &str) {
        handle_allowed_message(
            GROUP,
            button_press(7, command),
            handles,
            &AtomicBool::new(false),
        )
        .await
        .unwrap();
    }

    fn remove_memory_file(handles: &RuntimeHandles) {
        let _ = std::fs::remove_dir_all(handles.memory_file.parent().unwrap());
    }

    #[tokio::test]
    async fn forget_buttons_remove_the_facts_they_showed_and_each_only_once() {
        let telegram = telegram_mock();
        let (handles, commands) =
            with_saved_facts(&telegram, "- Two kids\n- Sofia\n- Has a dog\n").await;

        press(&handles, &commands[0]).await;
        press(&handles, &commands[1]).await;
        press(&handles, &commands[1]).await;

        assert_eq!(saved_facts(&handles).await, ["Has a dog"]);
        assert_eq!(
            sent_texts(&telegram),
            [
                memory::forget_id_reply(Some("Two kids")),
                memory::forget_id_reply(Some("Sofia")),
                memory::forget_id_reply(None),
            ]
        );
        remove_memory_file(&handles);
    }

    #[tokio::test]
    async fn a_forget_button_never_removes_a_fact_that_changed_since() {
        let telegram = telegram_mock();
        let (handles, commands) =
            with_saved_facts(&telegram, "- Two kids\n- Sofia\n- Has a dog\n").await;

        // The owner edits the file by hand while the buttons are up.
        let edited = memory::Memory::parse("- Has a dog\n- Three kids\n- Sofia\n");
        memory::save_to(&handles.memory_file, &edited).unwrap();
        press(&handles, &commands[0]).await;
        assert_eq!(
            saved_facts(&handles).await,
            ["Has a dog", "Three kids", "Sofia"]
        );
        press(&handles, &commands[1]).await;
        assert_eq!(saved_facts(&handles).await, ["Has a dog", "Three kids"]);
        remove_memory_file(&handles);
    }

    #[tokio::test]
    async fn a_number_removes_a_fact_when_typed_but_not_from_an_old_button() {
        let telegram = telegram_mock();
        let (handles, _) = with_saved_facts(&telegram, "- Two kids\n- Sofia\n").await;

        press(&handles, "/forget 1").await;
        assert_eq!(saved_facts(&handles).await, ["Two kids", "Sofia"]);
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery"),
            [serde_json::json!({
                "callback_query_id": "query-7",
                "text": "This list is out of date. Send /forget for a new one.",
                "show_alert": true
            })]
        );
        assert_eq!(request_bodies(&telegram, "editMessageReplyMarkup").len(), 1);

        handle_allowed_message(
            GROUP,
            group_message(7, "/forget 1"),
            &handles,
            &AtomicBool::new(false),
        )
        .await
        .unwrap();
        assert_eq!(saved_facts(&handles).await, ["Sofia"]);
        remove_memory_file(&handles);
    }

    #[tokio::test]
    async fn without_buttons_forget_lists_the_facts_by_number() {
        let telegram = MockHttpServer::start_with(|request| {
            if request.path.ends_with("/sendMessage") {
                MockResponse::json(
                    400,
                    serde_json::json!({
                        "ok": false,
                        "error_code": 400,
                        "description": "Bad Request: reply markup is too long"
                    }),
                )
            } else {
                MockResponse::json(
                    200,
                    serde_json::json!({ "ok": true, "result": { "message_id": 1 } }),
                )
            }
        });
        let (handles, _) = with_saved_facts(&telegram, "- Two kids\n- Sofia\n").await;

        assert_eq!(
            sent_texts(&telegram),
            [
                "Which fact should I forget? Send /forget with its number.\n\n\
              1. Two kids\n2. Sofia"
            ]
        );
        remove_memory_file(&handles);
    }

    /// A private group with a second model, "other", and a role.
    async fn group_with_choices(
        telegram: &MockHttpServer,
        provider: &MockHttpServer,
    ) -> RuntimeHandles {
        let handles = group_handles(telegram, provider, true).await;
        {
            let mut config = handles.config.lock().await;
            let local = config.models["local"].clone();
            config.models.insert("other".to_string(), local);
        }
        let mut rooms = handles.rooms.lock().await;
        rooms.get_or_default(GROUP).settings.role = Some("You are terse.".to_string());
        drop(rooms);
        handles
    }

    async fn say(handles: &RuntimeHandles, text: &str) {
        handle_allowed_message(
            GROUP,
            group_message(7, text),
            handles,
            &AtomicBool::new(false),
        )
        .await
        .unwrap();
    }

    async fn press_on(handles: &RuntimeHandles, menu_id: i64, command: &str) {
        let mut press = button_press(7, command);
        press.message_id = menu_id;
        handle_allowed_message(GROUP, press, handles, &AtomicBool::new(false))
            .await
            .unwrap();
    }

    /// The room's settings and how many items its conversation has.
    async fn room_state(handles: &RuntimeHandles) -> (rooms::RoomSettings, usize) {
        let mut rooms = handles.rooms.lock().await;
        let room = rooms.get_or_default(GROUP);
        (room.settings.clone(), room.history.len())
    }

    #[tokio::test]
    async fn a_menu_from_before_the_latest_answer_cannot_clear_the_chat() {
        let chat = "the chat as it is";
        for (menu, choice, loses, kept) in [
            ("/model", "/model other", chat, "Keeping other."),
            ("/mode", "/mode message", chat, "Keeping message mode."),
            (
                "/role",
                "/role clear",
                "the role and the chat as they are",
                "No role is set.",
            ),
        ] {
            let telegram = telegram_mock_with_offer_ids(30);
            let provider = MockHttpServer::start(vec![completion("Yes.", 10, 5)]);
            let handles = group_with_choices(&telegram, &provider).await;
            say(&handles, menu).await;
            say(&handles, "Is it raining?").await;
            let before = room_state(&handles).await;
            assert_eq!(
                before.1, 2,
                "{menu}: the chat has a question and its answer"
            );

            press_on(&handles, 30, choice).await;
            press_on(&handles, 30, choice).await;

            assert_eq!(room_state(&handles).await, before, "{menu}");
            let refused = serde_json::json!({
                "callback_query_id": "query-7",
                "text": format!(
                    "This menu is from earlier, and this button would clear {loses} now. \
                     Send {menu} for a new menu."
                ),
                "show_alert": true
            });
            assert_eq!(
                request_bodies(&telegram, "answerCallbackQuery"),
                [refused.clone(), refused]
            );
            assert_eq!(request_bodies(&telegram, "editMessageReplyMarkup").len(), 2);

            // A new menu is for the chat as it is, and works once.
            say(&handles, menu).await;
            press_on(&handles, 31, choice).await;
            let after = room_state(&handles).await;
            assert_eq!(after.1, 0, "{menu}: the choice clears the chat");
            assert_ne!(after.0, before.0, "{menu}: the choice is made");
            press_on(&handles, 31, choice).await;
            assert_eq!(room_state(&handles).await, after);
            assert_eq!(
                request_bodies(&telegram, "answerCallbackQuery")[3]["text"],
                *kept
            );
        }
    }

    #[tokio::test]
    async fn after_a_restart_an_old_menu_only_works_where_nothing_is_lost() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![completion("Yes.", 10, 5)]);
        let handles = group_with_choices(&telegram, &provider).await;

        press_on(&handles, 7, "/model other").await;
        let (settings, _) = room_state(&handles).await;
        assert_eq!(settings.model_key.as_deref(), Some("other"));

        press_on(&handles, 7, "/role clear").await;
        assert!(
            room_state(&handles).await.0.role.is_some(),
            "the menu may have shown another role"
        );

        say(&handles, "Is it raining?").await;
        press_on(&handles, 7, "/model local").await;
        let (settings, items) = room_state(&handles).await;
        assert_eq!((settings.model_key.as_deref(), items), (Some("other"), 2));
    }

    #[tokio::test]
    async fn a_press_waiting_behind_a_question_cannot_clear_its_answer() {
        let telegram = telegram_mock_with_offer_ids(30);
        let provider = MockHttpServer::start(vec![completion("Yes.", 10, 5)]);
        let handles = group_with_choices(&telegram, &provider).await;
        say(&handles, "/model").await;
        let mut dispatchers = BTreeMap::new();

        // Both are queued before the chat's worker gets to run.
        let question = group_message(7, "Is it raining?");
        send_to_chat_worker(GROUP, question, &handles, &mut dispatchers);
        let press = raw_press("/model other", Some(&["/model local", "/model other"]));
        handle_button_press(press, &handles, &mut dispatchers).await;

        assert_eq!(answers(&telegram, 1).await[0]["show_alert"], true);
        stop_chat_workers(dispatchers, &handles.workers).await;
        let (settings, items) = room_state(&handles).await;
        assert_eq!((settings.model_key, items), (None, 2));
    }

    #[tokio::test]
    async fn bare_commands_offer_their_choices_and_the_checked_one_keeps_it() {
        let telegram = MockHttpServer::start(
            (0..40)
                .map(|_| MockResponse::json(200, serde_json::json!({ "ok": true, "result": true })))
                .collect(),
        );
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, true).await;
        let cancelled = AtomicBool::new(false);
        let send = |text: &'static str| {
            let handles = handles.clone();
            async move {
                let cancelled = AtomicBool::new(false);
                handle_allowed_message(GROUP, group_message(7, text), &handles, &cancelled)
                    .await
                    .unwrap();
            }
        };

        send("/mode").await;
        send("/reasoning").await;
        send("/cost").await;
        let offered = request_bodies(&telegram, "sendMessage");
        assert_eq!(offered.len(), 3);
        assert_eq!(
            offered[0],
            serde_json::json!({
                "chat_id": GROUP,
                "text": format!("Mode: chat.\n\n{}", buttons::MODE_CHOICES),
                "link_preview_options": { "is_disabled": true },
                "reply_markup": { "inline_keyboard": [[
                    { "text": "✓ chat", "callback_data": "/mode chat" },
                    { "text": "message", "callback_data": "/mode message" }
                ]] }
            })
        );
        assert_eq!(
            offered[1]["reply_markup"]["inline_keyboard"][0][0],
            serde_json::json!({ "text": "✓ default (medium)", "callback_data": "/reasoning default" })
        );
        assert_eq!(
            offered[2]["reply_markup"]["inline_keyboard"],
            serde_json::json!([[{ "text": "Show the cost line", "callback_data": "/cost on" }]]),
            "the group's cost line is off"
        );

        handle_allowed_message(GROUP, button_press(7, "/mode chat"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery"),
            [serde_json::json!({
                "callback_query_id": "query-7",
                "text": "Keeping chat mode.",
                "show_alert": false
            })]
        );
        assert_eq!(request_bodies(&telegram, "editMessageReplyMarkup").len(), 1);
        assert!(sent_texts(&telegram).is_empty(), "keeping posts nothing");

        handle_allowed_message(
            GROUP,
            button_press(7, "/reasoning high"),
            &handles,
            &cancelled,
        )
        .await
        .unwrap();
        assert_eq!(
            handles
                .rooms
                .lock()
                .await
                .get_or_default(GROUP)
                .settings
                .thinking,
            Some(tellm_core::ThinkingLevel::High)
        );
        assert_eq!(request_bodies(&telegram, "editMessageReplyMarkup").len(), 2);
        assert_eq!(
            sent_texts(&telegram),
            [reasoning_set_reply(Some(tellm_core::ThinkingLevel::High))]
        );

        handle_allowed_message(
            GROUP,
            button_press(7, "/reasoning high"),
            &handles,
            &cancelled,
        )
        .await
        .unwrap();
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery")[2]["text"],
            serde_json::json!("Keeping reasoning at high.")
        );
    }

    #[tokio::test]
    async fn a_bare_role_asks_for_the_role_and_a_reply_sets_it() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, true).await;
        let cancelled = AtomicBool::new(false);

        let mut asking = group_message(7, "/role");
        asking.message_id = 12;
        handle_allowed_message(GROUP, asking, &handles, &cancelled)
            .await
            .unwrap();
        let asked = format!("Role: (none)\n\n{}", Prompt::Role.question());
        assert_eq!(
            request_bodies(&telegram, "sendMessage"),
            [serde_json::json!({
                "chat_id": GROUP,
                "text": asked,
                "link_preview_options": { "is_disabled": true },
                "reply_parameters": { "message_id": 12, "allow_sending_without_reply": true },
                "reply_markup": {
                    "force_reply": true,
                    "input_field_placeholder": Prompt::Role.placeholder(),
                    "selective": true
                }
            })],
            "only the asker gets the reply interface"
        );

        let mut answer = group_message(7, "You are terse.");
        answer.reply_to_message = Some(Box::new(group_message(99, &asked)));
        handle_allowed_message(GROUP, answer, &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            handles
                .rooms
                .lock()
                .await
                .get_or_default(GROUP)
                .settings
                .role
                .as_deref(),
            Some("You are terse.")
        );
        assert_eq!(sent_texts(&telegram), ["Role updated. Chat history reset."]);
        assert!(
            provider.requests().is_empty(),
            "the answer goes to the command, not the model"
        );

        handle_allowed_message(GROUP, group_message(7, "/role"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            request_bodies(&telegram, "sendMessage")[1]["reply_markup"],
            serde_json::json!({
                "inline_keyboard": [[{ "text": "Clear role", "callback_data": "/role clear" }]],
                "force_reply": true
            }),
            "with a role set, the prompt offers to clear it"
        );
        handle_allowed_message(GROUP, button_press(7, "/role clear"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            handles
                .rooms
                .lock()
                .await
                .get_or_default(GROUP)
                .settings
                .role,
            None
        );
        assert_eq!(request_bodies(&telegram, "editMessageReplyMarkup").len(), 1);
        handle_allowed_message(GROUP, button_press(7, "/role clear"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery")[1]["text"],
            serde_json::json!("No role is set."),
            "a second press clears nothing, so the conversation goes on"
        );
        assert_eq!(
            sent_texts(&telegram),
            [
                "Role updated. Chat history reset.",
                "Role cleared. Chat history reset."
            ]
        );
    }

    #[tokio::test]
    async fn a_shared_group_types_clear_instead_of_a_clear_button() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = group_handles(&telegram, &provider, false).await;
        handles
            .rooms
            .lock()
            .await
            .get_or_default(GROUP)
            .settings
            .role = Some("You are terse.".to_string());

        handle_allowed_message(
            GROUP,
            group_message(7, "/role"),
            &handles,
            &AtomicBool::new(false),
        )
        .await
        .unwrap();
        let markup = &request_bodies(&telegram, "sendMessage")[0]["reply_markup"];
        assert!(markup.get("inline_keyboard").is_none(), "{markup}");
        assert_eq!(markup["selective"], serde_json::json!(true));
    }

    #[test]
    fn input_shape_names_kind_and_length_never_content() {
        let secret = "my password is hunter2";
        let shape = input_shape(&text_message(secret));
        assert_eq!(shape, "text(22)");
        assert!(!shape.contains("hunter2"));

        assert_eq!(input_shape(&text_message("  Hi there \n")), "text(8)");
        assert_eq!(input_shape(&text_message("/start")), "text(6,slash)");
        assert_eq!(input_shape(&text_message("   ")), "none");

        let mut photo = text_message("");
        photo.text = None;
        photo.caption = Some("look at this".to_string());
        photo.photo = Some(vec![tellm_telegram::PhotoSize {
            file_id: "f".to_string(),
            width: 1,
            height: 1,
            file_size: None,
        }]);
        assert_eq!(input_shape(&photo), "photo+caption(12)");

        let mut document = text_message("");
        document.text = None;
        document.document = Some(tellm_telegram::Document {
            file_id: "d".to_string(),
            file_name: None,
            mime_type: None,
            file_size: None,
        });
        assert_eq!(input_shape(&document), "document");
        let file = document.document.clone();

        let mut voice = text_message("");
        voice.text = None;
        voice.voice = file.clone();
        assert_eq!(input_shape(&voice), "voice_note");
        let sticker = received(serde_json::json!({ "sticker": {} }));
        assert_eq!(input_shape(&sticker), "sticker");
        let mut album = photo.clone();
        let mut video = voice.clone();
        video.voice = None;
        video.video = file;
        album.album = vec![video.clone(), photo.clone(), video];
        assert_eq!(input_shape(&album), "photos(2)+videos(2)+caption(12)");

        let mut reply = text_message("Check please");
        reply.reply_to_message = Some(Box::new(photo));
        assert_eq!(input_shape(&reply), "text(12)+reply(photo+caption(12))");
        let mut rich = text_message("");
        rich.text = None;
        rich.rich_message = Some(tellm_telegram::RichMessage {
            text: "Option B.".to_string(),
        });
        reply.reply_to_message = Some(Box::new(rich));
        assert_eq!(input_shape(&reply), "text(12)+reply(rich(9))");
        reply.reply_to_message = Some(Box::new(text_message(" ")));
        assert_eq!(
            input_shape(&reply),
            "text(12)",
            "a replied-to message with nothing to quote, such as a service message"
        );
    }

    #[test]
    fn get_updates_failures_are_rate_limited_and_recovery_resets_state() {
        let start = StdInstant::now();
        let mut state = GetUpdatesLogState::default();

        assert_eq!(
            state.record_failure("502 Bad Gateway", start),
            Some(GetUpdatesFailureReport {
                consecutive_failures: 1,
                elapsed: Duration::ZERO,
                suppressed: 0,
                first: true,
                error_changed: false,
            })
        );
        assert_eq!(
            state.record_failure("502 Bad Gateway", start + Duration::from_secs(2)),
            None
        );
        assert_eq!(
            state.record_failure("request send failed", start + Duration::from_secs(4)),
            Some(GetUpdatesFailureReport {
                consecutive_failures: 3,
                elapsed: Duration::from_secs(4),
                suppressed: 1,
                first: false,
                error_changed: true,
            })
        );
        assert_eq!(
            state.record_failure("request send failed", start + Duration::from_secs(34)),
            Some(GetUpdatesFailureReport {
                consecutive_failures: 4,
                elapsed: Duration::from_secs(34),
                suppressed: 0,
                first: false,
                error_changed: false,
            })
        );
        assert_eq!(
            state.record_success(start + Duration::from_secs(36)),
            Some(GetUpdatesRecovery {
                failures: 4,
                downtime: Duration::from_secs(36),
            })
        );
        assert_eq!(state.record_success(start + Duration::from_secs(37)), None);
    }

    #[test]
    fn log_duration_uses_milliseconds_until_a_full_second() {
        assert_eq!(format_log_duration(Duration::from_millis(999)), "999ms");
        assert_eq!(format_log_duration(Duration::from_secs(2)), "2s");
        assert_eq!(format_log_duration(Duration::from_millis(2_125)), "2.125s");
    }

    #[test]
    fn chat_id_reply_reports_negative_group_ids() {
        assert_eq!(chat_id_reply(-100), "Chat id: -100.");
    }

    #[test]
    fn allowed_group_chat_ids_are_the_negative_ones() {
        let config = AccessConfig {
            allowed_chat_ids: [-300, -100, 42].into_iter().collect(),
            owner_user_ids: BTreeSet::new(),
        };

        assert_eq!(
            allowed_group_chat_ids(&config),
            [-300, -100].into_iter().collect()
        );
    }

    #[test]
    fn group_privacy_hint_names_botfather_privacy_mode() {
        let hint = group_privacy_hint(-100);

        assert!(hint.contains("chat_id=-100"));
        assert!(hint.contains("/setprivacy"));
        assert!(hint.contains("make it an admin"));
        assert!(
            !hint.contains("remove"),
            "re-adding the bot forgets the group"
        );
    }

    #[test]
    fn unknown_chat_hint_offers_pairing_and_allow_with_chat_id() {
        let hint = unknown_chat_hint(-100);
        assert!(hint.contains("Chat id: -100"));
        assert!(hint.contains("/pair CODE"));
        assert!(hint.contains("/allow -100"));
        assert!(hint.contains("registered owner"));
        assert!(!hint.contains("admin chat"));
    }

    #[test]
    fn switching_models_turns_off_settings_the_new_model_cannot_use() {
        let mut config = Config {
            default_model: "astra".to_string(),
            models: BTreeMap::new(),
            telegram: tellm_config::TelegramConfig::default(),
        };
        config
            .models
            .insert("astra".to_string(), test_model(WireFormat::Responses));
        config
            .models
            .insert("inkling".to_string(), test_model(WireFormat::Compat));
        let mut claude = test_model(WireFormat::Anthropic);
        claude.model_name = "claude-test".to_string();
        config.models.insert("claude".to_string(), claude);
        let both_on = || {
            RoomState::new(crate::rooms::RoomSettings {
                web_search: true,
                image_generation: true,
                ..crate::rooms::RoomSettings::default()
            })
        };

        let mut room = both_on();
        let note = drop_unsupported_settings(
            &mut room,
            &model_capabilities(&config, "inkling".to_string()),
        );
        assert_eq!(
            note.as_deref(),
            Some("Web search and image generation are now off: inkling doesn't support them.")
        );
        assert!(!room.settings.web_search && !room.settings.image_generation);

        let mut room = both_on();
        let note = drop_unsupported_settings(
            &mut room,
            &model_capabilities(&config, "claude".to_string()),
        );
        assert_eq!(
            note.as_deref(),
            Some("Image generation is now off: claude doesn't support it.")
        );
        assert!(room.settings.web_search && !room.settings.image_generation);

        let mut room = both_on();
        let note =
            drop_unsupported_settings(&mut room, &model_capabilities(&config, "astra".to_string()));
        assert_eq!(note, None, "a model that supports both keeps both");
        assert!(room.settings.web_search && room.settings.image_generation);

        let mut plan = test_model(WireFormat::Responses);
        plan.api_key_secret = None;
        plan.auth = tellm_config::ModelAuth::ChatGpt;
        config.models.insert("plan".to_string(), plan);
        let mut room = both_on();
        let plan_note =
            drop_unsupported_settings(&mut room, &model_capabilities(&config, "plan".to_string()));
        assert_eq!(
            plan_note.as_deref(),
            Some("Image generation is now off: plan doesn't support it."),
            "a ChatGPT plan searches but can't generate images"
        );
        assert!(room.settings.web_search && !room.settings.image_generation);

        assert_eq!(
            with_settings_note("Model set.".to_string(), note),
            "Model set."
        );
    }

    #[test]
    fn gemini_image_generation_capability_requires_image_model() {
        let room = RoomState::new(crate::rooms::RoomSettings {
            model_key: Some("gemini".to_string()),
            ..crate::rooms::RoomSettings::default()
        });
        let mut config = Config {
            default_model: "gemini".to_string(),
            models: BTreeMap::new(),
            telegram: tellm_config::TelegramConfig::default(),
        };

        let mut gemini = test_model(WireFormat::Gemini);
        gemini.model_name = "gemini-3.6-flash".to_string();
        config.models.insert("gemini".to_string(), gemini);
        let capabilities = room_capabilities(&config, &room, 42);
        assert!(capabilities.web_search);
        assert!(!capabilities.image_generation);

        for image_model in [
            "gemini-3.1-flash-image",
            "gemini-nano-banana-2.1",
            "gemini-nano-banana-3",
        ] {
            config.models.get_mut("gemini").unwrap().model_name = image_model.to_string();
            let capabilities = room_capabilities(&config, &room, 42);
            assert!(capabilities.web_search, "{image_model}");
            assert!(capabilities.image_generation, "{image_model}");
        }
    }

    #[test]
    fn meta_model_api_responses_disable_image_generation_capability() {
        let room = RoomState::new(crate::rooms::RoomSettings {
            model_key: Some("meta".to_string()),
            ..crate::rooms::RoomSettings::default()
        });
        let mut config = Config {
            default_model: "meta".to_string(),
            models: BTreeMap::new(),
            telegram: tellm_config::TelegramConfig::default(),
        };

        let mut meta = test_model(WireFormat::Responses);
        meta.model_name = "muse-spark-1.1".to_string();
        meta.base_url = Some(tellm_openai::META_MODEL_API_BASE_URL.to_string());
        config.models.insert("meta".to_string(), meta);

        let capabilities = room_capabilities(&config, &room, 42);

        assert!(capabilities.web_search);
        assert!(!capabilities.image_generation);
        assert_eq!(capabilities.endpoint, "Meta Model API Responses");
    }

    #[test]
    fn xai_responses_enable_web_search_and_image_generation_capabilities() {
        let room = RoomState::new(crate::rooms::RoomSettings {
            model_key: Some("xai".to_string()),
            ..crate::rooms::RoomSettings::default()
        });
        for (base_url, model_name) in [
            (Some(tellm_openai::XAI_BASE_URL), "grok-4.7"),
            (Some("https://api.grok.com/v1"), "future-xai-model"),
        ] {
            let mut xai = test_model(WireFormat::Responses);
            xai.model_name = model_name.to_string();
            xai.base_url = base_url.map(str::to_string);
            let config = Config {
                default_model: "xai".to_string(),
                models: BTreeMap::from([("xai".to_string(), xai)]),
                telegram: tellm_config::TelegramConfig::default(),
            };

            let capabilities = room_capabilities(&config, &room, 42);
            assert!(capabilities.web_search, "{model_name}");
            assert!(capabilities.image_generation, "{model_name}");
            assert_eq!(capabilities.endpoint, "xAI Responses");
        }
    }

    #[tokio::test]
    async fn a_replacement_worker_starts_after_the_worker_it_replaces() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = mock_handles(&telegram, &provider);
        // Stands in for a reaped worker still finishing its queued messages.
        let (old_done_tx, old_done_rx) = oneshot::channel::<()>();
        let old = tokio::spawn(std::future::pending::<()>());

        let dispatcher = spawn_chat_worker(
            42,
            handles.clone(),
            Some(text_message("/id")),
            vec![old],
            Some(old_done_rx),
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            sent_texts(&telegram).is_empty(),
            "nothing runs while the old worker may still be replying"
        );

        drop(old_done_tx);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while sent_texts(&telegram).is_empty() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "queued message never ran"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(sent_texts(&telegram), vec![chat_id_reply(42)]);

        // Shutdown aborts and joins the replaced worker too.
        tokio::time::timeout(
            Duration::from_secs(3),
            stop_chat_workers(BTreeMap::from([(42, dispatcher)]), &handles.workers),
        )
        .await
        .expect("both workers are joined");
    }

    #[tokio::test]
    async fn new_chat_releases_the_rooms_lock_before_its_reply() {
        let telegram = MockHttpServer::start_stalled();
        let provider = MockHttpServer::start(Vec::new());
        let handles = Arc::new(mock_handles(&telegram, &provider));
        let command_handles = Arc::clone(&handles);
        let command = tokio::spawn(async move {
            handle_command(
                42,
                CommandAction::ResetHistory,
                None,
                &command_handles,
                &AtomicBool::new(false),
            )
            .await
        });
        // Wait until the reply is in flight to the stalled server.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while telegram.requests().is_empty() {
            assert!(tokio::time::Instant::now() < deadline, "reply never sent");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let rooms = tokio::time::timeout(Duration::from_millis(500), handles.rooms.lock())
            .await
            .expect("other chats can use the rooms while /new waits on Telegram");
        drop(rooms);
        command.abort();
    }

    #[tokio::test]
    async fn pair_attempts_from_unknown_chats_do_not_wait_for_their_reply() {
        let telegram = MockHttpServer::start_stalled();
        let provider = MockHttpServer::start(Vec::new());
        let handles = mock_handles(&telegram, &provider);
        handles.access.lock().await.arm_room(-7, now_access_time());

        let reply = tokio::time::timeout(
            Duration::from_millis(500),
            start_pair_attempt(-7, "not-the-code", Some(9), &handles),
        )
        .await
        .expect("the poll loop moves on while Telegram stalls");

        // The attempt was counted before the poll loop moved on.
        assert!(matches!(
            check_pair_code(-7, "not-the-code", &handles).await,
            PairingAttempt::Rejected {
                attempts_remaining
            } if attempts_remaining == MAX_PAIRING_ATTEMPTS - 2
        ));
        reply.abort();
    }

    /// Runtime handles for chat 42 with a keyless compat model, where both
    /// Telegram and the provider are local mock servers.
    /// A path for saved facts that no other test uses; nothing is there yet.
    fn no_memory_file() -> Arc<Path> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = format!("tellm-runtime-test-{}-{number}", std::process::id());
        std::env::temp_dir()
            .join(dir)
            .join(memory::MEMORY_FILE)
            .into()
    }

    fn mock_handles(telegram: &MockHttpServer, provider: &MockHttpServer) -> RuntimeHandles {
        let mut model = test_model(WireFormat::Compat);
        model.model_name = "local-model".to_string();
        model.base_url = Some(format!("{}/v1", provider.base_url()));
        model.api_key_secret = None;
        let config = Config {
            default_model: "local".to_string(),
            models: BTreeMap::from([("local".to_string(), model)]),
            telegram: telegram_config(&[42], &[]),
        };
        let access = AccessControl::new(AccessConfig::from_config(&config));
        let (persistence, _writer) = persistence::spawn_with(|_change| Ok(()), |_settings| Ok(()))
            .expect("spawn persistence writer");
        let (shutdown_tx, _shutdown_rx) = mpsc::channel(1);
        RuntimeHandles {
            telegram: Telegram::with_base_urls(
                "test-token",
                telegram.base_url(),
                telegram.base_url(),
            ),
            config: Arc::new(Mutex::new(config)),
            rooms: Arc::new(Mutex::new(RoomStates::default())),
            access: Arc::new(Mutex::new(access)),
            terminal_prompts: Arc::default(),
            bot_username: None,
            bot_user_id: None,
            privacy_mode: None,
            shutdown_tx,
            persistence,
            memory_file: no_memory_file(),
            workers: Arc::new(StdMutex::new(BTreeMap::new())),
            queue_full_notices: Arc::new(StdMutex::new(BTreeSet::new())),
            menus: Arc::default(),
            dispatch: provider_dispatcher(),
            window: window_lookup(),
            secrets: RuntimeSecrets::default(),
            #[cfg(feature = "council")]
            council: Arc::default(),
            waiting_conversation: None,
            reset_epoch: Arc::new(tokio::sync::watch::channel(0).0),
            #[cfg(test)]
            worker_hooks: Arc::default(),
        }
    }

    fn telegram_mock() -> MockHttpServer {
        MockHttpServer::start(
            (0..12)
                .map(|_| {
                    MockResponse::json(
                        200,
                        serde_json::json!({ "ok": true, "result": { "message_id": 30 } }),
                    )
                })
                .collect(),
        )
    }

    fn completion(text: &str, prompt_tokens: u64, completion_tokens: u64) -> MockResponse {
        MockResponse::json(
            200,
            serde_json::json!({
                "choices": [{
                    "message": { "role": "assistant", "content": text },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens
                }
            }),
        )
    }

    fn compat_turn(question: &str, answer: &str) -> Vec<serde_json::Value> {
        vec![
            serde_json::json!({ "role": "user", "content": question }),
            serde_json::json!({ "role": "assistant", "content": answer }),
        ]
    }

    /// The request body of every message tellm sent to the chat.
    fn sent_message_bodies(telegram: &MockHttpServer) -> Vec<serde_json::Value> {
        telegram
            .requests()
            .iter()
            .filter(|request| request.path.ends_with("/sendRichMessage"))
            .map(|request| request.json_body())
            .collect()
    }

    /// The text of every message tellm sent to the chat.
    pub(super) fn sent_texts(telegram: &MockHttpServer) -> Vec<String> {
        telegram
            .requests()
            .iter()
            .filter(|request| request.path.ends_with("/sendRichMessage"))
            .map(|request| shown_text(&request.json_body()))
            .collect()
    }

    /// A `sendRichMessage` body's text as the chat shows it. Telegram adds
    /// the label of each list item.
    fn shown_text(body: &serde_json::Value) -> String {
        fn label_items(value: &mut serde_json::Value) {
            if let Some(items) = value
                .get_mut("items")
                .and_then(|items| items.as_array_mut())
            {
                for item in items {
                    item["label"] = match item["value"].as_u64() {
                        Some(number) => format!("{number}.").into(),
                        None => "-".into(),
                    };
                }
            }
            match value {
                serde_json::Value::Array(values) => values.iter_mut().for_each(label_items),
                serde_json::Value::Object(fields) => fields.values_mut().for_each(label_items),
                _ => {}
            }
        }
        let mut message = body["rich_message"].clone();
        label_items(&mut message);
        serde_json::from_value::<tellm_telegram::RichMessage>(message)
            .unwrap()
            .text
    }

    #[tokio::test]
    async fn a_button_the_model_writes_is_sent_as_text_and_kept_as_written_in_the_chat() {
        let telegram = telegram_mock();
        let written = "<tg-button type=\"callback_data\" data=\"/new\">Show sources</tg-button>";
        let provider =
            MockHttpServer::start(vec![completion(written, 10, 2), completion(written, 20, 2)]);
        let handles = mock_handles(&telegram, &provider);
        let cancelled = AtomicBool::new(false);

        handle_model_message(42, text_message("Sources?"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            handles.rooms.lock().await.get(42).unwrap().history,
            shared(compat_turn("Sources?", written))
        );
        handle_allowed_message(42, text_message("/summary"), &handles, &cancelled)
            .await
            .unwrap();

        let sent = sent_message_bodies(&telegram);
        let as_text = serde_json::json!({ "type": "paragraph", "text": written });
        assert_eq!(sent[0]["rich_message"]["blocks"][0], as_text, "an answer");
        assert_eq!(
            sent[1]["rich_message"]["blocks"][1], as_text,
            "a carried summary"
        );
    }

    #[tokio::test]
    async fn new_summary_sends_an_ordinary_turn_and_carries_the_reply_into_a_new_chat() {
        let telegram = telegram_mock();
        let provider =
            MockHttpServer::start(vec![completion("- Moving to Sofia in May.", 1_200, 80)]);
        let handles = mock_handles(&telegram, &provider);
        {
            let mut rooms = handles.rooms.lock().await;
            let room = rooms.get_or_default(42);
            room.settings.role = Some("Be brief.".to_string());
            room.append_turn(WireFormat::Compat, compat_turn("I move in May.", "Noted."));
            room.cost.record(&cost::ReplyCost::new(
                Some(tellm_core::Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    ..Default::default()
                }),
                None,
            ));
        }

        summarize(&handles, &AtomicBool::new(false)).await;

        // Same system prompt and history as an ordinary turn; only the user
        // message is the summary instruction.
        let body = provider.requests()[0].json_body();
        assert_eq!(body["model"], "local-model");
        assert_eq!(
            body["messages"],
            serde_json::json!([
                { "role": "system", "content": "Be brief." },
                { "role": "user", "content": "I move in May." },
                { "role": "assistant", "content": "Noted." },
                { "role": "user", "content": summary::SUMMARY_REQUEST }
            ])
        );

        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert!(room.history.is_empty());
        assert_eq!(room.summary.as_deref(), Some("- Moving to Sofia in May."));
        assert_eq!(room.cost, cost::ChatCost::default());
        drop(rooms);

        let sent = sent_texts(&telegram);
        assert_eq!(
            sent,
            vec![
                "Summary carried into a new chat:\n\n- Moving to Sofia in May.\n\n\
                 Tokens 1.2k in · 80 out · no price set"
                    .to_string()
            ]
        );
    }

    #[tokio::test]
    async fn a_failed_summary_keeps_the_conversation() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![MockResponse::json(
            500,
            serde_json::json!({ "error": { "message": "boom" } }),
        )]);
        let handles = mock_handles(&telegram, &provider);
        let turn = compat_turn("I move in May.", "Noted.");
        handles
            .rooms
            .lock()
            .await
            .get_or_default(42)
            .append_turn(WireFormat::Compat, turn.clone());

        summarize(&handles, &AtomicBool::new(false)).await;

        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert_eq!(room.history, shared(turn));
        assert_eq!(room.summary, None);
        drop(rooms);
        let sent = sent_texts(&telegram);
        assert_eq!(sent.len(), 1, "{sent:?}");
        assert!(sent[0].contains("continues unchanged"), "{sent:?}");
        assert!(sent[0].contains("boom"), "{sent:?}");
    }

    #[tokio::test]
    async fn new_summary_has_nothing_to_do_without_a_conversation_or_in_message_mode() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let handles = mock_handles(&telegram, &provider);

        summarize(&handles, &AtomicBool::new(false)).await;
        {
            let mut rooms = handles.rooms.lock().await;
            let room = rooms.get_or_default(42);
            room.settings.mode = ChatMode::Message;
            room.append_turn(WireFormat::Compat, compat_turn("One-off?", "Yes."));
        }
        summarize(&handles, &AtomicBool::new(false)).await;

        assert!(provider.requests().is_empty());
        assert_eq!(
            sent_texts(&telegram),
            vec![
                summary::NOTHING_TO_SUMMARIZE.to_string(),
                summary::NOTHING_TO_SUMMARIZE_IN_MESSAGE_MODE.to_string()
            ]
        );
    }

    fn text_message(text: &str) -> IncomingMessage {
        IncomingMessage {
            message_id: 1,
            chat: tellm_telegram::Chat {
                id: 42,
                title: None,
            },
            date: 1000,
            text: Some(text.to_string()),
            ..IncomingMessage::default()
        }
    }

    #[tokio::test]
    async fn a_reset_during_a_summary_sends_no_retry_and_counts_no_failure() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let mut handles = mock_handles(&telegram, &provider);
        {
            let mut rooms = handles.rooms.lock().await;
            let room = rooms.get_or_default(42);
            room.append_turn(WireFormat::Compat, compat_turn("older", "one"));
            room.append_turn(WireFormat::Compat, compat_turn("recent", "two"));
        }
        let sent = SentRequests::default();
        let log = sent.clone();
        let rooms = handles.rooms.clone();
        // The first request is over the context window, and the terminal
        // resets the room while it is out.
        handles.dispatch = Arc::new(move |model, request, _| {
            log.lock().unwrap().push((model.model_name, request));
            let rooms = rooms.clone();
            Box::pin(async move {
                rooms.lock().await.reset_all_history();
                Err(too_long())
            })
        });

        let carried = summarize(&handles, &AtomicBool::new(false)).await;

        assert_eq!(carried, SummaryEnd::Failed);
        assert_eq!(sent.lock().unwrap().len(), 1);
        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert!(room.summary.is_none());
        assert!(sent_texts(&telegram).is_empty());
    }

    /// The error of a request over the model's context window.
    fn too_long() -> model_turn::TurnError {
        model_turn::TurnError {
            context_window: true,
            refused: true,
            ..model_turn::TurnError::from("too long".to_string())
        }
    }

    /// Runs `/summary` in chat 42.
    async fn summarize(handles: &RuntimeHandles, cancelled: &AtomicBool) -> SummaryEnd {
        summarize_into_new_chat(42, SummaryScope::OLDER_PART, handles, cancelled)
            .await
            .unwrap()
    }

    /// Handles whose model gives `answers` in order, and what it was sent.
    pub(super) fn scripted_handles(
        telegram: &MockHttpServer,
        answers: Vec<Result<ChatResponse, model_turn::TurnError>>,
    ) -> (RuntimeHandles, SentRequests) {
        let provider = MockHttpServer::start(Vec::new());
        let mut handles = mock_handles(telegram, &provider);
        let sent = SentRequests::default();
        let (log, answers) = (sent.clone(), StdMutex::new(answers.into_iter()));
        handles.dispatch = Arc::new(move |model, request, _| {
            log.lock().unwrap().push((model.model_name, request));
            let answer = answers.lock().unwrap().next().expect("a scripted answer");
            Box::pin(async { answer })
        });
        (handles, sent)
    }

    pub(super) fn model_answer(
        text: &str,
        input_tokens: u64,
        output_tokens: u64,
    ) -> Result<ChatResponse, model_turn::TurnError> {
        let item = serde_json::json!({ "role": "assistant", "content": text });
        Ok(main_reply(text, item, input_tokens, output_tokens, &[]))
    }

    /// Fills chat 42 with exchanges q1/a1, q2/a2 and so on that left it at
    /// these sizes in tokens.
    async fn fill_chat(handles: &RuntimeHandles, sizes: &[u64]) {
        let mut rooms = handles.rooms.lock().await;
        let room = rooms.get_or_default(42);
        for (size, turn) in sizes.iter().zip(1..) {
            room.append_turn(
                WireFormat::Compat,
                compat_turn(&format!("q{turn}"), &format!("a{turn}")),
            );
            let usage = tellm_core::Usage {
                input_tokens: *size,
                ..Default::default()
            };
            room.record_context(WireFormat::Compat, Some(&usage));
        }
    }

    /// The questions among a request's history.
    fn questions(history: &[Arc<serde_json::Value>]) -> Vec<&str> {
        let users = history.iter().filter(|item| item["role"] == "user");
        users
            .map(|item| item["content"].as_str().unwrap())
            .collect()
    }

    #[tokio::test]
    async fn a_summary_covers_the_older_part_and_the_newest_quarter_goes_on_word_for_word() {
        let telegram = telegram_mock();
        let (handles, sent) = scripted_handles(
            &telegram,
            vec![
                model_answer("- Notes.", 60_200, 300),
                model_answer("Fine.", 21_000, 10),
            ],
        );
        let sizes = [
            10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000,
        ];
        fill_chat(&handles, &sizes).await;
        let cancelled = AtomicBool::new(false);

        for text in ["/summary", "And now?"] {
            handle_allowed_message(42, text_message(text), &handles, &cancelled)
                .await
                .unwrap();
        }

        let sent = sent.lock().unwrap().clone();
        assert_eq!(sent.len(), 2);
        let history = |request: &(String, ChatRequest)| {
            let questions = questions(&request.1.history);
            (questions.join(" "), request.1.history.len())
        };
        assert_eq!(history(&sent[0]), ("q1 q2 q3 q4 q5 q6".to_string(), 12));
        assert_eq!(sent[0].1.system, None);
        assert_eq!(history(&sent[1]), ("q7 q8".to_string(), 4));
        assert_eq!(
            sent[1].1.system.as_deref(),
            Some("Summary of the earlier part of this conversation:\n- Notes.")
        );
        assert_eq!(
            sent_texts(&telegram)[0],
            "Summary carried into a new chat, which keeps the latest 2 exchanges word for \
             word:\n\n- Notes.\n\nTokens 60.2k in · 300 out · no price set"
        );
        let rooms = handles.rooms.lock().await;
        assert_eq!(rooms.get(42).unwrap().context_tokens, Some(21_010));
    }

    /// A chat at its model's limit whose newest exchange is too large to be
    /// kept, so that one request can't summarize it.
    async fn fill_chat_to_its_limit(handles: &RuntimeHandles) {
        fill_chat(handles, &[300_000, 600_000, 1_000_000]).await;
        let mut rooms = handles.rooms.lock().await;
        rooms.get_or_default(42).at_limit = true;
    }

    #[tokio::test]
    async fn a_chat_too_large_for_one_request_is_summarized_in_two() {
        let telegram = telegram_mock();
        let (handles, sent) = scripted_handles(
            &telegram,
            vec![
                model_answer("- First.", 600_000, 1_000),
                model_answer("- All.", 401_000, 2_000),
            ],
        );
        fill_chat_to_its_limit(&handles).await;

        summarize(&handles, &AtomicBool::new(false)).await;

        let sent = sent.lock().unwrap().clone();
        assert_eq!(sent.len(), 2);
        assert_eq!(questions(&sent[0].1.history), ["q1", "q2"]);
        assert_eq!(questions(&sent[1].1.history), ["q3"]);
        assert_eq!(
            sent[1].1.system.as_deref(),
            Some("Summary of the earlier part of this conversation:\n- First.")
        );
        assert_eq!(
            sent_texts(&telegram),
            ["Summary carried into a new chat:\n\n- All.\n\n\
              Tokens 1M in · 3k out · no price set"],
            "one message, with what both requests used"
        );
        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert_eq!(room.summary.as_deref(), Some("- All."));
        assert!(room.history.is_empty());
        assert_eq!(room.cost, cost::ChatCost::default());
    }

    #[tokio::test]
    async fn a_model_whose_window_is_known_is_never_sent_a_summary_without_room_for_it() {
        let telegram = telegram_mock();
        let answers = vec![
            model_answer("- First.", 600_000, 1_000),
            model_answer("- All.", 401_000, 2_000),
        ];
        let (handles, sent) = scripted_handles(&telegram, answers);
        {
            let mut config = handles.config.lock().await;
            let model = config.models.get_mut("local").unwrap();
            model.model_name = "gemini-4-neon".to_string();
        }
        // No message was refused yet, but all of it leaves 48,576 tokens.
        fill_chat(&handles, &[300_000, 600_000, 1_000_000]).await;

        let carried = summarize(&handles, &AtomicBool::new(false)).await;

        assert_eq!(carried, SummaryEnd::MadeRoom { requests_left: 0 });
        let sent = sent.lock().unwrap().clone();
        let histories = sent.iter().map(|(_, request)| questions(&request.history));
        assert_eq!(
            histories.collect::<Vec<_>>(),
            [vec!["q1", "q2"], vec!["q3"]]
        );
    }

    #[tokio::test]
    async fn a_failed_second_part_keeps_the_first_and_does_not_send_it_again() {
        let telegram = telegram_mock();
        let boom = model_turn::TurnError::from("api error 500: boom".to_string());
        let (handles, sent) = scripted_handles(
            &telegram,
            vec![
                model_answer("- First.", 600_000, 1_000),
                Err(boom),
                model_answer("- All.", 401_000, 2_000),
            ],
        );
        fill_chat_to_its_limit(&handles).await;
        let cancelled = AtomicBool::new(false);

        let carried = summarize(&handles, &cancelled).await;

        assert_eq!(carried, SummaryEnd::Failed);
        {
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!(room.summary.as_deref(), Some("- First."));
            assert_eq!(questions(&room.history), ["q3"]);
            assert_ne!(room.cost, cost::ChatCost::default(), "still the same chat");
        }
        let texts = sent_texts(&telegram);
        assert_eq!(texts.len(), 1);
        let explained =
            summary::partly_done_reply("- First.", Stopped::Failed("api error 500: boom"));
        assert_eq!(
            texts[0],
            format!("{explained}\n\nTokens 600k in · 1k out · no price set")
        );

        let finished = SummaryEnd::MadeRoom { requests_left: 1 };
        assert_eq!(summarize(&handles, &cancelled).await, finished);
        let sent = sent.lock().unwrap().clone();
        assert_eq!(sent.len(), 3);
        assert_eq!(questions(&sent[2].1.history), ["q3"]);
        let rooms = handles.rooms.lock().await;
        assert_eq!(rooms.get(42).unwrap().summary.as_deref(), Some("- All."));
    }

    #[tokio::test]
    async fn a_summary_over_the_context_window_goes_on_in_halves_and_leaves_nothing_out() {
        let telegram = telegram_mock();
        let (handles, sent) = scripted_handles(
            &telegram,
            vec![
                Err(too_long()),
                model_answer("- First.", 20_000, 100),
                model_answer("- All.", 20_100, 100),
            ],
        );
        fill_chat(&handles, &[10_000, 20_000, 30_000, 40_000, 50_000]).await;

        summarize(&handles, &AtomicBool::new(false)).await;

        let sent = sent.lock().unwrap().clone();
        let histories = sent.iter().map(|(_, request)| questions(&request.history));
        assert_eq!(
            histories.collect::<Vec<_>>(),
            [
                vec!["q1", "q2", "q3", "q4"],
                vec!["q1", "q2"],
                vec!["q3", "q4"]
            ]
        );
        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert_eq!(room.summary.as_deref(), Some("- All."));
        assert_eq!(questions(&room.history), ["q5"]);
    }

    #[tokio::test]
    async fn a_summary_that_goes_on_leaves_the_same_exchanges_word_for_word() {
        let telegram = telegram_mock();
        let answers = vec![
            Err(too_long()),
            model_answer("- First.", 20_000, 100),
            Err(model_turn::TurnError::from("boom".to_string())),
            model_answer("- All.", 30_000, 100),
        ];
        let (handles, sent) = scripted_handles(&telegram, answers);
        fill_chat(&handles, &[10_000, 20_000, 30_000, 40_000, 50_000]).await;
        let cancelled = AtomicBool::new(false);

        assert_eq!(summarize(&handles, &cancelled).await, SummaryEnd::Failed);
        let finished = SummaryEnd::MadeRoom { requests_left: 1 };
        assert_eq!(summarize(&handles, &cancelled).await, finished);

        let sent = sent.lock().unwrap().clone();
        let histories = sent
            .iter()
            .map(|(_, request)| questions(&request.history).join(" "));
        assert_eq!(
            histories.collect::<Vec<_>>(),
            ["q1 q2 q3 q4", "q1 q2", "q3 q4", "q3 q4"]
        );
        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert_eq!(room.summary.as_deref(), Some("- All."));
        assert_eq!(questions(&room.history), ["q5"]);
    }

    #[tokio::test]
    async fn an_offer_names_the_exchanges_that_pressing_it_keeps() {
        let telegram = telegram_mock();
        let answers = vec![
            model_answer("Fine.", 149_000, 1_000),
            model_answer("- Notes.", 120_000, 100),
        ];
        let (handles, _) = scripted_handles(&telegram, answers);
        let sizes = [20_000, 40_000, 60_000, 80_000, 100_000, 120_000, 140_000];
        fill_chat(&handles, &sizes).await;

        for message in [text_message("q8"), offer_press("/summary")] {
            handle_allowed_message(42, message, &handles, &AtomicBool::new(false))
                .await
                .unwrap();
        }

        let offer = &request_bodies(&telegram, "sendMessage")[0]["text"];
        let names_them = offer
            .as_str()
            .unwrap()
            .contains("your latest 2 exchanges would stay word for word");
        assert!(names_them, "{offer}");
        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert_eq!(room.turn_count(), 2);
        assert_eq!(room.summary.as_deref(), Some("- Notes."));
    }

    /// Runs a summary that uses up both its requests before it is done, and
    /// checks that the chat says so.
    async fn run_out_of_requests(handles: &RuntimeHandles, telegram: &MockHttpServer, notes: &str) {
        let carried = summarize(handles, &AtomicBool::new(false)).await;
        assert_eq!(carried, SummaryEnd::MadeRoom { requests_left: 0 });
        let texts = sent_texts(telegram);
        let unfinished = summary::partly_done_reply(notes, Stopped::OutOfRequests);
        assert!(texts[0].starts_with(&unfinished), "{texts:?}");
        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert_eq!(room.summary.as_deref(), Some(notes));
        assert_ne!(room.cost, cost::ChatCost::default(), "still the same chat");
    }

    #[tokio::test]
    async fn a_summary_that_two_requests_dont_finish_says_so() {
        let telegram = telegram_mock();
        let answers = vec![
            Err(too_long()),
            model_answer("- First.", 40_000, 1_000),
            Err(too_long()),
            model_answer("- Second.", 10_000, 1_000),
        ];
        let (handles, sent) = scripted_handles(&telegram, answers);
        let sizes = [10_000, 20_000, 30_000, 40_000, 50_000, 60_000];
        fill_chat(&handles, &sizes).await;
        handles
            .rooms
            .lock()
            .await
            .get_mut(42)
            .unwrap()
            .summary_offer = SummaryOffer::Open {
            chat_id: 42,
            message_id: 30,
        };

        run_out_of_requests(&handles, &telegram, "- Second.").await;
        let removed = request_bodies(&telegram, "editMessageReplyMarkup");
        assert_eq!(removed[0]["message_id"], 30);
        process(&handles, offer_press("/new"), None, &mut VecDeque::new()).await;
        let presses = request_bodies(&telegram, "answerCallbackQuery");
        assert_eq!(presses[0]["text"], "This button no longer works.");

        let sent = sent.lock().unwrap().clone();
        let histories = sent
            .iter()
            .map(|(_, request)| questions(&request.history).join(" "));
        assert_eq!(
            histories.collect::<Vec<_>>(),
            ["q1 q2 q3 q4 q5", "q1 q2", "q3 q4 q5", "q3"],
            "what the provider turned down cost nothing and doesn't count"
        );
        let rooms = handles.rooms.lock().await;
        let left = questions(&rooms.get(42).unwrap().history).join(" ");
        assert_eq!(left, "q4 q5 q6");
    }

    #[tokio::test]
    async fn a_refused_research_call_uses_one_of_the_summarys_two_requests() {
        let telegram = telegram_mock();
        let reply = |text: &str, round: u64, calls: &[&str]| {
            main_reply(
                text,
                serde_json::json!({ "round": round }),
                600_000,
                10,
                calls,
            )
        };
        let answers = vec![reply("", 0, &["prices"]), reply("- First.", 1, &[])];
        let (handles, sent) = research_handles(&telegram, answers).await;
        fill_chat_to_its_limit(&handles).await;
        handles.rooms.lock().await.get_or_default(42).wire_format = Some(WireFormat::Responses);

        run_out_of_requests(&handles, &telegram, "- First.").await;

        let sent = sent.lock().unwrap().clone();
        let results = sent
            .iter()
            .map(|(_, request)| request.research_results.len());
        assert_eq!(results.collect::<Vec<_>>(), [0, 1], "no third request");
        let rooms = handles.rooms.lock().await;
        assert_eq!(questions(&rooms.get(42).unwrap().history), ["q3"]);
    }

    #[tokio::test]
    async fn a_summary_stops_at_a_single_exchange_and_never_repeats_another_failure() {
        let failed = |message: &str| Err(model_turn::TurnError::from(message.to_string()));
        let mut cut_off = model_answer("partial", 1_000, 10).unwrap();
        cut_off.incomplete = true;
        let used = |text: String, out| format!("{text}\n\nTokens 1k in · {out} out · no price set");
        let empty = summary::failed_reply(summary::EMPTY_SUMMARY_ERROR);
        for (answers, requests, expected) in [
            (
                vec![Err(too_long()), Err(too_long()), Err(too_long())],
                3,
                summary::failed_reply("too long"),
            ),
            (vec![failed("boom")], 1, summary::failed_reply("boom")),
            (vec![model_answer(" \n", 1_000, 0)], 1, used(empty, 0)),
            (vec![Ok(cut_off)], 1, used(summary::incomplete_reply(), 10)),
        ] {
            let telegram = telegram_mock();
            let (handles, sent) = scripted_handles(&telegram, answers);
            fill_chat(&handles, &[10_000, 20_000, 30_000, 40_000, 50_000]).await;
            let before = handles.rooms.lock().await.get(42).unwrap().history.clone();

            let carried = summarize(&handles, &AtomicBool::new(false)).await;

            assert_eq!(carried, SummaryEnd::Failed);
            assert_eq!(sent.lock().unwrap().len(), requests, "{expected}");
            assert_eq!(sent_texts(&telegram), [expected]);
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!(room.history, before);
            assert_eq!(room.summary, None);
        }
    }

    /// Fills chat 42 like [`fill_chat`]. Question n is message 100 + n.
    async fn fill_chat_with_questions(handles: &RuntimeHandles, sizes: &[u64]) {
        fill_chat(handles, sizes).await;
        let mut rooms = handles.rooms.lock().await;
        let room = rooms.get_or_default(42);
        for turn in 1..=sizes.len() {
            room.name_turn(
                turn - 1,
                Asked {
                    message_id: 100 + turn as i64,
                    name: format!("“q{turn}”"),
                },
            );
        }
    }

    /// The messages tellm sent as a reply: to which one, and their text.
    fn sent_replies(telegram: &MockHttpServer) -> Vec<(i64, String)> {
        let bodies = sent_message_bodies(telegram);
        let replies = bodies.iter().filter_map(|body| {
            let to = body["reply_parameters"]["message_id"].as_i64()?;
            Some((to, shown_text(body)))
        });
        replies.collect()
    }

    #[tokio::test]
    async fn only_the_exchange_a_summary_has_no_room_for_is_left_out() {
        let sent_and_left = |window, answers, sizes: &'static [u64]| async move {
            let telegram = telegram_mock();
            let (mut handles, sent) = scripted_handles(&telegram, answers);
            handles.window = Arc::new(move |_, _| Box::pin(async move { Ok(window) }));
            fill_chat_with_questions(&handles, sizes).await;
            let done = summarize(&handles, &AtomicBool::new(false)).await;
            let sent = sent.lock().unwrap().clone();
            let parts = sent
                .iter()
                .map(|(_, request)| questions(&request.history).join(" "));
            let mut rooms = handles.rooms.lock().await;
            let room = rooms.get_or_default(42);
            assert!(matches!(done, SummaryEnd::MadeRoom { .. }));
            (
                parts.collect::<Vec<_>>(),
                room.summary.clone(),
                questions(&room.history).join(" "),
                sent_replies(&telegram),
                sent_texts(&telegram).len(),
            )
        };
        let left_out = |turn: i64| {
            let notice = summary::left_out_notice(&format!("“q{turn}”"));
            vec![(100 + turn, notice)]
        };
        let notes = |text: &str| Some(text.to_string());
        let answer = |text| model_answer(text, 10_000, 100);

        // The window is known, so nothing is sent in vain.
        let known = Some(Window::shared(1_000_000));
        let answers = vec![answer("- First.")];
        assert_eq!(
            sent_and_left(known, answers, &[5_000, 990_000, 994_000, 996_000]).await,
            (
                vec!["q1".to_string()],
                notes("- First."),
                "q3 q4".to_string(),
                left_out(2),
                2
            )
        );
        let answers = vec![answer("- Notes.")];
        assert_eq!(
            sent_and_left(known, answers, &[985_000, 990_000, 993_000, 999_000]).await,
            (Vec::new(), None, "q2 q3 q4".to_string(), left_out(1), 1),
            "nothing else was to be summarized, so no request was needed"
        );

        // The provider says so, at no cost.
        let too_long = || Err(too_long());
        let answers = vec![too_long(), too_long(), too_long(), answer("- Notes.")];
        assert_eq!(
            sent_and_left(None, answers, &[700_000, 720_000, 740_000, 990_000]).await,
            (
                ["q1 q2 q3 q4", "q1 q2", "q1", "q2 q3 q4"]
                    .map(str::to_string)
                    .to_vec(),
                notes("- Notes."),
                String::new(),
                left_out(1),
                2
            )
        );

        // Two have no room in the window that Ollama loaded the model with, so
        // the summary ends before them and leaves neither out.
        let answers = vec![answer("- First.")];
        assert_eq!(
            sent_and_left(
                Some(Window::cutting(4_096)),
                answers,
                &[1_000, 9_000, 14_500]
            )
            .await,
            (
                vec!["q1".to_string()],
                notes("- First."),
                "q2 q3".to_string(),
                Vec::new(),
                1
            )
        );
    }

    #[tokio::test]
    async fn a_turn_remembers_which_message_it_answers() {
        let telegram = telegram_mock();
        let (handles, _) = scripted_handles(&telegram, vec![model_answer("Yes.", 10, 5)]);
        let mut question = text_message("Is it raining?");
        question.message_id = 77;

        handle_allowed_message(42, question, &handles, &AtomicBool::new(false))
            .await
            .unwrap();

        let rooms = handles.rooms.lock().await;
        assert_eq!(
            rooms.get(42).unwrap().oldest_question(),
            Some(Asked {
                message_id: 77,
                name: "“Is it raining?”".to_string()
            })
        );
    }

    #[tokio::test]
    async fn an_exchange_without_room_stays_unless_the_rest_is_summarized() {
        let boom = || Err(model_turn::TurnError::from("boom".to_string()));
        for (window, sizes, answers, expected) in [
            // The notes on what comes after it failed.
            (
                None,
                &[700_000, 720_000, 740_000, 990_000][..],
                vec![Err(too_long()), Err(too_long()), Err(too_long()), boom()],
                summary::failed_reply("boom"),
            ),
            // Without it nothing would be left of the chat.
            (
                Some(Window::shared(1_000_000)),
                &[990_000][..],
                Vec::new(),
                summary::no_room_reply(),
            ),
            // The next one has no room either, since Ollama loaded the model
            // with a smaller window than before.
            (
                Some(Window::cutting(4_096)),
                &[8_000, 13_500][..],
                Vec::new(),
                summary::no_room_reply(),
            ),
            // Even when the next exchange belongs to the newest quarter,
            // omitting the first would still leave an unusable chat.
            (
                Some(Window::cutting(4_096)),
                &[16_000, 21_000][..],
                Vec::new(),
                summary::no_room_reply(),
            ),
        ] {
            let telegram = telegram_mock();
            let (mut handles, _) = scripted_handles(&telegram, answers);
            handles.window = Arc::new(move |_, _| Box::pin(async move { Ok(window) }));
            fill_chat_with_questions(&handles, sizes).await;
            let before = handles.rooms.lock().await.get(42).unwrap().history.clone();

            let done = summarize(&handles, &AtomicBool::new(false)).await;

            assert_eq!(done, SummaryEnd::Failed);
            assert_eq!(sent_texts(&telegram), [expected]);
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!((&room.history, &room.summary), (&before, &None));
        }
    }

    #[tokio::test]
    async fn a_server_error_is_no_free_refusal_whatever_code_it_carries() {
        // By size, the first chat's q1 could be left out and the second one
        // sent again in halves.
        for sizes in [&[8_000, 8_100][..], &[100, 200, 300, 400]] {
            let telegram = telegram_mock();
            let error = serde_json::json!({
                "error": { "code": "context_length_exceeded", "message": "too long" }
            });
            let provider = MockHttpServer::start(vec![MockResponse::json(500, error)]);
            let mut handles = mock_handles(&telegram, &provider);
            handles.dispatch = dummy_key_provider_dispatcher();
            let mut model = test_model(WireFormat::Responses);
            model.base_url = Some(provider.base_url().to_string());
            {
                let mut config = handles.config.lock().await;
                config.models.insert("local".to_string(), model);
            }
            fill_chat_with_questions(&handles, sizes).await;
            let before = {
                let mut rooms = handles.rooms.lock().await;
                let room = rooms.get_or_default(42);
                room.wire_format = Some(WireFormat::Responses);
                room.history.clone()
            };

            let done = summarize(&handles, &AtomicBool::new(false)).await;

            assert_eq!(done, SummaryEnd::Failed);
            assert_eq!(provider.requests().len(), 1, "{sizes:?}");
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!((&room.history, &room.summary), (&before, &None));
        }
    }

    #[tokio::test]
    async fn a_left_out_exchange_is_named_even_where_no_reply_is_allowed() {
        let telegram = MockHttpServer::start_with(|request| {
            let is_reply = String::from_utf8_lossy(&request.body).contains("reply_parameters");
            let (status, answer) = match is_reply {
                true => (
                    400,
                    serde_json::json!({
                        "ok": false,
                        "error_code": 400,
                        "description": "Bad Request: message to be replied not found"
                    }),
                ),
                false => (200, serde_json::json!({ "ok": true, "result": {} })),
            };
            MockResponse::json(status, answer)
        });
        let (mut handles, _) = scripted_handles(&telegram, Vec::new());
        handles.window = Arc::new(|_, _| Box::pin(async { Ok(Some(Window::shared(1_000_000))) }));
        fill_chat_with_questions(&handles, &[985_000, 990_000]).await;

        let done = summarize(&handles, &AtomicBool::new(false)).await;

        assert_eq!(done, SummaryEnd::MadeRoom { requests_left: 2 });
        let notice = summary::left_out_notice("“q1”");
        assert_eq!(sent_texts(&telegram), [notice.clone(), notice]);
        let last = sent_message_bodies(&telegram).pop().unwrap();
        assert!(last.get("reply_parameters").is_none(), "{last}");
    }

    #[tokio::test]
    async fn a_terminal_reset_prevents_an_anthropic_continuation() {
        // Mock stop reasons checked 2026-12-26 against
        // platform.claude.com/docs/en/build-with-claude/handling-stop-reasons.
        for summary in [false, true] {
            let telegram = telegram_mock();
            let (resume, wait) = std::sync::mpsc::channel();
            let provider = MockHttpServer::start_with(move |_| {
                wait.recv_timeout(Duration::from_secs(3))
                    .expect("terminal reset");
                MockResponse::json(
                    200,
                    serde_json::json!({
                        "content": [{"type":"text","text":"Beginning"}],
                        "stop_reason":"pause_turn"
                    }),
                )
            });
            let mut handles = mock_handles(&telegram, &provider);
            handles.dispatch = dummy_key_provider_dispatcher();
            let mut model = test_model(WireFormat::Anthropic);
            model.base_url = Some(provider.base_url().to_string());
            handles
                .config
                .lock()
                .await
                .models
                .insert("local".to_string(), model);
            {
                let mut rooms = handles.rooms.lock().await;
                let room = rooms.get_or_default(42);
                room.settings.web_search = true;
                room.append_turn(
                    WireFormat::Anthropic,
                    compat_turn("Old question", "Old answer"),
                );
            }
            let work = async {
                let cancelled = AtomicBool::new(false);
                if summary {
                    assert_eq!(summarize(&handles, &cancelled).await, SummaryEnd::Failed);
                } else {
                    let result =
                        handle_model_message(42, text_message("Next"), &handles, &cancelled)
                            .await
                            .unwrap();
                    assert!(matches!(result, MessageOutcome::Superseded));
                }
            };
            let reset = async {
                timeout(Duration::from_secs(3), async {
                    while provider.requests().is_empty() {
                        sleep(Duration::from_millis(5)).await;
                    }
                })
                .await
                .expect("first request reached the provider");
                handles.reset_all_histories().await;
                resume.send(()).unwrap();
            };
            tokio::join!(work, reset);
            assert_eq!(provider.requests().len(), 1);
            assert!(sent_texts(&telegram).is_empty());
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!(room.turn_count(), 0);
            assert_eq!(room.cost, cost::ChatCost::default());
        }
    }

    #[tokio::test]
    async fn a_summary_that_filled_the_window_is_paid_for_and_not_sent_again() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![MockResponse::json(
            200,
            serde_json::json!({
                "content": [{ "type": "thinking", "thinking": "", "signature": "sig-1" }],
                "stop_reason": "model_context_window_exceeded",
                "usage": { "input_tokens": 8_000, "output_tokens": 500 }
            }),
        )]);
        let mut handles = mock_handles(&telegram, &provider);
        handles.dispatch = dummy_key_provider_dispatcher();
        {
            let mut model = test_model(WireFormat::Anthropic);
            model.base_url = Some(provider.base_url().to_string());
            let mut config = handles.config.lock().await;
            config.models.insert("local".to_string(), model);
            let mut rooms = handles.rooms.lock().await;
            let room = rooms.get_or_default(42);
            for turn in 1..=4 {
                room.append_turn(
                    WireFormat::Anthropic,
                    compat_turn(&format!("q{turn}"), &format!("a{turn}")),
                );
            }
        }

        let carried = summarize(&handles, &AtomicBool::new(false)).await;

        assert_eq!(carried, SummaryEnd::Failed);
        assert_eq!(provider.requests().len(), 1, "the model ran, so it cost");
        let texts = sent_texts(&telegram);
        assert_eq!(texts.len(), 1);
        assert!(
            texts[0].contains("continues unchanged")
                && texts[0].ends_with("Tokens 8k in · 500 out · no price set"),
            "{texts:?}"
        );
        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert_eq!(room.turn_count(), 4);
        assert!(room.at_limit, "the next summary leaves room for the notes");
        assert_eq!(room.cost.output_tokens, 500);
    }

    #[tokio::test]
    async fn a_summary_counts_every_answered_request_of_a_part_that_failed() {
        let calls = |calls: &[&str]| {
            let item = serde_json::json!({ "round": 1 });
            Ok(main_reply("", item, 1_000, 20, calls))
        };
        let refused_later = vec![calls(&["prices"]), Err(too_long())];
        let mut unreported = main_reply("", serde_json::json!({}), 0, 0, &["prices"]);
        unreported.usage = None;
        let cut_off = || {
            let mut answer = model_answer("Half", 1_000, 20).unwrap();
            answer.incomplete = true;
            answer
        };
        for (answers, line) in [
            (refused_later, "Tokens 1k in · 20 out · no price set"),
            (
                vec![calls(&["prices"]), Ok(cut_off())],
                "Tokens 2k in · 40 out · no price set",
            ),
            (
                vec![Ok(unreported), Ok(cut_off())],
                "Tokens ≥ 1k in · ≥ 20 out · no price set",
            ),
        ] {
            let telegram = telegram_mock();
            let requests = answers.len();
            let (handles, sent) = scripted_handles(&telegram, answers);
            fill_chat(&handles, &[1_000, 2_000, 3_000, 4_000]).await;

            let carried = summarize(&handles, &AtomicBool::new(false)).await;

            assert_eq!(carried, SummaryEnd::Failed);
            assert_eq!(sent.lock().unwrap().len(), requests, "nothing goes again");
            let texts = sent_texts(&telegram);
            assert!(texts[0].ends_with(line), "{line}: {texts:?}");
            let rooms = handles.rooms.lock().await;
            assert_eq!(rooms.get(42).unwrap().turn_count(), 4, "{line}");
        }
    }

    #[tokio::test]
    async fn a_chat_that_refused_a_message_leaves_room_for_the_notes() {
        let telegram = telegram_mock();
        let answers = vec![
            Err(too_long()),
            model_answer("- First.", 60_000, 10),
            model_answer("- All.", 40_000, 10),
        ];
        let (handles, sent) = scripted_handles(&telegram, answers);
        fill_chat(&handles, &[30_000, 60_000, 100_000]).await;

        for text in ["And now?", "/summary"] {
            handle_allowed_message(42, text_message(text), &handles, &AtomicBool::new(false))
                .await
                .unwrap();
        }

        let sent = sent.lock().unwrap().clone();
        let histories = sent
            .iter()
            .map(|(_, request)| questions(&request.history).join(" "));
        assert_eq!(histories.collect::<Vec<_>>(), ["q1 q2 q3", "q1 q2", "q3"]);
    }

    /// A press of one of the buttons under the offer to summarize.
    fn offer_press(command: &str) -> IncomingMessage {
        offer_press_on(30, command)
    }

    fn offer_press_on(message_id: i64, command: &str) -> IncomingMessage {
        let mut press = text_message(command);
        press.message_id = message_id;
        press.button_press = Some(format!("query-{message_id}-{command}"));
        press
    }

    /// Telegram mock that assigns sequential `message_id`s starting at
    /// `first_offer_id` to `sendMessage` requests and succeeds on every
    /// other Telegram method.
    fn telegram_mock_with_offer_ids(first_offer_id: i64) -> MockHttpServer {
        let next_id = std::sync::atomic::AtomicI64::new(first_offer_id);
        MockHttpServer::start_with(move |request| {
            if request.path.ends_with("/sendMessage") {
                let id = next_id.fetch_add(1, Ordering::AcqRel);
                MockResponse::json(
                    200,
                    serde_json::json!({ "ok": true, "result": { "message_id": id } }),
                )
            } else {
                MockResponse::json(
                    200,
                    serde_json::json!({ "ok": true, "result": { "message_id": 1 } }),
                )
            }
        })
    }

    #[tokio::test]
    async fn an_earlier_offers_buttons_cannot_affect_a_newer_conversations_offer() {
        for stale_button in ["/new", "/summary", "/summary later"] {
            let telegram = telegram_mock_with_offer_ids(30);
            let provider = MockHttpServer::start(vec![
                completion("Reply A.", 148_000, 2_000),
                completion("Reply B.", 148_000, 2_000),
                completion("- Notes B.", 151_000, 200),
            ]);
            let handles = mock_handles(&telegram, &provider);
            let cancelled = AtomicBool::new(false);

            // Conversation A hits 150k tokens -> offer A (message ID 30).
            handle_model_message(42, text_message("First chat"), &handles, &cancelled)
                .await
                .unwrap();
            // Start conversation B without answering offer A.
            handle_allowed_message(42, text_message("/new"), &handles, &cancelled)
                .await
                .unwrap();
            // Conversation B hits 150k tokens -> offer B (message ID 31).
            handle_model_message(42, text_message("Second chat"), &handles, &cancelled)
                .await
                .unwrap();

            assert_eq!(
                provider.requests().len(),
                2,
                "exactly two ordinary provider calls ({stale_button})"
            );
            assert_eq!(request_bodies(&telegram, "sendMessage").len(), 2);

            let snapshot = {
                let rooms = handles.rooms.lock().await;
                let room = rooms.get(42).unwrap();
                (
                    room.history.clone(),
                    room.cost,
                    room.generation(),
                    room.summary.clone(),
                    room.summary_offer,
                )
            };

            // Press a button from old offer A (30) while offer B (31) is open.
            handle_allowed_message(42, offer_press_on(30, stale_button), &handles, &cancelled)
                .await
                .unwrap();

            let answers = request_bodies(&telegram, "answerCallbackQuery");
            assert_eq!(
                answers.last().unwrap()["text"],
                "This button no longer works.",
                "stale button {stale_button} must be rejected"
            );
            assert_eq!(
                provider.requests().len(),
                2,
                "stale button {stale_button} must not dispatch a provider call"
            );
            {
                let rooms = handles.rooms.lock().await;
                let room = rooms.get(42).unwrap();
                assert_eq!(
                    room.history, snapshot.0,
                    "history changed on {stale_button}"
                );
                assert_eq!(room.cost, snapshot.1, "cost changed on {stale_button}");
                assert_eq!(
                    room.generation(),
                    snapshot.2,
                    "generation changed on {stale_button}"
                );
                assert_eq!(
                    room.summary, snapshot.3,
                    "summary changed on {stale_button}"
                );
                assert_eq!(
                    room.summary_offer, snapshot.4,
                    "open offer changed on {stale_button}"
                );
            }

            // The current offer (31) must still work exactly once.
            handle_allowed_message(42, offer_press_on(31, stale_button), &handles, &cancelled)
                .await
                .unwrap();
            match stale_button {
                "/new" => {
                    let rooms = handles.rooms.lock().await;
                    let room = rooms.get(42).unwrap();
                    assert!(room.history.is_empty());
                    assert_eq!(room.summary_offer, SummaryOffer::NotMade);
                    assert_eq!(provider.requests().len(), 2);
                }
                "/summary" => {
                    let rooms = handles.rooms.lock().await;
                    let room = rooms.get(42).unwrap();
                    assert!(room.history.is_empty());
                    assert_eq!(room.summary.as_deref(), Some("- Notes B."));
                    assert_eq!(room.summary_offer, SummaryOffer::NotMade);
                    assert_eq!(provider.requests().len(), 3);
                }
                "/summary later" => {
                    let rooms = handles.rooms.lock().await;
                    let room = rooms.get(42).unwrap();
                    assert_eq!(room.history, snapshot.0);
                    assert_eq!(room.summary_offer, SummaryOffer::Closed);
                    assert_eq!(provider.requests().len(), 2);
                }
                _ => unreachable!(),
            }

            // A duplicate callback on offer 31 must be rejected without acting again.
            let gen_after_use = handles.rooms.lock().await.get(42).unwrap().generation();
            let calls_after_use = provider.requests().len();
            handle_allowed_message(42, offer_press_on(31, stale_button), &handles, &cancelled)
                .await
                .unwrap();
            let answers = request_bodies(&telegram, "answerCallbackQuery");
            assert_eq!(
                answers.last().unwrap()["text"],
                "This button no longer works.",
                "duplicate callback on 31 ({stale_button}) must be rejected"
            );
            assert_eq!(provider.requests().len(), calls_after_use);
            assert_eq!(
                handles.rooms.lock().await.get(42).unwrap().generation(),
                gen_after_use
            );
        }
    }

    #[tokio::test]
    async fn a_reset_while_sending_the_offer_does_not_open_stale_buttons() {
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = std::sync::Mutex::new(release_rx);
        let next_id = std::sync::atomic::AtomicI64::new(30);
        let telegram = MockHttpServer::start_with(move |request| {
            if request.path.ends_with("/sendMessage") {
                let id = next_id.fetch_add(1, Ordering::AcqRel);
                if id == 30 {
                    let _ = entered_tx.send(());
                    let _ = release_rx.lock().unwrap().recv();
                }
                MockResponse::json(
                    200,
                    serde_json::json!({ "ok": true, "result": { "message_id": id } }),
                )
            } else {
                MockResponse::json(
                    200,
                    serde_json::json!({ "ok": true, "result": { "message_id": 1 } }),
                )
            }
        });
        let provider = MockHttpServer::start(vec![
            completion("Reply A.", 148_000, 2_000),
            completion("Reply B.", 148_000, 2_000),
        ]);
        let handles = mock_handles(&telegram, &provider);
        let cancelled = Arc::new(AtomicBool::new(false));

        let turn_handles = handles.clone();
        let turn_cancelled = Arc::clone(&cancelled);
        let turn = tokio::spawn(async move {
            handle_model_message(42, text_message("First"), &turn_handles, &turn_cancelled).await
        });

        tokio::task::spawn_blocking(move || {
            entered_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("offer sendMessage should arrive");
        })
        .await
        .unwrap();

        // Reset the room while the offer send is in flight.
        handles.rooms.lock().await.reset_all_history();
        release_tx.send(()).unwrap();
        turn.await.unwrap().unwrap();

        assert_eq!(
            handles.rooms.lock().await.get(42).unwrap().summary_offer,
            SummaryOffer::NotMade,
            "an offer sent across a reset must not open on the new conversation"
        );

        handle_allowed_message(42, offer_press_on(30, "/new"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery")
                .last()
                .unwrap()["text"],
            "This button no longer works."
        );

        // Even after a later conversation opens offer 31, offer 30 stays stale.
        handle_model_message(42, text_message("Second"), &handles, &cancelled)
            .await
            .unwrap();
        let history_before = handles.rooms.lock().await.get(42).unwrap().history.clone();
        handle_allowed_message(42, offer_press_on(30, "/new"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            handles.rooms.lock().await.get(42).unwrap().history,
            history_before
        );
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery")
                .last()
                .unwrap()["text"],
            "This button no longer works."
        );
    }

    #[tokio::test]
    async fn a_reset_through_another_command_invalidates_the_previous_offer() {
        let telegram = telegram_mock_with_offer_ids(30);
        let provider = MockHttpServer::start(vec![
            completion("Reply A.", 148_000, 2_000),
            completion("Reply B.", 148_000, 2_000),
        ]);
        let handles = mock_handles(&telegram, &provider);
        let cancelled = AtomicBool::new(false);

        handle_model_message(42, text_message("First"), &handles, &cancelled)
            .await
            .unwrap();
        // Reset through /role instead of /new.
        handle_allowed_message(42, text_message("/role Be brief."), &handles, &cancelled)
            .await
            .unwrap();
        handle_allowed_message(42, offer_press_on(30, "/new"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery")
                .last()
                .unwrap()["text"],
            "This button no longer works."
        );

        // Conversation B reaches 150k -> offer 31. Old offer 30 must still fail.
        handle_model_message(42, text_message("Second"), &handles, &cancelled)
            .await
            .unwrap();
        let history_before = handles.rooms.lock().await.get(42).unwrap().history.clone();
        handle_allowed_message(42, offer_press_on(30, "/new"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            handles.rooms.lock().await.get(42).unwrap().history,
            history_before
        );
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery")
                .last()
                .unwrap()["text"],
            "This button no longer works."
        );
    }

    #[tokio::test]
    async fn an_old_offer_button_from_before_restart_cannot_act_on_a_new_conversation() {
        let telegram = telegram_mock_with_offer_ids(30);
        let provider = MockHttpServer::start(vec![
            completion("Before restart.", 148_000, 2_000),
            completion("After restart.", 148_000, 2_000),
        ]);
        let cancelled = AtomicBool::new(false);

        // First process: conversation reaches 150k -> offer 30.
        let before_restart = mock_handles(&telegram, &provider);
        handle_model_message(42, text_message("Before"), &before_restart, &cancelled)
            .await
            .unwrap();
        let pre_restart_gen = before_restart
            .rooms
            .lock()
            .await
            .get(42)
            .unwrap()
            .generation();

        // Restart: fresh in-memory RoomStates; local generation starts over at 0.
        let after_restart = mock_handles(&telegram, &provider);
        handle_allowed_message(42, offer_press_on(30, "/new"), &after_restart, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery")
                .last()
                .unwrap()["text"],
            "This button no longer works."
        );

        // New conversation reaches 150k (same local generation as pre-restart!) -> offer 31.
        handle_model_message(42, text_message("After"), &after_restart, &cancelled)
            .await
            .unwrap();
        let (post_restart_gen, history_before) = {
            let rooms = after_restart.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            (room.generation(), room.history.clone())
        };
        assert_eq!(
            post_restart_gen, pre_restart_gen,
            "process-local generation repeats across restart"
        );

        for stale_button in ["/new", "/summary", "/summary later"] {
            handle_allowed_message(
                42,
                offer_press_on(30, stale_button),
                &after_restart,
                &cancelled,
            )
            .await
            .unwrap();
            assert_eq!(
                request_bodies(&telegram, "answerCallbackQuery")
                    .last()
                    .unwrap()["text"],
                "This button no longer works.",
                "pre-restart button {stale_button} must fail"
            );
            assert_eq!(
                after_restart.rooms.lock().await.get(42).unwrap().history,
                history_before
            );
        }
        assert_eq!(provider.requests().len(), 2);
    }

    #[tokio::test]
    async fn duplicate_summary_callback_after_failure_does_not_retry_and_chat_mismatch_is_rejected()
    {
        let telegram = telegram_mock_with_offer_ids(30);
        let provider = MockHttpServer::start(vec![
            completion("Reply A.", 148_000, 2_000),
            MockResponse::json(500, serde_json::json!({ "error": { "message": "boom" } })),
        ]);
        let handles = mock_handles(&telegram, &provider);
        let cancelled = AtomicBool::new(false);

        handle_model_message(42, text_message("First"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            handles.rooms.lock().await.get(42).unwrap().summary_offer,
            SummaryOffer::Open {
                chat_id: 42,
                message_id: 30,
            }
        );

        // Wrong chat id on the callback message must not match even with message_id 30.
        let mut wrong_chat = offer_press_on(30, "/new");
        wrong_chat.chat.id = 99;
        handle_allowed_message(42, wrong_chat, &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery")
                .last()
                .unwrap()["text"],
            "This button no longer works."
        );
        assert_eq!(
            handles.rooms.lock().await.get(42).unwrap().summary_offer,
            SummaryOffer::Open {
                chat_id: 42,
                message_id: 30,
            }
        );

        // First Summarize press consumes the offer, then fails at the provider.
        handle_allowed_message(42, offer_press_on(30, "/summary"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(provider.requests().len(), 2);
        assert_eq!(
            handles.rooms.lock().await.get(42).unwrap().summary_offer,
            SummaryOffer::Closed
        );
        assert_eq!(handles.rooms.lock().await.get(42).unwrap().history.len(), 2);

        // Duplicate callback on message 30 must not trigger another summary request.
        handle_allowed_message(42, offer_press_on(30, "/summary"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(provider.requests().len(), 2);
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery")
                .last()
                .unwrap()["text"],
            "This button no longer works."
        );
    }

    #[tokio::test]
    async fn a_rejected_offer_keyboard_falls_back_without_a_summary_later_link() {
        let telegram = MockHttpServer::start_with(|request| {
            if request.path.ends_with("/sendMessage")
                && request.json_body().get("reply_markup").is_some()
            {
                MockResponse::json(
                    200,
                    serde_json::json!({
                        "ok": false,
                        "error_code": 400,
                        "description": "Bad Request: inline keyboard rejected"
                    }),
                )
            } else {
                MockResponse::json(
                    200,
                    serde_json::json!({ "ok": true, "result": { "message_id": 40 } }),
                )
            }
        });
        let provider = MockHttpServer::start(vec![
            completion("Sure.", 148_000, 2_000),
            completion("Still going.", 155_000, 1_000),
        ]);
        let handles = mock_handles(&telegram, &provider);
        let cancelled = AtomicBool::new(false);

        handle_model_message(42, text_message("And then?"), &handles, &cancelled)
            .await
            .unwrap();

        assert_eq!(provider.requests().len(), 1);
        assert_eq!(request_bodies(&telegram, "sendMessage").len(), 1);
        let sent = sent_texts(&telegram);
        assert_eq!(sent.len(), 2, "{sent:?}");
        let fallback = &sent[1];
        assert_eq!(
            fallback,
            &summary::Trigger::TokenBudget(summary::CONTEXT_SUMMARY_TOKENS)
                .offer_fallback(0, false)
        );
        assert!(
            !fallback.contains("/summary later"),
            "fallback must not expose a /summary later command link: {fallback}"
        );
        assert!(fallback.contains("/summary"), "{fallback}");
        assert!(fallback.contains("/new"), "{fallback}");
        assert!(
            fallback.to_ascii_lowercase().contains("next message"),
            "fallback should explain how to keep going without a command: {fallback}"
        );
        for line in fallback.lines().filter(|line| line.contains("Keep going")) {
            assert!(
                !line.contains('/'),
                "Keep going line must contain no slash command: {line}"
            );
        }

        // Absence of an active keyboard: the offer is closed and buttons are rejected.
        assert_eq!(
            handles.rooms.lock().await.get(42).unwrap().summary_offer,
            SummaryOffer::Closed
        );
        handle_allowed_message(42, offer_press_on(40, "/new"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            request_bodies(&telegram, "answerCallbackQuery")
                .last()
                .unwrap()["text"],
            "This button no longer works."
        );
        assert_eq!(handles.rooms.lock().await.get(42).unwrap().history.len(), 2);

        // Continuing by sending the next message incurs zero extra provider calls
        // and does not re-send the offer.
        handle_model_message(42, text_message("Next question"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(provider.requests().len(), 2);
        assert_eq!(request_bodies(&telegram, "sendMessage").len(), 1);

        // Typed /summary later still works with zero provider calls.
        handle_allowed_message(42, text_message("/summary later"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(provider.requests().len(), 2);
        assert_eq!(sent_texts(&telegram).last().unwrap(), summary::KEPT_GOING);

        // Unrelated keyboards keep the generic command-list fallback.
        handle_allowed_message(42, text_message("/mode"), &handles, &cancelled)
            .await
            .unwrap();
        let mode_fallback = sent_texts(&telegram).last().unwrap().clone();
        assert!(mode_fallback.contains("- /mode chat"), "{mode_fallback}");
        assert!(mode_fallback.contains("- /mode message"), "{mode_fallback}");
    }

    #[tokio::test]
    async fn a_failed_token_budget_offer_is_made_again_when_a_later_reply_stays_over_budget() {
        let fail_offer = Arc::new(AtomicBool::new(true));
        let fail_flag = Arc::clone(&fail_offer);
        let next_id = std::sync::atomic::AtomicI64::new(30);
        let telegram = MockHttpServer::start_with(move |request| {
            if fail_flag.load(Ordering::Acquire) {
                let is_offer = request.path.ends_with("/sendMessage")
                    || (request.path.ends_with("/sendRichMessage")
                        && shown_text(&request.json_body())
                            .contains("This chat reached 150k tokens"));
                if is_offer {
                    return MockResponse::json(
                        500,
                        serde_json::json!({ "ok": false, "description": "temporary error" }),
                    );
                }
            }
            if request.path.ends_with("/sendMessage") {
                let id = next_id.fetch_add(1, Ordering::AcqRel);
                MockResponse::json(
                    200,
                    serde_json::json!({ "ok": true, "result": { "message_id": id } }),
                )
            } else {
                MockResponse::json(
                    200,
                    serde_json::json!({ "ok": true, "result": { "message_id": 1 } }),
                )
            }
        });
        let provider = MockHttpServer::start(vec![
            completion("First.", 148_000, 2_000),
            completion("Second.", 152_000, 1_000),
        ]);
        let handles = mock_handles(&telegram, &provider);
        let cancelled = AtomicBool::new(false);

        let outcome = handle_model_message(42, text_message("One"), &handles, &cancelled).await;
        assert!(
            matches!(outcome, Ok(MessageOutcome::Answered)),
            "delivered reply stays answered when offer fails: {outcome:?}"
        );
        assert_eq!(provider.requests().len(), 1);
        assert_eq!(
            handles.rooms.lock().await.get(42).unwrap().summary_offer,
            SummaryOffer::NotMade
        );

        fail_offer.store(false, Ordering::Release);
        handle_model_message(42, text_message("Two"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(provider.requests().len(), 2);
        assert_eq!(
            handles.rooms.lock().await.get(42).unwrap().summary_offer,
            SummaryOffer::Open {
                chat_id: 42,
                message_id: 30,
            }
        );
    }

    /// The label and command of each button under a sent message.
    fn buttons_of(sent: &serde_json::Value) -> Vec<(String, String)> {
        sent["reply_markup"]["inline_keyboard"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|row| row.as_array().into_iter().flatten())
            .map(|button| {
                let field = |key: &str| button[key].as_str().unwrap_or_default().to_string();
                (field("text"), field("callback_data"))
            })
            .collect()
    }

    #[tokio::test]
    async fn a_chat_at_the_token_budget_is_offered_a_summary_and_summarized_only_on_request() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![
            completion("Sure.", 149_000, 2_000),
            completion("- Notes.", 151_500, 300),
        ]);
        let handles = mock_handles(&telegram, &provider);
        handles
            .rooms
            .lock()
            .await
            .get_or_default(42)
            .append_turn(WireFormat::Compat, compat_turn("I move in May.", "Noted."));
        let cancelled = AtomicBool::new(false);

        handle_model_message(42, text_message("And then?"), &handles, &cancelled)
            .await
            .unwrap();

        assert_eq!(provider.requests().len(), 1, "no summary without a press");
        let offers = request_bodies(&telegram, "sendMessage");
        assert_eq!(offers.len(), 1);
        assert_eq!(
            offers[0]["text"],
            summary::Trigger::TokenBudget(summary::CONTEXT_SUMMARY_TOKENS).offer(0, false)
        );
        assert_eq!(
            buttons_of(&offers[0]),
            [
                ("Summarize", "/summary"),
                ("New chat", "/new"),
                ("Keep going", "/summary later"),
            ]
            .map(|(label, command)| (label.to_string(), command.to_string()))
        );
        {
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!(
                room.summary_offer,
                SummaryOffer::Open {
                    chat_id: 42,
                    message_id: 30,
                }
            );
            assert_eq!(room.history.len(), 4);
        }

        handle_allowed_message(42, offer_press("/summary"), &handles, &cancelled)
            .await
            .unwrap();

        let requests = provider.requests();
        assert_eq!(requests.len(), 2);
        let messages = requests[1].json_body()["messages"].clone();
        assert_eq!(messages.as_array().unwrap().len(), 5);
        assert_eq!(messages[3]["content"], "Sure.");
        assert_eq!(messages[4]["content"], summary::SUMMARY_REQUEST);
        {
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert!(room.history.is_empty());
            assert_eq!(room.summary.as_deref(), Some("- Notes."));
            assert_eq!(room.context_tokens, None);
            assert_eq!(room.summary_offer, SummaryOffer::NotMade);
        }
        assert_eq!(
            sent_texts(&telegram),
            vec![
                "Sure.\n\nTokens 149k in · 2k out · no price set · 151k of 150k tokens".to_string(),
                "Summary carried into a new chat:\n\n- Notes.\n\n\
                 Tokens 151.5k in · 300 out · no price set"
                    .to_string(),
            ]
        );
        assert_eq!(
            request_bodies(&telegram, "editMessageReplyMarkup").len(),
            1,
            "the pressed offer loses its buttons"
        );

        handle_allowed_message(42, offer_press("/summary"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            provider.requests().len(),
            2,
            "an answered offer sends nothing"
        );
        let answers = request_bodies(&telegram, "answerCallbackQuery");
        assert_eq!(
            answers.last().unwrap()["text"],
            "This button no longer works."
        );
    }

    #[tokio::test]
    async fn keep_going_closes_the_offer_for_the_rest_of_the_chat() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![
            completion("Sure.", 149_000, 2_000),
            completion("Still here.", 155_000, 1_000),
        ]);
        let handles = mock_handles(&telegram, &provider);
        let cancelled = AtomicBool::new(false);

        handle_model_message(42, text_message("And then?"), &handles, &cancelled)
            .await
            .unwrap();
        handle_allowed_message(42, offer_press("/summary later"), &handles, &cancelled)
            .await
            .unwrap();
        handle_model_message(42, text_message("And now?"), &handles, &cancelled)
            .await
            .unwrap();

        assert_eq!(provider.requests().len(), 2, "no summary request");
        assert_eq!(
            request_bodies(&telegram, "sendMessage").len(),
            1,
            "one offer per conversation"
        );
        assert_eq!(sent_texts(&telegram)[1], summary::KEPT_GOING);
        assert_eq!(
            handles.rooms.lock().await.get(42).unwrap().summary_offer,
            SummaryOffer::Closed
        );

        handle_allowed_message(42, offer_press("/new"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(
            handles.rooms.lock().await.get(42).unwrap().history.len(),
            4,
            "the answered offer's New chat button keeps the conversation"
        );
        let answers = request_bodies(&telegram, "answerCallbackQuery");
        assert_eq!(
            answers.last().unwrap()["text"],
            "This button no longer works."
        );

        handle_allowed_message(42, text_message("/new"), &handles, &cancelled)
            .await
            .unwrap();
        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert!(room.history.is_empty(), "a typed /new still starts over");
        assert_eq!(room.summary_offer, SummaryOffer::NotMade);
    }

    /// Puts an exchange into chat 42 that only a file could make so large.
    async fn add_a_large_exchange(handles: &RuntimeHandles, wire_format: WireFormat) {
        let mut rooms = handles.rooms.lock().await;
        let room = rooms.get_or_default(42);
        let file = "x".repeat(rooms::LARGE_HISTORY_BYTES);
        room.append_turn(wire_format, compat_turn(&file, "Long."));
        assert!(room.holds_files());
    }

    #[tokio::test]
    async fn a_large_chat_keeps_every_exchange_and_gets_its_offer_by_its_tokens() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![
            completion("Sure.", 1_000, 10),
            completion("More.", 149_000, 1_000),
        ]);
        let handles = mock_handles(&telegram, &provider);
        let cancelled = AtomicBool::new(false);
        add_a_large_exchange(&handles, WireFormat::Compat).await;

        handle_model_message(42, text_message("And then?"), &handles, &cancelled)
            .await
            .unwrap();
        assert!(request_bodies(&telegram, "sendMessage").is_empty());
        handle_model_message(42, text_message("And now?"), &handles, &cancelled)
            .await
            .unwrap();

        let file = "x".repeat(rooms::LARGE_HISTORY_BYTES);
        let mut expected = compat_turn(&file, "Long.");
        expected.extend(compat_turn("And then?", "Sure."));
        expected.push(serde_json::json!({ "role": "user", "content": "And now?" }));
        assert_eq!(
            provider.requests()[1].json_body()["messages"],
            serde_json::json!(expected)
        );
        let offers = request_bodies(&telegram, "sendMessage");
        assert_eq!(offers.len(), 1);
        let kept = handles
            .rooms
            .lock()
            .await
            .get(42)
            .unwrap()
            .kept_by_summary();
        assert_eq!(
            offers[0]["text"],
            summary::Trigger::TokenBudget(summary::CONTEXT_SUMMARY_TOKENS).offer(kept, true)
        );
    }

    #[tokio::test]
    async fn a_large_plan_chat_gets_its_offer_once_by_its_size_and_keeps_every_exchange() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let (handles, limited, sent) = plan_handles(&telegram, &provider).await;
        limited.store(false, Ordering::Release);
        let cancelled = AtomicBool::new(false);
        add_a_large_exchange(&handles, WireFormat::Responses).await;

        for text in ["And then?", "And now?"] {
            handle_model_message(42, text_message(text), &handles, &cancelled)
                .await
                .unwrap();
        }

        for (_, request) in sent.lock().unwrap().iter() {
            assert_eq!(request.history[1]["content"], "Long.");
        }
        assert_eq!(asked(&sent).len(), 2);
        let offers = request_bodies(&telegram, "sendMessage");
        assert_eq!(offers.len(), 1);
        let reached = "This chat reached 4 MiB, mostly files and pictures, so";
        let text = offers[0]["text"].as_str().unwrap();
        assert!(text.starts_with(reached), "{text}");
    }

    /// The approved chats' ids, in order.
    fn allowed(config: &Config) -> Vec<i64> {
        config.telegram.chats.keys().copied().collect()
    }

    /// Handles on a plan model, "plan", whose replies stop at the usage
    /// limit while `limited` is set, and a second model, "neon".
    async fn plan_handles(
        telegram: &MockHttpServer,
        provider: &MockHttpServer,
    ) -> (RuntimeHandles, Arc<AtomicBool>, SentRequests) {
        let mut handles = mock_handles(telegram, provider);
        let mut plan = test_model(WireFormat::Responses);
        plan.model_name = "gpt-6.3-astra".to_string();
        plan.api_key_secret = None;
        plan.auth = tellm_config::ModelAuth::ChatGpt;
        let mut neon = test_model(WireFormat::Gemini);
        neon.model_name = "gemini-neon".to_string();
        {
            let mut config = handles.config.lock().await;
            config.default_model = "plan".to_string();
            config.models =
                BTreeMap::from([("plan".to_string(), plan), ("neon".to_string(), neon)]);
        }
        let limited = Arc::new(AtomicBool::new(true));
        let sent: SentRequests = Arc::default();
        let (flag, log) = (Arc::clone(&limited), Arc::clone(&sent));
        handles.dispatch = Arc::new(move |model: ModelConfig, request: ChatRequest, _| {
            log.lock()
                .unwrap()
                .push((model.model_name.clone(), request.clone()));
            let limited =
                model.auth == tellm_config::ModelAuth::ChatGpt && flag.load(Ordering::Acquire);
            Box::pin(async move {
                if limited {
                    return Err(model_turn::TurnError::from(
                        tellm_core::ProviderError::UsageLimit {
                            status: 429,
                            message: "Limit (subscription_sharing_usage_limit_exceeded)"
                                .to_string(),
                        },
                    ));
                }
                let asked = request
                    .input
                    .iter()
                    .find_map(|part| match part {
                        ContentPart::Text { text } => Some(text.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                Ok(ChatResponse {
                    text: format!("{} answers: {asked}", model.model_name),
                    ..ChatResponse::default()
                })
            })
        });
        (handles, limited, sent)
    }

    fn asked(sent: &SentRequests) -> Vec<(String, String)> {
        sent.lock()
            .unwrap()
            .iter()
            .map(|(model, request)| {
                let text = request
                    .input
                    .iter()
                    .find_map(|part| match part {
                        ContentPart::Text { text } => Some(text.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                (model.clone(), text)
            })
            .collect()
    }

    fn new_message(message_id: i64, text: &str) -> IncomingMessage {
        let mut message = text_message(text);
        message.message_id = message_id;
        message
    }

    /// Handles one message as chat 42's worker does.
    async fn process(
        handles: &RuntimeHandles,
        message: IncomingMessage,
        pause: Option<Pause>,
        ready: &mut VecDeque<IncomingMessage>,
    ) -> Option<Pause> {
        process_message(42, message, pause, handles, &AtomicBool::new(false), ready).await
    }

    /// Fills chat 42 to `sizes` and sends it "Will it fit?" as message 7, which
    /// the first of `answers` turns down. "And then?" waits behind it.
    async fn hold_in_full_chat(
        telegram: &MockHttpServer,
        answers: Vec<Result<ChatResponse, model_turn::TurnError>>,
        sizes: &[u64],
    ) -> (RuntimeHandles, SentRequests, Pause) {
        let (handles, sent) = scripted_handles(telegram, answers);
        fill_chat_with_questions(&handles, sizes).await;
        let message = new_message(7, "Will it fit?");
        let pause = process(&handles, message, None, &mut VecDeque::new()).await;
        let mut pause = pause.expect("the message waits");
        pause.hold(new_message(8, "And then?"));
        (handles, sent, pause)
    }

    /// Each request's history and message, as "q1 q2 > message".
    fn requests(sent: &SentRequests) -> Vec<String> {
        let sent = sent.lock().unwrap();
        let requests = sent.iter().map(|(_, request)| {
            let message = match &request.input[..] {
                [ContentPart::Text { text }] if text == summary::SUMMARY_REQUEST => "summary",
                [ContentPart::Text { text }] => text,
                input => panic!("{input:?}"),
            };
            format!("{} > {message}", questions(&request.history).join(" "))
        });
        requests.collect()
    }

    fn texts_of(messages: &VecDeque<IncomingMessage>) -> Vec<&str> {
        let texts = messages.iter().map(|message| message.text.as_deref());
        texts.map(Option::unwrap).collect()
    }

    /// Each question about a full chat or offer of a summary: the message it
    /// replies to, its text, and its buttons' commands.
    fn asked_with_buttons(telegram: &MockHttpServer) -> Vec<(Option<i64>, String, Vec<String>)> {
        let bodies = request_bodies(telegram, "sendMessage");
        let questions = bodies.iter().map(|body| {
            let rows = body["reply_markup"]["inline_keyboard"].as_array();
            let buttons = rows.into_iter().flatten().flat_map(|row| {
                let row = row.as_array().unwrap().iter();
                row.map(|button| button["callback_data"].as_str().unwrap().to_string())
            });
            (
                body["reply_parameters"]["message_id"].as_i64(),
                body["text"].as_str().unwrap().to_string(),
                buttons.collect(),
            )
        });
        questions.collect()
    }

    /// Four exchanges of which a summary keeps the newest.
    const NEARLY_FULL: &[u64] = &[300_000, 600_000, 850_000, 990_000];

    #[tokio::test]
    async fn a_message_without_room_is_answered_after_the_summary_it_asks_for() {
        let telegram = telegram_mock_with_offer_ids(30);
        let answers = vec![
            Err(too_long()),
            model_answer("- Notes.", 850_300, 400),
            model_answer("It does.", 141_000, 10),
        ];
        let (handles, sent, pause) = hold_in_full_chat(&telegram, answers, NEARLY_FULL).await;

        {
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!(questions(&room.history), ["q1", "q2", "q3", "q4"]);
            assert_eq!(room.summary, None);
        }
        let asked = asked_with_buttons(&telegram);
        let (reply_to, question, buttons) = &asked[0];
        assert_eq!((asked.len(), *reply_to), (1, Some(7)));
        assert_eq!(buttons, &["/summary", "/new answer", "/summary later"]);
        for part in [
            "no room left for this message",
            "(too long)",
            "your latest exchange would stay word for word",
        ] {
            assert!(question.contains(part), "{question}");
        }

        let mut ready = VecDeque::new();
        let after = process(&handles, offer_press("/summary"), Some(pause), &mut ready).await;

        assert!(after.is_none(), "the message was answered");
        assert_eq!(texts_of(&ready), ["And then?"]);
        assert_eq!(
            requests(&sent),
            [
                "q1 q2 q3 q4 > Will it fit?",
                "q1 q2 q3 > summary",
                "q4 > Will it fit?"
            ]
        );
        let texts = sent_texts(&telegram);
        assert_eq!(texts.len(), 2, "{texts:?}");
        assert!(texts[0].starts_with("Summary carried into a new chat"));
        let (answered, answer) = &sent_replies(&telegram)[0];
        assert_eq!(*answered, 7);
        assert!(answer.starts_with("It does."), "{answer}");
        assert_eq!(asked_with_buttons(&telegram).len(), 1, "nothing else asked");
    }

    #[tokio::test]
    async fn a_message_without_room_can_be_answered_in_a_new_chat() {
        let telegram = telegram_mock_with_offer_ids(30);
        let answers = vec![Err(too_long()), model_answer("It does.", 1_000, 10)];
        let (handles, sent, pause) = hold_in_full_chat(&telegram, answers, NEARLY_FULL).await;

        let mut ready = VecDeque::new();
        let press = offer_press("/new answer");
        let after = process(&handles, press, Some(pause), &mut ready).await;

        assert!(after.is_none());
        assert_eq!(texts_of(&ready), ["And then?"]);
        assert_eq!(
            requests(&sent),
            ["q1 q2 q3 q4 > Will it fit?", " > Will it fit?"]
        );
        let texts = sent_texts(&telegram);
        assert_eq!(texts[0], "Started a new chat.");
        assert!(texts[1].starts_with("It does."), "{texts:?}");
        assert_eq!(sent_replies(&telegram)[0].0, 7);

        // Without a message that waits there is nothing to answer.
        process(&handles, new_message(9, "/new answer"), None, &mut ready).await;
        let texts = sent_texts(&telegram);
        assert_eq!(texts[2], summary::NOTHING_WAITS);
        let rooms = handles.rooms.lock().await;
        assert_eq!(rooms.get(42).unwrap().turn_count(), 1, "the chat goes on");
    }

    #[tokio::test]
    async fn a_terminal_reset_during_new_answer_retires_the_entire_queue() {
        let (resume, wait) = std::sync::mpsc::channel();
        let telegram = MockHttpServer::start_with(move |request| {
            if request.path.ends_with("/sendRichMessage")
                && shown_text(&request.json_body()) == STARTED_OVER
            {
                wait.recv_timeout(Duration::from_secs(3))
                    .expect("terminal reset");
            }
            MockResponse::json(
                200,
                serde_json::json!({"ok":true,"result":{"message_id":30}}),
            )
        });
        let (handles, sent, pause) =
            hold_in_full_chat(&telegram, vec![Err(too_long())], NEARLY_FULL).await;
        let mut ready = VecDeque::new();
        let press = process(
            &handles,
            offer_press("/new answer"),
            Some(pause),
            &mut ready,
        );
        let reset = async {
            timeout(Duration::from_secs(3), async {
                while sent_texts(&telegram).is_empty() {
                    sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("the new-chat notice is in flight");
            assert_eq!(sent_texts(&telegram), [STARTED_OVER]);
            handles.reset_all_histories().await;
            resume.send(()).unwrap();
        };
        let (after, ()) = tokio::join!(press, reset);
        assert!(after.is_none());
        assert!(ready.is_empty());
        assert_eq!(requests(&sent), ["q1 q2 q3 q4 > Will it fit?"]);
        assert_eq!(handles.rooms.lock().await.get(42).unwrap().turn_count(), 0);
    }

    #[tokio::test]
    async fn a_typed_partial_summary_retires_the_question_before_the_waiting_answer() {
        let telegram = telegram_mock_with_offer_ids(30);
        let answers = vec![
            Err(too_long()),
            Err(too_long()),
            model_answer("- First.", 20_000, 50),
            Err(too_long()),
            model_answer("- Second.", 10_000, 50),
            model_answer("It fits.", 31_000, 10),
        ];
        let sizes = &[10_000, 20_000, 30_000, 40_000, 50_000, 60_000];
        let (handles, sent, pause) = hold_in_full_chat(&telegram, answers, sizes).await;
        let mut ready = VecDeque::new();
        let after = process(
            &handles,
            new_message(9, "/summary"),
            Some(pause),
            &mut ready,
        )
        .await;
        assert!(after.is_none());
        assert_eq!(texts_of(&ready), ["And then?"]);
        let partial = summary::partly_done_reply("- Second.", Stopped::OutOfRequests);
        assert!(sent_texts(&telegram)[0].starts_with(&partial));
        assert_eq!(requests(&sent).last().unwrap(), "q4 q5 q6 > Will it fit?");
        let removed = request_bodies(&telegram, "editMessageReplyMarkup");
        assert_eq!(removed.len(), 1);
        assert_eq!(removed[0]["message_id"], 30);
        assert_eq!(open_question(42, &handles).await, None);

        process(&handles, offer_press("/summary"), None, &mut ready).await;
        assert_eq!(sent.lock().unwrap().len(), 6);
        let answers = request_bodies(&telegram, "answerCallbackQuery");
        assert_eq!(answers[0]["text"], "This button no longer works.");
    }

    #[tokio::test]
    async fn typed_choices_strip_the_full_chat_keyboard() {
        for choice in ["/summary later", "/new answer", "/new"] {
            let telegram = telegram_mock_with_offer_ids(30);
            let answers = vec![Err(too_long()), model_answer("It fits.", 100, 5)];
            let (handles, _, pause) = hold_in_full_chat(&telegram, answers, NEARLY_FULL).await;
            let mut ready = VecDeque::new();
            let after = process(&handles, new_message(9, choice), Some(pause), &mut ready).await;
            assert!(after.is_none());
            assert_eq!(open_question(42, &handles).await, None);
            let removed = request_bodies(&telegram, "editMessageReplyMarkup");
            assert_eq!(removed.len(), 1, "{choice}");
            assert_eq!(removed[0]["message_id"], 30);
        }
    }

    #[tokio::test]
    async fn a_message_without_room_can_be_left_unsent() {
        let telegram = telegram_mock_with_offer_ids(30);
        let (handles, sent, pause) =
            hold_in_full_chat(&telegram, vec![Err(too_long())], NEARLY_FULL).await;

        let mut ready = VecDeque::new();
        let press = offer_press("/summary later");
        let after = process(&handles, press.clone(), Some(pause), &mut ready).await;

        assert!(after.is_none());
        assert_eq!(texts_of(&ready), ["And then?"]);
        assert_eq!(sent_texts(&telegram), [summary::NOT_SENT]);

        // A second press, and one after a reset, do nothing.
        assert!(process(&handles, press, None, &mut ready).await.is_none());
        handles.reset_all_histories().await;
        let press = offer_press("/summary");
        assert!(process(&handles, press, None, &mut ready).await.is_none());
        let presses = request_bodies(&telegram, "answerCallbackQuery");
        let notes = presses.iter().map(|press| press["text"].as_str());
        let no_longer = Some("This button no longer works.");
        assert_eq!(notes.collect::<Vec<_>>(), [None, no_longer, no_longer]);
        assert_eq!(sent.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn a_failed_summary_leaves_the_chat_and_the_message_and_asks_again() {
        for failure in [
            Err(model_turn::TurnError::from("boom".to_string())),
            model_answer("", 850_000, 0),
        ] {
            let telegram = telegram_mock_with_offer_ids(30);
            let answers = vec![
                Err(too_long()),
                failure,
                model_answer("- Notes.", 850_300, 400),
                model_answer("It does.", 141_000, 10),
            ];
            let (handles, sent, pause) = hold_in_full_chat(&telegram, answers, NEARLY_FULL).await;
            let before = handles.rooms.lock().await.get(42).unwrap().history.clone();
            let mut ready = VecDeque::new();

            let pause = process(&handles, offer_press("/summary"), Some(pause), &mut ready).await;

            let pause = pause.expect("the message still waits");
            assert_eq!(pause.held_count(), 1);
            let after = handles.rooms.lock().await.get(42).unwrap().history.clone();
            assert_eq!(after, before);
            assert_eq!(sent.lock().unwrap().len(), 2, "nothing was sent again");
            let asked = asked_with_buttons(&telegram);
            assert_eq!(asked.len(), 2);
            assert_eq!((asked[1].0, asked[1].2.len()), (Some(7), 3));
            assert!(asked[1].1.starts_with("This message still waits."));

            // The first question's buttons are used up, the second one's work.
            let old = offer_press("/summary");
            let pause = process(&handles, old, Some(pause), &mut ready).await;
            assert_eq!(sent.lock().unwrap().len(), 2);
            let new = offer_press_on(31, "/summary");
            assert!(process(&handles, new, pause, &mut ready).await.is_none());
            assert_eq!(sent.lock().unwrap().len(), 4);
            assert_eq!(texts_of(&ready), ["And then?"]);
        }
    }

    #[tokio::test]
    async fn a_summary_with_a_request_left_makes_room_once_more() {
        let first = |answer| {
            vec![
                Err(too_long()),
                model_answer("- Notes.", 850_300, 400),
                Err(too_long()),
                model_answer("- All.", 140_000, 300),
                answer,
            ]
        };
        let sent_so_far = [
            "q1 q2 q3 q4 > Will it fit?",
            "q1 q2 q3 > summary",
            "q4 > Will it fit?",
            "q4 > summary",
            " > Will it fit?",
        ];
        let telegram = telegram_mock_with_offer_ids(30);
        let answers = first(model_answer("It does.", 1_000, 10));
        let (handles, sent, pause) = hold_in_full_chat(&telegram, answers, NEARLY_FULL).await;
        let press = offer_press("/summary");
        let after = process(&handles, press, Some(pause), &mut VecDeque::new()).await;
        assert!(after.is_none());
        assert_eq!(requests(&sent), sent_so_far);
        let answered = &sent_replies(&telegram)[0];
        assert!(answered.1.starts_with("It does."), "{answered:?}");

        // Nothing is left to make room with, so that is the end of it.
        let telegram = telegram_mock_with_offer_ids(30);
        let (handles, sent, pause) =
            hold_in_full_chat(&telegram, first(Err(too_long())), NEARLY_FULL).await;
        let mut ready = VecDeque::new();
        let after = process(&handles, offer_press("/summary"), Some(pause), &mut ready).await;
        assert!(after.is_none());
        assert_eq!(texts_of(&ready), ["And then?"]);
        assert_eq!(requests(&sent), sent_so_far);
        let texts = sent_texts(&telegram);
        assert!(texts[2].contains("Tip: this message alone is too large"));
        assert_eq!(asked_with_buttons(&telegram).len(), 1);

        // A failure leaves the rest to the user.
        let telegram = telegram_mock_with_offer_ids(30);
        let mut answers = first(model_answer("It does.", 1_000, 10));
        answers[3] = Err(model_turn::TurnError::from("boom".to_string()));
        let (handles, sent, pause) = hold_in_full_chat(&telegram, answers, NEARLY_FULL).await;
        let press = offer_press("/summary");
        let after = process(&handles, press, Some(pause), &mut VecDeque::new()).await;
        assert_eq!(after.expect("the message waits").held_count(), 1);
        assert_eq!(requests(&sent), sent_so_far[..4]);
        let asked = asked_with_buttons(&telegram);
        assert!(asked[1].1.starts_with("This message still waits."));
        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert_eq!(room.summary.as_deref(), Some("- Notes."));
        assert_eq!(questions(&room.history), ["q4"]);
    }

    #[tokio::test]
    async fn a_plan_limit_on_the_answer_keeps_what_waits_on_its_timer() {
        let telegram = telegram_mock_with_offer_ids(30);
        let limit = model_turn::TurnError {
            usage_limit: true,
            ..model_turn::TurnError::from("limit".to_string())
        };
        let answers = vec![
            Err(too_long()),
            model_answer("- Notes.", 850_300, 400),
            Err(limit),
        ];
        let (handles, _, pause) = hold_in_full_chat(&telegram, answers, NEARLY_FULL).await;

        let press = offer_press("/summary");
        let after = process(&handles, press, Some(pause), &mut VecDeque::new()).await;

        let pause = after.expect("the message waits for the plan");
        assert!(pause.next_try().is_some());
        assert_eq!(pause.stopped.message_id, 7);
        assert_eq!(pause.held_count(), 1);
        assert_eq!(asked_with_buttons(&telegram).len(), 1);
    }

    #[tokio::test]
    async fn a_summary_that_used_its_requests_asks_before_it_makes_more() {
        let telegram = telegram_mock_with_offer_ids(30);
        let answers = vec![
            Err(too_long()),
            model_answer("- First.", 500_300, 400),
            model_answer("- Older.", 440_300, 400),
            Err(too_long()),
        ];
        let sizes = [500_000, 940_000, 990_000];
        let (handles, sent, pause) = hold_in_full_chat(&telegram, answers, &sizes).await;

        let mut ready = VecDeque::new();
        let after = process(&handles, offer_press("/summary"), Some(pause), &mut ready).await;

        assert_eq!(after.expect("the message waits").held_count(), 1);
        assert_eq!(
            requests(&sent),
            [
                "q1 q2 q3 > Will it fit?",
                "q1 > summary",
                "q2 > summary",
                "q3 > Will it fit?"
            ]
        );
        let asked = asked_with_buttons(&telegram);
        assert_eq!(asked.len(), 2);
        assert!(asked[1].1.starts_with("This chat has no room left"));
        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert_eq!(room.summary.as_deref(), Some("- Older."));
        assert_eq!(questions(&room.history), ["q3"]);
    }

    #[tokio::test]
    async fn only_a_refusal_that_the_chat_may_explain_is_asked_about() {
        let api = |status| {
            let message = "invalid argument".to_string();
            tellm_core::ProviderError::Api { status, message }
        };
        let nearly_full = 600_000;
        for (size, error, asks) in [
            (nearly_full, api(400), true),
            (nearly_full, api(413), true),
            (10_000, api(400), false),
            (nearly_full, api(500), false),
            (nearly_full, api(503), false),
            (nearly_full, api(429), false),
            (nearly_full, api(401), false),
            (
                nearly_full,
                tellm_core::ProviderError::Refusal("can't answer".into()),
                false,
            ),
        ] {
            let case = format!("{size} {error}");
            let telegram = telegram_mock_with_offer_ids(30);
            let (mut handles, sent) = scripted_handles(&telegram, vec![Err(error.into())]);
            handles.window =
                Arc::new(|_, _| Box::pin(async { Ok(Some(Window::shared(1_000_000))) }));
            fill_chat(&handles, &[size]).await;

            let message = new_message(7, "Hi");
            let pause = process(&handles, message, None, &mut VecDeque::new()).await;

            assert_eq!(pause.is_some(), asks, "{case}");
            let asked = asked_with_buttons(&telegram);
            assert_eq!(asked.len(), usize::from(asks), "{case}");
            if let Some((_, question, _)) = asked.first() {
                assert!(question.starts_with("Provider error: api error"), "{case}");
                assert!(question.contains("may have become too large"), "{case}");
            }
            assert_eq!(sent_texts(&telegram).len(), usize::from(!asks), "{case}");
            assert_eq!(sent.lock().unwrap().len(), 1, "{case}");
        }
    }

    #[tokio::test]
    async fn switching_to_chat_counts_the_retained_exchange_before_sending_to_ollama() {
        let telegram = telegram_mock_with_offer_ids(30);
        let provider = MockHttpServer::start(vec![completion(&"yes ".repeat(512), 1_950, 512)]);
        let mut handles = mock_handles(&telegram, &provider);
        handles.window = Arc::new(|_, _| Box::pin(async { Ok(Some(Window::cutting(4_096))) }));
        let mut ready = VecDeque::new();
        for (id, text) in [
            (1, "/mode message"),
            (2, &"a ".repeat(1_900)),
            (3, "/mode chat"),
        ] {
            assert!(
                process(&handles, new_message(id, text), None, &mut ready)
                    .await
                    .is_none()
            );
        }
        {
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!(room.settings.mode, ChatMode::Chat);
            assert_eq!(room.context_size(), None, "no running message-mode budget");
            assert_eq!(room.measured_size(), Some(2_462));
        }
        let question = new_message(4, &"b ".repeat(1_900));
        let pause = process(&handles, question, None, &mut ready).await;
        assert!(pause.is_some_and(|pause| pause.is_for_full_chat()));
        assert_eq!(provider.requests().len(), 1);
    }

    #[tokio::test]
    async fn a_chat_that_ollama_would_cut_asks_before_anything_is_sent() {
        let telegram = telegram_mock_with_offer_ids(30);
        let (mut handles, sent) = scripted_handles(&telegram, Vec::new());
        handles.window = Arc::new(|_, _| Box::pin(async { Ok(Some(Window::cutting(8_192))) }));
        fill_chat(&handles, &[3_000, 7_500]).await;
        let mut ready = VecDeque::new();

        let pause = process(&handles, new_message(7, "Hi"), None, &mut ready).await;

        assert!(pause.is_some_and(|pause| pause.is_for_full_chat()));
        let (_, question, _) = &asked_with_buttons(&telegram)[0];
        assert!(question.contains("Ollama loaded"), "{question}");
        assert!(sent.lock().unwrap().is_empty());

        // Making room in the chat can't help a message larger than the window.
        let long = "word ".repeat(9_000);
        let pause = process(&handles, new_message(8, &long), None, &mut ready).await;
        assert!(pause.is_none());
        assert_eq!(asked_with_buttons(&telegram).len(), 1);
        let texts = sent_texts(&telegram);
        assert!(texts[0].contains("this message on its own is too large"));
    }

    /// Handles whose chats are all reset while a local model is loaded for
    /// the `nth` time. It gets a window of 8,192 tokens.
    fn reset_during_load(handles: &mut RuntimeHandles, nth: u64) {
        let (rooms, loads) = (handles.rooms.clone(), AtomicU64::new(0));
        handles.window = Arc::new(move |_, _| {
            let resets = loads.fetch_add(1, Ordering::Relaxed) + 1 == nth;
            let rooms = rooms.clone();
            Box::pin(async move {
                if resets {
                    rooms.lock().await.reset_all_history();
                }
                Ok(Some(Window::cutting(8_192)))
            })
        });
    }

    #[tokio::test]
    async fn nothing_is_sent_after_a_reset_while_the_model_was_loaded() {
        let telegram = telegram_mock();
        let (mut handles, sent) = scripted_handles(&telegram, Vec::new());
        fill_chat(&handles, &[100, 200]).await;
        reset_during_load(&mut handles, 1);

        let message = new_message(7, "Hi");
        let pause = process(&handles, message, None, &mut VecDeque::new()).await;

        assert!(pause.is_none());
        assert!(sent.lock().unwrap().is_empty());
        assert!(sent_texts(&telegram).is_empty());
    }

    #[tokio::test]
    async fn a_reset_chat_is_not_asked_about_a_message_from_before() {
        let telegram = telegram_mock_with_offer_ids(30);
        let (mut handles, _) = scripted_handles(&telegram, Vec::new());
        fill_chat(&handles, &[3_000, 7_500]).await;
        reset_during_load(&mut handles, 2);
        let mut ready = VecDeque::new();

        let pause = process(&handles, new_message(7, "Hi"), None, &mut ready).await;

        assert!(asked_with_buttons(&telegram).is_empty());
        let next = new_message(8, "/status");
        assert!(process(&handles, next, pause, &mut ready).await.is_none());
        let texts = sent_texts(&telegram);
        assert!(
            texts[1].contains("the message that stopped was dropped"),
            "{texts:?}"
        );
    }

    #[tokio::test]
    async fn the_notes_of_a_summary_can_leave_a_message_no_room() {
        let telegram = telegram_mock_with_offer_ids(30);
        let answers = vec![model_answer("It does.", 5_000, 10)];
        let (mut handles, sent) = scripted_handles(&telegram, answers);
        handles.window = Arc::new(|_, _| Box::pin(async { Ok(Some(Window::cutting(8_192))) }));
        {
            let mut rooms = handles.rooms.lock().await;
            let room = rooms.get_or_default(42);
            room.summary = Some("note ".repeat(1_500));
            room.awaits_first_turn = true;
        }
        let mut ready = VecDeque::new();

        let message = new_message(7, &"word ".repeat(3_000));
        let pause = process(&handles, message, None, &mut ready).await;

        assert!(pause.is_some(), "the message waits");
        let (_, question, buttons) = &asked_with_buttons(&telegram)[0];
        assert!(question.contains("Ollama loaded"), "{question}");
        assert!(question.contains(summary::ONLY_NOTES), "{question}");
        assert_eq!(buttons, &["/new answer", "/summary later"]);

        let typed = new_message(8, "/summary");
        let pause = process(&handles, typed, pause, &mut ready).await;
        assert!(pause.is_some(), "it still waits");
        assert_eq!(sent_texts(&telegram), [summary::NOTHING_NEW_TO_SUMMARIZE]);
        assert!(sent.lock().unwrap().is_empty());

        assert_eq!(asked_with_buttons(&telegram).len(), 1, "its buttons work");
        let press = offer_press("/new answer");
        assert!(process(&handles, press, pause, &mut ready).await.is_none());
        let sent = sent.lock().unwrap();
        assert_eq!((sent.len(), &sent[0].1.system), (1, &None));
    }

    #[tokio::test]
    async fn notes_that_leave_the_waiting_message_no_room_end_the_summary() {
        let telegram = telegram_mock_with_offer_ids(30);
        let notes = "note ".repeat(1_500);
        let (mut handles, sent) =
            scripted_handles(&telegram, vec![model_answer(&notes, 6_000, 1_500)]);
        handles.window = Arc::new(|_, _| Box::pin(async { Ok(Some(Window::cutting(8_192))) }));
        fill_chat_with_questions(&handles, &[6_000]).await;
        let mut ready = VecDeque::new();
        let message = new_message(7, &"word ".repeat(2_200));
        let pause = process(&handles, message, None, &mut ready).await;

        let pause = process(&handles, offer_press("/summary"), pause, &mut ready).await;

        assert!(pause.is_some(), "the message waits");
        assert_eq!(requests(&sent), ["q1 > summary"]);
        let texts = sent_texts(&telegram);
        assert_eq!(texts.len(), 1, "{texts:?}");
        assert!(texts[0].starts_with("Summary carried into a new chat:"));
        let asked = asked_with_buttons(&telegram);
        assert_eq!((asked.len(), asked[1].2.len()), (2, 2));
        assert!(asked[1].1.starts_with("This chat has no room left"));
        assert!(asked[1].1.contains(summary::ONLY_NOTES));
    }

    #[tokio::test]
    async fn a_message_that_is_too_large_without_the_chat_gets_no_question() {
        let long = "word ".repeat(9_000);
        for (sizes, message) in [(&[][..], "Hi"), (&[7_500][..], long.as_str())] {
            let telegram = telegram_mock_with_offer_ids(30);
            let (mut handles, _) = scripted_handles(&telegram, vec![Err(too_long())]);
            handles.window = Arc::new(|_, _| Box::pin(async { Ok(Some(Window::shared(8_192))) }));
            fill_chat(&handles, sizes).await;

            let message = new_message(7, message);
            let pause = process(&handles, message, None, &mut VecDeque::new()).await;

            assert!(pause.is_none());
            assert!(asked_with_buttons(&telegram).is_empty());
            let texts = sent_texts(&telegram);
            assert!(texts[0].contains("Tip: this message alone is too large"));
        }
    }

    #[tokio::test]
    async fn starting_over_drops_what_waits_and_another_model_answers_it() {
        let telegram = telegram_mock_with_offer_ids(30);
        let (handles, sent, pause) =
            hold_in_full_chat(&telegram, vec![Err(too_long())], NEARLY_FULL).await;
        let mut ready = VecDeque::new();
        let after = process(&handles, new_message(9, "/new"), Some(pause), &mut ready).await;
        assert!(after.is_none() && ready.is_empty());
        assert_eq!(
            sent_texts(&telegram),
            [
                "Started a new chat.",
                "New conversation, so the message that stopped and 1 later message were dropped."
            ]
        );
        assert_eq!(sent.lock().unwrap().len(), 1);

        let telegram = telegram_mock_with_offer_ids(30);
        let (handles, _, pause) =
            hold_in_full_chat(&telegram, vec![Err(too_long())], NEARLY_FULL).await;
        {
            let mut config = handles.config.lock().await;
            let local = config.models["local"].clone();
            config.models.insert("neon".to_string(), local);
        }
        let switch = new_message(9, "/model neon");
        let after = process(&handles, switch, Some(pause), &mut ready).await;
        assert!(after.is_none());
        assert_eq!(texts_of(&ready), ["Will it fit?", "And then?"]);
        let texts = sent_texts(&telegram);
        assert!(texts[1].starts_with("neon answers the message that waited."));
        let rooms = handles.rooms.lock().await;
        assert!(rooms.get(42).unwrap().history.is_empty());
    }

    #[tokio::test]
    async fn a_question_that_cannot_carry_buttons_names_the_commands() {
        let telegram = MockHttpServer::start_with(|request| {
            let (status, answer) = match request.path.ends_with("/sendMessage") {
                true => (
                    400,
                    serde_json::json!({
                        "ok": false,
                        "error_code": 400,
                        "description": "Bad Request: inline keyboard expected"
                    }),
                ),
                false => (200, serde_json::json!({ "ok": true, "result": {} })),
            };
            MockResponse::json(status, answer)
        });
        let answers = vec![
            Err(too_long()),
            model_answer("- Notes.", 850_300, 400),
            model_answer("It does.", 141_000, 10),
        ];
        let (handles, _, pause) = hold_in_full_chat(&telegram, answers, NEARLY_FULL).await;
        let (reply_to, question) = &sent_replies(&telegram)[0];
        assert_eq!(*reply_to, 7);
        assert!(question.contains("\n/summary: turns the older part"));
        assert!(question.contains("/new: starts a new chat without this message."));
        assert!(!question.contains("/summary later") && !question.contains("/new answer"));

        let mut ready = VecDeque::new();
        let typed = new_message(9, "/summary");
        let after = process(&handles, typed, Some(pause), &mut ready).await;
        assert!(after.is_none());
        assert_eq!(texts_of(&ready), ["And then?"]);
        let answer = sent_replies(&telegram).pop().unwrap();
        assert!(answer.1.starts_with("It does."), "{answer:?}");
    }

    #[tokio::test]
    async fn the_question_replaces_an_open_offer_and_names_what_a_summary_leaves_out() {
        let telegram = telegram_mock_with_offer_ids(30);
        let (mut handles, _) = scripted_handles(&telegram, vec![Err(too_long())]);
        handles.window = Arc::new(|_, _| Box::pin(async { Ok(Some(Window::shared(1_000_000))) }));
        fill_chat_with_questions(&handles, &[5_000, 995_000, 999_000]).await;
        handles
            .rooms
            .lock()
            .await
            .get_mut(42)
            .unwrap()
            .summary_offer = SummaryOffer::Open {
            chat_id: 42,
            message_id: 12,
        };

        let message = new_message(7, "Will it fit?");
        let pause = process(&handles, message, None, &mut VecDeque::new()).await;

        assert!(pause.is_some());
        let removed = &request_bodies(&telegram, "editMessageReplyMarkup")[0];
        assert_eq!(removed["message_id"], 12);
        let (_, question, buttons) = &asked_with_buttons(&telegram)[0];
        assert!(question.contains("no room for an earlier message (“q2”)"));
        assert_eq!(buttons.len(), 3);
    }

    #[tokio::test]
    async fn a_chat_that_no_summary_can_shrink_offers_only_the_other_choices() {
        for (window, sizes) in [
            (Window::shared(1_000_000), &[995_000][..]),
            (Window::cutting(4_096), &[8_000, 13_500]),
        ] {
            let telegram = telegram_mock_with_offer_ids(30);
            let (mut handles, _) = scripted_handles(&telegram, vec![Err(too_long())]);
            handles.window = Arc::new(move |_, _| Box::pin(async move { Ok(Some(window)) }));
            fill_chat_with_questions(&handles, sizes).await;

            let message = new_message(7, "Will it fit?");
            let pause = process(&handles, message, None, &mut VecDeque::new()).await;

            assert!(pause.is_some());
            let (_, question, buttons) = &asked_with_buttons(&telegram)[0];
            assert!(question.contains("A summary can't make room"), "{question}");
            assert_eq!(buttons, &["/new answer", "/summary later"]);
        }
    }

    #[tokio::test]
    async fn a_full_chat_waits_for_the_user_and_then_answers_in_order() {
        let telegram = telegram_mock_with_offer_ids(30);
        let answers = vec![
            Err(too_long()),
            model_answer("- Notes.", 850_300, 400),
            model_answer("First.", 141_000, 10),
            model_answer("Second.", 142_000, 10),
            model_answer("Third.", 143_000, 10),
        ];
        let (mut handles, sent) = scripted_handles(&telegram, answers);
        handles.worker_hooks =
            WorkerTestHooks::with_timeouts(Duration::from_millis(20), Duration::from_millis(20));
        fill_chat(&handles, NEARLY_FULL).await;
        let worker = spawn_chat_worker(42, handles.clone(), None, Vec::new(), None);
        let send = |message| worker.inbox.try_enqueue(message).ok().unwrap();
        let until = |done: &'static str, condition: Box<dyn Fn() -> bool>| async move {
            timeout(Duration::from_secs(3), async {
                while !condition() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect(done);
        };
        let telegram = Arc::new(telegram);
        let texts_reach = |count: usize| {
            let telegram = Arc::clone(&telegram);
            Box::new(move || sent_texts(&telegram).len() >= count)
        };

        send(new_message(7, "one"));
        let asked = {
            let telegram = Arc::clone(&telegram);
            Box::new(move || asked_with_buttons(&telegram).len() == 1)
        };
        until("the question", asked).await;
        send(new_message(8, "/etc/hosts: what is this?"));
        until("the notice", texts_reach(1)).await;
        send(new_message(9, "three"));
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(sent.lock().unwrap().len(), 1, "nothing is sent unasked");

        send(offer_press("/summary"));
        until("three answers", texts_reach(5)).await;
        worker.handle.abort();
        let sent = requests(&sent);
        assert_eq!(
            sent[2..],
            ["q4 > one", "q4 > /etc/hosts: what is this?", "q4 > three"]
        );
    }

    #[tokio::test]
    async fn a_plan_chat_keeps_history_above_the_api_budget_until_a_manual_summary() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let (mut handles, _, sent) = plan_handles(&telegram, &provider).await;
        let log = Arc::clone(&sent);
        handles.dispatch = Arc::new(move |model, request, _| {
            log.lock().unwrap().push((model.model_name, request));
            Box::pin(async {
                Ok(main_reply(
                    "Answer",
                    serde_json::json!({"turn": 1}),
                    160_000,
                    500,
                    &[],
                ))
            })
        });
        let cancelled = AtomicBool::new(false);
        for text in ["first", "second", "/cost", "/summary"] {
            handle_allowed_message(42, text_message(text), &handles, &cancelled)
                .await
                .unwrap();
        }
        let calls = sent.lock().unwrap().clone();
        assert_eq!(calls.len(), 3);
        assert_eq!(
            calls[1].1.history,
            shared(vec![serde_json::json!({"turn": 1})])
        );
        assert_eq!(
            calls[2].1.history,
            shared(vec![serde_json::json!({"turn": 1})]),
            "the summary covers the older turn"
        );
        let texts = sent_texts(&telegram);
        assert_eq!(texts.len(), 3, "{texts:?}");
        let summaries = request_bodies(&telegram, "sendMessage");
        let detail = summaries[0]["text"].as_str().unwrap();
        assert!(
            texts[1].contains("This chat · 320k in · 1k out"),
            "{texts:?}"
        );
        assert!(
            detail.contains("Last context estimate ≈ 160.5k tokens"),
            "{detail}"
        );
        assert!(detail.contains("[models.plan.price]"), "{detail}");
        assert!(
            texts[2].contains("This chat · 480k in · 1.5k out"),
            "{texts:?}"
        );
        for text in texts.iter().map(String::as_str).chain([detail]) {
            assert!(
                !text.contains("150k") && !text.contains("no price set") && !text.contains('$'),
                "{text}"
            );
        }
        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert_eq!(room.summary.as_deref(), Some("Answer"));
        assert_eq!(room.cost, cost::ChatCost::default());
    }

    #[tokio::test]
    async fn a_usage_limit_pauses_the_chat_and_a_later_try_answers_what_waited() {
        let telegram = MockHttpServer::start(
            (0..40)
                .map(|_| MockResponse::json(200, serde_json::json!({ "ok": true, "result": true })))
                .collect(),
        );
        let provider = MockHttpServer::start(Vec::new());
        let (handles, limited, sent) = plan_handles(&telegram, &provider).await;
        let cancelled = AtomicBool::new(false);
        let mut ready = VecDeque::new();

        let first = text_message("first");
        let mut pause = process_message(42, first, None, &handles, &cancelled, &mut ready)
            .await
            .expect("the limit pauses the chat");
        let texts = sent_texts(&telegram);
        assert_eq!(texts.len(), 1, "one notice, no error reply: {texts:?}");
        assert!(
            texts[0].starts_with("ChatGPT plan usage limit reached at "),
            "{texts:?}"
        );

        assert!(!pause::runs_while_paused(
            &text_message("second"),
            handles.bot()
        ));
        assert!(pause.hold(text_message("second")).is_some());
        assert!(pause.hold(text_message("third")).is_none());

        let pause = try_paused_message(42, pause, &handles, &cancelled, &mut ready)
            .await
            .expect("still limited, so still paused");
        assert_eq!(sent_texts(&telegram).len(), 1, "a failed try stays quiet");

        limited.store(false, Ordering::Release);
        let resumed = try_paused_message(42, pause, &handles, &cancelled, &mut ready).await;
        assert!(resumed.is_none());
        let texts = sent_texts(&telegram);
        assert!(
            texts[1].contains("gpt-6.3-astra answers: first"),
            "{texts:?}"
        );
        assert!(
            texts[2].contains("The 2 messages sent meanwhile"),
            "{texts:?}"
        );
        let waiting: Vec<_> = ready.iter().map(|m| m.text.clone().unwrap()).collect();
        assert_eq!(waiting, ["second", "third"]);
        assert_eq!(
            asked(&sent),
            [
                ("gpt-6.3-astra".to_string(), "first".to_string()),
                ("gpt-6.3-astra".to_string(), "first".to_string()),
                ("gpt-6.3-astra".to_string(), "first".to_string()),
            ]
        );
    }

    async fn pause_with_waiting_message(handles: &RuntimeHandles) -> pause::Pause {
        let first = text_message("first");
        let cancelled = AtomicBool::new(false);
        let mut pause = process_message(42, first, None, handles, &cancelled, &mut VecDeque::new())
            .await
            .expect("the limit pauses the chat");
        pause.hold(text_message("waiting"));
        pause
    }

    #[tokio::test]
    async fn temporary_failures_during_a_plan_retry_keep_the_queue_until_a_real_answer() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start_stalled();
        let (mut handles, limited, _) = plan_handles(&telegram, &provider).await;
        let cancelled = AtomicBool::new(false);
        let mut ready = VecDeque::new();
        let pause = pause_with_waiting_message(&handles).await;

        let working = handles.dispatch.clone();
        let url = provider.base_url().to_string();
        handles.dispatch = Arc::new(move |_, _, _| {
            let request = reqwest::Client::builder()
                .no_proxy()
                .build()
                .unwrap()
                .get(&url)
                .timeout(Duration::from_millis(50));
            Box::pin(async move {
                let error = request.send().await.unwrap_err();
                assert!(error.is_timeout());
                Err(tellm_core::ProviderError::Http(error).into())
            })
        });
        let pause = try_paused_message(42, pause, &handles, &cancelled, &mut ready)
            .await
            .expect("a transport failure cannot establish that the plan is back");
        handles.dispatch = Arc::new(|_, _, _| {
            Box::pin(async {
                Err(tellm_core::ProviderError::Api {
                    status: 503,
                    message: "service unavailable".into(),
                }
                .into())
            })
        });
        let pause = try_paused_message(42, pause, &handles, &cancelled, &mut ready)
            .await
            .expect("a temporary service failure also waits");
        assert_eq!(sent_texts(&telegram).len(), 1);
        assert!(ready.is_empty());
        assert_eq!(pause.held_count(), 1);

        limited.store(false, Ordering::Release);
        handles.dispatch = working;
        assert!(
            try_paused_message(42, pause, &handles, &cancelled, &mut ready)
                .await
                .is_none()
        );
        let texts = sent_texts(&telegram);
        assert!(texts[1].contains("answers: first"), "{texts:?}");
        assert!(texts[2].contains("usage is back"), "{texts:?}");
        assert_eq!(ready.pop_front().unwrap().text.as_deref(), Some("waiting"));
    }

    #[tokio::test]
    async fn a_permanent_retry_error_is_reported_without_claiming_recovery() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let (mut handles, _, _) = plan_handles(&telegram, &provider).await;
        let cancelled = AtomicBool::new(false);
        let mut ready = VecDeque::new();
        let pause = pause_with_waiting_message(&handles).await;
        handles.dispatch = Arc::new(|_, _, _| {
            Box::pin(async {
                Err(tellm_core::ProviderError::Refusal("can't answer".into()).into())
            })
        });
        assert!(
            try_paused_message(42, pause, &handles, &cancelled, &mut ready)
                .await
                .is_none()
        );
        let texts = sent_texts(&telegram);
        assert_eq!(texts.len(), 2, "{texts:?}");
        assert!(texts[1].contains("can't answer"), "{texts:?}");
        assert_eq!(ready.pop_front().unwrap().text.as_deref(), Some("waiting"));
    }

    #[tokio::test]
    async fn a_reset_during_a_retry_discards_the_reply_and_the_old_queue() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let (mut handles, _, _) = plan_handles(&telegram, &provider).await;
        let cancelled = AtomicBool::new(false);
        let mut ready = VecDeque::new();
        let pause = pause_with_waiting_message(&handles).await;
        let rooms = handles.rooms.clone();
        handles.dispatch = Arc::new(move |_, _, _| {
            let rooms = rooms.clone();
            Box::pin(async move {
                rooms.lock().await.reset_all_history();
                Ok(ChatResponse {
                    text: "obsolete".to_string(),
                    ..ChatResponse::default()
                })
            })
        });
        assert!(
            try_paused_message(42, pause, &handles, &cancelled, &mut ready)
                .await
                .is_none()
        );
        let texts = sent_texts(&telegram);
        assert_eq!(texts.len(), 2, "{texts:?}");
        assert!(
            texts[1].contains("and 1 later message were dropped"),
            "{texts:?}"
        );
        assert!(ready.is_empty());
    }

    #[tokio::test]
    async fn switching_models_while_paused_answers_the_stopped_message_and_drops_the_rest() {
        let telegram = MockHttpServer::start(
            (0..40)
                .map(|_| MockResponse::json(200, serde_json::json!({ "ok": true, "result": true })))
                .collect(),
        );
        let provider = MockHttpServer::start(Vec::new());
        let (handles, _limited, _sent) = plan_handles(&telegram, &provider).await;
        let cancelled = AtomicBool::new(false);
        let mut ready = VecDeque::new();

        let first = text_message("first");
        let mut pause = process_message(42, first, None, &handles, &cancelled, &mut ready)
            .await
            .unwrap();
        pause.hold(text_message("second"));

        let switch = text_message("/model neon");
        assert!(pause::runs_while_paused(&switch, handles.bot()));
        let after =
            process_message(42, switch, Some(pause), &handles, &cancelled, &mut ready).await;

        assert!(after.is_none(), "the switch ends the pause");
        let waiting: Vec<_> = ready.iter().map(|m| m.text.clone().unwrap()).collect();
        assert_eq!(waiting, ["first"], "only the stopped message goes on");
        let texts = sent_texts(&telegram);
        assert!(
            texts
                .last()
                .unwrap()
                .contains("neon answers the message that stopped")
                && texts.last().unwrap().contains("was dropped"),
            "{texts:?}"
        );
    }

    #[tokio::test]
    async fn a_terminal_reset_retires_the_pause_before_the_next_message() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let (handles, limited, sent) = plan_handles(&telegram, &provider).await;
        let worker = spawn_chat_worker(42, handles.clone(), None, Vec::new(), None);
        let send_and_wait = |text, replies| {
            let inbox = &worker.inbox;
            let telegram = &telegram;
            async move {
                inbox.try_enqueue(text_message(text)).ok().unwrap();
                timeout(Duration::from_secs(3), async {
                    while sent_texts(telegram).len() < replies {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                })
                .await
                .expect("the worker should reply without waiting for the retry timer");
            }
        };
        send_and_wait("before reset", 1).await;
        send_and_wait("waiting", 2).await;
        handles.rooms.lock().await.reset_all_history();
        limited.store(false, Ordering::Release);
        send_and_wait("after reset", 4).await;
        worker.handle.abort();

        let texts = sent_texts(&telegram);
        assert!(
            texts[2].contains("and 1 later message were dropped"),
            "{texts:?}"
        );
        assert!(texts[3].contains("answers: after reset"), "{texts:?}");
        assert_eq!(asked(&sent).len(), 2);
    }

    #[tokio::test]
    async fn a_summary_while_paused_keeps_what_waits() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(Vec::new());
        let (handles, limited, _) = plan_handles(&telegram, &provider).await;
        let cancelled = AtomicBool::new(false);
        let mut ready = VecDeque::new();
        {
            let mut rooms = handles.rooms.lock().await;
            let turn = vec![serde_json::json!({ "turn": 1 })];
            rooms
                .get_or_default(42)
                .append_turn(WireFormat::Responses, turn);
        }
        let pause = pause_with_waiting_message(&handles).await;

        limited.store(false, Ordering::Release);
        let summary = text_message("/summary");
        let pause =
            process_message(42, summary, Some(pause), &handles, &cancelled, &mut ready).await;

        let texts = sent_texts(&telegram);
        assert!(texts[1].starts_with("Summary carried"), "{texts:?}");
        assert_eq!(texts.len(), 2, "nothing was dropped: {texts:?}");
        let pause = pause.expect("the stopped message still waits for its next try");
        assert_eq!(pause.held_count(), 1);
        assert!(
            try_paused_message(42, pause, &handles, &cancelled, &mut ready)
                .await
                .is_none()
        );
        let texts = sent_texts(&telegram);
        assert!(texts[2].contains("answers: first"), "{texts:?}");
        assert_eq!(ready.pop_front().unwrap().text.as_deref(), Some("waiting"));
    }

    #[tokio::test]
    async fn a_new_conversation_while_paused_drops_everything() {
        let telegram = MockHttpServer::start(
            (0..40)
                .map(|_| MockResponse::json(200, serde_json::json!({ "ok": true, "result": true })))
                .collect(),
        );
        let provider = MockHttpServer::start(Vec::new());
        let (handles, _limited, _sent) = plan_handles(&telegram, &provider).await;
        let cancelled = AtomicBool::new(false);
        let mut ready = VecDeque::new();

        let first = text_message("first");
        let mut pause = process_message(42, first, None, &handles, &cancelled, &mut ready)
            .await
            .unwrap();
        pause.hold(text_message("second"));

        let new = text_message("/new");
        let after = process_message(42, new, Some(pause), &handles, &cancelled, &mut ready).await;

        assert!(after.is_none());
        assert!(ready.is_empty());
        let texts = sent_texts(&telegram);
        assert!(
            texts
                .last()
                .unwrap()
                .contains("and 1 later message were dropped"),
            "{texts:?}"
        );
    }

    fn telegram_config(chat_ids: &[i64], owners: &[i64]) -> tellm_config::TelegramConfig {
        let mut telegram = tellm_config::TelegramConfig {
            owner_user_ids: owners.to_vec(),
            ..Default::default()
        };
        for chat_id in chat_ids {
            telegram.allow(*chat_id);
        }
        telegram
    }

    type SentRequests = Arc<StdMutex<Vec<(String, ChatRequest)>>>;

    /// Handles whose default model "astra" has "sol" as its research model,
    /// with web search on in chat 42. Requests go to a scripted dispatcher:
    /// astra answers from `main_replies` in order, sol with findings for
    /// its brief.
    async fn research_handles(
        telegram: &MockHttpServer,
        main_replies: Vec<ChatResponse>,
    ) -> (RuntimeHandles, SentRequests) {
        let provider = MockHttpServer::start(Vec::new());
        let mut handles = mock_handles(telegram, &provider);
        let mut astra = test_model(WireFormat::Responses);
        astra.model_name = "gpt-6.2-astra".to_string();
        astra.researcher = Some("sol".to_string());
        astra.price = Some(tellm_config::ModelPrice {
            input: 8.0,
            cached_input: Some(0.4),
            cache_write: None,
            output: 40.0,
            web_search: Some(10.0),
            long_context: None,
        });
        let mut sol = test_model(WireFormat::Responses);
        sol.model_name = "gpt-6.2-sol".to_string();
        sol.thinking = tellm_core::ThinkingLevel::Medium;
        sol.price = Some(tellm_config::ModelPrice {
            input: 2.0,
            cached_input: Some(0.10),
            cache_write: Some(2.5),
            output: 10.0,
            web_search: Some(10.0),
            long_context: None,
        });
        {
            let mut config = handles.config.lock().await;
            config.default_model = "astra".to_string();
            config.models =
                BTreeMap::from([("astra".to_string(), astra), ("sol".to_string(), sol)]);
        }
        handles
            .rooms
            .lock()
            .await
            .get_or_default(42)
            .set_web_search(true);

        let sent: SentRequests = Arc::default();
        let replies = Arc::new(StdMutex::new(main_replies.into_iter()));
        let log = Arc::clone(&sent);
        handles.dispatch = Arc::new(move |model: ModelConfig, request: ChatRequest, _| {
            log.lock()
                .unwrap()
                .push((model.model_name.clone(), request.clone()));
            let replies = Arc::clone(&replies);
            Box::pin(async move {
                if model.model_name == "gpt-6.2-sol" {
                    return Ok(ChatResponse {
                        text: "The rate is fixed at 1.95583.".to_string(),
                        usage: Some(tellm_core::Usage {
                            input_tokens: 500,
                            output_tokens: 200,
                            web_searches: 2,
                            ..tellm_core::Usage::default()
                        }),
                        ..ChatResponse::default()
                    });
                }
                Ok(replies.lock().unwrap().next().expect("a scripted reply"))
            })
        });
        (handles, sent)
    }

    fn main_reply(
        text: &str,
        item: serde_json::Value,
        input_tokens: u64,
        output_tokens: u64,
        calls: &[&str],
    ) -> ChatResponse {
        ChatResponse {
            text: text.to_string(),
            turn_items: vec![item],
            usage: Some(tellm_core::Usage {
                input_tokens,
                output_tokens,
                ..tellm_core::Usage::default()
            }),
            research_calls: calls
                .iter()
                .enumerate()
                .map(|(index, brief)| tellm_core::research::ResearchCall {
                    call_id: format!("call_{index}"),
                    brief: Some(brief.to_string()),
                })
                .collect(),
            ..ChatResponse::default()
        }
    }

    #[tokio::test]
    async fn a_research_turn_is_stored_as_one_turn_and_billed_with_its_research() {
        let telegram = telegram_mock();
        let (handles, sent) = research_handles(
            &telegram,
            vec![
                main_reply(
                    "",
                    serde_json::json!({"round": 0}),
                    1_000,
                    100,
                    &["EUR to BGN rate today"],
                ),
                main_reply(
                    "It's 1.95583.",
                    serde_json::json!({"round": 1}),
                    2_000,
                    50,
                    &[],
                ),
            ],
        )
        .await;

        handle_model_message(
            42,
            text_message("What's the rate?"),
            &handles,
            &AtomicBool::new(false),
        )
        .await
        .unwrap();

        let sent = sent.lock().unwrap().clone();
        let models: Vec<&str> = sent.iter().map(|(model, _)| model.as_str()).collect();
        assert_eq!(
            models,
            vec!["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.2-astra"]
        );
        assert!(sent[0].1.research && !sent[0].1.web_search);
        // The research model gets the brief, not the room's role or history.
        assert_eq!(sent[1].1.system.as_deref(), Some(research::RESEARCH_SYSTEM));
        assert!(sent[1].1.history.is_empty());
        assert_eq!(sent[1].1.thinking, tellm_core::ThinkingLevel::Medium);

        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert_eq!(
            room.history,
            shared(vec![
                serde_json::json!({"round": 0}),
                serde_json::json!({"round": 1})
            ])
        );
        assert_eq!(room.turn_count(), 1, "one turn across both requests");
        assert_eq!(room.context_tokens, Some(2_050), "the last request's size");
        assert_eq!(room.cost.research_calls, 1);
        assert_eq!(room.cost.research_searches, 2);
        drop(rooms);

        // Astra: 3,000 in and 150 out = $0.030. Sol: 500 in, 200 out and two
        // searches = $0.023.
        assert_eq!(
            sent_texts(&telegram),
            vec![
                "It's 1.95583.\n\nCost ≈ $0.053 (2 searches, research ≈ $0.023) · \
                 this chat ≈ $0.053 · 2k of 150k tokens"
                    .to_string()
            ]
        );
    }

    #[tokio::test]
    async fn an_empty_answer_after_a_refused_research_call_keeps_the_chat_and_counts_both_requests()
    {
        let telegram = telegram_mock();
        let (handles, sent) = research_handles(
            &telegram,
            vec![
                main_reply(
                    "Let me check the prices first.",
                    serde_json::json!({"round": 0}),
                    1_000,
                    20,
                    &["prices"],
                ),
                main_reply(" ", serde_json::json!({"round": 1}), 1_100, 10, &[]),
            ],
        )
        .await;
        let history = compat_turn("I move in May.", "Understood.");
        handles
            .rooms
            .lock()
            .await
            .get_or_default(42)
            .append_turn(WireFormat::Responses, history);
        let end = summarize(&handles, &AtomicBool::new(false)).await;
        assert_eq!(end, SummaryEnd::Failed);
        assert_eq!(sent.lock().unwrap().len(), 2);
        let rooms = handles.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert_eq!(questions(&room.history), ["I move in May."]);
        assert_eq!(room.summary, None);
        assert_eq!(
            (room.cost.input_tokens, room.cost.output_tokens),
            (2_100, 30)
        );
    }

    #[tokio::test]
    async fn a_summary_in_a_research_room_never_reaches_the_research_model() {
        let telegram = telegram_mock();
        let (handles, sent) = research_handles(
            &telegram,
            vec![
                main_reply(
                    "Checking.",
                    serde_json::json!({"round": 0}),
                    1_000,
                    10,
                    &["x"],
                ),
                main_reply("- Notes.", serde_json::json!({"round": 1}), 1_100, 20, &[]),
            ],
        )
        .await;
        handles.rooms.lock().await.get_or_default(42).append_turn(
            WireFormat::Responses,
            vec![serde_json::json!({ "role": "user", "content": "I move in May." })],
        );

        handle_command(
            42,
            CommandAction::SummarizeChat,
            None,
            &handles,
            &AtomicBool::new(false),
        )
        .await
        .unwrap();

        let sent = sent.lock().unwrap().clone();
        assert!(sent.iter().all(|(model, _)| model == "gpt-6.2-astra"));
        assert_eq!(sent.len(), 2);
        assert!(sent[0].1.research, "the tool list stays the conversation's");
        assert_eq!(
            sent[1].1.research_results[0].output,
            research::NOT_WHILE_SUMMARIZING
        );
        let rooms = handles.rooms.lock().await;
        assert_eq!(rooms.get(42).unwrap().summary.as_deref(), Some("- Notes."));
    }

    #[tokio::test]
    async fn web_search_status_names_the_research_model() {
        let telegram = telegram_mock();
        let (handles, _sent) = research_handles(&telegram, Vec::new()).await;

        for action in [
            CommandAction::ShowWebSearch { enabled: true },
            CommandAction::SetWebSearch { enabled: false },
            CommandAction::SetWebSearch { enabled: true },
        ] {
            handle_command(42, action, None, &handles, &AtomicBool::new(false))
                .await
                .unwrap();
        }

        assert_eq!(
            sent_texts(&telegram),
            vec![
                "Web search: on (research by sol).".to_string(),
                "Web search set to off.".to_string(),
                "Web search set to on (research by sol).".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn reaping_handoff_preserves_usage_pause_order_and_no_early_retry() {
        let telegram = telegram_mock_with_offer_ids(30);
        let provider = MockHttpServer::start(Vec::new());
        let (mut handles, limited, sent) = plan_handles(&telegram, &provider).await;
        handles.worker_hooks =
            WorkerTestHooks::with_timeouts(Duration::from_millis(20), Duration::from_millis(200));

        let dispatch_barrier = TestBarrier::new();
        let dispatch_barrier_clone = Arc::clone(&dispatch_barrier);
        let base_dispatch = handles.dispatch.clone();
        let first_old = Arc::new(AtomicBool::new(true));
        handles.dispatch = Arc::new(move |model, request, reset| {
            let is_old = request
                .input
                .iter()
                .any(|part| matches!(part, ContentPart::Text { text } if text == "old"));
            let block = is_old && first_old.swap(false, Ordering::AcqRel);
            let barrier = Arc::clone(&dispatch_barrier_clone);
            let base = base_dispatch.clone();
            Box::pin(async move {
                if block {
                    barrier.arrive_and_wait().await;
                }
                base(model, request, reset).await
            })
        });

        let mut dispatchers = BTreeMap::new();
        // Start the worker with an immediate command so it goes idle afterward.
        let idle_barrier = TestBarrier::new();
        handles
            .worker_hooks
            .arm_before_idle_close(Arc::clone(&idle_barrier));
        send_to_chat_worker(42, text_message("/id"), &handles, &mut dispatchers);
        timeout(Duration::from_secs(2), idle_barrier.wait_until_arrived())
            .await
            .expect("worker should reach idle close barrier");

        // Enqueue "old" at the barrier between idle timeout and close, then allow retirement.
        send_to_chat_worker(42, text_message("old"), &handles, &mut dispatchers);
        idle_barrier.release();

        // Hold "old"'s mock dispatch open and enqueue two more messages.
        timeout(
            Duration::from_secs(2),
            dispatch_barrier.wait_until_arrived(),
        )
        .await
        .expect("old message should enter dispatch");
        send_to_chat_worker(42, text_message("later-1"), &handles, &mut dispatchers);
        send_to_chat_worker(42, text_message("later-2"), &handles, &mut dispatchers);

        // Let "old" fail with ChatGPT UsageLimit.
        dispatch_barrier.release();

        // Wait until the pause + waiting notices are delivered, staying well
        // before the 200ms retry timer: there must be NO early provider retry!
        timeout(Duration::from_secs(2), async {
            while sent_texts(&telegram).len() < 3 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("paused and waiting notices should be sent");
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(
            asked(&sent),
            vec![("gpt-6.3-astra".to_string(), "old".to_string())],
            "later messages must not trigger an early provider dispatch while paused"
        );

        // Now clear the limit so the scheduled retry recovers and drains in order.
        limited.store(false, Ordering::Release);
        timeout(Duration::from_secs(3), async {
            while asked(&sent).len() < 4 || sent_texts(&telegram).len() < 7 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("stopped turn and both later messages should finish in order");

        assert_eq!(
            asked(&sent),
            vec![
                ("gpt-6.3-astra".to_string(), "old".to_string()),
                ("gpt-6.3-astra".to_string(), "old".to_string()),
                ("gpt-6.3-astra".to_string(), "later-1".to_string()),
                ("gpt-6.3-astra".to_string(), "later-2".to_string()),
            ]
        );
        stop_chat_workers(dispatchers, &handles.workers).await;
    }

    #[tokio::test]
    async fn reaping_handoff_usage_pause_handles_reset_cleanly() {
        let telegram = telegram_mock_with_offer_ids(30);
        let provider = MockHttpServer::start(Vec::new());
        let (mut handles, _limited, sent) = plan_handles(&telegram, &provider).await;
        handles.worker_hooks =
            WorkerTestHooks::with_timeouts(Duration::from_millis(20), Duration::from_secs(60));

        let dispatch_barrier = TestBarrier::new();
        let dispatch_barrier_clone = Arc::clone(&dispatch_barrier);
        let base_dispatch = handles.dispatch.clone();
        handles.dispatch = Arc::new(move |model, request, reset| {
            let barrier = Arc::clone(&dispatch_barrier_clone);
            let base = base_dispatch.clone();
            Box::pin(async move {
                barrier.arrive_and_wait().await;
                base(model, request, reset).await
            })
        });

        let mut dispatchers = BTreeMap::new();
        let idle_barrier = TestBarrier::new();
        handles
            .worker_hooks
            .arm_before_idle_close(Arc::clone(&idle_barrier));
        send_to_chat_worker(42, text_message("/id"), &handles, &mut dispatchers);
        timeout(Duration::from_secs(2), idle_barrier.wait_until_arrived())
            .await
            .expect("worker should reach idle close barrier");

        send_to_chat_worker(42, text_message("old"), &handles, &mut dispatchers);
        idle_barrier.release();

        timeout(
            Duration::from_secs(2),
            dispatch_barrier.wait_until_arrived(),
        )
        .await
        .expect("old should enter dispatch");
        send_to_chat_worker(42, text_message("later-1"), &handles, &mut dispatchers);
        send_to_chat_worker(42, text_message("later-2"), &handles, &mut dispatchers);
        dispatch_barrier.release();

        timeout(Duration::from_secs(2), async {
            while sent_texts(&telegram).len() < 3 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("paused and waiting notices should be sent");

        send_to_chat_worker(42, text_message("/new"), &handles, &mut dispatchers);
        timeout(Duration::from_secs(2), async {
            while !sent_texts(&telegram)
                .iter()
                .any(|text| text.contains("and 2 later messages were dropped"))
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("reset should drop the stopped turn and both held messages");
        assert_eq!(asked(&sent).len(), 1);
        stop_chat_workers(dispatchers, &handles.workers).await;
    }

    #[tokio::test]
    async fn reaping_handoff_cancels_draining_work_on_deny_removal_and_migration() {
        let telegram = telegram_mock_with_offer_ids(30);
        let provider = MockHttpServer::start(Vec::new());
        let mut handles = mock_handles(&telegram, &provider);
        handles.worker_hooks =
            WorkerTestHooks::with_timeouts(Duration::from_millis(20), Duration::from_secs(60));

        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let entered = TestBarrier::new();
        let entered_clone = Arc::clone(&entered);
        let aborted_flag = Arc::new(AtomicBool::new(false));
        let aborted_clone = Arc::clone(&aborted_flag);
        let dispatched = Arc::new(StdMutex::new(Vec::<String>::new()));
        let dispatched_clone = Arc::clone(&dispatched);
        handles.dispatch = Arc::new(move |_, request, _| {
            let text = request
                .input
                .iter()
                .find_map(|part| match part {
                    ContentPart::Text { text } => Some(text.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            dispatched_clone.lock().unwrap().push(text);
            let entered = Arc::clone(&entered_clone);
            let aborted = Arc::clone(&aborted_clone);
            Box::pin(async move {
                let _guard = DropFlag(aborted);
                entered.arrive_and_wait().await;
                Ok(ChatResponse {
                    text: "should never finish".to_string(),
                    ..ChatResponse::default()
                })
            })
        });

        let mut dispatchers = BTreeMap::new();
        let idle_barrier = TestBarrier::new();
        handles
            .worker_hooks
            .arm_before_idle_close(Arc::clone(&idle_barrier));
        send_to_chat_worker(42, text_message("/id"), &handles, &mut dispatchers);
        timeout(Duration::from_secs(2), idle_barrier.wait_until_arrived())
            .await
            .expect("worker should reach idle close barrier");

        send_to_chat_worker(42, text_message("old"), &handles, &mut dispatchers);
        idle_barrier.release();

        timeout(Duration::from_secs(2), entered.wait_until_arrived())
            .await
            .expect("old dispatch should start");
        send_to_chat_worker(42, text_message("later-1"), &handles, &mut dispatchers);
        send_to_chat_worker(42, text_message("later-2"), &handles, &mut dispatchers);

        // External deny / bot removal / migration all cancel via cancel_chat_worker(..., true).
        cancel_chat_worker(&handles.workers, 42, true);

        timeout(Duration::from_secs(2), async {
            while !aborted_flag.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("in-flight dispatch on draining worker must be aborted immediately");
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(
            *dispatched.lock().unwrap(),
            vec!["old".to_string()],
            "later messages must never run after cancellation"
        );
        stop_chat_workers(dispatchers, &handles.workers).await;
    }

    #[tokio::test]
    async fn enqueue_waiting_accounting_counts_exactly_once_for_fresh_normal_and_replacement_sends()
    {
        let telegram = telegram_mock_with_offer_ids(30);
        let provider = MockHttpServer::start(Vec::new());
        let mut handles = mock_handles(&telegram, &provider);
        handles
            .rooms
            .lock()
            .await
            .get_or_default(42)
            .settings
            .show_cost = Some(false);
        handles.worker_hooks =
            WorkerTestHooks::with_timeouts(Duration::from_millis(25), Duration::from_secs(60));

        let gate = Arc::new(StdMutex::new(None::<Arc<TestBarrier>>));
        let gate_clone = Arc::clone(&gate);
        handles.dispatch = Arc::new(move |_, request, _| {
            let asked = request
                .input
                .iter()
                .find_map(|part| match part {
                    ContentPart::Text { text } => Some(text.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            let barrier = gate_clone.lock().unwrap().take();
            Box::pin(async move {
                if let Some(barrier) = barrier {
                    barrier.arrive_and_wait().await;
                }
                Ok(ChatResponse {
                    text: format!("ans:{asked}"),
                    ..ChatResponse::default()
                })
            })
        });

        let mut dispatchers = BTreeMap::new();

        // 1. Fresh send: waiting is visible before consumption and drops to 0.
        let mut m1 = text_message("first");
        m1.message_id = 101;
        send_to_chat_worker(42, m1, &handles, &mut dispatchers);
        timeout(Duration::from_secs(2), async {
            while sent_message_bodies(&telegram).is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("first reply");
        assert!(
            sent_message_bodies(&telegram)[0]
                .get("reply_parameters")
                .is_none(),
            "single fresh message must not quote"
        );
        assert!(!messages_waiting(&handles, 42));

        // 2. Normal enqueue consumed immediately: waiting must never drift to 1.
        for (i, label) in ["n1", "n2", "n3"].into_iter().enumerate() {
            let mut m = text_message(label);
            m.message_id = 200 + i as i64;
            send_to_chat_worker(42, m, &handles, &mut dispatchers);
            let expected = i + 2;
            timeout(Duration::from_secs(2), async {
                while sent_message_bodies(&telegram).len() < expected {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("normal reply");
            assert!(
                sent_message_bodies(&telegram)[expected - 1]
                    .get("reply_parameters")
                    .is_none(),
                "normal message {label} must not quote when consumed immediately"
            );
            assert!(!messages_waiting(&handles, 42));
        }

        // 3. Let the worker genuinely retire on idle timeout, then send two messages
        //    to the replacement worker: the first must quote, the second must not.
        timeout(Duration::from_secs(2), async {
            while !dispatchers.get(&42).unwrap().handle.is_finished() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("idle worker should retire");

        let repl_barrier = TestBarrier::new();
        *gate.lock().unwrap() = Some(Arc::clone(&repl_barrier));
        let mut r1 = text_message("r1");
        r1.message_id = 301;
        let mut r2 = text_message("r2");
        r2.message_id = 302;
        // Enqueue both r1 (replacement send) and r2 before yielding so r1's
        // consumption subtracts 1 while r2 is already queued: if r1 skipped
        // incrementing waiting, waiting drops to 0 and r1 fails to quote.
        send_to_chat_worker(42, r1, &handles, &mut dispatchers);
        assert!(
            messages_waiting(&handles, 42),
            "replacement send must make waiting visible before consumption"
        );
        send_to_chat_worker(42, r2, &handles, &mut dispatchers);
        timeout(Duration::from_secs(2), repl_barrier.wait_until_arrived())
            .await
            .expect("replacement message r1 should enter dispatch");
        assert!(
            messages_waiting(&handles, 42),
            "r2 waiting behind r1 must remain visible after r1 is consumed"
        );
        repl_barrier.release();

        timeout(Duration::from_secs(2), async {
            while sent_message_bodies(&telegram).len() < 6 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("both replacement replies");

        let bodies = sent_message_bodies(&telegram);
        assert_eq!(
            bodies[4]["reply_parameters"]["message_id"],
            serde_json::json!(301),
            "r1 must quote because r2 waited behind it"
        );
        assert!(
            bodies[5].get("reply_parameters").is_none(),
            "r2 must not quote once queue is empty"
        );
        assert!(!messages_waiting(&handles, 42));
        stop_chat_workers(dispatchers, &handles.workers).await;
    }

    #[tokio::test]
    async fn rate_limited_second_delivery_part_recovers_with_one_model_dispatch_and_one_cost_entry()
    {
        let photo_attempts = Arc::new(AtomicU64::new(0));
        let photo_attempts_clone = Arc::clone(&photo_attempts);
        let telegram = MockHttpServer::start_with(move |request| {
            if request.path.ends_with("/sendPhoto") {
                let n = photo_attempts_clone.fetch_add(1, Ordering::AcqRel);
                if n == 0 {
                    return MockResponse::json(
                        429,
                        serde_json::json!({
                            "ok": false,
                            "error_code": 429,
                            "description": "Too Many Requests: retry after 1",
                            "parameters": { "retry_after": 1 }
                        }),
                    );
                }
            }
            MockResponse::json(
                200,
                serde_json::json!({ "ok": true, "result": { "message_id": 10 } }),
            )
        });
        let provider = MockHttpServer::start(Vec::new());
        let mut handles = mock_handles(&telegram, &provider);
        let dispatches = Arc::new(AtomicU64::new(0));
        let dispatches_clone = Arc::clone(&dispatches);
        handles.dispatch = Arc::new(move |_, _, _| {
            dispatches_clone.fetch_add(1, Ordering::AcqRel);
            Box::pin(async {
                Ok(ChatResponse {
                    text: "Here is your picture.".to_string(),
                    images: vec![tellm_core::GeneratedImage {
                        media_type: "image/png".to_string(),
                        base64: "aGVsbG8=".to_string(),
                    }],
                    turn_items: compat_turn("draw", "Here is your picture."),
                    usage: Some(tellm_core::Usage {
                        input_tokens: 100,
                        output_tokens: 50,
                        reported_cost_usd: Some(0.01),
                        ..Default::default()
                    }),
                    request_usages: Vec::new(),
                    research_calls: Vec::new(),
                    incomplete: false,
                })
            })
        });
        let cancelled = AtomicBool::new(false);

        let outcome = handle_model_message(42, text_message("draw"), &handles, &cancelled)
            .await
            .unwrap();
        assert!(matches!(outcome, MessageOutcome::Answered));
        assert_eq!(dispatches.load(Ordering::Acquire), 1, "one model dispatch");
        {
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!(room.history.len(), 2, "one committed turn");
            assert_eq!(room.cost.replies, 1, "one cost entry");
        }
        let delivery_paths: Vec<String> = telegram
            .requests()
            .into_iter()
            .filter(|req| !req.path.ends_with("/sendChatAction"))
            .map(|req| req.path)
            .collect();
        assert_eq!(
            delivery_paths,
            vec![
                "/bottest-token/sendRichMessage",
                "/bottest-token/sendPhoto",
                "/bottest-token/sendPhoto",
            ],
            "part 1 accepted once, part 2 retried once on 429"
        );
    }

    #[tokio::test]
    async fn ambiguous_delivery_failure_keeps_committed_history_and_cost_and_reports_uncertain_delivery()
     {
        let telegram = MockHttpServer::start_with(|request| {
            if request.path.ends_with("/sendPhoto") {
                MockResponse::bytes(502, "text/html", b"Bad Gateway")
            } else {
                MockResponse::json(
                    200,
                    serde_json::json!({ "ok": true, "result": { "message_id": 10 } }),
                )
            }
        });
        let provider = MockHttpServer::start(Vec::new());
        let mut handles = mock_handles(&telegram, &provider);
        let dispatches = Arc::new(AtomicU64::new(0));
        let dispatches_clone = Arc::clone(&dispatches);
        handles.dispatch = Arc::new(move |_, _, _| {
            dispatches_clone.fetch_add(1, Ordering::AcqRel);
            Box::pin(async {
                Ok(ChatResponse {
                    text: "Caption first.".to_string(),
                    images: vec![tellm_core::GeneratedImage {
                        media_type: "image/png".to_string(),
                        base64: "aGVsbG8=".to_string(),
                    }],
                    turn_items: compat_turn("draw", "Caption first."),
                    usage: Some(tellm_core::Usage {
                        input_tokens: 100,
                        output_tokens: 50,
                        reported_cost_usd: Some(0.01),
                        ..Default::default()
                    }),
                    request_usages: Vec::new(),
                    research_calls: Vec::new(),
                    incomplete: false,
                })
            })
        });
        let cancelled = AtomicBool::new(false);

        let error = handle_model_message(42, text_message("draw"), &handles, &cancelled)
            .await
            .unwrap_err();
        assert!(
            error.contains("uncertain") && error.contains("part of") && !error.contains("part(s)"),
            "{error}"
        );
        assert_eq!(
            dispatches.load(Ordering::Acquire),
            1,
            "model is never re-run"
        );
        {
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!(room.history.len(), 2, "committed history preserved once");
            assert_eq!(room.cost.replies, 1, "committed cost preserved once");
        }
        let delivery_paths: Vec<String> = telegram
            .requests()
            .into_iter()
            .filter(|req| !req.path.ends_with("/sendChatAction"))
            .map(|req| req.path)
            .collect();
        assert_eq!(
            delivery_paths,
            vec!["/bottest-token/sendRichMessage", "/bottest-token/sendPhoto",],
            "neither part is replayed on ambiguous 502"
        );
    }

    #[tokio::test]
    async fn offer_delivery_failure_after_delivered_reply_still_counts_as_answered() {
        let telegram = MockHttpServer::start_with(|request| {
            if request.path.ends_with("/sendMessage") {
                MockResponse::bytes(500, "text/plain", b"server error")
            } else {
                MockResponse::json(
                    200,
                    serde_json::json!({ "ok": true, "result": { "message_id": 10 } }),
                )
            }
        });
        let provider = MockHttpServer::start(vec![completion("Answer.", 148_000, 2_000)]);
        let handles = mock_handles(&telegram, &provider);
        let cancelled = AtomicBool::new(false);

        let outcome = handle_model_message(42, text_message("hi"), &handles, &cancelled)
            .await
            .unwrap();
        assert!(matches!(outcome, MessageOutcome::Answered));
        assert_eq!(
            handles.rooms.lock().await.get(42).unwrap().summary_offer,
            SummaryOffer::NotMade
        );
        assert_eq!(
            sent_texts(&telegram).len(),
            1,
            "500 on offer must not trigger a fallback sendRichMessage"
        );
    }

    #[test]
    fn poll_backoff_grows_caps_jitters_and_resets_on_success() {
        let mut backoff = PollBackoff::new(Duration::from_secs(2), Duration::from_secs(30));
        // sample = 1.0 gives exact upper bound (1.0 * base); sample = 0.0 gives 0.75 * base.
        assert_eq!(backoff.next_delay_with_sample(1.0), Duration::from_secs(2));
        assert_eq!(backoff.next_delay_with_sample(0.0), Duration::from_secs(3));
        assert_eq!(backoff.next_delay_with_sample(1.0), Duration::from_secs(8));
        assert_eq!(backoff.next_delay_with_sample(0.5), Duration::from_secs(14));
        assert_eq!(backoff.next_delay_with_sample(1.0), Duration::from_secs(30));
        assert_eq!(
            backoff.next_delay_with_sample(0.0),
            Duration::from_millis(22_500)
        );

        backoff.reset();
        assert_eq!(backoff.next_delay_with_sample(1.0), Duration::from_secs(2));
    }

    fn poll_test_runtime(
        telegram: &MockHttpServer,
        provider: &MockHttpServer,
    ) -> (
        Runtime,
        RuntimeHandles,
        mpsc::Sender<TerminalCommand>,
        mpsc::Sender<ShutdownReason>,
    ) {
        let handles = mock_handles(telegram, provider);
        let (terminal_tx, terminal_rx) = mpsc::channel(8);
        let (shutdown_tx, shutdown_rx) = mpsc::channel(4);
        let runtime = Runtime {
            telegram: handles.telegram.clone(),
            config: Arc::clone(&handles.config),
            rooms: Arc::clone(&handles.rooms),
            access: Arc::clone(&handles.access),
            terminal_prompts: Arc::clone(&handles.terminal_prompts),
            terminal_rx,
            shutdown_tx: shutdown_tx.clone(),
            shutdown_rx,
        };
        (runtime, handles, terminal_tx, shutdown_tx)
    }

    #[tokio::test]
    async fn poll_loop_stops_with_actionable_errors_on_revoked_token_and_conflicts() {
        let cases = [
            (
                401,
                "Unauthorized",
                "tellm secret set telegram_bot_token",
                None,
            ),
            (
                409,
                "Conflict: terminated by other getUpdates request; make sure that only one bot instance is running",
                "another tellm instance or bot process",
                Some("deleteWebhook"),
            ),
            (
                409,
                "Conflict: can't use getUpdates method while webhook is active; use deleteWebhook to delete the webhook first",
                "deleteWebhook",
                Some("another tellm instance"),
            ),
            (
                409,
                "Conflict: unrecognized cause",
                "webhook is configured",
                None,
            ),
        ];

        for (code, description, must_contain, must_not_contain) in cases {
            let telegram = MockHttpServer::start(vec![MockResponse::json(
                code,
                serde_json::json!({
                    "ok": false,
                    "error_code": code,
                    "description": description
                }),
            )]);
            let provider = MockHttpServer::start(Vec::new());
            let (mut runtime, handles, _terminal_tx, _shutdown_tx) =
                poll_test_runtime(&telegram, &provider);
            let mut dispatchers = BTreeMap::new();
            let mut backoff =
                PollBackoff::new(Duration::from_millis(20), Duration::from_millis(80));

            let error = timeout(
                Duration::from_secs(2),
                runtime.run_poll_loop(&handles, &mut dispatchers, 1, &mut backoff),
            )
            .await
            .expect("terminal polling error must stop promptly")
            .unwrap_err();

            assert!(
                error.contains(must_contain),
                "expected {must_contain:?} in {error:?}"
            );
            if let Some(forbidden) = must_not_contain {
                assert!(
                    !error.contains(forbidden),
                    "did not expect {forbidden:?} in {error:?}"
                );
            }
            assert_eq!(
                telegram.requests().len(),
                1,
                "must not keep retrying after {code}"
            );
        }
    }

    #[tokio::test]
    async fn poll_loop_honors_flood_control_preserves_offsets_and_keeps_terminal_responsive() {
        let long_wait = || {
            MockResponse::json(
                429,
                serde_json::json!({
                    "ok": false,
                    "error_code": 429,
                    "description": "Too Many Requests: retry after 30",
                    "parameters": { "retry_after": 30 }
                }),
            )
        };
        let telegram = MockHttpServer::start(vec![
            // Poll 1: delivers update 100 -> offset becomes 101.
            MockResponse::json(
                200,
                serde_json::json!({
                    "ok": true,
                    "result": [{
                        "update_id": 100,
                        "edited_message": {
                            "message_id": 1,
                            "chat": { "id": 42 },
                            "date": 1000,
                            "text": "edited"
                        }
                    }]
                }),
            ),
            // Poll 2: transient 503 failure.
            MockResponse::bytes(503, "text/plain", b"temporarily unavailable"),
            // Poll 3: explicit 429 flood control with 1s wait.
            MockResponse::json(
                429,
                serde_json::json!({
                    "ok": false,
                    "error_code": 429,
                    "description": "Too Many Requests: retry after 1",
                    "parameters": { "retry_after": 1 }
                }),
            ),
            // Poll 4: succeeds with offset 101 preserved -> offset becomes 102, resets backoff.
            MockResponse::json(
                200,
                serde_json::json!({
                    "ok": true,
                    "result": [{
                        "update_id": 101,
                        "edited_message": {
                            "message_id": 2,
                            "chat": { "id": 42 },
                            "date": 1001,
                            "text": "edited 2"
                        }
                    }]
                }),
            ),
            // Poll 5: long 30s flood wait to prove terminal controls & shutdown stay responsive.
            long_wait(),
            // The reset below can arrive before the loop has read that answer.
            // It then polls once more and gets the same wait.
            long_wait(),
        ]);
        let provider = MockHttpServer::start(Vec::new());
        let (mut runtime, handles, terminal_tx, _shutdown_tx) =
            poll_test_runtime(&telegram, &provider);
        handles
            .rooms
            .lock()
            .await
            .get_or_default(42)
            .append_turn(WireFormat::Compat, compat_turn("hi", "hello"));

        let rooms = Arc::clone(&handles.rooms);
        let loop_handles = handles.clone();
        let loop_task = tokio::spawn(async move {
            let mut dispatchers = BTreeMap::new();
            let mut backoff =
                PollBackoff::new(Duration::from_millis(20), Duration::from_millis(80));
            let res = runtime
                .run_poll_loop(&loop_handles, &mut dispatchers, 1, &mut backoff)
                .await;
            (res, backoff.failures)
        });

        // Wait until Poll 5 (30s flood wait) has been received.
        timeout(Duration::from_secs(4), async {
            while telegram.requests().len() < 5 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("all 5 polls should run");

        // Send terminal `reset` during the 30s wait: must take effect promptly.
        terminal_tx.send(TerminalCommand::Reset).await.unwrap();
        timeout(Duration::from_millis(500), async {
            while !rooms.lock().await.get(42).unwrap().history.is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("terminal reset must run during poll retry wait");

        // Send terminal `shutdown` during the 30s wait: must exit promptly.
        terminal_tx.send(TerminalCommand::Shutdown).await.unwrap();
        let (res, failures_after_reset) = timeout(Duration::from_millis(500), loop_task)
            .await
            .expect("terminal shutdown must exit promptly during poll wait")
            .unwrap();
        assert!(res.is_ok(), "{res:?}");
        assert_eq!(
            failures_after_reset, 0,
            "backoff must reset after Poll 4 succeeded"
        );

        let offsets: Vec<i64> = telegram
            .requests()
            .into_iter()
            .map(|req| req.json_body()["offset"].as_i64().unwrap())
            .collect();
        assert_eq!(
            offsets[..5],
            [0, 101, 101, 101, 102],
            "offsets must be preserved across transient and 429 failures"
        );
        assert!(offsets[5..].iter().all(|offset| *offset == 102));
    }

    #[tokio::test]
    async fn blocking_secret_reads_and_writes_do_not_stall_other_chats() {
        let telegram = telegram_mock_with_offer_ids(30);
        let provider = MockHttpServer::start(Vec::new());
        let handles = mock_handles(&telegram, &provider);
        {
            let mut config = handles.config.lock().await;
            config.telegram.allow(43);
            config.telegram.owner_user_ids = vec![7];
            let mut custom = test_model(WireFormat::Compat);
            custom.api_key_secret = Some("custom_api_key".to_string());
            config.models.insert("custom".to_string(), custom);
            *handles.access.lock().await = AccessControl::new(AccessConfig::from_config(&config));
        }

        let run_while_store_blocks =
            |handles: RuntimeHandles,
             action: CommandAction,
             block_read: bool,
             prompt_input: Option<&'static str>| async move {
                let (entered_tx, entered_rx) = std_mpsc::channel::<()>();
                let (release_tx, release_rx) = std_mpsc::channel::<()>();
                let entered_tx = Arc::new(StdMutex::new(Some(entered_tx)));
                let release_rx = Arc::new(StdMutex::new(release_rx));
                let released_explicitly = Arc::new(AtomicBool::new(false));
                let stored_values = Arc::new(StdMutex::new(Vec::<(String, String)>::new()));
                let stored_clone = Arc::clone(&stored_values);

                let mut test_handles = handles.clone();
                test_handles.secrets = RuntimeSecrets {
                    has_secret: Arc::new({
                        let entered_tx = Arc::clone(&entered_tx);
                        let release_rx = Arc::clone(&release_rx);
                        let released = Arc::clone(&released_explicitly);
                        move |_name| {
                            if block_read && let Some(tx) = entered_tx.lock().unwrap().take() {
                                let _ = tx.send(());
                                let ok = release_rx
                                    .lock()
                                    .unwrap()
                                    .recv_timeout(Duration::from_secs(2))
                                    .is_ok();
                                released.store(ok, Ordering::Release);
                            }
                            false
                        }
                    }),
                    set_nonempty: Arc::new({
                        let entered_tx = Arc::clone(&entered_tx);
                        let release_rx = Arc::clone(&release_rx);
                        let released = Arc::clone(&released_explicitly);
                        move |name, value| {
                            if !block_read && let Some(tx) = entered_tx.lock().unwrap().take() {
                                let _ = tx.send(());
                                let ok = release_rx
                                    .lock()
                                    .unwrap()
                                    .recv_timeout(Duration::from_secs(2))
                                    .is_ok();
                                released.store(ok, Ordering::Release);
                            }
                            stored_clone
                                .lock()
                                .unwrap()
                                .push((name.to_string(), value.to_string()));
                            Ok(Some(secrets::SecretDestination::CredentialsFile))
                        }
                    }),
                };

                let task_handles = test_handles.clone();
                let chat42 = tokio::spawn(async move {
                    handle_command(42, action, None, &task_handles, &AtomicBool::new(false)).await
                });

                if !block_read && let Some(secret_line) = prompt_input {
                    timeout(Duration::from_secs(2), async {
                        while current_terminal_secret_prompt(&test_handles.terminal_prompts)
                            .is_none()
                        {
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    })
                    .await
                    .expect("terminal prompt should be reserved");
                    assert!(
                        reserve_terminal_secret_prompt(
                            &test_handles.terminal_prompts,
                            43,
                            "other_key".to_string()
                        )
                        .is_err(),
                        "prompt serialization must stay active"
                    );
                    let prompt =
                        current_terminal_secret_prompt(&test_handles.terminal_prompts).unwrap();
                    prompt.line_tx.send(secret_line.to_string()).unwrap();
                }

                // Wait for the fake store to block on the blocking thread pool.
                timeout(Duration::from_millis(800), async {
                    while entered_rx.try_recv().is_err() {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                })
                .await
                .expect("fake secret store should be entered off the Tokio worker thread");

                // While chat 42 is blocked in keychain I/O, chat 43 must progress
                // (and can touch config/rooms/access without stalling).
                timeout(
                    Duration::from_millis(500),
                    handle_command(
                        43,
                        CommandAction::ShowChatId,
                        None,
                        &test_handles,
                        &AtomicBool::new(false),
                    ),
                )
                .await
                .expect("other chat must progress while secret store blocks")
                .unwrap();

                let _ = release_tx.send(());

                if block_read && let Some(secret_line) = prompt_input {
                    timeout(Duration::from_secs(2), async {
                        while current_terminal_secret_prompt(&test_handles.terminal_prompts)
                            .is_none()
                        {
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    })
                    .await
                    .expect("terminal prompt should be reserved after secret check");
                    let prompt =
                        current_terminal_secret_prompt(&test_handles.terminal_prompts).unwrap();
                    prompt.line_tx.send(secret_line.to_string()).unwrap();
                }

                chat42.await.unwrap().unwrap();
                assert!(
                    released_explicitly.load(Ordering::Acquire),
                    "store must be released by test after other chat progressed, not by timeout"
                );
                stored_values.lock().unwrap().clone()
            };

        // 1. Catalog secret reads (/model add)
        run_while_store_blocks(handles.clone(), CommandAction::ShowModelCatalog, true, None).await;

        // 2. Preset model-add secret read (/model add anthropic)
        let _ = run_while_store_blocks(
            handles.clone(),
            CommandAction::AddModel {
                preset_key: "anthropic".to_string(),
            },
            true,
            Some(""),
        )
        .await;

        // 3. Configured model secret write (/model add custom -> store secret)
        let stored = run_while_store_blocks(
            handles.clone(),
            CommandAction::AddModel {
                preset_key: "custom".to_string(),
            },
            false,
            Some("sk-top-secret-value"),
        )
        .await;
        assert_eq!(
            stored,
            vec![(
                "custom_api_key".to_string(),
                "sk-top-secret-value".to_string()
            )]
        );
        assert!(
            sent_texts(&telegram)
                .iter()
                .all(|text| !text.contains("sk-top-secret-value")),
            "secret must never enter Telegram replies"
        );
    }

    #[tokio::test]
    async fn per_model_summary_tokens_drives_offer_footer_and_cost_command() {
        // Low-threshold model (e.g. local Ollama loaded at 32k -> 24k warning).
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![completion("Local reply.", 23_000, 1_000)]);
        let handles = mock_handles(&telegram, &provider);
        {
            let mut config = handles.config.lock().await;
            let low_model: ModelConfig = toml::from_str(&format!(
                "wire_format = \"compat\"\nmodel_name = \"local-32k\"\nbase_url = \"{}/v1\"\nsummary_tokens = 24000\n",
                provider.base_url()
            ))
            .unwrap();
            config.models.insert("local".to_string(), low_model);
        }
        let cancelled = AtomicBool::new(false);

        handle_model_message(42, text_message("Hello local."), &handles, &cancelled)
            .await
            .unwrap();

        assert_eq!(
            provider.requests().len(),
            1,
            "reaching the custom threshold must stay opt-in (no automatic summary request)"
        );
        let sent = sent_texts(&telegram);
        let reply_text = &sent[0];
        assert!(
            reply_text.contains("24k of 24k tokens"),
            "footer must use the model's 24k threshold: {reply_text}"
        );
        let offers = request_bodies(&telegram, "sendMessage");
        assert_eq!(offers.len(), 1, "offer should fire at 24k tokens");
        let offer_text = offers[0]["text"].as_str().unwrap();
        assert!(
            offer_text.contains("This chat reached 24k tokens"),
            "offer copy must name the 24k threshold: {offer_text}"
        );

        handle_allowed_message(42, text_message("/cost"), &handles, &cancelled)
            .await
            .unwrap();
        let cost_messages = request_bodies(&telegram, "sendMessage");
        let cost_text = cost_messages.last().unwrap()["text"].as_str().unwrap();
        assert!(
            cost_text.contains(
                "Chat size: 24k of 24k tokens; at 24k tellm offers to summarize it into a new chat."
            ),
            "/cost must use the same 24k threshold: {cost_text}"
        );

        // Higher-threshold model (e.g. OpenAI 200k): 150k does not trigger; 200k does.
        let telegram_high = telegram_mock();
        let provider_high = MockHttpServer::start(vec![
            completion("First reply.", 149_000, 1_000),
            completion("Second reply.", 199_000, 1_000),
        ]);
        let handles_high = mock_handles(&telegram_high, &provider_high);
        {
            let mut config = handles_high.config.lock().await;
            let high_model: ModelConfig = toml::from_str(&format!(
                "wire_format = \"compat\"\nmodel_name = \"high-200k\"\nbase_url = \"{}/v1\"\nsummary_tokens = 200000\n",
                provider_high.base_url()
            ))
            .unwrap();
            config.models.insert("local".to_string(), high_model);
        }

        handle_model_message(42, text_message("First"), &handles_high, &cancelled)
            .await
            .unwrap();
        assert!(
            request_bodies(&telegram_high, "sendMessage").is_empty(),
            "150k tokens must not trigger a 200k-threshold model"
        );
        let first_footer = sent_texts(&telegram_high)[0].clone();
        assert!(
            first_footer.contains("150k of 200k tokens"),
            "footer must show 200k denominator: {first_footer}"
        );

        handle_model_message(42, text_message("Second"), &handles_high, &cancelled)
            .await
            .unwrap();
        let high_offers = request_bodies(&telegram_high, "sendMessage");
        assert_eq!(high_offers.len(), 1, "offer must fire at 200k tokens");
        assert!(
            high_offers[0]["text"]
                .as_str()
                .unwrap()
                .contains("This chat reached 200k tokens"),
            "offer copy must name 200k: {}",
            high_offers[0]["text"]
        );
    }

    #[tokio::test]
    async fn model_request_table_fields_reach_the_provider_through_runtime_dispatch() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![completion("Configured reply.", 100, 20)]);
        let handles = mock_handles(&telegram, &provider);
        {
            let mut config = handles.config.lock().await;
            let configured: ModelConfig = toml::from_str(&format!(
                "wire_format = \"compat\"\nmodel_name = \"local-m\"\nbase_url = \"{}/v1\"\n\n\
                 [request]\nmax_tokens = 2048\ntemperature = 0.2\n\n\
                 [request.provider]\norder = [\"Anthropic\"]\n",
                provider.base_url()
            ))
            .unwrap();
            config.models.insert("local".to_string(), configured);
        }
        let cancelled = AtomicBool::new(false);

        handle_model_message(42, text_message("Hello."), &handles, &cancelled)
            .await
            .unwrap();

        let body = provider.requests()[0].json_body();
        assert_eq!(body["model"], "local-m");
        assert_eq!(body["stream"], false);
        assert_eq!(body["max_tokens"], 2048);
        assert_eq!(body["temperature"], 0.2);
        assert_eq!(
            body["provider"],
            serde_json::json!({ "order": ["Anthropic"] })
        );
    }

    /// Uses the real provider clients and parsers against mock HTTP endpoints
    /// with dummy credentials, avoiding any process-wide environment mutations.
    fn dummy_key_provider_dispatcher() -> Dispatcher {
        use tellm_core::Provider;

        Arc::new(|model, request, reset| {
            Box::pin(async move {
                match model.wire_format {
                    WireFormat::Anthropic => tellm_anthropic::Anthropic::new(
                        "dummy-anthropic-key",
                        model.base_url.clone(),
                    )
                    .with_request_guard(move || matches!(reset.has_changed(), Ok(false)))
                    .with_max_effort(model.max_effort.clone())
                    .with_off_effort(model.off_effort.clone())
                    .with_max_tokens(model.max_output_tokens)
                    .with_request_fields(model.request_json())
                    .chat(&request)
                    .await
                    .map_err(model_turn::TurnError::from),
                    WireFormat::Responses => {
                        tellm_openai::Responses::new("dummy-responses-key", model.base_url.clone())
                            .with_max_effort(model.max_effort.clone())
                            .with_off_effort(model.off_effort.clone())
                            .with_request_fields(model.request_json())
                            .chat(&request)
                            .await
                            .map_err(model_turn::TurnError::from)
                    }
                    WireFormat::Compat => tellm_compat::Compat::new(
                        "dummy-compat-key",
                        model.base_url.clone().expect("compat base_url"),
                    )
                    .with_max_effort(model.max_effort.clone())
                    .with_off_effort(model.off_effort.clone())
                    .with_request_fields(model.request_json())
                    .chat(&request)
                    .await
                    .map_err(model_turn::TurnError::from),
                    WireFormat::Gemini => {
                        tellm_gemini::Gemini::new("dummy-gemini-key", model.base_url.clone())
                            .with_max_effort(model.max_effort.clone())
                            .with_off_effort(model.off_effort.clone())
                            .with_request_fields(model.request_json())
                            .chat(&request)
                            .await
                            .map_err(model_turn::TurnError::from)
                    }
                }
            })
        })
    }

    #[tokio::test]
    async fn incomplete_summary_keeps_conversation_intact_across_providers() {
        let expected_cutoff_reply = summary::incomplete_reply();
        let used = |before: cost::ChatCost, usage: Option<(u64, u64)>| {
            let usage = usage.map(|(input_tokens, output_tokens)| tellm_core::Usage {
                input_tokens,
                output_tokens,
                ..Default::default()
            });
            let mut after = before;
            let model = test_model(WireFormat::Gemini);
            after.record(&cost::ReplyCost::for_summary(&[usage], &model));
            after
        };
        let initial_reply_cost = cost::ReplyCost::new(
            Some(tellm_core::Usage {
                input_tokens: 100,
                output_tokens: 50,
                reported_cost_usd: Some(0.05),
                ..Default::default()
            }),
            None,
        );

        // 1. Gemini incomplete image-only summary, incomplete text summary, then
        //    a completed summary whose text legitimately mentions the cutoff note.
        let gemini_incomplete_image = MockResponse::json(
            200,
            serde_json::json!({
                "status": "incomplete",
                "steps": [{
                    "type": "model_output",
                    "content": [{ "type": "image", "mime_type": "image/png", "data": "PARTIALPNG" }]
                }],
                "usage": { "total_input_tokens": 50, "total_output_tokens": 20 }
            }),
        );
        let gemini_incomplete_text = MockResponse::json(
            200,
            serde_json::json!({
                "status": "incomplete",
                "steps": [{
                    "type": "model_output",
                    "content": [{ "type": "text", "text": "The first half of the summary" }]
                }],
                "usage": { "total_input_tokens": 60, "total_output_tokens": 25 }
            }),
        );
        let gemini_followup_after_incomplete = MockResponse::json(
            200,
            serde_json::json!({
                "status": "completed",
                "steps": [{
                    "type": "model_output",
                    "content": [{ "type": "text", "text": "Still in original chat." }]
                }]
            }),
        );
        let gemini_completed_summary = MockResponse::json(
            200,
            serde_json::json!({
                "status": "completed",
                "steps": [{
                    "type": "model_output",
                    "content": [{
                        "type": "text",
                        "text": "- Discussed the note (Reply cut off before it finished.)"
                    }]
                }]
            }),
        );
        let gemini_after_completed_summary = MockResponse::json(
            200,
            serde_json::json!({
                "status": "completed",
                "steps": [{
                    "type": "model_output",
                    "content": [{ "type": "text", "text": "Carried over." }]
                }]
            }),
        );
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![
            gemini_incomplete_image,
            gemini_incomplete_text,
            gemini_followup_after_incomplete,
            gemini_completed_summary,
            gemini_after_completed_summary,
        ]);
        let mut handles = mock_handles(&telegram, &provider);
        handles.dispatch = dummy_key_provider_dispatcher();
        {
            let mut config = handles.config.lock().await;
            let mut model = test_model(WireFormat::Gemini);
            model.model_name = "gemini-4-carbon".to_string();
            model.base_url = Some(provider.base_url().to_string());
            config.models.insert("local".to_string(), model);
        }
        let existing_turn = vec![
            serde_json::json!({
                "type": "user_input",
                "content": [{ "type": "text", "text": "Keep this important fact." }]
            }),
            serde_json::json!({
                "type": "model_output",
                "content": [{ "type": "text", "text": "Remembered." }]
            }),
        ];
        let mut cost_before = {
            let mut rooms = handles.rooms.lock().await;
            let room = rooms.get_or_default(42);
            room.append_turn(WireFormat::Gemini, existing_turn.clone());
            room.cost.record(&initial_reply_cost);
            room.cost
        };
        let cancelled = AtomicBool::new(false);

        // Incomplete image-only summary: must hit mock once, notify cutoff, keep
        // the history and count what it used.
        handle_allowed_message(42, text_message("/summary"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(provider.requests().len(), 1);
        {
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!(
                room.history,
                shared(existing_turn.clone()),
                "incomplete image summary must not clear original history"
            );
            assert_eq!(
                room.summary, None,
                "cutoff notice must not become room summary"
            );
            cost_before = used(cost_before, Some((50, 20)));
            assert_eq!(room.cost, cost_before);
        }
        assert_eq!(
            sent_texts(&telegram).last().unwrap(),
            &format!("{expected_cutoff_reply}\n\nTokens 50 in · 20 out · no price set"),
            "user must be told the summary was cut off and the conversation continues unchanged"
        );
        let cutoff_notice = sent_texts(&telegram).last().unwrap().clone();
        assert!(
            cutoff_notice.contains("history is intact")
                && cutoff_notice.contains("/summary")
                && cutoff_notice.contains("new request")
                && cutoff_notice.contains("charge")
                && cutoff_notice.contains("plan quota"),
            "incomplete summary notice must explain intact history and manual retry cost/quota: {cutoff_notice}"
        );

        // Incomplete text summary: the same with one more request.
        handle_allowed_message(42, text_message("/summary"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(provider.requests().len(), 2);
        {
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!(
                room.history,
                shared(existing_turn.clone()),
                "incomplete text summary must not clear original history"
            );
            assert_eq!(room.summary, None);
            assert_eq!(room.cost, used(cost_before, Some((60, 25))));
        }
        assert_eq!(
            sent_texts(&telegram).last().unwrap(),
            &format!("{expected_cutoff_reply}\n\nTokens 60 in · 25 out · no price set"),
            "user must receive the specific cutoff notice on incomplete text summary"
        );

        // Next ordinary turn must still carry the original history and NO carried summary.
        handle_model_message(42, text_message("Follow up"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(provider.requests().len(), 3);
        let followup_req = provider.requests()[2].json_body();
        assert!(
            followup_req.get("system_instruction").is_none(),
            "no summary system_instruction should exist after incomplete summaries: {followup_req}"
        );
        assert_eq!(followup_req["input"][0], existing_turn[0]);
        assert_eq!(followup_req["input"][1], existing_turn[1]);

        // Completed summary (even when text mentions the cutoff phrase) must succeed.
        handle_allowed_message(42, text_message("/summary"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(provider.requests().len(), 4);
        handle_model_message(42, text_message("Next chat"), &handles, &cancelled)
            .await
            .unwrap();
        assert_eq!(provider.requests().len(), 5);
        let next_chat_req = provider.requests()[4].json_body();
        assert_eq!(
            next_chat_req["system_instruction"],
            summary::prompt_block("- Discussed the note (Reply cut off before it finished.)")
        );
        assert_eq!(next_chat_req["input"].as_array().unwrap().len(), 1);

        // 2. Same protection on Responses, Anthropic, and Compat with real parsers and mock HTTP.
        let other_cases = [
            (
                "responses",
                WireFormat::Responses,
                MockResponse::json(
                    200,
                    serde_json::json!({
                        "status": "incomplete",
                        "incomplete_details": { "reason": "max_output_tokens" },
                        "output": [{
                            "type": "message",
                            "role": "assistant",
                            "content": [{ "type": "output_text", "text": "Partial Responses summary" }]
                        }]
                    }),
                ),
            ),
            (
                "anthropic",
                WireFormat::Anthropic,
                MockResponse::json(
                    200,
                    serde_json::json!({
                        "stop_reason": "max_tokens",
                        "content": [{ "type": "text", "text": "Partial Anthropic summary" }]
                    }),
                ),
            ),
            (
                "compat",
                WireFormat::Compat,
                MockResponse::json(
                    200,
                    serde_json::json!({
                        "choices": [{
                            "finish_reason": "length",
                            "message": { "role": "assistant", "content": "Partial Compat summary" }
                        }]
                    }),
                ),
            ),
        ];

        for (label, wire_format, mock_reply) in other_cases {
            let tg = telegram_mock();
            let srv = MockHttpServer::start(vec![mock_reply]);
            let mut h = mock_handles(&tg, &srv);
            h.dispatch = dummy_key_provider_dispatcher();
            {
                let mut config = h.config.lock().await;
                let mut model = test_model(wire_format);
                model.model_name = "test-model".to_string();
                model.base_url = Some(if wire_format == WireFormat::Anthropic {
                    srv.base_url().to_string()
                } else {
                    format!("{}/v1", srv.base_url())
                });
                config.models.insert("local".to_string(), model);
            }
            let turn = compat_turn("Original question", "Original answer");
            let case_cost_before = {
                let mut rooms = h.rooms.lock().await;
                let room = rooms.get_or_default(42);
                room.append_turn(wire_format, turn.clone());
                room.cost.record(&initial_reply_cost);
                room.cost
            };

            handle_allowed_message(42, text_message("/summary"), &h, &cancelled)
                .await
                .unwrap();

            assert_eq!(
                srv.requests().len(),
                1,
                "{label}: mock provider must receive the summary request (not fail before dispatch)"
            );
            assert_eq!(
                sent_texts(&tg).last(),
                Some(&format!(
                    "{expected_cutoff_reply}\n\nCost unknown: the provider reported no usage"
                )),
                "{label}: user must receive the specific incomplete-summary cutoff notice"
            );
            let rooms = h.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!(
                room.history,
                shared(turn),
                "{label}: incomplete summary must leave original history intact"
            );
            assert_eq!(
                room.summary, None,
                "{label}: incomplete summary must not set room.summary"
            );
            assert_eq!(room.cost, used(case_cost_before, None), "{label}");
        }

        // 3. Unrelated provider failure (HTTP 500) keeps failed_reply wording
        //    instead of the incomplete-summary notice, and leaves history/cost intact.
        let tg_err = telegram_mock();
        let srv_err = MockHttpServer::start(vec![MockResponse::json(
            500,
            serde_json::json!({ "error": { "message": "upstream overloaded" } }),
        )]);
        let mut h_err = mock_handles(&tg_err, &srv_err);
        h_err.dispatch = dummy_key_provider_dispatcher();
        let turn_err = compat_turn("Original question", "Original answer");
        let cost_err_before = {
            let mut rooms = h_err.rooms.lock().await;
            let room = rooms.get_or_default(42);
            room.append_turn(WireFormat::Compat, turn_err.clone());
            room.cost.record(&initial_reply_cost);
            room.cost
        };
        handle_allowed_message(42, text_message("/summary"), &h_err, &cancelled)
            .await
            .unwrap();
        assert_eq!(srv_err.requests().len(), 1);
        let err_notice = sent_texts(&tg_err).last().unwrap().clone();
        assert!(
            err_notice.starts_with("Couldn't summarize this chat, so it continues unchanged.")
                && err_notice.contains("upstream overloaded")
                && !err_notice.contains("cut off"),
            "unrelated summary failure must keep failed_reply wording: {err_notice}"
        );
        let rooms = h_err.rooms.lock().await;
        let room = rooms.get(42).unwrap();
        assert_eq!(room.history, shared(turn_err));
        assert_eq!(room.summary, None);
        assert_eq!(room.cost, cost_err_before);
    }

    #[tokio::test]
    async fn empty_cutoff_summary_warns_about_retry_cost_across_all_providers() {
        let initial_reply_cost = cost::ReplyCost::new(
            Some(tellm_core::Usage {
                input_tokens: 100,
                output_tokens: 50,
                reported_cost_usd: Some(0.05),
                ..Default::default()
            }),
            None,
        );
        let cases = [
            (
                "gemini",
                WireFormat::Gemini,
                MockResponse::json(
                    200,
                    serde_json::json!({
                        "status": "incomplete",
                        "steps": [{ "type": "thought", "thought": "exhausted thinking" }]
                    }),
                ),
                tellm_gemini::INCOMPLETE_BEFORE_TEXT,
                vec![
                    serde_json::json!({
                        "type": "user_input",
                        "content": [{ "type": "text", "text": "Keep this fact." }]
                    }),
                    serde_json::json!({
                        "type": "model_output",
                        "content": [{ "type": "text", "text": "Remembered." }]
                    }),
                ],
            ),
            (
                "responses",
                WireFormat::Responses,
                MockResponse::json(
                    200,
                    serde_json::json!({
                        "status": "incomplete",
                        "incomplete_details": { "reason": "max_output_tokens" },
                        "output": [{ "type": "reasoning", "summary": [] }]
                    }),
                ),
                tellm_core::OUTPUT_LIMIT_BEFORE_TEXT,
                compat_turn("Keep this fact.", "Remembered."),
            ),
            (
                "anthropic",
                WireFormat::Anthropic,
                MockResponse::json(
                    200,
                    serde_json::json!({
                        "stop_reason": "max_tokens",
                        "content": [{ "type": "thinking", "thinking": "exhausted budget" }]
                    }),
                ),
                tellm_anthropic::OUTPUT_LIMIT_BEFORE_TEXT,
                compat_turn("Keep this fact.", "Remembered."),
            ),
            (
                "compat",
                WireFormat::Compat,
                MockResponse::json(
                    200,
                    serde_json::json!({
                        "choices": [{
                            "finish_reason": "length",
                            "message": { "role": "assistant", "content": "" }
                        }]
                    }),
                ),
                tellm_core::OUTPUT_LIMIT_BEFORE_TEXT,
                compat_turn("Keep this fact.", "Remembered."),
            ),
        ];

        let cancelled = AtomicBool::new(false);
        for (label, wire_format, mock_reply, expected_diagnostic, turn) in cases {
            let tg = telegram_mock();
            let srv = MockHttpServer::start(vec![mock_reply]);
            let mut handles = mock_handles(&tg, &srv);
            handles.dispatch = dummy_key_provider_dispatcher();
            {
                let mut config = handles.config.lock().await;
                let mut model = test_model(wire_format);
                model.model_name = "test-model".to_string();
                model.base_url = Some(match wire_format {
                    WireFormat::Anthropic | WireFormat::Gemini => srv.base_url().to_string(),
                    WireFormat::Responses | WireFormat::Compat => format!("{}/v1", srv.base_url()),
                });
                config.models.insert("local".to_string(), model);
            }
            let cost_before = {
                let mut rooms = handles.rooms.lock().await;
                let room = rooms.get_or_default(42);
                room.append_turn(wire_format, turn.clone());
                room.cost.record(&initial_reply_cost);
                room.cost
            };

            handle_allowed_message(42, text_message("/summary"), &handles, &cancelled)
                .await
                .unwrap();

            assert_eq!(
                srv.requests().len(),
                1,
                "{label}: mock provider must receive exactly one summary request"
            );
            let notice = sent_texts(&tg)
                .last()
                .cloned()
                .expect("failure notice sent to user");
            assert!(
                notice.contains("continues unchanged")
                    && notice.contains("/summary")
                    && notice.contains("new request")
                    && notice.contains("charge")
                    && notice.contains("plan quota"),
                "{label}: generic summary failure must warn about manual retry cost/quota: {notice}"
            );
            assert!(
                notice.contains("Provider error:") && notice.contains(expected_diagnostic),
                "{label}: generic summary failure must preserve provider diagnostic {expected_diagnostic:?}: {notice}"
            );
            let rooms = handles.rooms.lock().await;
            let room = rooms.get(42).unwrap();
            assert_eq!(
                room.history,
                shared(turn),
                "{label}: history must stay intact"
            );
            assert_eq!(room.summary, None, "{label}: summary must stay unset");
            assert_eq!(room.cost.replies, cost_before.replies + 1, "{label}");
            assert_eq!(
                (room.cost.usd(), room.cost.costed_replies),
                (cost_before.usd(), cost_before.costed_replies),
                "{label}: what it cost is unknown, so the total is a lower bound now"
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancelling_a_worker_before_its_first_poll_cleans_up_inbox_and_registry() {
        let telegram = telegram_mock();
        let provider = MockHttpServer::start(vec![completion("Replacement answer.", 10, 5)]);
        let handles = mock_handles(&telegram, &provider);
        let mut dispatchers = BTreeMap::new();

        // Without yielding on a current-thread runtime, enqueue the first
        // message, abort the worker before its first poll, then enqueue a
        // replacement on the same allowed chat.
        send_to_chat_worker(
            42,
            text_message("first-cancelled"),
            &handles,
            &mut dispatchers,
        );
        let old_inbox = dispatchers[&42].inbox.clone();
        cancel_chat_worker(&handles.workers, 42, true);
        send_to_chat_worker(
            42,
            text_message("second-replacement"),
            &handles,
            &mut dispatchers,
        );

        // Await the aborted first task and let the replacement drain.
        let previous = std::mem::take(&mut dispatchers.get_mut(&42).unwrap().previous);
        assert_eq!(previous.len(), 1);
        for handle in previous {
            let _ = handle.await;
        }
        // Wait until the replacement finishes sending its answer.
        timeout(Duration::from_secs(2), async {
            loop {
                if !sent_texts(&telegram).is_empty() {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("replacement worker should answer");

        // The aborted worker's queue must be released and have zero waiting items.
        assert_eq!(
            old_inbox.waiting_count(),
            0,
            "aborted worker inbox must not retain phantom waiting count"
        );
        assert!(
            old_inbox.state.lock().unwrap().queue.is_empty(),
            "aborted worker inbox must release its queued message"
        );
        assert!(
            !messages_waiting(&handles, 42),
            "drained replacement must have no phantom waiting items"
        );
        assert!(
            request_bodies(&telegram, "sendRichMessage")[0]
                .get("reply_parameters")
                .is_none(),
            "replacement reply must not quote due to phantom waiting items from aborted worker"
        );
        {
            let workers = handles.workers.lock().unwrap();
            let list = workers.get(&42).expect("replacement still active");
            assert_eq!(
                list.len(),
                1,
                "finished aborted worker must not remain registered beside replacement"
            );
        }

        // Shutdown must empty the registry completely.
        stop_chat_workers(dispatchers, &handles.workers).await;
        assert!(
            handles.workers.lock().unwrap().is_empty(),
            "registry must be empty after shutdown"
        );
    }

    #[tokio::test]
    async fn shared_group_delivery_failure_does_not_claim_reply_was_saved() {
        let telegram = MockHttpServer::start_with(|request| {
            if request.path.ends_with("/sendRichMessage") {
                MockResponse::bytes(502, "text/html", b"Bad Gateway")
            } else {
                MockResponse::json(
                    200,
                    serde_json::json!({ "ok": true, "result": { "message_id": 10 } }),
                )
            }
        });
        let provider = MockHttpServer::start(vec![completion("Shared answer.", 10, 5)]);
        let mut handles = mock_handles(&telegram, &provider);
        handles.bot_username = Some("tellm_bot".to_string());
        {
            let mut config = handles.config.lock().await;
            config.telegram.allow(-900);
            handles.access.lock().await.allow_chat(-900);
        }
        let cancelled = AtomicBool::new(false);
        let msg = IncomingMessage {
            message_id: 7,
            chat: tellm_telegram::Chat {
                id: -900,
                title: Some("Team".to_string()),
            },
            from: Some(tellm_telegram::User {
                id: 99,
                is_bot: false,
                first_name: "Alice".to_string(),
                username: Some("alice".to_string()),
                can_read_all_group_messages: None,
            }),
            ..text_message("@tellm_bot hello")
        };

        let error = handle_allowed_message(-900, msg, &handles, &cancelled)
            .await
            .unwrap_err();

        assert!(error.contains("uncertain"), "{error}");
        assert!(
            !error.contains("saved to this chat's history"),
            "shared-group delivery error must not falsely claim the reply was saved: {error}"
        );
        assert!(
            error.contains("not saved"),
            "shared-group delivery error should reflect standalone storage mode: {error}"
        );
        assert_eq!(provider.requests().len(), 1, "model called once");
        assert!(
            handles
                .rooms
                .lock()
                .await
                .get(-900)
                .is_none_or(|room| room.history.is_empty()),
            "shared group room must have zero stored history items"
        );
        let delivery_paths: Vec<String> = telegram
            .requests()
            .into_iter()
            .filter(|req| !req.path.ends_with("/sendChatAction"))
            .map(|req| req.path)
            .collect();
        assert_eq!(delivery_paths, vec!["/bottest-token/sendRichMessage"]);
    }

    #[tokio::test]
    async fn multipart_chunk_failure_reports_partial_delivery_without_inaccurate_part_count() {
        let legacy_send_count = Arc::new(AtomicU64::new(0));
        let legacy_send_count_clone = Arc::clone(&legacy_send_count);
        let telegram = MockHttpServer::start_with(move |request| {
            if request.path.ends_with("/sendRichMessage") {
                MockResponse::json(
                    404,
                    serde_json::json!({
                        "ok": false,
                        "error_code": 404,
                        "description": "Not Found: method not found"
                    }),
                )
            } else if request.path.ends_with("/sendMessage") {
                let n = legacy_send_count_clone.fetch_add(1, Ordering::AcqRel);
                if n == 0 {
                    MockResponse::json(
                        200,
                        serde_json::json!({ "ok": true, "result": { "message_id": 20 } }),
                    )
                } else {
                    MockResponse::bytes(502, "text/html", b"Bad Gateway")
                }
            } else {
                MockResponse::json(200, serde_json::json!({ "ok": true, "result": true }))
            }
        });
        let long_reply = format!(
            "{}\n{}",
            "A".repeat(tellm_telegram::TEXT_CHUNK_SIZE - 10),
            "B".repeat(200)
        );
        let provider = MockHttpServer::start(vec![completion(&long_reply, 100, 50)]);
        let handles = mock_handles(&telegram, &provider);
        let cancelled = AtomicBool::new(false);

        let error = handle_model_message(42, text_message("write long"), &handles, &cancelled)
            .await
            .unwrap_err();

        assert!(error.contains("uncertain"), "{error}");
        assert!(
            error.contains("part of"),
            "later-chunk failure must report partial delivery: {error}"
        );
        assert!(
            !error.contains("part(s)"),
            "delivery error must avoid inaccurate coarse part counts: {error}"
        );
        assert_eq!(provider.requests().len(), 1, "model called once");
        let delivery_paths: Vec<String> = telegram
            .requests()
            .into_iter()
            .filter(|req| !req.path.ends_with("/sendChatAction"))
            .map(|req| req.path)
            .collect();
        assert_eq!(
            delivery_paths,
            vec![
                "/bottest-token/sendRichMessage",
                "/bottest-token/sendMessage",
                "/bottest-token/sendMessage",
            ],
            "chunk 1 must not be replayed when chunk 2 fails"
        );
    }

    #[tokio::test]
    async fn terminal_reset_suppresses_pending_flood_retry_and_preserves_command_order() {
        let poll_count = Arc::new(AtomicU64::new(0));
        let poll_count_clone = Arc::clone(&poll_count);
        let answer_sends = Arc::new(AtomicU64::new(0));
        let answer_sends_clone = Arc::clone(&answer_sends);
        let first_429_seen = Arc::new(tokio::sync::Notify::new());
        let first_429_seen_clone = Arc::clone(&first_429_seen);
        let id_reply_seen = Arc::new(tokio::sync::Notify::new());
        let id_reply_seen_clone = Arc::clone(&id_reply_seen);

        let telegram = MockHttpServer::start_with(move |request| {
            if request.path.ends_with("/getUpdates") {
                let n = poll_count_clone.fetch_add(1, Ordering::AcqRel);
                if n == 0 {
                    MockResponse::json(
                        200,
                        serde_json::json!({
                            "ok": true,
                            "result": [
                                {
                                    "update_id": 1,
                                    "message": {
                                        "message_id": 10,
                                        "chat": { "id": 42 },
                                        "date": 1000,
                                        "text": "old question"
                                    }
                                },
                                {
                                    "update_id": 2,
                                    "message": {
                                        "message_id": 11,
                                        "chat": { "id": 42 },
                                        "date": 1001,
                                        "text": "/id"
                                    }
                                }
                            ]
                        }),
                    )
                } else {
                    MockResponse::json(200, serde_json::json!({ "ok": true, "result": [] }))
                }
            } else if request.path.ends_with("/sendRichMessage") {
                let body = request.json_body();
                let text = shown_text(&body);
                if text.contains("Old answer.") {
                    let attempt = answer_sends_clone.fetch_add(1, Ordering::AcqRel);
                    if attempt == 0 {
                        first_429_seen_clone.notify_one();
                        MockResponse::json(
                            429,
                            serde_json::json!({
                                "ok": false,
                                "error_code": 429,
                                "description": "Too Many Requests: retry after 10",
                                "parameters": { "retry_after": 10 }
                            }),
                        )
                    } else {
                        MockResponse::json(
                            200,
                            serde_json::json!({ "ok": true, "result": { "message_id": 21 } }),
                        )
                    }
                } else {
                    if text.contains("Chat id: 42.") {
                        id_reply_seen_clone.notify_one();
                    }
                    MockResponse::json(
                        200,
                        serde_json::json!({ "ok": true, "result": { "message_id": 22 } }),
                    )
                }
            } else {
                MockResponse::json(200, serde_json::json!({ "ok": true, "result": true }))
            }
        });

        let provider = MockHttpServer::start(vec![completion("Old answer.", 10, 5)]);
        let (mut runtime, handles, terminal_tx, shutdown_tx) =
            poll_test_runtime(&telegram, &provider);
        let mut dispatchers = BTreeMap::new();
        let mut backoff = PollBackoff::new(Duration::from_millis(20), Duration::from_millis(80));

        let poll_task = tokio::spawn(async move {
            let result = runtime
                .run_poll_loop(&handles, &mut dispatchers, 1, &mut backoff)
                .await;
            stop_chat_workers(dispatchers, &handles.workers).await;
            result
        });

        // Wait until the model reply hits its first 429 and enters flood sleep.
        timeout(Duration::from_secs(2), first_429_seen.notified())
            .await
            .expect("first delivery attempt should hit 429");
        // Reset all histories while the retry is sleeping.
        terminal_tx.send(TerminalCommand::Reset).await.unwrap();
        // Queued /id must still execute promptly in order without waiting 10s.
        timeout(Duration::from_secs(2), id_reply_seen.notified())
            .await
            .expect("queued /id command should run promptly after reset suppresses retry");
        shutdown_tx.send(ShutdownReason::Telegram).await.unwrap();
        poll_task.await.unwrap().unwrap();

        assert_eq!(
            answer_sends.load(Ordering::Acquire),
            1,
            "pending retry after reset must not send the pre-reset answer"
        );
        let texts = sent_texts(&telegram);
        assert!(
            texts.iter().any(|text| text.contains("Chat id: 42.")),
            "queued /id command must still be answered in order: {texts:?}"
        );
        assert!(
            !texts.iter().any(|text| text.contains("tellm error:")),
            "suppressed retry must not post an error into the reset chat: {texts:?}"
        );
    }

    #[tokio::test]
    async fn terminal_reset_suppresses_stale_summary_failure_notice_retry_and_preserves_order() {
        // Part 1: with terminal reset during the 429 retry wait, the stale
        // failure notice retry is suppressed and a queued /id runs promptly.
        let poll_count = Arc::new(AtomicU64::new(0));
        let poll_count_clone = Arc::clone(&poll_count);
        let failure_notice_attempts = Arc::new(AtomicU64::new(0));
        let failure_notice_attempts_clone = Arc::clone(&failure_notice_attempts);
        let first_429_seen = Arc::new(tokio::sync::Notify::new());
        let first_429_seen_clone = Arc::clone(&first_429_seen);
        let id_reply_seen = Arc::new(tokio::sync::Notify::new());
        let id_reply_seen_clone = Arc::clone(&id_reply_seen);

        let telegram = MockHttpServer::start_with(move |request| {
            if request.path.ends_with("/getUpdates") {
                let n = poll_count_clone.fetch_add(1, Ordering::AcqRel);
                if n == 0 {
                    MockResponse::json(
                        200,
                        serde_json::json!({
                            "ok": true,
                            "result": [
                                {
                                    "update_id": 1,
                                    "message": {
                                        "message_id": 10,
                                        "chat": { "id": 42 },
                                        "date": 1000,
                                        "text": "/summary"
                                    }
                                },
                                {
                                    "update_id": 2,
                                    "message": {
                                        "message_id": 11,
                                        "chat": { "id": 42 },
                                        "date": 1001,
                                        "text": "/id"
                                    }
                                }
                            ]
                        }),
                    )
                } else {
                    MockResponse::json(200, serde_json::json!({ "ok": true, "result": [] }))
                }
            } else if request.path.ends_with("/sendRichMessage") {
                let body = request.json_body();
                let text = shown_text(&body);
                if text.contains("Couldn't summarize") {
                    let attempt = failure_notice_attempts_clone.fetch_add(1, Ordering::AcqRel);
                    if attempt == 0 {
                        first_429_seen_clone.notify_one();
                        MockResponse::json(
                            429,
                            serde_json::json!({
                                "ok": false,
                                "error_code": 429,
                                "description": "Too Many Requests: retry after 10",
                                "parameters": { "retry_after": 10 }
                            }),
                        )
                    } else {
                        MockResponse::json(
                            200,
                            serde_json::json!({ "ok": true, "result": { "message_id": 21 } }),
                        )
                    }
                } else {
                    if text.contains("Chat id: 42.") {
                        id_reply_seen_clone.notify_one();
                    }
                    MockResponse::json(
                        200,
                        serde_json::json!({ "ok": true, "result": { "message_id": 22 } }),
                    )
                }
            } else {
                MockResponse::json(200, serde_json::json!({ "ok": true, "result": true }))
            }
        });

        let provider = MockHttpServer::start(vec![MockResponse::json(
            200,
            serde_json::json!({
                "choices": [{
                    "finish_reason": "length",
                    "message": { "role": "assistant", "content": "Partial summary" }
                }]
            }),
        )]);
        let (mut runtime, handles, terminal_tx, shutdown_tx) =
            poll_test_runtime(&telegram, &provider);
        handles.rooms.lock().await.get_or_default(42).append_turn(
            WireFormat::Compat,
            compat_turn("Initial question", "Initial answer"),
        );
        let rooms_check = Arc::clone(&handles.rooms);
        let mut dispatchers = BTreeMap::new();
        let mut backoff = PollBackoff::new(Duration::from_millis(20), Duration::from_millis(80));

        let poll_task = tokio::spawn(async move {
            let result = runtime
                .run_poll_loop(&handles, &mut dispatchers, 1, &mut backoff)
                .await;
            stop_chat_workers(dispatchers, &handles.workers).await;
            result
        });

        timeout(Duration::from_secs(2), first_429_seen.notified())
            .await
            .expect("first summary failure notice attempt should hit 429");
        terminal_tx.send(TerminalCommand::Reset).await.unwrap();
        timeout(Duration::from_secs(2), id_reply_seen.notified())
            .await
            .expect("queued /id command should run promptly after reset suppresses notice retry");
        shutdown_tx.send(ShutdownReason::Telegram).await.unwrap();
        poll_task.await.unwrap().unwrap();

        assert_eq!(
            failure_notice_attempts.load(Ordering::Acquire),
            1,
            "stale summary failure notice must not retry after terminal reset"
        );
        assert_eq!(provider.requests().len(), 1, "exactly one provider call");
        assert!(
            rooms_check
                .lock()
                .await
                .get(42)
                .is_none_or(|room| room.history.is_empty()),
            "history must remain cleared after terminal reset"
        );
        let texts = sent_texts(&telegram);
        assert!(
            texts.iter().any(|text| text.contains("Chat id: 42.")),
            "queued /id must be answered in order: {texts:?}"
        );
        assert!(
            !texts.iter().any(|text| text.contains("tellm error:")),
            "suppressed failure notice must not post a tellm error: {texts:?}"
        );

        // Part 2: without terminal reset, a retryable 429 on the summary
        // failure notice still retries and succeeds, leaving history intact.
        let retry_attempts = Arc::new(AtomicU64::new(0));
        let retry_attempts_clone = Arc::clone(&retry_attempts);
        let tg_no_reset = MockHttpServer::start_with(move |request| {
            if request.path.ends_with("/sendRichMessage") {
                let attempt = retry_attempts_clone.fetch_add(1, Ordering::AcqRel);
                if attempt == 0 {
                    MockResponse::json(
                        429,
                        serde_json::json!({
                            "ok": false,
                            "error_code": 429,
                            "description": "Too Many Requests: retry after 1",
                            "parameters": { "retry_after": 1 }
                        }),
                    )
                } else {
                    MockResponse::json(
                        200,
                        serde_json::json!({ "ok": true, "result": { "message_id": 31 } }),
                    )
                }
            } else {
                MockResponse::json(200, serde_json::json!({ "ok": true, "result": true }))
            }
        });
        let provider_no_reset = MockHttpServer::start(vec![MockResponse::json(
            200,
            serde_json::json!({
                "choices": [{
                    "finish_reason": "length",
                    "message": { "role": "assistant", "content": "Partial summary" }
                }]
            }),
        )]);
        let handles_no_reset = mock_handles(&tg_no_reset, &provider_no_reset);
        let existing_turn = compat_turn("Keep me", "Kept");
        handles_no_reset
            .rooms
            .lock()
            .await
            .get_or_default(42)
            .append_turn(WireFormat::Compat, existing_turn.clone());
        let cancelled = AtomicBool::new(false);

        handle_allowed_message(42, text_message("/summary"), &handles_no_reset, &cancelled)
            .await
            .unwrap();

        assert_eq!(
            retry_attempts.load(Ordering::Acquire),
            2,
            "without reset, retryable 429 on summary failure notice must retry and succeed"
        );
        assert_eq!(provider_no_reset.requests().len(), 1);
        assert_eq!(
            handles_no_reset.rooms.lock().await.get(42).unwrap().history,
            shared(existing_turn),
            "history must remain intact after incomplete summary"
        );
    }

    fn test_model(wire_format: WireFormat) -> ModelConfig {
        ModelConfig {
            wire_format,
            model_name: "model".to_string(),
            base_url: None,
            allow_insecure_http: false,
            api_key_secret: Some("secret".to_string()),
            auth: tellm_config::ModelAuth::ApiKey,
            thinking: tellm_core::ThinkingLevel::default(),
            max_effort: None,
            off_effort: None,
            max_output_tokens: None,
            summary_tokens: None,
            context_window: None,
            price: None,
            researcher: None,
            request: BTreeMap::new(),
        }
    }
}
