//! Core types shared by every tellm crate: the unified chat model and the
//! [`Provider`] trait that each wire-format crate implements.
//!
//! # The opaque-history rule
//!
//! Provider conversations carry state that providers require back **verbatim**
//! on later turns: Anthropic web-search results include `encrypted_content`
//! (missing or modified ⇒ 400 validation error), and OpenAI Responses
//! reasoning/function-call items must be replayed in stateless usage. A
//! "clean" unified history type would destroy that state and break multi-turn
//! behavior the moment server-side tools are involved.
//!
//! Therefore: **conversation history is stored as provider-native JSON items**
//! ([`ChatRequest::history`]), opaque to the runtime and owned by the provider
//! crate that produced them. The unified types are the *construction* API for
//! new user input ([`ChatRequest::input`]) and the *extraction* API for
//! display ([`ChatResponse::text`] / [`ChatResponse::images`]). Each provider
//! returns [`ChatResponse::turn_items`] — the full exchange in its own history
//! shape — which the runtime appends to the room's history verbatim. Switching
//! a room's wire format resets the opaque history.
//!
//! # Research
//!
//! A main model may be offered one built-in function, [`research`], instead
//! of its provider's own web search. The runtime answers each call with a
//! separate request to the room's research model and continues the turn with
//! the findings; see the [`research`] module.

use core::future::Future;
use std::sync::Arc;

use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize, Serializer};

/// Unified reasoning depth. Translated per wire format:
///
/// | Level  | Anthropic Messages                          | OpenAI/xAI Responses  | Chat completions      |
/// |--------|---------------------------------------------|-----------------------|-----------------------|
/// | Off    | omit `thinking`                             | omit `reasoning`      | omit `reasoning_effort` |
/// | Low..Max | `thinking: {type: "adaptive"}` + `output_config.effort` | `reasoning.effort`    | `reasoning_effort`    |
///
/// Gemini Interactions uses `generation_config.thinking_level`, and Off omits
/// the parameter.
///
/// Low, Medium and High carry the same value everywhere. The two ends differ
/// per model, so each provider client takes them from the model's config:
/// `max_effort` for `Max`, falling back to its wire format's default top
/// tier, and `off_effort` for `Off`, falling back to omitting the parameter
/// as the table shows.
///
/// Caveat on `Off`: without an `off_effort` it means "don't request
/// reasoning", implemented by omitting the parameter. On models where
/// adaptive thinking is on by default (and where an explicit disable is
/// rejected), the model may still think, at whatever its default is —
/// user-facing text must not promise "no thinking".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    Off,
    Low,
    #[default]
    Medium,
    High,
    Max,
}

impl ThinkingLevel {
    /// The provider value for this level. `Low`, `Medium` and `High` map to
    /// their own names on every wire format. `Off` is the model's
    /// `off_effort`, or `None` (omit the field) when that is unset, and `Max`
    /// is its `max_effort`, else the wire format's `default_max`.
    pub fn effort<'a>(
        self,
        off_effort: Option<&'a str>,
        max_effort: Option<&'a str>,
        default_max: &'a str,
    ) -> Option<&'a str> {
        match self {
            Self::Off => off_effort,
            Self::Low => Some("low"),
            Self::Medium => Some("medium"),
            Self::High => Some("high"),
            Self::Max => Some(max_effort.unwrap_or(default_max)),
        }
    }
}

/// A base URL without trailing slashes, so paths can be appended with `/`.
pub fn trim_trailing_slash(mut value: String) -> String {
    while value.ends_with('/') {
        value.pop();
    }
    value
}

/// One piece of new user input. Images and files are passed through natively
/// to providers that accept them (Anthropic `document`/`image` blocks, OpenAI
/// `input_file`/`input_image`) — tellm never extracts or converts file
/// contents itself. A text file comes as its `Text`; a `Document` is any other
/// file, told apart by its `media_type`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text {
        text: String,
    },
    Image {
        media_type: String,
        base64: String,
    },
    Document {
        media_type: String,
        base64: String,
        name: Option<String>,
    },
}

/// The unified, provider-agnostic request.
#[derive(Debug, Clone, Default)]
pub struct ChatRequest {
    pub model: String,
    /// Kept byte-stable by the runtime so Anthropic prompt caching works —
    /// never interpolate timestamps or per-request values here.
    pub system: Option<String>,
    /// Provider-native history: the concatenation of `turn_items` from prior
    /// [`ChatResponse`]s of the **same wire format** (and normally the same
    /// model). Opaque to the runtime; interpreted only by the provider crate,
    /// which is also the only one to rewrite a kept turn after the runtime
    /// dropped or summarized earlier turns or changed the tool list. An item can
    /// hold a whole file, so requests share the stored items (see [`shared`]).
    pub history: Vec<Arc<serde_json::Value>>,
    /// The new user turn, unified. Empty on a continuation that only
    /// carries [`ChatRequest::research_results`].
    pub input: Vec<ContentPart>,
    pub thinking: ThinkingLevel,
    pub web_search: bool,
    pub image_generation: bool,
    /// Offers the model the built-in [`research`] function. The runtime sets
    /// it instead of `web_search`, never together with it. Its definition is
    /// fixed, so the tool list stays byte-stable for prompt caching.
    pub research: bool,
    /// Answers to the research calls of the previous request of this turn,
    /// one per call. A request that carries them continues that turn:
    /// `history` ends with the calls, and `input` is normally empty.
    pub research_results: Vec<research::ResearchResult>,
    /// No later request normally sends this one's input again: a shared
    /// group's standalone turn, a research brief, or a message-mode turn,
    /// whose exchange the room keeps only so that a switch to `/mode chat`
    /// can continue from it (that next request then reads it uncached). A
    /// provider crate may then skip writing the input to its prompt cache,
    /// but only when the request offers no tools, whose continuations and
    /// results read it back, and never for a reusable prefix such as the
    /// system prompt. Set from the room's mode, not from an empty history: a
    /// chat's first turn is read back by its second.
    pub one_off: bool,
    /// The most requests the reply may take, for a caller that counts them:
    /// a provider can pause a reply partway (Anthropic's `pause_turn`), and
    /// going on with it is one more. `None` leaves that to the provider crate.
    pub max_requests: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct GeneratedImage {
    pub media_type: String,
    pub base64: String,
}

/// What one reply was billed for, normalized into disjoint buckets so a
/// price table applies directly. Providers report usage in different shapes:
/// OpenAI-style APIs count cache reads and writes inside their input total,
/// while Anthropic reports them beside it. Each wire-format crate converts its
/// own shape, so a token is counted in exactly one input bucket.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Usage {
    /// Input tokens billed at the full input rate: neither read from nor
    /// written to the provider's prompt cache.
    pub input_tokens: u64,
    /// Input tokens read from the provider's prompt cache.
    pub cached_input_tokens: u64,
    /// Input tokens written to the provider's prompt cache.
    pub cache_write_tokens: u64,
    /// Output tokens, reasoning included; providers bill reasoning as output.
    pub output_tokens: u64,
    /// The part of `output_tokens` spent on reasoning, for display only.
    pub reasoning_tokens: u64,
    /// Provider-native web searches to price, as reported or inferred.
    pub web_searches: u64,
    /// Web actions outside that count, such as opening a page. These still
    /// affect the conversation's size and whether research used the web.
    pub other_web_actions: u64,
    /// The cost the provider says it charged for the reply, in US dollars,
    /// when the provider reports one (xAI, OpenRouter).
    pub reported_cost_usd: Option<f64>,
    /// Tokens the conversation holds after this reply, when that is not its
    /// input plus output: a reply that took several requests is billed for
    /// all of them, but each request resent everything before it, so only
    /// the last one measures the conversation. `None` means input plus
    /// output; [`Usage::add`] sets it. Read it through [`Usage::context_size`].
    pub context_tokens: Option<u64>,
}

impl Usage {
    /// Adds the usage of another request that belongs to the same reply, such
    /// as an Anthropic `pause_turn` continuation. A reported cost survives
    /// only when both sides report one, since a partial sum would understate
    /// the reply.
    pub fn add(&mut self, other: &Usage) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.cached_input_tokens = self
            .cached_input_tokens
            .saturating_add(other.cached_input_tokens);
        self.cache_write_tokens = self
            .cache_write_tokens
            .saturating_add(other.cache_write_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(other.reasoning_tokens);
        self.web_searches = self.web_searches.saturating_add(other.web_searches);
        self.other_web_actions = self
            .other_web_actions
            .saturating_add(other.other_web_actions);
        self.reported_cost_usd = match (self.reported_cost_usd, other.reported_cost_usd) {
            (Some(left), Some(right)) => Some(left + right),
            _ => None,
        };
        // `other` came later and resent everything before it.
        self.context_tokens = Some(other.context_size());
    }

    /// What requests that belong together used: their sum, and each on its
    /// own. Both are unknown when one of them reported nothing, since a
    /// partial sum would understate the rest.
    pub fn of_requests(answered: &[Option<Usage>]) -> (Option<Usage>, Vec<Usage>) {
        let Some(usages) = answered.iter().copied().collect::<Option<Vec<_>>>() else {
            return (None, Vec::new());
        };
        let sum = usages.iter().copied().reduce(|mut sum, usage| {
            sum.add(&usage);
            sum
        });
        (sum, usages)
    }

    pub fn used_web(&self) -> bool {
        self.web_searches > 0 || self.other_web_actions > 0
    }

    /// The conversation's size after this reply, in tokens.
    pub fn context_size(&self) -> u64 {
        self.context_tokens
            .unwrap_or_else(|| self.total_input_tokens().saturating_add(self.output_tokens))
    }

    /// Every input token the reply was billed for, in any bucket.
    pub fn total_input_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.cached_input_tokens)
            .saturating_add(self.cache_write_tokens)
    }
}

/// A completed model reply. No streaming: Telegram delivers whole messages,
/// so providers are called in non-streaming mode by design.
#[derive(Debug, Clone, Default)]
pub struct ChatResponse {
    /// Display text, extracted for Telegram delivery.
    pub text: String,
    /// Generated images extracted from a provider-native response.
    pub images: Vec<GeneratedImage>,
    /// This full exchange (user turn + assistant turn) in the provider's own
    /// history shape, to be appended to the room history verbatim. Carries
    /// the opaque state (encrypted search results, reasoning items) the
    /// provider requires on later turns — do not filter or reshape it.
    pub turn_items: Vec<serde_json::Value>,
    /// What the reply was billed for, summed over every request it took;
    /// [`Usage::context_size`] gives the conversation's size after it.
    /// `None` when the provider sent no usage block.
    pub usage: Option<Usage>,
    /// What each provider request behind this reply reported, in order, so
    /// request-scoped price tiers (such as long-context multipliers) apply to
    /// each request separately before summing costs; `None` where one
    /// reported nothing. Empty for a reply that took a single request, which
    /// [`Self::usage`] describes.
    pub request_usages: Vec<Option<Usage>>,
    /// Research calls the model made, in its order. When there are any, the
    /// turn is unfinished: `turn_items` end with the calls, and the runtime
    /// must answer every one of them in a continuation request before the
    /// turn can be stored, because a call without its answer makes every
    /// later request of the conversation fail.
    pub research_calls: Vec<research::ResearchCall>,
    /// Whether the provider stopped the reply before it finished (such as
    /// hitting an output limit, context window, or `status: "incomplete"`).
    /// Ordinary replies still show their partial content with a closing note;
    /// callers that require a finished result (such as `/summary`) check this
    /// flag rather than inspecting display text.
    pub incomplete: bool,
}

impl ChatResponse {
    /// What each of the reply's requests reported, one entry per request.
    pub fn answered_requests(&self) -> Vec<Option<Usage>> {
        if self.request_usages.is_empty() {
            vec![self.usage]
        } else {
            self.request_usages.clone()
        }
    }

    /// The usages that make up [`Self::usage`], or none when it is unknown.
    pub fn billable_usages(&self) -> Vec<Usage> {
        Usage::of_requests(&self.answered_requests()).1
    }
}

/// The one function tellm offers a model (DESIGN.md § Research): a request
/// to a separate research model, which searches the web with its provider's
/// own search and answers with condensed findings. Each wire-format crate
/// declares it in its own tool shape from these constants, so the
/// definition is the same on every request and stays in the cached prefix.
pub mod research {
    use serde_json::{Value, json};

    /// The function's name.
    pub const TOOL_NAME: &str = "research";
    /// Its one parameter.
    pub const BRIEF_PARAMETER: &str = "brief";
    /// How many research calls one user message may make. Calls over it are
    /// answered with a note instead of a search; the description states the
    /// limit so the model plans for it.
    pub const MAX_CALLS_PER_MESSAGE: usize = 3;
    /// What the model reads about the function. The research model sees the
    /// brief and nothing else, so the brief must stand on its own; it keeps
    /// no memory between calls, so a follow-up restates what is known.
    pub const TOOL_DESCRIPTION: &str = "Look up facts on the web through a separate research \
        assistant, which searches and returns condensed findings with their sources. Call it \
        only when your answer depends on facts you cannot state reliably from your own \
        knowledge: anything that may have changed since your training (news, prices, \
        schedules, versions, availability, rules) or specifics you are unsure of. Don't call it \
        for what you know well. The assistant sees only the brief, nothing of this \
        conversation, and remembers no earlier call: make each brief self-contained, saying \
        what to find, why, and any constraints such as place, period, units or language, and \
        for a follow-up, what is already known and what is still missing. Include personal \
        details only when the search needs them. When your answer uses the findings, cite \
        their sources inline as Markdown links. You can call it at most 3 times per message; \
        calls made together run in parallel.";
    /// What the model reads about the brief.
    pub const BRIEF_DESCRIPTION: &str =
        "The self-contained research request: what to find, why, and any constraints.";

    /// The parameters as a JSON Schema object. It meets OpenAI's strict
    /// mode (every property required, no additional properties) and is a
    /// plain object schema for Anthropic's `input_schema`.
    pub fn parameters_schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                BRIEF_PARAMETER: {
                    "type": "string",
                    "description": BRIEF_DESCRIPTION,
                }
            },
            "required": [BRIEF_PARAMETER],
            "additionalProperties": false,
        })
    }

    /// The brief in a call's arguments object, trimmed, or `None` when it is
    /// missing, not a string, or blank.
    pub fn brief_from_arguments(arguments: &Value) -> Option<String> {
        let brief = arguments.get(BRIEF_PARAMETER)?.as_str()?.trim();
        (!brief.is_empty()).then(|| brief.to_string())
    }

    /// A research call and its answer as plain text, for a stored turn whose
    /// conversation no longer declares the function (web search turned off):
    /// the model keeps the facts without a call to a function it lacks.
    pub fn exchange_as_text(brief: &str, findings: &str) -> String {
        format!("(Earlier web research. Brief: {brief}\n\nFindings: {findings})")
    }

    /// A function call the model made in a reply.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ResearchCall {
        /// The provider's id for the call; its answer must name it.
        pub call_id: String,
        /// The brief, or `None` when the call named another function or its
        /// arguments could not be read. Such a call still gets an answer.
        pub brief: Option<String>,
    }

    /// The answer to one [`ResearchCall`].
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ResearchResult {
        pub call_id: String,
        pub output: String,
    }

    /// A web source a research model's reply cites.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct CitedSource {
        pub title: String,
        pub url: String,
    }

    /// The sources named by `url_citation` annotations, the shape OpenAI
    /// Responses and Gemini Interactions share (`type`, `url`, `title`): in
    /// order of first citation, without repeats or empty URLs. Annotations
    /// of other types are skipped.
    pub fn sources_from_annotations<'a>(
        annotations: impl IntoIterator<Item = &'a Value>,
    ) -> Vec<CitedSource> {
        let mut sources: Vec<CitedSource> = Vec::new();
        for annotation in annotations {
            if annotation.get("type").and_then(Value::as_str) != Some("url_citation") {
                continue;
            }
            let Some(url) = annotation
                .get("url")
                .and_then(Value::as_str)
                .filter(|url| !url.is_empty())
            else {
                continue;
            };
            if sources.iter().any(|source| source.url == url) {
                continue;
            }
            let title = annotation
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or_default();
            sources.push(CitedSource {
                title: title.to_string(),
                url: url.to_string(),
            });
        }
        sources
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    /// The caller withdrew the turn before the next request went out.
    #[error("request cancelled")]
    Cancelled,
    /// Shown with its causes (see [`http_error_text`]), so a timeout and a
    /// dropped connection read differently in the log and the chat.
    #[error("http error: {}", http_error_text(.0))]
    Http(#[from] reqwest::Error),
    #[error("api error {status}: {message}")]
    Api { status: u16, message: String },
    /// The provider said the request is too large: over the model's context
    /// window, or over the bytes it takes in one request. A wire-format crate
    /// returns this only for the error its provider documents for that;
    /// anything else stays [`Self::Api`].
    #[error("the request is too large for the model (api error {status}: {message})")]
    ContextWindowExceeded { status: u16, message: String },
    /// The account's usage allowance is used up, so the same request won't
    /// succeed until the provider resets it. Returned only where a provider
    /// documents a code for that (a ChatGPT plan's usage limit); anything
    /// else stays [`Self::Api`].
    #[error("usage limit reached (api error {status}: {message})")]
    UsageLimit { status: u16, message: String },
    #[error("model refused the request: {0}")]
    Refusal(String),
    #[error("not supported by this provider: {0}")]
    Unsupported(String),
    /// `error`, but only after the model had run: its reply can't be used,
    /// or a later request of the same reply failed. A request turned down
    /// before the model ran costs nothing; this one was probably billed, so
    /// nothing sends it again on its own.
    #[error("{error}")]
    AfterAnswers {
        error: Box<ProviderError>,
        /// What each request the model answered reported, in order; `None`
        /// where a reply carried no usage.
        usages: Vec<Option<Usage>>,
    },
}

impl ProviderError {
    /// This error as one that came after the model had answered requests.
    /// Without any it stays as it is.
    pub fn after_answers(self, mut usages: Vec<Option<Usage>>) -> Self {
        let error = match self {
            Self::AfterAnswers {
                error,
                usages: later,
            } => {
                usages.extend(later);
                error
            }
            error if usages.is_empty() => return error,
            error => Box::new(error),
        };
        Self::AfterAnswers { error, usages }
    }

    /// What went wrong, whether or not the model had run.
    pub fn cause(&self) -> &Self {
        match self {
            Self::AfterAnswers { error, .. } => error,
            error => error,
        }
    }
}

/// A transport error followed by its causes. reqwest's own message names
/// only the stage, as in "error sending request for url (…)", which reads
/// the same for the request timeout and for a connection the other end
/// closed; the reason ("operation timed out", "connection closed before
/// message completed") is in its source chain. A cause whose text the line
/// already holds is skipped, since hyper and the OS can repeat one.
pub fn http_error_text(error: &reqwest::Error) -> String {
    let mut text = error.to_string();
    let mut source = std::error::Error::source(error);
    while let Some(cause) = source {
        let cause_text = cause.to_string();
        if !cause_text.is_empty() && !text.contains(&cause_text) {
            text.push_str(": ");
            text.push_str(&cause_text);
        }
        source = cause.source();
    }
    text
}

/// Implemented by each wire-format crate (`tellm-anthropic`, `tellm-openai`,
/// `tellm-compat`, `tellm-gemini`). Dispatch is by enum in the binary — no
/// trait objects needed for four known variants.
pub trait Provider {
    fn chat(
        &self,
        request: &ChatRequest,
    ) -> impl Future<Output = Result<ChatResponse, ProviderError>> + Send;
}

/// A provider response whose body has been read: the JSON of a success, or
/// the status and JSON body of an error, which each wire-format crate turns
/// into its own [`ProviderError`].
#[derive(Debug)]
pub enum ProviderReply {
    Success(serde_json::Value),
    Error {
        status: u16,
        body: serde_json::Value,
    },
}

/// Longest stretch of a non-JSON error body kept in an error message.
const ERROR_TEXT_LIMIT: usize = 300;

/// Reads a provider response, looking at the status before the body. A
/// success must be JSON. An error body is often not: a proxy, gateway or
/// load balancer in front of the API answers with an HTML or plain-text
/// page. Decoding that as JSON would hide the status behind a parse error,
/// so such a body becomes [`ProviderError::Api`] with the status and a
/// short excerpt (an HTML page's title, when it has one).
pub async fn read_provider_response(
    response: reqwest::Response,
) -> Result<ProviderReply, ProviderError> {
    let status = response.status();
    let bytes = response.bytes().await?;
    let parsed = serde_json::from_slice::<serde_json::Value>(&bytes);
    if status.is_success() {
        return parsed
            .map(ProviderReply::Success)
            .map_err(|error| ProviderError::Api {
                status: status.as_u16(),
                message: format!("the response body is not JSON ({error})"),
            });
    }
    match parsed {
        Ok(body) => Ok(ProviderReply::Error {
            status: status.as_u16(),
            body,
        }),
        Err(_) => Err(ProviderError::Api {
            status: status.as_u16(),
            message: error_text(&bytes),
        }),
    }
}

/// A short, single-line description of a non-JSON error body.
fn error_text(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return "empty response body".to_string();
    }
    let excerpt = if trimmed.starts_with('<') {
        let lower = trimmed.to_ascii_lowercase();
        match (lower.find("<title>"), lower.find("</title>")) {
            (Some(start), Some(end)) if start + 7 <= end => &trimmed[start + 7..end],
            _ => return "an HTML error page".to_string(),
        }
    } else {
        trimmed
    };
    let mut line = excerpt.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.len() > ERROR_TEXT_LIMIT {
        let mut cut = ERROR_TEXT_LIMIT;
        while !line.is_char_boundary(cut) {
            cut -= 1;
        }
        line.truncate(cut);
        line.push('…');
    }
    line
}

/// Refuses an input image whose media type `supported` rejects, before the
/// request is sent. Telegram passes a file's type through as the sender's
/// client named it, so an image sent as a file can be HEIC, TIFF or SVG; the
/// error names the type so the runtime can suggest sending a photo instead.
pub fn check_image_types(
    input: &[ContentPart],
    endpoint: &str,
    supported: impl Fn(&str) -> bool,
) -> Result<(), ProviderError> {
    for part in input {
        if let ContentPart::Image { media_type, .. } = part
            && !supported(media_type)
        {
            return Err(ProviderError::Unsupported(format!(
                "{endpoint} does not support image media type {media_type}"
            )));
        }
    }
    Ok(())
}

/// Refuses a file whose media type `supported` rejects, before the request
/// is sent. A provider that ignored the file would bill an answer to its
/// caption alone. The error names the type, so the runtime can suggest a way
/// around it, and the file.
pub fn check_file_types(
    input: &[ContentPart],
    endpoint: &str,
    supported: impl Fn(&str) -> bool,
) -> Result<(), ProviderError> {
    for part in input {
        if let ContentPart::Document {
            media_type, name, ..
        } = part
            && !supported(media_type)
        {
            return Err(unsupported_file(endpoint, media_type, name.as_deref()));
        }
    }
    Ok(())
}

/// The error of [`check_file_types`] for one file.
pub fn unsupported_file(endpoint: &str, media_type: &str, name: Option<&str>) -> ProviderError {
    let name = name.unwrap_or("no name");
    ProviderError::Unsupported(format!(
        "{endpoint} does not support {media_type} files ({name})"
    ))
}

/// Appended to the text of a reply that stopped at the provider's output
/// limit, so a cut-off answer is not mistaken for a finished one. Only the
/// user sees it: the stored `turn_items` keep the model's own content.
pub const CUT_OFF_NOTE: &str = "\n\n(Reply cut off: it reached the output limit.)";
/// Error message for a reply that reached the provider's output limit before
/// any text. Storing such a turn would keep a question nobody saw answered.
pub const OUTPUT_LIMIT_BEFORE_TEXT: &str =
    "the reply reached the provider's output limit before any answer text";

/// Conversation items that a stored history and the requests built from it
/// can hold together, without a copy for each.
pub fn shared(items: Vec<serde_json::Value>) -> Vec<Arc<serde_json::Value>> {
    items.into_iter().map(Arc::new).collect()
}

/// `object` with one more field, moved into it: `json!` copies every value it
/// is given, and these can hold whole files.
pub fn with_field(
    mut object: serde_json::Value,
    name: &str,
    value: impl Into<serde_json::Value>,
) -> serde_json::Value {
    object[name] = value.into();
    object
}

/// A provider request that only borrows its conversation: the items go
/// straight from where they are stored into the bytes sent. Copying them into
/// one JSON value first would hold every file of the chat in memory again.
#[derive(Debug)]
pub struct RequestBody<T> {
    /// Every other field, as a JSON object.
    pub fields: serde_json::Value,
    /// The field the conversation goes in. One of that name in `fields` is
    /// not sent.
    pub conversation_field: &'static str,
    pub conversation: Vec<T>,
}

impl<T: Serialize> RequestBody<T> {
    /// The JSON to send. It is measured first, so its buffer has the right
    /// size from the start: one that grows is copied each time it doubles,
    /// which can take three times the size of the request.
    pub fn to_bytes(&self) -> Vec<u8> {
        struct Size(usize);
        impl std::io::Write for Size {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0 += bytes.len();
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        const SERIALIZES: &str = "JSON values always serialize";
        let mut size = Size(0);
        serde_json::to_writer(&mut size, self).expect(SERIALIZES);
        let mut bytes = Vec::with_capacity(size.0);
        serde_json::to_writer(&mut bytes, self).expect(SERIALIZES);
        bytes
    }
}

impl<T: Serialize> Serialize for RequestBody<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut body = serializer.serialize_map(None)?;
        for (name, value) in self.fields.as_object().into_iter().flatten() {
            if name != self.conversation_field {
                body.serialize_entry(name, value)?;
            }
        }
        body.serialize_entry(self.conversation_field, &self.conversation)?;
        body.end()
    }
}

/// Merges extra per-model request fields into a provider request JSON object
/// without overwriting any key already set by tellm. When both `body` and
/// `extra` hold a JSON object under the same key (for example Gemini's
/// `generation_config`, Anthropic's `output_config`, or OpenAI's `reasoning`),
/// nested keys are merged recursively so tellm's own subkeys stay intact.
pub fn merge_request_fields(
    body: &mut serde_json::Value,
    extra: &serde_json::Map<String, serde_json::Value>,
) {
    let Some(target) = body.as_object_mut() else {
        return;
    };
    merge_object_missing(target, extra);
}

fn merge_object_missing(
    target: &mut serde_json::Map<String, serde_json::Value>,
    extra: &serde_json::Map<String, serde_json::Value>,
) {
    for (key, value) in extra {
        match (target.get_mut(key), value) {
            (Some(serde_json::Value::Object(existing)), serde_json::Value::Object(nested)) => {
                merge_object_missing(existing, nested);
            }
            (Some(_), _) => {
                // Defense in depth: tellm's own fields always win;
                // Config::validate rejects reserved keys up front.
            }
            (None, _) => {
                target.insert(key.clone(), value.clone());
            }
        }
    }
}

/// Reads a non-negative integer token count from a provider usage object.
/// Missing, negative, or non-integer values count as zero, so a provider that
/// omits a field never fails the reply it belongs to.
pub fn usage_count(value: &serde_json::Value, pointer: &str) -> u64 {
    value
        .pointer(pointer)
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_request_body_sends_the_borrowed_conversation_once_beside_its_fields() {
        let stored = shared(vec![json!({ "role": "user", "content": "hi" })]);
        let body = RequestBody {
            fields: json!({ "model": "m", "input": "from the config", "store": false }),
            conversation_field: "input",
            conversation: stored.iter().map(Arc::as_ref).collect(),
        };
        let sent = String::from_utf8(body.to_bytes()).unwrap();
        assert_eq!(sent.matches("\"input\"").count(), 1, "{sent}");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&sent).unwrap(),
            json!({
                "model": "m",
                "store": false,
                "input": [{ "role": "user", "content": "hi" }]
            })
        );
    }

    #[test]
    fn an_error_after_answers_keeps_its_text_and_every_answers_usage() {
        let error = || ProviderError::Api {
            status: 500,
            message: "boom".to_string(),
        };
        let usage = |input_tokens| {
            Some(Usage {
                input_tokens,
                ..Usage::default()
            })
        };

        assert!(matches!(
            error().after_answers(Vec::new()),
            ProviderError::Api { .. }
        ));

        let error = error()
            .after_answers(vec![usage(2)])
            .after_answers(Vec::new())
            .after_answers(vec![usage(1), None]);
        assert_eq!(error.to_string(), "api error 500: boom");
        assert!(matches!(
            error.cause(),
            ProviderError::Api { status: 500, .. }
        ));
        let ProviderError::AfterAnswers { usages, .. } = error else {
            panic!("{error:?}");
        };
        assert_eq!(usages, [usage(1), None, usage(2)], "in order");
    }

    #[test]
    fn usage_add_sums_tokens_and_keeps_a_cost_only_when_both_report_one() {
        let mut total = Usage {
            input_tokens: 10,
            cached_input_tokens: 1,
            cache_write_tokens: 2,
            output_tokens: 5,
            reasoning_tokens: 3,
            web_searches: 1,
            other_web_actions: 3,
            reported_cost_usd: Some(0.5),
            context_tokens: None,
        };
        total.add(&Usage {
            input_tokens: 4,
            cached_input_tokens: 6,
            cache_write_tokens: 0,
            output_tokens: 7,
            reasoning_tokens: 2,
            web_searches: 2,
            other_web_actions: 1,
            reported_cost_usd: Some(0.25),
            context_tokens: None,
        });
        assert_eq!(total.input_tokens, 14);
        assert_eq!(total.cached_input_tokens, 7);
        assert_eq!(total.cache_write_tokens, 2);
        assert_eq!(total.output_tokens, 12);
        assert_eq!(total.reasoning_tokens, 5);
        assert_eq!(total.web_searches, 3);
        assert_eq!(total.other_web_actions, 4);
        assert_eq!(total.reported_cost_usd, Some(0.75));
        assert_eq!(total.total_input_tokens(), 23);

        total.add(&Usage::default());
        assert_eq!(total.reported_cost_usd, None);
    }

    #[test]
    fn context_size_is_the_last_requests_input_and_output() {
        let mut usage = Usage {
            input_tokens: 10,
            cached_input_tokens: 100,
            output_tokens: 5,
            ..Usage::default()
        };
        assert_eq!(usage.context_size(), 115, "one request: input plus output");

        usage.add(&Usage {
            input_tokens: 20,
            cached_input_tokens: 110,
            output_tokens: 7,
            ..Usage::default()
        });
        assert_eq!(usage.total_input_tokens(), 240, "billing sums both");
        assert_eq!(usage.context_size(), 137, "size comes from the later one");
    }

    #[test]
    fn research_briefs_must_be_nonblank_strings() {
        let brief = |value| research::brief_from_arguments(&value);
        assert_eq!(
            brief(serde_json::json!({"brief": "  EUR to BGN rate today \n"})),
            Some("EUR to BGN rate today".to_string())
        );
        assert_eq!(brief(serde_json::json!({"brief": "  "})), None);
        assert_eq!(brief(serde_json::json!({"brief": 7})), None);
        assert_eq!(brief(serde_json::json!({"query": "x"})), None);
        assert_eq!(brief(serde_json::json!("brief")), None);
    }

    #[test]
    fn research_description_states_the_call_limit() {
        let limit = format!(
            "at most {} times per message",
            research::MAX_CALLS_PER_MESSAGE
        );
        assert!(research::TOOL_DESCRIPTION.contains(&limit));
        assert!(!research::TOOL_DESCRIPTION.contains("  "));
    }

    #[test]
    fn research_schema_is_strict_compatible() {
        let schema = research::parameters_schema();
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(schema["required"], serde_json::json!(["brief"]));
        assert_eq!(schema["properties"]["brief"]["type"], "string");
    }

    #[test]
    fn non_json_error_bodies_become_a_short_line() {
        assert_eq!(
            error_text(b"<html><head><TITLE>502 Bad Gateway</TITLE></head><body>...</body></html>"),
            "502 Bad Gateway"
        );
        assert_eq!(
            error_text(b"<html><body>oops</body></html>"),
            "an HTML error page"
        );
        assert_eq!(
            error_text(b"  upstream\n  timed out \n"),
            "upstream timed out"
        );
        assert_eq!(error_text(b""), "empty response body");
        let long = error_text("é".repeat(400).as_bytes());
        assert!(long.ends_with('…') && long.len() <= ERROR_TEXT_LIMIT + '…'.len_utf8());
    }

    #[test]
    fn merge_request_fields_deep_merges_objects_without_overwriting_tellm_keys() {
        let mut body = serde_json::json!({
            "model": "gemini-4-carbon",
            "stream": false,
            "generation_config": {
                "thinking_level": "high"
            }
        });
        let extra: serde_json::Map<String, serde_json::Value> =
            serde_json::from_value(serde_json::json!({
                "model": "should-not-overwrite",
                "service_tier": "priority",
                "generation_config": {
                    "thinking_level": "low",
                    "max_output_tokens": 8192,
                    "seed": 7
                }
            }))
            .unwrap();

        merge_request_fields(&mut body, &extra);

        assert_eq!(body["model"], "gemini-4-carbon");
        assert_eq!(body["stream"], false);
        assert_eq!(body["service_tier"], "priority");
        assert_eq!(
            body["generation_config"],
            serde_json::json!({
                "thinking_level": "high",
                "max_output_tokens": 8192,
                "seed": 7
            })
        );
    }

    #[test]
    fn usage_count_treats_missing_and_malformed_values_as_zero() {
        let value = serde_json::json!({"a": {"b": 7}, "neg": -1, "text": "9"});
        assert_eq!(usage_count(&value, "/a/b"), 7);
        assert_eq!(usage_count(&value, "/a/missing"), 0);
        assert_eq!(usage_count(&value, "/neg"), 0);
        assert_eq!(usage_count(&value, "/text"), 0);
    }
}
