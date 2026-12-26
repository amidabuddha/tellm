//! Anthropic Messages API client (`POST /v1/messages`).
//!
//! Mapping notes (checked 2026-07-04 against platform.claude.com — re-check
//! live provider docs before changing these mappings):
//! - Thinking: `thinking: {"type": "adaptive"}` + `output_config: {"effort": ...}`.
//!   `budget_tokens` is rejected on current models — never send it. `Off`
//!   sends neither, unless the model's `off_effort` names an effort, which
//!   then goes out without a `thinking` field.
//! - Prompt caching (checked 2026-12-12 against platform.claude.com, prompt
//!   caching): a breakpoint caches the prompt up to itself only, so three
//!   `{"type": "ephemeral"}` markers go out. One sits on the system block,
//!   which keeps the tools and system cached when the history changes. One
//!   is the top-level `cache_control` (automatic caching), which lands on the
//!   last cacheable block and so caches the whole conversation. One sits on
//!   the last block of the last user message before the final one, where
//!   the previous request's automatic breakpoint landed: a hit is looked
//!   for at most 20 positions back from a breakpoint, and a reply with many
//!   search and citation blocks can push the new one past that. Markers
//!   change no content, and the stored turns never carry them. Keep the
//!   system prompt byte-stable (no timestamps). A one-off request without
//!   tools sends no top-level marker (see `request_body`).
//! - Web search: `{"type": "web_search_20260318", "name": "web_search",
//!   "allowed_callers": ["direct"], "max_uses": N}`. The `["direct"]` pin is
//!   REQUIRED for tellm: from `_20260209` onward the default routes search
//!   through server-side code execution (dynamic filtering), which
//!   complicates the response shape and isn't wanted for plain chat.
//! - Multi-turn: assistant content blocks must be echoed back verbatim,
//!   including `web_search_tool_result` blocks with `encrypted_content`
//!   (missing/modified => 400). That is what `ChatResponse::turn_items`
//!   exists for — return the raw user + assistant message objects.
//! - Thinking blocks are bound to everything sent before them: `system`,
//!   `tools`, and every earlier message (checked 2026-11-16 against
//!   platform.claude.com, preserved thinking / prefix checks). Replaying one
//!   after any of that changed is a 400 on Claude Fable 5.2 ("The block is
//!   bound to a different conversation") and can be one on the other models
//!   with preserved thinking. Verbatim, append-only history keeps them valid;
//!   once the runtime drops earlier turns, puts a summary in their place, or
//!   the tool list changes, every kept turn must go through
//!   [`without_thinking_blocks`] before it is sent again.
//! - Images must be JPEG, PNG, GIF or WebP (checked 2026-11-27, see
//!   `is_supported_image`); others are refused before sending.
//! - Documents/images: native `document` / `image` content blocks (base64) —
//!   PDFs pass through without client-side extraction.
//! - Handle `stop_reason: "refusal"` before reading content
//!   (`ProviderError::Refusal`).
//! - A request whose input exceeds the context window is a 400
//!   `invalid_request_error` "prompt is too long"; it becomes
//!   `ProviderError::ContextWindowExceeded` (checked 2026-11-19 against
//!   platform.claude.com, context windows and API errors).
//! - Handle `stop_reason: "max_tokens"`: thinking counts toward the limit, so
//!   a reply can stop mid-answer or before any text. A cut-off answer gets
//!   [`CUT_OFF_NOTE`]; one without text is an error instead of an empty turn.
//! - Handle `stop_reason: "model_context_window_exceeded"` the same way, with
//!   [`CONTEXT_FULL_NOTE`]; without text it is
//!   `ProviderError::ContextWindowExceeded` (checked 2026-11-27 against
//!   platform.claude.com, handling stop reasons).
//! - Usage: `usage.input_tokens` counts only input that was neither read from
//!   nor written to the cache; `cache_read_input_tokens` and
//!   `cache_creation_input_tokens` are reported beside it, and
//!   `server_tool_use.web_search_requests` counts billed searches (checked
//!   2026-11-18 against platform.claude.com, prompt caching and pricing).
//!   A reply that took `pause_turn` continuations sums every request.
//! - Research (checked 2026-12-12 against platform.claude.com, define tools,
//!   handle tool calls, thinking with tool use, handling stop reasons and
//!   prompt caching): the built-in function is a client tool `{"name",
//!   "description", "input_schema"}`. A reply that calls it stops with
//!   `stop_reason: "tool_use"` and holds one `tool_use` block (`id`, `name`,
//!   `input`) per call, and each gets its own `tool_result`. The next request
//!   keeps the same `tools`, appends the reply unchanged as an assistant
//!   message, and follows it with a user message whose `tool_result` blocks
//!   (`tool_use_id`, `content`) come first, one per call. Thinking blocks of
//!   that reply must be passed back complete and unmodified, which the
//!   verbatim `turn_items` do. A reply cut off at `max_tokens` with a
//!   `tool_use` block holds an incomplete call, so it is an error. No
//!   `tool_choice` is sent: Claude Fable 5.2 and the other models with
//!   preserved thinking reject forced tool use, and changing it would
//!   invalidate cached messages. `strict` is left off: tellm checks the
//!   brief on arrival anyway. Each follow-up request reads the history from
//!   the cache like any other request (see prompt caching above).

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use reqwest::header::CONTENT_TYPE;
use serde::Serialize;
use serde_json::{Value, json};
pub use tellm_core::research::CitedSource;
use tellm_core::research::{self, ResearchCall, ResearchResult};
use tellm_core::{
    ChatRequest, ChatResponse, ContentPart, GeneratedImage, Provider, ProviderError, ProviderReply,
    RequestBody, ThinkingLevel, Usage, check_file_types, check_image_types, merge_request_fields,
    read_provider_response, trim_trailing_slash, usage_count, with_field,
};

pub const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
/// The latest API version (checked 2026-12-12 against platform.claude.com,
/// versioning and the 2026-10-21 migration guide). Over `2023-06-01` it
/// rejects `temperature`, `top_p` and `top_k`, a `document` block directly
/// in an assistant message, and a user text block with `citations`. tellm
/// sends none of them: documents and plain text come only from the user's
/// own message, and citations only ever sit on the assistant's text.
pub const API_VERSION: &str = "2026-10-21";
/// checked 2026-07-04 against platform.claude.com (web-search-tool docs)
pub const WEB_SEARCH_TOOL_TYPE: &str = "web_search_20260318";
pub const WEB_SEARCH_MAX_USES: u32 = 5;
/// `max_tokens` sent unless the model's `max_output_tokens` config names
/// another limit. Thinking tokens count toward max_tokens; Anthropic's
/// adaptive-thinking examples use 16000 to leave room for thinking + text
/// (checked 2026-07-12).
///
/// Requests are not streamed, so a larger limit means a longer wait for one
/// HTTP response; see [`request_timeout_for`].
pub const DEFAULT_MAX_TOKENS: u32 = 16000;
/// The `max_tokens` a non-streamed request is expected to fit inside one
/// [`PROVIDER_REQUEST_TIMEOUT`]. Anthropic's SDKs refuse a non-streamed
/// request above 21,333 because it could outlast their 10-minute timeout
/// (checked 2026-11-16 against platform.claude.com, thinking and API errors).
pub const MAX_TOKENS_PER_REQUEST_TIMEOUT: u32 = 21_333;
/// Effort sent for `ThinkingLevel::Max` unless the model's `max_effort`
/// config names another tier. Valid on every adaptive-thinking model.
pub const DEFAULT_MAX_EFFORT: &str = "max";
pub const MAX_PAUSE_TURN_CONTINUATIONS: usize = 5;
pub use tellm_core::CUT_OFF_NOTE;
/// Error message for a reply that stopped at `max_tokens` before any text.
/// It names `max_tokens` because only Anthropic models take the
/// `max_output_tokens` setting the runtime's tip points at.
pub const OUTPUT_LIMIT_BEFORE_TEXT: &str =
    "the reply reached the max_tokens output limit before any answer text";
/// Appended to a reply that stopped because the chat filled the model's
/// context window. Like [`CUT_OFF_NOTE`], only the user sees it.
pub const CONTEXT_FULL_NOTE: &str = "\n\n(Reply cut off: this chat filled the model's context window. /summary carries a summary of it into a new chat.)";
/// Error message for a reply that filled the context window before any text.
pub const CONTEXT_FULL_BEFORE_TEXT: &str =
    "the reply filled the model's context window before any answer text";
/// Error message for a reply that reached `max_tokens` while writing a
/// research call. Like [`OUTPUT_LIMIT_BEFORE_TEXT`], it names `max_tokens`
/// so the runtime's tip points at `max_output_tokens`.
pub const RESEARCH_CALL_OVER_OUTPUT_LIMIT: &str =
    "the reply reached the max_tokens output limit while calling research";
/// Error message for a reply that filled the context window while writing a
/// research call.
pub const RESEARCH_CALL_OVER_CONTEXT_WINDOW: &str =
    "the reply filled the model's context window while calling research";
pub const PROVIDER_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
pub const PROVIDER_REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
/// Idle time before TCP keep-alive probes start. A non-streamed reply sends
/// nothing until it is complete, and Anthropic's guidance for direct API
/// integrations is a TCP keep-alive, so that networks which drop idle
/// connections do not drop a long request (checked 2026-11-16 against
/// platform.claude.com, API errors, long requests).
pub const PROVIDER_TCP_KEEPALIVE: Duration = Duration::from_secs(60);

#[derive(Clone)]
pub struct Anthropic {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
    max_effort: Option<String>,
    off_effort: Option<String>,
    max_tokens: Option<u32>,
    request_fields: serde_json::Map<String, Value>,
    request_timeout: Duration,
    still_wanted: Arc<dyn Fn() -> bool + Send + Sync>,
}

impl Anthropic {
    pub fn new(api_key: impl Into<String>, base_url: Option<String>) -> Self {
        Self {
            // Production calls share one pool so repeated Telegram turns reuse
            // DNS, TLS sessions, and keep-alive connections. Timeout-specific
            // test clients remain isolated below.
            http: default_http_client(),
            base_url: trim_trailing_slash(base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_string())),
            api_key: api_key.into(),
            max_effort: None,
            off_effort: None,
            max_tokens: None,
            request_fields: serde_json::Map::new(),
            request_timeout: PROVIDER_REQUEST_TIMEOUT,
            still_wanted: Arc::new(|| true),
        }
    }

    /// Check just before each HTTP send, including continuations inside
    /// the client. A cancellation retains usage from replies already read.
    pub fn with_request_guard(mut self, check: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        self.still_wanted = Arc::new(check);
        self
    }

    /// Sets the effort value sent for `ThinkingLevel::Max`, from the model's
    /// `max_effort` config. `None` keeps [`DEFAULT_MAX_EFFORT`].
    pub fn with_max_effort(mut self, max_effort: Option<String>) -> Self {
        self.max_effort = max_effort;
        self
    }

    /// Sets the effort value sent for `ThinkingLevel::Off`, from the model's
    /// `off_effort` config. `None` sends no effort, so the model's own
    /// default applies.
    pub fn with_off_effort(mut self, off_effort: Option<String>) -> Self {
        self.off_effort = off_effort;
        self
    }

    /// Sets `max_tokens`, from the model's `max_output_tokens` config. `None`
    /// keeps [`DEFAULT_MAX_TOKENS`].
    pub fn with_max_tokens(mut self, max_tokens: Option<u32>) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Sets extra top-level or nested request fields merged into each
    /// outgoing Messages request body without overwriting tellm-owned keys.
    pub fn with_request_fields(mut self, request_fields: serde_json::Map<String, Value>) -> Self {
        self.request_fields = request_fields;
        self
    }

    pub fn with_base_url_and_timeout(
        api_key: impl Into<String>,
        base_url: Option<String>,
        request_timeout: Duration,
    ) -> Self {
        Self {
            http: reqwest::Client::builder()
                .connect_timeout(PROVIDER_CONNECT_TIMEOUT.min(request_timeout))
                .timeout(request_timeout)
                .tcp_keepalive(PROVIDER_TCP_KEEPALIVE)
                .build()
                .expect("valid reqwest client configuration"),
            base_url: trim_trailing_slash(base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_string())),
            api_key: api_key.into(),
            max_effort: None,
            off_effort: None,
            max_tokens: None,
            request_fields: serde_json::Map::new(),
            request_timeout,
            still_wanted: Arc::new(|| true),
        }
    }
}

fn default_http_client() -> reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .connect_timeout(PROVIDER_CONNECT_TIMEOUT)
                .timeout(PROVIDER_REQUEST_TIMEOUT)
                .tcp_keepalive(PROVIDER_TCP_KEEPALIVE)
                .build()
                .expect("valid reqwest client configuration")
        })
        .clone()
}

/// How long one request with this output limit may run. tellm does not
/// stream, so the whole reply has to arrive inside a single HTTP response and
/// a larger limit needs a longer wait. The timeout grows with the limit at
/// the SDKs' ratio, [`MAX_TOKENS_PER_REQUEST_TIMEOUT`] tokens for each
/// `base`, and never drops below `base`: 16000 keeps 10 minutes and 64000
/// gets 30.
pub fn request_timeout_for(base: Duration, max_tokens: u32) -> Duration {
    let scale = f64::from(max_tokens) / f64::from(MAX_TOKENS_PER_REQUEST_TIMEOUT);
    base.mul_f64(scale.max(1.0))
}

impl Provider for Anthropic {
    async fn chat(&self, request: &ChatRequest) -> Result<ChatResponse, ProviderError> {
        let mut answered = Vec::new();
        let reply = self.reply(request, &mut answered).await;
        reply.map_err(|error| error.after_answers(answered))
    }
}

impl Anthropic {
    /// Asks for one reply. `answered` gets the usage of each request the
    /// model answered, also when the reply then fails.
    async fn reply(
        &self,
        request: &ChatRequest,
        answered: &mut Vec<Option<Usage>>,
    ) -> Result<ChatResponse, ProviderError> {
        if request.image_generation {
            return Err(ProviderError::Unsupported(
                "Anthropic Messages does not support image generation".to_string(),
            ));
        }
        check_image_types(&request.input, "Anthropic Messages", is_supported_image)?;
        // Checked 2026-12-22 against platform.claude.com (Files API, working
        // with other file formats): a `document` block takes PDF and plain
        // text, not .docx or .xlsx. Text files arrive here as text.
        check_file_types(&request.input, "Anthropic Messages", |media_type| {
            media_type == "application/pdf"
        })?;

        // A continuation answers the research calls of the reply before it:
        // its user message starts with one `tool_result` per call.
        let mut user_content: Vec<Value> =
            request.research_results.iter().map(tool_result).collect();
        user_content.extend(content_parts_to_anthropic(&request.input));
        let user_message = with_field(json!({ "role": "user" }), "content", user_content);

        let mut assistant_messages: Vec<Value> = Vec::new();
        let mut text_parts = Vec::new();
        let most_requests = request
            .max_requests
            .unwrap_or(usize::MAX)
            .min(1 + MAX_PAUSE_TURN_CONTINUATIONS);

        loop {
            let mut messages: Vec<Outgoing> = request
                .history
                .iter()
                .map(Arc::as_ref)
                .chain([&user_message])
                .chain(&assistant_messages)
                .map(Outgoing::Stored)
                .collect();
            mark_previous_request_end(&mut messages);
            let response_body = self
                .send_request(&RequestBody {
                    fields: request_fields(
                        request,
                        self.off_effort.as_deref(),
                        self.max_effort.as_deref(),
                        self.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
                        &self.request_fields,
                    ),
                    conversation_field: "messages",
                    conversation: messages,
                })
                .await?;
            answered.push(usage_from_response(&response_body));

            let stop_reason = response_body
                .get("stop_reason")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let content = response_body
                .get("content")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let text = extract_text(&content);

            if stop_reason == "refusal" {
                return Err(ProviderError::Refusal(if text.is_empty() {
                    refusal_message(&response_body)
                } else {
                    text
                }));
            }

            // A call cut off at `max_tokens` or the context window has
            // incomplete input (the docs say to retry with a higher
            // `max_tokens`), and a call stored without its answer would make
            // every later request fail. The errors match the ones for a reply
            // cut off before any text, so the runtime gives the same tips.
            let calls = research_calls(&content)?;
            if !calls.is_empty() && stop_reason != "tool_use" {
                return Err(match stop_reason {
                    "max_tokens" => ProviderError::Api {
                        status: 200,
                        message: RESEARCH_CALL_OVER_OUTPUT_LIMIT.to_string(),
                    },
                    "model_context_window_exceeded" => ProviderError::ContextWindowExceeded {
                        status: 200,
                        message: RESEARCH_CALL_OVER_CONTEXT_WINDOW.to_string(),
                    },
                    _ => ProviderError::Api {
                        status: 200,
                        message: format!(
                            "the reply called research but stopped with \"{stop_reason}\""
                        ),
                    },
                });
            }

            let assistant_message = json!({
                "role": "assistant",
                "content": content,
            });

            if !text.is_empty() {
                text_parts.push(text);
            }

            // Checked 2026-11-16 against platform.claude.com (stop reasons;
            // Claude Fable 5.2 migration guide): thinking tokens count toward
            // `max_tokens`, so a reply can stop there after a thinking block
            // and before any text. That is a failed turn: storing it would
            // keep a question whose answer nobody saw.
            let cut_off = stop_reason == "max_tokens";
            if cut_off && text_parts.is_empty() {
                return Err(ProviderError::Api {
                    status: 200,
                    message: OUTPUT_LIMIT_BEFORE_TEXT.to_string(),
                });
            }
            // Checked 2026-11-27 against platform.claude.com (handling stop
            // reasons): `model_context_window_exceeded` means the reply
            // stopped because input plus output filled the context window.
            // What came back is valid but incomplete. Without text it is the
            // same failure as an oversized prompt, so it takes that error
            // and the runtime offers /summary.
            let context_full = stop_reason == "model_context_window_exceeded";
            if context_full && text_parts.is_empty() {
                return Err(ProviderError::ContextWindowExceeded {
                    status: 200,
                    message: CONTEXT_FULL_BEFORE_TEXT.to_string(),
                });
            }

            if !calls.is_empty() {
                assistant_messages.push(assistant_message);
                let mut turn_items = Vec::with_capacity(1 + assistant_messages.len());
                turn_items.push(user_message);
                turn_items.extend(assistant_messages);
                return Ok(ChatResponse {
                    text: text_parts.join(""),
                    images: Vec::new(),
                    turn_items,
                    usage: Usage::of_requests(answered).0,
                    request_usages: std::mem::take(answered),
                    research_calls: calls,
                    incomplete: false,
                });
            }

            if stop_reason == "pause_turn" {
                if answered.len() >= most_requests {
                    return Err(ProviderError::Api {
                        status: 200,
                        message: "Anthropic pause_turn continuation limit exceeded".to_string(),
                    });
                }
                assistant_messages.push(assistant_message);
                continue;
            }

            assistant_messages.push(assistant_message);
            let mut turn_items = Vec::with_capacity(1 + assistant_messages.len());
            turn_items.push(user_message);
            turn_items.extend(assistant_messages);

            let mut text = text_parts.join("");
            if cut_off {
                text.push_str(CUT_OFF_NOTE);
            } else if context_full {
                text.push_str(CONTEXT_FULL_NOTE);
            }

            return Ok(ChatResponse {
                text,
                images: Vec::<GeneratedImage>::new(),
                turn_items,
                usage: Usage::of_requests(answered).0,
                request_usages: std::mem::take(answered),
                research_calls: Vec::new(),
                incomplete: cut_off || context_full,
            });
        }
    }
}

/// Reads one Messages response's `usage` block. Anthropic reports cache reads
/// and writes beside `input_tokens`, not inside it, so the three map straight
/// onto the disjoint [`Usage`] buckets. Thinking is billed as output and is
/// not reported separately.
pub fn usage_from_response(body: &Value) -> Option<Usage> {
    let usage = body.get("usage")?;
    Some(Usage {
        input_tokens: usage_count(usage, "/input_tokens"),
        cached_input_tokens: usage_count(usage, "/cache_read_input_tokens"),
        cache_write_tokens: usage_count(usage, "/cache_creation_input_tokens"),
        output_tokens: usage_count(usage, "/output_tokens"),
        reasoning_tokens: 0,
        web_searches: usage_count(usage, "/server_tool_use/web_search_requests"),
        other_web_actions: 0,
        reported_cost_usd: None,
        context_tokens: None,
    })
}

impl Anthropic {
    async fn send_request(&self, body: &RequestBody<Outgoing<'_>>) -> Result<Value, ProviderError> {
        let request = self
            .http
            .post(format!("{}/v1/messages", self.base_url))
            // The API takes the key in either header; the SDKs send it as a
            // bearer token from 2026-10-21 on (checked 2026-12-12 against
            // platform.claude.com, the 2026-10-21 migration guide).
            .bearer_auth(&self.api_key)
            .header("anthropic-version", API_VERSION)
            .timeout(request_timeout_for(
                self.request_timeout,
                self.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
            ))
            .header(CONTENT_TYPE, "application/json")
            .body(body.to_bytes());
        if !(self.still_wanted)() {
            return Err(ProviderError::Cancelled);
        }
        let response = request.send().await?;

        match read_provider_response(response).await? {
            ProviderReply::Success(body) => Ok(body),
            ProviderReply::Error { status, body } => Err(api_error(status, &body)),
        }
    }
}

/// Checked 2026-11-27 against platform.claude.com (vision, supported
/// formats): JPEG, PNG, GIF and WebP; an animation is read as its first frame.
fn is_supported_image(media_type: &str) -> bool {
    matches!(
        media_type,
        "image/jpeg" | "image/png" | "image/gif" | "image/webp"
    )
}

/// The message Anthropic gives a request whose input alone exceeds the
/// model's context window: HTTP 400 `invalid_request_error` "prompt is too
/// long", on every model (checked 2026-11-19 against platform.claude.com,
/// context windows). The errors page defines no error type of its own for
/// it, so the type, status and this message together identify it.
pub const PROMPT_TOO_LONG: &str = "prompt is too long";

/// Turns an error response into a [`ProviderError`], telling a request over
/// the context window, or over the bytes one request may have, apart from
/// other API errors. The latter is an HTTP 413 `request_too_large` (checked
/// 2026-12-22 against platform.claude.com, API errors and request size
/// limits).
fn api_error(status: u16, body: &Value) -> ProviderError {
    let message = api_error_message(body);
    let too_large = match body.pointer("/error/type").and_then(Value::as_str) {
        Some("invalid_request_error") => {
            status == 400 && message.to_ascii_lowercase().contains(PROMPT_TOO_LONG)
        }
        Some("request_too_large") => status == 413,
        _ => false,
    };
    if too_large {
        ProviderError::ContextWindowExceeded { status, message }
    } else {
        ProviderError::Api { status, message }
    }
}

/// Rewrites one stored turn (the `turn_items` of an earlier
/// [`ChatResponse`]) so it can still be replayed after the runtime changed
/// what precedes it: earlier turns were dropped or summarized,
/// or the tool list changed.
///
/// Checked 2026-11-16 against platform.claude.com (preserved thinking:
/// prefix checks, change tools or instructions). Such a change invalidates
/// the thinking in every kept turn, and thinking may only be left out as a
/// leading run, a trailing run, or completely — never from the middle — so
/// all of it goes: `thinking` and `redacted_thinking`, empty-text blocks
/// included. Text and tool blocks stay valid without it, and
/// `encrypted_content` is left untouched.
///
/// An assistant message that held nothing but thinking has nothing left to
/// replay and is removed. If that leaves the turn without any assistant
/// message, the result is empty so the caller drops the turn whole instead
/// of keeping a question without its answer.
pub fn without_thinking_blocks(turn_items: Vec<Arc<Value>>) -> Vec<Arc<Value>> {
    let mut had_assistant = false;
    let mut kept_assistant = false;
    let mut kept = Vec::with_capacity(turn_items.len());

    for mut item in turn_items {
        if item.get("role").and_then(Value::as_str) == Some("assistant") {
            had_assistant = true;
            // Any other message stays shared instead of being copied.
            if blocks(&item).any(is_thinking_block)
                && let Some(content) = content_mut(&mut item)
            {
                content.retain(|block| !is_thinking_block(block));
                if content.is_empty() {
                    continue;
                }
            }
            kept_assistant = true;
        }
        kept.push(item);
    }

    if had_assistant && !kept_assistant {
        return Vec::new();
    }
    kept
}

/// Rewrites the research exchanges of a history as plain text, for a request
/// whose tool list doesn't declare the function (web search turned off, or
/// the model's research model removed from the config). Each `tool_use`
/// block becomes a text block holding its brief and the findings its
/// `tool_result` gave; the `tool_result` blocks are dropped, a user message
/// left empty goes, and assistant messages that end up next to each other
/// are merged, so the roles still alternate. Rewriting a message changes
/// what precedes every later thinking block, so a history that held an
/// exchange loses all of them, as after any change before them (see
/// [`without_thinking_blocks`]). A history without an exchange is returned
/// unchanged.
pub fn research_as_text(turn_items: Vec<Arc<Value>>) -> Vec<Arc<Value>> {
    let is_tool_block =
        |block: &Value, kind: &str| block.get("type").and_then(Value::as_str) == Some(kind);
    let has_exchange = turn_items
        .iter()
        .flat_map(|item| blocks(item))
        .any(|block| is_tool_block(block, "tool_use"));
    if !has_exchange {
        return turn_items;
    }

    let mut findings: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for block in turn_items
        .iter()
        .flat_map(|item| blocks(item))
        .filter(|block| is_tool_block(block, "tool_result"))
    {
        let Some(id) = block.get("tool_use_id").and_then(Value::as_str) else {
            continue;
        };
        findings.insert(id.to_string(), tool_result_text(block));
    }

    let is_assistant = |item: &Value| item.get("role").and_then(Value::as_str) == Some("assistant");
    let mut rewritten: Vec<Arc<Value>> = Vec::with_capacity(turn_items.len());
    for mut item in without_thinking_blocks(turn_items) {
        // A message without tool blocks, such as one with a file, stays shared
        // instead of being copied.
        if blocks(&item)
            .any(|block| is_tool_block(block, "tool_use") || is_tool_block(block, "tool_result"))
            && let Some(content) = content_mut(&mut item)
        {
            let blocks = std::mem::take(content);
            *content = blocks
                .into_iter()
                .filter(|block| !is_tool_block(block, "tool_result"))
                .map(|block| {
                    if !is_tool_block(&block, "tool_use") {
                        return block;
                    }
                    let id = block.get("id").and_then(Value::as_str).unwrap_or_default();
                    let input = block.get("input").cloned().unwrap_or(Value::Null);
                    let brief =
                        research::brief_from_arguments(&input).unwrap_or_else(|| input.to_string());
                    let found = findings.get(id).map(String::as_str).unwrap_or_default();
                    json!({ "type": "text", "text": research::exchange_as_text(&brief, found) })
                })
                .collect();
        }
        if item
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
        {
            continue;
        }
        match rewritten.last_mut() {
            Some(previous) if is_assistant(&item) && is_assistant(previous) => {
                let more = content_mut(&mut item)
                    .map(std::mem::take)
                    .unwrap_or_default();
                if let Some(content) = content_mut(previous) {
                    content.extend(more);
                }
            }
            _ => rewritten.push(item),
        }
    }
    rewritten
}

/// The content blocks of a message.
fn blocks(message: &Value) -> impl Iterator<Item = &Value> {
    message
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

/// The content blocks of a message to change, in a copy of the message when
/// something else still holds it.
fn content_mut(message: &mut Arc<Value>) -> Option<&mut Vec<Value>> {
    Arc::make_mut(message)
        .get_mut("content")
        .and_then(Value::as_array_mut)
}

/// The sources a web-searching reply cites, from the `citations` of its
/// assistant text blocks (type `web_search_result_location`, with `url` and
/// `title`; checked 2026-12-12 against platform.claude.com, web search
/// tool), in order of first citation and without repeats. Takes a reply's
/// `turn_items`.
pub fn cited_sources(turn_items: &[Value]) -> Vec<CitedSource> {
    let mut sources: Vec<CitedSource> = Vec::new();
    let citations = turn_items
        .iter()
        .filter(|item| item.get("role").and_then(Value::as_str) == Some("assistant"))
        .filter_map(|item| item.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|block| block.get("citations").and_then(Value::as_array))
        .flatten()
        .filter(|citation| {
            citation.get("type").and_then(Value::as_str) == Some("web_search_result_location")
        });
    for citation in citations {
        let Some(url) = citation
            .get("url")
            .and_then(Value::as_str)
            .filter(|url| !url.is_empty())
        else {
            continue;
        };
        if sources.iter().any(|source| source.url == url) {
            continue;
        }
        sources.push(CitedSource {
            title: citation
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            url: url.to_string(),
        });
    }
    sources
}

/// A `tool_result` block's content as text: a string as it is, or the text
/// of its text blocks.
fn tool_result_text(block: &Value) -> String {
    match block.get("content") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn tool_result(result: &ResearchResult) -> Value {
    json!({
        "type": "tool_result",
        "tool_use_id": result.call_id,
        "content": result.output,
    })
}

/// Every `tool_use` block of a reply, in order. tellm declares only the
/// research function, but a call of another name, or one without a usable
/// brief, is still returned (without a brief) so that it gets an answer. A
/// call without an `id` can't be answered and fails the reply.
fn research_calls(content: &[Value]) -> Result<Vec<ResearchCall>, ProviderError> {
    content
        .iter()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("tool_use"))
        .map(|block| {
            let call_id = block
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .ok_or_else(|| ProviderError::Api {
                    status: 200,
                    message: "the reply has a tool call without an id".to_string(),
                })?;
            let brief = (block.get("name").and_then(Value::as_str) == Some(research::TOOL_NAME))
                .then(|| block.get("input"))
                .flatten()
                .and_then(research::brief_from_arguments);
            Ok(ResearchCall {
                call_id: call_id.to_string(),
                brief,
            })
        })
        .collect()
}

/// The built-in research function as an Anthropic client tool. Built from
/// fixed constants, so it is byte-identical on every request and the tool
/// list, which comes first in the cached prefix, never changes.
fn research_tool() -> Value {
    json!({
        "name": research::TOOL_NAME,
        "description": research::TOOL_DESCRIPTION,
        "input_schema": research::parameters_schema(),
    })
}

fn is_thinking_block(block: &Value) -> bool {
    matches!(
        block.get("type").and_then(Value::as_str),
        Some("thinking" | "redacted_thinking")
    )
}

/// The cache marker every breakpoint uses: the default 5-minute TTL.
fn ephemeral() -> Value {
    json!({ "type": "ephemeral" })
}

/// A message, or a block of one, as a request sends it: borrowed, since a
/// block can hold a whole file.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum Outgoing<'a> {
    Stored(&'a Value),
    /// A message whose last block carries a cache breakpoint.
    Marked {
        role: &'a str,
        content: Vec<Outgoing<'a>>,
    },
    /// That block.
    Breakpoint {
        #[serde(flatten)]
        block: &'a serde_json::Map<String, Value>,
        cache_control: Value,
    },
}

/// Puts a cache breakpoint where the previous request of the conversation
/// ended: the last block of the last user message before the final message.
/// That request's automatic breakpoint wrote a cache entry there, so this one
/// is found even when the reply after it added more blocks than the lookback
/// reaches. A first message has no earlier user message and gets none.
fn mark_previous_request_end(messages: &mut [Outgoing<'_>]) {
    let Some((_, earlier)) = messages.split_last_mut() else {
        return;
    };
    for message in earlier.iter_mut().rev() {
        let Outgoing::Stored(stored) = *message else {
            continue;
        };
        let Some(role @ "user") = stored.get("role").and_then(Value::as_str) else {
            continue;
        };
        if let Some((Value::Object(last), others)) = stored
            .get("content")
            .and_then(Value::as_array)
            .and_then(|content| content.split_last())
        {
            let mut content: Vec<_> = others.iter().map(Outgoing::Stored).collect();
            content.push(Outgoing::Breakpoint {
                block: last,
                cache_control: ephemeral(),
            });
            *message = Outgoing::Marked { role, content };
        }
        return;
    }
}

/// Every field of a request but its `messages`.
fn request_fields(
    request: &ChatRequest,
    off_effort: Option<&str>,
    max_effort: Option<&str>,
    max_tokens: u32,
    configured: &serde_json::Map<String, Value>,
) -> Value {
    let mut body = json!({
        "model": request.model,
        "max_tokens": max_tokens,
    });

    if let Some(system) = &request.system {
        // Checked 2026-07-04 against prompt-caching docs: explicit cache
        // breakpoints can be placed on system content blocks.
        body["system"] = json!([
            {
                "type": "text",
                "text": system,
                "cache_control": ephemeral(),
            }
        ]);
    }

    let mut tools = Vec::new();
    if request.web_search {
        // Checked 2026-07-04 against web-search-tool docs. `allowed_callers:
        // ["direct"]` prevents dynamic filtering through code execution.
        tools.push(json!({
            "type": WEB_SEARCH_TOOL_TYPE,
            "name": "web_search",
            "allowed_callers": ["direct"],
            "max_uses": WEB_SEARCH_MAX_USES,
        }));
    }
    if request.research {
        tools.push(research_tool());
    }
    // Automatic caching: the breakpoint lands on the last cacheable block and
    // moves forward as the conversation grows. A one-off request without
    // tools has none: no later request normally reads its input back (a
    // message-mode exchange is sent again only after a switch to `/mode
    // chat`), so the write would cost 1.25 times the input rate for nothing,
    // and the system breakpoint above still caches the tools and system
    // prompt. Checked 2026-12-18 against platform.claude.com, prompt caching:
    // writes occur only at a breakpoint, the prefix runs tools, system,
    // messages, and server tool results are cached on their own.
    if !(request.one_off && tools.is_empty()) {
        body["cache_control"] = ephemeral();
    }
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools);
    }

    if let Some(effort) = anthropic_effort(request.thinking, off_effort, max_effort) {
        if request.thinking != ThinkingLevel::Off {
            // Checked 2026-07-04 against adaptive-thinking docs: adaptive mode
            // uses `thinking: {type: "adaptive"}` plus `output_config.effort`.
            body["thinking"] = json!({ "type": "adaptive" });
        }
        // `Off` with an `off_effort` still does not ask for thinking; it only
        // names the effort. Checked 2026-11-16 against platform.claude.com
        // (effort): effort applies to every output token, with or without
        // thinking, and it is the control for thinking depth on models whose
        // adaptive thinking is always on, such as Claude Fable 5.2.
        body["output_config"] = json!({ "effort": effort });
    }

    merge_request_fields(&mut body, configured);
    body
}

fn content_parts_to_anthropic(parts: &[ContentPart]) -> Vec<Value> {
    parts
        .iter()
        .map(|part| match part {
            ContentPart::Text { text } => json!({
                "type": "text",
                "text": text,
            }),
            ContentPart::Image { media_type, base64 } => json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": base64,
                },
            }),
            ContentPart::Document {
                media_type, base64, ..
            } => json!({
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": base64,
                },
            }),
        })
        .collect()
}

fn anthropic_effort<'a>(
    thinking: ThinkingLevel,
    off_effort: Option<&'a str>,
    max_effort: Option<&'a str>,
) -> Option<&'a str> {
    thinking.effort(off_effort, max_effort, DEFAULT_MAX_EFFORT)
}

fn extract_text(content: &[Value]) -> String {
    content
        .iter()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|block| block.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("")
}

fn api_error_message(value: &Value) -> String {
    value
        .pointer("/error/message")
        .or_else(|| value.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("unknown Anthropic API error")
        .to_string()
}

fn refusal_message(value: &Value) -> String {
    value
        .pointer("/stop_details/explanation")
        .or_else(|| value.pointer("/stop_details/category"))
        .and_then(Value::as_str)
        .unwrap_or("request declined")
        .to_string()
}
