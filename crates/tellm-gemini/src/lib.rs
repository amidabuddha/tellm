//! Google Gemini Interactions API client (`POST /v1/interactions`).
//!
//! Endpoint (checked 2026-12-12 against aistudio.google.com, Interactions
//! API reference for v1 and v1beta, API versions, and the Interactions
//! guide): the Interactions API is generally available, and the stable
//! `v1` version takes every field and step tellm sends and returns the same
//! steps and usage fields as `v1beta`. Google fully supports a stable
//! version over its major version's lifetime, while `v1beta` "may be
//! subject to changes". No `Api-Revision` header is needed.
//!
//! Mapping notes (checked 2026-07-26 against ai.google.dev Interactions API,
//! Gemini 3.6 Flash migration, API key, thinking, Google Search, and image
//! generation docs — re-check live provider docs before changing these
//! mappings):
//! - State: `store: false`; stateless history is carried as raw Interactions
//!   `Step` objects in `ChatRequest::history` and replayed via `input`.
//! - Turn items: return the new `user_input` step plus EVERY response step
//!   verbatim, including `thought`, `google_search_call`, and
//!   `google_search_result` signatures. Stateless mode requires those
//!   signatures back unchanged on future turns.
//! - Thinking: `generation_config.thinking_level` for low/medium/high.
//!   `Off` sends the model's `off_effort` and omits the field when that is
//!   unset; `Max` sends the model's `max_effort`, or `high` when unset,
//!   because `high` is the top level of Gemini 4 Carbon and Argon. Gemini 4
//!   Neon and Hydrogen list `xhigh` above it, which a model config opts into
//!   with `max_effort = "xhigh"` (checked 2026-11-27 against the model pages
//!   on aistudio.google.com/docs, where ai.google.dev now redirects).
//!   Gemini 4 Carbon, Neon, Argon, 3.8 Flash and 3.6 Flash support all
//!   three mapped levels; Carbon, Neon, Argon and 3.8 Flash reject
//!   `minimal`, so `low` is the lowest `off_effort` they take (checked
//!   2026-11-16; Carbon 2026-11-17; Neon 2026-11-27 against Google Cloud's
//!   Gemini 4 Neon developer's guide). Requests do not send the deprecated
//!   sampling parameters and always end in a `user_input` step.
//! - Web search: `tools: [{type: "google_search", search_types:
//!   ["web_search"]}]`.
//! - Images/files: native `image`, `document`, `audio` and `video` content
//!   blocks with inline base64 `data` (see `file_block`).
//! - Image generation: only Gemini image model ids are eligible, recognized
//!   by name (`*-image*` or `*nano-banana*`, see [`is_image_generation_model`]);
//!   request `response_format: {"type": "image"}`.
//! - Usage: the Interaction `usage` object reports `total_input_tokens`
//!   (the prompt), `total_cached_tokens` (the cached part of that prompt),
//!   `total_output_tokens`, `total_thought_tokens`, `total_tool_use_tokens`,
//!   and `grounding_tool_count` entries with a `count` (checked 2026-11-18
//!   against Google's Interactions API reference and the Interactions `Usage`
//!   type of googleapis js-genai). Output is billed including thinking, and
//!   Google Search grounding is billed per search query (ai.google.dev
//!   pricing). Tool-use prompt tokens are not priced: Google Search, the only
//!   Gemini tool tellm sends, reports none. Its retrieved results appear in
//!   no token field, and the search tool's own instructions, which Google
//!   bills for Gemini 4 Neon ("every token the model processes is counted
//!   and billed, including ... internal tool system instructions"), are part
//!   of `total_input_tokens` (checked 2026-11-29 against aistudio.google.com
//!   pricing and the usage of a grounded `gemini-4-neon` request).
//! - Sources: a grounded reply cites its sources as `url_citation`
//!   annotations (`url`, `title`, `start_index`, `end_index`) on the text
//!   blocks of `model_output` steps (checked 2026-12-12 against
//!   aistudio.google.com, Grounding with Google Search and the Interactions
//!   API reference); [`cited_sources`] reads them. Gemini does not take
//!   tellm's research function: it serves as a research model, never as the
//!   model that calls it.
//! - Statuses and safety blocks (checked 2026-12-21 against
//!   aistudio.google.com, Interactions API reference, API errors, and safety
//!   settings): `completed` returns the reply as usual; `incomplete` keeps
//!   safe partial text/images and `usage` with [`INCOMPLETE_NOTE`] on the
//!   user-facing text only (never inside opaque `turn_items`), and fails
//!   without storing anything when empty or when a safety error is reported;
//!   `failed` returns [`ProviderError::Refusal`] on documented safety block
//!   codes and [`ProviderError::Api`] otherwise; `cancelled` returns
//!   [`ProviderError::Api`]; follow-up states (`in_progress`,
//!   `requires_action`, `requires_continuation`, `queued`, or unknown) return
//!   [`ProviderError::Unsupported`]. On the HTTP 400 error path, documented
//!   safety blocks (`safety`, `jailbreak`, `prohibited_content`, `blocklist`,
//!   `recitation`, `spii`, `image_safety`, `image_prohibited_content`,
//!   `image_recitation`, or the documented `Input blocked:` prefix without a
//!   non-safety string error code) map to [`ProviderError::Refusal`]; all
//!   other HTTP 400 errors stay [`ProviderError::Api`].

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use reqwest::header::CONTENT_TYPE;
use serde_json::{Value, json};
use tellm_core::research;
pub use tellm_core::research::CitedSource;
use tellm_core::{
    ChatRequest, ChatResponse, ContentPart, GeneratedImage, Provider, ProviderError, ProviderReply,
    RequestBody, ThinkingLevel, Usage, merge_request_fields, read_provider_response,
    trim_trailing_slash, unsupported_file, usage_count, with_field,
};

pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";
pub const PROVIDER_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
pub const PROVIDER_REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
/// `thinking_level` sent for `ThinkingLevel::Max` unless the model's
/// `max_effort` config names another level. "high" is the top level of
/// Gemini 4 Carbon and Argon; Gemini 4 Neon and Hydrogen also take "xhigh"
/// (checked 2026-11-27), which their config sets as `max_effort`.
pub const DEFAULT_MAX_EFFORT: &str = "high";
/// Appended to a partial `status: "incomplete"` reply. Like
/// `tellm_core::CUT_OFF_NOTE`, only the user sees it: stored `turn_items`
/// keep the provider's raw `steps` verbatim.
pub const INCOMPLETE_NOTE: &str = "\n\n(Reply cut off before it finished.)";
/// Error message for a `status: "incomplete"` reply that returned neither
/// usable text nor an image and no more specific error detail.
pub const INCOMPLETE_BEFORE_TEXT: &str =
    "the reply stopped before any answer text (Gemini interaction was incomplete)";

#[derive(Clone)]
pub struct Gemini {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
    max_effort: Option<String>,
    off_effort: Option<String>,
    request_fields: serde_json::Map<String, Value>,
}

impl Gemini {
    pub fn new(api_key: impl Into<String>, base_url: Option<String>) -> Self {
        Self {
            // Production turns share a keep-alive/TLS pool; custom-timeout
            // clients remain independent for deterministic tests.
            http: default_http_client(),
            base_url: trim_trailing_slash(base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_string())),
            api_key: api_key.into(),
            max_effort: None,
            off_effort: None,
            request_fields: serde_json::Map::new(),
        }
    }

    /// Sets the `thinking_level` sent for `ThinkingLevel::Max`, from the
    /// model's `max_effort` config. `None` keeps [`DEFAULT_MAX_EFFORT`].
    pub fn with_max_effort(mut self, max_effort: Option<String>) -> Self {
        self.max_effort = max_effort;
        self
    }

    /// Sets the `thinking_level` sent for `ThinkingLevel::Off`, from the
    /// model's `off_effort` config. `None` omits the field, so the model's
    /// own default applies.
    pub fn with_off_effort(mut self, off_effort: Option<String>) -> Self {
        self.off_effort = off_effort;
        self
    }

    /// Sets extra request fields merged into outgoing Interactions bodies
    /// without overwriting tellm-owned keys.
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
                .build()
                .expect("valid reqwest client configuration"),
            base_url: trim_trailing_slash(base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_string())),
            api_key: api_key.into(),
            max_effort: None,
            off_effort: None,
            request_fields: serde_json::Map::new(),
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
                .build()
                .expect("valid reqwest client configuration")
        })
        .clone()
}

/// Name fragments that mark a Gemini image generation model. `-image` covers
/// gemini-3.1-flash-image and gemini-3-pro-image; `nano-banana` covers
/// gemini-nano-banana-3 (and earlier gemini-nano-banana-2.1), whose id no
/// longer carries `-image` (checked 2026-12-26 against aistudio.google.com
/// image generation docs).
const IMAGE_MODEL_MARKERS: [&str; 2] = ["-image", "nano-banana"];

/// Whether a Gemini model id names an image generation model. This is a
/// fail-closed naming rule, not a capability lookup: an id that matches no
/// marker is refused image generation before any request is sent.
pub fn is_image_generation_model(model_name: &str) -> bool {
    let model_name = model_name.to_ascii_lowercase();
    IMAGE_MODEL_MARKERS
        .iter()
        .any(|marker| model_name.contains(marker))
}

impl Provider for Gemini {
    async fn chat(&self, request: &ChatRequest) -> Result<ChatResponse, ProviderError> {
        let mut answered = Vec::new();
        let reply = self.reply(request, &mut answered).await;
        reply.map_err(|error| error.after_answers(answered))
    }
}

impl Gemini {
    /// Asks for one reply. `answered` gets its usage once the model has
    /// answered, also when the reply then fails.
    async fn reply(
        &self,
        request: &ChatRequest,
        answered: &mut Vec<Option<Usage>>,
    ) -> Result<ChatResponse, ProviderError> {
        if request.research || !request.research_results.is_empty() {
            return Err(ProviderError::Unsupported(
                "Gemini Interactions does not support tellm's research function".to_string(),
            ));
        }
        let user_step = user_input_step(&request.input)?;
        let mut fields = request_fields(
            request,
            self.off_effort.as_deref(),
            self.max_effort.as_deref(),
        )?;
        merge_request_fields(&mut fields, &self.request_fields);
        let response_body = self
            .send_request(&RequestBody {
                fields,
                conversation_field: "input",
                conversation: request
                    .history
                    .iter()
                    .map(Arc::as_ref)
                    .chain([&user_step])
                    .collect(),
            })
            .await?;
        let usage = usage_from_response(&response_body);
        answered.push(usage);
        let steps = response_body
            .get("steps")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        let status = response_body.get("status").and_then(Value::as_str);
        let mut text = extract_text(&steps);
        let images = extract_images(&steps);
        let mut incomplete = false;

        match status {
            None | Some("completed") => {}
            Some("incomplete") => {
                if let Some(refusal) = interaction_safety_refusal(&response_body) {
                    return Err(ProviderError::Refusal(refusal));
                }
                if text.trim().is_empty() && images.is_empty() {
                    let message = match interaction_error_summary(&response_body) {
                        Some(detail) => format!(
                            "the reply stopped before any answer text (Gemini interaction incomplete: {detail})"
                        ),
                        None => INCOMPLETE_BEFORE_TEXT.to_string(),
                    };
                    return Err(ProviderError::Api {
                        status: 200,
                        message,
                    });
                }
                incomplete = true;
                if text.trim().is_empty() {
                    text = INCOMPLETE_NOTE.trim_start().to_string();
                } else {
                    text.push_str(INCOMPLETE_NOTE);
                }
            }
            Some("failed") => {
                if let Some(refusal) = interaction_safety_refusal(&response_body) {
                    return Err(ProviderError::Refusal(refusal));
                }
                let message = match interaction_error_summary(&response_body) {
                    Some(detail) => format!("Gemini interaction failed: {detail}"),
                    None => "Gemini interaction failed".to_string(),
                };
                return Err(ProviderError::Api {
                    status: 200,
                    message,
                });
            }
            Some("cancelled") => {
                let message = match interaction_error_summary(&response_body) {
                    Some(detail) => format!("Gemini interaction was cancelled: {detail}"),
                    None => "Gemini interaction was cancelled".to_string(),
                };
                return Err(ProviderError::Api {
                    status: 200,
                    message,
                });
            }
            Some(other) => {
                return Err(ProviderError::Unsupported(format!(
                    "Gemini interaction status {other:?} requires unsupported follow-up handling"
                )));
            }
        }

        let mut turn_items = Vec::with_capacity(1 + steps.len());
        turn_items.push(user_step);
        turn_items.extend(steps);

        Ok(ChatResponse {
            text,
            images,
            turn_items,
            usage,
            request_usages: Vec::new(),
            research_calls: Vec::new(),
            incomplete,
        })
    }
}

/// The sources cited by the `url_citation` annotations of a reply's
/// `model_output` steps, in order of first citation and without repeats.
/// Takes a reply's `turn_items` or `steps`; other steps are skipped.
pub fn cited_sources(steps: &[Value]) -> Vec<CitedSource> {
    research::sources_from_annotations(
        steps
            .iter()
            .filter(|step| step.get("type").and_then(Value::as_str) == Some("model_output"))
            .flat_map(|step| {
                step.get("content")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
            })
            .flat_map(|content| {
                content
                    .get("annotations")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
            }),
    )
}

/// Reads an Interaction `usage` object into disjoint [`Usage`] buckets. The
/// cached tokens are part of the prompt total, so ordinary input is what
/// remains; thinking is billed as output, so it is added to it. Grounding
/// tool counts become web searches.
pub fn usage_from_response(body: &Value) -> Option<Usage> {
    let usage = body.get("usage")?;
    let cached_input_tokens = usage_count(usage, "/total_cached_tokens");
    let thought_tokens = usage_count(usage, "/total_thought_tokens");
    let web_searches = usage
        .get("grounding_tool_count")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|entry| usage_count(entry, "/count"))
        .fold(0_u64, u64::saturating_add);

    Some(Usage {
        input_tokens: usage_count(usage, "/total_input_tokens").saturating_sub(cached_input_tokens),
        cached_input_tokens,
        cache_write_tokens: 0,
        output_tokens: usage_count(usage, "/total_output_tokens").saturating_add(thought_tokens),
        reasoning_tokens: thought_tokens,
        web_searches,
        other_web_actions: 0,
        reported_cost_usd: None,
        context_tokens: None,
    })
}

impl Gemini {
    async fn send_request(&self, body: &RequestBody<&Value>) -> Result<Value, ProviderError> {
        let response = self
            .http
            .post(format!("{}/v1/interactions", self.base_url))
            .header("x-goog-api-key", &self.api_key)
            .header(CONTENT_TYPE, "application/json")
            .body(body.to_bytes())
            .send()
            .await?;

        match read_provider_response(response).await? {
            ProviderReply::Success(body) => Ok(body),
            ProviderReply::Error { status, body } => Err(api_error(status, &body)),
        }
    }
}

/// Every field of a request but its `input`.
fn request_fields(
    request: &ChatRequest,
    off_effort: Option<&str>,
    max_effort: Option<&str>,
) -> Result<Value, ProviderError> {
    let mut body = json!({
        "model": request.model,
        "store": false,
        "stream": false,
    });

    if let Some(system) = &request.system
        && !system.is_empty()
    {
        body["system_instruction"] = json!(system);
    }

    let mut generation_config = serde_json::Map::new();
    if let Some(thinking) = thinking_level(request.thinking, off_effort, max_effort) {
        generation_config.insert("thinking_level".to_string(), json!(thinking));
    }
    if !generation_config.is_empty() {
        body["generation_config"] = Value::Object(generation_config);
    }

    if request.web_search {
        body["tools"] = json!([
            {
                "type": "google_search",
                "search_types": ["web_search"]
            }
        ]);
    } else if request.one_off {
        // From 2027-01-12 a cache write on Gemini 4 models costs 1.25 times
        // the input rate, and no later request normally reads a one-off's
        // input back (a message-mode exchange only after `/mode chat`).
        // `mode: "off"` stops this turn's writes and keeps cache reads; it
        // applies to one request only. A request with Google Search keeps
        // writing, as on the other wire formats. Checked 2026-12-18 against
        // aistudio.google.com, caching and the v1 Interactions API reference.
        body["cache_control"] = json!({ "mode": "off" });
    }

    if request.image_generation {
        if !is_image_generation_model(&request.model) {
            return Err(ProviderError::Unsupported(format!(
                "Gemini image generation requires an image-capable model such as gemini-nano-banana-3, not {}",
                request.model
            )));
        }
        body["response_format"] = json!({ "type": "image" });
    }

    Ok(body)
}

fn user_input_step(input: &[ContentPart]) -> Result<Value, ProviderError> {
    let content = input
        .iter()
        .map(content_part)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(with_field(
        json!({ "type": "user_input" }),
        "content",
        content,
    ))
}

fn content_part(part: &ContentPart) -> Result<Value, ProviderError> {
    match part {
        ContentPart::Text { text } => Ok(json!({
            "type": "text",
            "text": text,
        })),
        ContentPart::Image { media_type, base64 } => {
            if !is_supported_image(media_type) {
                return Err(ProviderError::Unsupported(format!(
                    "Gemini Interactions does not support image media type {media_type}"
                )));
            }
            Ok(json!({
                "type": "image",
                "data": base64,
                "mime_type": media_type,
            }))
        }
        ContentPart::Document {
            media_type,
            base64,
            name,
        } => {
            let (block, mime_type) = file_block(media_type).ok_or_else(|| {
                unsupported_file("Gemini Interactions", media_type, name.as_deref())
            })?;
            Ok(json!({
                "type": block,
                "data": base64,
                "mime_type": mime_type,
            }))
        }
    }
}

/// Off omits the level unless the model's `off_effort` config names one,
/// and Max takes `max_effort` before [`DEFAULT_MAX_EFFORT`].
fn thinking_level<'a>(
    thinking: ThinkingLevel,
    off_effort: Option<&'a str>,
    max_effort: Option<&'a str>,
) -> Option<&'a str> {
    thinking.effort(off_effort, max_effort, DEFAULT_MAX_EFFORT)
}

fn extract_text(steps: &[Value]) -> String {
    let mut text = String::new();
    for step in steps {
        if step.get("type").and_then(Value::as_str) != Some("model_output") {
            continue;
        }
        for content in step
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if content.get("type").and_then(Value::as_str) == Some("text")
                && let Some(part) = content.get("text").and_then(Value::as_str)
            {
                text.push_str(part);
            }
        }
    }
    text
}

fn extract_images(steps: &[Value]) -> Vec<GeneratedImage> {
    steps
        .iter()
        .filter(|step| step.get("type").and_then(Value::as_str) == Some("model_output"))
        .flat_map(|step| {
            step.get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
        .filter(|content| content.get("type").and_then(Value::as_str) == Some("image"))
        .filter_map(|content| {
            Some(GeneratedImage {
                media_type: content
                    .get("mime_type")
                    .and_then(Value::as_str)
                    .unwrap_or("image/png")
                    .to_string(),
                base64: content.get("data").and_then(Value::as_str)?.to_string(),
            })
        })
        .collect()
}

/// Turns an HTTP error response into a [`ProviderError`]. Documented Gemini
/// safety blocks on HTTP 400 become [`ProviderError::Refusal`] (checked
/// 2026-12-21 against aistudio.google.com, safety settings and API errors).
/// Other HTTP 400s (such as `invalid_request`, `failed_precondition`, or
/// generic `INVALID_ARGUMENT`) and all non-400 errors stay
/// [`ProviderError::Api`]. Google's API error codes include none for input
/// over the model's context window (checked 2026-11-19 against ai.google.dev,
/// API errors), so tellm does not guess one from the message.
fn api_error(status: u16, body: &Value) -> ProviderError {
    if status == 400 {
        let error_object = body.get("error").unwrap_or(body);
        if let Some(refusal) = safety_refusal_from_error_object(error_object) {
            return ProviderError::Refusal(refusal);
        }
    }
    ProviderError::Api {
        status,
        message: api_error_message(body),
    }
}

fn api_error_message(body: &Value) -> String {
    body.get("error")
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str)
        .filter(|message| !message.trim().is_empty())
        .or_else(|| {
            body.get("message")
                .and_then(Value::as_str)
                .filter(|message| !message.trim().is_empty())
        })
        .or_else(|| {
            body.get("error")
                .and_then(|error| error.get("code"))
                .and_then(Value::as_str)
                .filter(|code| !code.trim().is_empty())
        })
        .unwrap_or("unknown Gemini API error")
        .to_string()
}

/// Collects structured error objects attached to an Interaction response
/// (`errors: [...]` per the Interactions API reference, plus singular `error`
/// if present).
fn interaction_errors(body: &Value) -> Vec<&Value> {
    let mut errors = Vec::new();
    if let Some(list) = body.get("errors").and_then(Value::as_array) {
        errors.extend(list.iter().filter(|entry| entry.is_object()));
    }
    match body.get("error") {
        Some(entry) if entry.is_object() => errors.push(entry),
        Some(list) if list.is_array() => {
            if let Some(items) = list.as_array() {
                errors.extend(items.iter().filter(|entry| entry.is_object()));
            }
        }
        _ => {}
    }
    errors
}

fn interaction_safety_refusal(body: &Value) -> Option<String> {
    interaction_errors(body)
        .into_iter()
        .find_map(safety_refusal_from_error_object)
}

fn interaction_error_summary(body: &Value) -> Option<String> {
    let parts: Vec<String> = interaction_errors(body)
        .into_iter()
        .filter_map(|entry| {
            let message = entry
                .get("message")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|message| !message.is_empty());
            let code = entry
                .get("code")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|code| !code.is_empty());
            match (message, code) {
                (Some(message), Some(code)) if !message.contains(code) => {
                    Some(format!("{message} ({code})"))
                }
                (Some(message), _) => Some(message.to_string()),
                (None, Some(code)) => Some(code.to_string()),
                (None, None) => None,
            }
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

/// Matches a Gemini error object against documented safety/policy block
/// signals (checked 2026-12-21 against aistudio.google.com, safety settings
/// and API errors):
/// - string `error.code` in the documented safety block code set
/// - `error.details[].reason` (Google RPC `ErrorInfo`) in that same set
/// - when `error.code` is absent or numeric (not an explicit non-safety string
///   code like `invalid_request`), the documented `Input blocked:` message
///   prefix
fn safety_refusal_from_error_object(error: &Value) -> Option<String> {
    let message = error
        .get("message")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|message| !message.is_empty());

    if let Some(code) = error.get("code").and_then(Value::as_str) {
        if is_safety_block_code(code) {
            return Some(
                message
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("blocked by Gemini safety filter ({code})")),
            );
        }
        return None;
    }

    if let Some(reason) = error
        .get("details")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|detail| detail.get("reason").and_then(Value::as_str))
        .find(|reason| is_safety_block_code(reason))
    {
        return Some(
            message
                .map(str::to_string)
                .unwrap_or_else(|| format!("blocked by Gemini safety filter ({reason})")),
        );
    }

    if let Some(message) = message
        && starts_with_ignore_ascii_case(message, "input blocked:")
    {
        return Some(message.to_string());
    }

    None
}

/// Documented Gemini Interactions safety and content-policy block codes
/// (checked 2026-12-21 against aistudio.google.com, safety settings and API
/// errors). Accepts either bare codes or URI-form codes whose final segment
/// names one of these codes.
fn is_safety_block_code(code: &str) -> bool {
    let token = code.rsplit('/').next().unwrap_or(code).trim();
    matches!(
        token.to_ascii_lowercase().as_str(),
        "safety"
            | "jailbreak"
            | "prohibited_content"
            | "blocklist"
            | "recitation"
            | "spii"
            | "image_safety"
            | "image_prohibited_content"
            | "image_recitation"
    )
}

fn starts_with_ignore_ascii_case(text: &str, prefix: &str) -> bool {
    text.get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn is_supported_image(media_type: &str) -> bool {
    matches!(
        media_type,
        "image/png"
            | "image/jpeg"
            | "image/webp"
            | "image/heic"
            | "image/heif"
            | "image/gif"
            | "image/bmp"
            | "image/tiff"
    )
}

/// The content block a file goes in, and Gemini's name for its type, or
/// `None` for a file it doesn't read. Checked 2026-12-22 against
/// ai.google.dev, Interactions API reference (audio, video and document
/// content). A `document` block takes CSV as well, but tellm sends every text
/// file as text.
fn file_block(media_type: &str) -> Option<(&'static str, &str)> {
    Some(match media_type {
        "audio/mp4" => ("audio", "audio/m4a"),
        "audio/aac" | "audio/aiff" | "audio/flac" | "audio/mpeg" | "audio/ogg" | "audio/wav"
        | "audio/webm" => ("audio", media_type),
        "video/quicktime" => ("video", "video/mov"),
        "video/x-msvideo" => ("video", "video/avi"),
        "video/x-ms-wmv" => ("video", "video/wmv"),
        "video/3gpp" | "video/mp4" | "video/mpeg" | "video/webm" | "video/x-flv" => {
            ("video", media_type)
        }
        "application/pdf"
        | "application/msword"
        | "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        | "application/vnd.openxmlformats-officedocument.wordprocessingml.template"
        | "application/vnd.oasis.opendocument.text"
        | "application/vnd.ms-excel"
        | "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        | "application/vnd.oasis.opendocument.spreadsheet"
        | "application/vnd.ms-powerpoint"
        | "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        | "application/vnd.oasis.opendocument.presentation" => ("document", media_type),
        _ => return None,
    })
}
