//! OpenAI chat-completions-compatible client (`POST /chat/completions`).
//!
//! This is the catch-all wire format: Ollama (`http://localhost:11434/v1`),
//! DeepSeek, OpenRouter, Moonshot, and anything else that speaks the
//! completions dialect. `base_url` is mandatory — there is no default,
//! because "compat" always means "someone else's endpoint".
//!
//! Mapping notes (checked 2026-07-04 against platform.openai.com and
//! docs.ollama.com - re-check live provider docs before changing these mappings):
//! - Reasoning: `reasoning_effort` where the provider supports it; silently
//!   ignored by those that don't (that's the dialect's convention). `Off`
//!   omits it unless the model's `off_effort` names a value.
//! - Web search / image generation: not part of this dialect —
//!   `ProviderError::Unsupported` so the user gets told instead of guessing.
//! - Images: `image_url` content parts (data URLs); documents: unsupported.
//! - Context window: only OpenRouter documents an error for it, so only its
//!   `error.metadata.error_type` becomes `ProviderError::ContextWindowExceeded`
//!   (checked 2026-11-19, see [`OPENROUTER_CONTEXT_LENGTH_EXCEEDED`]).
//! - Usage: `usage.prompt_tokens` includes cached input;
//!   `prompt_tokens_details.cached_tokens` counts cache reads and
//!   `prompt_tokens_details.cache_write_tokens` cache writes where the endpoint
//!   bills them, and `completion_tokens` includes
//!   `completion_tokens_details.reasoning_tokens` (checked 2026-11-18 against
//!   openrouter.ai usage accounting). DeepSeek reports cache reads as
//!   `prompt_cache_hit_tokens` instead (checked 2026-11-18 against
//!   api-docs.deepseek.com, context caching). OpenRouter adds `usage.cost`,
//!   the amount charged in credits, which are US dollars; it is trusted only
//!   from openrouter.ai, because the field has no shared meaning in the
//!   dialect.
//! - A 200 with a top-level `error` and no `choices`, or with an `error` on
//!   `choices[0]`, is a provider error (checked 2026-11-27 against
//!   openrouter.ai, API errors).
//! - `finish_reason: "length"`: a partial answer gets a closing note and one
//!   without text is an error; `content_filter` is a refusal (checked
//!   2026-11-27 against developers.openai.com, chat completions reference).

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use reqwest::header::CONTENT_TYPE;
use serde_json::{Value, json};
use tellm_core::{
    CUT_OFF_NOTE, ChatRequest, ChatResponse, ContentPart, GeneratedImage, OUTPUT_LIMIT_BEFORE_TEXT,
    Provider, ProviderError, ProviderReply, RequestBody, ThinkingLevel, Usage, check_file_types,
    merge_request_fields, read_provider_response, trim_trailing_slash, usage_count, with_field,
};

pub const PROVIDER_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
pub const PROVIDER_REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
/// `reasoning_effort` sent for `ThinkingLevel::Max` unless the model's
/// `max_effort` config names another tier. "max" is not in the dialect and
/// is an invalid enum value on endpoints that do not define it, so the
/// default stays at "high".
pub const DEFAULT_MAX_EFFORT: &str = "high";

#[derive(Clone)]
pub struct Compat {
    http: reqwest::Client,
    chat_completions_url: String,
    api_key: Option<String>,
    max_effort: Option<String>,
    off_effort: Option<String>,
    request_fields: serde_json::Map<String, Value>,
}

impl Compat {
    pub fn new(api_key: impl Into<String>, base_url: impl Into<String>) -> Self {
        Self::with_client(api_key, base_url, default_http_client())
    }

    pub fn with_base_url_and_timeout(
        api_key: impl Into<String>,
        base_url: impl Into<String>,
        request_timeout: Duration,
    ) -> Self {
        let http = build_http_client(request_timeout);
        Self::with_client(api_key, base_url, http)
    }

    /// Sets the `reasoning_effort` sent for `ThinkingLevel::Max`, from the
    /// model's `max_effort` config. `None` keeps [`DEFAULT_MAX_EFFORT`].
    pub fn with_max_effort(mut self, max_effort: Option<String>) -> Self {
        self.max_effort = max_effort;
        self
    }

    /// Sets the `reasoning_effort` sent for `ThinkingLevel::Off`, from the
    /// model's `off_effort` config. `None` omits the field, so the endpoint's
    /// default applies.
    pub fn with_off_effort(mut self, off_effort: Option<String>) -> Self {
        self.off_effort = off_effort;
        self
    }

    /// Sets extra request fields merged into outgoing chat-completions bodies
    /// without overwriting tellm-owned keys.
    pub fn with_request_fields(mut self, request_fields: serde_json::Map<String, Value>) -> Self {
        self.request_fields = request_fields;
        self
    }

    fn with_client(
        api_key: impl Into<String>,
        base_url: impl Into<String>,
        http: reqwest::Client,
    ) -> Self {
        let api_key = api_key.into();
        Self {
            http,
            chat_completions_url: chat_completions_url(base_url.into()),
            api_key: (!api_key.trim().is_empty()).then_some(api_key),
            max_effort: None,
            off_effort: None,
            request_fields: serde_json::Map::new(),
        }
    }
}

impl Provider for Compat {
    async fn chat(&self, request: &ChatRequest) -> Result<ChatResponse, ProviderError> {
        let mut answered = Vec::new();
        let reply = self.reply(request, &mut answered).await;
        reply.map_err(|error| error.after_answers(answered))
    }
}

impl Compat {
    /// Asks for one reply. `answered` gets its usage once the model has
    /// answered, also when the reply then fails.
    async fn reply(
        &self,
        request: &ChatRequest,
        answered: &mut Vec<Option<Usage>>,
    ) -> Result<ChatResponse, ProviderError> {
        validate_supported(request)?;

        let user_message = user_message(&request.input);
        let mut fields = request_fields(
            request,
            self.off_effort.as_deref(),
            self.max_effort.as_deref(),
        );
        merge_request_fields(&mut fields, &self.request_fields);
        // Checked 2026-07-04 against OpenAI chat-completions docs.
        let system = request
            .system
            .as_ref()
            .map(|system| json!({ "role": "system", "content": system }));
        let response_body = self
            .send_request(&RequestBody {
                fields,
                conversation_field: "messages",
                conversation: system
                    .iter()
                    .chain(request.history.iter().map(Arc::as_ref))
                    .chain([&user_message])
                    .collect(),
            })
            .await?;
        let usage = usage_from_response(
            &response_body,
            is_openrouter_url(&self.chat_completions_url),
        );
        answered.push(usage);
        // Checked 2026-11-27 against openrouter.ai (API errors): a provider
        // that fails after the headers went out yields a 200 whose body holds
        // only an `error` object and no `choices`, and one that fails partway
        // puts an `error` on `choices[0]` with `finish_reason: "error"`. Both
        // are failures, not answers; a partial answer is not stored.
        let Some(choice) = response_body
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|choices| choices.first())
            .cloned()
        else {
            return Err(ProviderError::Api {
                status: 200,
                message: if response_body.get("error").is_some() {
                    api_error_message(&response_body)
                } else {
                    NO_CHOICES.to_string()
                },
            });
        };
        let message = choice.get("message").cloned().unwrap_or_else(|| {
            json!({
                "role": "assistant",
                "content": null,
            })
        });

        if choice.get("error").is_some()
            || choice.get("finish_reason").and_then(Value::as_str) == Some("error")
        {
            return Err(ProviderError::Api {
                status: 200,
                message: api_error_message(&choice),
            });
        }

        if let Some(refusal) = message.get("refusal").and_then(Value::as_str) {
            return Err(ProviderError::Refusal(refusal.to_string()));
        }
        if choice.get("finish_reason").and_then(Value::as_str) == Some("content_filter") {
            return Err(ProviderError::Refusal(
                "response blocked by content filter".to_string(),
            ));
        }

        let mut text = extract_text(&message);
        let mut incomplete = false;
        // Checked 2026-11-27 against developers.openai.com (chat completions
        // reference): `finish_reason: "length"` means the token limit was
        // reached. tellm sends no limit, so it is the server's own or the
        // context window (Ollama's `num_ctx`). Reasoning may have used it all.
        if choice.get("finish_reason").and_then(Value::as_str) == Some("length") {
            if text.trim().is_empty() {
                return Err(ProviderError::Api {
                    status: 200,
                    message: OUTPUT_LIMIT_BEFORE_TEXT.to_string(),
                });
            }
            incomplete = true;
            text.push_str(CUT_OFF_NOTE);
        }
        Ok(ChatResponse {
            text,
            images: Vec::<GeneratedImage>::new(),
            turn_items: vec![user_message, message],
            usage,
            request_usages: Vec::new(),
            research_calls: Vec::new(),
            incomplete,
        })
    }
}

/// Whether a chat-completions URL points at OpenRouter, whose `usage.cost` is
/// the amount actually charged.
pub fn is_openrouter_url(url: &str) -> bool {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase))
        .is_some_and(|host| host == "openrouter.ai" || host.ends_with(".openrouter.ai"))
}

/// Reads a chat-completions `usage` block into disjoint [`Usage`] buckets.
/// `prompt_tokens` includes cached input, so ordinary input is what remains
/// after cache reads and writes. `trust_reported_cost` accepts `usage.cost`
/// as US dollars; only OpenRouter documents that meaning.
pub fn usage_from_response(body: &Value, trust_reported_cost: bool) -> Option<Usage> {
    let usage = body.get("usage")?;
    let cached_input_tokens = match usage.get("prompt_cache_hit_tokens") {
        // DeepSeek's own field for cache reads.
        Some(_) => usage_count(usage, "/prompt_cache_hit_tokens"),
        None => usage_count(usage, "/prompt_tokens_details/cached_tokens"),
    };
    let cache_write_tokens = usage_count(usage, "/prompt_tokens_details/cache_write_tokens");
    let input_tokens = usage_count(usage, "/prompt_tokens")
        .saturating_sub(cached_input_tokens)
        .saturating_sub(cache_write_tokens);
    let reported_cost_usd = trust_reported_cost
        .then(|| usage.get("cost").and_then(Value::as_f64))
        .flatten()
        .filter(|cost| cost.is_finite() && *cost >= 0.0);

    Some(Usage {
        input_tokens,
        cached_input_tokens,
        cache_write_tokens,
        output_tokens: usage_count(usage, "/completion_tokens"),
        reasoning_tokens: usage_count(usage, "/completion_tokens_details/reasoning_tokens"),
        web_searches: 0,
        other_web_actions: 0,
        reported_cost_usd,
        context_tokens: None,
    })
}

impl Compat {
    async fn send_request(&self, body: &RequestBody<&Value>) -> Result<Value, ProviderError> {
        let mut request = self.http.post(&self.chat_completions_url);
        if let Some(api_key) = &self.api_key {
            request = request.bearer_auth(api_key);
        }
        let response = request
            .header(CONTENT_TYPE, "application/json")
            .body(body.to_bytes())
            .send()
            .await?;

        match read_provider_response(response).await? {
            ProviderReply::Success(body) => Ok(body),
            ProviderReply::Error { status, body } => Err(api_error(
                status,
                &body,
                is_openrouter_url(&self.chat_completions_url),
            )),
        }
    }
}

/// Checks that need no server, so a caller can reject an unsupported
/// request before starting a local model. The client also checks at send.
pub fn validate_supported(request: &ChatRequest) -> Result<(), ProviderError> {
    if request.research || !request.research_results.is_empty() {
        return Err(ProviderError::Unsupported(
            "chat completions compat does not support tellm's research function".to_string(),
        ));
    }
    if request.web_search {
        return Err(ProviderError::Unsupported(
            "chat completions compat does not support provider-native web search".to_string(),
        ));
    }
    if request.image_generation {
        return Err(ProviderError::Unsupported(
            "chat completions compat does not support image generation".to_string(),
        ));
    }
    check_file_types(&request.input, "chat completions compat", |_| false)
}

/// Every field of a request but its `messages`.
fn request_fields(
    request: &ChatRequest,
    off_effort: Option<&str>,
    max_effort: Option<&str>,
) -> Value {
    let mut body = json!({
        "model": request.model,
        "stream": false,
    });

    if let Some(effort) = reasoning_effort(request.thinking, off_effort, max_effort) {
        // Checked 2026-07-04 against Ollama OpenAI-compat docs; other
        // compatible providers either support or ignore this pass-through.
        body["reasoning_effort"] = json!(effort);
    }

    body
}

fn user_message(parts: &[ContentPart]) -> Value {
    let content = content_parts_to_chat(parts);
    with_field(json!({ "role": "user" }), "content", content)
}

/// A user turn of text parts only is one string, the shape every
/// chat-completions server takes. Its parts are separate texts, such as a
/// quoted message, a text file and the question about them, so a blank line
/// keeps them apart as separate content parts would.
fn content_parts_to_chat(parts: &[ContentPart]) -> Value {
    if parts
        .iter()
        .all(|part| matches!(part, ContentPart::Text { .. }))
    {
        return Value::String(
            parts
                .iter()
                .filter_map(|part| match part {
                    ContentPart::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n\n"),
        );
    }

    Value::Array(
        parts
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text { text } => Some(json!({
                    "type": "text",
                    "text": text,
                })),
                ContentPart::Image { media_type, base64 } => Some(with_field(
                    json!({ "type": "image_url" }),
                    "image_url",
                    with_field(json!({}), "url", data_url(media_type, base64)),
                )),
                ContentPart::Document { .. } => None,
            })
            .collect(),
    )
}

/// Checked 2026-07-05: the chat-completions dialect defines reasoning_effort
/// values none/minimal/low/medium/high/xhigh — "max" is not in the dialect
/// and is an invalid enum value (not an ignorable unknown parameter), so Max
/// sends "high" unless the model's `max_effort` config names a tier its
/// endpoint documents (DeepSeek accepts "max", checked 2026-11-16 against
/// api-docs.deepseek.com). Off omits the field unless the model's
/// `off_effort` config names a value, such as "none" where the endpoint can
/// disable reasoning.
fn reasoning_effort<'a>(
    thinking: ThinkingLevel,
    off_effort: Option<&'a str>,
    max_effort: Option<&'a str>,
) -> Option<&'a str> {
    thinking.effort(off_effort, max_effort, DEFAULT_MAX_EFFORT)
}

fn extract_text(message: &Value) -> String {
    match message.get("content") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// OpenRouter's typed error for a request over the model's context window:
/// HTTP 400 with `error.metadata.error_type` set to this value on chat
/// completions (checked 2026-11-19 against openrouter.ai, errors and
/// debugging). The chat-completions dialect has no shared code for it, and
/// DeepSeek's error codes name none (checked 2026-11-19 against
/// api-docs.deepseek.com), so only an openrouter.ai URL is read this way.
pub const OPENROUTER_CONTEXT_LENGTH_EXCEEDED: &str = "context_length_exceeded";

/// OpenRouter's code for a request body over its size limit, an HTTP 413 with
/// the same `error_type` field (checked 2026-12-22 against openrouter.ai,
/// errors and debugging).
pub const OPENROUTER_PAYLOAD_TOO_LARGE: &str = "payload_too_large";

/// Turns an error response into a [`ProviderError`], telling a request that
/// is too large apart from other API errors where the endpoint documents a
/// code for it.
fn api_error(status: u16, body: &Value, is_openrouter: bool) -> ProviderError {
    let message = api_error_message(body);
    let error_type = body
        .pointer("/error/metadata/error_type")
        .and_then(Value::as_str);
    let too_large = matches!(
        (status, error_type),
        (400, Some(OPENROUTER_CONTEXT_LENGTH_EXCEEDED)) | (413, Some(OPENROUTER_PAYLOAD_TOO_LARGE))
    );
    if is_openrouter && too_large {
        ProviderError::ContextWindowExceeded { status, message }
    } else {
        ProviderError::Api { status, message }
    }
}

/// Error message for a successful response that holds no choice.
pub const NO_CHOICES: &str = "the response has no choices";

fn api_error_message(value: &Value) -> String {
    value
        .pointer("/error/message")
        .or_else(|| value.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("unknown chat completions API error")
        .to_string()
}

fn data_url(media_type: &str, base64: &str) -> String {
    format!("data:{media_type};base64,{base64}")
}

fn chat_completions_url(base_url: String) -> String {
    let mut url = trim_trailing_slash(base_url);
    url.push_str("/chat/completions");
    url
}

fn default_http_client() -> reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    // Client clones retain the same connection pool, so models using the
    // default timeout do not rebuild TLS and pooling state per message.
    CLIENT
        .get_or_init(|| build_http_client(PROVIDER_REQUEST_TIMEOUT))
        .clone()
}

fn build_http_client(request_timeout: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(PROVIDER_CONNECT_TIMEOUT.min(request_timeout))
        .timeout(request_timeout)
        .build()
        .expect("valid reqwest client configuration")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_openrouters_errors_say_that_a_request_is_too_large() {
        for (status, message, error_type) in [
            (
                400,
                "This endpoint's maximum context length is 131072 tokens.",
                "context_length_exceeded",
            ),
            (413, "Request body too large.", "payload_too_large"),
        ] {
            let body = json!({
                "error": {
                    "code": status,
                    "message": message,
                    "metadata": { "error_type": error_type }
                }
            });
            assert!(matches!(
                api_error(status, &body, true),
                ProviderError::ContextWindowExceeded { .. }
            ));
            assert!(matches!(
                api_error(status, &body, false),
                ProviderError::Api { .. }
            ));
            assert!(matches!(
                api_error(502, &body, true),
                ProviderError::Api { status: 502, .. }
            ));
        }
        assert!(matches!(
            api_error(400, &json!({ "error": { "message": "bad" } }), true),
            ProviderError::Api { status: 400, .. }
        ));
    }
}
