//! OpenAI Responses API client (`POST /v1/responses`) - used for OpenAI,
//! Meta Model API, and xAI (Grok) via `base_url` switch.
//!
//! Mapping notes (checked 2026-07-04 against platform.openai.com, refreshed
//! 2026-07-09 against docs.x.ai for Grok 4.5, and checked 2026-07-09 against
//! dev.meta.ai - re-check live provider docs before changing these mappings):
//! - Reasoning: `reasoning: {"effort": ...}`. The two ends come from the
//!   model's config: `Off` sends its `off_effort` and omits the field when
//!   that is unset, and `Max` sends its `max_effort`.
//!   OpenAI returns `encrypted_content` on reasoning items by default under
//!   `store: false`, so stateless history can replay them without asking;
//!   its docs call `include: ["reasoning.encrypted_content"]` a legacy value
//!   that is accepted but not required (checked 2026-12-12 against
//!   developers.openai.com, reasoning and conversation-state guides). xAI
//!   and Meta still return it only on request, so they get the flag at every
//!   level, `Off` included, since their models reason anyway (checked
//!   2026-11-16 against docs.x.ai and dev.meta.ai).
//! - State: `store: false`; history is carried by raw input/output items in
//!   `ChatRequest::history` / `ChatResponse::turn_items`.
//! - System prompts: the first item of `input` on every provider, never
//!   top-level `instructions`, so the prompt is part of the cached prefix.
//!   The role is `developer` on OpenAI and Meta and `system` on xAI (checked
//!   2026-11-19, see `system_message`).
//! - Web search: OpenAI and Meta Model API use `{"type": "web_search"}`;
//!   xAI uses `web_search` plus `x_search` for tellm's search toggle.
//! - Image generation: `{"type": "image_generation"}` tool (OpenAI and xAI,
//!   checked 2026-12-26 against developers.openai.com and docs.grok.com);
//!   Meta Model API reasoning models support image understanding, not image
//!   generation. Results come back as raw base64 in `image_generation_call`
//!   output items (PNG, JPEG, or WebP).
//! - Files/images: `input_file` / `input_image` content parts. OpenAI takes
//!   PNG, JPEG, WEBP and GIF images (checked 2026-11-27, see
//!   `is_supported_openai_image`); xAI and Meta check their own. OpenAI reads
//!   PDF and Office files, xAI only PDF. Audio is `input_audio` with an
//!   `audio_url` (OpenAI and Meta) and video `input_video` with a `video_url`
//!   (Meta), both as data URLs (checked 2026-12-22, see
//!   `is_supported_openai_document`, `is_supported_openai_audio` and
//!   `is_supported_meta_file`).
//! - `status: "incomplete"`: a partial answer gets a closing note, one
//!   without text is an error, and `content_filter` is a refusal (checked
//!   2026-11-27, see `incomplete_note`).
//! - Context window: OpenAI's `error.code` `context_length_exceeded` becomes
//!   `ProviderError::ContextWindowExceeded` (checked 2026-11-19, see
//!   [`CONTEXT_LENGTH_EXCEEDED`]), and so does the HTTP 400 that Meta
//!   documents by its message (checked 2026-12-22, see
//!   [`META_CONTEXT_LENGTH`]); xAI documents nothing for it.
//! - Usage: `usage.input_tokens` includes cache reads and writes;
//!   `input_tokens_details.cached_tokens` counts billed reads and
//!   `input_tokens_details.cache_write_tokens` billed writes, so ordinary input
//!   is the remainder; `output_tokens` includes
//!   `output_tokens_details.reasoning_tokens` (checked 2026-11-18 against
//!   developers.openai.com, prompt caching). See [`usage_from_response`] for
//!   the difference between searches and other web actions.
//!   xAI adds `usage.cost_in_usd_ticks`, the billed cost after
//!   caching discounts and server-side tool fees at 10^10 ticks per US dollar
//!   (checked 2026-11-18 against docs.x.ai, cost tracking). Meta Model API
//!   reports the same OpenAI-shaped fields and no cost.
//! - Research (checked 2026-12-12 against developers.openai.com, function
//!   calling, reasoning and prompt caching guides): the built-in function is
//!   a flat `{"type": "function", "name", "description", "parameters",
//!   "strict": true}` tool, and strict mode needs every property required
//!   and `additionalProperties: false`. A call comes back as a
//!   `function_call` output item with `call_id`, `name` and `arguments` as a
//!   JSON string; parallel calls are on by default, so one reply can hold
//!   several. The answer is a `function_call_output` input item with the
//!   same `call_id` and a string `output`. Under `store: false` the reasoning
//!   items returned with the calls are replayed with them in their original
//!   order, which the verbatim `turn_items` already do. Tool definitions are
//!   part of the cached prefix, so the definition never changes between
//!   requests. The docs say nothing on replaying calls once the function is
//!   no longer declared, so tellm sends a request without the function
//!   through [`research_as_text`], which rewrites them as text.
//! - ChatGPT plan (checked 2026-12-15 against developers.openai.com,
//!   Sign in with ChatGPT: models and inference, preview limitations, errors
//!   and recovery; Responses streaming events reference): a request on the
//!   user's plan carries the sign-in's access token as its bearer, always
//!   goes to `https://api.openai.com/v1/responses`, and sets `store: false`
//!   and `stream: true`. The body tellm builds already leaves out every field
//!   the route refuses (`max_output_tokens`, `temperature`, `metadata`,
//!   `previous_response_id`, `prompt_cache_retention`, `user` and the rest)
//!   and sends the system prompt as a `developer` message, which the route
//!   takes; `system` items are refused. Web search is allowed; image
//!   generation is refused, and function tools would need a namespace, so
//!   the research function isn't offered. The reply is read from the event
//!   stream: only `response.completed` (or `response.incomplete`) finishes
//!   it, with the whole response; `response.failed` carries
//!   `response.error {code, message}`, an `error` event carries `code`,
//!   `message` and `param`, and a stream that ends before either is an
//!   interrupted reply. A usage limit reached mid-stream arrives as
//!   `response.failed`. `subscription_sharing_usage_limit_exceeded` becomes
//!   [`ProviderError::UsageLimit`]; OpenAI gives no reset time with it.
//! - Sources (checked 2026-12-12 against developers.openai.com, web search
//!   guide): a reply that searched cites its sources as `url_citation`
//!   annotations (`url`, `title`, `start_index`, `end_index`) on the
//!   `output_text` of its `message` items; [`cited_sources`] reads them for a
//!   research model's findings. OpenAI asks that an interface showing web
//!   results, or information from them, show inline citations as prominent,
//!   clickable links.

pub mod chatgpt;

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use reqwest::header::CONTENT_TYPE;
use serde_json::{Value, json};
pub use tellm_core::research::CitedSource;
use tellm_core::research::{self, ResearchCall, ResearchResult};
use tellm_core::{
    CUT_OFF_NOTE, ChatRequest, ChatResponse, ContentPart, GeneratedImage, OUTPUT_LIMIT_BEFORE_TEXT,
    Provider, ProviderError, ProviderReply, RequestBody, ThinkingLevel, Usage, check_file_types,
    check_image_types, merge_request_fields, read_provider_response, trim_trailing_slash,
    usage_count, with_field,
};

pub const OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
pub const META_MODEL_API_BASE_URL: &str = "https://api.meta.ai/v1";
pub const XAI_BASE_URL: &str = "https://api.x.ai/v1";
pub const PROVIDER_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
pub const PROVIDER_REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
// A plan stream can stay active through long reasoning and searches. Bound
// even a stream of keep-alives to six read timeouts (one hour in production)
// so the room's next message cannot wait forever.
const PLAN_TIMEOUT_MULTIPLIER: u32 = 6;
/// `reasoning.effort` sent for `ThinkingLevel::Max` unless the model's
/// `max_effort` config names another tier. Which tier tops a model's list
/// differs per model ("max" on some, nothing above "xhigh" or "high" on
/// others), so tellm does not guess from the model name. "xhigh" is accepted
/// by GPT-5.2 and later, by every Muse model, and by every current Grok
/// (4.5 treats it as "high"); an older OpenAI model that stops at "high"
/// needs `max_effort = "high"`.
pub const DEFAULT_MAX_EFFORT: &str = "xhigh";

#[derive(Clone)]
pub struct Responses {
    http: reqwest::Client,
    request_timeout: Duration,
    base_url: String,
    api_key: String,
    max_effort: Option<String>,
    off_effort: Option<String>,
    request_fields: serde_json::Map<String, Value>,
    /// The request runs on a ChatGPT plan (see the module notes).
    chatgpt_plan: bool,
}

impl Responses {
    pub fn new(api_key: impl Into<String>, base_url: Option<String>) -> Self {
        // Reuse the production connection pool across rooms and model
        // entries. Authentication is still attached per request.
        static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
        let http = CLIENT.get_or_init(|| build_http_client(PROVIDER_REQUEST_TIMEOUT));
        Self::with_client(api_key, base_url, http.clone(), PROVIDER_REQUEST_TIMEOUT)
    }

    /// Sets the `reasoning.effort` sent for `ThinkingLevel::Max`, from the
    /// model's `max_effort` config. `None` keeps [`DEFAULT_MAX_EFFORT`].
    pub fn with_max_effort(mut self, max_effort: Option<String>) -> Self {
        self.max_effort = max_effort;
        self
    }

    /// Sets the `reasoning.effort` sent for `ThinkingLevel::Off`, from the
    /// model's `off_effort` config. `None` omits `reasoning`, so the model
    /// reasons at its own default.
    pub fn with_off_effort(mut self, off_effort: Option<String>) -> Self {
        self.off_effort = off_effort;
        self
    }

    /// Runs requests on the user's ChatGPT plan: the key is the sign-in's
    /// access token, the reply is streamed, and image generation and the
    /// research function are refused (see the module notes).
    pub fn with_chatgpt_plan(mut self) -> Self {
        self.chatgpt_plan = true;
        self
    }

    /// Sets extra request fields merged into outgoing API-key Responses
    /// bodies without overwriting tellm-owned keys. Ignored on ChatGPT plan
    /// requests.
    pub fn with_request_fields(mut self, request_fields: serde_json::Map<String, Value>) -> Self {
        self.request_fields = request_fields;
        self
    }

    /// Sets the total timeout for ordinary requests and the time to wait
    /// for each read on a ChatGPT plan. A plan request gets up to six
    /// times that long in total.
    pub fn with_base_url_and_timeout(
        api_key: impl Into<String>,
        base_url: Option<String>,
        request_timeout: Duration,
    ) -> Self {
        let http = build_http_client(request_timeout);
        Self::with_client(api_key, base_url, http, request_timeout)
    }

    fn with_client(
        api_key: impl Into<String>,
        base_url: Option<String>,
        http: reqwest::Client,
        request_timeout: Duration,
    ) -> Self {
        Self {
            http,
            request_timeout,
            base_url: trim_trailing_slash(base_url.unwrap_or_else(|| OPENAI_BASE_URL.to_string())),
            api_key: api_key.into(),
            max_effort: None,
            off_effort: None,
            request_fields: serde_json::Map::new(),
            chatgpt_plan: false,
        }
    }
}

fn build_http_client(request_timeout: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(PROVIDER_CONNECT_TIMEOUT.min(request_timeout))
        .read_timeout(request_timeout)
        .timeout(request_timeout)
        .build()
        .expect("valid reqwest client configuration")
}

impl Provider for Responses {
    async fn chat(&self, request: &ChatRequest) -> Result<ChatResponse, ProviderError> {
        let mut answered = Vec::new();
        let reply = self.reply(request, &mut answered).await;
        reply.map_err(|error| error.after_answers(answered))
    }
}

impl Responses {
    /// Asks for one reply. `answered` gets its usage once the model has
    /// answered, also when the reply then fails.
    async fn reply(
        &self,
        request: &ChatRequest,
        answered: &mut Vec<Option<Usage>>,
    ) -> Result<ChatResponse, ProviderError> {
        let is_xai = self.is_xai_request(request);
        let is_meta = self.is_meta_model_api_request(request);
        if is_meta && request.image_generation {
            return Err(ProviderError::Unsupported(
                "Meta Model API Responses supports image understanding, not image_generation"
                    .to_string(),
            ));
        }
        if self.chatgpt_plan && request.image_generation {
            return Err(ProviderError::Unsupported(
                "a ChatGPT plan can't run image generation".to_string(),
            ));
        }
        if self.chatgpt_plan && (request.research || !request.research_results.is_empty()) {
            return Err(ProviderError::Unsupported(
                "a ChatGPT plan can't run tellm's research function".to_string(),
            ));
        }

        // xAI and Meta publish their own image limits; they answer for them.
        if !is_xai && !is_meta {
            check_image_types(
                &request.input,
                "OpenAI Responses",
                is_supported_openai_image,
            )?;
        }

        let (endpoint, reads_file): (_, fn(&str) -> bool) = if is_xai {
            ("xAI Responses", is_pdf)
        } else if is_meta {
            ("Meta Model API Responses", is_supported_meta_file)
        } else if self.chatgpt_plan {
            // Checked 2026-12-22 against developers.openai.com (Sign in with
            // ChatGPT, preview limitations): no audio or video input.
            ("a ChatGPT plan", is_supported_openai_document)
        } else {
            ("OpenAI Responses", |media_type| {
                is_supported_openai_document(media_type) || is_supported_openai_audio(media_type)
            })
        };
        check_file_types(&request.input, endpoint, reads_file)?;

        // A continuation that only answers research calls has no new user
        // message: the request ends with the answers.
        let user_message =
            (!request.input.is_empty()).then(|| user_message(&request.input, is_xai));
        let call_outputs: Vec<Value> = request
            .research_results
            .iter()
            .map(function_call_output)
            .collect();
        let mut fields = request_fields(
            request,
            is_xai,
            is_meta,
            self.off_effort.as_deref(),
            self.max_effort.as_deref(),
        );
        if !self.chatgpt_plan {
            merge_request_fields(&mut fields, &self.request_fields);
        }
        let system = request
            .system
            .as_deref()
            .map(|system| system_message(system, is_xai));
        let body = RequestBody {
            fields,
            conversation_field: "input",
            conversation: system
                .iter()
                .chain(request.history.iter().map(Arc::as_ref))
                .chain(&user_message)
                .chain(&call_outputs)
                .collect(),
        };
        let response_body = if self.chatgpt_plan {
            self.send_plan_request(body).await?
        } else {
            let errors = if is_xai {
                Errors::Undocumented
            } else if is_meta {
                Errors::Meta
            } else {
                Errors::OpenAi
            };
            self.send_request(&body, errors).await?
        };
        let output = response_body
            .get("output")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let usage = responses_usage(&response_body, &output, !is_xai && !is_meta);
        answered.push(usage);

        if let Some(refusal) = extract_refusal(&output) {
            return Err(ProviderError::Refusal(refusal));
        }

        let research_calls = research_calls(&output)?;
        if !research_calls.is_empty()
            && response_body.get("status").and_then(Value::as_str) == Some("incomplete")
        {
            // A call stored without its answer would make every later
            // request of the conversation fail, so an unfinished reply that
            // holds one is not kept.
            return Err(ProviderError::Api {
                status: 200,
                message: "the reply stopped early while calling research".to_string(),
            });
        }

        let mut text = extract_text(&output);
        let images = extract_images(&output);
        let mut incomplete = false;
        if research_calls.is_empty()
            && let Some(note) = incomplete_note(&response_body, &text, &images)?
        {
            incomplete = true;
            text.push_str(note);
        }
        let mut turn_items = Vec::with_capacity(1 + call_outputs.len() + output.len());
        turn_items.extend(user_message);
        turn_items.extend(call_outputs);
        turn_items.extend(output);

        Ok(ChatResponse {
            text,
            images,
            turn_items,
            usage,
            request_usages: Vec::new(),
            research_calls,
            incomplete,
        })
    }
}

/// Appended to a reply that stopped early for a reason other than the
/// output limit. Like [`CUT_OFF_NOTE`], only the user sees it.
pub const INCOMPLETE_NOTE: &str = "\n\n(Reply cut off before it finished.)";
/// Refusal text for a reply the provider's content filter stopped.
pub const CONTENT_FILTER_REFUSAL: &str = "the provider's content filter stopped the reply";

/// The closing note for a reply with `status: "incomplete"`, or the error
/// that replaces it.
///
/// Checked 2026-11-27 against developers.openai.com (reasoning guide;
/// Responses reference): a reply that runs out of tokens has `status:
/// "incomplete"` and `incomplete_details.reason: "max_output_tokens"`, which
/// also covers reaching the context window, and its output can be partial or
/// hold nothing but reasoning. The SDKs also name the reason
/// `content_filter`. Without text or an image the turn is an error rather
/// than an empty answer; a filtered reply is a refusal.
fn incomplete_note(
    body: &Value,
    text: &str,
    images: &[GeneratedImage],
) -> Result<Option<&'static str>, ProviderError> {
    if body.get("status").and_then(Value::as_str) != Some("incomplete") {
        return Ok(None);
    }
    let reason = body
        .pointer("/incomplete_details/reason")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    if reason == "content_filter" {
        return Err(ProviderError::Refusal(CONTENT_FILTER_REFUSAL.to_string()));
    }
    let output_limit = reason == "max_output_tokens";
    if text.trim().is_empty() && images.is_empty() {
        return Err(ProviderError::Api {
            status: 200,
            message: if output_limit {
                OUTPUT_LIMIT_BEFORE_TEXT.to_string()
            } else {
                format!("the reply stopped before any answer text (incomplete: {reason})")
            },
        });
    }
    Ok(Some(if output_limit {
        CUT_OFF_NOTE
    } else {
        INCOMPLETE_NOTE
    }))
}

/// Checked 2026-11-27 against developers.openai.com (images and vision,
/// input requirements): PNG, JPEG, WEBP and non-animated GIF.
fn is_supported_openai_image(media_type: &str) -> bool {
    matches!(
        media_type,
        "image/png" | "image/jpeg" | "image/webp" | "image/gif"
    )
}

/// Checked 2026-12-22 against developers.openai.com (file inputs, accepted
/// file types): PDF, Word, OpenDocument text, RTF, Pages, Excel, PowerPoint
/// and Keynote, with no OpenDocument spreadsheet or presentation. Text files
/// arrive as text.
fn is_supported_openai_document(media_type: &str) -> bool {
    is_pdf(media_type)
        || matches!(
            media_type,
            "application/msword"
                | "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                | "application/vnd.oasis.opendocument.text"
                | "application/rtf"
                | "application/vnd.apple.pages"
                | "application/vnd.ms-excel"
                | "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                | "application/vnd.ms-powerpoint"
                | "application/vnd.openxmlformats-officedocument.presentationml.presentation"
                | "application/vnd.apple.keynote"
        )
}

/// Checked 2026-12-22 against developers.openai.com (audio understanding).
/// Only GPT-6.3 Astra takes audio there; OpenAI answers for its other models,
/// so a new one needs no change here. Video goes only to its `video_read`
/// tool, which tellm doesn't offer.
fn is_supported_openai_audio(media_type: &str) -> bool {
    matches!(
        media_type,
        "audio/mpeg" | "audio/mp4" | "audio/ogg" | "audio/wav" | "audio/webm"
    )
}

/// Checked 2026-12-22 against dev.meta.ai (file handling, supported file
/// types). Its audio is MP3 or WAV, so a Telegram voice note doesn't fit.
fn is_supported_meta_file(media_type: &str) -> bool {
    is_pdf(media_type) || matches!(media_type, "audio/mpeg" | "audio/wav" | "video/mp4")
}

/// The only file besides text that xAI documents (checked 2026-12-22 against
/// docs.grok.com, files).
fn is_pdf(media_type: &str) -> bool {
    media_type == "application/pdf"
}

/// xAI's `cost_in_usd_ticks` unit: 10^10 ticks per US dollar (checked
/// 2026-11-18 against docs.x.ai, cost tracking).
pub const USD_TICKS_PER_DOLLAR: f64 = 10_000_000_000.0;

/// Reads a Responses `usage` block into disjoint [`Usage`] buckets. Cache
/// reads and writes are counted inside `input_tokens`, so ordinary input is
/// what remains after both. A null usage block means usage is unknown.
///
/// Checked 2026-12-16 against developers.openai.com, Responses create and
/// web search. OpenAI's optional `tool_usage.web_search.num_requests` counts
/// billable searches, excluding discounted searches and page operations.
/// Without it, exclude known page operations from the estimate and preserve
/// the old count for items with no action. Other Responses providers keep
/// their existing per-item count.
pub fn usage_from_response(body: &Value, output: &[Value]) -> Option<Usage> {
    responses_usage(body, output, true)
}

fn responses_usage(body: &Value, output: &[Value], openai: bool) -> Option<Usage> {
    let usage = body.get("usage").filter(|value| value.is_object())?;
    let cached_input_tokens = usage_count(usage, "/input_tokens_details/cached_tokens");
    let cache_write_tokens = usage_count(usage, "/input_tokens_details/cache_write_tokens");
    let input_tokens = usage_count(usage, "/input_tokens")
        .saturating_sub(cached_input_tokens)
        .saturating_sub(cache_write_tokens);
    let actions = output
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("web_search_call"));
    let action_count = actions.clone().count() as u64;
    let web_searches = if openai {
        body.pointer("/tool_usage/web_search/num_requests")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| {
                actions
                    .filter(|item| {
                        !matches!(
                            item.pointer("/action/type").and_then(Value::as_str),
                            Some("open_page" | "find_in_page")
                        )
                    })
                    .count() as u64
            })
    } else {
        action_count
    };
    let reported_cost_usd = usage
        .get("cost_in_usd_ticks")
        .and_then(Value::as_u64)
        .map(|ticks| ticks as f64 / USD_TICKS_PER_DOLLAR);

    Some(Usage {
        input_tokens,
        cached_input_tokens,
        cache_write_tokens,
        output_tokens: usage_count(usage, "/output_tokens"),
        reasoning_tokens: usage_count(usage, "/output_tokens_details/reasoning_tokens"),
        web_searches,
        other_web_actions: action_count.saturating_sub(web_searches),
        reported_cost_usd,
        context_tokens: None,
    })
}

impl Responses {
    async fn send_request(
        &self,
        body: &RequestBody<&Value>,
        errors: Errors,
    ) -> Result<Value, ProviderError> {
        let response = self
            .http
            .post(format!("{}/responses", self.base_url))
            .bearer_auth(&self.api_key)
            .header(CONTENT_TYPE, "application/json")
            .body(body.to_bytes())
            .send()
            .await?;

        match read_provider_response(response).await? {
            ProviderReply::Success(body) => Ok(body),
            ProviderReply::Error { status, body } => Err(api_error(status, &body, errors)),
        }
    }

    /// Sends a request on a ChatGPT plan and reads its event stream into the
    /// finished response object, the same shape a non-streamed request
    /// returns.
    async fn send_plan_request(
        &self,
        mut body: RequestBody<&Value>,
    ) -> Result<Value, ProviderError> {
        body.fields["stream"] = json!(true);
        // The plan requires streaming and refuses `background` (checked
        // 2026-12-16 against developers.openai.com, Sign in with ChatGPT,
        // Preview limitations). Override only the total deadline. reqwest
        // restarts the read timeout when data arrives, including keep-alives.
        let mut response = self
            .http
            .post(format!("{}/responses", self.base_url))
            .bearer_auth(&self.api_key)
            .header(CONTENT_TYPE, "application/json")
            .body(body.to_bytes())
            .timeout(self.request_timeout.saturating_mul(PLAN_TIMEOUT_MULTIPLIER))
            .send()
            .await?;
        if !response.status().is_success() {
            return match read_provider_response(response).await? {
                ProviderReply::Error { status, body } => Err(plan_http_error(status, &body)),
                ProviderReply::Success(_) => unreachable!("the status is not a success"),
            };
        }
        let mut stream = PlanStream::default();
        while let Some(chunk) = response.chunk().await? {
            if let Some(outcome) = stream.push(&chunk) {
                return outcome;
            }
        }
        stream.finish()
    }

    fn is_xai_request(&self, request: &ChatRequest) -> bool {
        is_xai_endpoint(Some(&self.base_url), &request.model)
    }

    fn is_meta_model_api_request(&self, request: &ChatRequest) -> bool {
        is_meta_model_api_endpoint(Some(&self.base_url), &request.model)
    }
}

/// Whether a Responses request targets xAI rather than OpenAI. Shared with
/// the runtime so capability gating can't drift from request routing.
/// Checked 2026-12-26 against docs.grok.com: xAI serves Responses at both
/// `api.x.ai` and `api.grok.com`.
pub fn is_xai_endpoint(base_url: Option<&str>, model_name: &str) -> bool {
    base_url.is_some_and(|url| url.contains("api.x.ai") || url.contains("api.grok.com"))
        || model_name
            .get(..5)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("grok-"))
}

/// Whether a Responses request targets Meta Model API. Shared with the
/// runtime so `/imagegen` gating matches the provider backstop.
pub fn is_meta_model_api_endpoint(base_url: Option<&str>, model_name: &str) -> bool {
    // Checked 2026-07-09 against dev.meta.ai Model API docs: the Responses
    // base URL is https://api.meta.ai/v1. Rechecked 2026-11-17 (choose a
    // model): every Model API id starts with "muse-", as in muse-wonder-1.0,
    // muse-spark-1.3 and muse-ember-1.0, so the name test covers all of them
    // when a proxy hides the base URL.
    base_url.is_some_and(|url| url.contains("api.meta.ai"))
        || model_name
            .get(..5)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("muse-"))
}

/// Every field of a request but its `input`.
fn request_fields(
    request: &ChatRequest,
    is_xai: bool,
    is_meta: bool,
    off_effort: Option<&str>,
    max_effort: Option<&str>,
) -> Value {
    let mut body = json!({
        "model": request.model,
        "store": false,
    });

    let effort = responses_effort(request.thinking, off_effort, max_effort);
    if let Some(effort) = effort {
        // Checked 2026-07-09 against OpenAI/xAI/Meta Responses reasoning docs.
        body["reasoning"] = json!({ "effort": effort });
    }
    if is_xai || is_meta {
        // Checked 2026-11-16 against docs.x.ai (reasoning, best practices)
        // and dev.meta.ai (Responses API). Grok and Muse models reason even
        // when no effort is sent, and both APIs return `encrypted_content`
        // only when asked (grok-4.7 always does). Under `store: false` Meta
        // answers a replayed reasoning item that lacks it with HTTP 400, so
        // `Off` must still ask. OpenAI returns it by default under
        // `store: false` and calls the flag legacy (checked 2026-12-12
        // against developers.openai.com, reasoning guide), so it gets none.
        body["include"] = json!(["reasoning.encrypted_content"]);
    }

    let tools = tools(request, is_xai);
    if !tools.is_empty() {
        body["tools"] = json!(tools);
    }

    body
}

/// The system prompt as the first item of `input`, on every Responses
/// provider. Top-level `instructions` is never sent, so the prompt is part of
/// the prefix the provider caches. Checked 2026-11-19:
/// - OpenAI (developers.openai.com, latest model and keep the prefix
///   unchanged): models starting with GPT-6.2 append top-level
///   `instructions` after `input` and bill them at the uncached input rate;
///   reusable instructions belong in a `developer` message as the first item
///   in `input`. Input messages take the roles user, assistant, system and
///   developer, with `input_text` content parts (Responses reference).
/// - Meta (dev.meta.ai, Responses API): input messages take the roles
///   developer, system, user and assistant; `developer` is recommended for
///   behavior instructions, and `system` content applies at the same level.
/// - xAI (docs.x.ai, Responses reference and prompt caching): its examples
///   put the system prompt first with the `system` role and never mention
///   `developer`, so xAI keeps `system`.
fn system_message(system: &str, is_xai: bool) -> Value {
    let role = if is_xai { "system" } else { "developer" };
    json!({
        "role": role,
        "content": [{ "type": "input_text", "text": system }],
    })
}

fn tools(request: &ChatRequest, is_xai: bool) -> Vec<Value> {
    let mut tools = Vec::new();
    if request.web_search {
        if is_xai {
            // Checked 2026-07-09 against docs.x.ai Web Search and X Search
            // docs: both tools are available through the Responses surface.
            tools.push(json!({ "type": "web_search" }));
            tools.push(json!({ "type": "x_search" }));
        } else {
            // Checked 2026-07-04 against OpenAI web search docs and
            // 2026-07-09 against Meta Model API search-grounding docs.
            tools.push(json!({ "type": "web_search" }));
        }
    }
    if request.research {
        tools.push(research_tool(is_xai));
    }
    if request.image_generation {
        // Checked 2026-12-26 against developers.openai.com and docs.grok.com:
        // both OpenAI and xAI Responses expose the `image_generation` tool.
        tools.push(json!({ "type": "image_generation" }));
    }
    tools
}

/// The built-in research function in the Responses tool shape (see the
/// module notes). Built from fixed constants, so it is byte-identical on
/// every request and stays in the cached prefix. Meta documents the same
/// flat shape with `strict`; xAI documents it without `strict`, so xAI
/// gets none (checked 2026-12-12 against dev.meta.ai tool calling and
/// docs.grok.com function calling, where docs.x.ai now redirects).
fn research_tool(is_xai: bool) -> Value {
    let mut tool = json!({
        "type": "function",
        "name": research::TOOL_NAME,
        "description": research::TOOL_DESCRIPTION,
        "parameters": research::parameters_schema(),
    });
    if !is_xai {
        tool["strict"] = json!(true);
    }
    tool
}

fn function_call_output(result: &ResearchResult) -> Value {
    json!({
        "type": "function_call_output",
        "call_id": result.call_id,
        "output": result.output,
    })
}

/// Every `function_call` item of a reply, in order. tellm declares only the
/// research function, but a call of another name, or one whose arguments
/// don't parse, is still returned (without a brief) so that it gets an
/// answer. A call without a `call_id` can't be answered and fails the reply.
fn research_calls(output: &[Value]) -> Result<Vec<ResearchCall>, ProviderError> {
    output
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call"))
        .map(|item| {
            let call_id = item
                .get("call_id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .ok_or_else(|| ProviderError::Api {
                    status: 200,
                    message: "the reply has a function call without a call_id".to_string(),
                })?;
            let brief = (item.get("name").and_then(Value::as_str) == Some(research::TOOL_NAME))
                .then(|| item.get("arguments").and_then(Value::as_str))
                .flatten()
                .and_then(|arguments| serde_json::from_str::<Value>(arguments).ok())
                .and_then(|arguments| research::brief_from_arguments(&arguments));
            Ok(ResearchCall {
                call_id: call_id.to_string(),
                brief,
            })
        })
        .collect()
}

/// The sources cited by the `url_citation` annotations on the
/// `output_text` of a reply's `message` items, in order of first citation
/// and without repeats. Takes a reply's `turn_items` or `output`; other
/// items are skipped.
pub fn cited_sources(items: &[Value]) -> Vec<CitedSource> {
    research::sources_from_annotations(
        items
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
            .flat_map(|item| {
                item.get("content")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
            })
            .filter(|content| content.get("type").and_then(Value::as_str) == Some("output_text"))
            .flat_map(|content| {
                content
                    .get("annotations")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
            }),
    )
}

/// Rewrites research exchanges as plain assistant text, for a request whose
/// tool list doesn't declare the function (web search turned off, or the
/// model's research model removed from the config). Each `function_call` becomes an
/// assistant message holding its brief and the findings it got, and the
/// matching `function_call_output` is dropped, so the model keeps the facts
/// without replaying a call to a function it no longer has. Everything
/// else, reasoning items included, stays as it was.
pub fn research_as_text(turn_items: Vec<Arc<Value>>) -> Vec<Arc<Value>> {
    let outputs: HashMap<String, String> = turn_items
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call_output"))
        .filter_map(|item| {
            let call_id = item.get("call_id")?.as_str()?.to_string();
            let output = item
                .get("output")
                .and_then(Value::as_str)
                .unwrap_or_default();
            Some((call_id, output.to_string()))
        })
        .collect();
    turn_items
        .into_iter()
        .filter_map(|item| match item.get("type").and_then(Value::as_str) {
            Some("function_call") => {
                let call_id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let arguments = item
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let brief = serde_json::from_str::<Value>(arguments)
                    .ok()
                    .and_then(|value| research::brief_from_arguments(&value))
                    .unwrap_or_else(|| arguments.to_string());
                let findings = outputs.get(call_id).map(String::as_str).unwrap_or("");
                Some(Arc::new(json!({
                    "role": "assistant",
                    "content": research::exchange_as_text(&brief, findings),
                })))
            }
            Some("function_call_output") => None,
            _ => Some(item),
        })
        .collect()
}

fn user_message(parts: &[ContentPart], is_xai: bool) -> Value {
    let content = content_parts_to_responses(parts, is_xai);
    with_field(json!({ "role": "user" }), "content", content)
}

fn content_parts_to_responses(parts: &[ContentPart], is_xai: bool) -> Vec<Value> {
    parts
        .iter()
        .map(|part| match part {
            ContentPart::Text { text } => json!({
                "type": "input_text",
                "text": text,
            }),
            ContentPart::Image { media_type, base64 } => with_field(
                json!({ "type": "input_image" }),
                "image_url",
                data_url(media_type, base64),
            ),
            ContentPart::Document {
                media_type, base64, ..
            } if media_type.starts_with("audio/") => with_field(
                json!({ "type": "input_audio" }),
                "audio_url",
                data_url(media_type, base64),
            ),
            ContentPart::Document {
                media_type, base64, ..
            } if media_type.starts_with("video/") => with_field(
                json!({ "type": "input_video" }),
                "video_url",
                data_url(media_type, base64),
            ),
            ContentPart::Document {
                media_type,
                base64,
                name,
            } => {
                let mut file = json!({
                    "type": "input_file",
                    "filename": name.as_deref().unwrap_or("document"),
                });
                if is_xai {
                    // Checked 2026-12-22 against xAI's OpenAPI schema
                    // (docs.x.ai/openapi.json, ModelInputContentItem):
                    // `file_data` is plain base64, and the type goes in
                    // `mime_type`.
                    file["mime_type"] = json!(media_type);
                    file["file_data"] = json!(base64);
                } else {
                    file["file_data"] = data_url(media_type, base64).into();
                }
                file
            }
        })
        .collect()
}

/// Maps our five thinking levels onto `reasoning.effort`. Low, medium and
/// high mean the same everywhere; the two ends are the model's config.
///
/// `Off` sends the model's `off_effort` and omits the field when that is
/// unset, so every family then reasons at its own default. What the lowest
/// tier is differs per model: some OpenAI models accept "none", while Grok
/// and Muse models cannot disable reasoning, and Muse Wonder's default is
/// "max" with "minimal" as its shortest pass (checked 2026-11-17 against
/// dev.meta.ai reasoning and Muse Wonder docs).
///
/// The tier above `high` is the part that differs per model, so it is the
/// model's `max_effort` config rather than a list of model names here, and
/// [`DEFAULT_MAX_EFFORT`] when that is unset. Checked 2026-11-16:
/// - OpenAI (developers.openai.com model pages): GPT-5.6, GPT-6 and GPT-6.1
///   list "max" above "xhigh"; older families stop at "xhigh".
/// - Meta (dev.meta.ai choose-a-model, Responses docs): "max" only on
///   muse-wonder-1.0, muse-spark-1.3 and muse-ember-1.0; "xhigh" elsewhere.
/// - xAI (docs.x.ai reasoning docs): Grok 4.6/4.7 stop at "xhigh", and Grok
///   4.5 treats "xhigh" as "high". No Grok model lists "max".
fn responses_effort<'a>(
    thinking: ThinkingLevel,
    off_effort: Option<&'a str>,
    max_effort: Option<&'a str>,
) -> Option<&'a str> {
    thinking.effort(off_effort, max_effort, DEFAULT_MAX_EFFORT)
}

fn extract_text(output: &[Value]) -> String {
    output
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
        .filter_map(|item| item.get("content").and_then(Value::as_array))
        .flat_map(|content| content.iter())
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("output_text"))
        .filter_map(|block| block.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("")
}

fn extract_refusal(output: &[Value]) -> Option<String> {
    output
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
        .filter_map(|item| item.get("content").and_then(Value::as_array))
        .flat_map(|content| content.iter())
        .find(|block| block.get("type").and_then(Value::as_str) == Some("refusal"))
        .and_then(|block| block.get("refusal").and_then(Value::as_str))
        .map(str::to_string)
}

fn extract_images(output: &[Value]) -> Vec<GeneratedImage> {
    output
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("image_generation_call"))
        .filter_map(|item| {
            let base64 = item.get("result").and_then(Value::as_str)?;
            Some(GeneratedImage {
                media_type: generated_image_media_type(item, base64).to_string(),
                base64: base64.to_string(),
            })
        })
        .collect()
}

/// Identifies the image format of an `image_generation_call` payload (checked
/// 2026-12-26 against developers.openai.com and docs.grok.com: `result` is raw
/// base64 without a data-URL prefix; OpenAI defaults to PNG and supports
/// JPEG/WebP, while xAI returns JPEG/PNG).
fn generated_image_media_type(item: &Value, base64: &str) -> &'static str {
    if let Some(format) = item.get("output_format").and_then(Value::as_str) {
        match format.to_ascii_lowercase().as_str() {
            "jpeg" | "jpg" => return "image/jpeg",
            "png" => return "image/png",
            "webp" => return "image/webp",
            _ => {}
        }
    }
    let trimmed = base64.trim_start();
    if trimmed.starts_with("/9j/") {
        "image/jpeg"
    } else if trimmed.starts_with("UklGR") {
        "image/webp"
    } else {
        "image/png"
    }
}

/// OpenAI's error code for input that exceeds the model's context window,
/// read from `error.code`. Checked 2026-11-19 against developers.openai.com:
/// the Responses reference says such a request "will fail with a 400 error"
/// without naming a code, and OpenAI's error tables define this one as
/// "Input exceeds the model's context window" (Agents API errors and
/// recovery). With another status it is not that answer: a server error may
/// come after the model has run.
pub const CONTEXT_LENGTH_EXCEEDED: &str = "context_length_exceeded";

/// What Meta's message says when the input and the output it leaves room for
/// don't fit the model's context window. Its HTTP 400 has no code for that
/// (checked 2026-12-26 against dev.meta.ai/docs/error-handling).
pub const META_CONTEXT_LENGTH: &str = "the model's context length is only";

/// Whose documented errors a failed request is read with. xAI documents none
/// for the context window (docs.x.ai debugging errors and Responses
/// reference, checked 2026-11-19).
#[derive(Clone, Copy)]
enum Errors {
    OpenAi,
    Meta,
    Undocumented,
}

/// Turns an error response into a [`ProviderError`], telling a request over
/// the context window apart from other API errors where the provider
/// documents how it says so.
fn api_error(status: u16, body: &Value, errors: Errors) -> ProviderError {
    let message = api_error_message(body);
    let over_window = match errors {
        Errors::OpenAi => {
            let code = body.pointer("/error/code").and_then(Value::as_str);
            status == 400 && code == Some(CONTEXT_LENGTH_EXCEEDED)
        }
        Errors::Meta => status == 400 && message.to_ascii_lowercase().contains(META_CONTEXT_LENGTH),
        Errors::Undocumented => false,
    };
    if over_window {
        ProviderError::ContextWindowExceeded { status, message }
    } else {
        ProviderError::Api { status, message }
    }
}

fn api_error_message(value: &Value) -> String {
    value
        .pointer("/error/message")
        .or_else(|| value.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("unknown OpenAI Responses API error")
        .to_string()
}

/// The code OpenAI returns when a request would go over the user's ChatGPT
/// plan limits (see the module notes).
pub const PLAN_USAGE_LIMIT_CODE: &str = "subscription_sharing_usage_limit_exceeded";

/// Reads a ChatGPT plan reply's server-sent events. Events are split at
/// blank lines and each one's `data:` lines joined; the event name is also
/// the payload's `type`, so `event:` lines are not needed.
#[derive(Default)]
struct PlanStream {
    buffer: Vec<u8>,
    /// How much of `buffer` is known to hold no event end, so a long event
    /// arriving in many chunks isn't searched from its start each time.
    searched: usize,
    /// Items from `response.output_item.done`, in case the finished
    /// response comes without its `output`.
    items: Vec<Value>,
}

impl PlanStream {
    /// Takes the next bytes of the stream. Returns the reply once an event
    /// finishes it, or the error that ended it.
    fn push(&mut self, bytes: &[u8]) -> Option<Result<Value, ProviderError>> {
        self.buffer.extend_from_slice(bytes);
        // A separator can straddle two chunks: search again from just before
        // the end of what was searched.
        while let Some((end, separator)) = event_end(&self.buffer, self.searched.saturating_sub(3))
        {
            let event: Vec<u8> = self.buffer.drain(..end + separator).take(end).collect();
            self.searched = 0;
            if let Some(outcome) = self.event(&event) {
                return Some(outcome);
            }
        }
        self.searched = self.buffer.len();
        None
    }

    /// The stream closed: a last event without its blank line still counts,
    /// and a stream that never finished the reply is an error.
    fn finish(mut self) -> Result<Value, ProviderError> {
        let rest = std::mem::take(&mut self.buffer);
        if let Some(outcome) = self.event(&rest) {
            return outcome;
        }
        Err(ProviderError::Api {
            status: 200,
            message: "the ChatGPT reply stream ended before the reply finished".to_string(),
        })
    }

    fn event(&mut self, event: &[u8]) -> Option<Result<Value, ProviderError>> {
        let text = String::from_utf8_lossy(event);
        let data = text
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(|data| data.strip_prefix(' ').unwrap_or(data))
            .collect::<Vec<_>>()
            .join("\n");
        if data.is_empty() || data == "[DONE]" {
            return None;
        }
        let Ok(payload) = serde_json::from_str::<Value>(&data) else {
            return Some(Err(ProviderError::Api {
                status: 200,
                message: "the ChatGPT reply stream sent an event that is not JSON".to_string(),
            }));
        };
        match payload.get("type").and_then(Value::as_str) {
            Some("response.output_item.done") => {
                if let Some(item) = payload.get("item") {
                    self.items.push(item.clone());
                }
                None
            }
            Some("response.completed" | "response.incomplete") => {
                let mut response = payload.get("response").cloned().unwrap_or(Value::Null);
                if !response.is_object() {
                    return Some(Err(ProviderError::Api {
                        status: 200,
                        message: "the ChatGPT reply finished without a response".to_string(),
                    }));
                }
                let has_output = response
                    .get("output")
                    .and_then(Value::as_array)
                    .is_some_and(|output| !output.is_empty());
                if !has_output {
                    response["output"] = Value::Array(std::mem::take(&mut self.items));
                }
                Some(Ok(response))
            }
            Some("response.failed") => {
                let response = payload.get("response").unwrap_or(&Value::Null);
                let error = response.get("error").unwrap_or(&Value::Null);
                let usage = responses_usage(response, &self.items, true);
                let answered = usage.map(Some).into_iter().collect();
                Some(Err(plan_error(200, error).after_answers(answered)))
            }
            Some("error") => Some(Err(plan_error(200, &payload))),
            _ => None,
        }
    }
}

/// Where the first event in `buffer` ends, searching from `from`: its length
/// and the length of the blank line after it, for either line ending.
fn event_end(buffer: &[u8], from: usize) -> Option<(usize, usize)> {
    (from..buffer.len()).find_map(|at| {
        let rest = &buffer[at..];
        if rest.starts_with(b"\r\n\r\n") {
            Some((at, 4))
        } else if rest.starts_with(b"\n\n") || rest.starts_with(b"\r\r") {
            Some((at, 2))
        } else {
            None
        }
    })
}

/// A ChatGPT plan error from an HTTP error body. Admission can answer with
/// `{"detail": "..."}` before the Responses layer runs; the docs call that
/// text diagnostic, not a code.
fn plan_http_error(status: u16, body: &Value) -> ProviderError {
    match body.get("error") {
        Some(error) if error.is_object() => plan_error(status, error),
        _ => ProviderError::Api {
            status,
            message: body
                .get("detail")
                .and_then(Value::as_str)
                .map_or_else(|| api_error_message(body), str::to_string),
        },
    }
}

/// A ChatGPT plan error object (`code`, `message`, `param`). The message
/// keeps the code and parameter, which say what to remove from a refused
/// request.
fn plan_error(status: u16, error: &Value) -> ProviderError {
    let code = error.get("code").and_then(Value::as_str);
    let param = error.get("param").and_then(Value::as_str);
    let text = error
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("the ChatGPT plan request failed");
    let message = match (code, param) {
        (Some(code), Some(param)) => format!("{text} ({code}, param {param})"),
        (Some(code), None) => format!("{text} ({code})"),
        (None, _) => text.to_string(),
    };
    match code {
        Some(PLAN_USAGE_LIMIT_CODE) => ProviderError::UsageLimit { status, message },
        // 200 stands for an error that came in the stream.
        Some(CONTEXT_LENGTH_EXCEEDED) if matches!(status, 200 | 400) => {
            ProviderError::ContextWindowExceeded { status, message }
        }
        _ => ProviderError::Api { status, message },
    }
}

fn data_url(media_type: &str, base64: &str) -> String {
    format!("data:{media_type};base64,{base64}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan_stream_events(text: &str, chunk: usize) -> Option<Result<Value, ProviderError>> {
        let mut stream = PlanStream::default();
        for piece in text.as_bytes().chunks(chunk) {
            if let Some(outcome) = stream.push(piece) {
                return Some(outcome);
            }
        }
        Some(stream.finish())
    }

    #[test]
    fn plan_stream_reads_events_split_anywhere_and_either_line_ending() {
        let completed = r#"{"type":"response.completed","response":{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"Ünïcode ✓"}]}]}}"#;
        for separator in ["\n", "\r\n"] {
            let text = [
                ": keep-alive".to_string(),
                String::new(),
                r#"event: response.created"#.to_string(),
                r#"data: {"type":"response.created"}"#.to_string(),
                String::new(),
                "event: response.completed".to_string(),
                format!("data: {completed}"),
                String::new(),
                String::new(),
            ]
            .join(separator);
            for chunk in [1, 2, 3, 7, 64, text.len()] {
                let response = plan_stream_events(&text, chunk)
                    .unwrap()
                    .unwrap_or_else(|error| panic!("chunk {chunk}: {error}"));
                assert_eq!(
                    extract_text(response["output"].as_array().unwrap()),
                    "Ünïcode ✓",
                    "chunk {chunk}"
                );
            }
        }
    }

    #[test]
    fn plan_stream_takes_a_last_event_without_its_blank_line() {
        let text =
            r#"data: {"type":"response.completed","response":{"status":"completed","output":[]}}"#;
        assert!(plan_stream_events(text, 5).unwrap().is_ok());
    }

    #[test]
    fn plan_errors_sort_usage_limits_and_context_overflow() {
        let limit = plan_error(
            200,
            &json!({ "code": PLAN_USAGE_LIMIT_CODE, "message": "m" }),
        );
        assert!(matches!(
            limit,
            ProviderError::UsageLimit { status: 200, .. }
        ));
        let too_long = json!({ "code": CONTEXT_LENGTH_EXCEEDED, "message": "m" });
        for status in [200, 400] {
            assert!(matches!(
                plan_error(status, &too_long),
                ProviderError::ContextWindowExceeded { .. }
            ));
        }
        assert!(matches!(
            plan_error(500, &too_long),
            ProviderError::Api { status: 500, .. }
        ));
        let other = plan_error(500, &json!({ "message": "boom" }));
        assert_eq!(other.to_string(), "api error 500: boom");
    }

    #[test]
    fn off_sends_the_configured_tier_or_omits_the_field() {
        assert_eq!(responses_effort(ThinkingLevel::Off, None, None), None);
        assert_eq!(
            responses_effort(ThinkingLevel::Off, None, Some("max")),
            None,
            "the configured max tier must not leak into off"
        );
        assert_eq!(
            responses_effort(ThinkingLevel::Off, Some("minimal"), Some("max")),
            Some("minimal")
        );
    }

    #[test]
    fn effort_low_medium_high_ignore_the_configured_ends() {
        for (off_effort, max_effort) in [(None, None), (Some("none"), Some("max"))] {
            assert_eq!(
                responses_effort(ThinkingLevel::Low, off_effort, max_effort),
                Some("low")
            );
            assert_eq!(
                responses_effort(ThinkingLevel::Medium, off_effort, max_effort),
                Some("medium")
            );
            assert_eq!(
                responses_effort(ThinkingLevel::High, off_effort, max_effort),
                Some("high")
            );
        }
    }

    #[test]
    fn usage_splits_cache_reads_and_writes_out_of_input() {
        let body = json!({
            "usage": {
                "input_tokens": 12000,
                "input_tokens_details": { "cached_tokens": 4000, "cache_write_tokens": 7000 },
                "output_tokens": 900,
                "output_tokens_details": { "reasoning_tokens": 600 },
                "total_tokens": 12900
            }
        });
        let output = [
            json!({ "type": "web_search_call", "id": "ws_1" }),
            json!({ "type": "web_search_call", "id": "ws_2" }),
            json!({ "type": "message", "content": [] }),
        ];
        let usage = usage_from_response(&body, &output).unwrap();
        assert_eq!(usage.input_tokens, 1000);
        assert_eq!(usage.cached_input_tokens, 4000);
        assert_eq!(usage.cache_write_tokens, 7000);
        assert_eq!(usage.output_tokens, 900);
        assert_eq!(usage.reasoning_tokens, 600);
        assert_eq!(usage.web_searches, 2);
        assert_eq!(usage.reported_cost_usd, None);
    }

    #[test]
    fn web_activity_and_billable_searches_can_differ() {
        let output = [
            json!({"type": "web_search_call", "action": {"type": "search"}}),
            json!({"type": "web_search_call", "action": {"type": "open_page"}}),
            json!({"type": "web_search_call", "action": {"type": "find_in_page"}}),
        ];
        let mut body = json!({"usage": {"input_tokens": 157600, "output_tokens": 4700}});
        let usage = usage_from_response(&body, &output).unwrap();
        assert_eq!((usage.web_searches, usage.other_web_actions), (1, 2));
        body["tool_usage"] = json!({"web_search": {"num_requests": 0}});
        let free = usage_from_response(&body, &output).unwrap();
        assert_eq!((free.web_searches, free.other_web_actions), (0, 3));
        assert!(free.used_web());
        let other = responses_usage(&body, &output, false).unwrap();
        assert_eq!((other.web_searches, other.other_web_actions), (3, 0));
        assert_eq!(usage_from_response(&json!({"usage": null}), &output), None);
    }

    #[test]
    fn usage_reads_the_xai_billed_cost_and_tolerates_missing_details() {
        let body = json!({
            "usage": { "input_tokens": 199, "output_tokens": 1, "cost_in_usd_ticks": 158500 }
        });
        let usage = usage_from_response(&body, &[]).unwrap();
        assert_eq!(usage.input_tokens, 199);
        assert_eq!(usage.cached_input_tokens, 0);
        assert_eq!(usage.output_tokens, 1);
        assert_eq!(usage.reported_cost_usd, Some(0.000_015_85));

        assert_eq!(usage_from_response(&json!({}), &[]), None);
    }

    #[test]
    fn max_sends_the_configured_tier_or_the_safe_default() {
        // No model names are consulted: an unset value sends the default tier.
        assert_eq!(
            responses_effort(ThinkingLevel::Max, None, None),
            Some("xhigh")
        );
        assert_eq!(DEFAULT_MAX_EFFORT, "xhigh");
        assert_eq!(
            responses_effort(ThinkingLevel::Max, Some("low"), Some("max")),
            Some("max")
        );
        assert_eq!(
            responses_effort(ThinkingLevel::Max, None, Some("high")),
            Some("high")
        );
    }
}
