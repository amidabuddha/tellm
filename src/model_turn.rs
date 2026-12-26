use std::borrow::Cow;
use std::collections::BTreeSet;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use tellm_anthropic::Anthropic;
use tellm_compat::Compat;
use tellm_config::{Config, ModelAuth, ModelConfig, WireFormat, secrets};
use tellm_core::{
    ChatRequest, ChatResponse, ContentPart, GeneratedImage, Provider, ProviderError, Usage,
};
use tellm_gemini::Gemini;
use tellm_openai::Responses;
use tellm_openai::chatgpt::USAGE_SETTINGS_URL;
use tellm_telegram::{IncomingMessage, OtherContent, PhotoSize, Target, Telegram, TelegramError};
use tokio::task::spawn_blocking;

use crate::attachments;
use crate::cost;
use crate::memory::ConversationMemory;
use crate::ollama;
use crate::research::ResearchModel;
use crate::rooms::{ChatMode, FailedTurnRollback, HistoryReset, LARGE_HISTORY_BYTES, RoomState};
use crate::summary;
use crate::window::{Loss, Window, text_tokens, words};

const MAX_ATTACHMENT_BYTES: usize = 20 * 1024 * 1024;

pub(crate) struct PreparedChatRequest {
    pub(crate) model_config: ModelConfig,
    pub(crate) request: ChatRequest,
    /// The chat's size in tokens: that of its history as last measured, or
    /// about that of a summary's notes when they are all there is of it.
    pub(crate) chat_tokens: Option<u64>,
    /// History beyond the measurement. Only used to interpret a refusal.
    unmeasured_bytes: usize,
    /// How many words the role and the memory block have.
    pub(crate) prompt_words: u64,
    pub(crate) history_bytes: usize,
    pub(crate) rollback: Option<FailedTurnRollback>,
    pub(crate) generation: u64,
    pub(crate) reset_notice: Option<String>,
    /// The memory block this request's conversation uses; the room keeps it
    /// once the turn commits.
    pub(crate) memory: Option<String>,
    pub(crate) memory_notice: Option<String>,
    /// The model that searches for this one, when its config names one; the
    /// request then offers the research function instead of web search.
    pub(crate) researcher: Option<ResearchModel>,
}

/// How much the chat before a message may have to do with it when the provider
/// turns that message down.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChatShare {
    /// Nothing: no chat goes along, or the message is too large without it.
    None,
    Small,
    /// Enough to suspect it when the provider doesn't say why.
    Large,
}

impl PreparedChatRequest {
    /// The chat's share of the model's `window`. Where that isn't known, twice
    /// the size at which tellm offers a summary takes its place. Half of it is
    /// large. So is an eighth when the message's text may take the rest, or
    /// when it has a file, since how many tokens a file takes isn't known.
    /// Providers also limit the size and number of files, so with a new one
    /// those in the chat may be too much as well.
    pub(crate) fn chat_share(&self, window: Option<Window>) -> ChatShare {
        let message = &self.request.input;
        let alone = window.is_some_and(|it| it.is_too_small_for(self.prompt_words, message));
        let only_notes = self.request.history.is_empty();
        if alone || only_notes && self.chat_tokens.is_none() {
            return ChatShare::None;
        }
        let chat = match self.chat_tokens {
            Some(size) => size.saturating_add(self.unmeasured_bytes as u64 / 3),
            None => self.history_bytes as u64 / 3,
        };
        // So few notes don't explain why a provider turns a message down. With
        // a server that cuts it is tellm that does, and it has counted them.
        let small = match only_notes && !window.is_some_and(Window::cuts) {
            true => ChatShare::None,
            false => ChatShare::Small,
        };
        let unknown = 2 * self.model_config.summary_token_threshold();
        let window = window.map_or(unknown, Window::tokens);
        let mut has_file = false;
        let mut text = 0;
        for part in message {
            match part {
                ContentPart::Text { text: more } => text += text_tokens(more),
                ContentPart::Image { .. } | ContentPart::Document { .. } => has_file = true,
            }
        }
        let large = match has_file || chat.saturating_add(text) > window {
            true => window / 8,
            false => window / 2,
        };
        match chat >= large || has_file && self.history_bytes >= LARGE_HISTORY_BYTES {
            true => ChatShare::Large,
            false => small,
        }
    }
}

/// The research model a room model's config names, if any. Validation at
/// startup checks the key, so a missing one is an error, never a silent
/// fall back to the provider's own search.
pub(crate) fn research_model_for(
    config: &Config,
    model_config: &ModelConfig,
) -> Result<Option<ResearchModel>, String> {
    let Some(key) = &model_config.researcher else {
        return Ok(None);
    };
    let research_config = config
        .models
        .get(key)
        .cloned()
        .ok_or_else(|| format!("research model \"{key}\" was not found"))?;
    Ok(Some(ResearchModel {
        key: key.clone(),
        config: research_config,
    }))
}

/// `fresh_memory` is what a conversation starting now would get. It is used
/// only when this request starts one, with no history or with the turns a
/// summary kept; a running conversation keeps the memory it started with.
pub(crate) fn prepare_chat_request(
    room: &mut RoomState,
    model_config: ModelConfig,
    researcher: Option<ResearchModel>,
    input: Vec<ContentPart>,
    fresh_memory: ConversationMemory,
) -> PreparedChatRequest {
    let start = room.begin_turn(model_config.wire_format);
    let reset_notice = reset_notice(start.reset);
    let mut request = chat_request_from_room(room, &model_config, researcher.is_some(), input);
    let starts = request.history.is_empty() || room.awaits_first_turn;
    let (memory, memory_notice) = if starts {
        (fresh_memory.prompt, fresh_memory.notice)
    } else {
        (room.memory.clone(), None)
    };
    let summary = room.summary.as_deref().map(summary::prompt_block);
    let prompt_words = [&request.system, &memory].into_iter().flatten();
    let prompt_words = prompt_words.map(|text| words(text)).sum();
    request.system = system_prompt(
        request.system.as_deref(),
        memory.as_deref(),
        summary.as_deref(),
    );
    let generation = room.generation();
    let chat_tokens = match (request.history.is_empty(), &request.system) {
        (false, _) => room.measured_size(),
        (true, Some(system)) if summary.is_some() => Some(text_tokens(system)),
        (true, _) => None,
    };

    PreparedChatRequest {
        model_config,
        request,
        chat_tokens,
        unmeasured_bytes: chat_tokens.map_or(0, |_| room.unmeasured_bytes()),
        prompt_words,
        history_bytes: room.history_bytes(),
        rollback: start.rollback,
        generation,
        reset_notice,
        memory,
        memory_notice,
        researcher,
    }
}

/// A request that stands alone, as in a shared group: the room's model, role
/// and settings, but no history, memory or carried summary, and the room's
/// conversation isn't touched, so there is nothing to roll back.
pub(crate) fn prepare_standalone_request(
    room: &RoomState,
    model_config: ModelConfig,
    researcher: Option<ResearchModel>,
    input: Vec<ContentPart>,
) -> PreparedChatRequest {
    let mut request = chat_request_from_room(room, &model_config, researcher.is_some(), input);
    request.history = Vec::new();
    request.one_off = true;
    let prompt_words = request.system.as_deref().map_or(0, words);
    PreparedChatRequest {
        model_config,
        request,
        chat_tokens: None,
        unmeasured_bytes: 0,
        prompt_words,
        history_bytes: 0,
        rollback: None,
        generation: room.generation(),
        reset_notice: None,
        memory: None,
        memory_notice: None,
        researcher,
    }
}

/// The role comes first, then the memory block, then the summary the
/// conversation continues from, each after a blank line. Every part is fixed
/// for the whole conversation, so the prompt stays byte-stable.
fn system_prompt(
    role: Option<&str>,
    memory: Option<&str>,
    summary: Option<&str>,
) -> Option<String> {
    let blocks = [role, memory, summary]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    (!blocks.is_empty()).then(|| blocks.join("\n\n"))
}

/// With a research model, the room's web search setting offers the research
/// function instead of the provider's own search; never both.
fn chat_request_from_room(
    room: &RoomState,
    model_config: &ModelConfig,
    has_researcher: bool,
    input: Vec<ContentPart>,
) -> ChatRequest {
    let research = room.settings.web_search && has_researcher;
    ChatRequest {
        model: model_config.model_name.clone(),
        system: room.settings.role.clone(),
        history: match room.settings.mode {
            ChatMode::Chat => room.history.clone(),
            ChatMode::Message => Vec::new(),
        },
        input,
        thinking: room.settings.thinking.unwrap_or(model_config.thinking),
        web_search: room.settings.web_search && !research,
        image_generation: room.settings.image_generation,
        research,
        research_results: Vec::new(),
        one_off: room.settings.mode == ChatMode::Message,
        max_requests: None,
    }
}

fn reset_notice(reset: HistoryReset) -> Option<String> {
    match reset {
        HistoryReset::WireFormatChanged {
            previous: Some(previous),
            new,
        } if previous != new => Some(format!(
            "Provider wire format changed from {previous:?} to {new:?}; chat history reset."
        )),
        HistoryReset::WireFormatChanged { .. } | HistoryReset::None => None,
    }
}

/// Why a model turn failed. One that was too large for the model is told
/// apart, so the chat can ask what to do. So is a used-up usage limit, which
/// no retry fixes until the provider resets it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TurnError {
    pub(crate) message: String,
    /// The input was too large for the model, or its reply filled what the
    /// context window had left.
    pub(crate) context_window: bool,
    /// The provider turned the request down by an HTTP status that blames the
    /// request itself, instead of a reply.
    pub(crate) refused: bool,
    pub(crate) usage_limit: bool,
    /// A transport or temporary service failure can keep an existing
    /// pause waiting. It never starts one.
    pub(crate) temporary: bool,
    /// What each request the model answered before the failure reported;
    /// `None` where one reported nothing. Any of them was probably billed.
    pub(crate) answered: Vec<Option<Usage>>,
}

impl TurnError {
    /// Whether all that happened is that the provider turned the input down
    /// as too large. Nothing ran, so it cost nothing, and a smaller request
    /// may follow without asking. A reply that filled the window was billed.
    pub(crate) fn only_input_too_large(&self) -> bool {
        self.context_window && self.refused && self.answered.is_empty()
    }

    /// This error as one that came after the turn's earlier requests.
    pub(crate) fn after(mut self, mut answered: Vec<Option<Usage>>) -> Self {
        answered.append(&mut self.answered);
        self.answered = answered;
        self
    }
}

impl From<String> for TurnError {
    fn from(message: String) -> Self {
        Self {
            message,
            context_window: false,
            refused: false,
            usage_limit: false,
            temporary: false,
            answered: Vec::new(),
        }
    }
}

impl From<ProviderError> for TurnError {
    fn from(error: ProviderError) -> Self {
        let cause = error.cause();
        Self {
            context_window: matches!(cause, ProviderError::ContextWindowExceeded { .. }),
            refused: matches!(
                cause,
                ProviderError::ContextWindowExceeded {
                    status: 400..=499,
                    ..
                } | ProviderError::Api {
                    status: 400 | 413 | 422,
                    ..
                }
            ),
            usage_limit: matches!(cause, ProviderError::UsageLimit { .. }),
            temporary: match cause {
                ProviderError::Http(_)
                | ProviderError::Api {
                    status: 500..=599, ..
                } => true,
                // A failed stream can carry a service error inside HTTP 200.
                ProviderError::Api {
                    status: 200,
                    message,
                } => temporary_plan_error(message),
                _ => false,
            },
            message: error.to_string(),
            answered: match error {
                ProviderError::AfterAnswers { usages, .. } => usages,
                _ => Vec::new(),
            },
        }
    }
}

/// The error of a request that Ollama would have cut to `window`. It wasn't
/// sent, so it counts as turned down.
pub(crate) fn cut_request(model: &str, window: Window, loss: Loss) -> TurnError {
    let (what, chat) = match loss {
        Loss::Chat => ("this chat", true),
        Loss::Message => ("this message on its own", false),
    };
    let message = format!(
        "{what} is too large for the {} tokens that Ollama loaded {model} with. Ollama would \
         leave out a part of it without saying so, so nothing was sent",
        window.tokens()
    );
    TurnError {
        context_window: chat,
        refused: chat,
        ..TurnError::from(message)
    }
}

// Checked 2026-12-16 against developers.openai.com, Sign in with
// ChatGPT, Errors and recovery. An interrupted stream is local to tellm.
fn temporary_plan_error(message: &str) -> bool {
    message.contains("subscription_sharing_usage_unavailable")
        || message.contains("subscription_sharing_user_unavailable")
        || message.contains("stream ended before the reply finished")
}

/// The room's model can change after a toggle was accepted, so a capability
/// error can still surface per-message; suggest the off switch. A reply that
/// used its whole output limit on thinking gets the two settings that help:
/// less thinking, or a higher limit. A message that only a full chat leaves
/// no room gets a question instead (DESIGN.md § Full chats).
pub(crate) fn provider_error_reply(error: &TurnError) -> String {
    let message = error.message.as_str();
    if error.usage_limit {
        // Only a ChatGPT plan reports one (DESIGN.md § ChatGPT sign-in).
        // OpenAI gives no reset time, so the chat gets the time it happened
        // and the page that shows the limits.
        return format!(
            "ChatGPT plan usage limit reached at {}. OpenAI gives no reset time; \
             {USAGE_SETTINGS_URL} shows your limits. /model switches to another \
             model meanwhile.\n({message})",
            crate::console::local_clock(std::time::SystemTime::now())
        );
    }
    // Provider error texts use both spellings ("image generation" from
    // Anthropic/compat, "image_generation" from the xAI backstop) — match
    // both.
    let mut reply = format!("Provider error: {message}");
    if error.context_window {
        reply.push_str(
            "\nTip: this message alone is too large for the model; send it in smaller parts, or switch with /model to one that takes more",
        );
    } else if message.contains("tellm chatgpt login") {
        reply.push_str(
            "\nTip: run it in a terminal on the computer running tellm; the next message uses the new sign-in",
        );
    } else if message.contains("subscription_sharing_user_not_eligible") {
        reply.push_str(
            "\nTip: this ChatGPT account or plan can't be used from other apps; /model switches to a model with an API key",
        );
    } else if message.contains("subscription_sharing_invalid_user") {
        reply
            .push_str("\nTip: run tellm chatgpt login in a terminal on the computer running tellm");
    } else if temporary_plan_error(message) {
        reply.push_str("\nTip: send the message again in a minute");
    } else if message.contains("image media type") {
        reply.push_str(
            "\nTip: send the picture as a photo rather than a file; Telegram delivers photos as JPEG",
        );
    } else if let Some(tip) = refused_file_tip(message) {
        reply.push_str(tip);
    } else if message.contains("image generation") || message.contains("image_generation") {
        reply.push_str("\nTip: /imagegen off");
    } else if message.contains("web search") || message.contains("web_search") {
        reply.push_str("\nTip: /websearch off");
    } else if message.contains("max_tokens output limit") {
        // Anthropic: the only wire format that takes max_output_tokens.
        reply.push_str(
            "\nTip: /reasoning low, or raise max_output_tokens for this model in config.toml",
        );
    } else if message.contains("output limit") {
        reply.push_str("\nTip: /reasoning low, or /summary if this chat is long");
    } else if message.ends_with("operation timed out") {
        // The transport error's cause (`tellm_core::http_error_text`): the
        // reply took longer than the client waits for one.
        reply.push_str("\nTip: a lower /reasoning level answers sooner");
    }
    reply
}

/// The way around a file the model's provider can't read, told by the text
/// of `tellm_core::check_file_types`. Which models read what is in DESIGN.md
/// § File upload.
fn refused_file_tip(message: &str) -> Option<&'static str> {
    let (endpoint, refused) = message.split_once(" does not support ")?;
    let (media_type, _) = refused.split_once(" files (")?;
    let on_gemini = endpoint.ends_with("Gemini Interactions");
    let on_openai = endpoint.ends_with("OpenAI Responses") || endpoint.ends_with("a ChatGPT plan");
    Some(match media_type.split('/').next() {
        Some("audio") if on_gemini => "\nTip: save it as MP3 and send that",
        Some("audio") => "\nTip: Gemini models take voice notes and audio files; /model switches",
        Some("video") if on_gemini => "\nTip: save it as MP4 and send that",
        Some("video") => "\nTip: Gemini models take videos; /model switches",
        _ if endpoint.ends_with("chat completions compat") => {
            "\nTip: this model reads only text files and pictures; send a screenshot as a photo, or switch with /model to a Claude, OpenAI or Gemini model"
        }
        _ if on_gemini || on_openai => "\nTip: send it as a PDF or as text",
        _ => {
            "\nTip: send it as a PDF or as text. OpenAI and Gemini models also read Word, Excel and PowerPoint files; /model switches"
        }
    })
}

/// Error text for a provider reply that holds neither text nor an image.
pub(crate) const EMPTY_REPLY_ERROR: &str =
    "the model returned no text or image, so this turn was not saved";

/// A reply with nothing to show is a failed turn, not history. Stored, it
/// would be replayed as a question nobody saw an answer to, and a
/// reasoning-only turn can make every later request invalid: Meta answers a
/// reasoning item that sits directly before a user message with HTTP 400
/// (checked 2026-11-16 against dev.meta.ai).
pub(crate) fn require_reply_content(response: ChatResponse) -> Result<ChatResponse, TurnError> {
    if response.text.trim().is_empty() && response.images.is_empty() {
        return Err(EMPTY_REPLY_ERROR.to_string().into());
    }
    Ok(response)
}

pub(crate) async fn dispatch_provider(
    model: &ModelConfig,
    request: &ChatRequest,
    reset: tokio::sync::watch::Receiver<u64>,
) -> Result<ChatResponse, TurnError> {
    match model.wire_format {
        WireFormat::Anthropic => {
            let api_key = required_api_key(model).await?;
            Anthropic::new(api_key, model.base_url.clone())
                .with_request_guard(move || matches!(reset.has_changed(), Ok(false)))
                .with_max_effort(model.max_effort.clone())
                .with_off_effort(model.off_effort.clone())
                .with_max_tokens(model.max_output_tokens)
                .with_request_fields(model.request_json())
                .chat(request)
                .await
                .map_err(TurnError::from)
        }
        WireFormat::Responses => {
            let client = match model.auth {
                ModelAuth::ApiKey => {
                    Responses::new(required_api_key(model).await?, model.base_url.clone())
                        .with_request_fields(model.request_json())
                }
                // Validation keeps base_url and request unset: the plan has
                // one endpoint and its own fixed request schema.
                ModelAuth::ChatGpt => {
                    Responses::new(crate::chatgpt::plan_access_token().await?, None)
                        .with_chatgpt_plan()
                }
            };
            client
                .with_max_effort(model.max_effort.clone())
                .with_off_effort(model.off_effort.clone())
                .chat(request)
                .await
                .map_err(TurnError::from)
        }
        WireFormat::Compat => {
            let base_url = model
                .base_url
                .clone()
                .ok_or_else(|| TurnError::from("compat model is missing base_url".to_string()))?;
            ollama::ensure_ready(&base_url).await?;
            let requested_model = request.model.clone();
            if request
                .input
                .iter()
                .any(|part| matches!(part, ContentPart::Image { .. }))
            {
                ollama::require_vision_capability(&base_url, &requested_model).await?;
            }
            let api_key = compat_api_key(model).await?;
            // Register before the request: an aborted task can still leave
            // Ollama loading the model after the HTTP future is dropped.
            ollama::remember_model(&base_url, &requested_model);
            let mut response = Compat::new(api_key, base_url.clone())
                .with_max_effort(model.max_effort.clone())
                .with_off_effort(model.off_effort.clone())
                .with_request_fields(model.request_json())
                .chat(request)
                .await?;
            if ollama::is_local(&base_url) {
                ollama::leave_out_thinking(&mut response);
            }
            Ok(response)
        }
        WireFormat::Gemini => {
            let api_key = required_api_key(model).await?;
            Gemini::new(api_key, model.base_url.clone())
                .with_max_effort(model.max_effort.clone())
                .with_off_effort(model.off_effort.clone())
                .with_request_fields(model.request_json())
                .chat(request)
                .await
                .map_err(TurnError::from)
        }
    }
}

/// What the model gets of a Telegram message: the message it replies to,
/// if any ([`quote_of`]), then its own text, then every photo or file it
/// carries, an album's items in order. `bot_user_id` tells the bot's own
/// messages apart in the quote.
pub(crate) async fn content_parts_from_message(
    telegram: &Telegram,
    message: &IncomingMessage,
    bot_user_id: Option<i64>,
) -> Result<Vec<ContentPart>, String> {
    let mut parts = Vec::new();
    let mut text = message_text(message)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string);
    if let Some(quote) = quote_of(message, bot_user_id) {
        let mut quoted = Vec::new();
        push_attachment_parts(telegram, &quote.message, Attachments::Quoted, &mut quoted).await?;
        if text.is_none() && has_any_attachment(message) {
            text = Some(OWN_ATTACHMENTS_HEADING.to_string());
        }
        if quoted.is_empty() {
            // One text, so a chat-completions server gets a plain string.
            text = Some(match text {
                Some(own) => format!("{}\n\n{own}", quote.text),
                None => quote.text,
            });
        } else {
            parts.push(ContentPart::Text { text: quote.text });
            parts.append(&mut quoted);
        }
    }
    parts.extend(text.map(|text| ContentPart::Text { text }));

    for item in std::iter::once(message).chain(&message.album) {
        push_attachment_parts(telegram, item, Attachments::Own, &mut parts).await?;
    }

    Ok(parts)
}

/// Separates a reply's own photos or files from the quoted message's when
/// the reply has no text to do it.
const OWN_ATTACHMENTS_HEADING: &str = "My reply:";

/// The message a reply replies to, as the model gets it before the reply.
#[derive(Debug)]
struct Quote<'a> {
    /// A heading that says whose message it is, then its text or caption,
    /// each line after `> `.
    text: String,
    /// The replied-to message, whose photo or file follows the text.
    message: Cow<'a, IncomingMessage>,
}

/// What a message carries of the message it replies to, in any chat and
/// mode. `None` when it replies to nothing, or to a message with neither
/// text nor a photo or file, such as a service message.
/// Telegram sends only that one message, without the message it replied to
/// in turn (checked 2026-12-21 against core.telegram.org/bots/api#message).
/// A message of the bot's is quoted without its cost line, so the model
/// never sees its own bill.
fn quote_of(message: &IncomingMessage, bot_user_id: Option<i64>) -> Option<Quote<'_>> {
    let replied = message.replied_to()?;
    let from_bot =
        bot_user_id.is_some() && replied.from.as_ref().map(|author| author.id) == bot_user_id;
    let quoted = quotable_text(&replied)
        .map(|text| {
            if from_bot {
                cost::without_cost_line(text)
            } else {
                text
            }
        })
        .map(str::trim)
        .filter(|text| !text.is_empty());
    if quoted.is_none() && !has_attachment(&replied) {
        return None;
    }
    let mine =
        replied.sender_user_id().is_some() && replied.sender_user_id() == message.sender_user_id();
    let mut text = match &replied.from {
        _ if from_bot => "Replying to your earlier message:".to_string(),
        _ if mine => "Replying to my earlier message:".to_string(),
        Some(author) => format!("Replying to {}:", author.first_name),
        None => "Replying to this message:".to_string(),
    };
    for line in quoted.into_iter().flat_map(str::lines) {
        text.push('\n');
        text.push_str(format!("> {line}").trim_end());
    }
    Some(Quote {
        text,
        message: replied,
    })
}

/// Whose attachment is downloaded, for its error messages.
#[derive(Debug, Clone, Copy)]
enum Attachments {
    Own,
    Quoted,
}

impl Attachments {
    fn kind(self, kind: &str) -> String {
        match self {
            Attachments::Own => kind.to_string(),
            Attachments::Quoted => format!("quoted {kind}"),
        }
    }
}

/// The photo or file one Telegram message carries, as content parts. An
/// album's items each go through here, in order, after the caption.
async fn push_attachment_parts(
    telegram: &Telegram,
    message: &IncomingMessage,
    whose: Attachments,
    parts: &mut Vec<ContentPart>,
) -> Result<(), String> {
    if let Some(photo) = largest_photo(message.photo.as_deref()) {
        let kind = whose.kind("photo");
        let bytes = download_attachment(telegram, &photo.file_id, photo.file_size, &kind).await?;
        parts.push(ContentPart::Image {
            media_type: "image/jpeg".to_string(),
            base64: BASE64.encode(bytes),
        });
    }

    for (kind, file) in attachments::files(message) {
        let label = whose.kind(kind.label());
        let bytes = download_attachment(telegram, &file.file_id, file.file_size, &label).await?;
        parts.push(attachments::content_part(kind, file, bytes)?);
    }

    Ok(())
}

async fn download_attachment(
    telegram: &Telegram,
    file_id: &str,
    announced_size: Option<i64>,
    kind: &str,
) -> Result<Vec<u8>, String> {
    if let Some(size) = announced_size
        && size >= 0
    {
        validate_attachment_size(kind, size as usize)?;
    }

    let bytes = telegram
        .get_file_bytes(file_id, MAX_ATTACHMENT_BYTES)
        .await
        .map_err(|error| match error {
            TelegramError::FileTooLarge { size, .. } => attachment_too_large_error(kind, size),
            error => error.to_string(),
        })?;
    validate_attachment_size(kind, bytes.len())?;
    Ok(bytes)
}

fn validate_attachment_size(kind: &str, size: usize) -> Result<(), String> {
    if size > MAX_ATTACHMENT_BYTES {
        Err(attachment_too_large_error(kind, size))
    } else {
        Ok(())
    }
}

fn attachment_too_large_error(kind: &str, size: usize) -> String {
    format!(
        "{kind} is too large ({:.1} MiB); Telegram lets bots download at most 20 MB",
        size as f64 / (1024.0 * 1024.0),
    )
}

/// Whether the reply being delivered was stored in the room's conversation
/// history, so delivery failure messages accurately describe storage state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReplyStorage {
    Saved,
    Standalone,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DeliveryError {
    Failed(String),
    Suppressed,
}

/// Delivers a reply. `cost_line` closes the text when there is any; a reply
/// that is only images gets it as its own message after them, so it still
/// arrives last. Only its first message answers the target's message.
pub(crate) async fn send_response(
    telegram: &Telegram,
    target: Target,
    response: ChatResponse,
    cost_line: Option<String>,
    storage: ReplyStorage,
) -> Result<(), DeliveryError> {
    let has_text = !response.text.trim().is_empty();
    let mut separate_cost_line = cost_line;
    let mut target = target;
    let mut sent_any = false;
    let map_error = |error: TelegramError, sent_any: bool| {
        if error.is_retry_suppressed() {
            DeliveryError::Suppressed
        } else {
            DeliveryError::Failed(format_delivery_error(
                &error,
                sent_any || error.is_partial_delivery(),
                storage,
            ))
        }
    };
    if has_text || response.images.is_empty() {
        let text = match separate_cost_line.take() {
            Some(line) if has_text => with_cost_line(&response.text, &line),
            Some(line) => line,
            None => response.text.clone(),
        };
        telegram
            .send_message(target, &text)
            .await
            .map_err(|error| map_error(error, sent_any))?;
        sent_any = true;
        target = target.without_reply();
    }

    for image in response.images {
        let (media_type, bytes) = decode_image(image).map_err(DeliveryError::Failed)?;
        telegram
            .send_photo(target, bytes, &media_type)
            .await
            .map_err(|error| map_error(error, sent_any))?;
        sent_any = true;
        target = target.without_reply();
    }

    if let Some(line) = separate_cost_line {
        telegram
            .send_message(target, &line)
            .await
            .map_err(|error| map_error(error, sent_any))?;
    }

    Ok(())
}

fn format_delivery_error(error: &TelegramError, partial: bool, storage: ReplyStorage) -> String {
    let uncertain = error.is_uncertain_delivery();
    match (uncertain, partial, storage) {
        (true, false, ReplyStorage::Saved) => format!(
            "Telegram delivery was uncertain ({error}); the reply was saved to this chat's \
             history and may still have arrived."
        ),
        (true, true, ReplyStorage::Saved) => format!(
            "Telegram delivery was uncertain after part of the reply had already been sent \
             ({error}); the full reply was saved to this chat's history and the rest may still \
             have arrived."
        ),
        (false, false, ReplyStorage::Saved) => format!(
            "couldn't deliver the reply to Telegram ({error}); the reply was saved to this \
             chat's history."
        ),
        (false, true, ReplyStorage::Saved) => format!(
            "couldn't deliver the rest of the reply after part of it had already been sent \
             ({error}); the full reply was saved to this chat's history."
        ),
        (true, false, ReplyStorage::Standalone) => format!(
            "Telegram delivery was uncertain ({error}); this shared-group reply is not saved to \
             chat history, and it may still have arrived."
        ),
        (true, true, ReplyStorage::Standalone) => format!(
            "Telegram delivery was uncertain after part of the reply had already been sent \
             ({error}); this shared-group reply is not saved to chat history, and the rest may \
             still have arrived."
        ),
        (false, false, ReplyStorage::Standalone) => format!(
            "couldn't deliver the reply to Telegram ({error}); this shared-group reply is not \
             saved to chat history."
        ),
        (false, true, ReplyStorage::Standalone) => format!(
            "couldn't deliver the rest of the reply after part of it had already been sent \
             ({error}); this shared-group reply is not saved to chat history."
        ),
    }
}

/// The reply text with its cost line below a blank line. Only the delivered
/// copy carries it: the stored turn keeps the model's own content, so the
/// model never sees its own bill.
pub(crate) fn with_cost_line(text: &str, line: &str) -> String {
    format!("{}\n\n{line}", text.trim_end())
}

pub(crate) fn message_text(message: &IncomingMessage) -> Option<&str> {
    message.text.as_deref().or(message.caption.as_deref())
}

/// What tellm calls a message when it speaks about it: its file's name, or
/// how its text begins.
pub(crate) fn message_name(message: &IncomingMessage) -> String {
    const LONGEST: usize = 40;
    let one_line = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut files = std::iter::once(message)
        .chain(&message.album)
        .flat_map(attachments::files);
    if let Some(name) = files.find_map(|(_, file)| file.file_name.as_deref()) {
        return one_line(name);
    }
    let text = one_line(message_text(message).unwrap_or_default());
    match text.char_indices().nth(LONGEST) {
        _ if text.is_empty() => "without text".to_string(),
        Some((end, _)) => format!("“{}…”", text[..end].trim_end()),
        None => format!("“{text}”"),
    }
}

/// The text a reply quotes of a message: its text or caption, or the text
/// of a rich message, which is how the bot's replies arrive.
pub(crate) fn quotable_text(message: &IncomingMessage) -> Option<&str> {
    message_text(message).or(message.rich_message.as_ref().map(|rich| rich.text.as_str()))
}

/// Whether a message carries anything of its own to answer. A service
/// message does not.
pub(crate) fn message_has_input(message: &IncomingMessage) -> bool {
    message_text(message).is_some_and(|text| !text.trim().is_empty())
        || has_any_attachment(message)
        || message.other.is_some()
}

/// What to tell the chat when a message or the one it replies to holds
/// something no model can get, such as a poll. The words around it are not
/// sent without it.
pub(crate) fn unreadable_notice(message: &IncomingMessage) -> Option<String> {
    if let Some(other) = message.other {
        return Some(format!(
            "I can't read this {}, so nothing was sent to the model.",
            other.name()
        ));
    }
    let replied = message.replied_to();
    let story = message.reply_to_story.map(OtherContent::Story);
    if let Some(other) = story.or(replied.as_ref().and_then(|replied| replied.other)) {
        return Some(format!(
            "I can't read the {} you replied to, so nothing was sent to the model. Ask again \
             without replying to it.",
            other.name()
        ));
    }
    // A service message has nothing to show either, but is only ever replied
    // to in its own chat.
    let hidden = message.external_reply.is_some() && !message_has_input(replied.as_deref()?);
    hidden.then(|| {
        "Telegram doesn't show me the message you replied to, so nothing was sent to the model. \
         Forward it here instead."
            .to_string()
    })
}

/// Whether the message, or any item of its album, carries a photo or file.
pub(crate) fn has_any_attachment(message: &IncomingMessage) -> bool {
    std::iter::once(message)
        .chain(&message.album)
        .any(has_attachment)
}

pub(crate) fn has_photo(message: &IncomingMessage) -> bool {
    message
        .photo
        .as_ref()
        .is_some_and(|photos| !photos.is_empty())
}

fn has_attachment(message: &IncomingMessage) -> bool {
    has_photo(message) || attachments::files(message).next().is_some()
}

fn largest_photo(photos: Option<&[PhotoSize]>) -> Option<&PhotoSize> {
    // Widen to i128 before multiplying: `width * height` in i64 can overflow
    // for extreme dimensions and panic in debug builds. Any product of two
    // i64 values fits in i128, so this is exact for all inputs.
    photos?
        .iter()
        .max_by_key(|photo| photo.width as i128 * photo.height as i128)
}

fn decode_image(image: GeneratedImage) -> Result<(String, Vec<u8>), String> {
    let bytes = BASE64
        .decode(image.base64)
        .map_err(|error| format!("generated image was not valid base64: {error}"))?;
    Ok((image.media_type, bytes))
}

pub(crate) fn warm_configured_provider_secrets(config: &Config) {
    let secret_names = configured_provider_secret_names(config);
    if secret_names.is_empty() {
        return;
    }

    log::info!(
        target: "tellm::secrets",
        "checking configured provider secrets count={} keys=[{}]",
        secret_names.len(),
        secret_names.join(","),
    );

    for secret_name in secret_names {
        if secrets::get(&secret_name).is_none() {
            log::warn!(
                target: "tellm::secrets",
                "provider secret unavailable key={secret_name} impact=\"dependent model calls will fail until it is stored\""
            );
        }
    }
}

/// Every secret a configured model reads: its API key, or the ChatGPT login
/// for a model on the plan.
fn configured_provider_secret_names(config: &Config) -> Vec<String> {
    config
        .models
        .values()
        .filter_map(|model| match model.auth {
            ModelAuth::ApiKey => model.api_key_secret.clone(),
            ModelAuth::ChatGpt => Some(crate::chatgpt::SECRET_NAME.to_string()),
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

async fn required_api_key(model: &ModelConfig) -> Result<String, String> {
    let secret_name = model
        .api_key_secret
        .clone()
        .ok_or_else(|| format!("model {} has no api_key_secret", model.model_name))?;
    fetch_secret(secret_name).await
}

async fn compat_api_key(model: &ModelConfig) -> Result<String, String> {
    let Some(secret_name) = model.api_key_secret.clone() else {
        return Ok(String::new());
    };
    fetch_secret(secret_name).await
}

/// OS keychain access blocks (and can prompt on macOS); keep the per-request
/// secret read off the async worker threads.
async fn fetch_secret(secret_name: String) -> Result<String, String> {
    spawn_blocking(move || {
        secrets::get(&secret_name).ok_or_else(|| missing_provider_secret_error(&secret_name))
    })
    .await
    .map_err(|error| format!("secret lookup task failed: {error}"))?
}

fn missing_provider_secret_error(secret_name: &str) -> String {
    format!(
        "missing provider secret \"{secret_name}\" — run tellm secret set {secret_name} \
         in a separate terminal, not the one running the bot; the bot uses the key from \
         the next message without a restart"
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use tellm_core::shared;

    use super::*;
    use crate::rooms::RoomSettings;

    #[test]
    fn a_large_unmeasured_search_turn_counts_toward_a_later_text_refusal() {
        for wire in [WireFormat::Anthropic, WireFormat::Responses] {
            let mut room = RoomState::new(RoomSettings::default());
            let measured = Usage {
                input_tokens: 100,
                ..Default::default()
            };
            room.append_turn(wire, vec![serde_json::json!("Hi")]);
            room.record_context(wire, Some(&measured));
            let file = serde_json::Value::String("x".repeat(13 * 1024 * 1024));
            room.append_turn(wire, vec![file]);
            room.record_context(
                wire,
                Some(&Usage {
                    web_searches: 1,
                    ..measured
                }),
            );
            let window = Some(Window::shared(1_000_000));
            let prepare = |room: &mut RoomState| {
                prepare_chat_request(
                    room,
                    model(wire),
                    None,
                    text("Continue"),
                    Default::default(),
                )
            };
            let next = prepare(&mut room);
            assert_eq!(next.chat_tokens, Some(100), "keep the actual measurement");
            assert_eq!(next.chat_share(window), ChatShare::Large);

            room.append_turn(wire, vec![serde_json::json!("Done")]);
            room.record_context(wire, Some(&measured));
            assert_eq!(prepare(&mut room).chat_share(window), ChatShare::Small);
        }
    }

    #[test]
    fn a_chat_is_suspected_when_it_takes_much_of_the_window_or_a_lot_comes_on_top() {
        let text = || ContentPart::Text {
            text: "Hi".to_string(),
        };
        let picture = || ContentPart::Image {
            media_type: "image/png".to_string(),
            base64: String::new(),
        };
        // About this many tokens, in few words.
        let long = |tokens: usize| ContentPart::Text {
            text: "abc".repeat(tokens),
        };
        let window = Some(Window::shared(1_000_000));
        let share = |tokens, bytes, input: Vec<ContentPart>, window| {
            let model = model(WireFormat::Compat);
            let mut room = RoomState::new(RoomSettings::default());
            room.append_turn(model.wire_format, vec![serde_json::json!({ "turn": 1 })]);
            let mut prepared =
                prepare_chat_request(&mut room, model, None, input, Default::default());
            prepared.chat_tokens = tokens;
            prepared.history_bytes = bytes;
            prepared.chat_share(window)
        };
        for (tokens, bytes, input, window, expected) in [
            (Some(499_999), 0, vec![text()], window, ChatShare::Small),
            (Some(500_000), 0, vec![text()], window, ChatShare::Large),
            // The size is a guess where the provider reports none.
            (None, 1_499_999, vec![text()], window, ChatShare::Small),
            (None, 1_500_000, vec![text()], window, ChatShare::Large),
            // Twice the 150,000 tokens at which a summary is offered.
            (Some(149_999), 0, vec![text()], None, ChatShare::Small),
            (Some(150_000), 0, vec![text()], None, ChatShare::Large),
            (
                Some(125_000),
                0,
                vec![long(874_000)],
                window,
                ChatShare::Small,
            ),
            (
                Some(125_000),
                0,
                vec![long(875_000)],
                window,
                ChatShare::Large,
            ),
            (
                Some(124_999),
                0,
                vec![long(990_000)],
                window,
                ChatShare::Small,
            ),
            (
                Some(124_999),
                0,
                vec![text(), picture()],
                window,
                ChatShare::Small,
            ),
            (
                Some(125_000),
                0,
                vec![text(), picture()],
                window,
                ChatShare::Large,
            ),
            (
                Some(10),
                LARGE_HISTORY_BYTES,
                vec![picture()],
                window,
                ChatShare::Large,
            ),
        ] {
            let case = format!("{tokens:?} {bytes} {}", input.len());
            assert_eq!(share(tokens, bytes, input, window), expected, "{case}");
        }
        let words = ContentPart::Text {
            text: "word ".repeat(9_000),
        };
        let small = Some(Window::shared(8_000));
        assert_eq!(share(Some(7_000), 0, vec![words], small), ChatShare::None);
    }

    /// A request for a message in a chat that has only a summary's notes, or
    /// not even those.
    fn first_after_a_summary(notes: Option<String>) -> PreparedChatRequest {
        let mut room = RoomState::new(RoomSettings {
            role: Some("Be brief.".to_string()),
            ..RoomSettings::default()
        });
        room.summary = notes;
        let input = vec![ContentPart::Text {
            text: "Hi".to_string(),
        }];
        let memory = ConversationMemory {
            prompt: Some("- Likes green tea.".to_string()),
            notice: None,
        };
        prepare_chat_request(&mut room, model(WireFormat::Compat), None, input, memory)
    }

    #[test]
    fn the_notes_of_a_summary_are_counted_as_the_chat() {
        let prepared = first_after_a_summary(None);
        assert_eq!((prepared.chat_tokens, prepared.prompt_words), (None, 6));

        let prepared = first_after_a_summary(Some("Three more words.".to_string()));
        let prompt = prepared.request.system.as_deref().unwrap();
        assert!(prompt.contains("Be brief.") && prompt.contains("Three more words."));
        let chat = Some(text_tokens(prompt));
        assert_eq!((prepared.chat_tokens, prepared.prompt_words), (chat, 6));
    }

    #[test]
    fn notes_explain_a_refusal_only_when_they_take_much_of_the_window() {
        for (tokens, window, expected) in [
            (3_900, Window::shared(8_000), ChatShare::None),
            (4_000, Window::shared(8_000), ChatShare::Large),
            // tellm itself held this one back, and it counted the notes.
            (3_900, Window::cutting(8_000), ChatShare::Small),
        ] {
            let mut prepared = first_after_a_summary(Some("Notes.".to_string()));
            prepared.chat_tokens = Some(tokens);
            assert_eq!(prepared.chat_share(Some(window)), expected, "{tokens}");
        }
        let nothing = first_after_a_summary(None);
        let window = Some(Window::cutting(8_000));
        assert_eq!(nothing.chat_share(window), ChatShare::None);
    }

    #[test]
    fn a_message_is_named_by_its_file_or_its_first_words() {
        let message = |fields: serde_json::Value| -> IncomingMessage {
            let mut message = serde_json::json!({
                "message_id": 1, "date": 1, "chat": { "id": 42, "type": "private" }
            });
            let fields = fields.as_object().unwrap().clone();
            message.as_object_mut().unwrap().extend(fields);
            serde_json::from_value(message).unwrap()
        };
        let long = "Write me a story about\na dog that learns to sail around the world";
        for (fields, name) in [
            (
                serde_json::json!({
                    "caption": "What is this?",
                    "document": { "file_id": "f", "file_name": "year\nreport.pdf" }
                }),
                "year report.pdf",
            ),
            (serde_json::json!({ "text": "How so?" }), "“How so?”"),
            (
                serde_json::json!({ "text": long }),
                "“Write me a story about a dog that learns…”",
            ),
            (
                serde_json::json!({ "voice": { "file_id": "f" } }),
                "without text",
            ),
        ] {
            assert_eq!(message_name(&message(fields)), name);
        }
    }

    #[test]
    fn reset_notice_only_mentions_real_wire_format_switches() {
        assert_eq!(reset_notice(HistoryReset::None), None);
        assert_eq!(
            reset_notice(HistoryReset::WireFormatChanged {
                previous: None,
                new: WireFormat::Anthropic,
            }),
            None
        );
        assert!(
            reset_notice(HistoryReset::WireFormatChanged {
                previous: Some(WireFormat::Anthropic),
                new: WireFormat::Responses,
            })
            .unwrap()
            .contains("Anthropic")
        );
    }

    fn reply_to(message: &str) -> String {
        provider_error_reply(&TurnError::from(message.to_string()))
    }

    #[test]
    fn provider_error_reply_matches_both_capability_spellings() {
        // The xAI backstop error uses the underscore form.
        let xai = reply_to("xAI Responses does not support OpenAI image_generation");
        assert!(xai.contains("Tip: /imagegen off"), "{xai}");
        let anthropic = reply_to("Anthropic Messages does not support image generation");
        assert!(anthropic.contains("Tip: /imagegen off"), "{anthropic}");
        let compat =
            reply_to("chat completions compat does not support provider-native web search");
        assert!(compat.contains("Tip: /websearch off"), "{compat}");
        let plain = reply_to("api error 500: boom");
        assert!(!plain.contains("Tip:"), "{plain}");
    }

    #[test]
    fn a_refused_file_gets_the_way_around_it_for_its_model() {
        let refused = |endpoint, media_type: &str, name: &str| {
            let file = ContentPart::Document {
                media_type: media_type.to_string(),
                base64: String::new(),
                name: Some(name.to_string()),
            };
            let error = tellm_core::check_file_types(&[file], endpoint, |_| false).unwrap_err();
            provider_error_reply(&TurnError::from(error))
        };
        let local = refused("chat completions compat", "application/pdf", "cv.pdf");
        assert!(local.contains("(cv.pdf)"), "{local}");
        assert!(local.contains("send a screenshot as a photo"), "{local}");
        assert!(local.contains("/model"), "{local}");
        // The file's own name never picks another tip.
        let claude = refused(
            "Anthropic Messages",
            "application/msword",
            "web search or image generation.doc",
        );
        assert!(claude.contains("send it as a PDF"), "{claude}");
        assert!(!claude.contains("/websearch"), "{claude}");
        assert!(!claude.contains("/imagegen"), "{claude}");
        for (endpoint, media_type, tip) in [
            ("a ChatGPT plan", "audio/ogg", "Gemini models take voice"),
            (
                "Anthropic Messages",
                "video/mp4",
                "Gemini models take videos",
            ),
            ("Gemini Interactions", "audio/amr", "save it as MP3"),
            ("Gemini Interactions", "video/x-matroska", "save it as MP4"),
        ] {
            let reply = refused(endpoint, media_type, "recording");
            assert!(reply.contains(tip), "{reply}");
        }
        // Models that read Office files are no way around another file.
        for endpoint in ["OpenAI Responses", "a ChatGPT plan", "Gemini Interactions"] {
            let reply = refused(endpoint, "application/zip", "a.zip");
            assert!(
                reply.ends_with("Tip: send it as a PDF or as text"),
                "{reply}"
            );
        }
    }

    #[test]
    fn a_message_too_large_on_its_own_gets_a_way_around() {
        let error = TurnError::from(ProviderError::ContextWindowExceeded {
            status: 400,
            message: "prompt is too long: 1048577 tokens > 1048576 maximum".to_string(),
        });
        assert!(error.context_window);

        let reply = provider_error_reply(&error);

        assert!(
            reply.starts_with("Provider error: the request is too large for the model"),
            "{reply}"
        );
        assert!(
            reply.contains("Tip: this message alone is too large"),
            "{reply}"
        );
        assert!(
            !TurnError::from(ProviderError::Api {
                status: 400,
                message: "context".to_string()
            })
            .context_window
        );
    }

    #[test]
    fn provider_error_reply_suggests_less_reasoning_when_the_output_limit_ate_the_reply() {
        let error = TurnError::from(tellm_core::ProviderError::Api {
            status: 200,
            message: tellm_anthropic::OUTPUT_LIMIT_BEFORE_TEXT.to_string(),
        });

        let reply = provider_error_reply(&error);

        assert!(reply.contains("Tip: /reasoning low"), "{reply}");
        assert!(reply.contains("max_output_tokens"), "{reply}");
    }

    #[test]
    fn a_research_call_cut_off_by_the_output_limit_gets_the_same_tip() {
        let error = TurnError::from(tellm_core::ProviderError::Api {
            status: 200,
            message: tellm_anthropic::RESEARCH_CALL_OVER_OUTPUT_LIMIT.to_string(),
        });

        let reply = provider_error_reply(&error);

        assert!(reply.contains("max_output_tokens"), "{reply}");
    }

    #[test]
    fn a_timed_out_request_suggests_less_reasoning_and_a_dropped_one_does_not() {
        let timed_out = reply_to(
            "http error: error sending request for url (https://api.openai.com/v1/responses): operation timed out",
        );
        assert!(
            timed_out.contains("Tip: a lower /reasoning level"),
            "{timed_out}"
        );
        let dropped = reply_to(
            "http error: error sending request for url (https://api.openai.com/v1/responses): client error (SendRequest): connection closed before message completed",
        );
        assert!(!dropped.contains("Tip:"), "{dropped}");
    }

    #[test]
    fn unsupported_image_types_suggest_sending_a_photo() {
        let error = TurnError::from(tellm_core::ProviderError::Unsupported(
            "Anthropic Messages does not support image media type image/heic".to_string(),
        ));

        let reply = provider_error_reply(&error);

        assert!(reply.contains("send the picture as a photo"), "{reply}");
    }

    #[test]
    fn output_limit_tip_names_max_output_tokens_only_for_anthropic() {
        let error = TurnError::from(tellm_core::ProviderError::Api {
            status: 200,
            message: tellm_core::OUTPUT_LIMIT_BEFORE_TEXT.to_string(),
        });

        let reply = provider_error_reply(&error);

        assert!(reply.contains("Tip: /reasoning low"), "{reply}");
        assert!(
            !reply.contains("max_output_tokens"),
            "only the anthropic wire format accepts that setting: {reply}"
        );
    }

    #[test]
    fn replies_with_nothing_to_show_are_rejected() {
        let reply = |text: &str, images: Vec<GeneratedImage>| ChatResponse {
            text: text.to_string(),
            images,
            turn_items: vec![serde_json::json!({ "type": "reasoning", "id": "rs_1" })],
            usage: None,
            request_usages: Vec::new(),
            research_calls: Vec::new(),
            incomplete: false,
        };
        let image = || GeneratedImage {
            media_type: "image/png".to_string(),
            base64: "aGVsbG8=".to_string(),
        };

        assert_eq!(
            require_reply_content(reply("", Vec::new()))
                .unwrap_err()
                .message,
            EMPTY_REPLY_ERROR
        );
        assert_eq!(
            require_reply_content(reply(" \n", Vec::new()))
                .unwrap_err()
                .message,
            EMPTY_REPLY_ERROR
        );
        assert_eq!(
            require_reply_content(reply("Answer.", Vec::new()))
                .unwrap()
                .text,
            "Answer."
        );
        assert_eq!(
            require_reply_content(reply("", vec![image()]))
                .unwrap()
                .images
                .len(),
            1,
            "an image-only reply is a real reply"
        );
    }

    #[test]
    fn cost_line_follows_the_reply_text_after_a_blank_line() {
        assert_eq!(
            with_cost_line("Answer.\n\n", "Cost ≈ $0.010 · this chat ≈ $0.020"),
            "Answer.\n\nCost ≈ $0.010 · this chat ≈ $0.020"
        );
    }

    #[test]
    fn largest_photo_prefers_pixel_area() {
        let photos = vec![
            PhotoSize {
                file_id: "small".to_string(),
                width: 10,
                height: 10,
                file_size: None,
            },
            PhotoSize {
                file_id: "wide".to_string(),
                width: 50,
                height: 20,
                file_size: None,
            },
        ];

        assert_eq!(largest_photo(Some(&photos)).unwrap().file_id, "wide");
    }

    #[test]
    fn largest_photo_compares_overflowing_pixel_areas() {
        let overflowing = PhotoSize {
            file_id: "overflowing".to_string(),
            width: i64::MAX,
            height: i64::MAX,
            file_size: None,
        };
        let plain = PhotoSize {
            file_id: "plain".to_string(),
            width: 1_000,
            height: 1_000,
            file_size: None,
        };

        // `i64::MAX * i64::MAX` overflows i64, yet its mathematical area is
        // far larger than 1_000 * 1_000; selection must not panic or wrap.
        let photos = vec![plain.clone(), overflowing.clone()];
        assert_eq!(largest_photo(Some(&photos)).unwrap().file_id, "overflowing");
        let photos = vec![overflowing, plain];
        assert_eq!(largest_photo(Some(&photos)).unwrap().file_id, "overflowing");
    }

    #[test]
    fn attachment_size_limit_rejects_declared_or_downloaded_oversize_payloads() {
        assert!(validate_attachment_size("photo", MAX_ATTACHMENT_BYTES).is_ok());
        let error = validate_attachment_size("document", MAX_ATTACHMENT_BYTES + 1).unwrap_err();
        assert!(error.contains("document is too large"), "{error}");
        assert!(error.contains("at most 20 MB"), "{error}");
    }

    #[test]
    fn missing_secret_error_points_outside_the_bots_terminal() {
        // The running bot's terminal only takes reset/exit/quit, so the hint
        // must send the user to another shell for the subcommand.
        let error = missing_provider_secret_error("gemini_api_key");
        assert!(error.contains("tellm secret set gemini_api_key"), "{error}");
        assert!(error.contains("separate terminal"), "{error}");
        assert!(!error.contains("tellm console"), "{error}");
    }

    #[test]
    fn message_model_input_detection_ignores_blank_messages() {
        let mut message = IncomingMessage {
            message_id: 1,
            chat: tellm_telegram::Chat {
                id: 42,
                title: None,
            },
            date: 1000,
            text: Some(" \n ".to_string()),
            ..IncomingMessage::default()
        };

        assert!(!message_has_input(&message));
        message.text = Some("hello".to_string());
        assert!(message_has_input(&message));
        message.text = None;
        message.photo = Some(vec![PhotoSize {
            file_id: "p".to_string(),
            width: 1,
            height: 1,
            file_size: None,
        }]);
        assert!(message_has_input(&message));
    }

    #[test]
    fn chat_request_uses_room_image_generation_toggle() {
        let room = RoomState::new(RoomSettings {
            image_generation: true,
            web_search: true,
            ..RoomSettings::default()
        });
        let mut model = model(WireFormat::Responses);
        model.model_name = "gpt-5.5".to_string();

        let request = chat_request_from_room(
            &room,
            &model,
            false,
            vec![ContentPart::Text {
                text: "draw this".to_string(),
            }],
        );

        assert!(request.image_generation);
        assert!(request.web_search);
        assert_eq!(request.model, "gpt-5.5");
        assert_eq!(request.thinking, tellm_core::ThinkingLevel::High);
    }

    #[test]
    fn a_research_model_replaces_web_search_and_only_when_it_is_on() {
        let on = RoomState::new(RoomSettings {
            web_search: true,
            ..RoomSettings::default()
        });
        let off = RoomState::new(RoomSettings::default());
        let model = model(WireFormat::Responses);

        let research = chat_request_from_room(&on, &model, true, text("rate?"));
        assert!(research.research && !research.web_search);
        let native = chat_request_from_room(&on, &model, false, text("rate?"));
        assert!(native.web_search && !native.research);
        let neither = chat_request_from_room(&off, &model, true, text("rate?"));
        assert!(!neither.web_search && !neither.research);

        // A shared group's standalone request follows the same rule.
        let sol = ResearchModel {
            key: "sol".to_string(),
            config: self::model(WireFormat::Responses),
        };
        let standalone = prepare_standalone_request(&on, model.clone(), Some(sol), text("rate?"));
        assert!(standalone.request.research && !standalone.request.web_search);
        assert_eq!(standalone.researcher.unwrap().key, "sol");
    }

    #[test]
    fn the_research_model_is_resolved_from_the_room_models_config() {
        let mut astra = model(WireFormat::Responses);
        astra.researcher = Some("sol".to_string());
        let mut sol = model(WireFormat::Responses);
        sol.model_name = "gpt-6.2-sol".to_string();
        let config = Config {
            default_model: "astra".to_string(),
            models: BTreeMap::from([
                ("astra".to_string(), astra.clone()),
                ("sol".to_string(), sol),
            ]),
            telegram: tellm_config::TelegramConfig::default(),
        };
        let resolved = research_model_for(&config, &astra).unwrap().unwrap();
        assert_eq!(resolved.key, "sol");
        assert_eq!(resolved.config.model_name, "gpt-6.2-sol");
        assert!(
            research_model_for(&config, &config.models["sol"])
                .unwrap()
                .is_none()
        );

        astra.researcher = Some("gone".to_string());
        assert!(
            research_model_for(&config, &astra)
                .unwrap_err()
                .contains("\"gone\"")
        );
    }

    #[test]
    fn chat_request_uses_room_thinking_override_when_present() {
        let room = RoomState::new(RoomSettings {
            thinking: Some(tellm_core::ThinkingLevel::Low),
            ..RoomSettings::default()
        });
        let model = model(WireFormat::Responses);

        let request = chat_request_from_room(
            &room,
            &model,
            false,
            vec![ContentPart::Text {
                text: "think less".to_string(),
            }],
        );

        assert_eq!(request.thinking, tellm_core::ThinkingLevel::Low);
    }

    #[test]
    fn message_mode_request_omits_retained_latest_turn() {
        let mut room = RoomState::new(RoomSettings {
            mode: ChatMode::Message,
            ..RoomSettings::default()
        });
        room.append_turn(
            WireFormat::Compat,
            vec![serde_json::json!({ "role": "assistant", "content": "previous" })],
        );
        let mut model = model(WireFormat::Compat);
        model.base_url = Some("http://localhost:11434/v1".to_string());
        model.api_key_secret = None;

        let message_request = chat_request_from_room(
            &room,
            &model,
            false,
            vec![ContentPart::Text {
                text: "fresh".to_string(),
            }],
        );
        assert!(message_request.history.is_empty());

        room.settings.mode = ChatMode::Chat;
        let chat_request = chat_request_from_room(
            &room,
            &model,
            false,
            vec![ContentPart::Text {
                text: "continue".to_string(),
            }],
        );
        assert_eq!(chat_request.history.len(), 1);
    }

    #[test]
    fn one_off_follows_the_rooms_mode_not_an_empty_history() {
        let model = model(WireFormat::Anthropic);
        let mut room = RoomState::new(RoomSettings {
            mode: ChatMode::Message,
            ..RoomSettings::default()
        });
        assert!(chat_request_from_room(&room, &model, false, text("once")).one_off);
        // A chat's first turn sends no history either, but the next turn
        // reads it back.
        room.settings.mode = ChatMode::Chat;
        let first = chat_request_from_room(&room, &model, false, text("first"));
        assert!(first.history.is_empty() && !first.one_off);
        let standalone = prepare_standalone_request(&room, model, None, text("@bot hi"));
        assert!(standalone.request.one_off);
    }

    fn fresh(prompt: &str, notice: Option<&str>) -> ConversationMemory {
        ConversationMemory {
            prompt: Some(prompt.to_string()),
            notice: notice.map(str::to_string),
        }
    }

    fn text(text: &str) -> Vec<ContentPart> {
        vec![ContentPart::Text {
            text: text.to_string(),
        }]
    }

    #[test]
    fn a_new_conversation_starts_with_the_current_memory_after_the_role() {
        let mut room = RoomState::new(RoomSettings {
            role: Some("Be brief.".to_string()),
            ..RoomSettings::default()
        });

        let prepared = prepare_chat_request(
            &mut room,
            model(WireFormat::Responses),
            None,
            text("hi"),
            fresh("Facts v1", Some("note")),
        );

        assert_eq!(
            prepared.request.system.as_deref(),
            Some("Be brief.\n\nFacts v1")
        );
        assert_eq!(prepared.memory.as_deref(), Some("Facts v1"));
        assert_eq!(prepared.memory_notice.as_deref(), Some("note"));
    }

    #[test]
    fn a_running_conversation_keeps_the_memory_it_started_with() {
        let mut room = RoomState::new(RoomSettings::default());
        room.begin_turn(WireFormat::Responses);
        room.append_turn(WireFormat::Responses, vec![serde_json::json!({"turn": 1})]);
        room.memory = Some("Facts v1".to_string());

        let prepared = prepare_chat_request(
            &mut room,
            model(WireFormat::Responses),
            None,
            text("and then?"),
            fresh("Facts v2", Some("note")),
        );

        assert_eq!(prepared.request.system.as_deref(), Some("Facts v1"));
        assert_eq!(prepared.memory.as_deref(), Some("Facts v1"));
        assert_eq!(prepared.memory_notice, None);
    }

    #[test]
    fn message_mode_takes_the_current_memory_every_time() {
        let mut room = RoomState::new(RoomSettings {
            mode: ChatMode::Message,
            ..RoomSettings::default()
        });
        room.begin_turn(WireFormat::Responses);
        room.append_turn(WireFormat::Responses, vec![serde_json::json!({"turn": 1})]);
        room.memory = Some("Facts v1".to_string());

        let prepared = prepare_chat_request(
            &mut room,
            model(WireFormat::Responses),
            None,
            text("one-off"),
            fresh("Facts v2", None),
        );

        assert_eq!(prepared.request.system.as_deref(), Some("Facts v2"));
    }

    #[test]
    fn system_prompt_puts_the_role_first_then_memory_then_the_summary() {
        assert_eq!(
            system_prompt(Some("Be brief."), Some("Facts"), Some("Summary")).as_deref(),
            Some("Be brief.\n\nFacts\n\nSummary")
        );
        assert_eq!(
            system_prompt(Some("Be brief."), None, None).as_deref(),
            Some("Be brief.")
        );
        assert_eq!(
            system_prompt(None, Some("Facts"), None).as_deref(),
            Some("Facts")
        );
        assert_eq!(
            system_prompt(None, None, Some("Summary")).as_deref(),
            Some("Summary")
        );
        assert_eq!(system_prompt(None, None, None), None);
    }

    #[test]
    fn a_conversation_from_a_summary_carries_it_on_every_turn() {
        let mut room = RoomState::new(RoomSettings {
            role: Some("Be brief.".to_string()),
            ..RoomSettings::default()
        });
        // Two turns, of which the summary keeps the newer one.
        for turn in 1..=2 {
            room.append_turn(
                WireFormat::Responses,
                vec![serde_json::json!({"turn": turn})],
            );
        }
        room.memory = Some("Facts v0".to_string());
        room.condense(1, "Moving in May.".to_string());
        room.start_from_summary(ModelAuth::ApiKey, 150_000);
        let expected = "Be brief.\n\nFacts v1\n\n\
            Summary of the earlier part of this conversation:\nMoving in May.";

        let first = prepare_chat_request(
            &mut room,
            model(WireFormat::Responses),
            None,
            text("hi"),
            fresh("Facts v1", None),
        );
        assert_eq!(first.request.system.as_deref(), Some(expected));
        assert_eq!(
            first.request.history,
            shared(vec![serde_json::json!({"turn": 2})])
        );
        room.append_turn(WireFormat::Responses, vec![serde_json::json!({"turn": 3})]);
        room.memory = first.memory;

        let later = prepare_chat_request(
            &mut room,
            model(WireFormat::Responses),
            None,
            text("and then?"),
            fresh("Facts v2", None),
        );
        assert_eq!(later.request.system.as_deref(), Some(expected));
    }

    #[test]
    fn a_room_without_memory_sends_only_its_role() {
        let mut room = RoomState::new(RoomSettings {
            role: Some("Be brief.".to_string()),
            ..RoomSettings::default()
        });

        let prepared = prepare_chat_request(
            &mut room,
            model(WireFormat::Anthropic),
            None,
            text("hi"),
            ConversationMemory::default(),
        );

        assert_eq!(prepared.request.system.as_deref(), Some("Be brief."));
        assert_eq!(prepared.memory, None);
    }

    #[test]
    fn provider_secret_startup_warmup_uses_unique_configured_secret_names() {
        let mut models = BTreeMap::new();
        let mut claude = model(WireFormat::Anthropic);
        claude.api_key_secret = Some("shared_api_key".to_string());
        models.insert("claude".to_string(), claude);

        let mut grok = model(WireFormat::Responses);
        grok.api_key_secret = Some("shared_api_key".to_string());
        models.insert("grok".to_string(), grok);

        let mut gemini = model(WireFormat::Gemini);
        gemini.api_key_secret = Some("gemini_api_key".to_string());
        models.insert("gemini".to_string(), gemini);

        let mut ollama = model(WireFormat::Compat);
        ollama.api_key_secret = None;
        models.insert("ollama".to_string(), ollama);

        let mut plan = model(WireFormat::Responses);
        plan.api_key_secret = None;
        plan.auth = ModelAuth::ChatGpt;
        models.insert("plan".to_string(), plan);

        let config = Config {
            default_model: "claude".to_string(),
            models,
            telegram: tellm_config::TelegramConfig::default(),
        };

        assert_eq!(
            configured_provider_secret_names(&config),
            vec![
                "chatgpt_login".to_string(),
                "gemini_api_key".to_string(),
                "shared_api_key".to_string()
            ]
        );
    }

    #[test]
    fn a_usage_limit_reply_gives_the_time_and_the_usage_page() {
        let error = TurnError::from(ProviderError::UsageLimit {
            status: 429,
            message: "Limit (subscription_sharing_usage_limit_exceeded)".to_string(),
        });
        assert!(error.usage_limit && !error.context_window);

        let reply = provider_error_reply(&error);

        assert!(
            reply.starts_with("ChatGPT plan usage limit reached at "),
            "{reply}"
        );
        let time = &reply["ChatGPT plan usage limit reached at ".len()..][..5];
        assert!(
            time.as_bytes()[2] == b':' && time.replace(':', "").chars().all(|c| c.is_ascii_digit()),
            "{reply}"
        );
        assert!(reply.contains(USAGE_SETTINGS_URL), "{reply}");
        assert!(
            reply.contains("subscription_sharing_usage_limit_exceeded"),
            "{reply}"
        );
    }

    #[test]
    fn plan_errors_get_their_documented_advice() {
        for (message, advice) in [
            (
                "not signed in to ChatGPT; run `tellm chatgpt login`",
                "computer running tellm",
            ),
            (
                "api error 403: Not eligible (subscription_sharing_user_not_eligible)",
                "can't be used from other apps",
            ),
            (
                "api error 401: Invalid (subscription_sharing_invalid_user)",
                "tellm chatgpt login",
            ),
            (
                "api error 200: the ChatGPT reply stream ended before the reply finished",
                "send the message again",
            ),
        ] {
            let reply = provider_error_reply(&TurnError::from(message.to_string()));
            assert!(reply.contains(advice), "{reply}");
        }
    }

    fn photo_message(file_id: &str) -> IncomingMessage {
        IncomingMessage {
            message_id: 1,
            chat: tellm_telegram::Chat {
                id: 42,
                title: None,
            },
            date: 1000,
            photo: Some(vec![PhotoSize {
                file_id: file_id.to_string(),
                width: 1,
                height: 1,
                file_size: Some(5),
            }]),
            media_group_id: Some("album".to_string()),
            ..IncomingMessage::default()
        }
    }

    #[tokio::test]
    async fn an_album_is_its_caption_then_every_item_in_order() {
        use tellm_test_support::{MockHttpServer, MockResponse};
        let file = |path: &str| {
            MockResponse::json(
                200,
                serde_json::json!({ "ok": true, "result": { "file_path": path } }),
            )
        };
        let server = MockHttpServer::start(vec![
            file("photos/a.jpg"),
            MockResponse::bytes(200, "image/jpeg", b"first".to_vec()),
            file("photos/b.jpg"),
            MockResponse::bytes(200, "image/jpeg", b"other".to_vec()),
        ]);
        let telegram = Telegram::with_base_urls("token", server.base_url(), server.base_url());
        let mut album = photo_message("a");
        album.caption = Some("two shots".to_string());
        album.album = vec![photo_message("b")];

        assert!(message_has_input(&album));
        let parts = content_parts_from_message(&telegram, &album, None)
            .await
            .unwrap();

        assert!(
            matches!(&parts[0], ContentPart::Text { text } if text == "two shots"),
            "{parts:?}"
        );
        let images: Vec<Vec<u8>> = parts[1..]
            .iter()
            .map(|part| match part {
                ContentPart::Image { base64, .. } => BASE64.decode(base64).unwrap(),
                other => panic!("expected an image, got {other:?}"),
            })
            .collect();
        assert_eq!(images, vec![b"first".to_vec(), b"other".to_vec()]);
    }

    const BOT: i64 = 99;

    fn sent_by(mut message: IncomingMessage, id: i64, name: &str) -> IncomingMessage {
        message.media_group_id = None;
        message.from = Some(tellm_telegram::User {
            id,
            is_bot: id == BOT,
            first_name: name.to_string(),
            username: None,
            can_read_all_group_messages: None,
        });
        message
    }

    fn text_from(id: i64, name: &str, text: &str) -> IncomingMessage {
        let mut message = sent_by(photo_message(""), id, name);
        message.photo = None;
        message.text = Some(text.to_string());
        message
    }

    fn replying(mut reply: IncomingMessage, to: IncomingMessage) -> IncomingMessage {
        reply.reply_to_message = Some(Box::new(to));
        reply
    }

    fn quoted(reply: &IncomingMessage) -> Option<String> {
        quote_of(reply, Some(BOT)).map(|quote| quote.text)
    }

    #[test]
    fn a_quote_says_whose_message_it_is_and_quotes_every_line() {
        let ana = |text: &str| text_from(7, "Ana", text);
        assert_eq!(
            quoted(&ana("why?")),
            None,
            "a message that replies to nothing"
        );
        assert_eq!(
            quoted(&replying(
                ana("why?"),
                text_from(BOT, "tellm", "Option B.\n\n  It is cheaper.  ")
            ))
            .as_deref(),
            Some("Replying to your earlier message:\n> Option B.\n>\n>   It is cheaper.")
        );
        assert_eq!(
            quoted(&replying(ana("and now?"), ana("Shall we go?"))).as_deref(),
            Some("Replying to my earlier message:\n> Shall we go?")
        );
        assert_eq!(
            quoted(&replying(ana("ok?"), text_from(8, "Ivo", "Shall we go?"))).as_deref(),
            Some("Replying to Ivo:\n> Shall we go?")
        );
        let mut anonymous = text_from(8, "Group", "Rules first.");
        anonymous.sender_chat = Some(tellm_telegram::Chat {
            id: -5,
            title: None,
        });
        let mut also_anonymous = ana("which rules?");
        also_anonymous.sender_chat = anonymous.sender_chat.clone();
        assert_eq!(
            quoted(&replying(also_anonymous, anonymous)).as_deref(),
            Some("Replying to Group:\n> Rules first."),
            "messages sent on behalf of a chat are never the sender's own"
        );
        let mut unsigned = ana("Shall we go?");
        unsigned.from = None;
        assert_eq!(
            quoted(&replying(ana("ok?"), unsigned)).as_deref(),
            Some("Replying to this message:\n> Shall we go?")
        );
        assert_eq!(
            quote_of(&replying(ana("ok?"), text_from(BOT, "tellm", "Hi.")), None)
                .map(|quote| quote.text)
                .as_deref(),
            Some("Replying to tellm:\n> Hi."),
            "without getMe the bot's message is anyone's"
        );
    }

    #[test]
    fn a_quote_of_the_bots_reply_leaves_out_its_bill() {
        let reply =
            |text: &str| replying(text_from(7, "Ana", "why?"), text_from(BOT, "tellm", text));
        assert_eq!(
            quoted(&reply(
                "Option B.\n\nTokens 154 in · 755 out · no price set · 909 of 150k tokens"
            ))
            .as_deref(),
            Some("Replying to your earlier message:\n> Option B.")
        );
        assert_eq!(
            quoted(&reply("Cost ≈ $0.010 · this chat ≈ $0.020")),
            None,
            "a cost line sent on its own, after images"
        );
        assert_eq!(
            quoted(&replying(
                text_from(7, "Ana", "ok?"),
                text_from(8, "Ivo", "Paid.\nCost ≈ $0.010 · this chat ≈ $0.020")
            ))
            .as_deref(),
            Some("Replying to Ivo:\n> Paid.\n> Cost ≈ $0.010 · this chat ≈ $0.020"),
            "only the bot's own messages carry a cost line"
        );
    }

    /// One of the bot's replies as Telegram sends it back: `sendRichMessage`
    /// content arrives as `rich_message` blocks, never as `text`.
    fn rich_from_bot(paragraphs: &[&str]) -> IncomingMessage {
        let mut message = text_from(BOT, "tellm", "");
        message.text = None;
        let blocks: Vec<_> = paragraphs
            .iter()
            .map(|text| serde_json::json!({ "type": "paragraph", "text": text }))
            .collect();
        message.rich_message =
            Some(serde_json::from_value(serde_json::json!({ "blocks": blocks })).unwrap());
        message
    }

    #[test]
    fn a_reply_to_the_bots_rich_message_quotes_it_without_its_bill() {
        let reply = |to| replying(text_from(7, "Ana", "why?"), to);
        assert_eq!(
            quoted(&reply(rich_from_bot(&[
                "Option B.",
                "It is cheaper.",
                "Cost ≈ $0.010 · this chat ≈ $0.020",
            ])))
            .as_deref(),
            Some("Replying to your earlier message:\n> Option B.\n>\n> It is cheaper.")
        );
        assert_eq!(
            quoted(&reply(rich_from_bot(&[
                "Option B.",
                "ChatGPT plan · 1.2k in (no cache reads reported) · 300 out\n\
                 This chat · 1.2k in · 300 out\n\
                 API equivalent ≈ $0.022 this reply · ≈ $0.022 this chat",
            ])))
            .as_deref(),
            Some("Replying to your earlier message:\n> Option B.")
        );
        assert_eq!(
            quoted(&reply(rich_from_bot(&[
                "Cost ≈ $0.010 · this chat ≈ $0.020"
            ]))),
            None,
            "a cost line sent on its own, after images"
        );
    }

    #[test]
    fn a_reply_to_a_message_with_nothing_to_quote_adds_nothing() {
        let mut sticker = text_from(8, "Ivo", "  ");
        sticker.text = None;
        assert_eq!(quoted(&replying(text_from(7, "Ana", "ha"), sticker)), None);
        let blank = text_from(8, "Ivo", " \n ");
        assert_eq!(quoted(&replying(text_from(7, "Ana", "ha"), blank)), None);
        let photo = sent_by(photo_message("p"), 8, "Ivo");
        assert_eq!(
            quoted(&replying(text_from(7, "Ana", "what is it?"), photo)).as_deref(),
            Some("Replying to Ivo:"),
            "a photo without a caption is quoted by its heading and the photo"
        );
    }

    /// Telegram's answers for downloading each named file, in order.
    fn downloads(files: &[(&str, &[u8])]) -> Vec<tellm_test_support::MockResponse> {
        use tellm_test_support::MockResponse;
        files
            .iter()
            .flat_map(|(path, bytes)| {
                [
                    MockResponse::json(
                        200,
                        serde_json::json!({ "ok": true, "result": { "file_path": path } }),
                    ),
                    MockResponse::bytes(200, "image/jpeg", bytes.to_vec()),
                ]
            })
            .collect()
    }

    /// Each part as `text:…` or `image:<decoded bytes>`.
    fn shown(parts: &[ContentPart]) -> Vec<String> {
        parts
            .iter()
            .map(|part| match part {
                ContentPart::Text { text } => format!("text:{text}"),
                ContentPart::Image { base64, .. } => format!(
                    "image:{}",
                    String::from_utf8(BASE64.decode(base64).unwrap()).unwrap()
                ),
                ContentPart::Document {
                    media_type, base64, ..
                } => format!(
                    "{media_type}:{}",
                    String::from_utf8(BASE64.decode(base64).unwrap()).unwrap()
                ),
            })
            .collect()
    }

    fn telegram_file(file_id: &str, mime_type: Option<&str>) -> Option<tellm_telegram::Document> {
        Some(tellm_telegram::Document {
            file_id: file_id.to_string(),
            file_name: None,
            mime_type: mime_type.map(str::to_string),
            file_size: None,
        })
    }

    #[tokio::test]
    async fn a_mixed_album_sends_every_item_in_order() {
        use tellm_test_support::MockHttpServer;
        let server = MockHttpServer::start(downloads(&[
            ("photos/a.jpg", b"first"),
            ("videos/b.mp4", b"second"),
            ("photos/c.jpg", b"third"),
        ]));
        let telegram = Telegram::with_base_urls("token", server.base_url(), server.base_url());
        let mut album = photo_message("a");
        album.caption = Some("our trip".to_string());
        let mut video = photo_message("b");
        video.photo = None;
        video.video = telegram_file("b", Some("video/mp4"));
        album.album = vec![video, photo_message("c")];

        let parts = content_parts_from_message(&telegram, &album, None)
            .await
            .unwrap();

        assert_eq!(
            shown(&parts),
            [
                "text:our trip",
                "image:first",
                "video/mp4:second",
                "image:third"
            ]
        );
    }

    #[tokio::test]
    async fn a_reply_carries_a_quoted_voice_note_and_its_own() {
        use tellm_test_support::MockHttpServer;
        let server = MockHttpServer::start(downloads(&[
            ("voice/q.oga", b"theirs"),
            ("voice/o.oga", b"mine"),
        ]));
        let telegram = Telegram::with_base_urls("token", server.base_url(), server.base_url());
        // A voice note has no text at all, so only the file says it is there.
        let mut theirs = text_from(8, "Ivo", "");
        theirs.text = None;
        theirs.voice = telegram_file("q", Some("audio/ogg"));
        let mut mine = text_from(7, "Ana", "");
        mine.text = None;
        mine.voice = telegram_file("o", None);
        assert!(message_has_input(&mine));

        let parts = content_parts_from_message(&telegram, &replying(mine, theirs), Some(BOT))
            .await
            .unwrap();

        assert_eq!(
            shown(&parts),
            [
                "text:Replying to Ivo:",
                "audio/ogg:theirs",
                "text:My reply:",
                "audio/ogg:mine"
            ]
        );
    }

    #[tokio::test]
    async fn a_reply_carries_a_message_from_another_chat_with_its_file() {
        use tellm_test_support::MockHttpServer;
        let server = MockHttpServer::start(downloads(&[("documents/d.pdf", b"%PDF-")]));
        let telegram = Telegram::with_base_urls("token", server.base_url(), server.base_url());
        let mut reply = text_from(7, "Ana", "Sum it up");
        let mut report = text_from(8, "Ivo", "");
        report.text = None;
        report.document = telegram_file("d", Some("application/pdf"));
        reply.external_reply = Some(Box::new(report));
        reply.quote = Some(tellm_telegram::TextQuote {
            text: "The Q3 numbers.".to_string(),
        });

        let parts = content_parts_from_message(&telegram, &reply, Some(BOT))
            .await
            .unwrap();

        assert_eq!(
            shown(&parts),
            [
                "text:Replying to Ivo:\n> The Q3 numbers.",
                "application/pdf:%PDF-",
                "text:Sum it up"
            ]
        );
    }

    #[tokio::test]
    async fn a_reply_carries_the_quoted_photo_between_its_caption_and_the_reply() {
        use tellm_test_support::MockHttpServer;
        let server = MockHttpServer::start(downloads(&[("photos/q.jpg", b"quoted")]));
        let telegram = Telegram::with_base_urls("token", server.base_url(), server.base_url());
        let mut photo = sent_by(photo_message("q"), 7, "Ana");
        photo.caption = Some("Anything about mobile internet speed here?".to_string());
        let reply = replying(text_from(7, "Ana", "Check please"), photo);

        let parts = content_parts_from_message(&telegram, &reply, Some(BOT))
            .await
            .unwrap();

        assert_eq!(
            shown(&parts),
            [
                "text:Replying to my earlier message:\n> Anything about mobile internet speed here?",
                "image:quoted",
                "text:Check please",
            ]
        );
        assert_eq!(
            server.requests()[0].json_body(),
            serde_json::json!({ "file_id": "q" })
        );
    }

    #[tokio::test]
    async fn a_photo_reply_without_text_marks_where_its_own_begins() {
        use tellm_test_support::MockHttpServer;
        let server = MockHttpServer::start(downloads(&[
            ("photos/q.jpg", b"quoted"),
            ("photos/o.jpg", b"own"),
            ("photos/o.jpg", b"own"),
        ]));
        let telegram = Telegram::with_base_urls("token", server.base_url(), server.base_url());
        let own_photo = || sent_by(photo_message("o"), 7, "Ana");

        let to_photo = replying(own_photo(), sent_by(photo_message("q"), 8, "Ivo"));
        let parts = content_parts_from_message(&telegram, &to_photo, Some(BOT))
            .await
            .unwrap();
        assert_eq!(
            shown(&parts),
            [
                "text:Replying to Ivo:",
                "image:quoted",
                "text:My reply:",
                "image:own"
            ]
        );

        let to_text = replying(own_photo(), text_from(8, "Ivo", "Send me yours."));
        let parts = content_parts_from_message(&telegram, &to_text, Some(BOT))
            .await
            .unwrap();
        assert_eq!(
            shown(&parts),
            [
                "text:Replying to Ivo:\n> Send me yours.\n\nMy reply:",
                "image:own"
            ],
            "the photo is the reply's, not the quoted message's"
        );
    }

    #[tokio::test]
    async fn a_text_quote_and_its_reply_are_one_text() {
        // No download: a request would find no server.
        let telegram =
            Telegram::with_base_urls("token", "http://127.0.0.1:9", "http://127.0.0.1:9");
        let reply = replying(
            text_from(7, "Ana", "why?"),
            text_from(BOT, "tellm", "Option B."),
        );
        let parts = content_parts_from_message(&telegram, &reply, Some(BOT))
            .await
            .unwrap();
        assert_eq!(
            shown(&parts),
            ["text:Replying to your earlier message:\n> Option B.\n\nwhy?"]
        );

        // A shared group's "@tellm_bot" reply, once its mention is removed.
        let mut mention_only = replying(
            text_from(7, "Ana", "@tellm_bot"),
            text_from(8, "Ivo", "Look:"),
        );
        mention_only.text = None;
        let parts = content_parts_from_message(&telegram, &mention_only, Some(BOT))
            .await
            .unwrap();
        assert_eq!(
            shown(&parts),
            ["text:Replying to Ivo:\n> Look:"],
            "a reply left with no text of its own sends the quote alone"
        );
    }

    #[tokio::test]
    async fn an_oversized_quoted_file_is_refused_as_quoted() {
        let telegram =
            Telegram::with_base_urls("token", "http://127.0.0.1:9", "http://127.0.0.1:9");
        let mut photo = sent_by(photo_message("big"), 8, "Ivo");
        photo.photo.as_mut().unwrap()[0].file_size = Some(25 * 1024 * 1024);
        let error = content_parts_from_message(
            &telegram,
            &replying(text_from(7, "Ana", "what is it?"), photo),
            Some(BOT),
        )
        .await
        .unwrap_err();
        assert!(
            error.starts_with("quoted photo is too large (25.0 MiB)"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn compat_api_key_distinguishes_keyless_from_missing_secret() {
        let mut keyless = model(WireFormat::Compat);
        keyless.api_key_secret = None;
        assert_eq!(compat_api_key(&keyless).await.unwrap(), "");

        let mut keyed = model(WireFormat::Compat);
        keyed.api_key_secret = Some("definitely_missing_tellm_test_secret".to_string());
        let error = compat_api_key(&keyed).await.unwrap_err();
        assert!(
            error.contains("definitely_missing_tellm_test_secret"),
            "{error}"
        );
    }

    fn model(wire_format: WireFormat) -> ModelConfig {
        ModelConfig {
            wire_format,
            model_name: "model".to_string(),
            base_url: None,
            allow_insecure_http: false,
            api_key_secret: Some("secret".to_string()),
            auth: tellm_config::ModelAuth::ApiKey,
            thinking: tellm_core::ThinkingLevel::High,
            max_effort: None,
            off_effort: None,
            max_output_tokens: None,
            summary_tokens: None,
            price: None,
            researcher: None,
            request: std::collections::BTreeMap::new(),
        }
    }
}
