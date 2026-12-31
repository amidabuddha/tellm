//! Minimal Telegram Bot API client — raw HTTP via reqwest, no framework.
//!
//! The delivery path ports the battle-tested fallback chain from
//! console-chat-gpt (`console_gpt/telegram_bot.py`):
//! `sendRichMessage` with typed blocks → `sendMessage` with HTML entities →
//! plain text. The pure functions (`chunk_text`,
//! `markdown_to_html`) must be golden-tested against the Python reference
//! implementation before the runtime goes live — see DESIGN.md § Porting
//! method.

mod rich;

use std::borrow::Cow;
use std::time::Duration;

use reqwest::multipart::{Form, Part};
use serde::de::{DeserializeOwned, IgnoredAny};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};

const API_BASE_URL: &str = "https://api.telegram.org";
const FILE_BASE_URL: &str = "https://api.telegram.org/file";
pub const TELEGRAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
pub const TELEGRAM_REQUEST_TIMEOUT: Duration = Duration::from_secs(90);
pub const TELEGRAM_LONG_POLL_GRACE: Duration = Duration::from_secs(30);
/// Maximum retries for a single rejected send part when Telegram responds
/// with explicit HTTP 429 flood control and `parameters.retry_after`.
pub const MAX_FLOOD_RETRIES: usize = 3;
/// Longest single `retry_after` wait a send will sleep through before
/// failing instead of stalling the room worker indefinitely.
pub const MAX_FLOOD_RETRY_WAIT: Duration = Duration::from_secs(30);

/// Chunk limit for plain/HTML `sendMessage` (Telegram caps at 4096).
/// Caveat: `chunk_text` counts chars while Telegram's cap counts UTF-16 code
/// units, so astral-plane-heavy text (emoji) can still exceed the cap and
/// fail delivery. Inherited from the Python reference — the golden vectors
/// pin char-counting semantics, so any fix belongs there first.
pub const TEXT_CHUNK_SIZE: usize = 3900;
/// Chunk limit for `sendRichMessage`.
pub const RICH_CHUNK_SIZE: usize = 32000;

#[derive(Debug, thiserror::Error)]
pub enum TelegramError {
    #[error("http error: {0}")]
    Http(String),
    #[error("telegram api error {code}: {description}")]
    Api {
        code: i64,
        description: String,
        retry_after: Option<Duration>,
    },
    #[error("telegram api returned invalid response: {0}")]
    InvalidResponse(String),
    #[error("telegram getFile response did not include file_path")]
    MissingFilePath,
    #[error("telegram file is too large ({size} bytes; maximum {max_bytes} bytes)")]
    FileTooLarge { size: usize, max_bytes: usize },
    #[error("unsupported Telegram photo media type; expected image/png, image/jpeg, or image/webp")]
    UnsupportedPhotoMediaType,
    #[error("model picker requires at least one model")]
    EmptyModelPicker,
    #[error("{source}")]
    PartialDelivery {
        #[source]
        source: Box<TelegramError>,
    },
    #[error("telegram send retry suppressed")]
    RetrySuppressed,
}

/// Classification of an HTTP 409 Conflict returned by `getUpdates`, when
/// Telegram's error description distinguishes the cause. Checked 2026-12-21
/// against core.telegram.org/bots/api#getupdates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PollConflict {
    /// Another `getUpdates` poller is active with the same bot token.
    OtherPoller,
    /// A webhook is configured for the bot token, blocking `getUpdates`.
    Webhook,
    /// Conflict whose description did not clearly name either cause.
    Unknown,
}

impl TelegramError {
    /// Server-directed flood-control wait from an explicit 429 response.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::Api {
                code: 429,
                retry_after,
                ..
            } => *retry_after,
            Self::PartialDelivery { source } => source.retry_after(),
            _ => None,
        }
    }

    pub fn is_rate_limited(&self) -> bool {
        match self {
            Self::Api { code: 429, .. } => true,
            Self::PartialDelivery { source } => source.is_rate_limited(),
            _ => false,
        }
    }

    pub fn is_unauthorized(&self) -> bool {
        match self {
            Self::Api { code: 401, .. } => true,
            Self::PartialDelivery { source } => source.is_unauthorized(),
            _ => false,
        }
    }

    pub fn is_conflict(&self) -> bool {
        match self {
            Self::Api { code: 409, .. } => true,
            Self::PartialDelivery { source } => source.is_conflict(),
            _ => false,
        }
    }

    /// Distinguishes a competing `getUpdates` poller from a configured
    /// webhook when Telegram's 409 Conflict description permits it.
    pub fn poll_conflict(&self) -> Option<PollConflict> {
        match self {
            Self::Api {
                code: 409,
                description,
                ..
            } => {
                let lower = description.to_ascii_lowercase();
                if lower.contains("webhook") {
                    Some(PollConflict::Webhook)
                } else if lower.contains("other getupdates")
                    || lower.contains("terminated by other")
                {
                    Some(PollConflict::OtherPoller)
                } else {
                    Some(PollConflict::Unknown)
                }
            }
            Self::PartialDelivery { source } => source.poll_conflict(),
            _ => None,
        }
    }

    /// Whether Telegram may already have accepted the send before this
    /// failure occurred (transport/timeout error, 5xx gateway/server error,
    /// or malformed response body). Callers must not fall back or blindly
    /// replay an uncertain send.
    pub fn is_uncertain_delivery(&self) -> bool {
        match self {
            Self::Http(_) | Self::InvalidResponse(_) => true,
            Self::Api { code, .. } => (500..=599).contains(code),
            Self::PartialDelivery { source } => source.is_uncertain_delivery(),
            _ => false,
        }
    }

    /// Whether at least one earlier chunk of this multi-chunk send had
    /// already been accepted by Telegram before this failure occurred.
    pub fn is_partial_delivery(&self) -> bool {
        matches!(self, Self::PartialDelivery { .. })
    }

    /// Whether an unstarted send or flood-control retry was suppressed by
    /// the caller's cancellation watch (for example a terminal history reset).
    pub fn is_retry_suppressed(&self) -> bool {
        match self {
            Self::RetrySuppressed => true,
            Self::PartialDelivery { source } => source.is_retry_suppressed(),
            _ => false,
        }
    }
}

/// The most bytes a button's callback data may have. Checked 2026-11-28
/// against core.telegram.org/bots/api#inlinekeyboardbutton.
pub const MAX_BUTTON_DATA: usize = 64;

/// Who a command menu is for. Telegram shows a group member the first list
/// set among: that member in the chat, the chat, then wider scopes down to
/// the default; in a direct chat, the chat, then the default. Checked
/// 2026-11-28 against core.telegram.org/bots/api#determining-list-of-commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CommandScope {
    /// Every chat without a list of its own.
    Default,
    /// Everyone in one chat.
    Chat(i64),
    /// One member of a group.
    ChatMember { chat_id: i64, user_id: i64 },
}

impl CommandScope {
    fn json(self) -> Value {
        match self {
            Self::Default => json!({ "type": "default" }),
            Self::Chat(chat_id) => json!({ "type": "chat", "chat_id": chat_id }),
            Self::ChatMember { chat_id, user_id } => {
                json!({ "type": "chat_member", "chat_id": chat_id, "user_id": user_id })
            }
        }
    }
}

/// A button under a message. Pressing it sends `data` back to the bot in a
/// callback query; tellm's buttons carry the command they stand for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Button {
    pub label: String,
    pub data: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Update {
    pub update_id: i64,
    pub message: Option<IncomingMessage>,
    pub edited_message: Option<IncomingMessage>,
    /// The bot's own membership changed in a chat (added/removed). This is
    /// how tellm notices being added to a group — checked 2026-07-05 against
    /// core.telegram.org/bots/api#chatmemberupdated.
    pub my_chat_member: Option<ChatMemberUpdated>,
    /// Someone pressed a button under one of the bot's messages.
    pub callback_query: Option<CallbackQuery>,
}

/// A button press. Checked 2026-11-28 against
/// core.telegram.org/bots/api#callbackquery: `message` is present for the
/// bot's own messages under the default `callback_query_mode`, and an
/// inaccessible (too old or deleted) message still carries its chat and id.
#[derive(Debug, Clone, Deserialize)]
pub struct CallbackQuery {
    pub id: String,
    pub from: User,
    pub message: Option<CallbackMessage>,
    pub data: Option<String>,
}

/// The message whose button was pressed.
#[derive(Debug, Clone, Deserialize)]
pub struct CallbackMessage {
    pub message_id: i64,
    pub chat: Chat,
    /// As on [`IncomingMessage`]: the forum topic the message is in.
    pub message_thread_id: Option<i64>,
    #[serde(default)]
    pub is_topic_message: bool,
    /// The buttons under it; none once they are removed, or when the message
    /// was deleted.
    pub reply_markup: Option<InlineKeyboard>,
}

impl CallbackMessage {
    /// Whether one of its buttons carries `data`. A press can also bring data
    /// that no button of the message has (checked 2026-12-22 against
    /// core.telegram.org/bots/api#callbackquery).
    pub fn shows_button(&self, data: &str) -> bool {
        self.reply_markup.as_ref().is_some_and(|keyboard| {
            keyboard
                .inline_keyboard
                .iter()
                .flatten()
                .any(|button| button.callback_data.as_deref() == Some(data))
        })
    }
}

/// The buttons under a message. Checked 2026-12-22 against
/// core.telegram.org/bots/api#inlinekeyboardmarkup.
#[derive(Debug, Clone, Deserialize)]
pub struct InlineKeyboard {
    #[serde(default)]
    inline_keyboard: Vec<Vec<ShownButton>>,
}

#[derive(Debug, Clone, Deserialize)]
struct ShownButton {
    callback_data: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMemberUpdated {
    pub chat: Chat,
    /// The user who performed the membership change (e.g. added the bot).
    pub from: Option<User>,
    /// The member's status before the change, so an add can be told from a
    /// promotion. Checked 2026-11-28 against
    /// core.telegram.org/bots/api#chatmemberupdated.
    pub old_chat_member: ChatMember,
    pub new_chat_member: ChatMember,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMember {
    pub status: String,
    /// Sent only for the `restricted` status: whether the restricted user is
    /// in the chat. Checked 2026-11-28 against
    /// core.telegram.org/bots/api#chatmemberrestricted.
    #[serde(default)]
    pub is_member: Option<bool>,
}

impl ChatMember {
    /// Whether the member is in the chat, as an owner, admin, member, or a
    /// restricted user who hasn't left.
    pub fn is_present(&self) -> bool {
        match self.status.as_str() {
            "creator" | "administrator" | "member" => true,
            "restricted" => self.is_member.unwrap_or(true),
            _ => false,
        }
    }
}

/// The subset of Telegram's `Message` that tellm consumes.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct IncomingMessage {
    /// Unique inside its chat and always present (0 for ephemeral
    /// messages). Checked 2026-11-27 against
    /// core.telegram.org/bots/api#message.
    pub message_id: i64,
    pub chat: Chat,
    pub from: Option<User>,
    /// The chat a message was sent on behalf of: the group itself for its
    /// anonymous admins, or a linked channel whose post was forwarded into
    /// its discussion group. `from` then holds a placeholder user, the same
    /// one in every such chat. Checked 2026-12-18 against
    /// core.telegram.org/bots/api#message.
    pub sender_chat: Option<Chat>,
    pub date: i64,
    pub text: Option<String>,
    pub caption: Option<String>,
    /// A message sent with `sendRichMessage`, as tellm's replies are: its
    /// content arrives only here, never as `text`.
    pub rich_message: Option<RichMessage>,
    pub photo: Option<Vec<PhotoSize>>,
    /// Any other file, a GIF included: Telegram repeats an `animation` here.
    /// Checked 2026-12-22, like the four below, against
    /// core.telegram.org/bots/api#message.
    pub document: Option<Document>,
    pub voice: Option<Document>,
    pub audio: Option<Document>,
    pub video: Option<Document>,
    /// A round video message.
    pub video_note: Option<Document>,
    #[serde(flatten)]
    pub other: Option<OtherContent>,
    /// Shared by the items of one album. Telegram delivers an album (2-10
    /// photos or files sent together) as one message per item, and a
    /// caption arrives on the item it was written for, usually the first.
    /// Checked 2026-11-27 against core.telegram.org/bots/api#message and
    /// #sendmediagroup.
    pub media_group_id: Option<String>,
    /// The message this one replies to, in the same chat and thread; it
    /// carries no `reply_to_message` of its own. Checked 2026-11-28 against
    /// core.telegram.org/bots/api#message.
    pub reply_to_message: Option<Box<IncomingMessage>>,
    /// The message this one replies to when that is in another chat or forum
    /// topic, as far as Telegram shows it: its author and its photo or file.
    /// See [`Self::replied_to`].
    #[serde(default, deserialize_with = "external_reply")]
    pub external_reply: Option<Box<IncomingMessage>>,
    /// The part of the replied-to message that the reply quotes.
    pub quote: Option<TextQuote>,
    /// The message is a reply to a story.
    pub reply_to_story: Option<IgnoredAny>,
    /// A service message: members added to the group (the bot may be one).
    /// Bots get service messages whatever their privacy mode. Checked
    /// 2026-11-28 against core.telegram.org/bots/api#message and
    /// core.telegram.org/bots/features#privacy-mode.
    #[serde(default)]
    pub new_chat_members: Vec<User>,
    /// Service messages for a group that became a supergroup with a new id:
    /// the old chat gets `migrate_to_chat_id`, the new one
    /// `migrate_from_chat_id`. Checked 2026-11-28 against
    /// core.telegram.org/bots/api#message.
    pub migrate_to_chat_id: Option<i64>,
    pub migrate_from_chat_id: Option<i64>,
    /// The forum topic the message belongs to, when `is_topic_message` is
    /// set; other threads (such as replies) carry an id too. Checked
    /// 2026-11-28 against core.telegram.org/bots/api#message.
    pub message_thread_id: Option<i64>,
    #[serde(default)]
    pub is_topic_message: bool,
    /// Not from Telegram: the album's other items, in order, once tellm has
    /// gathered an album into its first message.
    #[serde(skip)]
    pub album: Vec<IncomingMessage>,
    /// Not from Telegram: how many messages tellm joined into `text`
    /// because a Telegram app split a long text into them, or 0 when the
    /// text arrived as one message.
    #[serde(skip)]
    pub split_parts: usize,
    /// Not from Telegram: set when tellm queued a button press as a message
    /// carrying the button's command, to the callback query's id, which the
    /// press must be answered with. `message_id` is then the id of the
    /// message the button is under.
    #[serde(skip)]
    pub button_press: Option<String>,
}

/// What a message can hold besides text and files. tellm sends none of it to
/// a model and only says so. Checked 2026-12-22 against
/// core.telegram.org/bots/api#message, where a venue is a location as well.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OtherContent {
    Checklist(IgnoredAny),
    Contact(IgnoredAny),
    Dice(IgnoredAny),
    Game(IgnoredAny),
    #[serde(alias = "giveaway_winners")]
    Giveaway(IgnoredAny),
    Invoice(IgnoredAny),
    Location(IgnoredAny),
    PaidMedia(IgnoredAny),
    Poll(IgnoredAny),
    Sticker(IgnoredAny),
    Story(IgnoredAny),
    Venue(IgnoredAny),
    Widget(IgnoredAny),
}

impl OtherContent {
    /// What it is called in the chat.
    pub fn name(self) -> &'static str {
        match self {
            Self::Checklist(_) => "checklist",
            Self::Contact(_) => "contact",
            Self::Dice(_) => "dice roll",
            Self::Game(_) => "game",
            Self::Giveaway(_) => "giveaway",
            Self::Invoice(_) => "invoice",
            Self::Location(_) | Self::Venue(_) => "location",
            Self::PaidMedia(_) => "paid post",
            Self::Poll(_) => "poll",
            Self::Sticker(_) => "sticker",
            Self::Story(_) => "story",
            Self::Widget(_) => "widget",
        }
    }
}

impl IncomingMessage {
    /// The Telegram user who sent the message, when Telegram says who. A
    /// message sent on behalf of a chat has none: its `from` is a
    /// placeholder that every such chat shares. A bot's message has none
    /// either.
    pub fn sender_user_id(&self) -> Option<i64> {
        if self.sender_chat.is_some() {
            return None;
        }
        self.from
            .as_ref()
            .filter(|user| !user.is_bot)
            .map(|user| user.id)
    }

    /// The message this one replies to, in this chat or another. In another
    /// one, all that is known of its text is what the reply quotes. In a
    /// topic or thread such a reply has a `reply_to_message` as well, the
    /// topic's first message, which nobody chose (checked 2026-12-22 against
    /// get_implicit_reply_to_message_id in
    /// github.com/tdlib/telegram-bot-api Client.cpp).
    pub fn replied_to(&self) -> Option<Cow<'_, IncomingMessage>> {
        let Some(external) = &self.external_reply else {
            return self.reply_to_message.as_deref().map(Cow::Borrowed);
        };
        let mut replied = external.as_ref().clone();
        replied.text = self.quote.as_ref().map(|quote| quote.text.clone());
        Some(Cow::Owned(replied))
    }

    /// The message of this chat that this one replies to. A reply to another
    /// chat or topic has none, whatever its `reply_to_message` says (see
    /// [`Self::replied_to`]).
    pub fn replied_to_here(&self) -> Option<&IncomingMessage> {
        self.reply_to_message
            .as_deref()
            .filter(|_| self.external_reply.is_none())
    }
}

/// Telegram's `ExternalReplyInfo`. Unlike in a message, a GIF and a live
/// photo come without the older `document` and `photo` beside them (checked
/// 2026-12-22 against core.telegram.org/bots/api#externalreplyinfo and
/// JsonExternalReplyInfo in github.com/tdlib/telegram-bot-api Client.cpp).
#[derive(Deserialize)]
struct ExternalReplyInfo {
    origin: MessageOrigin,
    photo: Option<Vec<PhotoSize>>,
    live_photo: Option<LivePhoto>,
    document: Option<Document>,
    animation: Option<Document>,
    voice: Option<Document>,
    audio: Option<Document>,
    video: Option<Document>,
    video_note: Option<Document>,
    #[serde(flatten)]
    other: Option<OtherContent>,
}

#[derive(Deserialize)]
struct LivePhoto {
    photo: Option<Vec<PhotoSize>>,
}

/// Checked 2026-12-22 against core.telegram.org/bots/api#messageorigin. A
/// type added later must not fail the update, which polling would fetch
/// again forever.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum MessageOrigin {
    User {
        sender_user: User,
    },
    HiddenUser {
        sender_user_name: Option<String>,
    },
    Chat {
        sender_chat: Chat,
    },
    Channel {
        chat: Chat,
    },
    #[serde(other)]
    Unknown,
}

fn external_reply<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Box<IncomingMessage>>, D::Error> {
    let Some(reply) = Option::<ExternalReplyInfo>::deserialize(deserializer)? else {
        return Ok(None);
    };
    // A placeholder bot, as Telegram itself puts in `from` for a chat.
    let named = |name: Option<String>| {
        name.filter(|name| !name.trim().is_empty())
            .map(|first_name| User {
                id: 0,
                is_bot: true,
                first_name,
                username: None,
                can_read_all_group_messages: None,
            })
    };
    Ok(Some(Box::new(IncomingMessage {
        from: match reply.origin {
            MessageOrigin::User { sender_user } => Some(sender_user),
            MessageOrigin::HiddenUser { sender_user_name } => named(sender_user_name),
            MessageOrigin::Chat { sender_chat: chat } | MessageOrigin::Channel { chat } => {
                named(chat.title)
            }
            MessageOrigin::Unknown => None,
        },
        photo: reply.photo.or(reply.live_photo.and_then(|live| live.photo)),
        document: reply.document.or(reply.animation),
        voice: reply.voice,
        audio: reply.audio,
        video: reply.video,
        video_note: reply.video_note,
        other: reply.other,
        ..IncomingMessage::default()
    })))
}

/// The quoted part of a message, as plain text. Of a rich message Telegram
/// sends the quote's `rich_texts`, and its `text` may be empty (checked
/// 2026-12-22 against core.telegram.org/bots/api#textquote).
#[derive(Debug, Clone, Deserialize)]
#[serde(from = "TextQuoteParts")]
pub struct TextQuote {
    pub text: String,
}

#[derive(Deserialize)]
struct TextQuoteParts {
    text: String,
    #[serde(default)]
    rich_texts: Vec<Value>,
}

impl From<TextQuoteParts> for TextQuote {
    fn from(quote: TextQuoteParts) -> Self {
        Self {
            text: if quote.text.is_empty() {
                joined(quote.rich_texts.iter().map(rich_text), "\n")
            } else {
                quote.text
            },
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Chat {
    pub id: i64,
    pub title: Option<String>,
}

impl Chat {
    /// Human label for console messages: group title when present, else id.
    pub fn label(&self) -> String {
        match &self.title {
            Some(title) => format!("'{title}' ({})", self.id),
            None => self.id.to_string(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct User {
    pub id: i64,
    pub is_bot: bool,
    pub first_name: String,
    pub username: Option<String>,
    /// Whether privacy mode is off, so the bot gets every group message.
    /// Only getMe's `BotFullInfo` has it (always present there); since Bot
    /// API 10.5 the `User` of a message sender no longer lists it, so it is
    /// `None` on those (checked 2026-12-12 against
    /// core.telegram.org/bots/api#botfullinfo and #user).
    #[serde(default)]
    pub can_read_all_group_messages: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PhotoSize {
    pub file_id: String,
    pub width: i64,
    pub height: i64,
    pub file_size: Option<i64>,
}

/// A file in a message. Telegram's document, voice, audio, video and video
/// note objects share these fields, except that a voice note has no name and
/// a video note neither a name nor a type (checked 2026-12-22 against
/// core.telegram.org/bots/api#document, #voice, #audio, #video, #videonote).
#[derive(Debug, Clone, Deserialize)]
pub struct Document {
    pub file_id: String,
    pub file_name: Option<String>,
    pub mime_type: Option<String>,
    pub file_size: Option<i64>,
}

/// A received rich message, as plain text. Telegram sends no markdown
/// source back, only `blocks`: a tree of blocks whose rich texts are a
/// string, an array of rich texts, or an object with a `type`, which most
/// kinds wrap around a `text` (checked 2026-12-21 against
/// core.telegram.org/bots/api#richmessage, #richblock and #richtext; the
/// Bot API server writes a rich message's content as `rich_message` alone,
/// without `text`, per JsonMessage::store in
/// github.com/tdlib/telegram-bot-api Client.cpp).
#[derive(Debug, Clone, Deserialize)]
#[serde(from = "RichMessageBlocks")]
pub struct RichMessage {
    /// The blocks' text, a blank line between blocks: list items each on a
    /// line after their label, table rows with ` | ` between visible cells,
    /// and a photo or file block by its caption alone. Dividers, buttons,
    /// maps and anchors show nothing.
    pub text: String,
}

#[derive(Deserialize)]
struct RichMessageBlocks {
    #[serde(default)]
    blocks: Vec<Value>,
}

impl From<RichMessageBlocks> for RichMessage {
    fn from(message: RichMessageBlocks) -> Self {
        Self {
            text: rich_blocks_text(&message.blocks, "\n\n"),
        }
    }
}

fn rich_blocks_text(blocks: &[Value], separator: &str) -> String {
    joined(blocks.iter().map(rich_block_text), separator)
}

/// One block's text, with the blocks nested in it (quotes, details,
/// collages, list items).
fn rich_block_text(block: &Value) -> String {
    let body = match block.get("type").and_then(Value::as_str) {
        Some("mathematical_expression") => plain_field(block, "expression"),
        Some("list") => joined(
            array_field(block, "items").map(|item| {
                let mut label = plain_field(item, "label");
                if item.get("has_checkbox").and_then(Value::as_bool) == Some(true) {
                    let checked = item.get("is_checked").and_then(Value::as_bool) == Some(true);
                    label.push_str(if checked { " [x]" } else { " [ ]" });
                }
                joined([label, blocks_field(item, "\n")], " ")
            }),
            "\n",
        ),
        Some("table") => joined(
            array_field(block, "cells")
                .filter_map(Value::as_array)
                .map(|row| {
                    // A cell without text is covered by another's span.
                    row.iter()
                        .filter_map(|cell| cell.get("text").map(rich_text))
                        .collect::<Vec<_>>()
                        .join(" | ")
                }),
            "\n",
        ),
        _ => joined(
            [
                rich_field(block, "summary"),
                rich_field(block, "text"),
                blocks_field(block, "\n\n"),
            ],
            "\n\n",
        ),
    };
    let caption = block.get("caption").map(caption_text).unwrap_or_default();
    joined([body, caption, rich_field(block, "credit")], "\n")
}

/// A caption: a rich text, or a media block's object of `text` and
/// `credit`.
fn caption_text(caption: &Value) -> String {
    match caption {
        Value::Object(fields) if !fields.contains_key("type") => joined(
            [rich_field(caption, "text"), rich_field(caption, "credit")],
            "\n",
        ),
        caption => rich_text(caption),
    }
}

fn rich_text(text: &Value) -> String {
    match text {
        Value::String(text) => text.clone(),
        Value::Array(texts) => texts.iter().map(rich_text).collect(),
        Value::Object(_) => match text.get("type").and_then(Value::as_str) {
            Some("custom_emoji") => plain_field(text, "alternative_text"),
            Some("mathematical_expression") => plain_field(text, "expression"),
            _ => rich_field(text, "text"),
        },
        _ => String::new(),
    }
}

fn rich_field(value: &Value, key: &str) -> String {
    value.get(key).map(rich_text).unwrap_or_default()
}

fn blocks_field(value: &Value, separator: &str) -> String {
    value
        .get("blocks")
        .and_then(Value::as_array)
        .map(|blocks| rich_blocks_text(blocks, separator))
        .unwrap_or_default()
}

fn plain_field(value: &Value, key: &str) -> String {
    value
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

fn array_field<'a>(value: &'a Value, key: &str) -> impl Iterator<Item = &'a Value> {
    value
        .get(key)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

/// The pieces that have any text, `separator` between them. Only blank
/// lines and trailing spaces are trimmed, so code keeps its indentation.
fn joined(pieces: impl IntoIterator<Item = String>, separator: &str) -> String {
    pieces
        .into_iter()
        .filter(|piece| !piece.trim().is_empty())
        .map(|piece| piece.trim_end().trim_start_matches('\n').to_string())
        .collect::<Vec<_>>()
        .join(separator)
}

/// Where a message goes: a chat, and the message in it that this one
/// answers, if any. A chat id alone converts into a target without a reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target {
    pub chat_id: i64,
    pub reply_to: Option<i64>,
}

impl Target {
    /// A message that answers `message_id` in the chat.
    pub fn reply(chat_id: i64, message_id: i64) -> Self {
        Self {
            chat_id,
            reply_to: Some(message_id),
        }
    }

    /// The same chat without the reply, for the messages that follow the
    /// first one of an answer.
    pub fn without_reply(self) -> Self {
        Self {
            reply_to: None,
            ..self
        }
    }

    /// The target's fields of a send request. The reply still goes out if
    /// the message it answers was deleted meanwhile. Checked 2026-11-28
    /// against core.telegram.org/bots/api#replyparameters.
    fn fields(self) -> serde_json::Map<String, Value> {
        let mut fields = serde_json::Map::new();
        fields.insert("chat_id".to_string(), json!(self.chat_id));
        if let Some(message_id) = self.reply_to {
            fields.insert(
                "reply_parameters".to_string(),
                json!({ "message_id": message_id, "allow_sending_without_reply": true }),
            );
        }
        fields
    }
}

impl From<i64> for Target {
    fn from(chat_id: i64) -> Self {
        Self {
            chat_id,
            reply_to: None,
        }
    }
}

#[derive(Clone)]
pub struct Telegram {
    token: String,
    http: reqwest::Client,
    api_base_url: String,
    file_base_url: String,
    request_timeout: Duration,
    max_flood_retries: usize,
    max_flood_wait: Duration,
    /// (chat id, topic id): what this client sends to that chat goes to the
    /// topic.
    topic: Option<(i64, i64)>,
    /// Optional watch channel whose change suppresses unstarted send attempts
    /// and sleeping 429 flood-control retries (e.g. after a terminal reset).
    retry_cancel: Option<tokio::sync::watch::Receiver<u64>>,
}

impl Telegram {
    pub fn new(token: impl Into<String>) -> Self {
        Self::with_base_urls(token, API_BASE_URL, FILE_BASE_URL)
    }

    pub fn with_base_urls(
        token: impl Into<String>,
        api_base_url: impl Into<String>,
        file_base_url: impl Into<String>,
    ) -> Self {
        Self::with_base_urls_and_timeout(
            token,
            api_base_url,
            file_base_url,
            TELEGRAM_REQUEST_TIMEOUT,
        )
    }

    pub fn with_base_urls_and_timeout(
        token: impl Into<String>,
        api_base_url: impl Into<String>,
        file_base_url: impl Into<String>,
        request_timeout: Duration,
    ) -> Self {
        Self {
            token: token.into(),
            http: reqwest::Client::builder()
                .connect_timeout(TELEGRAM_CONNECT_TIMEOUT.min(request_timeout))
                .timeout(request_timeout)
                .build()
                .expect("valid reqwest client configuration"),
            api_base_url: trim_trailing_slash(api_base_url.into()),
            file_base_url: trim_trailing_slash(file_base_url.into()),
            request_timeout,
            max_flood_retries: MAX_FLOOD_RETRIES,
            max_flood_wait: MAX_FLOOD_RETRY_WAIT,
            topic: None,
            retry_cancel: None,
        }
    }

    /// Override the bounded flood-control retry count and maximum single wait.
    pub fn with_flood_retry_limits(&self, max_retries: usize, max_wait: Duration) -> Self {
        Self {
            max_flood_retries: max_retries,
            max_flood_wait: max_wait,
            ..self.clone()
        }
    }

    /// Suppress unstarted send attempts and pending flood-control retries
    /// once `cancel` observes a new value.
    pub fn with_retry_cancel(&self, cancel: tokio::sync::watch::Receiver<u64>) -> Self {
        Self {
            retry_cancel: Some(cancel),
            ..self.clone()
        }
    }

    /// A client whose messages and chat actions for `chat_id` go to the
    /// forum topic `topic_id`, for answering a message sent in a topic.
    /// Checked 2026-11-28 against core.telegram.org/bots/api#sendmessage
    /// and #sendchataction (`message_thread_id`).
    pub fn in_topic(&self, chat_id: i64, topic_id: i64) -> Self {
        Self {
            topic: Some((chat_id, topic_id)),
            ..self.clone()
        }
    }

    /// A send request's fields for the target, with the topic when the
    /// target is this client's topic chat.
    fn target_fields(&self, target: Target) -> serde_json::Map<String, Value> {
        let mut fields = target.fields();
        if let Some((chat_id, topic_id)) = self.topic
            && chat_id == target.chat_id
        {
            fields.insert("message_thread_id".to_string(), json!(topic_id));
        }
        fields
    }

    /// A send request: the target's fields plus the method's own.
    fn payload(&self, target: Target, rest: Value) -> Value {
        let mut payload = self.target_fields(target);
        if let Value::Object(rest) = rest {
            payload.extend(rest);
        }
        Value::Object(payload)
    }

    /// Long-poll for updates. `timeout_s` stays modest so terminal controls
    /// remain responsive (same trade-off as the Python runtime).
    pub async fn get_updates(
        &self,
        offset: i64,
        timeout_s: u32,
    ) -> Result<Vec<Update>, TelegramError> {
        // Checked 2026-07-04 against core.telegram.org/bots/api#getupdates.
        self.post_json_with_timeout(
            "getUpdates",
            &json!({
                "offset": offset,
                "timeout": timeout_s,
                "allowed_updates": ["message", "my_chat_member", "callback_query"],
            }),
            Duration::from_secs(u64::from(timeout_s)) + TELEGRAM_LONG_POLL_GRACE,
        )
        .await
    }

    /// Validate the bot token and fetch bot metadata.
    pub async fn get_me(&self) -> Result<User, TelegramError> {
        // getMe returns a BotFullInfo, whose id, is_bot, first_name,
        // username and can_read_all_group_messages carry the names and
        // types `User` reads (checked 2026-12-12 against
        // core.telegram.org/bots/api#getme and #botfullinfo, Bot API 10.5).
        self.post_json("getMe", &json!({})).await
    }

    /// Delivers Markdown text via the rich → HTML → plain fallback chain,
    /// chunked. Only the first message of a long text carries the target's
    /// reply. No format shows a link preview or lets the text add buttons or
    /// media.
    pub async fn send_message(
        &self,
        target: impl Into<Target>,
        text: &str,
    ) -> Result<(), TelegramError> {
        self.send_message_tracked(target, text, |_| {}).await
    }

    /// Like `send_message`, reporting the id of each delivered chunk so a
    /// later reply can be attributed to the model that actually wrote it.
    pub async fn send_message_tracked(
        &self,
        target: impl Into<Target>,
        text: &str,
        mut delivered: impl FnMut(i64),
    ) -> Result<(), TelegramError> {
        // Checked 2026-12-28 against core.telegram.org/bots/api#sendrichmessage,
        // #sendmessage and #message. Zero is not a usable message id.
        let mut record = |message: Value| {
            if let Some(id) = message["message_id"].as_i64().filter(|id| *id > 0) {
                delivered(id);
            }
        };
        let mut target = target.into();
        let text = text.trim();
        let text = if text.is_empty() {
            "(empty response)"
        } else {
            text
        };

        let mut sent_any_chunk = false;
        for part in rich::rich_parts(text, RICH_CHUNK_SIZE) {
            // Checked 2026-12-22 against core.telegram.org/bots/api#sendrichmessage
            // and #inputrichmessage; it has no link_preview_options and shows
            // no previews. reply_parameters checked 2026-11-28 on the same page.
            let payload =
                self.payload(target, json!({ "rich_message": { "blocks": part.blocks } }));
            let result = self
                .retry_on_flood("sendRichMessage", || {
                    self.post_json::<Value>("sendRichMessage", &payload)
                })
                .await;

            match result {
                Ok(message) => {
                    record(message);
                    sent_any_chunk = true;
                }
                Err(error) if should_fallback_from_rich_message_error(&error) => {
                    for legacy_part in chunk_text(&part.source, TEXT_CHUNK_SIZE) {
                        let message = self
                            .send_legacy_message_part(target, &legacy_part)
                            .await
                            .map_err(|error| wrap_partial_delivery(error, sent_any_chunk))?;
                        record(message);
                        sent_any_chunk = true;
                        target = target.without_reply();
                    }
                }
                Err(error) => return Err(wrap_partial_delivery(error, sent_any_chunk)),
            }
            target = target.without_reply();
        }

        Ok(())
    }

    /// Send one bounded message literally, without Markdown or buttons.
    /// The caller keeps the text within the single-message limit. Returns
    /// the message's id, so it can be edited later.
    pub async fn send_plain_message(
        &self,
        target: impl Into<Target>,
        text: &str,
    ) -> Result<Option<i64>, TelegramError> {
        let message = self.send_plain_part(target.into(), text).await?;
        Ok(message.get("message_id").and_then(Value::as_i64))
    }

    /// Replace the text of one of the bot's messages, sent literally, and
    /// the buttons under it. No rows removes them. Nobody is notified of an
    /// edit. One that changes nothing succeeds. Checked 2026-12-31 against
    /// core.telegram.org/bots/api#editmessagetext.
    pub async fn edit_plain_message(
        &self,
        chat_id: i64,
        message_id: i64,
        text: &str,
        rows: &[Vec<Button>],
    ) -> Result<(), TelegramError> {
        let payload = json!({
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
            "link_preview_options": no_link_preview(),
            "reply_markup": inline_keyboard(rows),
        });
        let edited = self
            .retry_on_flood("editMessageText", || {
                self.post_json::<Value>("editMessageText", &payload)
            })
            .await;
        match edited {
            Err(TelegramError::Api {
                code: 400,
                description,
                ..
            }) if description.contains("message is not modified") => Ok(()),
            other => other.map(|_| ()),
        }
    }

    /// Send text with rows of buttons under it, as a plain `sendMessage` so
    /// normal rich-message delivery keeps its fallback semantics. Returns
    /// `Ok(Some(message_id))` when the inline keyboard message was accepted,
    /// or `Ok(None)` when Telegram refused the buttons and the text fallback
    /// was sent instead (with each button's command on its own line).
    pub async fn send_buttons(
        &self,
        target: impl Into<Target>,
        text: &str,
        rows: &[Vec<Button>],
    ) -> Result<Option<i64>, TelegramError> {
        let fallback = buttons_fallback_text(text, rows);
        self.send_buttons_with_fallback(target, text, rows, &fallback)
            .await
    }

    /// Like [`Self::send_buttons`], but sends `fallback_text` instead of a
    /// generated list of button commands if Telegram refuses the inline
    /// keyboard.
    pub async fn send_buttons_with_fallback(
        &self,
        target: impl Into<Target>,
        text: &str,
        rows: &[Vec<Button>],
        fallback_text: &str,
    ) -> Result<Option<i64>, TelegramError> {
        let target = target.into();
        // Checked 2026-11-28 against core.telegram.org/bots/api#sendmessage,
        // #inlinekeyboardmarkup and #inlinekeyboardbutton; rechecked
        // 2026-12-21 that sendMessage returns a Message with integer
        // message_id.
        let payload = self.payload(
            target,
            json!({
                "text": text,
                "link_preview_options": no_link_preview(),
                "reply_markup": inline_keyboard(rows),
            }),
        );
        let sent = self
            .retry_on_flood("sendMessage", || {
                self.post_json::<Value>("sendMessage", &payload)
            })
            .await;
        match sent {
            Ok(message) => Ok(message.get("message_id").and_then(Value::as_i64)),
            Err(error) if should_fallback_from_markup_error(&error) => {
                log::warn!(
                    target: "tellm::telegram",
                    "buttons failed; sending text fallback error=\"{error}\""
                );
                self.send_message(target, fallback_text).await?;
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Send text that asks for a reply: Telegram opens its reply interface
    /// to the message. As a plain `sendMessage`, the text arrives exactly as
    /// given.
    ///
    /// Without `rows`, the prompt is a `ForceReply` with `placeholder` (cut
    /// to 64 characters) in the input field, and when the message answers
    /// one (`target.reply_to`), only that message's sender gets the reply
    /// interface (`selective`), so in a group it opens for the person who
    /// asked. With `rows`, the buttons go under the prompt and the inline
    /// keyboard itself asks for the reply (`force_reply`), which carries no
    /// placeholder and can't single anyone out; if Telegram refuses that,
    /// the prompt goes out without its buttons. If it refuses the prompt
    /// too, the text goes out as a normal message, which can still be
    /// replied to. Returns the message's id when it carries the buttons.
    pub async fn send_prompt(
        &self,
        target: impl Into<Target>,
        text: &str,
        placeholder: &str,
        rows: &[Vec<Button>],
    ) -> Result<Option<i64>, TelegramError> {
        let target = target.into();
        // Checked 2026-11-29 against core.telegram.org/bots/api#forcereply,
        // #inlinekeyboardmarkup (force_reply, added in Bot API 10.3) and
        // #sendmessage.
        let mut force_reply = json!({
            "force_reply": true,
            "input_field_placeholder": cut_to_chars(placeholder, 64),
        });
        if target.reply_to.is_some() {
            force_reply["selective"] = json!(true);
        }
        let mut markups = Vec::new();
        if !rows.is_empty() {
            let mut keyboard = inline_keyboard(rows);
            keyboard["force_reply"] = json!(true);
            markups.push(keyboard);
        }
        markups.push(force_reply);
        for markup in markups {
            let payload = self.payload(
                target,
                json!({
                    "text": text,
                    "link_preview_options": no_link_preview(),
                    "reply_markup": markup,
                }),
            );
            let sent = self
                .retry_on_flood("sendMessage", || {
                    self.post_json::<Value>("sendMessage", &payload)
                })
                .await;
            match sent {
                Ok(message) => {
                    let has_buttons = payload["reply_markup"].get("inline_keyboard").is_some();
                    return Ok(message["message_id"].as_i64().filter(|_| has_buttons));
                }
                Err(error) if should_fallback_from_markup_error(&error) => log::warn!(
                    target: "tellm::telegram",
                    "reply prompt refused; trying a plainer one error=\"{error}\""
                ),
                Err(error) => return Err(error),
            }
        }
        self.send_message(target, text).await?;
        Ok(None)
    }

    /// Send a model picker: a button per model, two to a row, each standing
    /// for `/model KEY`, with the room's current model checked. A key too
    /// long for a button's data is left out. Returns what
    /// [`Self::send_buttons`] does.
    pub async fn send_model_picker(
        &self,
        target: impl Into<Target>,
        text: &str,
        model_keys: &[String],
        current: Option<&str>,
    ) -> Result<Option<i64>, TelegramError> {
        let rows = model_picker_rows(model_keys, current);
        if rows.is_empty() {
            return Err(TelegramError::EmptyModelPicker);
        }
        self.send_buttons(target, text, &rows).await
    }

    /// Replace the buttons under one of the bot's messages; no rows removes
    /// them. Checked 2026-11-28 against
    /// core.telegram.org/bots/api#editmessagereplymarkup.
    pub async fn edit_buttons(
        &self,
        chat_id: i64,
        message_id: i64,
        rows: &[Vec<Button>],
    ) -> Result<(), TelegramError> {
        self.post_json::<Value>(
            "editMessageReplyMarkup",
            &json!({
                "chat_id": chat_id,
                "message_id": message_id,
                "reply_markup": inline_keyboard(rows),
            }),
        )
        .await?;
        Ok(())
    }

    /// Answer a button press, which stops its loading indicator. `text`
    /// shows briefly at the top of the chat, or in a dialog with `alert`;
    /// only the person who pressed sees it. Telegram allows 200 characters,
    /// so a longer text is cut. Checked 2026-11-28 against
    /// core.telegram.org/bots/api#answercallbackquery.
    pub async fn answer_button(
        &self,
        query_id: &str,
        text: Option<&str>,
        alert: bool,
    ) -> Result<(), TelegramError> {
        let mut payload = json!({ "callback_query_id": query_id });
        if let Some(text) = text {
            payload["text"] = json!(cut_to_chars(text, 200));
            payload["show_alert"] = json!(alert);
        }
        self.post_json::<Value>("answerCallbackQuery", &payload)
            .await?;
        Ok(())
    }

    /// Set the command menu for a scope: (name without the slash,
    /// description) pairs. No commands deletes the scope's list, so a wider
    /// scope's shows instead. Checked 2026-11-28 against
    /// core.telegram.org/bots/api#setmycommands and #deletemycommands.
    pub async fn set_commands(
        &self,
        scope: CommandScope,
        commands: &[(String, String)],
    ) -> Result<(), TelegramError> {
        if commands.is_empty() {
            self.post_json::<Value>("deleteMyCommands", &json!({ "scope": scope.json() }))
                .await?;
            return Ok(());
        }
        let commands = commands
            .iter()
            .map(|(command, description)| json!({ "command": command, "description": description }))
            .collect::<Vec<_>>();
        self.post_json::<Value>(
            "setMyCommands",
            &json!({ "commands": commands, "scope": scope.json() }),
        )
        .await?;
        Ok(())
    }

    /// Leave a group. Checked 2026-11-28 against
    /// core.telegram.org/bots/api#leavechat.
    pub async fn leave_chat(&self, chat_id: i64) -> Result<(), TelegramError> {
        self.post_json::<Value>("leaveChat", &json!({ "chat_id": chat_id }))
            .await?;
        Ok(())
    }

    pub async fn send_chat_action(&self, chat_id: i64) -> Result<(), TelegramError> {
        // Checked 2026-07-04 against core.telegram.org/bots/api#sendchataction.
        self.post_json::<Value>(
            "sendChatAction",
            &self.payload(Target::from(chat_id), json!({ "action": "typing" })),
        )
        .await?;
        Ok(())
    }

    pub async fn send_photo(
        &self,
        target: impl Into<Target>,
        image_bytes: Vec<u8>,
        media_type: &str,
    ) -> Result<(), TelegramError> {
        let target = target.into();
        // Checked 2026-07-10 against core.telegram.org/bots/api#sendphoto and
        // #sending-files. The whitelist also prevents caller-controlled MIME
        // values from entering multipart headers.
        let media_type = PhotoMediaType::parse(media_type)?;
        self.upload(
            target,
            "sendPhoto",
            "photo",
            media_type.filename(),
            media_type.content_type(),
            image_bytes,
        )
        .await
    }

    /// Upload generated text without opening a file or interpreting its contents.
    pub async fn send_text_document(
        &self,
        target: impl Into<Target>,
        filename: &'static str,
        text: String,
    ) -> Result<(), TelegramError> {
        // Checked 2026-12-30 against core.telegram.org/bots/api#senddocument
        // and #sending-files. Use one multipart upload with a fixed local name.
        const LIMIT: usize = 50_000_000;
        if text.len() > LIMIT {
            return Err(TelegramError::FileTooLarge {
                size: text.len(),
                max_bytes: LIMIT,
            });
        }
        self.upload(
            target.into(),
            "sendDocument",
            "document",
            filename,
            "text/plain",
            text.into_bytes(),
        )
        .await
    }

    async fn upload(
        &self,
        target: Target,
        method: &'static str,
        field: &'static str,
        filename: &'static str,
        content_type: &'static str,
        bytes: Vec<u8>,
    ) -> Result<(), TelegramError> {
        let fields = self.target_fields(target);
        self.retry_on_flood(method, || {
            let bytes = bytes.clone();
            let fields = fields.clone();
            async move {
                let part = Part::bytes(bytes)
                    .file_name(filename)
                    .mime_str(content_type)
                    .map_err(|error| self.http_error(error))?;
                let mut form = Form::new();
                for (name, value) in fields {
                    let value = match value {
                        Value::String(text) => text,
                        other => other.to_string(),
                    };
                    form = form.text(name, value);
                }
                let form = form.part(field, part);
                self.post_multipart::<Value>(method, form).await?;
                Ok(())
            }
        })
        .await
    }

    /// Fetch a user-sent file of any kind for native passthrough to the
    /// provider.
    pub async fn get_file_bytes(
        &self,
        file_id: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, TelegramError> {
        // Checked 2026-07-04 against core.telegram.org/bots/api#getfile.
        let file: TelegramFile = self
            .post_json("getFile", &json!({ "file_id": file_id }))
            .await?;
        let file_path = file.file_path.ok_or(TelegramError::MissingFilePath)?;
        let url = format!(
            "{}/bot{}/{}",
            self.file_base_url,
            self.token,
            file_path.trim_start_matches('/')
        );
        let mut response = self
            .http
            .get(url)
            .send()
            .await
            .map_err(|error| self.http_error(error))?;
        let status = response.status();
        if let Some(size) = response.content_length() {
            let size = usize::try_from(size).unwrap_or(usize::MAX);
            if size > max_bytes {
                return Err(TelegramError::FileTooLarge { size, max_bytes });
            }
        }

        let initial_capacity = response
            .content_length()
            .and_then(|size| usize::try_from(size).ok())
            .unwrap_or(0)
            .min(max_bytes);
        let mut bytes = Vec::with_capacity(initial_capacity);
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| self.http_error(error))?
        {
            let size = bytes.len().saturating_add(chunk.len());
            if size > max_bytes {
                return Err(TelegramError::FileTooLarge { size, max_bytes });
            }
            bytes.extend_from_slice(&chunk);
        }
        if !status.is_success() {
            return Err(TelegramError::Api {
                code: i64::from(status.as_u16()),
                description: self.sanitize_error_text(&String::from_utf8_lossy(&bytes)),
                retry_after: None,
            });
        }
        Ok(bytes)
    }

    async fn send_legacy_message_part(
        &self,
        target: Target,
        part: &str,
    ) -> Result<Value, TelegramError> {
        // Checked 2026-07-04 against core.telegram.org/bots/api#sendmessage and
        // LinkPreviewOptions on the same page.
        let html_payload = self.payload(
            target,
            json!({
                "text": markdown_to_html(part),
                "parse_mode": "HTML",
                "link_preview_options": no_link_preview(),
            }),
        );
        let html_result = self
            .retry_on_flood("sendMessage", || {
                self.post_json::<Value>("sendMessage", &html_payload)
            })
            .await;

        match html_result {
            Ok(message) => Ok(message),
            Err(error) if should_fallback_from_html_message_error(&error) => {
                self.send_plain_part(target, part).await
            }
            Err(error) => Err(error),
        }
    }

    async fn send_plain_part(&self, target: Target, part: &str) -> Result<Value, TelegramError> {
        // Checked 2026-12-31 against core.telegram.org/bots/api#sendmessage.
        let payload = self.payload(
            target,
            json!({ "text": part, "link_preview_options": no_link_preview() }),
        );
        self.retry_on_flood("sendMessage", || {
            self.post_json::<Value>("sendMessage", &payload)
        })
        .await
    }

    fn is_retry_suppressed(&self) -> bool {
        self.retry_cancel
            .as_ref()
            .is_some_and(|rx| matches!(rx.has_changed(), Ok(true)))
    }

    async fn sleep_unless_suppressed(&self, wait: Duration) -> bool {
        let Some(mut cancel_rx) = self.retry_cancel.clone() else {
            tokio::time::sleep(wait).await;
            return true;
        };
        if matches!(cancel_rx.has_changed(), Ok(true)) {
            return false;
        }
        tokio::select! {
            biased;
            changed = cancel_rx.changed() => {
                match changed {
                    Ok(()) => false,
                    // Sender dropped without signalling a reset: finish the wait.
                    Err(_) => {
                        tokio::time::sleep(wait).await;
                        true
                    }
                }
            }
            _ = tokio::time::sleep(wait) => !matches!(cancel_rx.has_changed(), Ok(true)),
        }
    }

    /// Retries a single rejected send part when Telegram replies with explicit
    /// HTTP 429 flood control and a bounded `parameters.retry_after`. Sleeps
    /// with `tokio::time::sleep`, so cancelling or aborting the caller drops
    /// the retry immediately; an optional `retry_cancel` watch also suppresses
    /// unstarted attempts and sleeping retries promptly (for example on a
    /// terminal history reset).
    async fn retry_on_flood<T, F, Fut>(&self, method: &str, mut send: F) -> Result<T, TelegramError>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<T, TelegramError>>,
    {
        let mut attempt = 0;
        loop {
            if self.is_retry_suppressed() {
                return Err(TelegramError::RetrySuppressed);
            }
            match send().await {
                Ok(value) => return Ok(value),
                Err(error) => {
                    if let Some(wait) = error.retry_after()
                        && wait <= self.max_flood_wait
                        && attempt < self.max_flood_retries
                    {
                        attempt += 1;
                        log::warn!(
                            target: "tellm::telegram",
                            "flood control; retrying part method={method} attempt={attempt}/{} wait={}s",
                            self.max_flood_retries,
                            wait.as_secs()
                        );
                        if !self.sleep_unless_suppressed(wait).await {
                            log::info!(
                                target: "tellm::telegram",
                                "flood control retry suppressed method={method} attempt={attempt}/{}",
                                self.max_flood_retries
                            );
                            return Err(TelegramError::RetrySuppressed);
                        }
                        continue;
                    }
                    return Err(error);
                }
            }
        }
    }

    async fn post_json<T: DeserializeOwned>(
        &self,
        method: &str,
        payload: &impl Serialize,
    ) -> Result<T, TelegramError> {
        self.post_json_with_timeout(method, payload, self.request_timeout)
            .await
    }

    async fn post_json_with_timeout<T: DeserializeOwned>(
        &self,
        method: &str,
        payload: &impl Serialize,
        timeout: Duration,
    ) -> Result<T, TelegramError> {
        let response = self
            .http
            .post(self.method_url(method))
            .json(payload)
            .timeout(timeout)
            .send()
            .await
            .map_err(|error| self.http_error(error))?;
        self.parse_api_response(method, response).await
    }

    async fn post_multipart<T: DeserializeOwned>(
        &self,
        method: &str,
        form: Form,
    ) -> Result<T, TelegramError> {
        let response = self
            .http
            .post(self.method_url(method))
            .multipart(form)
            .timeout(self.request_timeout)
            .send()
            .await
            .map_err(|error| self.http_error(error))?;
        self.parse_api_response(method, response).await
    }

    async fn parse_api_response<T: DeserializeOwned>(
        &self,
        method: &str,
        response: reqwest::Response,
    ) -> Result<T, TelegramError> {
        // Checked 2026-12-21 against core.telegram.org/bots/api#making-requests
        // and #responseparameters: Telegram returns non-2xx HTTP responses
        // (400, 401, 404, 409, 429, ...) with a JSON object carrying
        // `error_code`, `description`, and optional `parameters.retry_after`.
        let status = response.status();
        let header_retry_after = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse::<u64>().ok());
        let text = response
            .text()
            .await
            .map_err(|error| self.http_error(error))?;
        if !status.is_success() {
            if let Ok(parsed) = serde_json::from_str::<ApiResponse<Value>>(&text)
                && (parsed.description.is_some() || parsed.error_code.is_some())
            {
                let code = parsed.error_code.unwrap_or(i64::from(status.as_u16()));
                let description = parsed
                    .description
                    .unwrap_or_else(|| format!("HTTP status from {method}"));
                let retry_after = parsed
                    .parameters
                    .and_then(|params| params.retry_after)
                    .or(header_retry_after)
                    .map(Duration::from_secs);
                return Err(TelegramError::Api {
                    code,
                    description: self.sanitize_error_text(&description),
                    retry_after,
                });
            }
            return Err(TelegramError::Api {
                code: i64::from(status.as_u16()),
                description: self
                    .sanitize_error_text(&format!("HTTP status from {method}: {text}")),
                retry_after: header_retry_after.map(Duration::from_secs),
            });
        }

        let response: ApiResponse<T> = serde_json::from_str(&text).map_err(|error| {
            TelegramError::InvalidResponse(
                self.sanitize_error_text(&format!("{method}: non-JSON or malformed JSON: {error}")),
            )
        })?;

        if response.ok {
            response.result.ok_or_else(|| {
                TelegramError::InvalidResponse(
                    self.sanitize_error_text(&format!("{method}: ok response missing result")),
                )
            })
        } else {
            let retry_after = response
                .parameters
                .and_then(|params| params.retry_after)
                .or(header_retry_after)
                .map(Duration::from_secs);
            Err(TelegramError::Api {
                code: response.error_code.unwrap_or(0),
                description: self.sanitize_error_text(
                    &response
                        .description
                        .unwrap_or_else(|| "unknown error".to_string()),
                ),
                retry_after,
            })
        }
    }

    fn http_error(&self, error: reqwest::Error) -> TelegramError {
        // reqwest attaches the request URL to transport and body errors. Bot
        // API URLs contain the authentication token, so discard the URL
        // before formatting and redact defensively before storing the error.
        TelegramError::Http(self.sanitize_error_text(&error.without_url().to_string()))
    }

    fn sanitize_error_text(&self, text: &str) -> String {
        if self.token.is_empty() {
            text.to_string()
        } else {
            text.replace(&self.token, "[REDACTED]")
        }
    }

    fn method_url(&self, method: &str) -> String {
        format!("{}/bot{}/{}", self.api_base_url, self.token, method)
    }
}

/// Keeps a `sendMessage` from fetching and showing the first page its text
/// links to. Checked 2026-12-22 against
/// core.telegram.org/bots/api#linkpreviewoptions.
fn no_link_preview() -> Value {
    json!({ "is_disabled": true })
}

fn inline_keyboard(rows: &[Vec<Button>]) -> Value {
    let rows = rows
        .iter()
        .map(|row| {
            row.iter()
                .map(|button| json!({ "text": button.label, "callback_data": button.data }))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    json!({ "inline_keyboard": rows })
}

fn buttons_fallback_text(text: &str, rows: &[Vec<Button>]) -> String {
    let commands = rows
        .iter()
        .flatten()
        .map(|button| format!("- {}", button.data))
        .collect::<Vec<_>>()
        .join("\n");
    format!("{text}\n\n{commands}")
}

/// The model picker's buttons, two to a row, the current model checked.
pub fn model_picker_rows(model_keys: &[String], current: Option<&str>) -> Vec<Vec<Button>> {
    let buttons = model_keys
        .iter()
        .map(|key| Button {
            label: if current == Some(key.as_str()) {
                format!("✓ {key}")
            } else {
                key.clone()
            },
            data: format!("/model {key}"),
        })
        .filter(|button| button.data.len() <= MAX_BUTTON_DATA)
        .collect::<Vec<_>>();
    buttons.chunks(2).map(<[Button]>::to_vec).collect()
}

/// The first `max` characters of `text`, ending in "…" when cut.
fn cut_to_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut cut: String = text.chars().take(max.saturating_sub(1)).collect();
    cut.push('…');
    cut
}

#[derive(Debug, Deserialize)]
struct ResponseParameters {
    retry_after: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ApiResponse<T> {
    ok: bool,
    result: Option<T>,
    error_code: Option<i64>,
    description: Option<String>,
    parameters: Option<ResponseParameters>,
}

#[derive(Debug, Deserialize)]
struct TelegramFile {
    file_path: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PhotoMediaType {
    Png,
    Jpeg,
    WebP,
}

impl PhotoMediaType {
    fn parse(value: &str) -> Result<Self, TelegramError> {
        match value {
            "image/png" => Ok(Self::Png),
            "image/jpeg" => Ok(Self::Jpeg),
            "image/webp" => Ok(Self::WebP),
            _ => Err(TelegramError::UnsupportedPhotoMediaType),
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::WebP => "image/webp",
        }
    }

    fn filename(self) -> &'static str {
        match self {
            Self::Png => "image.png",
            Self::Jpeg => "image.jpg",
            Self::WebP => "image.webp",
        }
    }
}

fn trim_trailing_slash(mut value: String) -> String {
    while value.ends_with('/') {
        value.pop();
    }
    value
}

/// A refused rich message goes out as HTML when an older self-hosted Bot API
/// server doesn't know the method (404), or for what is in it.
fn should_fallback_from_rich_message_error(error: &TelegramError) -> bool {
    matches!(
        error,
        TelegramError::Api {
            code: 400 | 404,
            ..
        }
    ) && should_fallback_from_rich_message_error_text(&error.to_string())
        || is_content_refusal(error)
}

/// Whether Telegram refused a message for what is in it, so the same text in
/// a plainer format can still arrive. The status doesn't tell: the Bot API
/// server also answers 400 for missing rights, a closed topic or an unknown
/// chat (`fail_query_with_error` in Client.cpp of
/// github.com/tdlib/telegram-bot-api), where sending again can't help. So the
/// description has to name the content and nothing about access. Its words
/// are those of that server and of the errors listed at
/// core.telegram.org/method/messages.sendMessage (checked 2026-12-22); an
/// unknown refusal is final.
fn is_content_refusal(error: &TelegramError) -> bool {
    const CONTENT: [&str; 17] = [
        "parse",
        "entit",
        "too long",
        "too_long",
        "message text is empty",
        "message_empty",
        "non-empty",
        "utf-8",
        "url",
        "web page",
        "webpage_",
        "media_",
        "rich",
        "block",
        "heading",
        "expression",
        "is unsupported",
    ];
    const ACCESS: [&str; 18] = [
        "forbidden",
        "restricted",
        "rights",
        "admin",
        "blocked",
        "banned",
        "chat",
        "channel",
        "peer",
        "user",
        "topic",
        "thread",
        // Client.cpp in tdlib/telegram-bot-api uses "message to be
        // replied" (checked 2026-12-26). "repl" also matches "replace".
        "reply",
        "replied",
        "replies",
        "business",
        "payment",
        "premium",
    ];
    let TelegramError::Api {
        code: 400,
        description,
        ..
    } = error
    else {
        return false;
    };
    let description = description.to_lowercase();
    let names = |words: &[&str]| words.iter().any(|word| description.contains(word));
    names(&CONTENT) && !names(&ACCESS)
}

fn should_fallback_from_rich_message_error_text(error_text: &str) -> bool {
    let error_text = error_text.to_lowercase();
    [
        "api error 404",
        "method not found",
        "can't parse",
        "cannot parse",
        "failed to parse",
        "can't find end",
        "unsupported start tag",
        "unsupported tag",
    ]
    .iter()
    .any(|marker| error_text.contains(marker))
}

fn should_fallback_from_html_message_error(error: &TelegramError) -> bool {
    matches!(error, TelegramError::Api { code: 400, .. })
        && should_fallback_from_html_message_error_text(&error.to_string())
        || is_content_refusal(error)
}

fn wrap_partial_delivery(error: TelegramError, sent_any_chunk: bool) -> TelegramError {
    if !sent_any_chunk || error.is_partial_delivery() || error.is_retry_suppressed() {
        error
    } else {
        TelegramError::PartialDelivery {
            source: Box::new(error),
        }
    }
}

/// Only an explicit HTTP 400 Bad Request whose description names the
/// keyboard/prompt markup should fall back to plainer text; rate limits
/// (429), ambiguous timeouts, 5xx errors, and unrelated 400s (e.g.
/// `PEER_ID_INVALID`, `topic is closed`, `chat not found`) must not.
/// Checked 2026-12-21 against core.telegram.org/bots/api#sendmessage,
/// #inlinekeyboardmarkup, #forcereply, and Bot API markup error shapes
/// (`REPLY_MARKUP_*`, `BUTTON_*`, keyboard parse errors, `force_reply`,
/// `input_field_placeholder`).
fn should_fallback_from_markup_error(error: &TelegramError) -> bool {
    match error {
        TelegramError::Api {
            code: 400,
            description,
            ..
        } => {
            let lower = description.to_ascii_lowercase();
            [
                "reply_markup",
                "reply markup",
                "keyboard",
                "button",
                "force_reply",
                "force reply",
                "input_field_placeholder",
            ]
            .iter()
            .any(|marker| lower.contains(marker))
        }
        _ => false,
    }
}

fn should_fallback_from_html_message_error_text(error_text: &str) -> bool {
    let error_text = error_text.to_lowercase();
    error_text.contains("parse entities") || error_text.contains("can't parse entities")
}

/// Split `text` into chunks of at most `chunk_size`, preferring to break at
/// newlines. Reference: `_chunk_text` in console-chat-gpt.
pub fn chunk_text(text: &str, chunk_size: usize) -> Vec<String> {
    assert!(chunk_size > 0, "chunk_size must be greater than zero");

    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= chunk_size {
        return vec![text.to_string()];
    }

    let mut chunks = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let mut end = (start + chunk_size).min(chars.len());
        if end < chars.len()
            && let Some(split) = (start..end).rev().find(|&idx| chars[idx] == '\n')
            && split > start
        {
            end = split + 1;
        }

        chunks.push(chars[start..end].iter().collect());
        start = end;
    }

    chunks
}

/// Convert a subset of model-emitted markdown to Telegram-safe HTML
/// (fenced code, inline code, bold, headings, links). Reference:
/// `_telegram_markdown_to_html` in console-chat-gpt.
pub fn markdown_to_html(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }

    let (without_fenced, fenced_blocks) = capture_fenced_blocks(text);
    let escaped_text = escape_html(&without_fenced);

    let lines = escaped_text
        .split('\n')
        .map(|line| {
            if let Some(heading) = markdown_heading(line) {
                format!("<b>{}</b>", heading.trim())
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>();

    let mut transformed = lines.join("\n");
    transformed = replace_links(&transformed);
    transformed = replace_delimited(&transformed, "**", "b");
    transformed = replace_delimited(&transformed, "__", "b");
    transformed = replace_delimited(&transformed, "`", "code");

    for (idx, block) in fenced_blocks.iter().enumerate() {
        let placeholder = format!("@@TG_CODEBLOCK_{idx}@@");
        transformed = transformed.replace(&placeholder, block);
    }

    transformed
}

fn capture_fenced_blocks(text: &str) -> (String, Vec<String>) {
    let mut output = String::with_capacity(text.len());
    let mut fenced_blocks = Vec::new();
    let mut search_start = 0;

    while let Some(open_relative) = text[search_start..].find("```") {
        let open = search_start + open_relative;
        let after_open = open + 3;

        let Some(content_start) = fenced_content_start(text, after_open) else {
            output.push_str(&text[search_start..open + 1]);
            search_start = open + 1;
            continue;
        };

        let Some(close_relative) = text[content_start..].find("```") else {
            output.push_str(&text[search_start..open + 1]);
            search_start = open + 1;
            continue;
        };

        let close = content_start + close_relative;
        output.push_str(&text[search_start..open]);
        let escaped = escape_html(text[content_start..close].trim_matches('\n'));
        let idx = fenced_blocks.len();
        fenced_blocks.push(format!("<pre><code>{escaped}</code></pre>"));
        output.push_str(&format!("@@TG_CODEBLOCK_{idx}@@"));
        search_start = close + 3;
    }

    output.push_str(&text[search_start..]);
    (output, fenced_blocks)
}

fn fenced_content_start(text: &str, after_open: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut idx = after_open;
    while idx < bytes.len() {
        match bytes[idx] {
            b'\n' => return Some(idx + 1),
            b'`' => return None,
            _ => idx += 1,
        }
    }
    None
}

fn escape_html(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&#x27;"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

fn markdown_heading(line: &str) -> Option<&str> {
    let mut idx = 0;
    for _ in 0..3 {
        let ch = line[idx..].chars().next()?;
        if !ch.is_whitespace() {
            break;
        }
        idx += ch.len_utf8();
    }

    let hash_start = idx;
    while idx < line.len() && line.as_bytes()[idx] == b'#' && idx - hash_start < 6 {
        idx += 1;
    }

    let hash_count = idx - hash_start;
    if hash_count == 0 {
        return None;
    }

    let mut whitespace_count = 0;
    let mut last_whitespace = idx;
    while idx < line.len() {
        let ch = line[idx..].chars().next()?;
        if !ch.is_whitespace() {
            break;
        }
        last_whitespace = idx;
        idx += ch.len_utf8();
        whitespace_count += 1;
    }

    if whitespace_count == 0 {
        return None;
    }

    if idx < line.len() {
        Some(&line[idx..])
    } else {
        Some(&line[last_whitespace..])
    }
}

fn replace_links(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut search_start = 0;

    while let Some(open_relative) = input[search_start..].find('[') {
        let open = search_start + open_relative;
        let label_start = open + 1;

        let Some(label_end_relative) = input[label_start..].find(']') else {
            output.push_str(&input[search_start..label_start]);
            search_start = label_start;
            continue;
        };

        let label_end = label_start + label_end_relative;
        if !input[label_end..].starts_with("](") {
            output.push_str(&input[search_start..label_start]);
            search_start = label_start;
            continue;
        }

        let url_start = label_end + 2;
        let Some(url_end_relative) = input[url_start..].find(')') else {
            output.push_str(&input[search_start..label_start]);
            search_start = label_start;
            continue;
        };

        let url_end = url_start + url_end_relative;
        let label = &input[label_start..label_end];
        let url = &input[url_start..url_end];

        if !label.is_empty()
            && !url.is_empty()
            && (url.starts_with("http://") || url.starts_with("https://"))
            && !url.chars().any(char::is_whitespace)
        {
            output.push_str(&input[search_start..open]);
            output.push_str(&format!("<a href=\"{url}\">{label}</a>"));
            search_start = url_end + 1;
        } else {
            output.push_str(&input[search_start..label_start]);
            search_start = label_start;
        }
    }

    output.push_str(&input[search_start..]);
    output
}

fn replace_delimited(input: &str, delimiter: &str, tag: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut search_start = 0;

    while let Some(open_relative) = input[search_start..].find(delimiter) {
        let open = search_start + open_relative;
        let content_start = open + delimiter.len();
        let content = &input[content_start..];
        let newline = content.find('\n');

        if let Some(close_relative) = content.find(delimiter)
            && close_relative > 0
            && newline.is_none_or(|newline| close_relative < newline)
        {
            let close = content_start + close_relative;
            output.push_str(&input[search_start..open]);
            output.push_str(&format!("<{tag}>{}</{tag}>", &input[content_start..close]));
            search_start = close + delimiter.len();
        } else {
            output.push_str(&input[search_start..content_start]);
            search_start = content_start;
        }
    }

    output.push_str(&input[search_start..]);
    output
}

#[cfg(test)]
mod fallback_golden_tests {
    use super::*;

    #[derive(Deserialize)]
    struct FallbackCase {
        name: String,
        classifier: String,
        input: String,
        expected: bool,
    }

    #[test]
    fn fallback_classification_matches_python_reference() {
        let cases: Vec<FallbackCase> =
            serde_json::from_str(include_str!("../tests/golden/fallback_classification.json"))
                .expect("fallback golden vectors must parse");
        assert!(cases.len() >= 20, "fallback vectors missing");

        let mut failures = Vec::new();
        for case in cases {
            let actual = match case.classifier.as_str() {
                "rich" => should_fallback_from_rich_message_error_text(&case.input),
                "html" => should_fallback_from_html_message_error_text(&case.input),
                classifier => panic!(
                    "case {} uses unknown fallback classifier {classifier}",
                    case.name
                ),
            };
            if actual != case.expected {
                failures.push(format!(
                    "case {}: expected {}, got {}",
                    case.name, case.expected, actual
                ));
            }
        }

        assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    }
}

#[cfg(test)]
mod sender_tests {
    use super::*;

    fn message(extra: serde_json::Value) -> IncomingMessage {
        let mut value = serde_json::json!({
            "message_id": 1,
            "date": 0,
            "chat": { "id": -5 },
            "from": { "id": 7, "is_bot": false, "first_name": "Ivo" },
        });
        value
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn only_a_person_writing_as_themselves_is_a_sender() {
        assert_eq!(message(serde_json::json!({})).sender_user_id(), Some(7));
        // An anonymous admin: the group in `sender_chat`, a placeholder in
        // `from`.
        let anonymous = message(serde_json::json!({
            "sender_chat": { "id": -5 },
            "from": { "id": 500, "is_bot": true, "first_name": "Group" },
        }));
        assert_eq!(anonymous.sender_user_id(), None);
        let bot = message(serde_json::json!({
            "from": { "id": 8, "is_bot": true, "first_name": "Other bot" },
        }));
        assert_eq!(bot.sender_user_id(), None);
    }
}

#[cfg(test)]
mod file_tests {
    use super::*;

    #[test]
    fn every_kind_of_file_is_read_with_what_telegram_says_about_it() {
        // The shapes of core.telegram.org/bots/api#voice, #audio, #video,
        // #videonote and #animation.
        let message = |content: Value| -> IncomingMessage {
            let mut message = json!({ "message_id": 1, "date": 0, "chat": { "id": 42 } });
            message
                .as_object_mut()
                .unwrap()
                .extend(content.as_object().unwrap().clone());
            serde_json::from_value(message).unwrap()
        };
        let voice = message(json!({ "voice": {
            "file_id": "v", "file_unique_id": "u", "duration": 3,
            "mime_type": "audio/ogg", "file_size": 9000
        } }));
        let voice = voice.voice.unwrap();
        assert_eq!(voice.file_id, "v");
        assert_eq!(voice.mime_type.as_deref(), Some("audio/ogg"));
        assert_eq!(voice.file_size, Some(9000));

        let audio = message(json!({ "audio": {
            "file_id": "a", "file_unique_id": "u", "duration": 200,
            "performer": "Ana", "title": "Song", "file_name": "song.mp3"
        } }));
        assert_eq!(audio.audio.unwrap().file_name.as_deref(), Some("song.mp3"));

        let video = message(json!({ "caption": "look", "video": {
            "file_id": "w", "file_unique_id": "u", "width": 1, "height": 1,
            "duration": 5, "file_name": "clip.mp4", "mime_type": "video/mp4"
        } }));
        assert_eq!(video.video.unwrap().file_name.as_deref(), Some("clip.mp4"));

        let round = message(json!({ "video_note": {
            "file_id": "r", "file_unique_id": "u", "length": 240, "duration": 5
        } }));
        assert_eq!(round.video_note.unwrap().file_id, "r");

        // A GIF arrives twice, the second time as a document.
        let gif = json!({
            "file_id": "g", "file_unique_id": "u", "width": 1, "height": 1,
            "duration": 1, "mime_type": "video/mp4"
        });
        let gif = message(json!({ "animation": gif, "document": gif }));
        assert_eq!(gif.document.unwrap().file_id, "g");
        assert!(gif.video.is_none());
        assert!(gif.other.is_none());
    }

    #[test]
    fn a_message_replied_to_in_another_chat_is_read_like_one_in_the_same_chat() {
        // The shapes of core.telegram.org/bots/api#externalreplyinfo,
        // #messageorigin and #textquote.
        let replied = |external_reply: Value| -> IncomingMessage {
            let message: IncomingMessage = serde_json::from_value(json!({
                "message_id": 1, "date": 0, "chat": { "id": 42 }, "text": "Sum it up",
                "external_reply": external_reply
            }))
            .unwrap();
            *message.external_reply.unwrap()
        };
        let user = json!({
            "type": "user", "date": 0,
            "sender_user": { "id": 8, "is_bot": false, "first_name": "Ivo" }
        });
        let report = replied(json!({
            "origin": user, "document": { "file_id": "d", "file_name": "report.pdf" }
        }));
        assert_eq!(report.sender_user_id(), Some(8));
        assert_eq!(report.document.unwrap().file_id, "d");

        // A GIF and a live photo have no second, older field here.
        let gif = replied(json!({ "origin": user, "animation": { "file_id": "g" } }));
        assert_eq!(gif.document.unwrap().file_id, "g");
        let live = replied(json!({ "origin": user, "live_photo": {
            "file_id": "v", "photo": [{ "file_id": "p", "width": 1, "height": 1 }]
        } }));
        assert_eq!(live.photo.unwrap()[0].file_id, "p");
        let poll = replied(json!({ "origin": user, "poll": { "question": "When?" } }));
        assert_eq!(poll.other.map(OtherContent::name), Some("poll"));

        for (origin, name) in [
            (
                json!({ "type": "hidden_user", "sender_user_name": "Mia" }),
                "Mia",
            ),
            (
                json!({ "type": "chat", "sender_chat": { "id": -5, "title": "Trip" } }),
                "Trip",
            ),
            (
                json!({ "type": "channel", "chat": { "id": -9, "title": "News" }, "message_id": 3 }),
                "News",
            ),
        ] {
            let message = replied(json!({ "origin": origin }));
            assert_eq!(message.from.as_ref().unwrap().first_name, name);
            assert_eq!(message.sender_user_id(), None, "{name} is no known user");
        }
        // A kind of author this version doesn't know must not stop polling.
        let unknown = replied(json!({ "origin": { "type": "later" } }));
        assert!(unknown.from.is_none());
        // Neither may a field that is there but empty.
        let nothing: IncomingMessage = serde_json::from_value(json!({
            "message_id": 1, "date": 0, "chat": { "id": 42 }, "external_reply": null
        }))
        .unwrap();
        assert!(nothing.external_reply.is_none());
        let nameless = replied(json!({
            "origin": { "type": "hidden_user", "sender_user_name": " " }
        }));
        assert!(nameless.from.is_none(), "a blank name names nobody");
    }

    #[test]
    fn a_quote_is_its_text_or_the_plain_text_of_its_rich_parts() {
        let quote = |quote: Value| -> String {
            let message: IncomingMessage = serde_json::from_value(json!({
                "message_id": 1, "date": 0, "chat": { "id": 42 }, "quote": quote
            }))
            .unwrap();
            message.quote.unwrap().text
        };
        assert_eq!(
            quote(json!({ "text": "Option B.", "position": 0 })),
            "Option B."
        );
        assert_eq!(
            quote(json!({ "text": "", "position": 0, "rich_texts": [
                ["Pick ", { "type": "bold", "text": "B" }], "It is cheaper."
            ] })),
            "Pick B\nIt is cheaper."
        );
    }

    #[test]
    fn content_that_is_neither_text_nor_a_file_is_named() {
        let other = |content: Value| {
            let mut message = json!({ "message_id": 1, "date": 0, "chat": { "id": 42 } });
            message
                .as_object_mut()
                .unwrap()
                .extend(content.as_object().unwrap().clone());
            let message: IncomingMessage = serde_json::from_value(message).unwrap();
            message.other.map(OtherContent::name)
        };
        let point = json!({ "latitude": 42.7, "longitude": 23.3 });
        for (content, expected) in [
            (json!({ "text": "hi" }), None),
            (json!({ "new_chat_title": "Trip" }), None),
            (
                json!({ "sticker": { "file_id": "s", "emoji": "👍" } }),
                Some("sticker"),
            ),
            (json!({ "poll": { "question": "When?" } }), Some("poll")),
            (
                json!({ "giveaway_winners": { "winner_count": 1 } }),
                Some("giveaway"),
            ),
            (json!({ "location": point }), Some("location")),
            (
                json!({ "location": point, "venue": { "location": point, "title": "NDK" } }),
                Some("location"),
            ),
            (
                json!({ "caption": "Unlock it", "paid_media": { "star_count": 5, "paid_media": [] } }),
                Some("paid post"),
            ),
        ] {
            assert_eq!(other(content.clone()), expected, "{content}");
        }
    }
}

#[cfg(test)]
mod rich_message_tests {
    use super::*;

    #[test]
    fn a_received_rich_message_reads_as_its_text_block_by_block() {
        // The shapes of core.telegram.org/bots/api#richblock and #richtext.
        let message: IncomingMessage = serde_json::from_value(json!({
            "message_id": 9,
            "date": 0,
            "chat": { "id": 42 },
            "from": { "id": 99, "is_bot": true, "first_name": "tellm" },
            "rich_message": { "blocks": [
                { "type": "heading", "size": 2, "text": "Options" },
                { "type": "paragraph", "text": [
                    "Pick ",
                    { "type": "bold", "text": { "type": "italic", "text": "B" } },
                    ", see ",
                    { "type": "url", "text": "the docs", "url": "https://example.com" },
                    " ",
                    { "type": "custom_emoji", "custom_emoji_id": "1", "alternative_text": "👍" },
                    "\nSecond line."
                ] },
                { "type": "divider" },
                { "type": "list", "items": [
                    { "label": "1.", "blocks": [{ "type": "paragraph", "text": "Cheap" }] },
                    { "label": "•", "has_checkbox": true, "is_checked": true,
                      "blocks": [{ "type": "paragraph", "text": "Fast" }] }
                ] },
                { "type": "pre", "language": "rust", "text": "    let x = 1;\n" },
                { "type": "blockquote",
                  "blocks": [{ "type": "paragraph", "text": "Quoted." }],
                  "credit": "Ana" },
                { "type": "table", "caption": "Prices", "cells": [
                    [{ "text": "Plan", "is_header": true, "colspan": 2 }, {}],
                    [{ "text": "B" }, { "text": { "type": "mathematical_expression", "expression": "x^2" } }]
                ] },
                { "type": "photo", "photo": [], "caption": { "text": "A chart", "credit": "Ivo" } },
                { "type": "buttons", "buttons": [{ "text": "Open" }] },
                { "type": "paragraph", "text": "Cost ≈ $0.010 · this chat ≈ $0.020" }
            ] }
        }))
        .unwrap();

        assert_eq!(message.text, None);
        assert_eq!(
            message.rich_message.unwrap().text,
            "Options\n\n\
             Pick B, see the docs 👍\nSecond line.\n\n\
             1. Cheap\n• [x] Fast\n\n    let x = 1;\n\n\
             Quoted.\nAna\n\n\
             Plan\nB | x^2\nPrices\n\n\
             A chart\nIvo\n\n\
             Cost ≈ $0.010 · this chat ≈ $0.020"
        );
    }
}
