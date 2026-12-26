//! Configuration and secret storage.
//!
//! Non-secrets live in a human-editable `tellm/config.toml` below the
//! platform configuration directory returned by `dirs::config_dir()` (for
//! example, XDG config on Linux and `~/Library/Application Support` on
//! macOS).
//!
//! Secrets (bot token, API keys) never enter `config.toml`. Target design:
//! OS keychain via `keyring-core` with direct platform-store registration
//! (Apple native keychain, Windows native, or zbus Secret Service; checked
//! 2026-07-05 against keyring 4.1.3's broken `v1` wrapper), falling back to a
//! `0600` credentials file for headless hosts, with env-var overrides.
//! Encrypting a file with a key stored on the same disk is theater — we
//! don't do it.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

use serde::de::{self, IntoDeserializer};
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use tellm_core::ThinkingLevel;

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("config parse error: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("config serialize error: {0}")]
    Serialize(#[from] toml::ser::Error),
    #[error("no config directory available on this platform")]
    NoConfigDir,
    #[error("invalid config:\n{}", .0.join("\n"))]
    Invalid(Vec<String>),
}

/// Which wire format a configured model speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireFormat {
    /// Anthropic Messages API.
    Anthropic,
    /// OpenAI Responses API (OpenAI, xAI, Meta Model API).
    Responses,
    /// OpenAI chat-completions-compatible (Ollama, DeepSeek, OpenRouter, ...).
    Compat,
    /// Google Interactions API (Gemini).
    Gemini,
}

/// How tellm pays for a model's requests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelAuth {
    /// The provider API key named by `api_key_secret`.
    #[default]
    #[serde(rename = "api_key")]
    ApiKey,
    /// The user's ChatGPT plan, through the `tellm chatgpt login` sign-in
    /// (DESIGN.md § ChatGPT sign-in). Only `responses` models take it.
    #[serde(rename = "chatgpt")]
    ChatGpt,
}

impl ModelAuth {
    fn is_api_key(&self) -> bool {
        *self == Self::ApiKey
    }
}

/// Default context size in tokens at which tellm offers to summarize a
/// non-plan chat-mode conversation into a new one when a model leaves
/// `summary_tokens` unset (DESIGN.md § Summaries).
pub const DEFAULT_SUMMARY_TOKENS: u64 = 150_000;

/// One configured model. Capability routing is EXPLICIT — never inferred
/// from the spelling of a user-chosen key (a lesson from console-chat-gpt).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub wire_format: WireFormat,
    pub model_name: String,
    #[serde(default)]
    pub base_url: Option<String>,
    /// Explicitly permit cleartext HTTP for a keyless, non-loopback compat
    /// endpoint (for example, Ollama on a trusted LAN). Credential-bearing
    /// endpoints still require HTTPS even when this is enabled.
    #[serde(default, skip_serializing_if = "is_false")]
    pub allow_insecure_http: bool,
    /// Name of the secret holding this model's provider API key. The secret
    /// value itself never enters `config.toml`.
    #[serde(default)]
    pub api_key_secret: Option<String>,
    /// `"chatgpt"` runs the model on the signed-in ChatGPT plan instead of
    /// an API key. It takes no `api_key_secret`, `base_url` or `researcher`.
    #[serde(default, skip_serializing_if = "ModelAuth::is_api_key")]
    pub auth: ModelAuth,
    #[serde(default)]
    pub thinking: ThinkingLevel,
    /// Provider value sent when the thinking level is `max`, such as `"max"`
    /// or `"xhigh"`. The tiers above `high` differ from model to model, so
    /// this is explicit instead of inferred from `model_name`. When unset,
    /// the wire format's default top tier is sent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_effort: Option<String>,
    /// Provider value sent when the thinking level is `off`, such as
    /// `"none"`, `"minimal"` or `"low"`. Whether reasoning can be disabled,
    /// and what the lowest tier is called, differs from model to model. When
    /// unset, no reasoning setting is sent and the provider's own default
    /// applies, which on some models is their highest tier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub off_effort: Option<String>,
    /// Upper limit on one reply's output tokens, sent as Anthropic
    /// `max_tokens`; thinking counts toward it. Only the `anthropic` wire
    /// format takes it, because the other formats leave output length to the
    /// provider. When unset, the Anthropic client's default applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Context size in tokens at which tellm offers to summarize a chat-mode
    /// conversation into a new one (DESIGN.md § Summaries). Must be greater
    /// than zero; when unset, [`DEFAULT_SUMMARY_TOKENS`] (150,000) applies.
    /// Not used on `auth = "chatgpt"`, which has no token-triggered summary
    /// offer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary_tokens: Option<u64>,
    /// Optional context window size in tokens for this model (DESIGN.md §
    /// Summaries). Overrides tellm's built-in table for summary sizing and
    /// full-chat refusal checks, so future or custom models work without a
    /// code update. Must be greater than zero. On local Ollama, the live
    /// loaded window from `/api/ps` still takes precedence when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    /// The model's list prices, used to estimate what each reply cost from
    /// the token usage the provider reports. Prices change and are the
    /// user's to keep current; tellm never fetches them. When unset, the
    /// cost line shows the provider's own reported cost if it sends one
    /// (xAI, OpenRouter), and token counts otherwise.
    /// On a ChatGPT plan these rates are for API comparisons only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price: Option<ModelPrice>,
    /// Key of another configured model that searches the web for this one.
    /// With it set, a room's web search gives this model tellm's research
    /// function instead of its provider's own search: the model calls it
    /// when it needs facts, and the research model answers each call with a
    /// search of its own (DESIGN.md § Research). Only the `responses` and
    /// `anthropic` wire formats take it; the research model must be able to
    /// search, so it can't be a `compat` model, and it can't name a
    /// researcher of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub researcher: Option<String>,
    /// Extra JSON fields merged into each outgoing provider request body for
    /// this model (`[models.KEY.request]`). Reserved keys owned by tellm (per
    /// wire format) and non-JSON TOML values are rejected by
    /// [`Config::validate`]. Not allowed on `auth = "chatgpt"`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub request: BTreeMap<String, toml::Value>,
}

impl ModelConfig {
    /// Context token threshold at which tellm offers to summarize a non-plan
    /// chat-mode conversation into a new one.
    pub fn summary_token_threshold(&self) -> u64 {
        self.summary_tokens.unwrap_or(DEFAULT_SUMMARY_TOKENS)
    }

    /// The configured `[models.KEY.request]` pass-through fields converted to
    /// a JSON object map. Non-JSON values (non-finite floats, TOML datetimes)
    /// are rejected up front by [`Config::validate`] and skipped here if
    /// constructed directly.
    pub fn request_json(&self) -> serde_json::Map<String, serde_json::Value> {
        self.request
            .iter()
            .filter_map(|(key, value)| toml_to_json(value).map(|json| (key.clone(), json)))
            .collect()
    }
}

/// US-dollar list prices for one model. Token prices are per million tokens;
/// `web_search` is per 1,000 searches. Only `input` and `output` are
/// required. Cache reads and writes fall back to the input price and searches
/// fall back to free.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPrice {
    /// Input tokens that were neither read from nor written to a cache.
    pub input: f64,
    /// Input tokens read from the provider's prompt cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input: Option<f64>,
    /// Input tokens written to the provider's prompt cache, where the
    /// provider bills writes (Anthropic, OpenAI GPT-5.6 and later).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write: Option<f64>,
    /// Output tokens, reasoning included.
    pub output: f64,
    /// Provider-native web searches, per 1,000.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub web_search: Option<f64>,
    /// Optional price adjustments for a request with a long input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_context: Option<LongContextPrice>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LongContextPrice {
    pub above_input_tokens: u64,
    /// Applies to ordinary input, cache reads and cache writes.
    pub input_multiplier: f64,
    pub output_multiplier: f64,
}

impl ModelPrice {
    pub fn long_context_for(&self, usage: &tellm_core::Usage) -> Option<LongContextPrice> {
        self.long_context
            .filter(|tier| usage.total_input_tokens() > tier.above_input_tokens)
    }

    /// Estimated US-dollar cost of one reply's usage at these prices.
    pub fn cost_usd(&self, usage: &tellm_core::Usage) -> f64 {
        let per_token =
            |price_per_million: f64, tokens: u64| price_per_million * tokens as f64 / 1_000_000.0;
        let input = per_token(self.input, usage.input_tokens)
            + per_token(
                self.cached_input.unwrap_or(self.input),
                usage.cached_input_tokens,
            )
            + per_token(
                self.cache_write.unwrap_or(self.input),
                usage.cache_write_tokens,
            );
        let output = per_token(self.output, usage.output_tokens);
        let tokens = match self.long_context_for(usage) {
            Some(tier) => input * tier.input_multiplier + output * tier.output_multiplier,
            None => input + output,
        };
        tokens + self.web_search.unwrap_or(0.0) * usage.web_searches as f64 / 1_000.0
    }

    fn fields(&self) -> [(&'static str, Option<f64>); 5] {
        [
            ("input", Some(self.input)),
            ("cached_input", self.cached_input),
            ("cache_write", self.cache_write),
            ("output", Some(self.output)),
            ("web_search", self.web_search),
        ]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TelegramConfig {
    /// Telegram USER ids proven to own this bot (recorded when they complete
    /// a code pairing — console access is the ownership proof). Chats these
    /// users add the bot to are auto-approved with the model picker, no code
    /// needed.
    #[serde(default)]
    pub owner_user_ids: Vec<i64>,
    /// Every chat tellm answers in, by Telegram chat id: one entry holds the
    /// chat's approval, who it is for, and its model pin, so removing the
    /// entry forgets all three.
    #[serde(default)]
    pub chats: BTreeMap<i64, ChatConfig>,
}

impl TelegramConfig {
    pub fn is_allowed(&self, chat_id: i64) -> bool {
        self.chats.contains_key(&chat_id)
    }

    /// Approves a chat with its default access. Returns false when it was
    /// already approved, which leaves its entry as it was.
    pub fn allow(&mut self, chat_id: i64) -> bool {
        if self.is_allowed(chat_id) {
            return false;
        }
        self.chats.insert(chat_id, ChatConfig::new(chat_id));
        true
    }

    pub fn access(&self, chat_id: i64) -> Option<Access> {
        self.chats.get(&chat_id).map(|chat| chat.access)
    }

    /// Sets an approved chat's access and returns whether it changed. A chat
    /// that isn't approved stays that way.
    pub fn set_access(&mut self, chat_id: i64, access: Access) -> bool {
        match self.chats.get_mut(&chat_id) {
            Some(chat) if chat.access != access => {
                chat.access = access;
                true
            }
            _ => false,
        }
    }

    pub fn pinned_model(&self, chat_id: i64) -> Option<&str> {
        self.chats.get(&chat_id)?.model.as_deref()
    }

    /// Pins the chat to `model_key`, approving it if it wasn't.
    pub fn pin(&mut self, chat_id: i64, model_key: &str) {
        self.chats
            .entry(chat_id)
            .or_insert_with(|| ChatConfig::new(chat_id))
            .model = Some(model_key.to_string());
    }

    /// Releases the chat's pin and returns the model it was pinned to. The
    /// chat stays approved.
    pub fn unpin(&mut self, chat_id: i64) -> Option<String> {
        self.chats.get_mut(&chat_id)?.model.take()
    }

    /// Forgets the chat: its approval, access and pin.
    pub fn remove(&mut self, chat_id: i64) -> Option<ChatConfig> {
        self.chats.remove(&chat_id)
    }

    /// Moves a chat's entry to its new id, for a group that became a
    /// supergroup. It replaces any entry the new id already has, which can
    /// only be the automatic approval of a moment ago. Returns whether there
    /// was an entry to move.
    pub fn move_chat(&mut self, old: i64, new: i64) -> bool {
        match self.chats.remove(&old) {
            Some(chat) => {
                self.chats.insert(new, chat);
                true
            }
            None => false,
        }
    }
}

/// Who a chat is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Access {
    /// tellm answers every message as one conversation: a direct chat, or a
    /// group an owner marked private.
    Private,
    /// A group where tellm answers only messages addressed to it, each on
    /// its own.
    Shared,
}

impl Access {
    /// What a newly approved chat starts as: a direct chat is private, and
    /// a group shared until an owner marks it private. Bot API user dialog
    /// ids are positive and group ids negative (checked 2026-11-18 against
    /// core.telegram.org/api/bots/ids).
    pub fn default_for(chat_id: i64) -> Self {
        if chat_id > 0 {
            Self::Private
        } else {
            Self::Shared
        }
    }
}

/// One approved chat under `[telegram.chats]`, written as just its access
/// (`-100 = "shared"`) or, when it is pinned to a model, as a table
/// (`-100 = { access = "private", model = "claude" }`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatConfig {
    pub access: Access,
    /// The model the chat is pinned to with `/model pin`, if any.
    pub model: Option<String>,
}

impl ChatConfig {
    /// A newly approved chat: its default access and no pin.
    pub fn new(chat_id: i64) -> Self {
        Self {
            access: Access::default_for(chat_id),
            model: None,
        }
    }
}

impl Serialize for ChatConfig {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Some(model) = &self.model else {
            return self.access.serialize(serializer);
        };
        let mut table = serializer.serialize_struct("ChatConfig", 2)?;
        table.serialize_field("access", &self.access)?;
        table.serialize_field("model", model)?;
        table.end()
    }
}

impl<'de> Deserialize<'de> for ChatConfig {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Table {
            access: Access,
            #[serde(default)]
            model: Option<String>,
        }

        struct Visitor;

        impl<'de> de::Visitor<'de> for Visitor {
            type Value = ChatConfig;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str(r#""private", "shared", or { access = ..., model = ... }"#)
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<ChatConfig, E> {
                Ok(ChatConfig {
                    access: Access::deserialize(value.into_deserializer())?,
                    model: None,
                })
            }

            fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<ChatConfig, A::Error> {
                let table = Table::deserialize(de::value::MapAccessDeserializer::new(map))?;
                Ok(ChatConfig {
                    access: table.access,
                    model: table.model,
                })
            }
        }

        deserializer.deserialize_any(Visitor)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub default_model: String,
    pub models: BTreeMap<String, ModelConfig>,
    #[serde(default)]
    pub telegram: TelegramConfig,
}

impl Config {
    /// Semantic validation beyond deserialization. Called at startup and by
    /// the wizard before writing; all problems are reported at once.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let mut problems = Vec::new();

        if !self.models.contains_key(&self.default_model) {
            problems.push(format!(
                "default_model \"{}\" is not defined under [models]",
                self.default_model
            ));
        }

        for (key, model) in &self.models {
            if key.trim().is_empty() {
                problems.push("model key must not be empty".to_string());
            } else if key.chars().any(char::is_whitespace) {
                problems.push(format!(
                    "model \"{key}\": key must not contain whitespace because /model commands use one token"
                ));
            }
            if model.model_name.trim().is_empty() {
                problems.push(format!("model \"{key}\": model_name must not be empty"));
            }
            for (setting, value, examples) in [
                ("max_effort", &model.max_effort, "\"max\" or \"xhigh\""),
                ("off_effort", &model.off_effort, "\"none\" or \"low\""),
            ] {
                if let Some(value) = value
                    && (value.is_empty() || value.chars().any(char::is_whitespace))
                {
                    problems.push(format!(
                        "model \"{key}\": {setting} must be a single provider effort value such as {examples}"
                    ));
                }
            }
            if let Some(price) = &model.price {
                if let Some(tier) = price.long_context {
                    if tier.above_input_tokens == 0 {
                        problems.push(format!(
                            "model \"{key}\": price.long_context.above_input_tokens must be positive"
                        ));
                    }
                    for (field, value) in [
                        ("input_multiplier", tier.input_multiplier),
                        ("output_multiplier", tier.output_multiplier),
                    ] {
                        if !value.is_finite() || value < 0.0 {
                            problems.push(format!(
                                "model \"{key}\": price.long_context.{field} must be finite and non-negative"
                            ));
                        }
                    }
                }
                for (field, value) in price.fields() {
                    if let Some(value) = value
                        && !(value.is_finite() && value >= 0.0)
                    {
                        problems.push(format!(
                            "model \"{key}\": price.{field} must be a non-negative number of US dollars"
                        ));
                    }
                }
            }
            if let Some(max_output_tokens) = model.max_output_tokens {
                if model.wire_format != WireFormat::Anthropic {
                    problems.push(format!(
                        "model \"{key}\": max_output_tokens is only used by the anthropic wire format"
                    ));
                } else if max_output_tokens == 0 {
                    problems.push(format!(
                        "model \"{key}\": max_output_tokens must be greater than zero"
                    ));
                }
            }
            if let Some(summary_tokens) = model.summary_tokens {
                if model.auth == ModelAuth::ChatGpt {
                    problems.push(format!(
                        "model \"{key}\": auth \"chatgpt\" has no token-triggered summary offer and takes no summary_tokens"
                    ));
                } else if summary_tokens == 0 {
                    problems.push(format!(
                        "model \"{key}\": summary_tokens must be greater than zero"
                    ));
                }
            }
            if model.context_window == Some(0) {
                problems.push(format!(
                    "model \"{key}\": context_window must be greater than zero"
                ));
            }
            validate_request_fields(key, model, &mut problems);

            if let Some(researcher) = &model.researcher {
                if !matches!(
                    model.wire_format,
                    WireFormat::Responses | WireFormat::Anthropic
                ) {
                    problems.push(format!(
                        "model \"{key}\": researcher is only used by the responses and anthropic wire formats"
                    ));
                }
                match self.models.get(researcher) {
                    None => problems.push(format!(
                        "model \"{key}\": researcher \"{researcher}\" is not defined under [models]"
                    )),
                    Some(_) if researcher == key => problems.push(format!(
                        "model \"{key}\": researcher must name another model"
                    )),
                    Some(research_model) if research_model.wire_format == WireFormat::Compat => {
                        problems.push(format!(
                            "model \"{key}\": researcher \"{researcher}\" can't search the web (wire_format \"compat\")"
                        ));
                    }
                    Some(research_model) if research_model.researcher.is_some() => {
                        problems.push(format!(
                            "model \"{key}\": researcher \"{researcher}\" must not have a researcher of its own"
                        ));
                    }
                    Some(_) => {}
                }
            }

            if model.auth == ModelAuth::ChatGpt {
                if model.wire_format != WireFormat::Responses {
                    problems.push(format!(
                        "model \"{key}\": auth \"chatgpt\" needs wire_format \"responses\""
                    ));
                }
                for (setting, set) in [
                    ("api_key_secret", model.api_key_secret.is_some()),
                    ("base_url", model.base_url.is_some()),
                    ("researcher", model.researcher.is_some()),
                ] {
                    if set {
                        problems.push(format!(
                            "model \"{key}\": auth \"chatgpt\" takes no {setting}; the plan sets it"
                        ));
                    }
                }
                // The plan's own checks cover the rest; the key checks
                // below are for API keys.
                continue;
            }

            if model.wire_format == WireFormat::Compat && model.base_url.is_none() {
                problems.push(format!(
                    "model \"{key}\": wire_format \"compat\" requires base_url (there is no default compat endpoint)"
                ));
            }

            let nonempty_base_url = match model.base_url.as_deref() {
                Some(base_url) if base_url.trim().is_empty() => {
                    problems.push(format!("model \"{key}\": base_url must not be empty"));
                    None
                }
                base_url => base_url,
            };
            let parsed_base_url =
                nonempty_base_url.and_then(|base_url| match url::Url::parse(base_url) {
                    Ok(url) => Some(url),
                    Err(error) => {
                        problems.push(format!(
                            "model \"{key}\": base_url is not a valid absolute URL: {error}"
                        ));
                        None
                    }
                });
            let has_secret = match model.api_key_secret.as_deref() {
                Some(secret_name) if secret_name.trim().is_empty() => {
                    problems.push(format!("model \"{key}\": api_key_secret must not be empty"));
                    false
                }
                Some(secret_name) if secrets::is_reserved_name(secret_name) => {
                    problems.push(format!(
                        "model \"{key}\": api_key_secret uses a reserved internal prefix"
                    ));
                    false
                }
                Some(_) => true,
                None => false,
            };

            if model.wire_format != WireFormat::Compat && !has_secret {
                // An explicitly empty name already has the more actionable
                // diagnostic above; avoid reporting the same defect twice.
                if model.api_key_secret.is_none() {
                    problems.push(format!(
                        "model \"{key}\": wire_format \"{:?}\" requires api_key_secret",
                        model.wire_format
                    ));
                }
            }
            if let Some(base_url) = parsed_base_url.as_ref()
                && (!base_url.username().is_empty() || base_url.password().is_some())
            {
                problems.push(format!(
                    "model \"{key}\": base_url must not contain embedded credentials"
                ));
            }
            if let Some(base_url) = parsed_base_url.as_ref()
                && base_url.scheme() != "https"
            {
                if has_secret {
                    problems.push(format!(
                        "model \"{key}\": credential-bearing base_url must use https://"
                    ));
                } else if model.wire_format != WireFormat::Compat
                    || base_url.scheme() != "http"
                    || (!is_loopback_http_url(base_url) && !model.allow_insecure_http)
                {
                    problems.push(format!(
                        "model \"{key}\": base_url must use https:// unless it is a keyless loopback compat endpoint or allow_insecure_http = true explicitly permits keyless compat HTTP"
                    ));
                }
            }
        }

        for (chat_id, chat) in &self.telegram.chats {
            if *chat_id > 0 && chat.access == Access::Shared {
                problems.push(format!(
                    "telegram.chats {chat_id}: a direct chat can only be \"private\""
                ));
            }
            if let Some(model_key) = &chat.model
                && !self.models.contains_key(model_key)
            {
                problems.push(format!(
                    "telegram.chats {chat_id}: model \"{model_key}\" is not defined under [models]; fix the name or remove the pin"
                ));
            }
        }

        if problems.is_empty() {
            Ok(())
        } else {
            Err(ConfigError::Invalid(problems))
        }
    }
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn validate_request_fields(key: &str, model: &ModelConfig, problems: &mut Vec<String>) {
    if model.request.is_empty() {
        return;
    }
    if model.auth == ModelAuth::ChatGpt {
        problems.push(format!(
            "model \"{key}\": auth \"chatgpt\" takes no request parameters; the plan enforces its own request schema"
        ));
        return;
    }

    let (reserved_top, reserved_nested): (&[&str], Option<(&str, &str)>) = match model.wire_format {
        WireFormat::Anthropic => (
            &[
                "model",
                "max_tokens",
                "messages",
                "system",
                "tools",
                "tool_choice",
                "cache_control",
                "thinking",
                "stream",
            ],
            Some(("output_config", "effort")),
        ),
        WireFormat::Responses => (
            &[
                "model",
                "input",
                "instructions",
                "store",
                "stream",
                "background",
                "previous_response_id",
                "conversation",
                "tools",
                "tool_choice",
                "include",
            ],
            Some(("reasoning", "effort")),
        ),
        WireFormat::Gemini => (
            &[
                "model",
                "input",
                "store",
                "stream",
                "background",
                "previous_interaction_id",
                "continuation_token",
                "system_instruction",
                "tools",
                "response_format",
                "cache_control",
            ],
            Some(("generation_config", "thinking_level")),
        ),
        WireFormat::Compat => (
            &[
                "model",
                "messages",
                "stream",
                "stream_options",
                "reasoning_effort",
                "tools",
                "tool_choice",
            ],
            None,
        ),
    };

    for (field, value) in &model.request {
        if reserved_top.contains(&field.as_str()) {
            if model.wire_format == WireFormat::Anthropic && field == "max_tokens" {
                problems.push(format!(
                    "model \"{key}\": request.max_tokens is reserved (use max_output_tokens so Anthropic request timeouts scale with it)"
                ));
            } else {
                problems.push(format!(
                    "model \"{key}\": request.{field} is managed by tellm and cannot be overridden"
                ));
            }
            continue;
        }
        if let Some((parent, child)) = reserved_nested
            && field == parent
        {
            match value {
                toml::Value::Table(table) => {
                    if table.contains_key(child) {
                        problems.push(format!(
                            "model \"{key}\": request.{parent}.{child} is managed by tellm and cannot be overridden"
                        ));
                    }
                }
                _ => {
                    problems.push(format!(
                        "model \"{key}\": request.{parent} must be a table so tellm can merge {child}"
                    ));
                }
            }
        }
        validate_json_compatible_toml(key, field, value, problems);
    }
}

fn validate_json_compatible_toml(
    model_key: &str,
    path: &str,
    value: &toml::Value,
    problems: &mut Vec<String>,
) {
    match value {
        toml::Value::String(_) | toml::Value::Integer(_) | toml::Value::Boolean(_) => {}
        toml::Value::Float(number) => {
            if !number.is_finite() {
                problems.push(format!(
                    "model \"{model_key}\": request.{path} must be a finite JSON number"
                ));
            }
        }
        toml::Value::Datetime(_) => {
            problems.push(format!(
                "model \"{model_key}\": request.{path} is a TOML datetime, which has no JSON type; quote it as a string"
            ));
        }
        toml::Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                validate_json_compatible_toml(
                    model_key,
                    &format!("{path}[{index}]"),
                    item,
                    problems,
                );
            }
        }
        toml::Value::Table(table) => {
            for (nested_key, nested_value) in table {
                validate_json_compatible_toml(
                    model_key,
                    &format!("{path}.{nested_key}"),
                    nested_value,
                    problems,
                );
            }
        }
    }
}

fn toml_to_json(value: &toml::Value) -> Option<serde_json::Value> {
    match value {
        toml::Value::String(text) => Some(serde_json::Value::String(text.clone())),
        toml::Value::Integer(number) => Some(serde_json::Value::Number((*number).into())),
        toml::Value::Float(number) => {
            serde_json::Number::from_f64(*number).map(serde_json::Value::Number)
        }
        toml::Value::Boolean(flag) => Some(serde_json::Value::Bool(*flag)),
        toml::Value::Datetime(_) => None,
        toml::Value::Array(items) => items
            .iter()
            .map(toml_to_json)
            .collect::<Option<Vec<_>>>()
            .map(serde_json::Value::Array),
        toml::Value::Table(table) => table
            .iter()
            .map(|(key, value)| toml_to_json(value).map(|json| (key.clone(), json)))
            .collect::<Option<serde_json::Map<String, serde_json::Value>>>()
            .map(serde_json::Value::Object),
    }
}

fn is_loopback_http_url(value: &url::Url) -> bool {
    value.scheme() == "http"
        && match value.host() {
            Some(url::Host::Domain(host)) => host.eq_ignore_ascii_case("localhost"),
            Some(url::Host::Ipv4(address)) => address.is_loopback(),
            Some(url::Host::Ipv6(address)) => address.is_loopback(),
            None => false,
        }
}

/// Load and semantically validate in one step — the runtime entry point.
/// A config that still has the chat lists of tellm 0.7 and older is
/// written back in the current form once it validates.
pub fn load_validated() -> Result<Config, ConfigError> {
    let (config, upgraded) = parse(&std::fs::read_to_string(config_path()?)?)?;
    config.validate()?;
    if upgraded {
        save(&config)?;
        log::info!(
            target: "tellm::config",
            "moved allowed_chat_ids, private_group_ids and model telegram_chat_ids into [telegram.chats]"
        );
    }
    Ok(config)
}

pub fn config_dir() -> Result<PathBuf, ConfigError> {
    #[cfg(test)]
    if let Some(path) = test_config_dir_override() {
        return Ok(path);
    }

    Ok(dirs::config_dir()
        .ok_or(ConfigError::NoConfigDir)?
        .join("tellm"))
}

#[cfg(test)]
fn test_config_dir_override() -> Option<PathBuf> {
    TEST_CONFIG_DIR_OVERRIDE
        .get_or_init(Default::default)
        .lock()
        .expect("test config dir override lock poisoned")
        .clone()
}

#[cfg(test)]
fn set_test_config_dir_override(path: Option<PathBuf>) {
    *TEST_CONFIG_DIR_OVERRIDE
        .get_or_init(Default::default)
        .lock()
        .expect("test config dir override lock poisoned") = path;
}

#[cfg(test)]
static TEST_CONFIG_DIR_OVERRIDE: std::sync::OnceLock<std::sync::Mutex<Option<PathBuf>>> =
    std::sync::OnceLock::new();

pub fn config_path() -> Result<PathBuf, ConfigError> {
    Ok(config_dir()?.join("config.toml"))
}

pub fn load() -> Result<Config, ConfigError> {
    Ok(parse(&std::fs::read_to_string(config_path()?)?)?.0)
}

/// Parses config.toml, moving the chat lists of tellm 0.7 and older into
/// `[telegram.chats]`. The flag says whether there were any to move.
pub fn parse(text: &str) -> Result<(Config, bool), ConfigError> {
    let mut table: toml::Table = toml::from_str(text)?;
    let Some(legacy) = LegacyChatLists::take(&mut table)? else {
        // Parsed from the text rather than the table so that errors keep
        // their line and column.
        return Ok((toml::from_str(text)?, false));
    };
    let mut config: Config = toml::Value::Table(table).try_into()?;
    legacy.merge_into(&mut config.telegram)?;
    Ok((config, true))
}

/// The chat lists tellm 0.7 and older kept: approved chats, the groups
/// marked private, and each model's pinned chats.
#[derive(Default)]
struct LegacyChatLists {
    allowed: Vec<i64>,
    private: Vec<i64>,
    pins: Vec<(String, Vec<i64>)>,
}

impl LegacyChatLists {
    /// Removes the lists from the parsed file, or returns `None` when it has
    /// none of them.
    fn take(table: &mut toml::Table) -> Result<Option<Self>, ConfigError> {
        let mut found = false;
        let mut legacy = Self::default();
        if let Some(toml::Value::Table(telegram)) = table.get_mut("telegram") {
            for (key, ids) in [
                ("allowed_chat_ids", &mut legacy.allowed),
                ("private_group_ids", &mut legacy.private),
            ] {
                if let Some(value) = telegram.remove(key) {
                    *ids = chat_ids(value, &format!("telegram.{key}"))?;
                    found = true;
                }
            }
        }
        if let Some(toml::Value::Table(models)) = table.get_mut("models") {
            for (model_key, model) in models.iter_mut() {
                if let toml::Value::Table(model) = model
                    && let Some(value) = model.remove("telegram_chat_ids")
                {
                    let place = format!("models.{model_key}.telegram_chat_ids");
                    legacy
                        .pins
                        .push((model_key.clone(), chat_ids(value, &place)?));
                    found = true;
                }
            }
        }
        Ok(found.then_some(legacy))
    }

    /// Adds the chats to `[telegram.chats]`, keeping any entry it already
    /// has. A private marking of a chat that was neither approved nor pinned
    /// is dropped: it approved nothing before either.
    fn merge_into(self, telegram: &mut TelegramConfig) -> Result<(), ConfigError> {
        for chat_id in self.allowed {
            telegram.allow(chat_id);
        }
        let mut problems = Vec::new();
        for (model_key, chat_ids) in self.pins {
            for chat_id in chat_ids {
                match telegram.pinned_model(chat_id) {
                    Some(previous) if previous != model_key => problems.push(format!(
                        "chat_id {chat_id} is pinned to both \"{previous}\" and \"{model_key}\" — a room can be pinned to at most one model"
                    )),
                    _ => telegram.pin(chat_id, &model_key),
                }
            }
        }
        for chat_id in self.private {
            telegram.set_access(chat_id, Access::Private);
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(ConfigError::Invalid(problems))
        }
    }
}

fn chat_ids(value: toml::Value, place: &str) -> Result<Vec<i64>, ConfigError> {
    value
        .as_array()
        .and_then(|items| items.iter().map(toml::Value::as_integer).collect())
        .ok_or_else(|| ConfigError::Invalid(vec![format!("{place} must be a list of chat ids")]))
}

pub fn save(config: &Config) -> Result<(), ConfigError> {
    let dir = config_dir()?;
    std::fs::create_dir_all(&dir)?;
    write_atomic(&config_path()?, &toml::to_string_pretty(config)?)?;
    Ok(())
}

/// Write via a same-directory temp file + rename so a crash mid-write can
/// never truncate the previous version. These files are rewritten on every
/// /allow, /model, and toggle — and credentials.toml may hold every API key.
pub fn write_atomic(path: &Path, contents: &str) -> std::io::Result<()> {
    write_atomic_with_mode(path, contents, None)
}

/// [`write_atomic`] for a file only the user's account may read: the new
/// file is created `0600` on Unix before any content is written to it.
pub fn write_atomic_private(path: &Path, contents: &str) -> std::io::Result<()> {
    write_atomic_with_mode(path, contents, Some(0o600))?;
    restrict_to_owner(path)
}

/// Tighten a private file to `0600` on Unix. A file the user saved by hand
/// can come back from an editor with the default `0644`. Other platforms
/// keep the per-user profile directory's access rules.
#[cfg(unix)]
pub fn restrict_to_owner(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let mode = std::fs::metadata(path)?.permissions().mode() & 0o777;
    if mode != 0o600 {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

#[cfg(not(unix))]
pub fn restrict_to_owner(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

fn write_atomic_with_mode(path: &Path, contents: &str, mode: Option<u32>) -> std::io::Result<()> {
    let path = &write_target(path)?;
    let (tmp, mut file) = create_unique_temp(path, mode)?;
    let result = (|| {
        file.write_all(contents.as_bytes())?;
        file.sync_all()?;
        drop(file);
        publish_atomic_file(path, &tmp)
    })();

    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// The file a write to `path` replaces. A symlink (config kept in a dotfiles
/// checkout, say) is followed to the file it points at: renaming over the
/// link itself would turn it into a regular file and leave the real one
/// stale. A link that points nowhere is an error rather than a new file.
fn write_target(path: &Path) -> std::io::Result<PathBuf> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => std::fs::canonicalize(path),
        _ => Ok(path.to_path_buf()),
    }
}

fn publish_atomic_file(path: &Path, tmp: &Path) -> std::io::Result<()> {
    publish_atomic_file_with_sync(path, tmp, sync_parent_directory)
}

fn publish_atomic_file_with_sync(
    path: &Path,
    tmp: &Path,
    sync_parent: impl FnOnce(&Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    std::fs::rename(tmp, path)?;
    // Once rename succeeds, the new file is the visible committed state.
    // Report success to callers even if the platform/filesystem cannot fsync
    // the directory; treating that durability warning as a failed commit
    // would make callers roll memory back behind the already-published file.
    if let Err(error) = sync_parent(path) {
        log::warn!(
            target: "tellm::config",
            "atomic file published but parent directory sync failed error=\"{error}\""
        );
    }
    Ok(())
}

fn create_unique_temp(path: &Path, mode: Option<u32>) -> std::io::Result<(PathBuf, File)> {
    let file_name = path.file_name().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "path has no file name")
    })?;

    for _ in 0..8 {
        let mut random = [0_u8; 16];
        getrandom::fill(&mut random)
            .map_err(|error| std::io::Error::other(format!("random temp-file name: {error}")))?;
        let mut tmp_name = OsString::from(".");
        tmp_name.push(file_name);
        tmp_name.push(format!(
            ".tmp-{}-{:032x}",
            std::process::id(),
            u128::from_ne_bytes(random)
        ));
        let tmp = path.with_file_name(tmp_name);

        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        if let Some(mode) = mode {
            options.mode(mode);
        }
        #[cfg(not(unix))]
        let _ = mode;

        match options.open(&tmp) {
            Ok(file) => return Ok((tmp, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }

    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not allocate a unique atomic-write temp file",
    ))
}

#[cfg(unix)]
fn sync_parent_directory(path: &Path) -> std::io::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    File::open(parent)?.sync_all()
}

#[cfg(not(unix))]
fn sync_parent_directory(_path: &Path) -> std::io::Result<()> {
    // Opening directories as files is not portable on Windows. Atomic rename
    // still protects the file contents there; Unix additionally attempts to
    // persist the directory entry above.
    Ok(())
}

/// Secret storage facade: env-var override, then the explicitly selected
/// persisted destination (legacy entries remain keychain-first).
pub mod secrets {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};

    #[cfg(feature = "keychain")]
    const KEYCHAIN_SERVICE: &str = "tellm";
    const CREDENTIALS_FILE: &str = "credentials.toml";
    const FILE_PREFERENCE_PREFIX: &str = "__tellm_prefer_credentials_file__:";

    /// Well-known secret names.
    pub const TELEGRAM_BOT_TOKEN: &str = "telegram_bot_token";
    pub const ANTHROPIC_API_KEY: &str = "anthropic_api_key";
    pub const OPENAI_API_KEY: &str = "openai_api_key";
    pub const XAI_API_KEY: &str = "xai_api_key";
    pub const META_MODEL_API_KEY: &str = "meta_model_api_key";
    pub const GEMINI_API_KEY: &str = "gemini_api_key";

    #[derive(Debug, thiserror::Error)]
    pub enum SecretError {
        #[error("io error: {0}")]
        Io(#[from] std::io::Error),
        // The parser's own message quotes the offending line, which in this
        // file can be a key, and this error can reach logs and Telegram.
        #[error("credentials.toml is not valid TOML{}", parse_position(.0))]
        Parse(#[from] toml::de::Error),
        #[error("credentials serialize error: {0}")]
        Serialize(#[from] toml::ser::Error),
        #[error("no config directory available on this platform")]
        NoConfigDir,
        #[error(
            "cannot store secret \"{name}\" while environment variable {variable} overrides every persisted value; unset it first"
        )]
        EnvironmentOverride { name: String, variable: String },
        #[error("secret name \"{0}\" uses a reserved internal prefix")]
        ReservedName(String),
        #[error(
            "stored secret \"{name}\" in the OS keychain but failed to remove its stale credentials.toml fallback: {source}"
        )]
        FallbackCleanup {
            name: String,
            #[source]
            source: Box<SecretError>,
        },
    }

    /// Where a credentials.toml parse error is, without any of its text.
    fn parse_position(error: &toml::de::Error) -> String {
        error
            .span()
            .map(|span| format!(" (at byte {})", span.start))
            .unwrap_or_default()
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum SecretDestination {
        OsKeychain,
        CredentialsFile,
    }

    impl SecretDestination {
        pub fn status_message(self) -> &'static str {
            match self {
                Self::OsKeychain => "stored in OS keychain",
                Self::CredentialsFile => "stored in credentials.toml (0600)",
            }
        }

        pub fn location_label(self) -> &'static str {
            match self {
                Self::OsKeychain => "the OS keychain",
                Self::CredentialsFile => "credentials.toml (0600)",
            }
        }
    }

    pub fn get(name: &str) -> Option<String> {
        if is_reserved_name(name) {
            return None;
        }
        if let Some(value) = std::env::var_os(env_var_name(name)) {
            // Presence is authoritative even when the platform value is not
            // UTF-8. Fail closed instead of silently using an older persisted
            // credential the operator expected this variable to override.
            return value.into_string().ok();
        }

        // Read the file before the keychain because its per-secret preference
        // marker must outrank a stale keychain value. Keeping this read fresh
        // also lets a running daemon observe `tellm secret set` rotations from
        // a separate invocation without a restart.
        resolve_persisted(name, read_file_secrets(), || keychain_get(name))
    }

    /// Picks the stored value of `name` from credentials.toml (as read) and
    /// the keychain. The file can mark its own value as the current one over
    /// a stale keychain entry, so a file that exists but cannot be read or
    /// parsed leaves no way to tell which value is current: the secret is
    /// missing until the file is fixed, and the failure is logged.
    fn resolve_persisted(
        name: &str,
        file: Result<BTreeMap<String, String>, SecretError>,
        keychain_get: impl FnOnce() -> Option<String>,
    ) -> Option<String> {
        let file_secrets = match file {
            Ok(secrets) => secrets,
            // No config directory, so no file that could outrank the keychain.
            Err(SecretError::NoConfigDir) => BTreeMap::new(),
            Err(error) => {
                log::error!(
                    target: "tellm::secrets",
                    "credentials.toml unusable; secret treated as missing name={name} error=\"{error}\" action=\"fix or remove credentials.toml\""
                );
                return None;
            }
        };
        persisted_secret(name, Some(&file_secrets), keychain_get)
    }

    fn persisted_secret(
        name: &str,
        file_secrets: Option<&BTreeMap<String, String>>,
        keychain_get: impl FnOnce() -> Option<String>,
    ) -> Option<String> {
        let file_value = file_secrets.and_then(|secrets| secrets.get(name).cloned());
        let prefer_file =
            file_secrets.is_some_and(|secrets| secrets.contains_key(&file_preference_key(name)));
        if prefer_file {
            return file_value;
        }
        keychain_get().or(file_value)
    }

    pub fn set(name: &str, value: &str) -> Result<SecretDestination, SecretError> {
        if is_reserved_name(name) {
            return Err(SecretError::ReservedName(name.to_string()));
        }
        let variable = env_var_name(name);
        if std::env::var_os(&variable).is_some() {
            return Err(SecretError::EnvironmentOverride {
                name: name.to_string(),
                variable,
            });
        }
        set_with_backends(
            name,
            value,
            keychain_set,
            keychain_read,
            file_set,
            file_remove,
        )
    }

    fn set_with_backends(
        name: &str,
        value: &str,
        keychain_set: impl FnOnce(&str, &str) -> bool,
        keychain_get: impl FnOnce(&str) -> Result<Option<String>, String>,
        file_set: impl FnOnce(&str, &str) -> Result<(), SecretError>,
        file_remove: impl FnOnce(&str) -> Result<(), SecretError>,
    ) -> Result<SecretDestination, SecretError> {
        if keychain_set(name, value) {
            return finish_keychain_write(name, file_remove);
        }

        match keychain_get(name) {
            // A failed idempotent write is harmless: the requested value is
            // already at the higher-priority destination.
            Ok(Some(stored)) if stored == value => finish_keychain_write(name, file_remove),
            // A file fallback records its own precedence marker atomically.
            // It therefore remains authoritative if an older keychain value
            // becomes readable again after a transient backend failure.
            Ok(Some(_)) | Ok(None) | Err(_) => {
                file_set(name, value)?;
                Ok(SecretDestination::CredentialsFile)
            }
        }
    }

    fn finish_keychain_write(
        name: &str,
        file_remove: impl FnOnce(&str) -> Result<(), SecretError>,
    ) -> Result<SecretDestination, SecretError> {
        file_remove(name).map_err(|source| SecretError::FallbackCleanup {
            name: name.to_string(),
            source: Box::new(source),
        })?;
        Ok(SecretDestination::OsKeychain)
    }

    /// The `TELLM_*` variable that overrides `name`, with its value, when
    /// it is set. The value is `None` when it is not UTF-8, which [`get`]
    /// treats as no value rather than falling back to a stored one.
    pub fn environment_override(name: &str) -> Option<(String, Option<String>)> {
        if is_reserved_name(name) {
            return None;
        }
        let variable = env_var_name(name);
        let value = std::env::var_os(&variable)?;
        Some((variable, value.into_string().ok()))
    }

    pub fn set_nonempty(name: &str, value: &str) -> Result<Option<SecretDestination>, SecretError> {
        let value = value.trim();
        if value.is_empty() {
            return Ok(None);
        }
        set(name, value).map(Some)
    }

    fn env_var_name(name: &str) -> String {
        let suffix = name
            .chars()
            .map(|ch| {
                if ch.is_ascii_alphanumeric() {
                    ch.to_ascii_uppercase()
                } else {
                    '_'
                }
            })
            .collect::<String>();
        format!("TELLM_{suffix}")
    }

    #[cfg(feature = "keychain")]
    fn keychain_read(name: &str) -> Result<Option<String>, String> {
        if keychain_disabled_for_tests() {
            return Ok(None);
        }
        let entry = keychain_entry(name)?;
        match entry.get_password() {
            Ok(value) => Ok(Some(value)),
            Err(keyring_core::Error::NoEntry) => Ok(None),
            Err(error) => Err(error.to_string()),
        }
    }

    #[cfg(feature = "keychain")]
    fn keychain_get(name: &str) -> Option<String> {
        keychain_read(name).ok().flatten()
    }

    #[cfg(feature = "keychain")]
    fn keychain_entry(name: &str) -> Result<keyring_core::Entry, String> {
        if keychain_disabled_for_tests() {
            return Err("keychain disabled for tests".to_string());
        }
        ensure_keychain_store()?;
        keyring_core::Entry::new(KEYCHAIN_SERVICE, name).map_err(|error| error.to_string())
    }

    #[cfg(feature = "keychain")]
    fn ensure_keychain_store() -> Result<(), String> {
        KEYCHAIN_INIT
            .get_or_init(register_keychain_store)
            .as_ref()
            .map(|_| ())
            .map_err(Clone::clone)
    }

    #[cfg(feature = "keychain")]
    static KEYCHAIN_INIT: OnceLock<Result<(), String>> = OnceLock::new();

    #[cfg(feature = "keychain")]
    fn register_keychain_store() -> Result<(), String> {
        let store = platform_keychain_store()?;
        keyring_core::set_default_store(store);
        Ok(())
    }

    #[cfg(all(feature = "keychain", target_os = "macos"))]
    fn platform_keychain_store() -> Result<std::sync::Arc<keyring_core::CredentialStore>, String> {
        let store: std::sync::Arc<keyring_core::CredentialStore> =
            apple_native_keyring_store::keychain::Store::new()
                .map_err(|error| error.to_string())?;
        Ok(store)
    }

    #[cfg(all(feature = "keychain", target_os = "windows"))]
    fn platform_keychain_store() -> Result<std::sync::Arc<keyring_core::CredentialStore>, String> {
        let store: std::sync::Arc<keyring_core::CredentialStore> =
            windows_native_keyring_store::Store::new().map_err(|error| error.to_string())?;
        Ok(store)
    }

    #[cfg(all(
        feature = "keychain",
        unix,
        not(any(target_os = "macos", target_os = "ios", target_os = "android"))
    ))]
    fn platform_keychain_store() -> Result<std::sync::Arc<keyring_core::CredentialStore>, String> {
        let store: std::sync::Arc<keyring_core::CredentialStore> =
            zbus_secret_service_keyring_store::Store::new().map_err(|error| error.to_string())?;
        Ok(store)
    }

    #[cfg(all(
        feature = "keychain",
        not(any(
            target_os = "macos",
            target_os = "windows",
            all(
                unix,
                not(any(target_os = "ios", target_os = "android", target_os = "macos"))
            )
        ))
    ))]
    fn platform_keychain_store() -> Result<std::sync::Arc<keyring_core::CredentialStore>, String> {
        Err("no keychain backend is compiled for this platform".to_string())
    }

    #[cfg(not(feature = "keychain"))]
    fn keychain_read(_name: &str) -> Result<Option<String>, String> {
        Ok(None)
    }

    #[cfg(not(feature = "keychain"))]
    fn keychain_get(_name: &str) -> Option<String> {
        None
    }

    #[cfg(feature = "keychain")]
    fn keychain_set(name: &str, value: &str) -> bool {
        keychain_entry(name)
            .and_then(|entry| entry.set_password(value).map_err(|error| error.to_string()))
            .ok()
            .is_some()
    }

    #[cfg(not(feature = "keychain"))]
    fn keychain_set(_name: &str, _value: &str) -> bool {
        false
    }

    fn file_set(name: &str, value: &str) -> Result<(), SecretError> {
        let _guard = credentials_lock()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut secrets = read_file_secrets()?;
        secrets.insert(name.to_string(), value.to_string());
        secrets.insert(file_preference_key(name), "true".to_string());
        write_file_secrets(&secrets)
    }

    fn file_remove(name: &str) -> Result<(), SecretError> {
        let _guard = credentials_lock()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut secrets = read_file_secrets()?;
        let removed_value = secrets.remove(name).is_some();
        let removed_preference = secrets.remove(&file_preference_key(name)).is_some();
        if removed_value || removed_preference {
            // Replacing the credentials file atomically also makes removal of
            // this entry atomic with respect to concurrent readers.
            write_file_secrets(&secrets)?;
        }
        Ok(())
    }

    fn credentials_lock() -> &'static Mutex<()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    fn file_preference_key(name: &str) -> String {
        format!("{FILE_PREFERENCE_PREFIX}{name}")
    }

    pub fn is_reserved_name(name: &str) -> bool {
        name.starts_with(FILE_PREFERENCE_PREFIX)
    }

    fn read_file_secrets() -> Result<BTreeMap<String, String>, SecretError> {
        let path = credentials_path()?;
        if !path.exists() {
            return Ok(BTreeMap::new());
        }
        super::restrict_to_owner(&path)?;
        let text = fs::read_to_string(path)?;
        Ok(toml::from_str(&text)?)
    }

    fn write_file_secrets(secrets: &BTreeMap<String, String>) -> Result<(), SecretError> {
        let path = credentials_path()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let text = toml::to_string_pretty(secrets)?;
        super::write_atomic_private(&path, &text)?;
        Ok(())
    }

    fn credentials_path() -> Result<PathBuf, SecretError> {
        Ok(super::config_dir()
            .map_err(|_| SecretError::NoConfigDir)?
            .join(CREDENTIALS_FILE))
    }

    #[cfg(feature = "keychain")]
    fn keychain_disabled_for_tests() -> bool {
        #[cfg(test)]
        {
            *TEST_KEYCHAIN_DISABLED
                .get_or_init(Default::default)
                .lock()
                .expect("test keychain disable lock poisoned")
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    #[cfg(test)]
    fn set_keychain_disabled_for_tests(disabled: bool) {
        *TEST_KEYCHAIN_DISABLED
            .get_or_init(Default::default)
            .lock()
            .expect("test keychain disable lock poisoned") = disabled;
    }

    #[cfg(test)]
    static TEST_KEYCHAIN_DISABLED: std::sync::OnceLock<std::sync::Mutex<bool>> =
        std::sync::OnceLock::new();

    #[cfg(test)]
    pub(super) fn disable_keychain_for_tests(disabled: bool) {
        set_keychain_disabled_for_tests(disabled);
    }

    #[cfg(test)]
    mod tests {
        use std::cell::Cell;

        use super::*;

        #[test]
        fn failed_keychain_rotation_selects_the_durable_file_fallback() {
            let wrote_file = Cell::new(false);
            let removed_file = Cell::new(false);

            let destination = set_with_backends(
                "openai_api_key",
                "new-value",
                |_, _| false,
                |_| Ok(Some("old-value".to_string())),
                |_, _| {
                    wrote_file.set(true);
                    Ok(())
                },
                |_| {
                    removed_file.set(true);
                    Ok(())
                },
            )
            .unwrap();

            assert_eq!(destination, SecretDestination::CredentialsFile);
            assert!(wrote_file.get());
            assert!(!removed_file.get());
        }

        #[test]
        fn transient_keychain_read_failure_selects_the_file_fallback() {
            let wrote_file = Cell::new(false);

            let destination = set_with_backends(
                "openai_api_key",
                "new-value",
                |_, _| false,
                |_| Err("keychain locked".to_string()),
                |_, _| {
                    wrote_file.set(true);
                    Ok(())
                },
                |_| panic!("file fallback must not be removed"),
            )
            .unwrap();

            assert_eq!(destination, SecretDestination::CredentialsFile);
            assert!(wrote_file.get());
        }

        #[test]
        fn preferred_file_value_shadows_a_recovered_stale_keychain() {
            let name = "openai_api_key";
            let file = BTreeMap::from([
                (name.to_string(), "new-file-value".to_string()),
                (file_preference_key(name), "true".to_string()),
            ]);
            let read_keychain = Cell::new(false);

            let value = persisted_secret(name, Some(&file), || {
                read_keychain.set(true);
                Some("old-keychain-value".to_string())
            });

            assert_eq!(value.as_deref(), Some("new-file-value"));
            assert!(!read_keychain.get());
        }

        #[test]
        fn an_unusable_credentials_file_hides_the_keychain_value() {
            let read_keychain = Cell::new(false);
            let unreadable = Err(SecretError::Io(std::io::Error::from(
                std::io::ErrorKind::PermissionDenied,
            )));

            let value = resolve_persisted("openai_api_key", unreadable, || {
                read_keychain.set(true);
                Some("maybe-stale".to_string())
            });

            assert_eq!(value, None, "the file may mark the keychain value stale");
            assert!(!read_keychain.get());
            assert_eq!(
                resolve_persisted("openai_api_key", Err(SecretError::NoConfigDir), || {
                    Some("keychain".to_string())
                }),
                Some("keychain".to_string()),
                "without a config directory there is no file to consult"
            );
        }

        #[test]
        fn credentials_parse_errors_never_quote_the_file() {
            let error =
                toml::from_str::<BTreeMap<String, String>>("openai_api_key = sk-live-not-quoted\n")
                    .unwrap_err();

            let shown = SecretError::from(error).to_string();

            assert!(
                shown.starts_with("credentials.toml is not valid TOML"),
                "{shown}"
            );
            assert!(!shown.contains("sk-live"), "{shown}");
        }

        #[test]
        fn failed_idempotent_keychain_write_stays_keychain_first() {
            let wrote_file = Cell::new(false);
            let removed_file = Cell::new(false);

            let destination = set_with_backends(
                "openai_api_key",
                "current-value",
                |_, _| false,
                |_| Ok(Some("current-value".to_string())),
                |_, _| {
                    wrote_file.set(true);
                    Ok(())
                },
                |_| {
                    removed_file.set(true);
                    Ok(())
                },
            )
            .unwrap();

            assert_eq!(destination, SecretDestination::OsKeychain);
            assert!(!wrote_file.get());
            assert!(removed_file.get());
        }

        #[test]
        fn successful_keychain_write_removes_stale_file_fallback() {
            let removed_file = Cell::new(false);

            let destination = set_with_backends(
                "openai_api_key",
                "new-value",
                |_, _| true,
                |_| panic!("successful keychain writes do not need a readback"),
                |_, _| panic!("successful keychain writes must not fall back"),
                |_| {
                    removed_file.set(true);
                    Ok(())
                },
            )
            .unwrap();

            assert_eq!(destination, SecretDestination::OsKeychain);
            assert!(removed_file.get());
        }

        #[test]
        fn keychain_fallback_cleanup_failure_is_reported_clearly() {
            let error = set_with_backends(
                "openai_api_key",
                "new-value",
                |_, _| true,
                |_| panic!("successful keychain writes do not need a readback"),
                |_, _| panic!("successful keychain writes must not fall back"),
                |_| Err(SecretError::NoConfigDir),
            )
            .unwrap_err();

            assert!(matches!(
                error,
                SecretError::FallbackCleanup { name, source }
                    if name == "openai_api_key" && matches!(*source, SecretError::NoConfigDir)
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(wire_format: WireFormat, base_url: Option<&str>) -> ModelConfig {
        ModelConfig {
            wire_format,
            model_name: "m".into(),
            base_url: base_url.map(Into::into),
            allow_insecure_http: false,
            api_key_secret: (wire_format != WireFormat::Compat).then(|| "test_api_key".to_string()),
            auth: ModelAuth::ApiKey,
            thinking: ThinkingLevel::default(),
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

    fn config(models: &[(&str, ModelConfig)], default_model: &str) -> Config {
        Config {
            default_model: default_model.into(),
            models: models
                .iter()
                .map(|(k, m)| (k.to_string(), m.clone()))
                .collect(),
            telegram: TelegramConfig::default(),
        }
    }

    fn problems(config: &Config) -> Vec<String> {
        match config.validate() {
            Ok(()) => Vec::new(),
            Err(ConfigError::Invalid(problems)) => problems,
            Err(other) => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn a_chatgpt_plan_model_needs_no_key_and_takes_no_key_settings() {
        let mut plan = model(WireFormat::Responses, None);
        plan.api_key_secret = None;
        plan.auth = ModelAuth::ChatGpt;
        config(&[("astra", plan.clone())], "astra")
            .validate()
            .unwrap();

        let text = toml::to_string(&config(&[("astra", plan.clone())], "astra")).unwrap();
        assert!(text.contains("auth = \"chatgpt\""), "{text}");
        let keyed =
            toml::to_string(&config(&[("m", model(WireFormat::Responses, None))], "m")).unwrap();
        assert!(
            !keyed.contains("auth"),
            "the default isn't written: {keyed}"
        );

        let mut wrong = plan.clone();
        wrong.wire_format = WireFormat::Anthropic;
        wrong.api_key_secret = Some("openai_api_key".into());
        wrong.base_url = Some("https://api.openai.com/v1".into());
        let Err(ConfigError::Invalid(problems)) = config(&[("astra", wrong)], "astra").validate()
        else {
            panic!("a plan model with key settings must be refused");
        };
        for expected in [
            "needs wire_format \"responses\"",
            "takes no api_key_secret",
            "takes no base_url",
        ] {
            assert!(
                problems.iter().any(|problem| problem.contains(expected)),
                "{expected}: {problems:?}"
            );
        }
        assert!(
            !problems
                .iter()
                .any(|problem| problem.contains("requires api_key_secret")),
            "{problems:?}"
        );
    }

    #[test]
    fn valid_config_passes() {
        let mut c = config(
            &[
                ("claude", model(WireFormat::Anthropic, None)),
                (
                    "ollama",
                    model(WireFormat::Compat, Some("http://localhost:11434/v1")),
                ),
            ],
            "claude",
        );
        c.telegram.pin(1, "claude");
        c.telegram.pin(-2, "ollama");
        c.telegram.allow(-3);
        assert!(c.validate().is_ok());
    }

    #[test]
    fn missing_default_model_is_reported() {
        let c = config(&[("claude", model(WireFormat::Anthropic, None))], "gone");
        let p = problems(&c);
        assert_eq!(p.len(), 1);
        assert!(p[0].contains("default_model"), "{p:?}");
    }

    #[test]
    fn compat_without_base_url_is_reported() {
        let c = config(&[("x", model(WireFormat::Compat, None))], "x");
        let p = problems(&c);
        assert_eq!(p.len(), 1);
        assert!(p[0].contains("base_url"), "{p:?}");
    }

    #[test]
    fn chats_must_be_private_when_direct_and_pinned_to_a_defined_model() {
        let mut c = config(&[("a", model(WireFormat::Anthropic, None))], "a");
        c.telegram.chats.insert(
            42,
            ChatConfig {
                access: Access::Shared,
                model: None,
            },
        );
        c.telegram.pin(-7, "gone");
        let p = problems(&c);
        assert_eq!(p.len(), 2, "{p:?}");
        assert!(p[0].contains("-7") && p[0].contains("\"gone\""), "{p:?}");
        assert!(p[1].contains("42") && p[1].contains("private"), "{p:?}");
    }

    #[test]
    fn all_problems_reported_at_once() {
        let mut c = config(
            &[
                ("a", model(WireFormat::Compat, None)),
                ("b", model(WireFormat::Anthropic, None)),
            ],
            "missing",
        );
        c.telegram.pin(7, "c");
        assert_eq!(problems(&c).len(), 3);
    }

    #[test]
    fn chats_read_both_forms_and_write_pins_as_tables() {
        let text = r#"
default_model = "claude"

[models.claude]
wire_format = "anthropic"
model_name = "m"
api_key_secret = "k"

[telegram]
owner_user_ids = [123456789]

[telegram.chats]
-1002222222222 = { access = "private", model = "claude" }
-1001111111111 = "shared"
123456789 = "private"
"#;
        let (c, upgraded) = parse(text).unwrap();
        assert!(!upgraded);
        assert!(c.validate().is_ok());
        assert_eq!(c.telegram.access(-1001111111111), Some(Access::Shared));
        assert_eq!(c.telegram.access(123456789), Some(Access::Private));
        assert_eq!(c.telegram.pinned_model(-1002222222222), Some("claude"));
        assert_eq!(c.telegram.access(-1002222222222), Some(Access::Private));

        let written = toml::to_string_pretty(&c).unwrap();
        assert!(
            written.contains(
                "[telegram.chats]\n-1001111111111 = \"shared\"\n123456789 = \"private\"\n"
            ),
            "{written}"
        );
        assert!(
            written.contains(
                "[telegram.chats.-1002222222222]\naccess = \"private\"\nmodel = \"claude\"\n"
            ),
            "{written}"
        );
        let (back, _) = parse(&written).unwrap();
        assert_eq!(back.telegram.chats, c.telegram.chats);
    }

    #[test]
    fn a_chat_entry_names_what_it_accepts() {
        for (entry, expected) in [
            (
                "-1 = \"public\"",
                "unknown variant `public`, expected `private` or `shared`",
            ),
            ("-1 = { model = \"x\" }", "missing field `access`"),
            (
                "-1 = { access = \"shared\", modle = \"x\" }",
                "unknown field `modle`",
            ),
            (
                "-1 = 3",
                "\"private\", \"shared\", or { access = ..., model = ... }",
            ),
        ] {
            let text = format!("default_model = \"a\"\n[models]\n[telegram.chats]\n{entry}\n");
            let error = parse(&text).unwrap_err().to_string();
            assert!(error.contains(expected), "{entry}: {error}");
        }
    }

    #[test]
    fn chat_lists_of_older_versions_move_into_chats() {
        let text = r#"
default_model = "claude"

[models.claude]
wire_format = "anthropic"
model_name = "m"
api_key_secret = "k"
telegram_chat_ids = [-300]

[models.gpt]
wire_format = "responses"
model_name = "m"
api_key_secret = "k"
telegram_chat_ids = []

[telegram]
allowed_chat_ids = [123456789, -100, -200]
owner_user_ids = [123456789]
private_group_ids = [-100, -300, -999]
"#;
        let (c, upgraded) = parse(text).unwrap();
        assert!(upgraded);
        assert!(c.validate().is_ok());
        let chats = c
            .telegram
            .chats
            .iter()
            .map(|(id, chat)| (*id, chat.access, chat.model.as_deref()))
            .collect::<Vec<_>>();
        assert_eq!(
            chats,
            [
                (-300, Access::Private, Some("claude")),
                (-200, Access::Shared, None),
                (-100, Access::Private, None),
                (123456789, Access::Private, None),
            ],
            "-999 was marked private but never approved"
        );
        let written = toml::to_string_pretty(&c).unwrap();
        for old in ["allowed_chat_ids", "private_group_ids", "telegram_chat_ids"] {
            assert!(!written.contains(old), "{written}");
        }
    }

    #[test]
    fn a_chat_pinned_to_two_models_by_an_older_version_is_reported() {
        let text = r#"
default_model = "a"
[models.a]
wire_format = "compat"
model_name = "m"
telegram_chat_ids = [42]
[models.b]
wire_format = "compat"
model_name = "m"
telegram_chat_ids = [42]
"#;
        let error = parse(text).unwrap_err().to_string();
        assert!(
            error.contains("chat_id 42 is pinned to both \"a\" and \"b\""),
            "{error}"
        );
        let error = parse("default_model = \"a\"\n[telegram]\nallowed_chat_ids = \"-1\"\n")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("telegram.allowed_chat_ids must be a list of chat ids"),
            "{error}"
        );
    }

    #[test]
    fn the_chat_entry_moves_and_keeps_its_approval_without_a_pin() {
        let mut telegram = TelegramConfig::default();
        assert!(telegram.allow(-1));
        assert!(!telegram.allow(-1));
        assert!(telegram.allow(5));
        assert_eq!(telegram.access(5), Some(Access::Private));
        assert!(
            !telegram.set_access(-9, Access::Private),
            "-9 is not approved"
        );
        assert!(!telegram.is_allowed(-9));
        assert!(telegram.set_access(-1, Access::Private));
        assert!(!telegram.set_access(-1, Access::Private));

        telegram.pin(-1, "gpt");
        telegram.allow(-2);
        assert!(
            telegram.move_chat(-1, -2),
            "replaces the new id's fresh entry"
        );
        assert!(!telegram.move_chat(-1, -3));
        assert_eq!(telegram.access(-2), Some(Access::Private));
        assert_eq!(telegram.unpin(-2).as_deref(), Some("gpt"));
        assert_eq!(telegram.unpin(-2), None);
        assert!(telegram.is_allowed(-2));
        assert!(telegram.remove(-2).is_some());
        assert!(!telegram.is_allowed(-2));
    }

    #[test]
    fn empty_model_fields_and_missing_secrets_are_aggregated() {
        let mut missing = model(WireFormat::Anthropic, Some("   "));
        missing.model_name = "  ".to_string();
        missing.api_key_secret = None;
        let mut empty = model(WireFormat::Compat, Some("https://provider.example/v1"));
        empty.api_key_secret = Some("\t".to_string());
        let c = config(&[("missing", missing), ("empty", empty)], "missing");

        let p = problems(&c);

        assert_eq!(p.len(), 4, "{p:?}");
        assert!(
            p.iter().any(|problem| problem.contains("model_name")),
            "{p:?}"
        );
        assert!(
            p.iter().any(|problem| problem.contains("base_url must")),
            "{p:?}"
        );
        assert!(
            p.iter()
                .any(|problem| problem.contains("requires api_key_secret")),
            "{p:?}"
        );
        assert!(
            p.iter()
                .any(|problem| problem.contains("api_key_secret must")),
            "{p:?}"
        );
    }

    #[test]
    fn model_keys_must_roundtrip_through_single_token_commands() {
        let c = config(
            &[
                ("", model(WireFormat::Anthropic, None)),
                ("two words", model(WireFormat::Anthropic, None)),
            ],
            "",
        );

        let p = problems(&c);

        assert_eq!(p.len(), 2, "{p:?}");
        assert!(
            p.iter()
                .any(|problem| problem.contains("must not be empty"))
        );
        assert!(p.iter().any(|problem| problem.contains("whitespace")));
    }

    #[test]
    fn internal_secret_marker_prefix_is_reserved() {
        let reserved = "__tellm_prefer_credentials_file__:openai_api_key";
        let mut configured = model(WireFormat::Responses, None);
        configured.api_key_secret = Some(reserved.to_string());
        let c = config(&[("openai", configured)], "openai");

        let p = problems(&c);

        assert_eq!(p.len(), 1, "{p:?}");
        assert!(p[0].contains("reserved internal prefix"), "{p:?}");
        with_temp_config_dir(|_| {
            assert!(matches!(
                secrets::set(reserved, "value").unwrap_err(),
                secrets::SecretError::ReservedName(name) if name == reserved
            ));
            assert_eq!(secrets::get(reserved), None);
        });
    }

    #[test]
    fn credentialed_custom_url_requires_https_but_keyless_loopback_is_allowed() {
        let credentialed = model(WireFormat::Responses, Some("http://provider.example/v1"));
        let keyless_loopback = model(WireFormat::Compat, Some("http://127.0.0.1:11434/v1"));
        let c = config(
            &[("credentialed", credentialed), ("ollama", keyless_loopback)],
            "credentialed",
        );

        let p = problems(&c);

        assert_eq!(p.len(), 1, "{p:?}");
        assert!(p[0].contains("https://"), "{p:?}");
    }

    #[test]
    fn keyless_remote_http_endpoint_requires_explicit_opt_in() {
        let mut remote = model(WireFormat::Compat, Some("http://192.168.1.20:11434/v1"));
        let c = config(&[("remote", remote.clone())], "remote");

        let p = problems(&c);

        assert_eq!(p.len(), 1, "{p:?}");
        assert!(p[0].contains("allow_insecure_http = true"), "{p:?}");

        remote.allow_insecure_http = true;
        assert!(config(&[("remote", remote)], "remote").validate().is_ok());
    }

    #[test]
    fn insecure_http_opt_in_never_permits_credentials() {
        let mut credentialed = model(WireFormat::Compat, Some("http://192.168.1.20:11434/v1"));
        credentialed.api_key_secret = Some("ollama_api_key".to_string());
        credentialed.allow_insecure_http = true;

        let p = problems(&config(&[("remote", credentialed)], "remote"));

        assert_eq!(p.len(), 1, "{p:?}");
        assert!(p[0].contains("credential-bearing"), "{p:?}");
    }

    #[test]
    fn insecure_http_opt_in_does_not_permit_other_schemes() {
        let mut remote = model(WireFormat::Compat, Some("ftp://192.168.1.20:11434/v1"));
        remote.allow_insecure_http = true;

        let p = problems(&config(&[("remote", remote)], "remote"));

        assert_eq!(p.len(), 1, "{p:?}");
        assert!(p[0].contains("must use https://"), "{p:?}");
    }

    #[test]
    fn credentialed_https_custom_url_is_valid() {
        let c = config(
            &[(
                "proxy",
                model(WireFormat::Responses, Some("HTTPS://provider.example/v1")),
            )],
            "proxy",
        );

        assert!(c.validate().is_ok());
    }

    #[test]
    fn malformed_urls_and_embedded_credentials_are_rejected() {
        let c = config(
            &[
                ("malformed", model(WireFormat::Responses, Some("https://"))),
                (
                    "embedded",
                    model(
                        WireFormat::Responses,
                        Some("https://user:password@provider.example/v1"),
                    ),
                ),
            ],
            "malformed",
        );

        let p = problems(&c);

        assert_eq!(p.len(), 2, "{p:?}");
        assert!(
            p.iter()
                .any(|problem| problem.contains("valid absolute URL"))
        );
        assert!(
            p.iter()
                .any(|problem| problem.contains("embedded credentials"))
        );
    }

    #[test]
    fn config_roundtrips_through_toml() {
        let mut c = config(&[("claude", model(WireFormat::Anthropic, None))], "claude");
        c.telegram.pin(1, "claude");
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(!text.contains("allow_insecure_http"));
        assert!(!text.contains("max_effort"), "{text}");
        assert!(!text.contains("off_effort"), "{text}");
        assert!(!text.contains("max_output_tokens"), "{text}");
        let back: Config = toml::from_str(&text).unwrap();
        assert!(back.validate().is_ok());
        assert_eq!(back.default_model, "claude");
        assert_eq!(back.telegram.pinned_model(1), Some("claude"));
        assert!(!back.models["claude"].allow_insecure_http);
        assert_eq!(back.models["claude"].max_effort, None);
        assert_eq!(back.models["claude"].off_effort, None);
    }

    #[test]
    fn max_effort_roundtrips_through_toml_and_is_optional() {
        let mut gpt = model(WireFormat::Responses, None);
        gpt.max_effort = Some("max".to_string());
        let c = config(&[("gpt", gpt)], "gpt");

        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.contains("max_effort = \"max\""), "{text}");
        let back: Config = toml::from_str(&text).unwrap();

        assert_eq!(back.models["gpt"].max_effort.as_deref(), Some("max"));
        assert!(back.validate().is_ok());

        // A config written before the setting existed still loads.
        let legacy: Config = toml::from_str(
            "default_model = \"gpt\"\n\n[models.gpt]\nwire_format = \"responses\"\nmodel_name = \"m\"\napi_key_secret = \"k\"\n",
        )
        .unwrap();
        assert_eq!(legacy.models["gpt"].max_effort, None);
        assert!(legacy.validate().is_ok());
    }

    #[test]
    fn max_effort_must_be_one_token() {
        for bad in ["", " ", "x high", "max\n"] {
            let mut gpt = model(WireFormat::Responses, None);
            gpt.max_effort = Some(bad.to_string());
            let c = config(&[("gpt", gpt)], "gpt");

            let p = problems(&c);

            assert_eq!(p.len(), 1, "{bad:?}: {p:?}");
            assert!(p[0].contains("max_effort"), "{bad:?}: {p:?}");
        }
    }

    #[test]
    fn off_effort_roundtrips_through_toml_and_is_optional() {
        let mut meta = model(WireFormat::Responses, None);
        meta.off_effort = Some("minimal".to_string());
        let c = config(&[("meta", meta)], "meta");

        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.contains("off_effort = \"minimal\""), "{text}");
        let back: Config = toml::from_str(&text).unwrap();

        assert_eq!(back.models["meta"].off_effort.as_deref(), Some("minimal"));
        assert!(back.validate().is_ok());

        // A config written before the setting existed still loads.
        let legacy: Config = toml::from_str(
            "default_model = \"meta\"\n\n[models.meta]\nwire_format = \"responses\"\nmodel_name = \"m\"\napi_key_secret = \"k\"\n",
        )
        .unwrap();
        assert_eq!(legacy.models["meta"].off_effort, None);
        assert!(legacy.validate().is_ok());
    }

    #[test]
    fn max_output_tokens_roundtrips_through_toml_and_is_optional() {
        let mut claude = model(WireFormat::Anthropic, None);
        claude.max_output_tokens = Some(21_000);
        let c = config(&[("claude", claude)], "claude");

        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.contains("max_output_tokens = 21000"), "{text}");
        let back: Config = toml::from_str(&text).unwrap();

        assert_eq!(back.models["claude"].max_output_tokens, Some(21_000));
        assert!(back.validate().is_ok());

        // A config written before the setting existed still loads.
        let legacy: Config = toml::from_str(
            "default_model = \"claude\"\n\n[models.claude]\nwire_format = \"anthropic\"\nmodel_name = \"m\"\napi_key_secret = \"k\"\n",
        )
        .unwrap();
        assert_eq!(legacy.models["claude"].max_output_tokens, None);
        assert!(legacy.validate().is_ok());
    }

    #[test]
    fn price_roundtrips_through_toml_as_a_model_subtable_and_is_optional() {
        let mut gpt = model(WireFormat::Responses, None);
        gpt.price = Some(ModelPrice {
            input: 8.0,
            cached_input: Some(0.4),
            cache_write: Some(10.0),
            output: 40.0,
            web_search: Some(10.0),
            long_context: None,
        });
        let c = config(&[("gpt", gpt)], "gpt");

        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.contains("[models.gpt.price]"), "{text}");
        let back: Config = toml::from_str(&text).unwrap();
        assert_eq!(back.models["gpt"].price, c.models["gpt"].price);
        assert!(back.validate().is_ok());

        let minimal: Config = toml::from_str(
            "default_model = \"gpt\"\n\n[models.gpt]\nwire_format = \"responses\"\nmodel_name = \"m\"\napi_key_secret = \"k\"\n\n[models.gpt.price]\ninput = 2\noutput = 10\n",
        )
        .unwrap();
        let price = minimal.models["gpt"].price.unwrap();
        assert_eq!((price.input, price.output), (2.0, 10.0));
        assert_eq!(price.cached_input, None);
        assert!(minimal.validate().is_ok());

        let misspelled = toml::from_str::<Config>(
            "default_model = \"gpt\"\n\n[models.gpt]\nwire_format = \"responses\"\nmodel_name = \"m\"\napi_key_secret = \"k\"\n\n[models.gpt.price]\ninput = 2\noutput = 10\ncached = 1\n",
        );
        assert!(
            misspelled.is_err(),
            "unknown price fields must not be ignored"
        );
    }

    #[test]
    fn plan_price_is_optional_and_long_context_uses_only_this_replys_input() {
        let mut c: Config = toml::from_str(
            r#"
            default_model = "astra"
            [models.astra]
            wire_format = "responses"
            model_name = "gpt-6.3-astra"
            auth = "chatgpt"
            [models.astra.price]
            input = 3
            cached_input = 1
            cache_write = 4
            output = 7
            web_search = 10
            [models.astra.price.long_context]
            above_input_tokens = 2000
            input_multiplier = 2
            output_multiplier = 1.5
        "#,
        )
        .unwrap();
        c.validate().unwrap();
        let back: Config = toml::from_str(&toml::to_string(&c).unwrap()).unwrap();
        let price = c.models["astra"].price.unwrap();
        assert_eq!(back.models["astra"].price, Some(price));
        let mut usage = tellm_core::Usage {
            input_tokens: 1000,
            cached_input_tokens: 600,
            cache_write_tokens: 400,
            output_tokens: 1000,
            web_searches: 1,
            ..Default::default()
        };
        assert!((price.cost_usd(&usage) - 0.0222).abs() < 1e-9);
        usage.cached_input_tokens += 1;
        assert!((price.cost_usd(&usage) - 0.030902).abs() < 1e-9);

        let tier = c
            .models
            .get_mut("astra")
            .unwrap()
            .price
            .as_mut()
            .unwrap()
            .long_context
            .as_mut()
            .unwrap();
        tier.above_input_tokens = 0;
        tier.input_multiplier = -1.0;
        tier.output_multiplier = f64::NAN;
        let problems = c.validate().unwrap_err().to_string();
        for field in [
            "above_input_tokens",
            "input_multiplier",
            "output_multiplier",
        ] {
            assert!(
                problems.contains(&format!("price.long_context.{field}")),
                "{problems}"
            );
        }
    }

    #[test]
    fn price_values_must_be_finite_and_non_negative() {
        let mut gpt = model(WireFormat::Responses, None);
        gpt.price = Some(ModelPrice {
            input: -1.0,
            cached_input: Some(f64::NAN),
            cache_write: None,
            output: f64::INFINITY,
            web_search: Some(0.0),
            long_context: None,
        });
        let error = config(&[("gpt", gpt)], "gpt")
            .validate()
            .unwrap_err()
            .to_string();
        assert!(error.contains("price.input"), "{error}");
        assert!(error.contains("price.cached_input"), "{error}");
        assert!(error.contains("price.output"), "{error}");
        assert!(!error.contains("price.web_search"), "{error}");
    }

    #[test]
    fn price_cost_applies_each_rate_and_falls_back_to_input_for_cache_tokens() {
        let usage = tellm_core::Usage {
            input_tokens: 1_000_000,
            cached_input_tokens: 2_000_000,
            cache_write_tokens: 1_000_000,
            output_tokens: 500_000,
            reasoning_tokens: 400_000,
            web_searches: 3,
            other_web_actions: 2,
            reported_cost_usd: None,
            context_tokens: None,
        };
        let full = ModelPrice {
            input: 8.0,
            cached_input: Some(0.4),
            cache_write: Some(10.0),
            output: 40.0,
            web_search: Some(10.0),
            long_context: None,
        };
        // 8 + 0.8 + 10 + 20 + 0.03
        assert!((full.cost_usd(&usage) - 38.83).abs() < 1e-9);

        let minimal = ModelPrice {
            input: 2.0,
            cached_input: None,
            cache_write: None,
            output: 10.0,
            web_search: None,
            long_context: None,
        };
        // 2 + 4 + 2 + 5, searches free
        assert!((minimal.cost_usd(&usage) - 13.0).abs() < 1e-9);
    }

    #[test]
    fn researcher_roundtrips_through_toml_and_is_optional() {
        let mut astra = model(WireFormat::Responses, None);
        astra.researcher = Some("sol".to_string());
        let c = config(
            &[
                ("astra", astra),
                ("sol", model(WireFormat::Responses, None)),
            ],
            "astra",
        );

        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.contains("researcher = \"sol\""), "{text}");
        assert_eq!(
            text.matches("researcher").count(),
            1,
            "unset is not written: {text}"
        );
        let back: Config = toml::from_str(&text).unwrap();
        assert_eq!(back.models["astra"].researcher.as_deref(), Some("sol"));
        assert_eq!(back.models["sol"].researcher, None);
        assert!(back.validate().is_ok(), "{:?}", back.validate());
    }

    #[test]
    fn researcher_must_name_another_model_that_can_search() {
        let with_researcher = |wire_format, researcher: &str| {
            let mut main = model(wire_format, None);
            main.researcher = Some(researcher.to_string());
            main
        };
        let local = model(WireFormat::Compat, Some("http://localhost:11434/v1"));

        let cases = [
            (
                config(
                    &[("astra", with_researcher(WireFormat::Responses, "nope"))],
                    "astra",
                ),
                "is not defined",
            ),
            (
                config(
                    &[("astra", with_researcher(WireFormat::Responses, "astra"))],
                    "astra",
                ),
                "another model",
            ),
            (
                config(
                    &[
                        ("astra", with_researcher(WireFormat::Responses, "local")),
                        ("local", local),
                    ],
                    "astra",
                ),
                "can't search",
            ),
            (
                config(
                    &[
                        ("astra", with_researcher(WireFormat::Responses, "sol")),
                        ("sol", with_researcher(WireFormat::Responses, "nano")),
                        ("nano", model(WireFormat::Responses, None)),
                    ],
                    "astra",
                ),
                "of its own",
            ),
        ];
        for (c, expected) in cases {
            let p = problems(&c);
            assert_eq!(p.len(), 1, "{expected}: {p:?}");
            assert!(p[0].contains(expected), "{expected}: {p:?}");
        }

        // Responses and Anthropic models can call the research function;
        // Gemini and chat-completions models can't.
        for (wire_format, allowed) in [
            (WireFormat::Responses, true),
            (WireFormat::Anthropic, true),
            (WireFormat::Gemini, false),
            (WireFormat::Compat, false),
        ] {
            let mut main = with_researcher(wire_format, "sol");
            if wire_format == WireFormat::Compat {
                main.base_url = Some("https://example.com/v1".to_string());
            }
            let c = config(
                &[("main", main), ("sol", model(WireFormat::Responses, None))],
                "main",
            );
            let p = problems(&c);
            if allowed {
                assert!(p.is_empty(), "{wire_format:?}: {p:?}");
            } else {
                assert_eq!(p.len(), 1, "{wire_format:?}: {p:?}");
                assert!(p[0].contains("responses and anthropic"), "{p:?}");
            }
        }
    }

    #[test]
    fn max_output_tokens_must_be_positive_and_on_an_anthropic_model() {
        let mut claude = model(WireFormat::Anthropic, None);
        claude.max_output_tokens = Some(0);
        let p = problems(&config(&[("claude", claude)], "claude"));
        assert_eq!(p.len(), 1, "{p:?}");
        assert!(p[0].contains("greater than zero"), "{p:?}");

        // The other wire formats send no output limit, so the setting would
        // be silently ignored there.
        for wire_format in [WireFormat::Responses, WireFormat::Gemini] {
            let mut other = model(wire_format, None);
            other.max_output_tokens = Some(21_000);
            let p = problems(&config(&[("other", other)], "other"));
            assert_eq!(p.len(), 1, "{wire_format:?}: {p:?}");
            assert!(p[0].contains("anthropic wire format"), "{p:?}");
        }
    }

    #[test]
    fn off_effort_must_be_one_token() {
        for bad in ["", " ", "very low", "none\n"] {
            let mut gpt = model(WireFormat::Responses, None);
            gpt.off_effort = Some(bad.to_string());
            let c = config(&[("gpt", gpt)], "gpt");

            let p = problems(&c);

            assert_eq!(p.len(), 1, "{bad:?}: {p:?}");
            assert!(p[0].contains("off_effort"), "{bad:?}: {p:?}");
        }
    }

    #[test]
    fn insecure_http_opt_in_roundtrips_through_toml() {
        let mut remote = model(WireFormat::Compat, Some("http://ollama.lan:11434/v1"));
        remote.allow_insecure_http = true;
        let c = config(&[("ollama", remote)], "ollama");

        let text = toml::to_string_pretty(&c).unwrap();
        assert!(text.contains("allow_insecure_http = true"), "{text}");
        let back: Config = toml::from_str(&text).unwrap();

        assert!(back.models["ollama"].allow_insecure_http);
        assert!(back.validate().is_ok());
    }

    #[test]
    fn concurrent_atomic_writers_never_collide_or_publish_partial_toml() {
        const WRITERS: usize = 12;

        with_temp_config_dir(|dir| {
            let path = dir.join("concurrent.toml");
            let candidates = (0..WRITERS)
                .map(|writer| {
                    format!(
                        "writer = {writer}\npayload = \"{}\"\n",
                        char::from(b'a' + writer as u8)
                            .to_string()
                            .repeat(128 * 1024)
                    )
                })
                .collect::<Vec<_>>();
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(WRITERS));
            let handles = candidates
                .iter()
                .cloned()
                .map(|candidate| {
                    let path = path.clone();
                    let barrier = std::sync::Arc::clone(&barrier);
                    std::thread::spawn(move || {
                        barrier.wait();
                        write_atomic(&path, &candidate)
                    })
                })
                .collect::<Vec<_>>();

            for handle in handles {
                handle.join().unwrap().unwrap();
            }

            let published = std::fs::read_to_string(&path).unwrap();
            let parsed: toml::Value = toml::from_str(&published).unwrap();
            assert!(parsed.get("writer").is_some());
            assert!(candidates.iter().any(|candidate| candidate == &published));
            assert_no_atomic_temps(dir, "concurrent.toml");
        });
    }

    #[cfg(unix)]
    #[test]
    fn atomic_writes_go_through_a_symlink_to_its_target() {
        with_temp_config_dir(|dir| {
            let dotfiles = dir.join("dotfiles");
            std::fs::create_dir(&dotfiles).unwrap();
            let real = dotfiles.join("config.toml");
            std::fs::write(&real, "value = 0\n").unwrap();
            let link = dir.join("config.toml");
            std::os::unix::fs::symlink(&real, &link).unwrap();

            write_atomic(&link, "value = 1\n").unwrap();
            write_atomic_private(&link, "value = 2\n").unwrap();

            assert!(
                std::fs::symlink_metadata(&link)
                    .unwrap()
                    .file_type()
                    .is_symlink(),
                "the link is kept"
            );
            assert_eq!(std::fs::read_to_string(&real).unwrap(), "value = 2\n");
            assert_no_atomic_temps(dir, "config.toml");
            assert_no_atomic_temps(&dotfiles, "config.toml");

            let dangling = dir.join("dangling.toml");
            std::os::unix::fs::symlink(dir.join("missing.toml"), &dangling).unwrap();
            assert!(write_atomic(&dangling, "value = 3\n").is_err());
            assert!(!dir.join("missing.toml").exists());
        });
    }

    #[test]
    fn failed_atomic_rename_cleans_up_its_unique_temp_file() {
        with_temp_config_dir(|dir| {
            let target = dir.join("destination.toml");
            std::fs::create_dir(&target).unwrap();

            assert!(write_atomic(&target, "value = 1\n").is_err());
            assert_no_atomic_temps(dir, "destination.toml");
        });
    }

    #[test]
    fn post_rename_directory_sync_failure_is_still_a_committed_write() {
        with_temp_config_dir(|dir| {
            let target = dir.join("committed.toml");
            let tmp = dir.join(".committed.toml.test-tmp");
            std::fs::write(&tmp, "value = 2\n").unwrap();

            publish_atomic_file_with_sync(&target, &tmp, |_| {
                Err(std::io::Error::other("injected directory sync failure"))
            })
            .expect("rename already committed the new file");

            assert_eq!(std::fs::read_to_string(target).unwrap(), "value = 2\n");
            assert!(!tmp.exists());
        });
    }

    #[test]
    fn secrets_file_roundtrip_uses_credentials_toml() {
        with_temp_config_dir(|dir| {
            let destination = secrets::set("anthropic_api_key", "sk-ant-test").unwrap();

            assert_eq!(destination, secrets::SecretDestination::CredentialsFile);
            assert_eq!(
                secrets::get("anthropic_api_key"),
                Some("sk-ant-test".to_string())
            );
            let text = std::fs::read_to_string(dir.join("credentials.toml")).unwrap();
            assert!(text.contains("anthropic_api_key"));
            assert!(text.contains("sk-ant-test"));
        });
    }

    #[test]
    fn set_nonempty_trims_and_skips_empty_values() {
        with_temp_config_dir(|_dir| {
            assert_eq!(
                secrets::set_nonempty("openai_api_key", "   ").unwrap(),
                None
            );
            assert_eq!(
                secrets::set_nonempty("openai_api_key", " sk-openai ").unwrap(),
                Some(secrets::SecretDestination::CredentialsFile)
            );
            assert_eq!(
                secrets::get("openai_api_key"),
                Some("sk-openai".to_string())
            );
        });
    }

    #[test]
    fn secret_destination_messages_are_operator_facing() {
        assert_eq!(
            secrets::SecretDestination::OsKeychain.status_message(),
            "stored in OS keychain"
        );
        assert_eq!(
            secrets::SecretDestination::CredentialsFile.status_message(),
            "stored in credentials.toml (0600)"
        );
        assert_eq!(
            secrets::SecretDestination::OsKeychain.location_label(),
            "the OS keychain"
        );
        assert_eq!(
            secrets::SecretDestination::CredentialsFile.location_label(),
            "credentials.toml (0600)"
        );
    }

    #[test]
    fn secrets_file_preserves_existing_entries() {
        with_temp_config_dir(|_dir| {
            secrets::set("telegram_bot_token", "bot-token").unwrap();
            secrets::set("openai_api_key", "sk-openai").unwrap();

            assert_eq!(
                secrets::get("telegram_bot_token"),
                Some("bot-token".to_string())
            );
            assert_eq!(
                secrets::get("openai_api_key"),
                Some("sk-openai".to_string())
            );
        });
    }

    #[test]
    fn env_secret_overrides_file_secret() {
        with_temp_config_dir(|_dir| {
            secrets::set("test_secret", "file-value").unwrap();
            // Rust 2024 marks process environment mutation unsafe because it is
            // global; this test holds TEST_LOCK for the whole mutation window.
            unsafe {
                std::env::set_var("TELLM_TEST_SECRET", "env-value");
            }
            assert_eq!(secrets::get("test_secret"), Some("env-value".to_string()));
            let error = secrets::set("test_secret", "rotated-value").unwrap_err();
            assert!(matches!(
                error,
                secrets::SecretError::EnvironmentOverride { name, variable }
                    if name == "test_secret" && variable == "TELLM_TEST_SECRET"
            ));
            unsafe {
                std::env::remove_var("TELLM_TEST_SECRET");
            }
        });
    }

    #[test]
    fn missing_secret_returns_none() {
        with_temp_config_dir(|_dir| {
            assert_eq!(secrets::get("missing"), None);
        });
    }

    #[cfg(unix)]
    #[test]
    fn credentials_file_permissions_are_0600() {
        use std::os::unix::fs::PermissionsExt;

        with_temp_config_dir(|dir| {
            secrets::set("openai_api_key", "sk-openai").unwrap();

            let mode = std::fs::metadata(dir.join("credentials.toml"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        });
    }

    #[cfg(unix)]
    #[test]
    fn private_files_are_written_0600_and_tightened_when_loosened() {
        use std::os::unix::fs::PermissionsExt;

        with_temp_config_dir(|dir| {
            let path = dir.join("private.md");
            let mode = |path: &std::path::Path| {
                std::fs::metadata(path).unwrap().permissions().mode() & 0o777
            };

            write_atomic_private(&path, "- fact\n").unwrap();
            assert_eq!(mode(&path), 0o600);
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "- fact\n");

            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
            restrict_to_owner(&path).unwrap();
            assert_eq!(mode(&path), 0o600);
        });
    }

    #[test]
    fn summary_tokens_roundtrips_validates_positive_and_rejects_chatgpt_plan() {
        let valid_toml = r#"
default_model = "local"

[models.local]
wire_format = "compat"
model_name = "muse-glimmer-1.5:30b-nvfp4"
base_url = "http://localhost:11434/v1"
summary_tokens = 24000

[models.default_budget]
wire_format = "anthropic"
model_name = "claude-fable-5-2"
api_key_secret = "anthropic_api_key"
"#;
        let (config, upgraded) = parse(valid_toml).unwrap();
        assert!(!upgraded);
        config.validate().unwrap();
        assert_eq!(config.models["local"].summary_tokens, Some(24_000));
        assert_eq!(config.models["local"].summary_token_threshold(), 24_000);
        assert_eq!(config.models["default_budget"].summary_tokens, None);
        assert_eq!(
            config.models["default_budget"].summary_token_threshold(),
            DEFAULT_SUMMARY_TOKENS
        );
        let serialized = toml::to_string_pretty(&config).unwrap();
        assert!(
            serialized.contains("summary_tokens = 24000"),
            "configured summary_tokens must survive TOML round-trip:\n{serialized}"
        );
        assert!(
            !serialized.contains("summary_tokens = 150000"),
            "unset summary_tokens must be omitted on serialize:\n{serialized}"
        );

        let negative_toml = r#"
default_model = "local"

[models.local]
wire_format = "compat"
model_name = "m"
base_url = "http://localhost:11434/v1"
summary_tokens = -100
"#;
        assert!(
            parse(negative_toml).is_err(),
            "negative summary_tokens must fail TOML parsing"
        );

        let zero_toml = r#"
default_model = "local"

[models.local]
wire_format = "compat"
model_name = "m"
base_url = "http://localhost:11434/v1"
summary_tokens = 0
"#;
        let (zero_cfg, _) = parse(zero_toml).unwrap();
        let err = zero_cfg
            .validate()
            .expect_err("summary_tokens = 0 must fail validation");
        assert!(
            err.to_string().contains("summary_tokens"),
            "validation error should name summary_tokens: {err}"
        );

        let chatgpt_toml = r#"
default_model = "astra"

[models.astra]
wire_format = "responses"
model_name = "gpt-6.3-astra"
auth = "chatgpt"
summary_tokens = 200000
"#;
        let (plan_cfg, _) = parse(chatgpt_toml).unwrap();
        let err = plan_cfg
            .validate()
            .expect_err("auth = chatgpt must reject summary_tokens");
        assert!(
            err.to_string().contains("summary_tokens"),
            "validation error should name summary_tokens: {err}"
        );
    }

    #[test]
    fn context_window_roundtrips_and_must_be_positive() {
        let valid_toml = r#"
default_model = "future"

[models.future]
wire_format = "anthropic"
model_name = "claude-fable-6"
api_key_secret = "anthropic_api_key"
context_window = 2000000

[models.plan]
wire_format = "responses"
model_name = "gpt-6.3-astra"
auth = "chatgpt"
context_window = 400000

[models.unset]
wire_format = "compat"
model_name = "local-model"
base_url = "http://localhost:11434/v1"
"#;
        let (config, upgraded) = parse(valid_toml).unwrap();
        assert!(!upgraded);
        config.validate().unwrap();
        assert_eq!(config.models["future"].context_window, Some(2_000_000));
        assert_eq!(config.models["plan"].context_window, Some(400_000));
        assert_eq!(config.models["unset"].context_window, None);
        let serialized = toml::to_string_pretty(&config).unwrap();
        assert!(
            serialized.contains("context_window = 2000000"),
            "{serialized}"
        );
        assert!(
            serialized.contains("context_window = 400000"),
            "{serialized}"
        );
        assert_eq!(
            serialized.matches("context_window").count(),
            2,
            "{serialized}"
        );

        let negative_toml = r#"
default_model = "m"

[models.m]
wire_format = "compat"
model_name = "m"
base_url = "http://localhost:11434/v1"
context_window = -1
"#;
        assert!(parse(negative_toml).is_err());

        let zero_toml = r#"
default_model = "m"

[models.m]
wire_format = "compat"
model_name = "m"
base_url = "http://localhost:11434/v1"
context_window = 0
"#;
        let (zero_cfg, _) = parse(zero_toml).unwrap();
        let err = zero_cfg
            .validate()
            .expect_err("context_window = 0 must fail validation");
        assert!(err.to_string().contains("context_window"), "{err}");
    }

    #[test]
    fn model_request_table_roundtrips_and_validates_reserved_keys_and_json_values() {
        let valid_toml = r#"
default_model = "openai"

[models.openai]
wire_format = "responses"
model_name = "gpt-6.3-astra"
api_key_secret = "openai_api_key"

[models.openai.request]
z_service_tier = "priority"
max_output_tokens = 16000
stop = ["END"]

[models.openai.request.a_text]
verbosity = "low"

[models.openai.request.reasoning]
summary = "auto"

[models.gemini]
wire_format = "gemini"
model_name = "gemini-4-carbon"
api_key_secret = "gemini_api_key"

[models.gemini.request.generation_config]
max_output_tokens = 8192
seed = 7

[models.claude]
wire_format = "anthropic"
model_name = "claude-fable-5-2"
api_key_secret = "anthropic_api_key"

[models.claude.request]
service_tier = "auto"

[models.claude.request.output_config]
format = { type = "json_object" }

[models.local]
wire_format = "compat"
model_name = "m"
base_url = "http://localhost:11434/v1"

[models.local.request]
max_tokens = 4096
temperature = 0.2
"#;
        let (config, upgraded) = parse(valid_toml).unwrap();
        assert!(!upgraded);
        config.validate().unwrap();
        let serialized = toml::to_string_pretty(&config).unwrap();
        assert!(
            serialized.contains("max_output_tokens = 16000")
                && serialized.contains("verbosity = \"low\"")
                && serialized.contains("summary = \"auto\"")
                && serialized.contains("max_tokens = 4096"),
            "request pass-through fields must survive TOML round-trip:\n{serialized}"
        );
        let (reparsed, _) = parse(&serialized).unwrap();
        reparsed.validate().unwrap();

        let invalid_cases = [
            (
                "anthropic max_tokens",
                r#"
default_model = "m"
[models.m]
wire_format = "anthropic"
model_name = "claude-fable-5-2"
api_key_secret = "k"
[models.m.request]
max_tokens = 1000
"#,
                "max_tokens",
            ),
            (
                "anthropic output_config.effort",
                r#"
default_model = "m"
[models.m]
wire_format = "anthropic"
model_name = "claude-fable-5-2"
api_key_secret = "k"
[models.m.request.output_config]
effort = "low"
"#,
                "output_config.effort",
            ),
            (
                "anthropic non-table output_config",
                r#"
default_model = "m"
[models.m]
wire_format = "anthropic"
model_name = "claude-fable-5-2"
api_key_secret = "k"
[models.m.request]
output_config = "bad"
"#,
                "output_config",
            ),
            (
                "responses store",
                r#"
default_model = "m"
[models.m]
wire_format = "responses"
model_name = "gpt-6.3-astra"
api_key_secret = "k"
[models.m.request]
store = true
"#,
                "store",
            ),
            (
                "responses reasoning.effort",
                r#"
default_model = "m"
[models.m]
wire_format = "responses"
model_name = "gpt-6.3-astra"
api_key_secret = "k"
[models.m.request.reasoning]
effort = "high"
"#,
                "reasoning.effort",
            ),
            (
                "chatgpt plan request table",
                r#"
default_model = "m"
[models.m]
wire_format = "responses"
model_name = "gpt-6.3-astra"
auth = "chatgpt"
[models.m.request]
service_tier = "priority"
"#,
                "request",
            ),
            (
                "gemini generation_config.thinking_level",
                r#"
default_model = "m"
[models.m]
wire_format = "gemini"
model_name = "gemini-4-carbon"
api_key_secret = "k"
[models.m.request.generation_config]
thinking_level = "low"
"#,
                "generation_config.thinking_level",
            ),
            (
                "gemini stream",
                r#"
default_model = "m"
[models.m]
wire_format = "gemini"
model_name = "gemini-4-carbon"
api_key_secret = "k"
[models.m.request]
stream = true
"#,
                "stream",
            ),
            (
                "compat reasoning_effort",
                r#"
default_model = "m"
[models.m]
wire_format = "compat"
model_name = "m"
base_url = "http://localhost:11434/v1"
[models.m.request]
reasoning_effort = "high"
"#,
                "reasoning_effort",
            ),
            (
                "non-finite float",
                r#"
default_model = "m"
[models.m]
wire_format = "compat"
model_name = "m"
base_url = "http://localhost:11434/v1"
[models.m.request]
temperature = nan
"#,
                "temperature",
            ),
            (
                "toml datetime",
                r#"
default_model = "m"
[models.m]
wire_format = "compat"
model_name = "m"
base_url = "http://localhost:11434/v1"
[models.m.request]
created = 2026-12-21
"#,
                "created",
            ),
        ];

        for (label, text, expected) in invalid_cases {
            let (cfg, _) = parse(text).unwrap_or_else(|err| panic!("{label}: parse failed: {err}"));
            let err = cfg
                .validate()
                .err()
                .unwrap_or_else(|| panic!("{label}: expected validation failure"));
            assert!(
                err.to_string().contains(expected),
                "{label}: expected error mentioning {expected:?}, got {err}"
            );
        }
    }

    fn with_temp_config_dir(test: impl FnOnce(&std::path::Path)) {
        let _guard = TEST_LOCK
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let temp = TempConfigDir::new();

        test(&temp.path);
    }

    fn assert_no_atomic_temps(dir: &std::path::Path, file_name: &str) {
        let prefix = format!(".{file_name}.tmp-");
        let leftovers = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .filter(|name| name.to_string_lossy().starts_with(&prefix))
            .collect::<Vec<_>>();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
    }

    struct TempConfigDir {
        path: std::path::PathBuf,
    }

    impl TempConfigDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "tellm-config-test-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&path).unwrap();
            set_test_config_dir_override(Some(path.clone()));
            secrets::disable_keychain_for_tests(true);
            Self { path }
        }
    }

    impl Drop for TempConfigDir {
        fn drop(&mut self) {
            secrets::disable_keychain_for_tests(false);
            set_test_config_dir_override(None);
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    static TEST_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
}
