use std::collections::BTreeMap;
use std::io::{BufRead, Write};

use tellm_config::{
    Config, LongContextPrice, ModelConfig, ModelPrice, TelegramConfig, WireFormat, config_path,
    secrets,
};
use tellm_core::ThinkingLevel;
use tellm_telegram::Telegram;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ProviderPreset {
    pub(crate) key: &'static str,
    pub(crate) label: &'static str,
    pub(crate) wire_format: WireFormat,
    pub(crate) model_name: &'static str,
    pub(crate) base_url: Option<&'static str>,
    pub(crate) api_key_secret: &'static str,
    /// Written to the model's `max_effort` config: the provider value for
    /// `thinking = "max"`. `None` leaves the wire format's default tier.
    pub(crate) max_effort: Option<&'static str>,
    /// Written to the model's `off_effort` config: the provider value for
    /// `thinking = "off"`. `None` sends no reasoning setting, so the
    /// provider's default applies.
    pub(crate) off_effort: Option<&'static str>,
    /// Written to the model's `max_output_tokens` config. `None` leaves the
    /// wire format's default; only Anthropic models take a value.
    pub(crate) max_output_tokens: Option<u32>,
    /// Written to the model's `summary_tokens` config when vendor guidance
    /// supports a threshold other than tellm's 150,000-token default.
    pub(crate) summary_tokens: Option<u64>,
    /// Written to the model's `price` config, for the per-reply cost line.
    /// `None` when the provider reports its own cost or when tellm could not
    /// check the list price against the provider's pricing page.
    pub(crate) price: Option<ModelPrice>,
}

/// The built-in provider catalog, shared with /model add.
pub(crate) fn provider_presets() -> &'static [ProviderPreset] {
    PROVIDER_PRESETS
}

pub(crate) fn preset_by_key(key: &str) -> Option<&'static ProviderPreset> {
    PROVIDER_PRESETS
        .iter()
        .find(|preset| preset.key.eq_ignore_ascii_case(key))
}

pub(crate) fn model_config_from_preset(preset: &ProviderPreset) -> ModelConfig {
    ModelConfig {
        wire_format: preset.wire_format,
        model_name: preset.model_name.to_string(),
        base_url: preset.base_url.map(str::to_string),
        allow_insecure_http: false,
        api_key_secret: Some(preset.api_key_secret.to_string()),
        auth: tellm_config::ModelAuth::ApiKey,
        thinking: ThinkingLevel::default(),
        max_effort: preset.max_effort.map(str::to_string),
        off_effort: preset.off_effort.map(str::to_string),
        max_output_tokens: preset.max_output_tokens,
        summary_tokens: preset.summary_tokens,
        context_window: None,
        price: preset.price,
        researcher: None,
        request: BTreeMap::new(),
    }
}

// Each preset is its lab's most capable model that an ordinary API key can
// call; that is what tellm is for. All checked 2026-11-16 and rechecked
// 2026-11-19 and 2026-12-12, when only OpenAI's had changed, and 2026-11-27,
// when none had:
// - platform.claude.com model docs: Claude Fable 5.2 uses ID claude-fable-5-2
//   and is Anthropic's most capable generally available model (Claude Mythos
//   5.2 is limited to verified organizations). Thinking is always adaptive,
//   and effort accepts low/medium/high/xhigh/max.
// - developers.openai.com API model docs (2026-12-12): GPT-6.3 Astra uses ID
//   gpt-6.3-astra and is the flagship ("use GPT-6.3 Astra, our flagship
//   model for complex reasoning and coding"). Its model page and the
//   reasoning guide list reasoning effort low/medium/high/xhigh/max, so
//   `low` is its lowest tier and `max` its top.
// - docs.x.ai model docs: Grok 4.7 uses ID grok-4.7 and is the flagship; it
//   accepts reasoning effort low/medium/high/xhigh and never max.
// - dev.meta.ai Model API docs: Muse Wonder uses ID muse-wonder-1.0, is
//   Meta's most capable model, is in preview on Model API, and accepts
//   reasoning effort from minimal to max (rechecked 2026-11-17: "none" is
//   an HTTP 400, and the default when no effort is sent is max).
// - Google (checked 2026-11-17): Gemini 4 Carbon uses ID gemini-4-carbon and
//   is Google's strongest model, open to every paid Gemini API key since
//   2026-11-10 (blog.google, "Gemini 4 Carbon is now available"). It runs on
//   the Interactions API as a drop-in for gemini-4-argon, and its thinking
//   level accepts low/medium/high with medium the default (Gemini 4 Carbon
//   developer guide on aistudio.google.com); minimal is an HTTP 400
//   (docs.cloud.google.com developer's guide). Rechecked 2026-11-27:
//   ai.google.dev now redirects to aistudio.google.com/docs, whose models
//   page calls Carbon "our strongest reasoning model". Gemini 4 Neon
//   (gemini-4-neon, released 2026-11-18) is the cheaper middle tier, placed
//   between Carbon and Gemini 4 Hydrogen; Google keeps Carbon for the
//   hardest long-horizon work (blog.google, "Introducing Gemini 4 Neon").
//
// None of the five can turn reasoning off, and without an effort each one
// reasons at its own default, which is the top tier on Muse Wonder. So each
// preset writes its model's lowest tier as `off_effort`, and `off` is the
// cheapest setting instead of the provider's default.
//
// The Claude preset also writes a 64000-token output limit, four times the
// client default, so a reply at `max` effort has room to finish. Anthropic's
// effort docs say to set a large `max_tokens` at `high` and above on Claude
// Fable 5.2 and give no number for it; 64k is their starting point for Claude
// Opus 5 at `xhigh` or `max` (checked 2026-11-17). The model's output maximum
// is 128k (checked 2026-11-16).
//
// Prices are standard list prices for the per-reply cost line, checked
// 2026-11-18 unless a date says otherwise; they go stale and the user keeps
// them current in config.toml:
// - platform.claude.com pricing: Claude Fable 5.2 is $8 input, $10 5-minute
//   cache writes (tellm's `ephemeral` cache uses the 5-minute TTL), $0.20
//   cache hits and $40 output per MTok; web search is $10 per 1,000.
// - developers.openai.com model page and pricing (2026-12-12, rechecked
//   2026-12-21 against developers.openai.com/api/docs/models/gpt-6.3-astra):
//   gpt-6.3-astra is $8 input, $0.40 cached input, $10 30-minute cache writes
//   (the default TTL, which tellm keeps) and $40 output per MTok up to 272K
//   input tokens, stepping up to $16 (2.0x), $0.80 (2.0x), $20 (2.0x), and
//   $60 (1.5x) across the entire request above 272,000 input tokens; web
//   search stays flat at $10 per 1,000 calls. The preset writes this
//   long-context tier so estimates above 272K match published rates.
// - xAI reports each response's billed cost, so the Grok preset needs none.
// - dev.meta.ai pricing and rate limits (2026-11-27): muse-wonder-1.0 is $4
//   input, $0.20 cached input and $20 output per MTok in Standard mode, with
//   no cache-write price listed; web search grounding is $2.50 per 1,000
//   queries on top of tokens.
// - aistudio.google.com Gemini 4 Carbon model page (2026-11-27): the paid
//   Standard tier is $4 input, $0.20 cached input and $20 output per MTok
//   from 2026-12-01, double the $2, $0.10 and $10 it charges through
//   2026-11-30, so the preset writes the later price. Caching is implicit
//   only and the page lists no cache-write price. Google Search grounding
//   is free for 5,000 requests a month, shared across Gemini 3 and newer
//   models and capped at 1,500 a day, then $14 per 1,000. The preset leaves
//   the search price unset, so searches count as free instead of
//   overstating a chat that stays inside the free allowance. Rechecked
//   2026-12-12 against the pricing page: the same prices, and cache writes
//   on Gemini 4 models cost 1.25 times the input rate from 2027-01-12.
//   The Interactions usage reports no cache-write count, so the preset
//   still writes no cache-write price.
// Summary warning thresholds (`summary_tokens`, checked 2026-12-21 against
// live provider docs): tellm defaults to 150,000 when unset, and all five
// built-in presets inherit that default unless the owner sets a custom value
// in config.toml. No automatic summary occurs at any threshold; tellm only
// offers one.
// - platform.claude.com compaction docs: server-side compaction defaults to
//   150,000 input tokens on Claude Fable 5.2 (1M flat-priced window).
// - developers.openai.com compaction guide: `compact_threshold: 200000`
//   configures server-side compaction, which is separate from tellm's manual
//   spending warning, so the OpenAI preset inherits 150,000 while pricing
//   GPT-6.3 Astra's 272K long-context step via `price.long_context`.
// - docs.grok.com Grok 4.7 docs: pricing steps up at 200K prompt tokens
//   (500K window), so inheriting 150,000 leaves 50K headroom.
// - dev.meta.ai (Muse Wonder 1.0, 1M flat) and aistudio.google.com (Gemini 4
//   Carbon, 1M flat) document no compaction threshold or long-context price
//   cliff, so both inherit 150,000.
const PROVIDER_PRESETS: &[ProviderPreset] = &[
    ProviderPreset {
        key: "anthropic",
        label: "Anthropic Claude Fable 5.2",
        wire_format: WireFormat::Anthropic,
        model_name: "claude-fable-5-2",
        base_url: None,
        api_key_secret: secrets::ANTHROPIC_API_KEY,
        max_effort: None,
        off_effort: Some("low"),
        max_output_tokens: Some(64_000),
        summary_tokens: None,
        price: Some(ModelPrice {
            input: 8.0,
            cached_input: Some(0.20),
            cache_write: Some(10.0),
            output: 40.0,
            web_search: Some(10.0),
            long_context: None,
        }),
    },
    ProviderPreset {
        key: "openai",
        label: "OpenAI GPT-6.3 Astra",
        wire_format: WireFormat::Responses,
        model_name: "gpt-6.3-astra",
        base_url: None,
        api_key_secret: secrets::OPENAI_API_KEY,
        max_effort: Some("max"),
        off_effort: Some("low"),
        max_output_tokens: None,
        summary_tokens: None,
        price: Some(ModelPrice {
            input: 8.0,
            cached_input: Some(0.40),
            cache_write: Some(10.0),
            output: 40.0,
            web_search: Some(10.0),
            long_context: Some(LongContextPrice {
                above_input_tokens: 272_000,
                input_multiplier: 2.0,
                output_multiplier: 1.5,
            }),
        }),
    },
    ProviderPreset {
        key: "xai",
        label: "xAI Grok 4.7",
        wire_format: WireFormat::Responses,
        model_name: "grok-4.7",
        base_url: Some(tellm_openai::XAI_BASE_URL),
        api_key_secret: secrets::XAI_API_KEY,
        max_effort: None,
        off_effort: Some("low"),
        max_output_tokens: None,
        summary_tokens: None,
        price: None,
    },
    ProviderPreset {
        key: "meta",
        label: "Meta Muse Wonder 1.0",
        wire_format: WireFormat::Responses,
        model_name: "muse-wonder-1.0",
        base_url: Some(tellm_openai::META_MODEL_API_BASE_URL),
        api_key_secret: secrets::META_MODEL_API_KEY,
        max_effort: Some("max"),
        off_effort: Some("minimal"),
        max_output_tokens: None,
        summary_tokens: None,
        price: Some(ModelPrice {
            input: 4.0,
            cached_input: Some(0.20),
            cache_write: None,
            output: 20.0,
            web_search: Some(2.50),
            long_context: None,
        }),
    },
    ProviderPreset {
        key: "gemini",
        label: "Google Gemini 4 Carbon",
        wire_format: WireFormat::Gemini,
        model_name: "gemini-4-carbon",
        base_url: None,
        api_key_secret: secrets::GEMINI_API_KEY,
        max_effort: None,
        off_effort: Some("low"),
        max_output_tokens: None,
        summary_tokens: None,
        price: Some(ModelPrice {
            input: 4.0,
            cached_input: Some(0.20),
            cache_write: None,
            output: 20.0,
            web_search: None,
            long_context: None,
        }),
    },
];

pub async fn run_first_run(
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(output, "tellm first-run setup")?;
    writeln!(
        output,
        "Create a Telegram bot with BotFather, then paste its token here."
    )?;
    let telegram_token = secret_or_prompt(
        input,
        output,
        "Telegram bot token",
        secrets::environment_override(secrets::TELEGRAM_BOT_TOKEN),
    )?;

    let bot = Telegram::new(telegram_token.value.clone()).get_me().await?;
    if !bot.is_bot {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Telegram token did not resolve to a bot account",
        )
        .into());
    }
    match bot.username {
        Some(username) => writeln!(output, "Validated Telegram bot @{username}.")?,
        None => writeln!(output, "Validated Telegram bot {}.", bot.first_name)?,
    }

    writeln!(output)?;
    writeln!(output, "Choose one provider to configure now:")?;
    for (idx, preset) in PROVIDER_PRESETS.iter().enumerate() {
        writeln!(
            output,
            "  {}. {} ({})",
            idx + 1,
            preset.label,
            preset.model_name
        )?;
    }
    let preset = prompt_provider(input, output)?;
    let api_key = secret_or_prompt(
        input,
        output,
        &format!("{} API key", preset.label),
        secrets::environment_override(preset.api_key_secret),
    )?;

    let config = config_for_preset(preset);
    // Checked before anything is stored: a config the runtime would refuse
    // must not leave secrets behind or mark setup as done.
    config.validate()?;
    let telegram_status = store_wizard_secret(secrets::TELEGRAM_BOT_TOKEN, &telegram_token)?;
    let provider_status = store_wizard_secret(preset.api_key_secret, &api_key)?;
    // A config file marks setup complete, so publish it only after every
    // referenced secret has been stored successfully.
    tellm_config::save(&config)?;

    writeln!(output)?;
    writeln!(output, "Config saved to {}.", config_path()?.display())?;
    writeln!(output, "Telegram bot token {telegram_status}.")?;
    writeln!(output, "{} API key {provider_status}.", preset.label)?;
    writeln!(
        output,
        "Pairing mode is enabled until a Telegram chat claims the bot with /pair CODE."
    )?;
    writeln!(
        output,
        "When the runtime prints a pairing code, send that command to your bot."
    )?;
    output.flush()?;
    Ok(())
}

/// A secret the wizard needs, and the `TELLM_*` variable it came from, if
/// one is set.
#[derive(Debug, PartialEq, Eq)]
struct WizardSecret {
    value: String,
    variable: Option<String>,
}

/// Takes a secret from its `TELLM_*` override when one is set, and asks for
/// it otherwise. The override wins over every stored value, so asking would
/// be pointless and storing the answer impossible.
fn secret_or_prompt(
    input: &mut impl BufRead,
    output: &mut impl Write,
    label: &str,
    environment: Option<(String, Option<String>)>,
) -> Result<WizardSecret, Box<dyn std::error::Error>> {
    match environment {
        Some((variable, Some(value))) if !value.trim().is_empty() => {
            writeln!(output, "{label}: using {variable}.")?;
            Ok(WizardSecret {
                value: value.trim().to_string(),
                variable: Some(variable),
            })
        }
        Some((variable, _)) => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{variable} is set but empty or not UTF-8; set it to the {label} or unset it"),
        )
        .into()),
        None => Ok(WizardSecret {
            value: prompt_required(input, output, &format!("{label}: "))?,
            variable: None,
        }),
    }
}

/// Stores a prompted secret and says where; one from the environment is
/// left there.
fn store_wizard_secret(
    name: &str,
    secret: &WizardSecret,
) -> Result<String, Box<dyn std::error::Error>> {
    if let Some(variable) = &secret.variable {
        return Ok(format!("comes from {variable}, so it was not stored"));
    }
    let destination = secrets::set_nonempty(name, &secret.value)?
        .expect("prompt_required returned a non-empty value");
    Ok(destination.status_message().to_string())
}

fn prompt_provider(
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> std::io::Result<&'static ProviderPreset> {
    loop {
        let raw = prompt_optional(input, output, "Provider [1]: ")?;
        if let Some(preset) = provider_from_choice(&raw) {
            return Ok(preset);
        }
        writeln!(
            output,
            "Enter a number from 1 to {}.",
            PROVIDER_PRESETS.len()
        )?;
    }
}

fn prompt_required(
    input: &mut impl BufRead,
    output: &mut impl Write,
    prompt: &str,
) -> std::io::Result<String> {
    loop {
        let value = prompt_optional(input, output, prompt)?;
        if !value.is_empty() {
            return Ok(value);
        }
        writeln!(output, "This value is required.")?;
    }
}

fn prompt_optional(
    input: &mut impl BufRead,
    output: &mut impl Write,
    prompt: &str,
) -> std::io::Result<String> {
    write!(output, "{prompt}")?;
    output.flush()?;
    let mut line = String::new();
    if input.read_line(&mut line)? == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "first-run input ended before setup was complete",
        ));
    }
    Ok(line.trim().to_string())
}

fn provider_from_choice(choice: &str) -> Option<&'static ProviderPreset> {
    let choice = choice.trim();
    if choice.is_empty() {
        return PROVIDER_PRESETS.first();
    }
    let index = choice.parse::<usize>().ok()?.checked_sub(1)?;
    PROVIDER_PRESETS.get(index)
}

fn config_for_preset(preset: &ProviderPreset) -> Config {
    let mut models = BTreeMap::new();
    models.insert(preset.key.to_string(), model_config_from_preset(preset));

    Config {
        default_model: preset.key.to_string(),
        models,
        telegram: TelegramConfig::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_provider_choice_defaults_to_first_preset() {
        assert_eq!(
            provider_from_choice("").map(|preset| preset.key),
            Some("anthropic")
        );
    }

    #[test]
    fn provider_choice_uses_one_based_numbers() {
        assert_eq!(
            provider_from_choice("2").map(|preset| preset.key),
            Some("openai")
        );
        assert!(provider_from_choice("0").is_none());
        assert!(provider_from_choice("99").is_none());
        assert!(provider_from_choice("openai").is_none());
    }

    #[test]
    fn preset_config_references_secret_name_without_secret_value() {
        let preset = provider_from_choice("3").unwrap();
        let config = config_for_preset(preset);
        let model = &config.models["xai"];

        assert_eq!(config.default_model, "xai");
        assert_eq!(model.wire_format, WireFormat::Responses);
        assert_eq!(model.model_name, "grok-4.7");
        assert_eq!(model.base_url.as_deref(), Some(tellm_openai::XAI_BASE_URL));
        assert_eq!(model.api_key_secret.as_deref(), Some(secrets::XAI_API_KEY));
        assert!(config.telegram.chats.is_empty());
    }

    #[test]
    fn preset_max_effort_is_written_to_the_model_config() {
        let openai = model_config_from_preset(preset_by_key("openai").unwrap());
        let meta = model_config_from_preset(preset_by_key("meta").unwrap());
        let xai = model_config_from_preset(preset_by_key("xai").unwrap());

        // Astra and Wonder list "max"; Grok stops at the Responses default.
        assert_eq!(openai.max_effort.as_deref(), Some("max"));
        assert_eq!(meta.max_effort.as_deref(), Some("max"));
        assert_eq!(xai.max_effort, None);
    }

    #[test]
    fn claude_preset_gives_long_replies_room_and_the_others_send_no_limit() {
        let claude = model_config_from_preset(preset_by_key("anthropic").unwrap());
        assert_eq!(claude.max_output_tokens, Some(64_000));

        for key in ["openai", "xai", "meta", "gemini"] {
            let model = model_config_from_preset(preset_by_key(key).unwrap());
            assert_eq!(model.max_output_tokens, None, "{key}");
        }
    }

    #[test]
    fn presets_write_only_the_list_prices_that_were_checked() {
        let claude = model_config_from_preset(preset_by_key("anthropic").unwrap());
        assert_eq!(
            claude.price,
            Some(ModelPrice {
                input: 8.0,
                cached_input: Some(0.20),
                cache_write: Some(10.0),
                output: 40.0,
                web_search: Some(10.0),
                long_context: None,
            })
        );
        let openai = model_config_from_preset(preset_by_key("openai").unwrap());
        assert_eq!(
            openai.price,
            Some(ModelPrice {
                input: 8.0,
                cached_input: Some(0.40),
                cache_write: Some(10.0),
                output: 40.0,
                web_search: Some(10.0),
                long_context: Some(LongContextPrice {
                    above_input_tokens: 272_000,
                    input_multiplier: 2.0,
                    output_multiplier: 1.5,
                }),
            })
        );

        let meta = model_config_from_preset(preset_by_key("meta").unwrap());
        assert_eq!(
            meta.price,
            Some(ModelPrice {
                input: 4.0,
                cached_input: Some(0.20),
                cache_write: None,
                output: 20.0,
                web_search: Some(2.50),
                long_context: None,
            })
        );
        // Google's first 5,000 searches a month are free, so the Gemini
        // preset leaves the search price unset.
        let gemini = model_config_from_preset(preset_by_key("gemini").unwrap());
        assert_eq!(
            gemini.price,
            Some(ModelPrice {
                input: 4.0,
                cached_input: Some(0.20),
                cache_write: None,
                output: 20.0,
                web_search: None,
                long_context: None,
            })
        );

        // xAI reports its own billed cost.
        let xai = model_config_from_preset(preset_by_key("xai").unwrap());
        assert_eq!(xai.price, None);

        let mut config = config_for_preset(preset_by_key("anthropic").unwrap());
        config.validate().unwrap();
        let text = toml::to_string_pretty(&config).unwrap();
        assert!(text.contains(".price]"), "{text}");
        config = toml::from_str(&text).unwrap();
        assert_eq!(config.models.values().next().unwrap().price, claude.price);
    }

    #[test]
    fn presets_write_each_models_lowest_tier_as_off_effort() {
        // None of the preset models can turn reasoning off; Muse Wonder is
        // the one with a tier below "low".
        for (key, lowest) in [
            ("anthropic", "low"),
            ("openai", "low"),
            ("xai", "low"),
            ("meta", "minimal"),
            ("gemini", "low"),
        ] {
            let model = model_config_from_preset(preset_by_key(key).unwrap());

            assert_eq!(model.off_effort.as_deref(), Some(lowest), "{key}");
        }
    }

    #[test]
    fn presets_name_each_labs_most_capable_model() {
        for (key, label, model_name, wire_format) in [
            (
                "anthropic",
                "Anthropic Claude Fable 5.2",
                "claude-fable-5-2",
                WireFormat::Anthropic,
            ),
            (
                "openai",
                "OpenAI GPT-6.3 Astra",
                "gpt-6.3-astra",
                WireFormat::Responses,
            ),
            ("xai", "xAI Grok 4.7", "grok-4.7", WireFormat::Responses),
            (
                "meta",
                "Meta Muse Wonder 1.0",
                "muse-wonder-1.0",
                WireFormat::Responses,
            ),
            (
                "gemini",
                "Google Gemini 4 Carbon",
                "gemini-4-carbon",
                WireFormat::Gemini,
            ),
        ] {
            let preset = preset_by_key(key).unwrap();

            assert_eq!(preset.label, label);
            assert_eq!(preset.model_name, model_name);
            assert_eq!(preset.wire_format, wire_format);
        }
        assert_eq!(provider_presets().len(), 5);
    }

    #[test]
    fn required_prompt_returns_unexpected_eof_after_one_prompt() {
        let mut input = std::io::Cursor::new(Vec::<u8>::new());
        let mut output = Vec::new();

        let error = prompt_required(&mut input, &mut output, "Telegram bot token: ").unwrap_err();

        assert_eq!(error.kind(), std::io::ErrorKind::UnexpectedEof);
        assert_eq!(
            error.to_string(),
            "first-run input ended before setup was complete"
        );
        assert_eq!(output, b"Telegram bot token: ");
    }

    #[test]
    fn presets_inherit_default_summary_tokens() {
        for key in ["anthropic", "openai", "xai", "meta", "gemini"] {
            let model = model_config_from_preset(preset_by_key(key).unwrap());
            let text = toml::to_string_pretty(&model).unwrap();
            assert!(
                !text.contains("summary_tokens"),
                "{key} preset should inherit the 150k default:\n{text}"
            );
        }
    }

    #[test]
    fn openai_preset_inherits_default_summary_threshold_and_prices_long_context_tier() {
        let openai = model_config_from_preset(preset_by_key("openai").unwrap());
        assert_eq!(openai.summary_tokens, None);
        assert_eq!(openai.summary_token_threshold(), 150_000);
        let openai_toml = toml::to_string_pretty(&openai).unwrap();
        assert!(
            !openai_toml.contains("summary_tokens"),
            "openai preset should inherit the 150k default:\n{openai_toml}"
        );

        let price = openai.price.expect("openai preset has list prices");
        assert_eq!(
            price.long_context,
            Some(tellm_config::LongContextPrice {
                above_input_tokens: 272_000,
                input_multiplier: 2.0,
                output_multiplier: 1.5,
            })
        );

        let at_threshold = tellm_core::Usage {
            input_tokens: 272_000,
            output_tokens: 1_000,
            ..Default::default()
        };
        let just_above = tellm_core::Usage {
            input_tokens: 272_001,
            output_tokens: 1_000,
            ..Default::default()
        };
        let long_request = tellm_core::Usage {
            input_tokens: 300_000,
            output_tokens: 1_000,
            ..Default::default()
        };
        let with_cache_and_search = tellm_core::Usage {
            input_tokens: 200_000,
            cached_input_tokens: 50_000,
            cache_write_tokens: 22_001,
            output_tokens: 1_000,
            web_searches: 2,
            ..Default::default()
        };

        assert!((price.cost_usd(&at_threshold) - 2.216).abs() < 1e-9);
        assert!((price.cost_usd(&just_above) - 4.412_016).abs() < 1e-9);
        assert!((price.cost_usd(&long_request) - 4.86).abs() < 1e-9);
        // 272,001 total input across buckets triggers 2x input/cache and 1.5x output;
        // web searches stay flat ($0.02 for 2 searches).
        let expected_mixed = (0.200 * 8.0 + 0.050 * 0.40 + 0.022_001 * 10.0) * 2.0
            + (0.001 * 40.0) * 1.5
            + 2.0 * 10.0 / 1_000.0;
        assert!((price.cost_usd(&with_cache_and_search) - expected_mixed).abs() < 1e-9);
    }

    #[test]
    fn every_preset_writes_a_config_the_runtime_accepts() {
        for preset in PROVIDER_PRESETS {
            let config = config_for_preset(preset);
            if let Err(error) = config.validate() {
                panic!("preset {} is invalid: {error}", preset.key);
            }
            let text = toml::to_string_pretty(&config).unwrap();
            let reread: tellm_config::Config = toml::from_str(&text).unwrap();
            reread.validate().unwrap();
        }
    }

    #[test]
    fn secrets_set_in_the_environment_are_used_without_asking_or_storing() {
        let mut input = std::io::Cursor::new(b"typed-key\n".to_vec());
        let mut output = Vec::new();

        let from_env = secret_or_prompt(
            &mut input,
            &mut output,
            "Telegram bot token",
            Some((
                "TELLM_TELEGRAM_BOT_TOKEN".to_string(),
                Some(" env-token ".to_string()),
            )),
        )
        .unwrap();
        assert_eq!(
            from_env,
            WizardSecret {
                value: "env-token".to_string(),
                variable: Some("TELLM_TELEGRAM_BOT_TOKEN".to_string()),
            }
        );
        assert_eq!(
            store_wizard_secret("telegram_bot_token", &from_env).unwrap(),
            "comes from TELLM_TELEGRAM_BOT_TOKEN, so it was not stored"
        );

        let prompted = secret_or_prompt(&mut input, &mut output, "Claude API key", None).unwrap();
        assert_eq!(prompted.value, "typed-key");
        assert_eq!(prompted.variable, None);
        let shown = String::from_utf8(output).unwrap();
        assert!(shown.contains("Telegram bot token: using TELLM_TELEGRAM_BOT_TOKEN."));
        assert!(shown.contains("Claude API key: "));

        let unusable = secret_or_prompt(
            &mut std::io::Cursor::new(Vec::new()),
            &mut Vec::new(),
            "Claude API key",
            Some(("TELLM_ANTHROPIC_API_KEY".to_string(), None)),
        )
        .unwrap_err();
        assert!(unusable.to_string().contains("TELLM_ANTHROPIC_API_KEY"));
    }
}
