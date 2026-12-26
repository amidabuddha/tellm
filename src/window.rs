//! How much a model takes in at once (DESIGN.md § Summaries).

use tellm_config::{ModelAuth, ModelConfig, WireFormat};
use tellm_core::ContentPart;

use crate::ollama;

/// A model's context window in tokens, which the input shares with the reply
/// and the thinking before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Window {
    tokens: u64,
    /// The most input, where a provider limits that on its own.
    max_input: u64,
    /// Whether the server leaves out what doesn't fit and answers the rest,
    /// instead of turning the request down.
    cuts: bool,
}

/// What a server that cuts would leave out of a request.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Loss {
    /// The oldest messages of the chat.
    Chat,
    /// A part of the new message.
    Message,
}

/// The windows providers document, by how the model's id starts. Checked
/// 2026-12-22; Muse Ember and Gemini 4 Hydrogen added 2026-12-26.
const DOCUMENTED: &[(&str, Window)] = &[
    // platform.claude.com, models overview and model deprecations.
    ("claude-fable-5", Window::shared(1_000_000)),
    ("claude-mythos-5", Window::shared(1_000_000)),
    ("claude-opus-5", Window::shared(1_000_000)),
    ("claude-opus-4-8", Window::shared(1_000_000)),
    ("claude-opus-4-7", Window::shared(1_000_000)),
    ("claude-opus-4-6", Window::shared(1_000_000)),
    ("claude-sonnet-5", Window::shared(1_000_000)),
    ("claude-sonnet-4-6", Window::shared(1_000_000)),
    ("claude-haiku-5-5", Window::shared(1_000_000)),
    ("claude-haiku-4-5", Window::shared(200_000)),
    // developers.openai.com, GPT-6.3 Astra: "Maximum input tokens: 922,000".
    (
        "gpt-6.3-astra",
        Window {
            tokens: 1_050_000,
            max_input: 922_000,
            cuts: false,
        },
    ),
    // docs.x.ai, Grok 4.7.
    ("grok-4.7", Window::shared(500_000)),
    // dev.meta.ai, models.
    ("muse-wonder-1", Window::shared(1_048_576)),
    ("muse-spark-1", Window::shared(1_048_576)),
    ("muse-ember-1", Window::shared(1_048_576)),
    // aistudio.google.com, Gemini 4 Carbon, Neon, and Hydrogen: "unified
    // input and output token limit".
    ("gemini-4-carbon", Window::shared(1_048_576)),
    ("gemini-4-neon", Window::shared(1_048_576)),
    ("gemini-4-hydrogen", Window::shared(1_048_576)),
];

/// The window of `model`: the one Ollama loaded a local model with, or else
/// the configured `context_window` override, or the documented one.
pub(crate) async fn of(model: &ModelConfig, needs_vision: bool) -> Result<Option<Window>, String> {
    let loaded = match &model.base_url {
        Some(base_url) if model.wire_format == WireFormat::Compat && ollama::is_local(base_url) => {
            ollama::loaded_window(base_url, &model.model_name, needs_vision).await?
        }
        _ => None,
    };
    Ok(loaded.or_else(|| configured_or_documented(model)))
}

/// The configured window override, or else the window documented for `model`.
fn configured_or_documented(model: &ModelConfig) -> Option<Window> {
    model
        .context_window
        .map(Window::shared)
        .or_else(|| documented(model))
}

/// The window documented for `model`. OpenAI names none for its models on a
/// ChatGPT plan.
fn documented(model: &ModelConfig) -> Option<Window> {
    if model.auth == ModelAuth::ChatGpt {
        return None;
    }
    let known = DOCUMENTED
        .iter()
        .find(|(id, _)| model.model_name.starts_with(id));
    known.map(|(_, window)| *window)
}

impl Window {
    /// A window without a separate limit on the input.
    pub(crate) const fn shared(tokens: u64) -> Self {
        Self {
            tokens,
            max_input: tokens,
            cuts: false,
        }
    }

    /// The window of a server that leaves out what doesn't fit.
    pub(crate) const fn cutting(tokens: u64) -> Self {
        Self {
            cuts: true,
            ..Self::shared(tokens)
        }
    }

    pub(crate) fn tokens(self) -> u64 {
        self.tokens
    }

    /// The most input that leaves room for a full reply: a sixteenth of the
    /// window, or 4,000 tokens (a quarter of a small one) if that is more.
    pub(crate) fn input_with_room(self) -> u64 {
        let room = (self.tokens / 16).max(self.least_room());
        self.max_input.min(self.tokens - room)
    }

    /// The most input of a request that can't be made smaller. It leaves
    /// 16,000 tokens for the reply, or a 32nd of a window under 512,000, and
    /// never less than [`Self::least_room`].
    pub(crate) fn input_at_most(self) -> u64 {
        let room = (self.tokens / 32).min(16_000).max(self.least_room());
        self.max_input.min(self.tokens - room)
    }

    fn least_room(self) -> u64 {
        4_000.min(self.tokens / 4)
    }

    /// Whether the server leaves out what doesn't fit.
    pub(crate) fn cuts(self) -> bool {
        self.cuts
    }

    /// Whether `message` can't fit even without a chat before it: with the
    /// `prompt_words` that go along with any message, it has more words than
    /// the window has tokens.
    pub(crate) fn is_too_small_for(self, prompt_words: u64, message: &[ContentPart]) -> bool {
        let words = message.iter().map(|part| match part {
            ContentPart::Text { text } => words(text),
            ContentPart::Image { .. } | ContentPart::Document { .. } => 0,
        });
        prompt_words + words.sum::<u64>() > self.tokens
    }

    /// What the server would leave out of `message` and the `chat` before it,
    /// given that one's size in tokens. The estimate for the message may be
    /// too high, so only [`Self::is_too_small_for`] tells that it is too large
    /// on its own.
    pub(crate) fn loss(
        self,
        chat: Option<u64>,
        prompt_words: u64,
        message: &[ContentPart],
    ) -> Option<Loss> {
        if !self.cuts {
            None
        } else if self.is_too_small_for(prompt_words, message) {
            Some(Loss::Message)
        } else {
            let needed = chat? + message.iter().map(part_tokens).sum::<u64>();
            (needed > self.input_with_room()).then_some(Loss::Chat)
        }
    }
}

/// How many words a text has. Each takes at least one token.
pub(crate) fn words(text: &str) -> u64 {
    text.split_whitespace().count() as u64
}

/// About how many tokens a text takes: at least three bytes make one in any
/// language.
pub(crate) fn text_tokens(text: &str) -> u64 {
    text.len() as u64 / 3 + 1
}

/// About how many tokens a part of a message takes on a chat-completions
/// server, which gets no documents. Ollama counts 768 for a picture when it
/// decides what fits (checked 2026-12-22 in its source, server/prompt.go).
fn part_tokens(part: &ContentPart) -> u64 {
    match part {
        ContentPart::Text { text } => text_tokens(text),
        ContentPart::Image { .. } => 768,
        ContentPart::Document { .. } => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(model_name: &str) -> ModelConfig {
        toml::from_str(&format!(
            "wire_format = \"compat\"\nmodel_name = \"{model_name}\""
        ))
        .unwrap()
    }

    #[test]
    fn every_built_in_model_has_a_documented_window() {
        for preset in crate::wizard::provider_presets() {
            let model = crate::wizard::model_config_from_preset(preset);
            assert!(documented(&model).is_some(), "{}", model.model_name);
        }
        for (name, tokens) in [
            ("claude-opus-5-6", 1_000_000),
            ("claude-haiku-4-5-20251001", 200_000),
            ("gemini-4-neon", 1_048_576),
            ("gemini-4-hydrogen", 1_048_576),
            ("grok-4.7-latest", 500_000),
            ("muse-ember-1.1", 1_048_576),
        ] {
            assert_eq!(documented(&model(name)), Some(Window::shared(tokens)));
        }
        for name in ["claude-opus-4-1", "gpt-6.3", "local-model", ""] {
            assert_eq!(documented(&model(name)), None, "{name}");
        }
        let mut plan = model("gpt-6.3-astra");
        plan.auth = ModelAuth::ChatGpt;
        assert_eq!(documented(&plan), None);
    }

    #[test]
    fn the_input_leaves_room_for_the_reply() {
        for (tokens, with_room, at_most) in [
            (1_000_000, 937_500, 984_000),
            (500_000, 468_750, 484_375),
            (32_000, 28_000, 28_000),
            (4_096, 3_072, 3_072),
        ] {
            let window = Window::shared(tokens);
            assert_eq!(window.input_with_room(), with_room);
            assert_eq!(window.input_at_most(), at_most);
        }
        // OpenAI keeps the reply's 128,000 tokens free by its input limit.
        let astra = documented(&model("gpt-6.3-astra")).unwrap();
        assert_eq!(astra.input_with_room(), 922_000);
        assert_eq!(astra.input_at_most(), 922_000);
    }

    #[test]
    fn only_a_server_that_cuts_would_lose_part_of_a_chat_or_message() {
        let text = |text: String| vec![ContentPart::Text { text }];
        let image = || ContentPart::Image {
            media_type: "image/png".to_string(),
            base64: "AAAA".to_string(),
        };
        let short = text("How so?".to_string());
        let long = text("word ".repeat(5_000));
        let ollama = Window::cutting(4_096);
        let nearly = text("дума ".repeat(4_000));
        for (chat, prompt_words, message, loss) in [
            (Some(3_000), 0, &short, None),
            (Some(3_070), 0, &short, Some(Loss::Chat)),
            (Some(2_000), 0, &vec![image()], None),
            (Some(2_000), 0, &vec![image(), image()], Some(Loss::Chat)),
            (None, 96, &nearly, None),
            (None, 97, &nearly, Some(Loss::Message)),
            (None, 0, &long, Some(Loss::Message)),
            (Some(100), 0, &long, Some(Loss::Message)),
        ] {
            let case = format!("{chat:?} {prompt_words}");
            assert_eq!(ollama.loss(chat, prompt_words, message), loss, "{case}");
            let refuses = Window::shared(4_096);
            assert_eq!(refuses.loss(chat, prompt_words, message), None);
        }
    }

    #[tokio::test]
    async fn a_server_elsewhere_is_not_asked_for_its_window() {
        let mut elsewhere = model("gemma4");
        elsewhere.base_url = Some("http://192.0.2.1:11434/v1".to_string());
        assert_eq!(of(&elsewhere, false).await, Ok(None));
        let mut cloud = model("gemma4:31b-cloud");
        cloud.base_url = Some("http://localhost:11434/v1".to_string());
        assert_eq!(of(&cloud, false).await, Ok(None));
    }

    #[tokio::test]
    async fn configured_context_window_overrides_documented_and_covers_unknown_models() {
        let mut unknown = model("future-lab-model");
        unknown.context_window = Some(256_000);
        assert_eq!(of(&unknown, false).await, Ok(Some(Window::shared(256_000))));

        let mut override_known = model("claude-fable-5-2");
        override_known.context_window = Some(2_000_000);
        assert_eq!(
            of(&override_known, false).await,
            Ok(Some(Window::shared(2_000_000)))
        );

        let mut plan = model("gpt-6.3-astra");
        plan.auth = ModelAuth::ChatGpt;
        plan.context_window = Some(400_000);
        assert_eq!(of(&plan, false).await, Ok(Some(Window::shared(400_000))));

        let mut cloud = model("gemma4:31b-cloud");
        cloud.base_url = Some("http://localhost:11434/v1".to_string());
        cloud.context_window = Some(128_000);
        assert_eq!(of(&cloud, false).await, Ok(Some(Window::shared(128_000))));
    }
}
