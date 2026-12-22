//! How much a model takes in at once (DESIGN.md § Summaries).

use tellm_config::{ModelAuth, ModelConfig};

/// A model's context window in tokens, which the input shares with the reply
/// and the thinking before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Window {
    tokens: u64,
    /// The most input, where a provider limits that on its own.
    max_input: u64,
}

/// The windows providers document, by how the model's id starts. All checked
/// 2026-12-22.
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
        },
    ),
    // docs.x.ai, Grok 4.7.
    ("grok-4.7", Window::shared(500_000)),
    // dev.meta.ai, models.
    ("muse-wonder-1", Window::shared(1_048_576)),
    ("muse-spark-1", Window::shared(1_048_576)),
    // aistudio.google.com, Gemini 4 Carbon and Neon: "unified input and
    // output token limit".
    ("gemini-4-carbon", Window::shared(1_048_576)),
    ("gemini-4-neon", Window::shared(1_048_576)),
];

/// The window documented for `model`. OpenAI names none for its models on a
/// ChatGPT plan.
pub(crate) fn documented(model: &ModelConfig) -> Option<Window> {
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
        }
    }

    /// The most input that leaves room for a full reply: a sixteenth of the
    /// window, or 4,000 tokens (a quarter of a small one) if that is more.
    pub(crate) fn input_with_room(self) -> u64 {
        let room = (self.tokens / 16).max(4_000.min(self.tokens / 4));
        self.max_input.min(self.tokens - room)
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
            ("grok-4.7-latest", 500_000),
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
        for (tokens, input) in [
            (1_000_000, 937_500),
            (500_000, 468_750),
            (32_000, 28_000),
            (4_096, 3_072),
        ] {
            assert_eq!(Window::shared(tokens).input_with_room(), input);
        }
        // OpenAI keeps the reply's 128,000 tokens free by its input limit.
        let astra = documented(&model("gpt-6.3-astra")).unwrap();
        assert_eq!(astra.input_with_room(), 922_000);
    }
}
