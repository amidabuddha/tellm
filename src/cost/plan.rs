//! A plan uses ChatGPT quota. Keep its hypothetical API bill separate from
//! spend, including when a plan model does research for an API model.

use super::{
    ChatCost, ChatSize, ModelPrice, NANO_USD_PER_DOLLAR, Usage, format_tokens, format_usd,
    nano_usd, plural, searches, token_breakdown,
};
use tellm_openai::chatgpt::USAGE_SETTINGS_URL;

// A plan reply is one Responses request. Apply the configured rates to
// each reply separately, so a busy chat never crosses a price tier just
// because it has accumulated a lot of usage. The optional tier in the
// README matches the standard API rates checked 2026-12-16 against
// developers.openai.com/api/docs/models/gpt-6.3-astra and API pricing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Comparison {
    reported: u64,
    cache_hits: u64,
    nano_usd: Option<u64>,
    other_web_actions: u64,
    long_requests: u64,
}

impl Comparison {
    pub(super) fn record(
        &mut self,
        price: Option<&ModelPrice>,
        usage: Option<Usage>,
    ) -> Option<f64> {
        let usage = usage?;
        self.reported = self.reported.saturating_add(1);
        self.other_web_actions = self
            .other_web_actions
            .saturating_add(usage.other_web_actions);
        if usage.cached_input_tokens > 0 {
            self.cache_hits = self.cache_hits.saturating_add(1);
        }
        let price = price?;
        let usd = price.cost_usd(&usage);
        if price.long_context_for(&usage).is_some() {
            self.long_requests = self.long_requests.saturating_add(1);
        }
        self.nano_usd = Some(self.nano_usd.unwrap_or(0).saturating_add(nano_usd(usd)));
        Some(usd)
    }

    fn total(self) -> Option<String> {
        self.nano_usd
            .map(|amount| format_usd(amount as f64 / NANO_USD_PER_DOLLAR))
    }
}

fn append_other_actions(text: &mut String, count: u64) {
    if count > 0 {
        text.push_str(&format!(
            " · {}",
            plural(count, "other web action", "other web actions")
        ));
    }
}

const FOOTER_START: &str = "ChatGPT plan · ";
const NO_USAGE: &str = "No usage reported for this reply";
const CHAT_LINE_START: &str = "This chat · ";
const API_LINE_START: &str = "API equivalent";

pub(super) fn footer(chat: &ChatCost, usage: Option<Usage>, estimate: Option<f64>) -> String {
    let mut text = String::from(FOOTER_START);
    if let Some(usage) = usage {
        text.push_str(&format!(
            "{} in ({}) · {} out",
            format_tokens(usage.total_input_tokens()),
            if usage.cached_input_tokens == 0 {
                "no cache reads reported".to_string()
            } else {
                format!("{} cached", format_tokens(usage.cached_input_tokens))
            },
            format_tokens(usage.output_tokens),
        ));
        if usage.web_searches > 0 {
            text.push_str(&format!(" · {}", searches(usage.web_searches)));
        }
        append_other_actions(&mut text, usage.other_web_actions);
    } else {
        text.push_str(NO_USAGE);
    }
    if chat.plan.reported > 0 {
        text.push_str(&format!(
            "\n{CHAT_LINE_START}{} in · {} out",
            format_tokens(chat.input_total()),
            format_tokens(chat.output_tokens),
        ));
        if chat.plan.reported < chat.replies {
            text.push_str(&format!(
                " ({} of {} replies)",
                chat.plan.reported, chat.replies
            ));
        }
    }
    if let Some(total) = chat.plan.total() {
        text.push('\n');
        text.push_str(API_LINE_START);
        if let Some(usd) = estimate {
            text.push_str(&format!(" ≈ {} this reply ·", format_usd(usd)));
        }
        text.push_str(&format!(" ≈ {total} this chat"));
        if chat.plan.reported < chat.replies {
            text.push_str(" (partial)");
        }
    }
    text
}

/// Whether a paragraph has the shape of every form [`footer`] writes. The
/// lines after the first need not be lines: a rich message may show its
/// line breaks as spaces, so only the first line's opening is required.
pub(super) fn is_footer(paragraph: &str) -> bool {
    let mut lines = paragraph.lines().map(str::trim);
    let Some(usage) = lines
        .next()
        .and_then(|line| line.strip_prefix(FOOTER_START))
    else {
        return false;
    };
    (usage.starts_with(NO_USAGE) || (usage.contains(" in (") && usage.contains(" out")))
        && lines.all(|line| line.starts_with(CHAT_LINE_START) || line.starts_with(API_LINE_START))
}

pub(super) fn summary(
    chat: &ChatCost,
    key: &str,
    has_price: bool,
    context: Option<ChatSize>,
) -> Vec<String> {
    let mut lines = vec![format!(
        "ChatGPT plan · {} in this chat",
        plural(chat.replies, "reply", "replies")
    )];
    if chat.plan.reported < chat.replies {
        lines.push(format!(
            "Totals cover {} of {} with reported usage.",
            chat.plan.reported,
            plural(chat.replies, "reply", "replies")
        ));
    }
    if chat.plan.reported > 0 {
        let mut tokens = token_breakdown(chat);
        append_other_actions(&mut tokens, chat.plan.other_web_actions);
        lines.push(tokens);
        if chat.input_total() > 0 {
            let percent = 100.0 * chat.cached_input_tokens as f64 / chat.input_total() as f64;
            lines.push(format!(
                "Cache reads covered {percent:.1}% of all input tokens and appeared in {} of {}.",
                chat.plan.cache_hits,
                plural(chat.plan.reported, "reply", "replies")
            ));
        }
        if let Some(total) = chat.plan.total() {
            lines.push(format!(
                "API equivalent ≈ {total} at config.toml rates. For comparison only."
            ));
            if chat.plan.long_requests > 0 {
                lines.push(format!(
                    "Long-context rates applied to {}.",
                    plural(chat.plan.long_requests, "request", "requests")
                ));
            }
        }
        if let Some(size) = context {
            let when = if size.at_least { " before web use" } else { "" };
            lines.push(format!(
                "Last context estimate{when} ≈ {} tokens.",
                format_tokens(size.tokens)
            ));
        } else if chat.web_searches > 0 || chat.plan.other_web_actions > 0 {
            lines.push("Web activity makes the current context size uncertain.".to_string());
        }
    }
    if !has_price {
        lines.push(format!(
            "For an API comparison, add [models.{key}.price] to config.toml."
        ));
    }
    lines.push(format!("Manage plan usage at {USAGE_SETTINGS_URL}"));
    lines
}
