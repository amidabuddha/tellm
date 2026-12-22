//! Per-reply cost: turns the token usage a provider reports into the cost line
//! shown under each reply, and keeps the running total of a room's current
//! conversation for `/cost`.
//!
//! A cost the provider reports (xAI, OpenRouter) is what was billed and wins.
//! Otherwise the model's `price` table from config.toml gives an estimate,
//! marked with "≈". Without either, the line shows token counts. Both end
//! with the chat's size against its token budget, when the size is known.
//! ChatGPT plan replies show usage and a separate API price comparison.
//!
//! A reply that used research (DESIGN.md § Research) also paid the research
//! model, priced with that model's own table. Its share is shown beside the
//! reply's searches and counts toward the totals, while the token totals,
//! the cache share and the chat's size stay the conversation model's own.

mod plan;

use tellm_config::{ModelAuth, ModelConfig, ModelPrice};
use tellm_core::{ChatResponse, Usage};

use crate::summary::CONTEXT_SUMMARY_TOKENS;

/// Where a reply's cost came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CostSource {
    /// The provider reported what it charged.
    Reported,
    /// tellm applied the model's configured prices to the reported usage.
    Estimated,
}

/// One reply's usage and, when it can be known, its cost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ReplyCost {
    /// The conversation model's usage, summed over the requests of the turn.
    pub(crate) usage: Option<Usage>,
    /// Whether one of the requests reported nothing, so that `usage` and what
    /// is priced from it are lower bounds.
    pub(crate) partial: bool,
    /// API spend and its source. Unavailable for plan replies.
    pub(crate) cost: Option<(f64, CostSource)>,
    /// What a plan reply would have cost through the API.
    equivalent: plan::Equivalent,
    /// What the turn's research calls used, when it made any.
    pub(crate) research: Option<ResearchCost>,
}

impl ReplyCost {
    pub(crate) fn for_response(response: &ChatResponse, model: &ModelConfig) -> Self {
        Self::for_requests(response.usage, &response.billable_usages(), model)
    }

    /// What a summary used: every request its model answered, also when the
    /// reply was no use. One that reported nothing leaves the rest a lower
    /// bound.
    pub(crate) fn for_summary(answered: &[Option<Usage>], model: &ModelConfig) -> Self {
        let known = answered.iter().copied().filter(Option::is_some);
        let known = known.collect::<Vec<_>>();
        let (usage, requests) = Usage::of_requests(&known);
        Self {
            partial: !known.is_empty() && known.len() < answered.len(),
            ..Self::for_requests(usage, &requests, model)
        }
    }

    #[cfg(test)]
    pub(crate) fn for_model(usage: Option<Usage>, model: &ModelConfig) -> Self {
        Self::for_requests(usage, &[], model)
    }

    pub(crate) fn for_requests(
        usage: Option<Usage>,
        requests: &[Usage],
        model: &ModelConfig,
    ) -> Self {
        let price = model.price.as_ref();
        let (cost, equivalent) = match model.auth {
            ModelAuth::ApiKey => (
                priced_requests(usage, requests, price),
                plan::Equivalent::default(),
            ),
            ModelAuth::ChatGpt => (None, plan::Equivalent::of(usage, requests, price)),
        };
        Self {
            usage,
            partial: false,
            cost,
            equivalent,
            research: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn new(usage: Option<Usage>, price: Option<&ModelPrice>) -> Self {
        Self {
            usage,
            partial: false,
            cost: priced(usage, price),
            equivalent: plan::Equivalent::default(),
            research: None,
        }
    }

    pub(crate) fn with_research(mut self, research: ResearchCost) -> Self {
        self.research = Some(research);
        self
    }

    /// The whole turn's cost, research included, when every part is known.
    fn total(&self) -> Option<(f64, CostSource)> {
        let (usd, source) = self.cost.filter(|_| !self.partial)?;
        match self.research {
            None => Some((usd, source)),
            Some(research) => {
                let (research_usd, research_source) = research.cost?;
                Some((usd + research_usd, combined(source, research_source)))
            }
        }
    }

    /// Every part whose cost is known, for a lower bound when some part
    /// isn't, and whether any of it is an estimate.
    fn known_parts(&self) -> (f64, bool) {
        [self.cost, self.research.and_then(|research| research.cost)]
            .into_iter()
            .flatten()
            .fold((0.0, false), |(usd, estimated), (part, source)| {
                (usd + part, estimated || source == CostSource::Estimated)
            })
    }

    /// Searches of the whole turn: the model's own and its research model's.
    fn web_searches(&self) -> u64 {
        let own = self.usage.map_or(0, |usage| usage.web_searches);
        let research = self
            .research
            .and_then(|research| research.usage)
            .map_or(0, |usage| usage.web_searches);
        own.saturating_add(research)
    }
}

/// What one turn's research calls used, priced with the research model's
/// own table. A call that failed is not counted toward the cost, like a
/// failed reply, so the provider's own billing stays the source of truth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ResearchCost {
    /// Calls sent to the research model, failed ones included.
    pub(crate) calls: u64,
    /// Calls that failed.
    pub(crate) failed: u64,
    /// A plan researcher has no API charge to add to the main model.
    on_plan: bool,
    /// The successful calls' usage, summed; `None` when one of them
    /// reported none, or when none succeeded.
    pub(crate) usage: Option<Usage>,
    /// Their cost; zero when none succeeded, `None` when unknown.
    pub(crate) cost: Option<(f64, CostSource)>,
}

impl ResearchCost {
    pub(crate) fn for_spend(spend: &crate::research::ResearchSpend, model: &ModelConfig) -> Self {
        Self::for_requests(
            spend.calls,
            spend.failed,
            spend.usage,
            &spend.request_usages,
            model,
        )
    }

    #[cfg(test)]
    pub(crate) fn for_model(
        calls: u64,
        failed: u64,
        usage: Option<Usage>,
        model: &ModelConfig,
    ) -> Self {
        Self::for_requests(calls, failed, usage, &[], model)
    }

    pub(crate) fn for_requests(
        calls: u64,
        failed: u64,
        usage: Option<Usage>,
        requests: &[Usage],
        model: &ModelConfig,
    ) -> Self {
        if model.auth == ModelAuth::ChatGpt {
            Self {
                calls,
                failed,
                usage,
                on_plan: true,
                cost: Some((0.0, CostSource::Reported)),
            }
        } else {
            let cost = if failed >= calls {
                Some((0.0, CostSource::Reported))
            } else {
                priced_requests(usage, requests, model.price.as_ref())
            };
            Self {
                calls,
                failed,
                on_plan: false,
                usage,
                cost,
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn new(
        calls: u64,
        failed: u64,
        usage: Option<Usage>,
        price: Option<&ModelPrice>,
    ) -> Self {
        let cost = if failed >= calls {
            Some((0.0, CostSource::Reported))
        } else {
            priced(usage, price)
        };
        Self {
            calls,
            failed,
            on_plan: false,
            usage,
            cost,
        }
    }
}

/// A reported cost wins over the configured price.
#[cfg(test)]
fn priced(usage: Option<Usage>, price: Option<&ModelPrice>) -> Option<(f64, CostSource)> {
    usage.and_then(|usage| priced_request(&usage, price))
}

/// Prices a single provider request: a provider-reported cost wins over the
/// configured price table; otherwise the model's `price` table applies its
/// long-context tier to this single request alone.
// Checked 2026-12-21 against developers.openai.com/api/docs/models/gpt-6.3-astra:
// long-context pricing (> 272,000 input tokens) applies per API request, never
// across summed multi-request turns.
fn priced_request(usage: &Usage, price: Option<&ModelPrice>) -> Option<(f64, CostSource)> {
    usage
        .reported_cost_usd
        .map(|usd| (usd, CostSource::Reported))
        .or_else(|| price.map(|price| (price.cost_usd(usage), CostSource::Estimated)))
}

/// Prices a multi-request reply or research spend by pricing each provider
/// request under its own tier and summing the resulting costs before any
/// display rounding. Returns `None` if usage is unknown or any request has
/// neither a reported cost nor a configured price.
fn priced_requests(
    summary_usage: Option<Usage>,
    requests: &[Usage],
    price: Option<&ModelPrice>,
) -> Option<(f64, CostSource)> {
    let summary_usage = summary_usage?;
    let mut total_usd = 0.0;
    let mut source = CostSource::Reported;
    for request in each_request(&summary_usage, requests) {
        let (usd, req_source) = priced_request(request, price)?;
        total_usd += usd;
        source = combined(source, req_source);
    }
    Some((total_usd, source))
}

/// The requests behind a reply's usage. An empty list stands for one.
fn each_request<'a>(usage: &'a Usage, requests: &'a [Usage]) -> &'a [Usage] {
    if requests.is_empty() {
        std::slice::from_ref(usage)
    } else {
        requests
    }
}

fn combined(left: CostSource, right: CostSource) -> CostSource {
    if left == CostSource::Estimated || right == CostSource::Estimated {
        CostSource::Estimated
    } else {
        CostSource::Reported
    }
}

/// Running totals for a room's current conversation. They start over
/// whenever the conversation does: `/new`, `/model`, `/role`, `/mode message`,
/// and the terminal `reset`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ChatCost {
    pub(crate) replies: u64,
    /// Replies whose cost is known, reported or estimated.
    pub(crate) costed_replies: u64,
    /// Whether any summed cost is tellm's estimate rather than a reported one.
    pub(crate) estimated: bool,
    /// Sum of the known reply costs, in billionths of a US dollar, so the
    /// totals stay exact integers.
    nano_usd: u64,
    pub(crate) input_tokens: u64,
    pub(crate) cached_input_tokens: u64,
    pub(crate) cache_write_tokens: u64,
    pub(crate) output_tokens: u64,
    pub(crate) reasoning_tokens: u64,
    pub(crate) web_searches: u64,
    /// Research calls of the conversation's turns, failed ones included.
    pub(crate) research_calls: u64,
    pub(crate) research_failed: u64,
    pub(crate) research_searches: u64,
    pub(crate) research_input_tokens: u64,
    pub(crate) research_output_tokens: u64,
    /// The research share of `nano_usd`.
    research_nano_usd: u64,
    /// Illustrative API charges never enter the room's spending totals.
    plan: plan::Comparison,
}

const NANO_USD_PER_DOLLAR: f64 = 1_000_000_000.0;

impl ChatCost {
    /// Record every committed turn, including those with the footer hidden.
    pub(crate) fn record_reply(
        &mut self,
        reply: &ReplyCost,
        model: &ModelConfig,
        shown: bool,
        context: Option<ChatSize>,
    ) -> Option<String> {
        self.record(reply);
        if model.auth == ModelAuth::ChatGpt {
            let estimate = self.plan.record(reply);
            shown.then(|| plan::footer(self, reply.usage, estimate))
        } else {
            shown.then(|| cost_line(reply, self, context, model.summary_token_threshold()))
        }
    }

    pub(crate) fn record(&mut self, reply: &ReplyCost) {
        self.replies = self.replies.saturating_add(1);
        if let Some(usage) = &reply.usage {
            self.input_tokens = self.input_tokens.saturating_add(usage.input_tokens);
            self.cached_input_tokens = self
                .cached_input_tokens
                .saturating_add(usage.cached_input_tokens);
            self.cache_write_tokens = self
                .cache_write_tokens
                .saturating_add(usage.cache_write_tokens);
            self.output_tokens = self.output_tokens.saturating_add(usage.output_tokens);
            self.reasoning_tokens = self.reasoning_tokens.saturating_add(usage.reasoning_tokens);
            self.web_searches = self.web_searches.saturating_add(usage.web_searches);
        }
        if let Some(research) = &reply.research {
            self.research_calls = self.research_calls.saturating_add(research.calls);
            self.research_failed = self.research_failed.saturating_add(research.failed);
            if let Some(usage) = &research.usage {
                self.research_searches = self.research_searches.saturating_add(usage.web_searches);
                self.research_input_tokens = self
                    .research_input_tokens
                    .saturating_add(usage.total_input_tokens());
                self.research_output_tokens = self
                    .research_output_tokens
                    .saturating_add(usage.output_tokens);
            }
            if let Some((usd, _)) = research.cost {
                self.research_nano_usd = self.research_nano_usd.saturating_add(nano_usd(usd));
            }
        }
        // A reply counts as costed only when every part of it is known;
        // the known parts still join the total, which then reads as a lower
        // bound ("≥").
        let (known, estimated) = reply.known_parts();
        self.nano_usd = self.nano_usd.saturating_add(nano_usd(known));
        self.estimated |= estimated;
        if reply.total().is_some() {
            self.costed_replies = self.costed_replies.saturating_add(1);
        }
    }

    pub(crate) fn usd(&self) -> f64 {
        self.nano_usd as f64 / NANO_USD_PER_DOLLAR
    }

    fn research_usd(&self) -> f64 {
        self.research_nano_usd as f64 / NANO_USD_PER_DOLLAR
    }

    fn input_total(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.cached_input_tokens)
            .saturating_add(self.cache_write_tokens)
    }

    /// The percentage of input tokens read from the provider's cache, rounded
    /// to a whole number, or `None` before any reply reported input.
    fn cache_hit_percent(&self) -> Option<u64> {
        let total = u128::from(self.input_total());
        (total > 0).then(|| {
            let cached = u128::from(self.cached_input_tokens);
            ((cached * 100 + total / 2) / total) as u64
        })
    }
}

/// Float-to-int casts saturate, and NaN becomes 0.
fn nano_usd(usd: f64) -> u64 {
    (usd.max(0.0) * NANO_USD_PER_DOLLAR).round() as u64
}

const UNKNOWN_COST_LINE: &str = "Cost unknown: the provider reported no usage";

/// The line appended under a reply. `chat` already includes `reply`, and
/// `context` is the chat's size as of this reply, when known.
pub(crate) fn cost_line(
    reply: &ReplyCost,
    chat: &ChatCost,
    context: Option<ChatSize>,
    summary_tokens: u64,
) -> String {
    let Some(usage) = reply.usage else {
        return UNKNOWN_COST_LINE.to_string();
    };
    let mut line = match reply.cost {
        None => {
            let least = if reply.partial { "≥ " } else { "" };
            let mut line = format!(
                "Tokens {least}{} in · {least}{} out · no price set",
                format_tokens(usage.total_input_tokens()),
                format_tokens(usage.output_tokens),
            );
            let notes = reply_notes(reply);
            if !notes.is_empty() {
                line.push_str(&format!(" · {}", notes.join(", ")));
            }
            line
        }
        Some(_) => {
            let mut line = match reply.total() {
                Some((usd, source)) => format!("Cost {}{}", marker(source), format_usd(usd)),
                None => format!("Cost ≥ {}", format_usd(reply.known_parts().0)),
            };
            let notes = reply_notes(reply);
            if !notes.is_empty() {
                line.push_str(&format!(" ({})", notes.join(", ")));
            }
            line.push_str(&format!(
                " · this chat {}{}",
                chat_marker(chat),
                format_usd(chat.usd())
            ));
            line
        }
    };
    if let Some(size) = context {
        line.push_str(&format!(" · {}", chat_size(size, summary_tokens)));
    }
    line
}

/// The text of one of the bot's messages without the cost line or ChatGPT
/// plan footer it closes with, if any, so a quoted reply never shows the
/// model its own bill. A footer sent on its own, after a reply of images
/// only, leaves nothing.
pub(crate) fn without_cost_line(text: &str) -> &str {
    let text = text.trim_end();
    let (body, last) = text.rsplit_once("\n\n").unwrap_or(("", text));
    if plan::is_footer(last.trim()) {
        return body.trim_end();
    }
    let (body, last) = text.rsplit_once('\n').unwrap_or(("", text));
    if is_cost_line(last.trim()) {
        body.trim_end()
    } else {
        text
    }
}

/// Whether a line has the shape of every form [`cost_line`] writes.
fn is_cost_line(line: &str) -> bool {
    line == UNKNOWN_COST_LINE
        || (line.starts_with("Tokens ")
            && line.contains(" in · ")
            && line.contains(" out · no price set"))
        || (line.starts_with("Cost ") && line.contains(" · this chat "))
}

/// What the cost line says beside the amount: the turn's searches and, when
/// it used research, the research share or what went wrong with it.
fn reply_notes(reply: &ReplyCost) -> Vec<String> {
    let mut notes = Vec::new();
    let searches_run = reply.web_searches();
    if searches_run > 0 {
        notes.push(searches(searches_run));
    }
    if let Some(research) = reply.research {
        if research.failed >= research.calls {
            notes.push("research failed".to_string());
        } else {
            notes.push(match research.cost {
                _ if research.on_plan => "research on ChatGPT plan".to_string(),
                Some((usd, source)) => format!("research {}{}", marker(source), format_usd(usd)),
                None => "research cost unknown".to_string(),
            });
            if research.failed > 0 {
                notes.push(format!(
                    "{} of {} research calls failed",
                    research.failed, research.calls
                ));
            }
        }
    }
    notes
}

/// A chat's size in tokens, and whether it is only a lower bound because a
/// reply since the last measurement couldn't measure it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChatSize {
    pub(crate) tokens: u64,
    pub(crate) at_least: bool,
}

impl ChatSize {
    #[cfg(test)]
    pub(crate) fn exact(tokens: u64) -> Self {
        Self {
            tokens,
            at_least: false,
        }
    }
}

fn chat_size(size: ChatSize, summary_tokens: u64) -> String {
    format!(
        "{}{} of {} tokens",
        if size.at_least { "≥ " } else { "" },
        format_tokens(size.tokens),
        format_tokens(summary_tokens)
    )
}

/// The model details used in the `/cost` reply and its configuration hints.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PricedModel<'a> {
    key: &'a str,
    has_price: bool,
    plan: bool,
    summary_tokens: u64,
}

impl<'a> PricedModel<'a> {
    pub(crate) fn new(key: &'a str, model: Option<&ModelConfig>) -> Self {
        Self {
            key,
            has_price: model.is_some_and(|model| model.price.is_some()),
            plan: model.is_some_and(|model| model.auth == ModelAuth::ChatGpt),
            summary_tokens: model
                .map_or(CONTEXT_SUMMARY_TOKENS, ModelConfig::summary_token_threshold),
        }
    }
}

/// The `/cost` reply. `model` is the room's model and `researcher` its
/// research model, if it has one; `context` is the chat's size, when known.
pub(crate) fn summary(
    chat: &ChatCost,
    show_cost: bool,
    model: PricedModel<'_>,
    researcher: Option<PricedModel<'_>>,
    context: Option<ChatSize>,
) -> String {
    let mut lines = Vec::new();
    if model.plan {
        lines = plan::summary(chat, model.key, model.has_price, context);
    } else if chat.replies == 0 {
        lines.push("No replies in this chat yet.".to_string());
    } else {
        let total = if chat.costed_replies == 0 && chat.nano_usd == 0 {
            "cost unknown".to_string()
        } else {
            format!("{}{}", chat_marker(chat), format_usd(chat.usd()))
        };
        let basis = if chat.costed_replies == 0 {
            ""
        } else if chat.estimated {
            " (estimated from config.toml prices)"
        } else {
            " (as reported by the provider)"
        };
        lines.push(format!(
            "This chat: {total} over {}{basis}.",
            plural(chat.replies, "reply", "replies")
        ));

        lines.push(token_breakdown(chat));

        if chat.research_calls > 0 {
            let name = researcher.map_or("the research model", |model| model.key);
            let mut research = format!(
                "Research by {name}: {}",
                plural(chat.research_calls, "call", "calls")
            );
            if chat.research_failed > 0 {
                research.push_str(&format!(" ({} failed)", chat.research_failed));
            }
            if chat.research_searches > 0 {
                research.push_str(&format!(" · {}", searches(chat.research_searches)));
            }
            research.push_str(&format!(
                " · {} in · {} out",
                format_tokens(chat.research_input_tokens),
                format_tokens(chat.research_output_tokens)
            ));
            if researcher.is_some_and(|model| model.plan) {
                research.push_str(" · ChatGPT plan");
            } else if chat.research_nano_usd > 0 {
                research.push_str(&format!(" · ≈ {}", format_usd(chat.research_usd())));
            }
            lines.push(research);
        }

        if let Some(percent) = chat.cache_hit_percent() {
            lines.push(format!(
                "Cache: {percent}% of input tokens came from the cache."
            ));
        }

        if let Some(size) = context {
            let measured = if size.at_least {
                ", as measured before the model's own web search"
            } else {
                ""
            };
            lines.push(format!(
                "Chat size: {}{measured}; at {} tellm offers to summarize it into a new chat.",
                chat_size(size, model.summary_tokens),
                format_tokens(model.summary_tokens)
            ));
        }

        let uncosted = chat.replies - chat.costed_replies;
        if uncosted > 0 {
            let unpriced = std::iter::once(model)
                .chain(researcher.filter(|_| chat.research_calls > 0))
                .find(|model| !model.plan && !model.has_price);
            let reason = match unpriced {
                Some(model) => format!("add a [models.{}.price] table to config.toml", model.key),
                None => "the provider reported no usage".to_string(),
            };
            lines.push(format!(
                "{} had no cost: {reason}.",
                plural(uncosted, "reply", "replies")
            ));
        }
    }
    lines.push(if show_cost {
        "The cost line under each reply is on; /cost off hides it.".to_string()
    } else {
        "The cost line under each reply is off; /cost on shows it.".to_string()
    });
    lines.push("Totals start over with /new.".to_string());
    lines.join("\n")
}

fn token_breakdown(chat: &ChatCost) -> String {
    let mut tokens = format!("Tokens: {} in", format_tokens(chat.input_total()));
    let mut input_detail = Vec::new();
    if chat.cached_input_tokens > 0 {
        input_detail.push(format!(
            "{} cached",
            format_tokens(chat.cached_input_tokens)
        ));
    }
    if chat.cache_write_tokens > 0 {
        input_detail.push(format!(
            "{} cache writes",
            format_tokens(chat.cache_write_tokens)
        ));
    }
    if !input_detail.is_empty() {
        tokens.push_str(&format!(" ({})", input_detail.join(", ")));
    }
    tokens.push_str(&format!(" · {} out", format_tokens(chat.output_tokens)));
    if chat.reasoning_tokens > 0 {
        tokens.push_str(&format!(
            " ({} reasoning)",
            format_tokens(chat.reasoning_tokens)
        ));
    }
    if chat.web_searches > 0 {
        tokens.push_str(&format!(" · {}", searches(chat.web_searches)));
    }
    tokens
}

fn marker(source: CostSource) -> &'static str {
    match source {
        CostSource::Reported => "",
        CostSource::Estimated => "≈ ",
    }
}

/// "≥" when some replies have no known cost, so the sum is a lower bound;
/// "≈" when any part of it is an estimate.
fn chat_marker(chat: &ChatCost) -> &'static str {
    if chat.costed_replies < chat.replies {
        "≥ "
    } else if chat.estimated {
        "≈ "
    } else {
        ""
    }
}

fn searches(count: u64) -> String {
    plural(count, "search", "searches")
}

fn plural(count: u64, one: &str, many: &str) -> String {
    format!("{count} {}", if count == 1 { one } else { many })
}

/// Dollars with enough precision to tell cheap replies apart: four decimals
/// under a cent, three under a dollar, two above.
pub(crate) fn format_usd(usd: f64) -> String {
    if !usd.is_finite() || usd <= 0.0 {
        "$0".to_string()
    } else if usd < 0.0001 {
        "<$0.0001".to_string()
    } else if usd < 0.01 {
        format!("${usd:.4}")
    } else if usd < 1.0 {
        format!("${usd:.3}")
    } else {
        format!("${usd:.2}")
    }
}

pub(crate) fn format_tokens(tokens: u64) -> String {
    let scaled = |value: f64, unit: &str| {
        let text = format!("{value:.1}");
        format!("{}{unit}", text.strip_suffix(".0").unwrap_or(&text))
    };
    if tokens < 1_000 {
        tokens.to_string()
    } else if tokens < 999_950 {
        scaled(tokens as f64 / 1_000.0, "k")
    } else {
        scaled(tokens as f64 / 1_000_000.0, "M")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage(input: u64, cached: u64, output: u64, searches: u64) -> Usage {
        Usage {
            input_tokens: input,
            cached_input_tokens: cached,
            cache_write_tokens: 0,
            output_tokens: output,
            reasoning_tokens: 0,
            web_searches: searches,
            other_web_actions: 0,
            reported_cost_usd: None,
            context_tokens: None,
        }
    }

    fn gpt(has_price: bool) -> PricedModel<'static> {
        PricedModel {
            key: "gpt",
            plan: false,
            has_price,
            summary_tokens: CONTEXT_SUMMARY_TOKENS,
        }
    }

    fn price() -> ModelPrice {
        ModelPrice {
            input: 8.0,
            cached_input: Some(0.4),
            cache_write: Some(10.0),
            output: 40.0,
            web_search: Some(10.0),
            long_context: None,
        }
    }

    #[test]
    fn a_reported_cost_wins_over_the_configured_price() {
        let mut reported = usage(1_000, 0, 1_000, 0);
        reported.reported_cost_usd = Some(0.002);
        let reply = ReplyCost::new(Some(reported), Some(&price()));
        assert_eq!(reply.cost, Some((0.002, CostSource::Reported)));

        let estimated = ReplyCost::new(Some(usage(1_000_000, 0, 0, 0)), Some(&price()));
        assert_eq!(estimated.cost, Some((8.0, CostSource::Estimated)));

        assert_eq!(ReplyCost::new(Some(usage(1, 0, 1, 0)), None).cost, None);
        assert_eq!(ReplyCost::new(None, Some(&price())).cost, None);
    }

    #[test]
    fn cost_line_marks_estimates_searches_and_partial_totals() {
        let mut chat = ChatCost::default();
        let first = ReplyCost::new(Some(usage(10_000, 50_000, 1_000, 2)), Some(&price()));
        chat.record(&first);
        // 0.08 + 0.02 + 0.04 + 0.02
        assert_eq!(
            cost_line(&first, &chat, None, CONTEXT_SUMMARY_TOKENS),
            "Cost ≈ $0.160 (2 searches) · this chat ≈ $0.160"
        );
        assert_eq!(
            cost_line(
                &first,
                &chat,
                Some(ChatSize::exact(61_000)),
                CONTEXT_SUMMARY_TOKENS
            ),
            "Cost ≈ $0.160 (2 searches) · this chat ≈ $0.160 · 61k of 150k tokens"
        );
        assert_eq!(
            cost_line(&first, &chat, Some(ChatSize::exact(18_000)), 24_000),
            "Cost ≈ $0.160 (2 searches) · this chat ≈ $0.160 · 18k of 24k tokens"
        );
        let lower_bound = ChatSize {
            tokens: 6_000,
            at_least: true,
        };
        assert_eq!(
            cost_line(&first, &chat, Some(lower_bound), CONTEXT_SUMMARY_TOKENS),
            "Cost ≈ $0.160 (2 searches) · this chat ≈ $0.160 · ≥ 6k of 150k tokens"
        );
        assert_eq!(
            cost_line(&first, &chat, Some(lower_bound), 200_000),
            "Cost ≈ $0.160 (2 searches) · this chat ≈ $0.160 · ≥ 6k of 200k tokens"
        );
        assert!(
            summary(&chat, true, gpt(false), None, Some(lower_bound)).contains(
                "Chat size: ≥ 6k of 150k tokens, as measured before the model's own web search; at 150k tellm offers to summarize it into a new chat."
            )
        );
        let custom_model = PricedModel {
            key: "ollama",
            plan: false,
            has_price: false,
            summary_tokens: 24_000,
        };
        assert!(
            summary(&chat, true, custom_model, None, Some(lower_bound)).contains(
                "Chat size: ≥ 6k of 24k tokens, as measured before the model's own web search; at 24k tellm offers to summarize it into a new chat."
            )
        );

        let unpriced = ReplyCost::new(Some(usage(12_300, 0, 1_240, 0)), None);
        chat.record(&unpriced);
        assert_eq!(
            cost_line(&unpriced, &chat, None, CONTEXT_SUMMARY_TOKENS),
            "Tokens 12.3k in · 1.2k out · no price set"
        );
        assert_eq!(
            cost_line(
                &unpriced,
                &chat,
                Some(ChatSize::exact(13_540)),
                CONTEXT_SUMMARY_TOKENS
            ),
            "Tokens 12.3k in · 1.2k out · no price set · 13.5k of 150k tokens"
        );

        let mut billed = usage(1_000, 0, 100, 1);
        billed.reported_cost_usd = Some(0.0042);
        let reported = ReplyCost::new(Some(billed), None);
        chat.record(&reported);
        assert_eq!(
            cost_line(
                &reported,
                &chat,
                Some(ChatSize::exact(151_200)),
                CONTEXT_SUMMARY_TOKENS
            ),
            "Cost $0.0042 (1 search) · this chat ≥ $0.164 · 151.2k of 150k tokens"
        );

        let silent = ReplyCost::new(None, Some(&price()));
        assert_eq!(
            cost_line(&silent, &chat, None, CONTEXT_SUMMARY_TOKENS),
            "Cost unknown: the provider reported no usage"
        );
    }

    #[test]
    fn a_quoted_reply_loses_every_form_of_cost_line_and_nothing_else() {
        let mut chat = ChatCost::default();
        let priced = ReplyCost::new(Some(usage(10_000, 50_000, 1_000, 2)), Some(&price()));
        chat.record(&priced);
        let unpriced = ReplyCost::new(Some(usage(154, 0, 755, 0)), None);
        chat.record(&unpriced);
        let lines = [
            cost_line(&priced, &chat, None, CONTEXT_SUMMARY_TOKENS),
            cost_line(
                &priced,
                &chat,
                Some(ChatSize::exact(61_000)),
                CONTEXT_SUMMARY_TOKENS,
            ),
            cost_line(&priced, &chat, Some(ChatSize::exact(18_000)), 24_000),
            cost_line(&unpriced, &chat, None, CONTEXT_SUMMARY_TOKENS),
            cost_line(
                &unpriced,
                &chat,
                Some(ChatSize::exact(909)),
                CONTEXT_SUMMARY_TOKENS,
            ),
            cost_line(&unpriced, &chat, Some(ChatSize::exact(909)), 24_000),
            cost_line(
                &ReplyCost::new(None, None),
                &chat,
                None,
                CONTEXT_SUMMARY_TOKENS,
            ),
        ];
        for line in &lines {
            assert_eq!(
                without_cost_line(&format!("Answer.\nSecond line.\n\n{line}")),
                "Answer.\nSecond line.",
                "{line}"
            );
            assert_eq!(without_cost_line(line), "", "a cost line sent on its own");
        }
        for text in [
            "Costs rose.\n\nCost of living · this year",
            "Tokens 5 in · 6 out",
            "Plain answer.\n",
        ] {
            assert_eq!(without_cost_line(text), text.trim_end());
        }
    }

    #[test]
    fn a_quoted_plan_reply_loses_every_form_of_its_footer_and_nothing_else() {
        let model = |price: &str| -> ModelConfig {
            toml::from_str(&format!(
                "wire_format = \"responses\"\nmodel_name = \"any-model\"\nauth = \"chatgpt\"\n{price}"
            ))
            .unwrap()
        };
        let priced = model("[price]\ninput = 8\noutput = 40\nweb_search = 10");
        let unpriced = model("");
        let mut footers = Vec::new();
        for model in [&priced, &unpriced] {
            let mut chat = ChatCost::default();
            let mut footer = |usage: Option<Usage>| {
                let reply = ReplyCost::for_model(usage, model);
                footers.push(chat.record_reply(&reply, model, true, None).unwrap());
            };
            footer(None);
            footer(Some(usage(1_200, 0, 300, 0)));
            let mut busy = usage(210_300, 17_100, 7_100, 22);
            busy.other_web_actions = 2;
            footer(Some(busy));
        }
        assert!(
            footers.iter().any(|footer| footer.lines().count() == 3),
            "{footers:#?}"
        );
        for footer in &footers {
            // A rich message may show the footer's line breaks as spaces.
            for footer in [footer.clone(), footer.replace('\n', " ")] {
                assert_eq!(
                    without_cost_line(&format!("Option B.\nSecond line.\n\n{footer}")),
                    "Option B.\nSecond line.",
                    "{footer}"
                );
                assert_eq!(without_cost_line(&footer), "", "a footer sent on its own");
            }
        }
        for text in [
            "Use it.\n\nChatGPT plan · is what I use.",
            "ChatGPT plan · 1k in (no cache reads reported) · 300 out\nThat was the footer.",
        ] {
            assert_eq!(without_cost_line(text), text);
        }
    }

    #[test]
    fn reported_only_totals_carry_no_estimate_marker() {
        let mut chat = ChatCost::default();
        let mut billed = usage(1, 0, 1, 0);
        billed.reported_cost_usd = Some(1.5);
        let reply = ReplyCost::new(Some(billed), None);
        chat.record(&reply);
        chat.record(&reply);
        assert_eq!(
            cost_line(&reply, &chat, None, CONTEXT_SUMMARY_TOKENS),
            "Cost $1.50 · this chat $3.00"
        );
        assert!(!chat.estimated);
    }

    #[test]
    fn summary_reports_totals_tokens_and_the_line_setting() {
        let empty = summary(&ChatCost::default(), true, gpt(false), None, None);
        assert!(empty.starts_with("No replies in this chat yet."), "{empty}");
        assert!(empty.contains("/cost off hides it"), "{empty}");

        let mut chat = ChatCost::default();
        let mut reply_usage = usage(2_000, 98_000, 9_800, 3);
        reply_usage.cache_write_tokens = 1_000;
        reply_usage.reasoning_tokens = 6_100;
        chat.record(&ReplyCost::new(Some(reply_usage), Some(&price())));
        chat.record(&ReplyCost::new(Some(usage(100, 0, 10, 0)), None));
        let text = summary(
            &chat,
            false,
            gpt(false),
            None,
            Some(ChatSize::exact(48_000)),
        );
        assert!(
            text.contains(
                "This chat: ≥ $0.487 over 2 replies (estimated from config.toml prices)."
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "Tokens: 101.1k in (98k cached, 1k cache writes) · 9.8k out (6.1k reasoning) · 3 searches"
            ),
            "{text}"
        );
        assert!(
            text.contains("1 reply had no cost: add a [models.gpt.price] table"),
            "{text}"
        );
        // 98k of 101.1k input tokens.
        assert!(
            text.contains("Cache: 97% of input tokens came from the cache."),
            "{text}"
        );
        assert!(
            text.contains(
                "Chat size: 48k of 150k tokens; at 150k tellm offers to summarize it into a new chat."
            ),
            "{text}"
        );
        assert!(
            !text.contains("tellm summarizes it"),
            "non-plan /cost must not promise automatic summarization: {text}"
        );
        assert!(!empty.contains("Cache:"), "{empty}");
        assert!(text.contains("/cost on shows it"), "{text}");

        let priced = summary(&chat, true, gpt(true), None, None);
        assert!(
            priced.contains("1 reply had no cost: the provider reported no usage."),
            "{priced}"
        );
        assert!(!priced.contains("Chat size"), "{priced}");
    }

    #[test]
    fn the_cache_share_counts_reads_against_every_input_token() {
        let mut chat = ChatCost::default();
        chat.record(&ReplyCost::new(None, None));
        assert_eq!(chat.cache_hit_percent(), None, "no reported usage");

        chat.record(&ReplyCost::new(Some(usage(0, 0, 10, 0)), None));
        assert_eq!(chat.cache_hit_percent(), None, "no input yet");

        let mut writes = usage(1_000, 0, 10, 0);
        writes.cache_write_tokens = 9_000;
        chat.record(&ReplyCost::new(Some(writes), None));
        assert_eq!(chat.cache_hit_percent(), Some(0));

        chat.record(&ReplyCost::new(Some(usage(1_000, 9_000, 10, 0)), None));
        assert_eq!(chat.cache_hit_percent(), Some(45));
        assert!(
            summary(&chat, true, gpt(false), None, None)
                .contains("Cache: 45% of input tokens came from the cache.")
        );
    }

    fn sol_price() -> ModelPrice {
        ModelPrice {
            input: 2.0,
            cached_input: Some(0.10),
            cache_write: Some(2.5),
            output: 10.0,
            web_search: None,
            long_context: None,
        }
    }

    #[test]
    fn research_adds_its_share_to_the_line_and_the_total() {
        let mut chat = ChatCost::default();
        // Astra: 1k in + 20k cached + 500 out = 0.008 + 0.008 + 0.02.
        let research = ResearchCost::new(2, 0, Some(usage(1_000, 0, 200, 3)), Some(&sol_price()));
        let reply = ReplyCost::new(Some(usage(1_000, 20_000, 500, 0)), Some(&price()))
            .with_research(research);
        chat.record(&reply);
        // Research: 0.003 + 0.003.
        assert_eq!(
            cost_line(
                &reply,
                &chat,
                Some(ChatSize::exact(21_500)),
                CONTEXT_SUMMARY_TOKENS
            ),
            "Cost ≈ $0.040 (3 searches, research ≈ $0.0040) · this chat ≈ $0.040 · 21.5k of 150k tokens"
        );
        assert_eq!(chat.costed_replies, 1);
        assert_eq!(chat.research_calls, 2);
        assert_eq!(chat.research_searches, 3);
        // The conversation's own tokens alone make the cache share.
        assert_eq!(chat.input_total(), 21_000);
        assert_eq!(chat.cache_hit_percent(), Some(95));

        let text = summary(
            &chat,
            true,
            gpt(true),
            Some(PricedModel {
                key: "sol",
                plan: false,
                has_price: true,
                summary_tokens: CONTEXT_SUMMARY_TOKENS,
            }),
            None,
        );
        assert!(
            text.contains("Research by sol: 2 calls · 3 searches · 1k in · 200 out · ≈ $0.0040"),
            "{text}"
        );
        assert!(
            text.contains("Tokens: 21k in (20k cached) · 500 out"),
            "{text}"
        );
    }

    #[test]
    fn an_unpriced_or_failed_research_model_never_hides_its_part() {
        let mut chat = ChatCost::default();
        let unpriced = ResearchCost::new(1, 0, Some(usage(1_000, 0, 200, 2)), None);
        let reply =
            ReplyCost::new(Some(usage(1_000, 0, 100, 0)), Some(&price())).with_research(unpriced);
        chat.record(&reply);
        assert_eq!(
            cost_line(&reply, &chat, None, CONTEXT_SUMMARY_TOKENS),
            "Cost ≥ $0.012 (2 searches, research cost unknown) · this chat ≥ $0.012"
        );
        let text = summary(
            &chat,
            true,
            gpt(true),
            Some(PricedModel {
                key: "sol",
                plan: false,
                has_price: false,
                summary_tokens: CONTEXT_SUMMARY_TOKENS,
            }),
            None,
        );
        assert!(
            text.contains("1 reply had no cost: add a [models.sol.price] table"),
            "{text}"
        );

        let failed = ResearchCost::new(2, 2, None, Some(&sol_price()));
        let reply =
            ReplyCost::new(Some(usage(1_000, 0, 100, 0)), Some(&price())).with_research(failed);
        let mut chat = ChatCost::default();
        chat.record(&reply);
        assert_eq!(
            cost_line(&reply, &chat, None, CONTEXT_SUMMARY_TOKENS),
            "Cost ≈ $0.012 (research failed) · this chat ≈ $0.012"
        );

        let partly = ResearchCost::new(3, 1, Some(usage(1_000, 0, 0, 1)), Some(&sol_price()));
        let reply = ReplyCost::new(Some(usage(1_000, 0, 100, 0)), None).with_research(partly);
        assert_eq!(
            cost_line(&reply, &chat, None, CONTEXT_SUMMARY_TOKENS),
            "Tokens 1k in · 100 out · no price set · 1 search, research ≈ $0.0020, 1 of 3 research calls failed"
        );
    }

    #[test]
    fn plan_comparisons_use_each_replys_rates_and_keep_cached_input_in_the_total() {
        let model: ModelConfig = toml::from_str(
            r#"
            wire_format = "responses"
            model_name = "any-model"
            auth = "chatgpt"
            [price]
            input = 8
            cached_input = 0.4
            cache_write = 10
            output = 40
            web_search = 10
            [price.long_context]
            above_input_tokens = 272000
            input_multiplier = 2
            output_multiplier = 1.5
        "#,
        )
        .unwrap();
        let mut chat = ChatCost::default();
        let record = |chat: &mut ChatCost, usage, shown| {
            let reply = ReplyCost::for_model(usage, &model);
            chat.record_reply(&reply, &model, shown, None)
        };
        assert_eq!(
            record(&mut chat, Some(usage(157_600, 0, 4_700, 25)), false),
            None
        );
        record(&mut chat, Some(usage(200_000, 20_000, 8_100, 29)), false);
        let last = usage(193_200, 17_100, 7_100, 22);
        let line = record(&mut chat, Some(last), true).unwrap();
        assert_eq!(
            line,
            "ChatGPT plan · 210.3k in (17.1k cached) · 7.1k out · 22 searches\n\
                          This chat · 587.9k in · 19.9k out\n\
                          API equivalent ≈ $2.06 this reply · ≈ $5.98 this chat"
        );
        assert_eq!(chat.usd(), 0.0);
        let info = PricedModel::new("astra", Some(&model));
        let detail = summary(&chat, true, info, None, None);
        assert!(
            detail.contains("37.1k cached") && detail.contains("76 searches"),
            "{detail}"
        );
        assert!(
            detail.contains("6.3%") && detail.contains("2 of 3 replies"),
            "{detail}"
        );
        assert!(detail.contains("API equivalent ≈ $5.98"), "{detail}");
        assert!(
            !detail.contains("Long-context") && !detail.contains("150k"),
            "{detail}"
        );

        let missing = record(&mut chat, None, true).unwrap();
        assert!(
            missing.contains("3 of 4 replies") && missing.contains("partial"),
            "{missing}"
        );
        let mut long = usage(250_000, 20_000, 500, 1);
        long.cache_write_tokens = 10_000;
        long.other_web_actions = 2;
        let line = record(&mut chat, Some(long), true).unwrap();
        assert!(line.contains("API equivalent ≈ $4.26 this reply"), "{line}");
        let detail = summary(&chat, true, info, None, None);
        assert!(
            detail.contains("Long-context rates applied to 1 request."),
            "{detail}"
        );
        assert!(detail.contains("2 other web actions"), "{detail}");
        assert!(detail.contains("10k cache writes"), "{detail}");

        // A summary in two parts: each request keeps its own rate, and one
        // that reported nothing leaves the totals partial.
        let part = Some(usage(200_000, 0, 1_000, 0));
        let mut chat = ChatCost::default();
        for (answered, line) in [
            (vec![part, part], "API equivalent ≈ $3.28 this reply"),
            (vec![part, None], "(1 of 2 replies)"),
        ] {
            let reply = ReplyCost::for_summary(&answered, &model);
            let footer = chat.record_reply(&reply, &model, true, None).unwrap();
            assert!(footer.contains(line), "{footer}");
        }
    }

    #[test]
    fn a_summarys_cost_is_a_lower_bound_when_a_request_reported_nothing() {
        let mut model = ModelConfig {
            price: Some(sol_price()),
            ..toml::from_str("wire_format = \"responses\"\nmodel_name = \"m\"").unwrap()
        };
        let part = Some(usage(100_000, 0, 1_000, 0));
        let line = |answered: &[Option<Usage>], model: &ModelConfig| {
            let mut chat = ChatCost::default();
            let reply = ReplyCost::for_summary(answered, model);
            chat.record_reply(&reply, model, true, None).unwrap()
        };
        let full = line(&[part], &model);
        let at_least = line(&[None, part], &model);
        let amount = full
            .strip_prefix("Cost ≈ ")
            .and_then(|rest| rest.split_once(' '))
            .unwrap()
            .0;
        assert_eq!(at_least, format!("Cost ≥ {amount} · this chat ≥ {amount}"));
        assert_eq!(line(&[None], &model), UNKNOWN_COST_LINE);
        model.price = None;
        let at_least = line(&[part, None], &model);
        assert_eq!(at_least, "Tokens ≥ 100k in · ≥ 1k out · no price set");
        assert_eq!(
            without_cost_line(&format!("Notes.\n\n{at_least}")),
            "Notes."
        );
    }

    #[test]
    fn a_plan_researcher_does_not_inflate_api_spend() {
        let researcher: ModelConfig = toml::from_str(
            r#"
            wire_format = "responses"
            model_name = "custom"
            auth = "chatgpt"
            [price]
            input = 17
            output = 40
        "#,
        )
        .unwrap();
        let helper = ResearchCost::for_model(1, 0, Some(usage(100_000, 0, 800, 2)), &researcher);
        let reply =
            ReplyCost::new(Some(usage(1000, 0, 100, 0)), Some(&price())).with_research(helper);
        let mut chat = ChatCost::default();
        chat.record(&reply);
        assert_eq!(
            cost_line(&reply, &chat, None, CONTEXT_SUMMARY_TOKENS),
            "Cost ≈ $0.012 (2 searches, research on ChatGPT plan) · this chat ≈ $0.012"
        );
    }

    #[test]
    fn dollars_and_tokens_format_compactly() {
        assert_eq!(format_usd(0.0), "$0");
        assert_eq!(format_usd(0.000_02), "<$0.0001");
        assert_eq!(format_usd(0.004_24), "$0.0042");
        assert_eq!(format_usd(0.0316), "$0.032");
        assert_eq!(format_usd(12.346), "$12.35");
        assert_eq!(format_usd(f64::NAN), "$0");
        assert_eq!(format_tokens(950), "950");
        assert_eq!(format_tokens(1_000), "1k");
        assert_eq!(format_tokens(12_345), "12.3k");
        assert_eq!(format_tokens(999_949), "999.9k");
        assert_eq!(format_tokens(999_950), "1M");
        assert_eq!(format_tokens(2_500_000), "2.5M");
    }
}
