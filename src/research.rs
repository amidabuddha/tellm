//! Delegated web research (DESIGN.md § Research). A room model whose config
//! names a `researcher` gets tellm's research function instead of its
//! provider's own web search. When it calls the function, tellm sends the
//! brief to the research model, which searches with its own provider's
//! search and answers with condensed findings, and the turn continues with
//! them. The research model sees the brief and nothing else: no role, no
//! memory, no summary and no history.
//!
//! [`complete_turn`] runs a whole turn: every request to the room's model
//! and every research call in between. It returns one reply and one turn
//! for the history, or an error, so a call is never stored without its
//! answer.

use std::future::Future;
use std::sync::Arc;
use std::time::{Instant, SystemTime};

use tellm_config::{ModelConfig, WireFormat};
use tellm_core::research::{CitedSource, MAX_CALLS_PER_MESSAGE, ResearchCall, ResearchResult};
use tellm_core::{ChatRequest, ChatResponse, ContentPart, Usage, shared};
use tokio::task::JoinSet;

use crate::console;
use crate::model_turn::TurnError;

/// A room model's research model, resolved from its `researcher` key.
#[derive(Debug, Clone)]
pub(crate) struct ResearchModel {
    pub(crate) key: String,
    pub(crate) config: ModelConfig,
}

/// The research model's system prompt. It is fixed, so the provider can
/// cache it; the date goes into the request's input instead.
pub(crate) const RESEARCH_SYSTEM: &str = "Search the web for what the brief asks and \
    report what you find. The brief is all you get: there is no conversation before it. \
    Report the facts that bear on the brief, with numbers, dates and units, and name the \
    source of each. Report findings, not advice: don't recommend or draw conclusions the \
    sources don't state. Say where sources disagree, where information is missing, and how \
    recent it is. Prefer primary and recent sources. Be compact: no introduction or closing \
    summary, plain sentences or short bullets, under 300 words unless the brief asks for \
    more. Never invent a source or a URL. Write in the brief's language.";

/// The answer to a call over the message's research limit.
pub(crate) const LIMIT_REACHED: &str = "Research limit for this message reached. Answer with \
    what you have and say what you could not check.";
/// The answer to a call made while summarizing.
pub(crate) const NOT_WHILE_SUMMARIZING: &str = "Research is not available while summarizing. \
    Write the summary from the conversation.";
/// The answer to a call whose brief can't be read, or that named another
/// function.
pub(crate) const MALFORMED_CALL: &str =
    "This call could not be read. Call research with a non-empty brief.";
/// Put before findings the research model wrote without searching, so the
/// room's model knows they weren't checked against the web.
pub(crate) const NO_SEARCH_PREFIX: &str = "(Answered without a web search.)\n\n";
/// Longest findings passed on. They are stored with the turn and replayed
/// on every later request of the conversation, so a research model that
/// ignores the length the prompt asks for can't bloat the chat.
pub(crate) const MAX_FINDINGS_CHARS: usize = 12_000;
/// Most sources listed under the findings.
const MAX_LISTED_SOURCES: usize = 8;

/// Why a research request failed, as the room's model is told. The
/// provider's own error text stays in the log: it was written for whoever
/// runs tellm, and the answer is stored and sent to the room model's
/// provider with every later request of the conversation.
fn failure_reason(error: &TurnError) -> &'static str {
    if error.usage_limit {
        "the research model's usage limit was reached"
    } else if error.context_window {
        "the brief was too long for the research model"
    } else if error.temporary {
        "the research model was unavailable or too slow"
    } else {
        "the research model returned an error"
    }
}

/// The answer to a call whose research request failed.
pub(crate) fn failed(reason: &str) -> String {
    format!(
        "Research failed ({reason}). Answer from what you know and say that you could not \
         check current sources."
    )
}

/// How far one turn may go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Limits {
    /// Research calls sent to the research model; calls past it get
    /// `refusal`.
    pub(crate) calls: usize,
    /// Requests to the room's model; a model still calling research at the
    /// last one fails the turn.
    pub(crate) main_requests: usize,
    /// Whether going on with a reply that its provider paused counts as one
    /// of them too.
    pub(crate) counts_pauses: bool,
    pub(crate) refusal: &'static str,
    /// Whether the reply gets a line listing its sources (see
    /// [`with_sources`]). A summary's text becomes the new chat's start, so
    /// it stays the model's own.
    pub(crate) lists_sources: bool,
}

impl Limits {
    /// A user message: up to the limit the function's description states.
    pub(crate) const MESSAGE: Self = Self {
        calls: MAX_CALLS_PER_MESSAGE,
        main_requests: 5,
        counts_pauses: false,
        refusal: LIMIT_REACHED,
        lists_sources: true,
    };
    /// A summary request declares the function too, so its tool list (and
    /// with it the cached prefix) is the conversation's, but it never
    /// researches. After a refused call it can answer in one more request, if
    /// the summary has one left: each resends its part of the conversation,
    /// so all of them count.
    pub(crate) const fn summary(requests_left: usize) -> Self {
        Self {
            calls: 0,
            main_requests: requests_left,
            counts_pauses: true,
            refusal: NOT_WHILE_SUMMARIZING,
            lists_sources: false,
        }
    }
}

/// What a turn's research calls used.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ResearchSpend {
    /// Calls sent to the research model, failed ones included.
    pub(crate) calls: u64,
    pub(crate) failed: u64,
    /// The successful calls' usage, summed; `None` when one of them reported
    /// none, or none succeeded.
    pub(crate) usage: Option<Usage>,
    /// Per-request usage for each successful research request, kept so each
    /// request selects its own price tier before costs are summed. Empty
    /// whenever `usage` is `None`.
    pub(crate) request_usages: Vec<Usage>,
}

/// A finished turn: one reply holding every request's text and images, the
/// whole exchange as one turn in `turn_items`, and the room model's usage
/// summed over its requests (its size is the last request's). `research` is
/// set when any call reached the research model.
#[derive(Debug)]
pub(crate) struct Researched {
    pub(crate) response: ChatResponse,
    pub(crate) research: Option<ResearchSpend>,
}

/// Runs one turn of the room's model, answering its research calls until it
/// replies without one. `dispatch` sends a request to a model; `still_wanted`
/// says whether the turn should go on (the chat wasn't reset, revoked or
/// shut down) and is asked before each round of research and again before
/// the room's model gets its findings, since a round can take minutes.
/// Returns `None` when the turn is no longer wanted.
///
/// If any of the room model's requests reports no usage, the turn's usage is
/// `None`: a partial sum would understate the cost. An error carries what the
/// requests before it reported.
pub(crate) async fn complete_turn<D, Fut, W, WFut>(
    main: &ModelConfig,
    mut request: ChatRequest,
    researcher: Option<&ResearchModel>,
    limits: Limits,
    dispatch: D,
    mut still_wanted: W,
) -> Result<Option<Researched>, TurnError>
where
    D: Fn(ModelConfig, ChatRequest) -> Fut + Clone + Send + 'static,
    Fut: Future<Output = Result<ChatResponse, TurnError>> + Send + 'static,
    W: FnMut() -> WFut,
    WFut: Future<Output = bool>,
{
    if !request.research {
        request.history = without_research_calls(main.wire_format, request.history);
    }
    let history = request.history.clone();
    let mut turn_items: Vec<Arc<serde_json::Value>> = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    let mut images = Vec::new();
    let mut answered: Vec<Option<Usage>> = Vec::new();
    let mut spend: Option<ResearchSpend> = None;
    let mut calls_left = limits.calls;
    let mut sources = Vec::new();
    let today = console::local_date(SystemTime::now());

    for sent in 0..limits.main_requests {
        let taken = if limits.counts_pauses {
            answered.len()
        } else {
            sent
        };
        if taken >= limits.main_requests {
            break;
        }
        // The new message goes out once: a continuation finds it among the
        // turn's items.
        let input = std::mem::take(&mut request.input);
        let sent = ChatRequest {
            input,
            max_requests: limits.counts_pauses.then(|| limits.main_requests - taken),
            ..request.clone()
        };
        let response = match dispatch(main.clone(), sent).await {
            Ok(response) => response,
            Err(error) => return Err(error.after(answered)),
        };
        answered.extend(response.answered_requests());
        add_sources(
            &mut sources,
            own_search_sources(main.wire_format, &response),
        );
        turn_items.extend(shared(response.turn_items));
        if !response.text.trim().is_empty() {
            texts.push(response.text);
        }
        images.extend(response.images);

        if response.research_calls.is_empty() {
            // Nothing else holds the turn's items after this, so they are
            // moved into the reply, not copied.
            drop(request);
            let text = texts.join("\n\n");
            return Ok(Some(Researched {
                response: ChatResponse {
                    text: if limits.lists_sources {
                        with_sources(text, &sources)
                    } else {
                        text
                    },
                    images,
                    turn_items: turn_items.into_iter().map(Arc::unwrap_or_clone).collect(),
                    usage: Usage::of_requests(&answered).0,
                    request_usages: answered,
                    research_calls: Vec::new(),
                    incomplete: response.incomplete,
                },
                research: spend,
            }));
        }
        if !still_wanted().await {
            return Ok(None);
        }

        let (results, round) = answer_calls(
            &response.research_calls,
            researcher,
            &mut calls_left,
            limits.refusal,
            &today,
            &dispatch,
            &mut sources,
        )
        .await;
        if let Some(round) = round {
            add_spend(spend.get_or_insert_with(ResearchSpend::default), round);
        }
        if !still_wanted().await {
            return Ok(None);
        }

        request.history = history.iter().chain(&turn_items).cloned().collect();
        request.research_results = results;
    }
    let error = format!(
        "the model was still calling research after {} request{}, so this turn was not saved",
        limits.main_requests,
        if limits.main_requests == 1 { "" } else { "s" }
    );
    Err(TurnError::from(error).after(answered))
}

/// Adds one round of calls to the turn's spend. Usage covers the successful
/// calls only, and is unknown once one of them reported none.
/// The history a request that doesn't offer the research function sends:
/// research exchanges become plain text, so their facts stay without calls
/// to a function the request doesn't declare. That is the case once web
/// search is turned off, or the model's `researcher` was removed from the
/// config. The stored history keeps the calls; turned back on, they replay
/// as they were. The rewrite is the same on every request, so the prefix
/// stays cacheable.
fn without_research_calls(
    wire_format: WireFormat,
    history: Vec<Arc<serde_json::Value>>,
) -> Vec<Arc<serde_json::Value>> {
    match wire_format {
        WireFormat::Responses => tellm_openai::research_as_text(history),
        WireFormat::Anthropic => tellm_anthropic::research_as_text(history),
        WireFormat::Compat | WireFormat::Gemini => history,
    }
}

fn add_spend(total: &mut ResearchSpend, round: ResearchSpend) {
    let earlier_success = total.calls > total.failed;
    let round_success = round.calls > round.failed;
    match (earlier_success, round_success) {
        (_, false) => {}
        (false, true) => {
            total.usage = round.usage;
            total.request_usages = round.request_usages;
        }
        (true, true) => match (total.usage, round.usage) {
            (Some(mut sum), Some(more)) => {
                sum.add(&more);
                total.usage = Some(sum);
                total.request_usages.extend(round.request_usages);
            }
            _ => {
                total.usage = None;
                total.request_usages.clear();
            }
        },
    }
    total.calls += round.calls;
    total.failed += round.failed;
}

/// Answers one reply's calls in order. Calls with a brief, within the limit,
/// go to the research model at once, side by side; every other call gets a
/// fixed answer. The sources the findings cite join `sources`, in call
/// order. The spend is `None` when no call reached the research model.
async fn answer_calls<D, Fut>(
    calls: &[ResearchCall],
    researcher: Option<&ResearchModel>,
    calls_left: &mut usize,
    refusal: &str,
    today: &str,
    dispatch: &D,
    sources: &mut Vec<CitedSource>,
) -> (Vec<ResearchResult>, Option<ResearchSpend>)
where
    D: Fn(ModelConfig, ChatRequest) -> Fut + Clone + Send + 'static,
    Fut: Future<Output = Result<ChatResponse, TurnError>> + Send + 'static,
{
    let mut outputs: Vec<Option<String>> = vec![None; calls.len()];
    let mut call_sources: Vec<Vec<CitedSource>> = vec![Vec::new(); calls.len()];
    let mut searches = JoinSet::new();
    for (index, call) in calls.iter().enumerate() {
        let Some(brief) = &call.brief else {
            outputs[index] = Some(MALFORMED_CALL.to_string());
            continue;
        };
        let Some(researcher) = researcher.filter(|_| *calls_left > 0) else {
            outputs[index] = Some(refusal.to_string());
            continue;
        };
        *calls_left -= 1;
        let send = dispatch.clone();
        let config = researcher.config.clone();
        let request = research_request(&config, brief, today);
        searches.spawn(async move { (index, send(config, request).await) });
    }

    let mut spend = ResearchSpend {
        calls: searches.len() as u64,
        ..ResearchSpend::default()
    };
    // Each successful call's usage is added up; one without any makes the
    // sum unknown, and a round where every call failed has none.
    let mut usage_sum: Option<Usage> = None;
    let mut usage_unknown = false;
    let mut request_usages: Vec<Usage> = Vec::new();
    let dispatched = spend.calls;
    let started = Instant::now();
    let wire_format = researcher.map(|researcher| researcher.config.wire_format);
    while let Some(joined) = searches.join_next().await {
        let (index, result) = match joined {
            Ok(done) => done,
            Err(error) => {
                // A research task that panicked has no index to report; its
                // slot is filled with the failure below.
                log::warn!(target: "tellm::research", "research task ended abnormally: {error}");
                spend.failed += 1;
                continue;
            }
        };
        match result {
            Ok(response) => {
                match response.usage {
                    Some(more) => {
                        request_usages.extend(response.billable_usages());
                        match usage_sum.as_mut() {
                            Some(sum) => sum.add(&more),
                            None => usage_sum = Some(more),
                        }
                    }
                    None => usage_unknown = true,
                }
                let cited = cited_sources(&response, wire_format);
                outputs[index] = Some(findings(&response, &cited));
                call_sources[index] = cited;
            }
            Err(error) => {
                log::warn!(
                    target: "tellm::research",
                    "research call failed context_window={} error={:?}",
                    error.context_window,
                    error.message
                );
                spend.failed += 1;
                outputs[index] = Some(failed(failure_reason(&error)));
            }
        }
    }
    spend.usage = usage_sum.filter(|_| !usage_unknown);
    spend.request_usages = if usage_unknown {
        Vec::new()
    } else {
        request_usages
    };
    add_sources(sources, call_sources.into_iter().flatten());

    let results = calls
        .iter()
        .zip(outputs)
        .map(|(call, output)| ResearchResult {
            call_id: call.call_id.clone(),
            output: output.unwrap_or_else(|| failed("the research task ended abnormally")),
        })
        .collect();
    if dispatched == 0 {
        return (results, None);
    }
    log::info!(
        target: "tellm::research",
        "researched model={} calls={} failed={} searches={} duration_ms={}",
        researcher.map_or("none", |researcher| researcher.key.as_str()),
        spend.calls,
        spend.failed,
        spend.usage.map_or(0, |usage| usage.web_searches),
        started.elapsed().as_millis()
    );
    (results, Some(spend))
}

/// The research model's request: its fixed system prompt, no history, and
/// today's date with the brief. It searches with its provider's own search
/// at its own configured reasoning level; a room's `/reasoning` applies to
/// the room's model only.
pub(crate) fn research_request(config: &ModelConfig, brief: &str, today: &str) -> ChatRequest {
    ChatRequest {
        model: config.model_name.clone(),
        system: Some(RESEARCH_SYSTEM.to_string()),
        history: Vec::new(),
        input: vec![ContentPart::Text {
            text: format!("Today is {today}.\n\n{brief}"),
        }],
        thinking: config.thinking,
        web_search: true,
        image_generation: false,
        research: false,
        research_results: Vec::new(),
        one_off: true,
        max_requests: None,
    }
}

/// Adds the sources not already listed, keeping the order of first mention.
fn add_sources(sources: &mut Vec<CitedSource>, more: impl IntoIterator<Item = CitedSource>) {
    for source in more {
        if !sources.iter().any(|known| known.url == source.url) {
            sources.push(source);
        }
    }
}

/// The sources the room's model cited from its provider's own web search,
/// on the wire formats whose terms ask for citations to reach the user:
/// Responses and Anthropic (see [`with_sources`]). A reply that didn't
/// search cites none. Gemini's grounded replies are left as they are:
/// Google's terms tie showing grounded results to its Search Suggestions,
/// not to a list of links (checked 2026-12-12 against
/// aistudio.google.com/docs/terms).
fn own_search_sources(wire_format: WireFormat, response: &ChatResponse) -> Vec<CitedSource> {
    match wire_format {
        WireFormat::Responses | WireFormat::Anthropic => cited_sources(response, Some(wire_format)),
        WireFormat::Gemini | WireFormat::Compat => Vec::new(),
    }
}

/// The sources a model's reply cites, where its wire format reports
/// them: `url_citation` annotations on Responses and Gemini,
/// `web_search_result_location` citations on Anthropic.
fn cited_sources(response: &ChatResponse, wire_format: Option<WireFormat>) -> Vec<CitedSource> {
    match wire_format {
        Some(WireFormat::Responses) => tellm_openai::cited_sources(&response.turn_items),
        Some(WireFormat::Gemini) => tellm_gemini::cited_sources(&response.turn_items),
        Some(WireFormat::Anthropic) => tellm_anthropic::cited_sources(&response.turn_items),
        Some(WireFormat::Compat) | None => Vec::new(),
    }
}

/// The findings the room's model gets for one call: the research model's
/// text, cut at [`MAX_FINDINGS_CHARS`], with the sources it cited, and a
/// note when it ran no search.
fn findings(response: &ChatResponse, sources: &[CitedSource]) -> String {
    let mut text = response.text.trim().to_string();
    if text.is_empty() {
        text = "(The research model returned no findings.)".to_string();
    }
    if text.chars().count() > MAX_FINDINGS_CHARS {
        text = text.chars().take(MAX_FINDINGS_CHARS).collect();
        text.push_str(&format!(
            "\n\n(Findings cut at {MAX_FINDINGS_CHARS} characters.)"
        ));
    }
    if !sources.is_empty() {
        text.push_str("\n\nSources:");
        for source in sources.iter().take(MAX_LISTED_SOURCES) {
            text.push_str(&format!("\n- {}", markdown_link(source)));
        }
    }
    if response.usage.is_some_and(|usage| !usage.used_web()) {
        text.insert_str(0, NO_SEARCH_PREFIX);
    }
    text
}

/// The reply as the chat gets it. Providers whose search results reach the
/// user through the reply ask for citations the user can see (OpenAI: "you
/// must show inline citations as prominent, clickable links", checked
/// 2026-12-12 against developers.openai.com, web search guide; Anthropic:
/// API output shown to end users must include citations to the original
/// source, checked 2026-12-12 against platform.claude.com, web search
/// tool). The sources are those the research model cited and those the
/// room's model cited from its own provider's search. The research
/// function's description asks the room's model to link the sources it
/// uses, and OpenAI models link what they cite; Claude returns citations
/// beside its text, not in it. A reply that links none of the sources gets
/// a line listing them. A source counts as
/// linked when the reply holds its URL without the query, since models
/// often drop tracking parameters. Only the delivered copy carries the
/// line, like the cost line, and a reply without text gets none.
fn with_sources(text: String, sources: &[CitedSource]) -> String {
    if text.trim().is_empty() || sources.is_empty() {
        return text;
    }
    let linked = sources.iter().any(|source| {
        let base = source.url.split(['?', '#']).next().unwrap_or_default();
        !base.is_empty() && text.contains(base)
    });
    if linked {
        return text;
    }
    let links: Vec<String> = sources
        .iter()
        .take(MAX_LISTED_SOURCES)
        .map(markdown_link)
        .collect();
    format!("{text}\n\nSources: {}", links.join(" · "))
}

/// A Markdown link to a source, labelled with its title or, without one,
/// its host. Brackets in the title and parentheses or spaces in the URL
/// would end the link early, so they are replaced or percent-encoded.
fn markdown_link(source: &CitedSource) -> String {
    let title = source.title.trim();
    let label = if title.is_empty() {
        source
            .url
            .split("://")
            .nth(1)
            .and_then(|rest| rest.split(['/', '?', '#']).next())
            .filter(|host| !host.is_empty())
            .unwrap_or(&source.url)
            .to_string()
    } else {
        title
            .replace('[', "(")
            .replace(']', ")")
            .replace(['\n', '\r'], " ")
    };
    let url = source
        .url
        .replace(' ', "%20")
        .replace('(', "%28")
        .replace(')', "%29");
    format!("[{label}]({url})")
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use serde_json::json;
    use tellm_core::ThinkingLevel;

    use super::*;

    fn model(name: &str, wire_format: WireFormat, thinking: ThinkingLevel) -> ModelConfig {
        ModelConfig {
            wire_format,
            model_name: name.to_string(),
            base_url: None,
            allow_insecure_http: false,
            api_key_secret: Some("k".to_string()),
            auth: tellm_config::ModelAuth::ApiKey,
            thinking,
            max_effort: None,
            off_effort: None,
            max_output_tokens: None,
            summary_tokens: None,
            price: None,
            researcher: None,
            request: std::collections::BTreeMap::new(),
        }
    }

    fn astra() -> ModelConfig {
        let mut astra = model("gpt-6.2-astra", WireFormat::Responses, ThinkingLevel::High);
        astra.researcher = Some("sol".to_string());
        astra
    }

    fn sol() -> ResearchModel {
        ResearchModel {
            key: "sol".to_string(),
            config: model("gpt-6.2-sol", WireFormat::Responses, ThinkingLevel::Medium),
        }
    }

    fn request() -> ChatRequest {
        ChatRequest {
            model: "gpt-6.2-astra".to_string(),
            system: Some("Be brief.".to_string()),
            history: shared(vec![json!({"old": 1})]),
            input: vec![ContentPart::Text {
                text: "What's the EUR rate?".to_string(),
            }],
            thinking: ThinkingLevel::High,
            research: true,
            ..ChatRequest::default()
        }
    }

    fn usage(input: u64, output: u64, searches: u64) -> Option<Usage> {
        Some(Usage {
            input_tokens: input,
            output_tokens: output,
            web_searches: searches,
            ..Usage::default()
        })
    }

    fn calls(briefs: &[Option<&str>]) -> Vec<ResearchCall> {
        briefs
            .iter()
            .enumerate()
            .map(|(index, brief)| ResearchCall {
                call_id: format!("call_{index}"),
                brief: brief.map(str::to_string),
            })
            .collect()
    }

    /// A main reply that calls research once per brief.
    fn calling(round: usize, briefs: &[Option<&str>]) -> ChatResponse {
        ChatResponse {
            text: String::new(),
            turn_items: vec![json!({"round": round, "calls": briefs.len()})],
            usage: usage(100, 10, 0),
            research_calls: calls(briefs),
            ..ChatResponse::default()
        }
    }

    fn answer(round: usize, text: &str) -> ChatResponse {
        ChatResponse {
            text: text.to_string(),
            turn_items: vec![json!({"round": round, "answer": text})],
            usage: usage(200, 20, 0),
            ..ChatResponse::default()
        }
    }

    type Sent = Arc<Mutex<Vec<(String, ChatRequest)>>>;
    type Reply = std::pin::Pin<Box<dyn Future<Output = Result<ChatResponse, TurnError>> + Send>>;

    /// A dispatcher that records every request and answers the room's model
    /// from `main` in order; the research model answers with its brief.
    fn scripted(
        main: Vec<ChatResponse>,
    ) -> (
        Sent,
        impl Fn(ModelConfig, ChatRequest) -> Reply + Clone + Send + 'static,
    ) {
        let sent: Sent = Arc::default();
        let replies = Arc::new(Mutex::new(main.into_iter()));
        let log = sent.clone();
        let dispatch = move |config: ModelConfig, request: ChatRequest| {
            log.lock()
                .unwrap()
                .push((config.model_name.clone(), request.clone()));
            let replies = replies.clone();
            Box::pin(async move {
                if config.model_name == "gpt-6.2-sol" {
                    let ContentPart::Text { text } = &request.input[0] else {
                        unreachable!()
                    };
                    let brief = text.split("\n\n").nth(1).unwrap_or_default();
                    return Ok(ChatResponse {
                        text: format!("Findings for {brief}"),
                        usage: usage(50, 30, 2),
                        ..ChatResponse::default()
                    });
                }
                Ok(replies.lock().unwrap().next().expect("a scripted reply"))
            }) as Reply
        };
        (sent, dispatch)
    }

    async fn yes() -> bool {
        true
    }

    #[tokio::test]
    async fn a_request_without_research_replays_research_exchanges_as_text() {
        let call = json!({
            "type": "function_call",
            "call_id": "call_1",
            "name": "research",
            "arguments": "{\"brief\":\"EUR to BGN\"}"
        });
        let output =
            json!({"type": "function_call_output", "call_id": "call_1", "output": "1.95583."});
        let mut off = request();
        off.research = false;
        off.history = shared(vec![json!({"old": 1}), call.clone(), output.clone()]);

        let (sent, dispatch) = scripted(vec![answer(0, "Still 1.95583.")]);
        complete_turn(&astra(), off.clone(), None, Limits::MESSAGE, dispatch, yes)
            .await
            .unwrap();
        assert_eq!(
            sent.lock().unwrap()[0].1.history,
            shared(vec![
                json!({"old": 1}),
                json!({
                    "role": "assistant",
                    "content": tellm_core::research::exchange_as_text("EUR to BGN", "1.95583.")
                })
            ])
        );

        // Offered again, the calls replay as they were stored.
        let mut on = off;
        on.research = true;
        let (sent, dispatch) = scripted(vec![answer(0, "Yes.")]);
        complete_turn(&astra(), on, Some(&sol()), Limits::MESSAGE, dispatch, yes)
            .await
            .unwrap();
        assert_eq!(*sent.lock().unwrap()[0].1.history[1], call);
    }

    /// An item can hold a whole file, so no request of a turn copies one.
    #[tokio::test]
    async fn every_request_of_a_turn_shares_the_items_before_it() {
        let file_at = |item: &serde_json::Value| item["file"].as_str().map(str::as_ptr);
        let mut call = calling(0, &[Some("EUR to BGN rate today")]);
        call.turn_items[0]["file"] = json!("a whole file");
        let new_file = file_at(&call.turn_items[0]);
        let asked = request();
        let (sent, dispatch) = scripted(vec![call, answer(1, "It's 1.9558.")]);
        let limits = Limits::MESSAGE;
        complete_turn(&astra(), asked.clone(), Some(&sol()), limits, dispatch, yes)
            .await
            .unwrap();

        let sent = sent.lock().unwrap();
        for (_, request) in [&sent[0], &sent[2]] {
            assert!(Arc::ptr_eq(&request.history[0], &asked.history[0]));
        }
        assert_eq!(file_at(&sent[2].1.history[1]), new_file);
    }

    #[tokio::test]
    async fn a_turn_without_calls_never_reaches_the_research_model() {
        let (sent, dispatch) = scripted(vec![answer(0, "It's 1.96.")]);
        let done = complete_turn(
            &astra(),
            request(),
            Some(&sol()),
            Limits::MESSAGE,
            dispatch,
            yes,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(done.response.text, "It's 1.96.");
        assert!(done.research.is_none());
        assert_eq!(sent.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn research_findings_continue_the_turn_as_one_exchange() {
        let (sent, dispatch) = scripted(vec![
            calling(0, &[Some("EUR to BGN rate today")]),
            answer(1, "It's 1.9558."),
        ]);
        let done = complete_turn(
            &astra(),
            request(),
            Some(&sol()),
            Limits::MESSAGE,
            dispatch,
            yes,
        )
        .await
        .unwrap()
        .unwrap();

        let sent = sent.lock().unwrap();
        assert_eq!(sent.len(), 3);
        // The research model gets its own prompt, the date and the brief:
        // nothing of the room's role, history or settings.
        let (name, research) = &sent[1];
        assert_eq!(name, "gpt-6.2-sol");
        assert_eq!(research.system.as_deref(), Some(RESEARCH_SYSTEM));
        assert!(research.history.is_empty());
        let ContentPart::Text { text } = &research.input[0] else {
            panic!("text input")
        };
        assert!(text.starts_with("Today is "), "{text}");
        assert!(text.ends_with("\n\nEUR to BGN rate today"), "{text}");
        assert_eq!(research.thinking, ThinkingLevel::Medium);
        assert!(research.web_search && !research.research);

        // The continuation replays the first request's items and ends with
        // the answers; its settings are the first request's.
        let (_, continuation) = &sent[2];
        assert_eq!(
            continuation.history,
            shared(vec![json!({"old": 1}), json!({"round": 0, "calls": 1})])
        );
        assert!(continuation.input.is_empty());
        assert_eq!(continuation.research_results.len(), 1);
        assert_eq!(continuation.research_results[0].call_id, "call_0");
        assert_eq!(
            continuation.research_results[0].output,
            "Findings for EUR to BGN rate today"
        );
        assert_eq!(continuation.system, sent[0].1.system);
        assert!(continuation.research && !continuation.web_search);
        assert_eq!(continuation.thinking, ThinkingLevel::High);

        assert_eq!(done.response.text, "It's 1.9558.");
        assert_eq!(
            done.response.turn_items,
            vec![
                json!({"round": 0, "calls": 1}),
                json!({"round": 1, "answer": "It's 1.9558."})
            ]
        );
        // The room model's requests are summed, its size is the last one's,
        // and the research model's usage is kept apart.
        let main_usage = done.response.usage.unwrap();
        assert_eq!(main_usage.input_tokens, 300);
        assert_eq!(main_usage.output_tokens, 30);
        assert_eq!(main_usage.context_size(), 220);
        assert_eq!(
            done.research,
            Some(ResearchSpend {
                calls: 1,
                failed: 0,
                usage: usage(50, 30, 2),
                request_usages: usage(50, 30, 2).into_iter().collect(),
            })
        );
    }

    #[tokio::test]
    async fn calls_of_one_reply_run_side_by_side() {
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let replies = Arc::new(Mutex::new(
            vec![
                calling(0, &[Some("first"), Some("second")]),
                answer(1, "Both."),
            ]
            .into_iter(),
        ));
        let dispatch = {
            let barrier = barrier.clone();
            move |config: ModelConfig, _request: ChatRequest| {
                let barrier = barrier.clone();
                let replies = replies.clone();
                async move {
                    if config.model_name == "gpt-6.2-sol" {
                        // Both calls must be in flight for either to pass.
                        barrier.wait().await;
                        return Ok(ChatResponse {
                            text: "found".to_string(),
                            usage: usage(1, 1, 1),
                            ..ChatResponse::default()
                        });
                    }
                    Ok(replies.lock().unwrap().next().unwrap())
                }
            }
        };
        let done = tokio::time::timeout(
            Duration::from_secs(5),
            complete_turn(
                &astra(),
                request(),
                Some(&sol()),
                Limits::MESSAGE,
                dispatch,
                yes,
            ),
        )
        .await
        .expect("the two research calls ran at the same time")
        .unwrap()
        .unwrap();
        assert_eq!(done.research.unwrap().calls, 2);
    }

    #[tokio::test]
    async fn calls_over_the_limit_and_unreadable_calls_get_fixed_answers() {
        let (sent, dispatch) = scripted(vec![
            calling(0, &[Some("a"), None, Some("b"), Some("c"), Some("d")]),
            answer(1, "Done."),
        ]);
        let done = complete_turn(
            &astra(),
            request(),
            Some(&sol()),
            Limits::MESSAGE,
            dispatch,
            yes,
        )
        .await
        .unwrap()
        .unwrap();
        let sent = sent.lock().unwrap();
        let research_requests = sent
            .iter()
            .filter(|(name, _)| name == "gpt-6.2-sol")
            .count();
        assert_eq!(research_requests, MAX_CALLS_PER_MESSAGE);
        let outputs: Vec<&str> = sent[sent.len() - 1]
            .1
            .research_results
            .iter()
            .map(|result| result.output.as_str())
            .collect();
        assert_eq!(
            outputs,
            vec![
                "Findings for a",
                MALFORMED_CALL,
                "Findings for b",
                "Findings for c",
                LIMIT_REACHED
            ]
        );
        assert_eq!(done.research.unwrap().calls, 3);
    }

    #[tokio::test]
    async fn a_model_that_keeps_calling_fails_the_turn() {
        let replies = (0..Limits::MESSAGE.main_requests)
            .map(|round| calling(round, &[Some("again")]))
            .collect();
        let (_, dispatch) = scripted(replies);
        let error = complete_turn(
            &astra(),
            request(),
            Some(&sol()),
            Limits::MESSAGE,
            dispatch,
            yes,
        )
        .await
        .unwrap_err();
        assert!(
            error.message.contains("still calling research"),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn a_failed_research_call_is_answered_and_the_turn_goes_on() {
        let replies = Arc::new(Mutex::new(
            vec![calling(0, &[Some("rate")]), answer(1, "Couldn't check.")].into_iter(),
        ));
        let sent: Sent = Arc::default();
        let log = sent.clone();
        let dispatch = move |config: ModelConfig, request: ChatRequest| {
            let replies = replies.clone();
            log.lock()
                .unwrap()
                .push((config.model_name.clone(), request));
            async move {
                if config.model_name == "gpt-6.2-sol" {
                    return Err(TurnError::from("api error 402: out of credit".to_string()));
                }
                Ok(replies.lock().unwrap().next().unwrap())
            }
        };
        let done = complete_turn(
            &astra(),
            request(),
            Some(&sol()),
            Limits::MESSAGE,
            dispatch,
            yes,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(done.response.text, "Couldn't check.");
        assert_eq!(
            done.research,
            Some(ResearchSpend {
                calls: 1,
                failed: 1,
                usage: None,
                request_usages: Vec::new(),
            })
        );
        // The provider's error text stays out of the room model's request.
        let sent = sent.lock().unwrap();
        assert_eq!(
            sent[2].1.research_results[0].output,
            failed("the research model returned an error")
        );
    }

    #[test]
    fn a_failed_research_call_names_only_the_kind_of_failure() {
        let error = |context_window, usage_limit, temporary| TurnError {
            context_window,
            usage_limit,
            temporary,
            ..TurnError::from("provider text".to_string())
        };
        assert_eq!(
            failure_reason(&error(false, true, false)),
            "the research model's usage limit was reached"
        );
        assert_eq!(
            failure_reason(&error(true, false, false)),
            "the brief was too long for the research model"
        );
        assert_eq!(
            failure_reason(&error(false, false, true)),
            "the research model was unavailable or too slow"
        );
        assert_eq!(
            failure_reason(&error(false, false, false)),
            "the research model returned an error"
        );
    }

    #[tokio::test]
    async fn a_summary_never_researches() {
        let (sent, dispatch) = scripted(vec![calling(0, &[Some("x")]), answer(1, "Summary.")]);
        let done = complete_turn(&astra(), request(), None, Limits::summary(2), dispatch, yes)
            .await
            .unwrap()
            .unwrap();
        let sent = sent.lock().unwrap().clone();
        assert!(sent.iter().all(|(name, _)| name == "gpt-6.2-astra"));
        assert_eq!(sent[1].1.research_results[0].output, NOT_WHILE_SUMMARIZING);
        assert_eq!(done.response.text, "Summary.");
        assert!(done.research.is_none());

        let (_, dispatch) = scripted(vec![calling(0, &[Some("x")]), calling(1, &[Some("y")])]);
        let error = complete_turn(&astra(), request(), None, Limits::summary(2), dispatch, yes)
            .await
            .unwrap_err();
        assert!(error.message.contains("after 2 requests"), "{error:?}");
    }

    #[tokio::test]
    async fn every_request_of_a_summary_counts_against_its_limit() {
        let most = |sent: &Sent| {
            let sent = sent.lock().unwrap();
            let most = sent.iter().map(|(_, request)| request.max_requests);
            most.collect::<Vec<_>>()
        };
        let limits = Limits::summary(2);
        let (sent, dispatch) = scripted(vec![calling(0, &[Some("x")]), answer(1, "Notes.")]);
        complete_turn(&astra(), request(), None, limits, dispatch, yes)
            .await
            .unwrap();
        assert_eq!(most(&sent), [Some(2), Some(1)]);

        // A paused reply took both already, so its call isn't answered.
        let mut paused = calling(0, &[Some("x")]);
        paused.request_usages = vec![usage(10, 1, 0), usage(20, 1, 0)];
        let (sent, dispatch) = scripted(vec![paused]);
        let error = complete_turn(&astra(), request(), None, limits, dispatch, yes)
            .await
            .unwrap_err();
        assert_eq!(sent.lock().unwrap().len(), 1);
        assert_eq!(error.answered, [usage(10, 1, 0), usage(20, 1, 0)]);

        let (sent, dispatch) = scripted(vec![answer(0, "Hi.")]);
        complete_turn(&astra(), request(), None, Limits::MESSAGE, dispatch, yes)
            .await
            .unwrap();
        assert_eq!(most(&sent), [None], "an ordinary reply may pause as often");
    }

    #[tokio::test]
    async fn a_turn_no_longer_wanted_stops_before_researching() {
        let (sent, dispatch) = scripted(vec![calling(0, &[Some("x")])]);
        let done = complete_turn(
            &astra(),
            request(),
            Some(&sol()),
            Limits::MESSAGE,
            dispatch,
            || async { false },
        )
        .await
        .unwrap();
        assert!(done.is_none());
        assert_eq!(sent.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn a_turn_reset_during_research_sends_no_findings() {
        let (sent, dispatch) = scripted(vec![calling(0, &[Some("x")])]);
        // Wanted when the research starts, reset while it runs.
        let mut asks = 0;
        let done = complete_turn(
            &astra(),
            request(),
            Some(&sol()),
            Limits::MESSAGE,
            dispatch,
            move || {
                asks += 1;
                std::future::ready(asks == 1)
            },
        )
        .await
        .unwrap();
        assert!(done.is_none());
        let sent = sent.lock().unwrap();
        let models: Vec<&str> = sent.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(models, ["gpt-6.2-astra", "gpt-6.2-sol"]);
    }

    #[tokio::test]
    async fn texts_of_every_request_are_kept_and_unknown_usage_stays_unknown() {
        let mut first = calling(0, &[Some("x")]);
        first.text = "Let me check.".to_string();
        first.usage = None;
        let (_, dispatch) = scripted(vec![first, answer(1, "It's 7.")]);
        let done = complete_turn(
            &astra(),
            request(),
            Some(&sol()),
            Limits::MESSAGE,
            dispatch,
            yes,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(done.response.text, "Let me check.\n\nIt's 7.");
        assert_eq!(done.response.usage, None);
    }

    #[test]
    fn findings_list_cited_sources_and_flag_unsearched_answers() {
        let grounded = ChatResponse {
            text: "  The rate is fixed at 1.95583.  ".to_string(),
            turn_items: vec![json!({
                "type": "model_output",
                "content": [{
                    "type": "text",
                    "text": "The rate is fixed at 1.95583.",
                    "annotations": [
                        {"type": "url_citation", "url": "https://bnb.bg/rate", "title": "bnb.bg"},
                        {"type": "url_citation", "url": "https://bnb.bg/rate", "title": "bnb.bg"},
                        {"type": "url_citation", "url": "https://ecb.europa.eu/x", "title": ""}
                    ]
                }]
            })],
            usage: usage(10, 10, 1),
            ..ChatResponse::default()
        };
        let sources = cited_sources(&grounded, Some(WireFormat::Gemini));
        assert_eq!(
            findings(&grounded, &sources),
            "The rate is fixed at 1.95583.\n\nSources:\n- [bnb.bg](https://bnb.bg/rate)\n- [ecb.europa.eu](https://ecb.europa.eu/x)"
        );
        // The same annotations on a Responses message are read the same way.
        let responses = ChatResponse {
            turn_items: vec![json!({
                "type": "message",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "x",
                    "annotations": [{"type": "url_citation", "url": "https://bnb.bg/rate", "title": "bnb.bg"}]
                }]
            })],
            ..ChatResponse::default()
        };
        assert_eq!(
            cited_sources(&responses, Some(WireFormat::Responses)),
            sources[..1]
        );
        assert!(cited_sources(&responses, Some(WireFormat::Compat)).is_empty());

        let unsearched = ChatResponse {
            text: "From memory.".to_string(),
            usage: usage(10, 10, 0),
            ..ChatResponse::default()
        };
        assert_eq!(
            findings(&unsearched, &[]),
            format!("{NO_SEARCH_PREFIX}From memory.")
        );

        let long = ChatResponse {
            text: "é".repeat(MAX_FINDINGS_CHARS + 5),
            usage: None,
            ..ChatResponse::default()
        };
        let cut = findings(&long, &[]);
        assert!(cut.ends_with(&format!(
            "(Findings cut at {MAX_FINDINGS_CHARS} characters.)"
        )));
        assert_eq!(
            cut.chars().filter(|c| *c == 'é').count(),
            MAX_FINDINGS_CHARS
        );
    }

    fn source(title: &str, url: &str) -> CitedSource {
        CitedSource {
            title: title.to_string(),
            url: url.to_string(),
        }
    }

    #[test]
    fn a_reply_that_links_none_of_its_sources_gets_a_sources_line() {
        let sources = vec![
            source("BNB [rates]", "https://bnb.bg/rate?utm_source=openai"),
            source("", "https://en.wikipedia.org/wiki/Lev_(currency)"),
        ];
        assert_eq!(
            with_sources("It's 1.95583.".to_string(), &sources),
            "It's 1.95583.\n\nSources: [BNB (rates)](https://bnb.bg/rate?utm_source=openai) · \
             [en.wikipedia.org](https://en.wikipedia.org/wiki/Lev_%28currency%29)"
        );
        // A reply that links one of them, even without its tracking query,
        // is left as it is.
        let linked = "It's 1.95583 ([BNB](https://bnb.bg/rate)).".to_string();
        assert_eq!(with_sources(linked.clone(), &sources), linked);
        assert_eq!(with_sources("No sources.".to_string(), &[]), "No sources.");
        assert_eq!(with_sources(String::new(), &sources), "");
    }

    #[tokio::test]
    async fn the_delivered_reply_carries_the_sources_but_the_stored_turn_does_not() {
        let replies = Arc::new(Mutex::new(
            vec![calling(0, &[Some("rate")]), answer(1, "It's 1.95583.")].into_iter(),
        ));
        let dispatch = move |config: ModelConfig, _request: ChatRequest| {
            let replies = replies.clone();
            async move {
                if config.wire_format == WireFormat::Responses && config.model_name == "gpt-6.2-sol"
                {
                    return Ok(ChatResponse {
                        text: "Fixed at 1.95583.".to_string(),
                        turn_items: vec![json!({
                            "type": "message",
                            "content": [{
                                "type": "output_text",
                                "text": "Fixed at 1.95583.",
                                "annotations": [{"type": "url_citation", "url": "https://bnb.bg/rate", "title": "BNB"}]
                            }]
                        })],
                        usage: usage(10, 10, 1),
                        ..ChatResponse::default()
                    });
                }
                Ok(replies.lock().unwrap().next().unwrap())
            }
        };
        let sol = ResearchModel {
            key: "sol".to_string(),
            config: model("gpt-6.2-sol", WireFormat::Responses, ThinkingLevel::Medium),
        };
        let done = complete_turn(
            &astra(),
            request(),
            Some(&sol),
            Limits::MESSAGE,
            dispatch,
            yes,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            done.response.text,
            "It's 1.95583.\n\nSources: [BNB](https://bnb.bg/rate)"
        );
        assert_eq!(
            done.response.turn_items.last().unwrap(),
            &json!({"round": 1, "answer": "It's 1.95583."})
        );
    }

    /// A Claude reply that searched with Anthropic's own tool: its citations
    /// sit beside the text, not in it.
    fn claude_searched(text: &str) -> ChatResponse {
        ChatResponse {
            text: text.to_string(),
            turn_items: vec![
                json!({"role": "user", "content": [{"type": "text", "text": "Rate?"}]}),
                json!({"role": "assistant", "content": [
                    {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "EUR BGN"}},
                    {"type": "text", "text": text, "citations": [{
                        "type": "web_search_result_location",
                        "url": "https://bnb.bg/rate",
                        "title": "BNB",
                        "encrypted_index": "x",
                        "cited_text": "1.95583"
                    }]}
                ]}),
            ],
            usage: usage(100, 10, 1),
            ..ChatResponse::default()
        }
    }

    #[tokio::test]
    async fn a_reply_from_the_models_own_search_lists_what_claude_cited() {
        let fable = model(
            "claude-fable-5-2",
            WireFormat::Anthropic,
            ThinkingLevel::High,
        );
        let mut native = request();
        native.research = false;
        native.web_search = true;
        native.history = Vec::new();

        let reply = claude_searched("It's 1.95583.");
        let (_, dispatch) = scripted(vec![reply.clone()]);
        let done = complete_turn(&fable, native.clone(), None, Limits::MESSAGE, dispatch, yes)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            done.response.text,
            "It's 1.95583.\n\nSources: [BNB](https://bnb.bg/rate)"
        );
        assert_eq!(done.response.turn_items, reply.turn_items, "stored as sent");

        // A summary stays the model's own text.
        let (_, dispatch) = scripted(vec![claude_searched("Summary.")]);
        let done = complete_turn(&fable, native, None, Limits::summary(2), dispatch, yes)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(done.response.text, "Summary.");
    }

    #[tokio::test]
    async fn a_grounded_gemini_reply_gets_no_sources_line() {
        let neon = model("gemini-4-neon", WireFormat::Gemini, ThinkingLevel::Medium);
        let grounded = ChatResponse {
            text: "It's 1.95583.".to_string(),
            turn_items: vec![json!({
                "type": "model_output",
                "content": [{
                    "type": "text",
                    "text": "It's 1.95583.",
                    "annotations": [{"type": "url_citation", "url": "https://bnb.bg/rate", "title": "bnb.bg"}]
                }]
            })],
            usage: usage(100, 10, 1),
            ..ChatResponse::default()
        };
        let mut native = request();
        native.research = false;
        native.web_search = true;
        native.history = Vec::new();
        let (_, dispatch) = scripted(vec![grounded]);
        let done = complete_turn(&neon, native, None, Limits::MESSAGE, dispatch, yes)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(done.response.text, "It's 1.95583.");
    }

    #[test]
    fn research_text_has_no_double_spaces() {
        for text in [
            RESEARCH_SYSTEM,
            LIMIT_REACHED,
            NOT_WHILE_SUMMARIZING,
            &failed("x"),
        ] {
            assert!(!text.contains("  "), "{text}");
        }
    }

    #[tokio::test]
    async fn research_turn_prices_each_request_before_summing_tier_costs() {
        let mut openai = crate::wizard::model_config_from_preset(
            crate::wizard::preset_by_key("openai").unwrap(),
        );
        openai.researcher = Some("sol".to_string());
        let mut researcher = sol();
        researcher.config.price = Some(tellm_config::ModelPrice {
            input: 2.0,
            cached_input: Some(0.10),
            cache_write: Some(2.5),
            output: 10.0,
            web_search: Some(10.0),
            long_context: Some(tellm_config::LongContextPrice {
                above_input_tokens: 200_000,
                input_multiplier: 2.0,
                output_multiplier: 1.5,
            }),
        });

        // 1. 140,000 then 141,000 ordinary input + 1,000 output each.
        // Summed input is 281,000 (> 272k), yet neither request crossed 272k.
        // Expected main-model estimate: 1.160 + 1.168 = $2.328 (not $4.616).
        let (_, dispatch) = scripted(vec![
            ChatResponse {
                text: String::new(),
                turn_items: vec![json!({"round": 0, "calls": 1})],
                usage: usage(140_000, 1_000, 0),
                research_calls: calls(&[Some("check fact")]),
                ..ChatResponse::default()
            },
            ChatResponse {
                text: "Done.".to_string(),
                turn_items: vec![json!({"round": 1, "answer": "Done."})],
                usage: usage(141_000, 1_000, 0),
                ..ChatResponse::default()
            },
        ]);
        let done = complete_turn(
            &openai,
            request(),
            Some(&researcher),
            Limits::MESSAGE,
            dispatch,
            yes,
        )
        .await
        .unwrap()
        .unwrap();
        let total_usage = done.response.usage.expect("main usage");
        assert_eq!(total_usage.input_tokens, 281_000);
        assert_eq!(total_usage.output_tokens, 2_000);
        assert_eq!(total_usage.context_size(), 142_000);
        assert_eq!(done.response.turn_items.len(), 2);

        let main_cost = crate::cost::ReplyCost::for_response(&done.response, &openai);
        let (usd, source) = main_cost.cost.expect("estimated main cost");
        assert_eq!(source, crate::cost::CostSource::Estimated);
        assert!(
            (usd - 2.328).abs() < 1e-9,
            "140k then 141k must price each request under standard tier ($2.328), got ${usd}"
        );

        // Verify reply footer and /cost with researcher kept separate (sol: 50 in + 30 out + 2 searches = $0.0204).
        let research_cost = crate::cost::ResearchCost::for_spend(
            done.research.as_ref().unwrap(),
            &researcher.config,
        );
        let full_reply = main_cost.with_research(research_cost);
        let mut chat = crate::cost::ChatCost::default();
        let footer = chat
            .record_reply(
                &full_reply,
                &openai,
                true,
                Some(crate::cost::ChatSize::exact(total_usage.context_size())),
            )
            .expect("footer");
        // 2.328 + 0.0204 = $2.3484 -> $2.35; research = $0.0204 -> $0.020.
        assert_eq!(
            footer,
            "Cost ≈ $2.35 (2 searches, research ≈ $0.020) · this chat ≈ $2.35 · 142k of 150k tokens"
        );
        let cost_summary = crate::cost::summary(
            &chat,
            true,
            crate::cost::PricedModel::new("openai", Some(&openai)),
            Some(crate::cost::PricedModel::new(
                "sol",
                Some(&researcher.config),
            )),
            Some(crate::cost::ChatSize::exact(total_usage.context_size())),
        );
        assert!(
            cost_summary.contains("This chat: ≈ $2.35 over 1 reply"),
            "{cost_summary}"
        );
        assert!(
            cost_summary.contains("Tokens: 281k in · 2k out"),
            "{cost_summary}"
        );
        assert!(
            cost_summary.contains("Chat size: 142k of 150k tokens"),
            "{cost_summary}"
        );
        assert!(
            cost_summary
                .contains("Research by sol: 1 call · 2 searches · 50 in · 30 out · ≈ $0.020"),
            "{cost_summary}"
        );

        // 2. 140,000 then 300,000 ordinary input + 1,000 output each.
        // Request 1 uses standard tier ($1.160), request 2 uses long-context ($4.860) -> $6.020
        // (catches applying the last request's tier to the whole turn, which would give $7.160).
        let (_, dispatch) = scripted(vec![
            ChatResponse {
                text: String::new(),
                turn_items: vec![json!({"round": 0, "calls": 1})],
                usage: usage(140_000, 1_000, 0),
                research_calls: calls(&[Some("check large fact")]),
                ..ChatResponse::default()
            },
            ChatResponse {
                text: "Done.".to_string(),
                turn_items: vec![json!({"round": 1, "answer": "Done."})],
                usage: usage(300_000, 1_000, 0),
                ..ChatResponse::default()
            },
        ]);
        let done = complete_turn(
            &openai,
            request(),
            Some(&researcher),
            Limits::MESSAGE,
            dispatch,
            yes,
        )
        .await
        .unwrap()
        .unwrap();
        let reply_cost = crate::cost::ReplyCost::for_response(&done.response, &openai);
        let (usd, _) = reply_cost.cost.expect("estimated cost");
        assert!(
            (usd - 6.020).abs() < 1e-9,
            "140k then 300k must sum $1.160 + $4.860 = $6.020, got ${usd}"
        );
        assert_eq!(done.response.usage.unwrap().context_size(), 301_000);

        // 3. 272,000 alone ($2.216) and 272,001 alone ($4.412016).
        for (input_tokens, expected_usd) in [(272_000_u64, 2.216_f64), (272_001, 4.412_016)] {
            let (_, dispatch) = scripted(vec![ChatResponse {
                text: "Single.".to_string(),
                turn_items: vec![json!({"round": 0})],
                usage: usage(input_tokens, 1_000, 0),
                ..ChatResponse::default()
            }]);
            let done = complete_turn(
                &openai,
                request(),
                Some(&researcher),
                Limits::MESSAGE,
                dispatch,
                yes,
            )
            .await
            .unwrap()
            .unwrap();
            let (usd, _) = crate::cost::ReplyCost::for_response(&done.response, &openai)
                .cost
                .expect("estimated cost");
            assert!(
                (usd - expected_usd).abs() < 1e-9,
                "single request {input_tokens} expected ${expected_usd}, got ${usd}"
            );
        }

        // 4. Multiple successful calls to a priced research model with its own long-context tier:
        //    (a) two 150k-input calls (summed 300k > 200k threshold) each priced at standard tier:
        //        2 * (0.150 * 2.0 + 0.0005 * 10.0 + 0.01) = 2 * 0.315 = $0.630 (not $1.235).
        //    (b) one 150k-input call ($0.315) + one 250k-input call (long-context: 0.250*4 + 0.0005*15 + 0.01 = $1.0175)
        //        = $1.3325.
        for (sol_usages, expected_research_usd, expected_footer_research) in [
            (
                vec![(150_000_u64, 500_u64, 1_u64), (150_000, 500, 1)],
                0.630_f64,
                "$0.630",
            ),
            (vec![(150_000, 500, 1), (250_000, 500, 1)], 1.3325, "$1.33"),
        ] {
            let main_replies = Arc::new(Mutex::new(
                vec![
                    ChatResponse {
                        text: String::new(),
                        turn_items: vec![json!({"round": 0})],
                        usage: usage(10_000, 100, 0),
                        research_calls: calls(&[Some("first brief"), Some("second brief")]),
                        ..ChatResponse::default()
                    },
                    ChatResponse {
                        text: "Combined.".to_string(),
                        turn_items: vec![json!({"round": 1})],
                        usage: usage(12_000, 100, 0),
                        ..ChatResponse::default()
                    },
                ]
                .into_iter(),
            ));
            let research_replies = Arc::new(Mutex::new(sol_usages.into_iter()));
            let dispatch = move |config: ModelConfig, _req: ChatRequest| {
                let main_replies = Arc::clone(&main_replies);
                let research_replies = Arc::clone(&research_replies);
                Box::pin(async move {
                    if config.model_name == "gpt-6.2-sol" {
                        let (inp, out, searches) = research_replies.lock().unwrap().next().unwrap();
                        return Ok(ChatResponse {
                            text: "Found.".to_string(),
                            usage: usage(inp, out, searches),
                            ..ChatResponse::default()
                        });
                    }
                    Ok(main_replies.lock().unwrap().next().unwrap())
                }) as Reply
            };
            let done = complete_turn(
                &openai,
                request(),
                Some(&researcher),
                Limits::MESSAGE,
                dispatch,
                yes,
            )
            .await
            .unwrap()
            .unwrap();
            let spend = done.research.expect("research spend");
            assert_eq!(spend.calls, 2);
            assert_eq!(spend.failed, 0);
            assert_eq!(spend.request_usages.len(), 2);

            let research_cost = crate::cost::ResearchCost::for_spend(&spend, &researcher.config);
            let (usd, source) = research_cost.cost.expect("estimated research cost");
            assert_eq!(source, crate::cost::CostSource::Estimated);
            assert!(
                (usd - expected_research_usd).abs() < 1e-9,
                "expected research ${expected_research_usd}, got ${usd}"
            );

            let full = crate::cost::ReplyCost::for_response(&done.response, &openai)
                .with_research(research_cost);
            let mut chat = crate::cost::ChatCost::default();
            let footer = chat
                .record_reply(&full, &openai, true, None)
                .expect("footer");
            assert!(
                footer.contains(&format!("research ≈ {expected_footer_research}")),
                "footer={footer}"
            );
            let cost_summary = crate::cost::summary(
                &chat,
                true,
                crate::cost::PricedModel::new("openai", Some(&openai)),
                Some(crate::cost::PricedModel::new(
                    "sol",
                    Some(&researcher.config),
                )),
                None,
            );
            assert!(
                cost_summary.contains(&format!("≈ {expected_footer_research}")),
                "summary={cost_summary}"
            );

            // A ChatGPT plan researcher still adds $0 API charge even across multiple calls.
            let mut plan_researcher = researcher.config.clone();
            plan_researcher.auth = tellm_config::ModelAuth::ChatGpt;
            let plan_cost = crate::cost::ResearchCost::for_spend(&spend, &plan_researcher);
            assert_eq!(
                plan_cost.cost,
                Some((0.0, crate::cost::CostSource::Reported))
            );
        }

        // 5. Provider-reported costs across multi-request turns, cache+search pricing, and unknown usage.
        let mut unpriced = openai.clone();
        unpriced.price = None;
        let (_, dispatch) = scripted(vec![
            ChatResponse {
                text: String::new(),
                turn_items: vec![json!({"round": 0})],
                usage: Some(Usage {
                    input_tokens: 1_000,
                    output_tokens: 100,
                    reported_cost_usd: Some(0.10),
                    ..Usage::default()
                }),
                research_calls: calls(&[Some("check")]),
                ..ChatResponse::default()
            },
            ChatResponse {
                text: "Reported.".to_string(),
                turn_items: vec![json!({"round": 1})],
                usage: Some(Usage {
                    input_tokens: 2_000,
                    output_tokens: 200,
                    reported_cost_usd: Some(0.25),
                    ..Usage::default()
                }),
                ..ChatResponse::default()
            },
        ]);
        let done = complete_turn(
            &unpriced,
            request(),
            Some(&researcher),
            Limits::MESSAGE,
            dispatch,
            yes,
        )
        .await
        .unwrap()
        .unwrap();
        let reported_cost = crate::cost::ReplyCost::for_response(&done.response, &unpriced);
        assert_eq!(
            reported_cost.cost,
            Some((0.35, crate::cost::CostSource::Reported))
        );

        // Cache + search pricing across two requests where only request 2 crosses 272k total input.
        let (_, dispatch) = scripted(vec![
            ChatResponse {
                text: String::new(),
                turn_items: vec![json!({"round": 0})],
                usage: Some(Usage {
                    input_tokens: 100_000,
                    cached_input_tokens: 100_000,
                    cache_write_tokens: 20_000,
                    output_tokens: 500,
                    web_searches: 1,
                    ..Usage::default()
                }),
                research_calls: calls(&[Some("check")]),
                ..ChatResponse::default()
            },
            ChatResponse {
                text: "Cached.".to_string(),
                turn_items: vec![json!({"round": 1})],
                usage: Some(Usage {
                    input_tokens: 100_000,
                    cached_input_tokens: 200_000,
                    cache_write_tokens: 0,
                    output_tokens: 500,
                    web_searches: 2,
                    ..Usage::default()
                }),
                ..ChatResponse::default()
            },
        ]);
        let done = complete_turn(
            &openai,
            request(),
            Some(&researcher),
            Limits::MESSAGE,
            dispatch,
            yes,
        )
        .await
        .unwrap()
        .unwrap();
        // Req 1 (220k total in <= 272k): 0.1*8 + 0.1*0.4 + 0.02*10 + 0.0005*40 + 0.01 = 0.8 + 0.04 + 0.2 + 0.02 + 0.01 = 1.07
        // Req 2 (300k total in > 272k): (0.1*8 + 0.2*0.4)*2 + (0.0005*40)*1.5 + 0.02 = 1.76 + 0.03 + 0.02 = 1.81
        // Sum = 2.88.
        let (usd, _) = crate::cost::ReplyCost::for_response(&done.response, &openai)
            .cost
            .expect("cached + search cost");
        assert!((usd - 2.88).abs() < 1e-9, "expected $2.88, got ${usd}");

        // Unknown usage on one request makes the turn usage and cost unknown.
        let (_, dispatch) = scripted(vec![
            ChatResponse {
                text: String::new(),
                turn_items: vec![json!({"round": 0})],
                usage: usage(140_000, 1_000, 0),
                research_calls: calls(&[Some("check")]),
                ..ChatResponse::default()
            },
            ChatResponse {
                text: "No usage.".to_string(),
                turn_items: vec![json!({"round": 1})],
                usage: None,
                ..ChatResponse::default()
            },
        ]);
        let done = complete_turn(
            &openai,
            request(),
            Some(&researcher),
            Limits::MESSAGE,
            dispatch,
            yes,
        )
        .await
        .unwrap()
        .unwrap();
        assert!(done.response.usage.is_none());
        assert!(done.response.billable_usages().is_empty());
        assert_eq!(
            crate::cost::ReplyCost::for_response(&done.response, &openai).cost,
            None
        );
    }
}
