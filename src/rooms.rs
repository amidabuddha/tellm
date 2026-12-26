use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tellm_core::{ThinkingLevel, Usage, shared};

use tellm_config::{ConfigError, ModelAuth, WireFormat};

use crate::cost::{ChatCost, ChatSize};
use crate::summary;
use crate::window::{Window, text_tokens};

const ROOMS_FILE: &str = "rooms.toml";
/// The history size at which files must make up most of it, since text alone
/// would fill a model's context window by then. Where no token count tells how
/// large a chat is, tellm offers to summarize it at this size.
pub const LARGE_HISTORY_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ChatMode {
    #[default]
    Chat,
    Message,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoomSettings {
    #[serde(default)]
    pub model_key: Option<String>,
    #[serde(default)]
    pub mode: ChatMode,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingLevel>,
    #[serde(default)]
    pub web_search: bool,
    #[serde(default)]
    pub image_generation: bool,
    /// Whether each reply ends with its cost line. `None` follows the
    /// default (see [`RoomSettings::shows_cost`]), so the file only records
    /// rooms that chose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub show_cost: Option<bool>,
    /// Whether new conversations get the owner's memory. `None` follows the
    /// default: on in an owner's direct chat, off elsewhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<bool>,
}

impl Default for RoomSettings {
    fn default() -> Self {
        Self {
            model_key: None,
            mode: ChatMode::Chat,
            role: None,
            thinking: None,
            web_search: false,
            image_generation: false,
            show_cost: None,
            memory: None,
        }
    }
}

impl RoomSettings {
    /// Whether replies end with their cost line: the room's choice, or by
    /// default on, except in a shared group, where everyone would read what
    /// each answer costs the owner.
    pub fn shows_cost(&self, shared_group: bool) -> bool {
        self.show_cost.unwrap_or(!shared_group)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoomState {
    pub settings: RoomSettings,
    pub wire_format: Option<WireFormat>,
    pub history: Vec<Arc<Value>>,
    /// Running cost of the current conversation; in memory only, like the
    /// conversation itself.
    pub cost: ChatCost,
    /// The memory block the current conversation started with. It stays
    /// until the conversation ends, so the system prompt never changes under
    /// replayed provider state and prompt caching keeps working.
    pub memory: Option<String>,
    /// The notes that stand for everything before the stored turns
    /// (`/summary`). They stay until the conversation ends or is summarized
    /// again, so they keep the system prompt byte-stable the same way
    /// `memory` does.
    pub summary: Option<String>,
    /// Whether the next turn starts a conversation although turns before it
    /// are kept: those that a summary left word for word. It gets the memory
    /// of a new conversation.
    pub awaits_first_turn: bool,
    /// Whether the conversation is about as large as its model takes: the
    /// provider refused more, or had no room to finish a summary of it.
    pub at_limit: bool,
    /// The conversation's size in tokens as of its latest committed reply:
    /// everything that reply's request sent, plus what it wrote, as the
    /// provider reported it. `None` when the provider reported no usage, in
    /// message mode, and before the first reply.
    pub context_tokens: Option<u64>,
    /// Whether `context_tokens` is only a lower bound: a reply since the last
    /// measurement couldn't measure the conversation (see
    /// [`RoomState::record_context`]), which has grown since.
    pub context_at_least: bool,
    /// Whether tellm has offered to summarize the current conversation,
    /// which it does once, when the conversation reaches its budget.
    pub summary_offer: SummaryOffer,
    /// The first menu sent since the conversation last changed, by message
    /// id. The buttons from there on stand for the conversation as it still
    /// is; an older menu stays in the chat, where a button that clears the
    /// conversation is easily pressed by mistake.
    first_current_menu: Option<i64>,
    history_turns: VecDeque<HistoryTurn>,
    generation: u64,
    conversation: u64,
}

/// tellm's offer to summarize a conversation that reached its budget: a
/// message with buttons for `/summary`, `/new` and `/summary later`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SummaryOffer {
    /// Not made in this conversation yet.
    #[default]
    NotMade,
    /// Made with an inline keyboard on `(chat_id, message_id)`: only a press
    /// on that message works, until a choice, summary or reset closes it.
    Open { chat_id: i64, message_id: i64 },
    /// Answered, delivered only as text without buttons, or turned down
    /// with `/summary later`: not made again in this conversation.
    Closed,
}

impl SummaryOffer {
    /// Retire the keyboard under the room lock. Telegram can remove it
    /// afterwards, even if a different offer is already due.
    pub fn close(&mut self) -> Option<i64> {
        match std::mem::replace(self, Self::Closed) {
            Self::Open { message_id, .. } => Some(message_id),
            Self::NotMade | Self::Closed => None,
        }
    }
}

/// The user's message that a turn answers, so tellm can say which one it
/// means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Asked {
    pub message_id: i64,
    pub name: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct HistoryTurn {
    item_count: usize,
    approx_bytes: usize,
    /// The conversation's size in tokens after this turn: as its reply
    /// measured it or, for a turn that a summary kept, what is left of that.
    /// `None` when the reply couldn't measure it.
    size_after: Option<u64>,
    /// Whether a summary that has begun has yet to cover this turn. The turns
    /// after those stay word for word.
    to_summarize: bool,
    asked: Option<Asked>,
}

/// A conversation's size after each of its turns, oldest first (see
/// [`RoomState::sizes`]).
#[derive(Debug, PartialEq, Eq)]
struct Sizes {
    after: Vec<u64>,
    /// How many of these turns the latest measurement covers. The sizes after
    /// them are guesses from bytes. With none, all sizes are bytes, which only
    /// compare with each other.
    measured: usize,
}

impl Sizes {
    fn in_tokens(&self) -> bool {
        self.measured > 0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HistoryReset {
    None,
    WireFormatChanged {
        previous: Option<WireFormat>,
        new: WireFormat,
    },
}

pub struct TurnStart {
    pub reset: HistoryReset,
    pub rollback: Option<FailedTurnRollback>,
}

pub struct FailedTurnRollback {
    wire_format: Option<WireFormat>,
    history: Vec<Arc<Value>>,
    history_turns: VecDeque<HistoryTurn>,
}

impl RoomState {
    pub fn new(settings: RoomSettings) -> Self {
        Self {
            settings,
            wire_format: None,
            history: Vec::new(),
            cost: ChatCost::default(),
            memory: None,
            summary: None,
            awaits_first_turn: false,
            at_limit: false,
            context_tokens: None,
            context_at_least: false,
            summary_offer: SummaryOffer::NotMade,
            first_current_menu: None,
            history_turns: VecDeque::new(),
            generation: 0,
            conversation: 0,
        }
    }

    /// Whether clearing the chat would lose anything the model goes by.
    pub fn has_conversation(&self) -> bool {
        !self.history.is_empty() || self.summary.is_some()
    }

    /// Remembers that `message_id` is a menu for the conversation as it is.
    /// The first one stands for all after it, since later messages of a chat
    /// have higher ids (checked 2026-12-22 against core.telegram.org/tdlib,
    /// getChatHistory). An id of 0 says that Telegram has yet to send the
    /// message (core.telegram.org/bots/api#message, checked the same day).
    pub fn menu_sent(&mut self, message_id: i64) {
        if message_id > 0 {
            let first = self.first_current_menu.unwrap_or(message_id);
            self.first_current_menu = Some(first.min(message_id));
        }
    }

    /// Whether the conversation is still what it was when the menu was sent.
    /// Menus from before a restart are not known.
    pub fn is_current_menu(&self, message_id: i64) -> bool {
        self.first_current_menu
            .is_some_and(|first| message_id >= first)
    }

    /// Changes whenever pending provider work must no longer affect this room.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Changes when the user starts over, which drops the messages that wait
    /// for an answer. A summary carries the conversation on, so it doesn't
    /// count.
    pub fn conversation(&self) -> u64 {
        self.conversation
    }

    pub fn begin_turn(&mut self, wire_format: WireFormat) -> TurnStart {
        if self.wire_format != Some(wire_format) {
            let previous = self.wire_format;
            let rollback = FailedTurnRollback {
                wire_format: previous,
                history: std::mem::take(&mut self.history),
                history_turns: std::mem::take(&mut self.history_turns),
            };
            self.wire_format = Some(wire_format);
            self.generation = self.generation.wrapping_add(1);
            return TurnStart {
                reset: HistoryReset::WireFormatChanged {
                    previous,
                    new: wire_format,
                },
                rollback: Some(rollback),
            };
        }

        TurnStart {
            reset: HistoryReset::None,
            rollback: None,
        }
    }

    pub fn append_turn(&mut self, wire_format: WireFormat, turn_items: Vec<Value>) {
        self.first_current_menu = None;
        self.awaits_first_turn = false;
        for turn in &mut self.history_turns {
            turn.to_summarize = false;
        }
        if self.wire_format != Some(wire_format) {
            self.wire_format = Some(wire_format);
            self.invalidate_history();
        }

        match self.settings.mode {
            ChatMode::Chat => self.push_turn(turn_items),
            // Message mode stays stateless at request time, but keeps the
            // latest exchange so `/mode chat` can continue from it.
            ChatMode::Message => {
                self.clear_history_storage();
                self.push_turn(turn_items);
            }
        }
    }

    /// Starts a new conversation: the history, its running cost and size,
    /// the memory and summary it started with, and any offer to summarize
    /// it.
    pub fn reset_history(&mut self) {
        self.invalidate_history();
        self.conversation = self.conversation.wrapping_add(1);
        self.cost = ChatCost::default();
        self.memory = None;
        self.summary = None;
        self.awaits_first_turn = false;
        self.at_limit = false;
        self.context_tokens = None;
        self.context_at_least = false;
        self.summary_offer = SummaryOffer::NotMade;
        self.first_current_menu = None;
    }

    /// Records the conversation's size after a committed reply, from the
    /// usage the provider reported for it. A message-mode exchange keeps its
    /// size for a switch to chat, without a running budget. A reply that can't measure
    /// the conversation (see [`reply_measures_conversation`]) keeps the last
    /// measured size as a lower bound, until a later reply measures it again.
    pub fn record_context(&mut self, wire_format: WireFormat, usage: Option<&Usage>) {
        if usage.is_some_and(|usage| !reply_measures_conversation(wire_format, usage)) {
            self.context_at_least = self.context_tokens.is_some();
            return;
        }
        let size = usage.map(Usage::context_size);
        if let Some(turn) = self.history_turns.back_mut() {
            // Some servers report zeros instead of no usage.
            turn.size_after = size.filter(|size| *size > 0);
        }
        self.context_tokens = size.filter(|_| self.settings.mode == ChatMode::Chat);
        self.context_at_least = false;
    }

    /// Notes which message the latest turn answers.
    pub fn record_question(&mut self, asked: Asked) {
        if let Some(turn) = self.history_turns.back_mut() {
            turn.asked = Some(asked);
        }
    }

    #[cfg(test)]
    pub fn name_turn(&mut self, index: usize, asked: Asked) {
        self.history_turns[index].asked = Some(asked);
    }

    /// The conversation's size for display, when known.
    pub fn context_size(&self) -> Option<ChatSize> {
        self.context_tokens.map(|tokens| ChatSize {
            tokens,
            at_least: self.context_at_least,
        })
    }

    /// The stored turns' size in tokens up to the latest measurement, if any.
    pub fn measured_size(&self) -> Option<u64> {
        self.history_turns
            .iter()
            .rev()
            .find_map(|turn| turn.size_after)
    }

    /// Bytes in exchanges after the last usable measurement. A later
    /// measurement covers them, so they must then stop counting separately.
    pub fn unmeasured_bytes(&self) -> usize {
        self.history_turns
            .iter()
            .rev()
            .take_while(|turn| turn.size_after.is_none())
            .fold(0_usize, |total, turn| {
                total.saturating_add(turn.approx_bytes)
            })
    }

    /// Whether tellm should now offer to summarize the conversation into a
    /// new one, and why. Only a chat-mode conversation gets the offer, and only
    /// once.
    pub fn summary_offer_due(
        &self,
        auth: ModelAuth,
        summary_tokens: u64,
    ) -> Option<summary::Trigger> {
        if self.settings.mode != ChatMode::Chat
            || self.history.is_empty()
            || self.summary_offer != SummaryOffer::NotMade
        {
            return None;
        }
        self.budget_reached(self.context_tokens, auth, summary_tokens)
    }

    /// Whether a conversation of `tokens` has reached its budget: the model's
    /// `summary_tokens`, which keep API bills down and a chat within a small
    /// window. A ChatGPT plan has no such bill, and some servers report no
    /// tokens, or zeros. There, and where only a lower bound is known, the size
    /// of the history tells.
    fn budget_reached(
        &self,
        tokens: Option<u64>,
        auth: ModelAuth,
        summary_tokens: u64,
    ) -> Option<summary::Trigger> {
        let tokens = tokens.filter(|tokens| *tokens > 0 && auth != ModelAuth::ChatGpt);
        if tokens.is_some_and(|tokens| tokens >= summary_tokens) {
            return Some(summary::Trigger::TokenBudget(summary_tokens));
        }
        let unknown = tokens.is_none() || self.context_at_least;
        (unknown && self.holds_files()).then_some(summary::Trigger::HistoryBytes)
    }

    /// Whether the history is so large that it must hold files.
    pub fn holds_files(&self) -> bool {
        self.history_bytes() > LARGE_HISTORY_BYTES
    }

    pub fn turn_count(&self) -> usize {
        self.history_turns.len()
    }

    /// The items of the oldest `count` turns, as every request so far sent
    /// them.
    pub fn oldest_turns(&self, count: usize) -> Vec<Arc<Value>> {
        let items = self.history_turns.iter().take(count);
        let items = items.map(|turn| turn.item_count).sum();
        self.history[..items].to_vec()
    }

    /// Settles that a summary leaves the newest `kept` turns and covers those
    /// before them. One that stopped early keeps that choice until the
    /// conversation goes on (see [`Self::kept_by_summary`]), so that running it
    /// again leaves the same turns word for word.
    pub fn plan_summary(&mut self, kept: usize) {
        let older = self.turn_count() - kept;
        for turn in self.history_turns.iter_mut().take(older) {
            turn.to_summarize = true;
        }
    }

    /// How many of the oldest turns the summary has yet to cover.
    pub fn turns_to_summarize(&self) -> usize {
        let turns = self.history_turns.iter();
        turns.filter(|turn| turn.to_summarize).count()
    }

    /// How many of the newest turns a summary leaves word for word: those it
    /// has settled on, or as many as fit in a quarter of the conversation.
    pub fn kept_by_summary(&self) -> usize {
        let planned = self.turns_to_summarize();
        if planned > 0 {
            return self.turn_count() - planned;
        }
        let sizes = self.sizes().after;
        let total = sizes.last().copied().unwrap_or(0);
        sizes
            .iter()
            .rev()
            .skip(1)
            .take_while(|before| total - **before <= total / 4)
            .count()
    }

    /// How many of the oldest turns the next summary request takes in: as
    /// many of the planned ones as leave room for the notes in the model's
    /// `window`. A window that isn't known limits nothing until the
    /// conversation is at its model's limit. Then its last size takes the
    /// window's place, since the provider took that much.
    pub fn next_summary_part(&self, window: Option<Window>) -> usize {
        let sizes = self.sizes();
        let planned = &sizes.after[..self.turns_to_summarize()];
        let last = sizes.after.last().filter(|_| self.at_limit);
        let window = window
            .filter(|_| sizes.in_tokens())
            .or(last.map(|size| Window::shared(*size)));
        window.map_or(planned.len(), |window| {
            summary::turns_that_fit(planned, window)
        })
    }

    /// The turn that takes up more than half of the conversation, if one does,
    /// as the number of turns after it. The model took the whole conversation,
    /// so no other turn can be too large for a summary.
    pub fn largest_turn(&self) -> Option<usize> {
        let sizes = self.sizes().after;
        let whole = sizes.last().copied()?;
        let mut before = 0;
        let largest = sizes.iter().position(|size| {
            let turn = size - before;
            before = *size;
            turn > whole / 2
        });
        largest.map(|index| sizes.len() - 1 - index)
    }

    /// Whether the oldest turn, as measured, leaves a summary room for its
    /// notes in the model's `window`.
    pub fn oldest_fits(&self, window: Option<Window>) -> bool {
        let measured = self.history_turns.front().and_then(|turn| turn.size_after);
        match (window, measured) {
            (Some(window), Some(size)) => size <= window.input_at_most(),
            _ => true,
        }
    }

    /// The turn that no summary has room for in the model's `window`, as far as
    /// that can be told from the measured sizes.
    fn without_room(&self, window: Option<Window>) -> Option<usize> {
        let later = self.largest_turn()?;
        let index = self.turn_count() - 1 - later;
        let sizes = self.sizes();
        let before = index.checked_sub(1).map_or(0, |last| sizes.after[last]);
        let size = sizes.after[index] - before;
        let too_large = index < sizes.measured && size > window?.input_at_most();
        too_large.then_some(index)
    }

    /// The conversation as the next summary request covers it: from its oldest
    /// turn on, or without that one if a summary has no room for it, by its
    /// measured size or because the provider `refused` it alone. `None` if the
    /// summary can't go on: that turn isn't the `largest` one (see
    /// [`Self::largest_turn`]) or is all there is, or another turn has no room
    /// either, as when a local model is loaded with a smaller window than
    /// before.
    pub fn rest_to_summarize(
        &self,
        window: Option<Window>,
        refused: bool,
        largest: Option<usize>,
    ) -> Option<Self> {
        let mut rest = self.clone();
        if !refused && self.oldest_fits(window) {
            return Some(rest);
        }
        let all_there_is = self.turn_count() == 1 && self.summary.is_none();
        if all_there_is || largest != Some(self.turn_count() - 1) {
            return None;
        }
        rest.leave_out(1);
        // Even a turn kept verbatim must fit on its own. After a smaller
        // local window loads, a second oversized turn can be anywhere
        // in the retained quarter. Its size must include the prompt too.
        if let Some(window) = window {
            let prompt = rest.prompt_tokens();
            let mut before = prompt;
            for after in rest.history_turns.iter().filter_map(|turn| turn.size_after) {
                if prompt + after.saturating_sub(before) > window.input_at_most() {
                    return None;
                }
                before = after;
            }
        }
        Some(rest)
    }

    /// Whether a summary can make any room.
    pub fn can_be_summarized(&self, window: Option<Window>) -> bool {
        let mut planned = self.clone();
        planned.plan_summary(self.kept_by_summary());
        let rest = planned.rest_to_summarize(window, false, self.largest_turn());
        self.turn_count() > 0 && rest.is_some()
    }

    /// The message whose turn a summary would leave out.
    pub fn left_out_by_summary(&self, window: Option<Window>) -> Option<&Asked> {
        let index = self.without_room(window)?;
        let mut rest = self.clone();
        rest.plan_summary(self.kept_by_summary());
        if index >= rest.turns_to_summarize() {
            return None;
        }
        if index > 0 {
            rest.condense(index, String::new());
        }
        rest.rest_to_summarize(window, false, self.largest_turn())?;
        self.history_turns[index].asked.as_ref()
    }

    /// The message that the oldest turn answers.
    pub fn oldest_question(&self) -> Option<Asked> {
        self.history_turns.front()?.asked.clone()
    }

    /// Puts `notes` in the place of the oldest `turns` turns and of any
    /// earlier summary. The turns after them stay.
    pub fn condense(&mut self, turns: usize, notes: String) {
        self.summary = Some(notes);
        self.leave_out(turns);
    }

    /// Goes on without the oldest `turns` turns.
    pub fn leave_out(&mut self, turns: usize) {
        self.drop_oldest(turns);
        self.at_limit = false;
        self.context_tokens = None;
        self.context_at_least = false;
        self.first_current_menu = None;
        self.generation = self.generation.wrapping_add(1);
    }

    /// Starts a new conversation from what [`Self::condense`] left: the notes
    /// and the turns after them. Its cost and its memory start over. One that
    /// starts at its budget isn't offered another summary.
    pub fn start_from_summary(&mut self, auth: ModelAuth, summary_tokens: u64) {
        let sizes = self.sizes();
        let size = sizes.after.last().copied().filter(|_| sizes.in_tokens());
        let starts_over_budget = self.budget_reached(size, auth, summary_tokens).is_some();
        self.cost = ChatCost::default();
        self.memory = None;
        self.awaits_first_turn = true;
        self.summary_offer = if starts_over_budget {
            SummaryOffer::Closed
        } else {
            SummaryOffer::NotMade
        };
    }

    /// The conversation's size after each turn, in tokens. A turn whose reply
    /// couldn't measure it gets its share, by bytes, of what the next one
    /// measured; after the last measurement a byte counts as much as before
    /// it. No size is above a later one, since a provider may stop counting
    /// thinking that an earlier reply still included.
    fn sizes(&self) -> Sizes {
        let mut total = 0;
        let bytes = self.history_turns.iter().map(|turn| {
            total += turn.approx_bytes as u64;
            total
        });
        let bytes = bytes.collect::<Vec<_>>();
        let measured = self.history_turns.iter().map(|turn| turn.size_after);
        let mut measured = measured.collect::<Vec<_>>();
        let last_measured = measured.iter().rposition(Option::is_some);
        let mut later = u64::MAX;
        for size in measured.iter_mut().rev().flatten() {
            later = later.min(*size);
            *size = later;
        }

        let share = |amount: u64, part: u64, whole: u64| {
            (u128::from(amount) * u128::from(part) / u128::from(whole.max(1))) as u64
        };
        let mut last = (0, 0);
        let mut after = Vec::with_capacity(bytes.len());
        for (index, &reached) in bytes.iter().enumerate() {
            let (last_bytes, last_size) = last;
            let next = measured[index..].iter().position(Option::is_some);
            let next = next.map(|ahead| index + ahead);
            let size = match next.and_then(|next| Some((bytes[next], measured[next]?))) {
                Some((next_bytes, next_size)) => {
                    let grown = next_size - last_size;
                    last_size + share(grown, reached - last_bytes, next_bytes - last_bytes)
                }
                None if last_measured.is_some() => {
                    last_size + share(last_size, reached - last_bytes, last_bytes)
                }
                None => reached,
            };
            if measured[index].is_some() {
                last = (reached, size);
            }
            after.push(size);
        }
        Sizes {
            after,
            measured: last_measured.map_or(0, |last| last + 1),
        }
    }

    /// About how many tokens the system prompt takes.
    fn prompt_tokens(&self) -> u64 {
        [&self.settings.role, &self.memory, &self.summary]
            .into_iter()
            .flatten()
            .map(|text| text_tokens(text))
            .sum()
    }

    /// Drops the oldest `count` turns. The kept ones then follow a different
    /// history, and their sizes start from the system prompt. A size that was
    /// only a guess stays unknown.
    fn drop_oldest(&mut self, count: usize) {
        let sizes = self.sizes();
        let prompt = self.prompt_tokens();
        let dropped = count.checked_sub(1).map_or(0, |last| sizes.after[last]);
        let items = self.history_turns.drain(..count);
        let items: usize = items.map(|turn| turn.item_count).sum();
        self.history.drain(..items);
        let measured = sizes.after[..sizes.measured].iter().skip(count);
        for (turn, size) in self.history_turns.iter_mut().zip(measured) {
            let remaining = prompt + (size - dropped);
            turn.size_after = (remaining > 0).then_some(remaining);
        }
        self.history_prefix_changed();
    }

    /// Apply a `/websearch` change. The tool list precedes the whole
    /// conversation on the wire, so flipping it is a history edit for
    /// provider state that is bound to what came before it; the conversation
    /// itself is kept. Commands and model turns share the per-chat queue, so
    /// no request built from the old history is in flight here.
    pub fn set_web_search(&mut self, enabled: bool) {
        if self.settings.web_search == enabled {
            return;
        }
        self.settings.web_search = enabled;
        self.history_prefix_changed();
    }

    /// Commit a provider turn only if no reset or model transition happened
    /// while the request was in flight.
    pub fn append_turn_if_generation(
        &mut self,
        expected_generation: u64,
        wire_format: WireFormat,
        turn_items: Vec<Value>,
    ) -> bool {
        if self.generation != expected_generation {
            return false;
        }
        self.append_turn(wire_format, turn_items);
        true
    }

    /// Restore a speculative wire-format transition made by `begin_turn`
    /// without overwriting a newer reset or any settings changed while the
    /// provider call was in flight. Same-format failures have no rollback
    /// token and leave the room, including its generation, untouched.
    pub fn restore_failed_turn(
        &mut self,
        expected_generation: u64,
        rollback: Option<FailedTurnRollback>,
    ) -> bool {
        if self.generation != expected_generation {
            return false;
        }
        let Some(rollback) = rollback else {
            return true;
        };
        self.wire_format = rollback.wire_format;
        self.history = rollback.history;
        self.history_turns = rollback.history_turns;
        self.generation = self.generation.wrapping_add(1);
        true
    }

    fn invalidate_history(&mut self) {
        self.clear_history_storage();
        self.generation = self.generation.wrapping_add(1);
    }

    fn clear_history_storage(&mut self) {
        self.history.clear();
        self.history_turns.clear();
    }

    /// History is append-only: a conversation that grows too large is
    /// summarized into a new one instead of losing its beginning, which would
    /// change the prefix every provider caches.
    fn push_turn(&mut self, turn_items: Vec<Value>) {
        self.store_turn(shared(turn_items), HistoryTurn::default());
    }

    /// Stores a turn's items, with what `turn` says about them besides their
    /// count and bytes.
    fn store_turn(&mut self, turn_items: Vec<Arc<Value>>, turn: HistoryTurn) {
        let turn = HistoryTurn {
            item_count: turn_items.len(),
            approx_bytes: turn_items.iter().fold(0_usize, |total, value| {
                total.saturating_add(approx_json_bytes(value))
            }),
            ..turn
        };
        self.history.extend(turn_items);
        self.history_turns.push_back(turn);
    }

    /// tellm changed what precedes the kept turns: it dropped earlier ones or
    /// changed the tool list. Opaque items are interpreted only by the
    /// wire-format crate that produced them, so that crate decides what is
    /// still replayable. A turn it returns empty is dropped whole.
    fn history_prefix_changed(&mut self) {
        let Some(replayable) = replayable_after_prefix_change(self.wire_format) else {
            return;
        };

        let mut items = std::mem::take(&mut self.history).into_iter();
        for turn in std::mem::take(&mut self.history_turns) {
            let turn_items = replayable(items.by_ref().take(turn.item_count).collect());
            if !turn_items.is_empty() {
                self.store_turn(turn_items, turn);
            }
        }
    }

    pub fn history_bytes(&self) -> usize {
        self.history_turns.iter().fold(0_usize, |total, turn| {
            total.saturating_add(turn.approx_bytes)
        })
    }
}

/// Whether a reply's input plus output is the conversation's size. On the
/// Responses and Anthropic wire formats the provider runs its own web search
/// inside the request: after each search the model reads the conversation
/// again, and the reply's usage bills every pass. Its input then counts the
/// conversation several times over. A live run on 2026-12-12 showed it:
/// GPT-6.3 Astra reported 54.1k after a reply with six searches and 8.8k for
/// the next reply without any, and Claude Fable 5.2 115.4k then 77.8k,
/// though a history never shrinks. Neither provider documents how such a
/// reply's input is counted (checked 2026-12-12 against
/// developers.openai.com and platform.claude.com). Gemini's grounding
/// reports none of the retrieved results, and its sizes grew steadily in the
/// same run. A research turn's main model never searches itself, so its
/// size is measured as usual.
fn reply_measures_conversation(wire_format: WireFormat, usage: &Usage) -> bool {
    !usage.used_web() || !matches!(wire_format, WireFormat::Responses | WireFormat::Anthropic)
}

type Items = Vec<Arc<Value>>;

/// How a wire format's crate rewrites a kept turn once what precedes it
/// changed, or `None` when its turns replay unchanged. Anthropic removes
/// thinking blocks; the other formats keep their turns as they are.
fn replayable_after_prefix_change(wire_format: Option<WireFormat>) -> Option<fn(Items) -> Items> {
    match wire_format {
        Some(WireFormat::Anthropic) => Some(tellm_anthropic::without_thinking_blocks),
        Some(WireFormat::Responses | WireFormat::Compat | WireFormat::Gemini) | None => None,
    }
}

fn approx_json_bytes(value: &Value) -> usize {
    match value {
        Value::Null => 4,
        Value::Bool(value) => usize::from(*value) + 4,
        Value::Number(value) => value.to_string().len(),
        Value::String(value) => value.len().saturating_add(2),
        Value::Array(values) => values.iter().fold(2_usize, |total, value| {
            total.saturating_add(approx_json_bytes(value).saturating_add(1))
        }),
        Value::Object(values) => values.iter().fold(2_usize, |total, (key, value)| {
            total
                .saturating_add(key.len().saturating_add(3))
                .saturating_add(approx_json_bytes(value).saturating_add(1))
        }),
    }
}

#[derive(Debug, Clone, Default)]
pub struct RoomStates {
    rooms: BTreeMap<i64, RoomState>,
}

impl RoomStates {
    pub fn from_settings(settings: BTreeMap<i64, RoomSettings>) -> Self {
        Self {
            rooms: settings
                .into_iter()
                .map(|(chat_id, settings)| (chat_id, RoomState::new(settings)))
                .collect(),
        }
    }

    pub fn get_or_default(&mut self, chat_id: i64) -> &mut RoomState {
        self.rooms
            .entry(chat_id)
            .or_insert_with(|| RoomState::new(RoomSettings::default()))
    }

    pub fn get(&self, chat_id: i64) -> Option<&RoomState> {
        self.rooms.get(&chat_id)
    }

    pub fn get_mut(&mut self, chat_id: i64) -> Option<&mut RoomState> {
        self.rooms.get_mut(&chat_id)
    }

    pub fn settings(&self) -> BTreeMap<i64, RoomSettings> {
        self.rooms
            .iter()
            .map(|(chat_id, state)| (*chat_id, state.settings.clone()))
            .collect()
    }

    pub fn reset_all_history(&mut self) {
        for room in self.rooms.values_mut() {
            room.reset_history();
        }
    }

    pub fn remove(&mut self, chat_id: i64) -> Option<RoomState> {
        self.rooms.remove(&chat_id)
    }

    /// Moves the room under `from`, if any, to `to`, replacing what was
    /// there.
    pub fn rename(&mut self, from: i64, to: i64) {
        if let Some(room) = self.rooms.remove(&from) {
            self.rooms.insert(to, room);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct RoomsToml {
    #[serde(default)]
    rooms: BTreeMap<String, RoomSettings>,
}

pub fn rooms_path() -> Result<PathBuf, ConfigError> {
    Ok(config_dir()?.join(ROOMS_FILE))
}

fn config_dir() -> Result<PathBuf, ConfigError> {
    #[cfg(test)]
    if let Some(path) = test_config_dir_override() {
        return Ok(path);
    }

    tellm_config::config_dir()
}

#[cfg(test)]
fn test_config_dir_override() -> Option<PathBuf> {
    TEST_CONFIG_DIR_OVERRIDE
        .get_or_init(Default::default)
        .lock()
        .expect("test rooms config dir override lock poisoned")
        .clone()
}

#[cfg(test)]
fn set_test_config_dir_override(path: Option<PathBuf>) {
    *TEST_CONFIG_DIR_OVERRIDE
        .get_or_init(Default::default)
        .lock()
        .expect("test rooms config dir override lock poisoned") = path;
}

#[cfg(test)]
static TEST_CONFIG_DIR_OVERRIDE: std::sync::OnceLock<std::sync::Mutex<Option<PathBuf>>> =
    std::sync::OnceLock::new();

pub fn load_settings() -> Result<BTreeMap<i64, RoomSettings>, ConfigError> {
    let path = rooms_path()?;
    if !path.exists() {
        return Ok(BTreeMap::new());
    }

    let text = fs::read_to_string(path)?;
    let file: RoomsToml = toml::from_str(&text)?;
    let mut rooms = BTreeMap::new();
    let mut problems = Vec::new();
    for (chat_id, settings) in file.rooms {
        match chat_id.parse::<i64>() {
            Ok(id) => {
                rooms.insert(id, settings);
            }
            Err(_) => problems.push(format!("rooms.toml contains invalid chat_id \"{chat_id}\"")),
        }
    }

    if problems.is_empty() {
        Ok(rooms)
    } else {
        Err(ConfigError::Invalid(problems))
    }
}

pub fn save_settings(settings: &BTreeMap<i64, RoomSettings>) -> Result<(), ConfigError> {
    let path = rooms_path()?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let file = RoomsToml {
        rooms: settings
            .iter()
            .map(|(chat_id, settings)| (chat_id.to_string(), settings.clone()))
            .collect(),
    };
    tellm_config::write_atomic(&path, &toml::to_string_pretty(&file)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_settings_roundtrip_through_rooms_toml() {
        with_temp_config_dir(|dir| {
            let mut settings = BTreeMap::new();
            settings.insert(
                42,
                RoomSettings {
                    model_key: Some("claude".to_string()),
                    mode: ChatMode::Chat,
                    role: Some("Be precise.".to_string()),
                    thinking: Some(ThinkingLevel::High),
                    web_search: true,
                    image_generation: true,
                    show_cost: None,
                    memory: Some(true),
                },
            );
            settings.insert(
                -7,
                RoomSettings {
                    model_key: Some("ollama".to_string()),
                    mode: ChatMode::Message,
                    role: None,
                    thinking: Some(ThinkingLevel::Off),
                    web_search: false,
                    image_generation: false,
                    show_cost: Some(false),
                    memory: None,
                },
            );

            save_settings(&settings).unwrap();
            let loaded = load_settings().unwrap();

            assert_eq!(loaded, settings);
            let text = std::fs::read_to_string(dir.join("rooms.toml")).unwrap();
            assert!(text.contains("[rooms.42]"));
            assert!(text.contains("[rooms.-7]"));
            // Only the room that hides its cost line records the setting.
            assert_eq!(text.matches("show_cost").count(), 1, "{text}");
            assert!(text.contains("show_cost = false"), "{text}");
        });
    }

    #[test]
    fn missing_rooms_file_loads_empty_settings() {
        with_temp_config_dir(|_dir| {
            assert!(load_settings().unwrap().is_empty());
        });
    }

    #[test]
    fn invalid_room_chat_id_is_reported() {
        with_temp_config_dir(|dir| {
            std::fs::write(
                dir.join("rooms.toml"),
                "[rooms.not-a-chat]\nmodel_key = \"claude\"\n",
            )
            .unwrap();

            let error = load_settings().unwrap_err();

            assert!(
                matches!(error, ConfigError::Invalid(problems) if problems[0].contains("not-a-chat"))
            );
        });
    }

    #[test]
    fn chat_mode_keeps_opaque_history_for_same_wire_format() {
        let mut room = RoomState::new(RoomSettings::default());

        assert_eq!(
            room.begin_turn(WireFormat::Anthropic).reset,
            HistoryReset::WireFormatChanged {
                previous: None,
                new: WireFormat::Anthropic,
            }
        );
        room.append_turn(
            WireFormat::Anthropic,
            vec![serde_json::json!({ "role": "user", "content": "hi" })],
        );

        assert_eq!(
            room.begin_turn(WireFormat::Anthropic).reset,
            HistoryReset::None
        );
        assert_eq!(room.history.len(), 1);
    }

    #[test]
    fn wire_format_switch_resets_opaque_history() {
        let mut room = RoomState::new(RoomSettings::default());
        room.append_turn(
            WireFormat::Anthropic,
            vec![serde_json::json!({ "role": "assistant", "content": [] })],
        );

        let reset = room.begin_turn(WireFormat::Responses).reset;

        assert_eq!(
            reset,
            HistoryReset::WireFormatChanged {
                previous: Some(WireFormat::Anthropic),
                new: WireFormat::Responses,
            }
        );
        assert!(room.history.is_empty());
        assert_eq!(room.wire_format, Some(WireFormat::Responses));
    }

    #[test]
    fn message_mode_retains_latest_turn_without_chaining() {
        let mut room = RoomState::new(RoomSettings {
            mode: ChatMode::Message,
            ..RoomSettings::default()
        });

        assert!(matches!(
            room.begin_turn(WireFormat::Compat).reset,
            HistoryReset::WireFormatChanged { .. }
        ));
        room.append_turn(
            WireFormat::Compat,
            vec![serde_json::json!({ "role": "assistant", "content": "one-off" })],
        );

        assert_eq!(
            room.history,
            shared(vec![
                serde_json::json!({ "role": "assistant", "content": "one-off" })
            ])
        );
        assert_eq!(
            room.begin_turn(WireFormat::Compat).reset,
            HistoryReset::None
        );
        room.append_turn(
            WireFormat::Compat,
            vec![serde_json::json!({ "role": "assistant", "content": "latest" })],
        );
        assert_eq!(
            room.history,
            shared(vec![
                serde_json::json!({ "role": "assistant", "content": "latest" })
            ])
        );
    }

    #[test]
    fn history_is_append_only_however_much_it_holds() {
        let mut room = RoomState::new(RoomSettings::default());
        for turn in 0..100 {
            room.append_turn(
                WireFormat::Responses,
                vec![
                    serde_json::json!({ "turn": turn, "role": "user" }),
                    serde_json::json!({ "turn": turn, "role": "assistant" }),
                ],
            );
        }

        let file = "x".repeat(LARGE_HISTORY_BYTES);
        room.append_turn(
            WireFormat::Responses,
            vec![serde_json::json!({ "turn": 100, "content": file })],
        );

        assert!(room.holds_files());
        assert_eq!(room.history.len(), 201);
        assert_eq!(room.history[0]["turn"], 0);
        assert_eq!(room.history.last().unwrap()["turn"], 100);
    }

    #[test]
    fn anthropic_thinking_is_replayed_verbatim_until_a_summary_takes_earlier_turns() {
        let mut room = RoomState::new(RoomSettings::default());
        for turn in 0..41 {
            room.append_turn(WireFormat::Anthropic, anthropic_turn(turn));
        }
        assert_eq!(thinking_blocks(&room.history), 41);
        assert_eq!(room.history[2..4], shared(anthropic_turn(1))[..]);

        room.condense(1, "Notes.".to_string());

        // The kept turns now follow a different history than the one their
        // thinking was produced after, so none of it may be replayed.
        assert_eq!(room.history.len(), 80);
        assert_eq!(room.history[0]["content"][0]["text"], "question 1");
        assert_eq!(thinking_blocks(&room.history), 0);
        assert_eq!(
            room.history[1]["content"],
            serde_json::json!([{ "type": "text", "text": "answer 1" }])
        );
        assert_eq!(room.history_bytes(), items_bytes(&room.history));
    }

    /// A room whose turns each hold `bytes` of text and, where the provider
    /// said so, left the conversation at `size` tokens.
    fn room_with_turns(
        wire_format: WireFormat,
        turns: impl IntoIterator<Item = (usize, Option<u64>)>,
    ) -> RoomState {
        let mut room = RoomState::new(RoomSettings::default());
        for (turn, (bytes, size)) in turns.into_iter().enumerate() {
            let mut items = anthropic_turn(turn);
            with_text(&mut items, "x".repeat(bytes));
            room.append_turn(wire_format, items);
            let usage = size.map(|input_tokens| Usage {
                input_tokens,
                ..Usage::default()
            });
            room.record_context(wire_format, usage.as_ref());
        }
        room
    }

    #[test]
    fn dropping_a_turn_never_turns_a_decreasing_measurement_into_a_zero_size() {
        let mut room = room_with_turns(
            WireFormat::Compat,
            [(10, Some(990_000)), (10, Some(985_000))],
        );
        assert_eq!(room.prompt_tokens(), 0);
        room.leave_out(1);
        assert_eq!(room.history_turns[0].size_after, None);
        assert_eq!(room.measured_size(), None);
        assert!(room.sizes().after[0] > 0, "fall back to the retained bytes");
    }

    #[test]
    fn sizes_are_measured_or_shared_out_by_bytes() {
        let sizes = |turns: &[(usize, Option<u64>)]| {
            let mut room = room_with_turns(WireFormat::Compat, turns.iter().copied());
            // Round numbers instead of the turns' own JSON around the text.
            for (turn, (bytes, _)) in room.history_turns.iter_mut().zip(turns) {
                turn.approx_bytes = *bytes;
            }
            let sizes = room.sizes();
            (sizes.after, sizes.measured)
        };

        assert_eq!(
            sizes(&[(10, Some(100)), (900, Some(300))]),
            (vec![100, 300], 2)
        );
        // Two replies that measured nothing, between two that did.
        assert_eq!(
            sizes(&[(10, Some(100)), (20, None), (40, None), (20, Some(500))]),
            (vec![100, 200, 400, 500], 4)
        );
        assert_eq!(sizes(&[(30, None), (10, Some(400))]), (vec![300, 400], 2));
        assert_eq!(sizes(&[(50, Some(200)), (25, None)]), (vec![200, 300], 1));
        // The second reply's thinking no longer counted for the third.
        assert_eq!(
            sizes(&[(10, Some(100)), (10, Some(900)), (10, Some(250))]),
            (vec![100, 250, 250], 3)
        );
        // No usage at all, or zeros instead of it.
        assert_eq!(
            sizes(&[(10, None), (30, Some(0)), (5, None)]),
            (vec![10, 40, 45], 0)
        );
        assert_eq!(sizes(&[]), (vec![], 0));
    }

    #[test]
    fn a_summary_keeps_the_newest_turns_up_to_a_quarter() {
        let kept = |sizes: &[u64]| {
            let turns = sizes.iter().map(|size| (10, Some(*size)));
            room_with_turns(WireFormat::Compat, turns).kept_by_summary()
        };
        assert_eq!(kept(&[10, 20, 30, 40, 50, 60, 70, 80]), 2);
        assert_eq!(kept(&[10, 60, 80]), 1);
        assert_eq!(kept(&[10, 59, 80]), 0, "the newest is more than a quarter");
        assert_eq!(kept(&[80]), 0, "a single one is summarized");
        // By bytes when no reply reported usage.
        let unmeasured = room_with_turns(WireFormat::Compat, [(5_000, None); 8]);
        assert_eq!(unmeasured.kept_by_summary(), 2);
    }

    #[test]
    fn condensing_keeps_the_newer_turns_after_the_notes() {
        let turns = (1..=4).map(|turn| (10, Some(turn * 10_000)));
        let mut room = room_with_turns(WireFormat::Anthropic, turns);
        room.settings.role = Some("r".repeat(30));
        let generation = room.generation();
        let oldest = room.oldest_turns(3);
        assert_eq!(oldest[..], room.history[..6], "sent as every request did");
        assert_eq!(thinking_blocks(&oldest), 3);

        room.condense(3, "n".repeat(300));

        assert_eq!(room.summary.as_deref(), Some("n".repeat(300).as_str()));
        assert_eq!(room.turn_count(), 1);
        assert_eq!(room.history[0]["content"][0]["text"], "question 3");
        assert_eq!(
            thinking_blocks(&room.history),
            0,
            "it was written after a different history"
        );
        assert_ne!(room.generation(), generation);
        assert_eq!(
            room.context_tokens, None,
            "until the next reply measures it"
        );
        // The role, the notes and the fourth turn.
        assert_eq!(room.sizes().after, [11 + 101 + 10_000]);

        // The other formats replay their turns as they are.
        let turns = (1..=3).map(|turn| (10, Some(turn * 10_000)));
        let mut room = room_with_turns(WireFormat::Responses, turns);
        let last = room.history[4..].to_vec();
        room.condense(2, "Notes.".to_string());
        assert_eq!(room.history, last);
    }

    #[test]
    fn a_size_that_is_only_a_guess_is_left_to_the_provider() {
        // A large file in a reply that measured nothing, such as one with its
        // own web search. By its bytes it would be far over the window.
        let window = Some(Window::shared(1_000_000));
        let turns = [(1_000, Some(10_000)), (5_000_000, None)];
        let mut room = room_with_turns(WireFormat::Compat, turns);
        room.plan_summary(room.kept_by_summary());
        assert_eq!(room.turns_to_summarize(), 2);
        assert!(room.sizes().after[1] > 10_000_000);
        assert_eq!(room.next_summary_part(window), 1);

        room.condense(1, "Notes.".to_string());

        assert_eq!(room.sizes().measured, 0, "still not known");
        assert_eq!(room.next_summary_part(window), 1);
    }

    #[test]
    fn at_most_one_turn_can_be_too_large_for_a_summary() {
        let largest = |sizes: &[u64]| {
            let turns = sizes.iter().map(|size| (10, Some(*size)));
            room_with_turns(WireFormat::Compat, turns).largest_turn()
        };
        assert_eq!(largest(&[10, 20, 30, 40]), None);
        assert_eq!(largest(&[10, 60, 100]), None, "exactly half is not more");
        assert_eq!(largest(&[60, 80, 100]), Some(2));
        assert_eq!(largest(&[10, 80, 100]), Some(1));
        assert_eq!(largest(&[10, 20, 100]), Some(0));
        assert_eq!(largest(&[]), None);
    }

    #[test]
    fn only_a_measured_size_says_that_a_turn_has_no_room() {
        let window = Some(Window::shared(1_000_000));
        let fits =
            |size, window| room_with_turns(WireFormat::Compat, [(10, size)]).oldest_fits(window);
        assert!(fits(Some(984_000), window));
        assert!(!fits(Some(984_001), window));
        assert!(fits(Some(2_000_000), None));
        assert!(fits(None, window));
        assert!(RoomState::new(RoomSettings::default()).oldest_fits(window));
    }

    #[test]
    fn a_turn_too_large_for_any_summary_is_known_beforehand_when_measured() {
        let window = Some(Window::shared(1_000_000));
        let room = |sizes: &[Option<u64>]| {
            let turns = sizes.iter().map(|size| (10, *size));
            let mut room = room_with_turns(WireFormat::Compat, turns);
            for index in 0..sizes.len() {
                let asked = Asked {
                    message_id: index as i64 + 1,
                    name: String::new(),
                };
                room.name_turn(index, asked);
            }
            room
        };
        let left_out = |sizes: &[Option<u64>], window| {
            let room = room(sizes);
            let asked = room.left_out_by_summary(window);
            (
                asked.map(|asked| asked.message_id),
                room.can_be_summarized(window),
            )
        };
        let sizes = [Some(5_000), Some(990_000), Some(995_000)];
        assert_eq!(left_out(&sizes, window), (Some(2), true));
        assert_eq!(left_out(&sizes, None), (None, true));
        let smaller = [Some(5_000), Some(980_000), Some(995_000)];
        assert_eq!(left_out(&smaller, window), (None, true));
        let guessed = [Some(400_000), None];
        assert_eq!(left_out(&guessed, window), (None, true));
        assert_eq!(left_out(&[Some(990_000)], window), (None, false));
        assert_eq!(left_out(&[], window), (None, false));
        // A local model that was loaded with a smaller window than before.
        let ollama = Some(Window::cutting(4_096));
        let both = [Some(8_000), Some(13_500)];
        assert_eq!(left_out(&both, ollama), (None, false));
        let kept = [Some(16_000), Some(21_000)];
        assert_eq!(left_out(&kept, ollama), (None, false));
        let later = [Some(20_000), Some(21_000), Some(25_000)];
        assert_eq!(left_out(&later, ollama), (None, false));
        let one = [Some(8_000), Some(9_500)];
        assert_eq!(left_out(&one, ollama), (Some(1), true));
        let after_another = [Some(1_000), Some(9_000), Some(14_500)];
        assert_eq!(left_out(&after_another, ollama), (None, true));

        let mut summarized = room(&[Some(990_000)]);
        summarized.summary = Some("Notes.".to_string());
        assert!(summarized.can_be_summarized(window));
    }

    #[test]
    fn a_partial_summary_never_names_a_kept_exchange_as_left_out() {
        let mut room = room_with_turns(
            WireFormat::Compat,
            [(10, Some(16_000)), (10, Some(17_000)), (10, Some(22_000))],
        );
        room.name_turn(
            2,
            Asked {
                message_id: 3,
                name: "Kept".to_string(),
            },
        );
        room.plan_summary(room.kept_by_summary());
        room.condense(1, "Notes.".to_string());
        let smaller = Some(Window::cutting(4_096));
        assert_eq!(room.turns_to_summarize(), 1);
        assert_eq!(room.without_room(smaller), Some(1));
        assert!(room.left_out_by_summary(smaller).is_none());
    }

    #[test]
    fn a_summary_that_stopped_early_keeps_the_same_turns_until_the_chat_goes_on() {
        for wire_format in [WireFormat::Compat, WireFormat::Anthropic] {
            let turns = (1..=5).map(|turn| (10, Some(turn * 10_000)));
            let mut room = room_with_turns(wire_format, turns);
            room.plan_summary(room.kept_by_summary());
            assert_eq!(room.kept_by_summary(), 1);

            room.condense(2, "Notes.".to_string());

            // On its own, the newest of the three would be over a quarter.
            room.plan_summary(room.kept_by_summary());
            assert_eq!((room.turns_to_summarize(), room.kept_by_summary()), (2, 1));
            room.set_web_search(true);
            assert_eq!(room.turns_to_summarize(), 2, "the turns are the same");

            room.append_turn(wire_format, anthropic_turn(6));
            let usage = Usage {
                input_tokens: 60_000,
                ..Usage::default()
            };
            room.record_context(wire_format, Some(&usage));
            assert_eq!(room.turns_to_summarize(), 0);
            room.plan_summary(room.kept_by_summary());
            assert_eq!(room.kept_by_summary(), 0, "a new plan for a new size");
            room.condense(4, "All.".to_string());
            assert_eq!(room.turns_to_summarize(), 0);
        }
    }

    #[test]
    fn at_its_limit_a_conversation_is_summarized_in_parts() {
        let turns = [300_000, 600_000, 1_000_000].map(|size| (10, Some(size)));
        let mut room = room_with_turns(WireFormat::Compat, turns);
        assert_eq!(room.kept_by_summary(), 0);
        room.plan_summary(room.kept_by_summary());
        assert_eq!(room.next_summary_part(None), 3);
        room.at_limit = true;
        assert_eq!(room.next_summary_part(None), 2, "room for the notes");
        room.condense(2, "Notes.".to_string());
        assert!(!room.at_limit);
        assert_eq!(room.turns_to_summarize(), 1);
        assert_eq!(room.next_summary_part(None), 1);
    }

    #[test]
    fn the_context_size_is_the_last_replys_input_and_output() {
        let mut room = RoomState::new(RoomSettings::default());
        let usage = Usage {
            input_tokens: 1_000,
            cached_input_tokens: 120_000,
            cache_write_tokens: 4_000,
            output_tokens: 2_500,
            reasoning_tokens: 2_000,
            ..Usage::default()
        };

        room.record_context(WireFormat::Anthropic, Some(&usage));
        assert_eq!(room.context_tokens, Some(127_500));

        room.record_context(WireFormat::Anthropic, None);
        assert_eq!(
            room.context_tokens, None,
            "unknown usage means unknown size"
        );

        room.record_context(WireFormat::Anthropic, Some(&usage));
        room.reset_history();
        assert_eq!(room.context_tokens, None);

        room.settings.mode = ChatMode::Message;
        room.record_context(WireFormat::Anthropic, Some(&usage));
        assert_eq!(room.context_tokens, None);
    }

    #[test]
    fn a_reply_that_searched_natively_keeps_the_last_size_as_a_lower_bound() {
        let plain = |tokens: u64| Usage {
            input_tokens: tokens,
            ..Usage::default()
        };
        let searched = |tokens: u64| Usage {
            input_tokens: tokens,
            web_searches: 6,
            ..Usage::default()
        };
        let size = |tokens: u64, at_least: bool| Some(ChatSize { tokens, at_least });

        for wire_format in [WireFormat::Responses, WireFormat::Anthropic] {
            let mut room = RoomState::new(RoomSettings::default());
            room.record_context(wire_format, Some(&searched(54_100)));
            assert_eq!(room.context_size(), None, "nothing measured yet");

            room.record_context(wire_format, Some(&plain(6_000)));
            let opened_page = Usage {
                input_tokens: 300_000,
                other_web_actions: 1,
                ..Usage::default()
            };
            room.record_context(wire_format, Some(&opened_page));
            assert_eq!(room.context_size(), size(6_000, true));
            room.record_context(wire_format, Some(&searched(54_100)));
            assert_eq!(room.context_size(), size(6_000, true), "{wire_format:?}");
            room.record_context(wire_format, Some(&searched(90_000)));
            assert_eq!(room.context_size(), size(6_000, true));

            room.record_context(wire_format, Some(&plain(8_800)));
            assert_eq!(room.context_size(), size(8_800, false), "measured again");

            room.record_context(wire_format, Some(&searched(54_100)));
            room.reset_history();
            assert_eq!(room.context_size(), None);
        }

        // Gemini grounding bills no retrieved results, so its replies measure.
        let mut room = RoomState::new(RoomSettings::default());
        room.record_context(WireFormat::Gemini, Some(&searched(9_300)));
        assert_eq!(room.context_size(), size(9_300, false));
    }

    #[test]
    fn a_lower_bound_still_brings_the_offer_once_it_reaches_the_budget() {
        let mut room = RoomState::new(RoomSettings::default());
        room.begin_turn(WireFormat::Anthropic);
        room.append_turn(WireFormat::Anthropic, vec![serde_json::json!({"turn": 1})]);
        let searched = Usage {
            input_tokens: 400_000,
            web_searches: 2,
            ..Usage::default()
        };
        room.record_context(WireFormat::Anthropic, Some(&searched));
        assert_eq!(
            room.summary_offer_due(ModelAuth::ApiKey, summary::CONTEXT_SUMMARY_TOKENS),
            None,
            "an inflated search reply doesn't trigger it"
        );

        let at_budget = Usage {
            input_tokens: summary::CONTEXT_SUMMARY_TOKENS,
            ..Usage::default()
        };
        room.record_context(WireFormat::Anthropic, Some(&at_budget));
        room.record_context(WireFormat::Anthropic, Some(&searched));
        assert_eq!(
            room.summary_offer_due(ModelAuth::ApiKey, summary::CONTEXT_SUMMARY_TOKENS),
            Some(summary::Trigger::TokenBudget(
                summary::CONTEXT_SUMMARY_TOKENS
            ))
        );
        assert_eq!(
            room.summary_offer_due(ModelAuth::ApiKey, 200_000),
            None,
            "a lower bound below a higher per-model threshold does not trigger it"
        );
        assert_eq!(
            room.summary_offer_due(ModelAuth::ApiKey, 24_000),
            Some(summary::Trigger::TokenBudget(24_000)),
            "a lower bound at or above a lower per-model threshold triggers it"
        );
    }

    #[test]
    fn a_chat_gets_the_offer_once_at_its_budget() {
        let default = summary::CONTEXT_SUMMARY_TOKENS;
        let mut room = RoomState::new(RoomSettings::default());
        room.context_tokens = Some(default);
        assert_eq!(
            room.summary_offer_due(ModelAuth::ApiKey, default),
            None,
            "nothing to summarize yet"
        );

        room.append_turn(WireFormat::Responses, vec![serde_json::json!({"turn": 1})]);
        room.context_tokens = Some(default - 1);
        assert_eq!(room.summary_offer_due(ModelAuth::ApiKey, default), None);
        room.context_tokens = None;
        assert_eq!(room.summary_offer_due(ModelAuth::ApiKey, default), None);
        room.context_tokens = Some(24_000);
        assert_eq!(
            room.summary_offer_due(ModelAuth::ApiKey, 24_000),
            Some(summary::Trigger::TokenBudget(24_000))
        );
        assert_eq!(
            room.summary_offer_due(ModelAuth::ChatGpt, 24_000),
            None,
            "ChatGPT plan stays exempt even with a low token threshold"
        );
        room.context_tokens = Some(default);
        assert_eq!(
            room.summary_offer_due(ModelAuth::ApiKey, default),
            Some(summary::Trigger::TokenBudget(default))
        );

        assert_eq!(room.summary_offer_due(ModelAuth::ChatGpt, default), None);
        room.append_turn(
            WireFormat::Responses,
            vec![serde_json::json!({ "content": "x".repeat(LARGE_HISTORY_BYTES) })],
        );
        assert_eq!(
            room.summary_offer_due(ModelAuth::ChatGpt, default),
            Some(summary::Trigger::HistoryBytes)
        );
        assert_eq!(
            room.summary_offer_due(ModelAuth::ApiKey, default),
            Some(summary::Trigger::TokenBudget(default))
        );
        room.context_tokens = Some(default - 1);
        assert_eq!(
            room.summary_offer_due(ModelAuth::ApiKey, default),
            None,
            "the tokens tell how large the chat is, whatever its bytes"
        );
        room.context_at_least = true;
        assert_eq!(
            room.summary_offer_due(ModelAuth::ApiKey, default),
            Some(summary::Trigger::HistoryBytes),
            "a lower bound doesn't tell"
        );
        room.context_at_least = false;
        for none in [None, Some(0)] {
            room.context_tokens = none;
            assert_eq!(
                room.summary_offer_due(ModelAuth::ApiKey, default),
                Some(summary::Trigger::HistoryBytes)
            );
        }

        room.summary_offer = SummaryOffer::Open {
            chat_id: 42,
            message_id: 30,
        };
        assert_eq!(
            room.summary_offer_due(ModelAuth::ApiKey, default),
            None,
            "only once"
        );
        room.summary_offer = SummaryOffer::Closed;
        assert_eq!(room.summary_offer_due(ModelAuth::ApiKey, default), None);
        room.reset_history();
        assert_eq!(room.summary_offer, SummaryOffer::NotMade);
        room.append_turn(
            WireFormat::Responses,
            vec![serde_json::json!({ "content": "x".repeat(LARGE_HISTORY_BYTES) })],
        );
        assert_eq!(
            room.summary_offer_due(ModelAuth::ApiKey, default),
            Some(summary::Trigger::HistoryBytes),
            "a new conversation gets its own offer"
        );

        room.settings.mode = ChatMode::Message;
        assert_eq!(
            room.summary_offer_due(ModelAuth::ApiKey, default),
            None,
            "message mode is never summarized"
        );
    }

    #[test]
    fn web_search_toggle_drops_anthropic_thinking_and_keeps_the_conversation() {
        let mut room = RoomState::new(RoomSettings::default());
        room.append_turn(WireFormat::Anthropic, anthropic_turn(0));
        room.append_turn(WireFormat::Anthropic, anthropic_turn(1));
        let generation = room.generation();
        let bytes_with_thinking = room.history_bytes();

        room.set_web_search(true);

        assert!(room.settings.web_search);
        assert_eq!(room.history.len(), 4);
        assert_eq!(thinking_blocks(&room.history), 0);
        assert_eq!(room.history[0]["content"][0]["text"], "question 0");
        assert_eq!(room.history[3]["content"][0]["text"], "answer 1");
        assert!(room.history_bytes() < bytes_with_thinking);
        assert_eq!(room.generation(), generation);
    }

    #[test]
    fn unchanged_web_search_setting_keeps_anthropic_history_verbatim() {
        let mut room = RoomState::new(RoomSettings::default());
        room.append_turn(WireFormat::Anthropic, anthropic_turn(0));

        room.set_web_search(false);

        assert_eq!(room.history, shared(anthropic_turn(0)));
    }

    #[test]
    fn web_search_toggle_keeps_other_wire_formats_verbatim() {
        let mut room = RoomState::new(RoomSettings::default());
        let turn = vec![
            serde_json::json!({ "type": "reasoning", "encrypted_content": "opaque" }),
            serde_json::json!({
                "role": "assistant",
                "content": [{ "type": "thinking", "thinking": "not Anthropic's" }]
            }),
        ];
        room.append_turn(WireFormat::Responses, turn.clone());

        room.set_web_search(true);

        assert_eq!(room.history, shared(turn));
    }

    fn research_turn(question: &str) -> Vec<serde_json::Value> {
        vec![
            serde_json::json!({ "role": "user", "content": [{ "type": "input_text", "text": question }] }),
            serde_json::json!({ "type": "reasoning", "encrypted_content": "opaque" }),
            serde_json::json!({
                "type": "function_call",
                "call_id": "call_1",
                "name": "research",
                "arguments": "{\"brief\":\"EUR to BGN today\"}"
            }),
            serde_json::json!({
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "1.95583, fixed."
            }),
            serde_json::json!({
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "It's 1.95583." }]
            }),
        ]
    }

    #[test]
    fn a_research_turn_is_summarized_or_kept_whole() {
        let mut room = RoomState::new(RoomSettings {
            web_search: true,
            ..RoomSettings::default()
        });
        room.append_turn(WireFormat::Responses, research_turn("old"));
        room.append_turn(WireFormat::Responses, research_turn("new"));
        assert_eq!(room.oldest_turns(1), shared(research_turn("old")));
        room.condense(1, "Notes.".to_string());
        assert_eq!(room.history, shared(research_turn("new")));
    }

    #[test]
    fn a_turn_of_only_thinking_is_dropped_whole_and_the_others_stay_aligned() {
        let mut room = RoomState::new(RoomSettings::default());
        room.append_turn(WireFormat::Anthropic, anthropic_turn(0));
        room.append_turn(
            WireFormat::Anthropic,
            vec![
                serde_json::json!({
                    "role": "user",
                    "content": [{ "type": "text", "text": "cut off" }]
                }),
                serde_json::json!({
                    "role": "assistant",
                    "content": [{
                        "type": "thinking",
                        "thinking": "ran out of tokens",
                        "signature": "sig-cut-off"
                    }]
                }),
            ],
        );
        room.append_turn(WireFormat::Anthropic, anthropic_turn(2));

        room.set_web_search(true);

        assert_eq!(room.history.len(), 4);
        assert_eq!(room.history[2]["content"][0]["text"], "question 2");

        room.append_turn(WireFormat::Anthropic, anthropic_turn(3));
        room.condense(1, "Notes.".to_string());

        assert_eq!(room.history.len(), 4);
        assert_eq!(room.history[0]["role"], "user");
        assert_eq!(room.history[0]["content"][0]["text"], "question 2");
        assert_eq!(room.history[2]["content"][0]["text"], "question 3");
        assert_eq!(thinking_blocks(&room.history), 0);
        assert_eq!(room.history_bytes(), items_bytes(&room.history));
    }

    #[test]
    fn reset_generation_rejects_stale_commit_and_rollback() {
        let mut room = RoomState::new(RoomSettings::default());
        room.append_turn(
            WireFormat::Responses,
            vec![serde_json::json!({ "turn": "before" })],
        );
        let start = room.begin_turn(WireFormat::Responses);
        assert_eq!(start.reset, HistoryReset::None);
        let request_generation = room.generation();

        room.reset_history();

        assert!(!room.append_turn_if_generation(
            request_generation,
            WireFormat::Responses,
            vec![serde_json::json!({ "turn": "stale response" })],
        ));
        assert!(!room.restore_failed_turn(request_generation, start.rollback));
        assert!(room.history.is_empty());
    }

    #[test]
    fn failed_wire_transition_can_restore_prior_history_once() {
        let mut room = RoomState::new(RoomSettings::default());
        room.append_turn(
            WireFormat::Anthropic,
            vec![serde_json::json!({ "turn": "anthropic" })],
        );
        let start = room.begin_turn(WireFormat::Responses);
        assert!(matches!(
            start.reset,
            HistoryReset::WireFormatChanged { .. }
        ));
        let request_generation = room.generation();
        room.settings.web_search = true;

        assert!(room.restore_failed_turn(request_generation, start.rollback));
        assert_eq!(room.wire_format, Some(WireFormat::Anthropic));
        assert_eq!(room.history[0]["turn"], "anthropic");
        assert!(room.settings.web_search);
        assert_ne!(room.generation(), request_generation);
    }

    #[test]
    fn failed_same_wire_turn_leaves_midflight_settings_and_room_state_untouched() {
        let mut room = RoomState::new(RoomSettings::default());
        room.append_turn(
            WireFormat::Responses,
            vec![serde_json::json!({ "turn": "before" })],
        );
        let start = room.begin_turn(WireFormat::Responses);
        assert_eq!(start.reset, HistoryReset::None);
        assert!(start.rollback.is_none());
        let request_generation = room.generation();

        room.settings.role = Some("Changed while the provider was running".to_string());
        room.settings.web_search = true;
        let expected = room.clone();

        assert!(room.restore_failed_turn(request_generation, start.rollback));
        assert_eq!(room, expected);
    }

    #[test]
    fn room_states_extract_persistable_settings_without_history() {
        let mut settings = BTreeMap::new();
        settings.insert(
            1,
            RoomSettings {
                model_key: Some("claude".to_string()),
                ..RoomSettings::default()
            },
        );
        let mut states = RoomStates::from_settings(settings.clone());
        states.get_or_default(1).append_turn(
            WireFormat::Anthropic,
            vec![serde_json::json!({"opaque": true})],
        );
        states.get_or_default(2).settings.web_search = true;

        let persisted = states.settings();

        assert_eq!(persisted[&1], settings[&1]);
        assert!(persisted[&2].web_search);
    }

    #[test]
    fn room_states_reset_all_history_keeps_settings() {
        let mut states = RoomStates::default();
        let room = states.get_or_default(1);
        room.settings.role = Some("terse".to_string());
        room.append_turn(
            WireFormat::Anthropic,
            vec![serde_json::json!({"role": "assistant"})],
        );

        states.reset_all_history();

        let room = states.get_or_default(1);
        assert!(room.history.is_empty());
        assert_eq!(room.settings.role.as_deref(), Some("terse"));
    }

    #[test]
    fn reset_history_starts_the_chat_cost_over_and_appending_keeps_it() {
        let mut room = RoomState::new(RoomSettings::default());
        room.cost.record(&crate::cost::ReplyCost::new(
            Some(tellm_core::Usage {
                input_tokens: 10,
                output_tokens: 5,
                reported_cost_usd: Some(0.01),
                ..Default::default()
            }),
            None,
        ));
        room.append_turn(
            WireFormat::Anthropic,
            vec![serde_json::json!({"role": "assistant"})],
        );
        assert_eq!(room.cost.replies, 1);

        room.reset_history();

        assert_eq!(room.cost, crate::cost::ChatCost::default());
    }

    #[test]
    fn rooms_toml_without_show_cost_follows_the_default_cost_line() {
        let file: RoomsToml = toml::from_str("[rooms.5]\nweb_search = true\n").unwrap();
        assert_eq!(file.rooms["5"].show_cost, None);
        assert!(file.rooms["5"].shows_cost(false), "on in a private room");
        assert!(!file.rooms["5"].shows_cost(true), "off in a shared group");
        assert!(file.rooms["5"].web_search);
        assert_eq!(file.rooms["5"].memory, None);
        let file: RoomsToml = toml::from_str("[rooms.5]\nshow_cost = false\n").unwrap();
        assert!(!file.rooms["5"].shows_cost(false));
        let file: RoomsToml = toml::from_str("[rooms.5]\nshow_cost = true\n").unwrap();
        assert!(file.rooms["5"].shows_cost(true));
    }

    #[test]
    fn rooms_toml_records_memory_only_when_a_room_chose_it() {
        let mut settings = RoomSettings::default();
        let file = |settings: &RoomSettings| {
            toml::to_string(&RoomsToml {
                rooms: BTreeMap::from([("5".to_string(), settings.clone())]),
            })
            .unwrap()
        };

        assert!(!file(&settings).contains("memory"));
        settings.memory = Some(false);
        assert!(file(&settings).contains("memory = false"));
    }

    #[test]
    fn a_menu_is_current_until_the_conversation_changes() {
        let mut room = RoomState::new(RoomSettings::default());
        assert!(!room.has_conversation());
        room.append_turn(
            WireFormat::Compat,
            vec![serde_json::json!({ "role": "user" })],
        );
        assert!(room.has_conversation());

        room.menu_sent(0);
        assert!(!room.is_current_menu(29), "no menu is known by its id yet");
        room.menu_sent(30);
        room.menu_sent(31);
        assert!(room.is_current_menu(30) && room.is_current_menu(31));
        assert!(!room.is_current_menu(29), "from before a restart");
        // A group that became a supergroup counts its messages from the start.
        room.menu_sent(5);
        assert!(room.is_current_menu(5) && !room.is_current_menu(4));

        room.append_turn(
            WireFormat::Compat,
            vec![serde_json::json!({ "role": "user" })],
        );
        assert!(!room.is_current_menu(30) && !room.is_current_menu(31));

        room.menu_sent(32);
        room.reset_history();
        assert!(!room.is_current_menu(32));
        assert!(!room.has_conversation());
        room.summary = Some("- Notes".to_string());
        assert!(room.has_conversation(), "a carried summary can be lost too");
    }

    #[test]
    fn reset_history_forgets_the_conversation_memory() {
        let mut room = RoomState::new(RoomSettings::default());
        room.memory = Some("Facts".to_string());
        room.append_turn(WireFormat::Responses, vec![serde_json::json!({"turn": 1})]);

        room.reset_history();

        assert_eq!(room.memory, None);
        assert!(room.history.is_empty());
    }

    #[test]
    fn a_summary_starts_a_new_conversation_and_lasts_until_the_next_one() {
        let mut room = RoomState::new(RoomSettings::default());
        room.memory = Some("Facts".to_string());
        room.append_turn(WireFormat::Responses, vec![serde_json::json!({"turn": 1})]);
        room.cost.record(&crate::cost::ReplyCost::new(
            Some(tellm_core::Usage {
                input_tokens: 10,
                output_tokens: 5,
                reported_cost_usd: Some(0.01),
                ..Default::default()
            }),
            None,
        ));
        let generation = room.generation();

        room.condense(1, "Notes.".to_string());
        assert_eq!(room.memory.as_deref(), Some("Facts"), "still the same chat");
        assert_ne!(room.cost, crate::cost::ChatCost::default());
        room.start_from_summary(ModelAuth::ApiKey, summary::CONTEXT_SUMMARY_TOKENS);

        assert_eq!(room.summary.as_deref(), Some("Notes."));
        assert!(room.history.is_empty());
        assert_eq!(room.memory, None);
        assert!(room.awaits_first_turn);
        assert_eq!(room.cost, crate::cost::ChatCost::default());
        assert_ne!(room.generation(), generation);

        room.append_turn(WireFormat::Responses, vec![serde_json::json!({"turn": 2})]);
        assert_eq!(room.summary.as_deref(), Some("Notes."));
        assert!(!room.awaits_first_turn);

        room.reset_history();
        assert_eq!(room.summary, None);
    }

    #[test]
    fn a_chat_that_starts_at_its_budget_after_a_summary_is_not_offered_another() {
        let started = |sizes: [u64; 5], auth| {
            let turns = sizes.map(|size| (10, Some(size)));
            let mut room = room_with_turns(WireFormat::Compat, turns);
            room.summary_offer = SummaryOffer::Closed;
            room.condense(4, "Notes.".to_string());
            room.start_from_summary(auth, 150_000);
            room.summary_offer
        };
        let large = [200_000, 400_000, 600_000, 700_000, 900_000];
        assert_eq!(started(large, ModelAuth::ApiKey), SummaryOffer::Closed);
        assert_eq!(
            started(large, ModelAuth::ChatGpt),
            SummaryOffer::NotMade,
            "a plan chat has no token budget"
        );
        let small = [40_000, 80_000, 100_000, 120_000, 150_000];
        assert_eq!(started(small, ModelAuth::ApiKey), SummaryOffer::NotMade);
    }

    #[test]
    fn room_states_remove_chat_drops_persisted_settings() {
        let mut states = RoomStates::from_settings(BTreeMap::from([(
            1,
            RoomSettings {
                model_key: Some("claude".to_string()),
                ..RoomSettings::default()
            },
        )]));

        states.remove(1);

        assert!(!states.settings().contains_key(&1));
    }

    #[test]
    fn stale_provider_commit_does_not_recreate_removed_room() {
        let mut states = RoomStates::default();
        let room = states.get_or_default(1);
        room.begin_turn(WireFormat::Responses);
        let generation = room.generation();
        states.remove(1);

        let committed = states.get_mut(1).is_some_and(|room| {
            room.append_turn_if_generation(
                generation,
                WireFormat::Responses,
                vec![serde_json::json!({ "stale": true })],
            )
        });

        assert!(!committed);
        assert!(states.get(1).is_none());
    }

    fn anthropic_turn(turn: usize) -> Vec<Value> {
        vec![
            serde_json::json!({
                "role": "user",
                "content": [{ "type": "text", "text": format!("question {turn}") }]
            }),
            serde_json::json!({
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": format!("reasoning {turn}"),
                        "signature": format!("sig-{turn}")
                    },
                    { "type": "text", "text": format!("answer {turn}") }
                ]
            }),
        ]
    }

    /// Adds a text block to a turn's user message.
    fn with_text(turn: &mut [Value], text: String) {
        turn[0]["content"]
            .as_array_mut()
            .expect("user content blocks")
            .push(serde_json::json!({ "type": "text", "text": text }));
    }

    fn items_bytes(items: &[Arc<Value>]) -> usize {
        items.iter().map(|item| approx_json_bytes(item)).sum()
    }

    fn thinking_blocks(history: &[Arc<Value>]) -> usize {
        history
            .iter()
            .filter_map(|item| item["content"].as_array())
            .flatten()
            .filter(|block| block["type"] == "thinking")
            .count()
    }

    fn with_temp_config_dir(test: impl FnOnce(&std::path::Path)) {
        let _guard = TEST_LOCK
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let temp = TempConfigDir::new();

        test(&temp.path);
    }

    struct TempConfigDir {
        path: std::path::PathBuf,
    }

    impl TempConfigDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "tellm-rooms-test-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&path).unwrap();
            set_test_config_dir_override(Some(path.clone()));
            Self { path }
        }
    }

    impl Drop for TempConfigDir {
        fn drop(&mut self) {
            set_test_config_dir_override(None);
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    static TEST_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
}
