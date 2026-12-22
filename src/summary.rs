//! Carrying a conversation into a new one as a summary: `/summary`, or its
//! button under tellm's offer once a chat reaches its budget, asks the
//! room's model for notes on the older part of the chat, then starts a new
//! conversation whose system prompt holds the notes and whose history is the
//! newest turns, unchanged. tellm never summarizes on its own: each summary
//! sends the older part of the conversation once more.
//!
//! The summary request is an ordinary turn of the conversation: same model,
//! system prompt, tools and effort, and its history from the start. Only the
//! user message differs, so the provider can serve everything before it from
//! its prompt cache.

use crate::buttons::cut;
use crate::cost::format_tokens;
use crate::rooms::MAX_HISTORY_BYTES;
use crate::window::Window;

/// Default context size in tokens at which tellm offers to summarize a
/// non-plan chat into a new one when a model leaves `summary_tokens` unset.
/// Chosen from what the providers document (checked 2026-11-19, rechecked
/// 2026-12-21):
/// - Anthropic's server-side compaction starts at 150,000 input tokens by
///   default (platform.claude.com, compaction at a token threshold).
/// - OpenAI's compaction examples use `compact_threshold: 200000` (which
///   the OpenAI preset writes as `summary_tokens = 200000`, below
///   GPT-6.3 Astra's 272K long-context pricing step; developers.openai.com,
///   compaction and GPT-6.3 Astra). There is no prescribed threshold for
///   the ChatGPT plan route, which stays exempt from token offers.
/// - The lowest long-context price step among the presets is Grok 4.7's:
///   a prompt of 200K tokens or more bills the whole request at the higher
///   rate (docs.grok.com, Grok 4.7).
/// - Context windows: Gemini 4 Carbon and Neon 1,048,576 tokens
///   (aistudio.google.com), Muse Wonder 1,048,576 (dev.meta.ai), Grok 4.7
///   500,000 (docs.grok.com), Claude Fable 5.2 1,000,000 (platform.claude.com).
///
/// 150,000 matches Anthropic's documented compaction default, leaves room
/// below Grok 4.7's 200K price step, and can be overridden per model via
/// `summary_tokens` (for example on local Ollama models whose loaded
/// context window from `ollama ps` is smaller than 150k).
pub const CONTEXT_SUMMARY_TOKENS: u64 = tellm_config::DEFAULT_SUMMARY_TOKENS;

/// Why tellm offers to summarize a conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trigger {
    /// The chat's context reached the model's summary token threshold.
    TokenBudget(u64),
    /// The stored history passed [`MAX_HISTORY_BYTES`].
    HistoryBytes,
    /// Both the model's token budget and the history byte cap were reached.
    Both(u64),
}

impl Trigger {
    /// The offer sent above its buttons: what each choice does and costs.
    /// `kept` counts the newest turns that would stay word for word now; a
    /// later press measures the chat again.
    pub fn offer(self, kept: usize) -> String {
        self.offer_text(kept, "Summarize", "New chat", "")
    }

    /// The text-only fallback when Telegram refuses the inline keyboard.
    /// Avoids listing `/summary later` because Telegram auto-links only the
    /// command word (`/summary`), which would let tapping the free choice
    /// buy a summary (checked 2026-12-21 against
    /// core.telegram.org/bots/features#commands).
    pub fn offer_fallback(self, kept: usize) -> String {
        self.offer_text(kept, "/summary", "/new", " Just send your next message;")
    }

    /// Text reaches the token budget long before the byte cap, so the cap is
    /// nearly always reached by files, which a summary keeps only as text,
    /// and which go first when the history is cut to the cap.
    fn offer_text(self, kept: usize, summarize: &str, new_chat: &str, going_on: &str) -> String {
        let cap = MAX_HISTORY_BYTES / (1024 * 1024);
        let reached = match self {
            Self::TokenBudget(threshold) => format!(
                "This chat reached {} tokens, so each reply now sends all of it again.",
                format_tokens(threshold)
            ),
            Self::HistoryBytes => {
                format!("This chat's history reached {cap} MiB, mostly files and pictures.")
            }
            Self::Both(threshold) => format!(
                "This chat reached {} tokens (each reply now sends all of it again) and its \
                 history reached {cap} MiB, mostly files and pictures.",
                format_tokens(threshold)
            ),
        };
        let over_cap = !matches!(self, Self::TokenBudget(_));
        let summary = what_a_summary_does(kept, "", over_cap);
        let stay = if over_cap {
            format!(
                "stay in this chat; before your next message I drop its oldest turns to get back \
                 under {cap} MiB."
            )
        } else {
            "stay in this chat.".to_string()
        };
        format!(
            "{reached}\n\n\
             {summarize}: {summary}\n\
             {new_chat}: start fresh, at no cost.\n\
             Keep going: {stay}{going_on} I won't ask again in this chat."
        )
    }
}

/// What a summary would cover now, what it would leave as it is and how often
/// it asks the model. `kept` counts the newest turns that would stay, `then`
/// is what else pressing the button does, and `files` tells whether the chat
/// likely holds some.
fn what_a_summary_does(kept: usize, then: &str, files: bool) -> String {
    let (part, stays) = match kept {
        0 => (
            "the whole chat",
            "nothing would stay word for word, because the latest exchange is over a \
             quarter of the chat"
                .to_string(),
        ),
        1 => (
            "the older part",
            "your latest exchange would stay word for word".to_string(),
        ),
        count => (
            "the older part",
            format!("your latest {count} exchanges would stay word for word"),
        ),
    };
    let files = match files {
        true => {
            format!(
                " Files and pictures in {part} carry over only as what the notes say about them."
            )
        }
        false => String::new(),
    };
    format!(
        "turns {part} into notes for a new chat{then}. Right now, {stays}. This sends {part} once \
         more, in one request, or in two if one isn't enough.{files}"
    )
}

/// The most characters of an error that a question shows, so that its choices
/// always fit in one message with it.
const ERROR_CHARS: usize = 1_500;

/// Why a message waits in a full chat.
#[derive(Debug, Clone, Copy)]
pub enum Waits<'a> {
    /// The chat has no room for it, as this error says. `ran` tells whether
    /// the model had already worked on it.
    NoRoom { error: &'a str, ran: bool },
    /// The provider turned it down without saying that it is too large.
    /// Holds what the chat is told about any error.
    Refused(&'a str),
    /// The last choice led nowhere.
    Still,
}

/// What tellm asks about a message that waits in a full chat.
#[derive(Debug)]
pub struct FullChat<'a> {
    pub waits: Waits<'a>,
    /// Whether a summary can make any room.
    pub can_summarize: bool,
    /// See [`what_a_summary_does`].
    pub kept: usize,
    pub files: bool,
    /// The message whose exchange a summary would have to leave out.
    pub leaves_out: Option<String>,
}

impl FullChat<'_> {
    /// The question sent above its buttons.
    pub fn question(&self) -> String {
        let choices = "Answer in a new chat: starts fresh, without anything from this chat.\n\
             Don't send it: this chat stays as it is.";
        self.text("Summarize and answer", choices)
    }

    /// The question where Telegram refuses the buttons. It names only
    /// commands without an argument, since Telegram links just the first word
    /// of a command (see [`Trigger::offer_fallback`]).
    pub fn fallback(&self) -> String {
        self.text("/summary", "/new: starts a new chat without this message.")
    }

    fn text(&self, summarize: &str, others: &str) -> String {
        let why = match self.waits {
            Waits::NoRoom { error, ran } => {
                let error = cut(error, ERROR_CHARS);
                let again = match ran {
                    true => {
                        " The model had already worked on it, which was probably billed, and \
                         starts over when it is sent again."
                    }
                    false => "",
                };
                format!(
                    "This chat has no room left for this message, so it waits.{again}\n({error})"
                )
            }
            Waits::Refused(error) => format!(
                "{}\n\nThis chat may have become too large for it, so this message waits.",
                cut(error, ERROR_CHARS)
            ),
            Waits::Still => "This message still waits.".to_string(),
        };
        let summary = match self.can_summarize {
            true => {
                let then = " and then answers this message there";
                let does = what_a_summary_does(self.kept, then, self.files);
                let without = self.leaves_out.as_ref().map(|name| {
                    format!(
                        " It has no room for an earlier message ({name}) and its answer, so it \
                         leaves them out."
                    )
                });
                format!("{summarize}: {does}{}\n", without.unwrap_or_default())
            }
            false => format!("A summary can't make room: {NO_ROOM}.\n"),
        };
        format!("{why}\n\n{summary}{others}\n\nMessages you send meanwhile wait behind it.")
    }
}

/// The argument of `/summary later`, the offer's "Keep going" button.
pub const LATER: &str = "later";

/// Reply to `/summary later`.
pub const KEPT_GOING: &str =
    "This chat goes on. /summary carries it into a new chat whenever you like.";

/// Reply to the same command about a message that waits in a full chat.
pub const NOT_SENT: &str = "Not sent. This chat stays as it is.";

/// Reply to `/new answer` when no message waits in a full chat.
pub const NOTHING_WAITS: &str = "No message waits for room in this chat. /new starts a new chat.";

/// The user message of a summary request. The new conversation's system
/// prompt holds the room's role and memory block again, so the summary
/// leaves out what they already say; the earlier summary is replaced, so
/// what still matters from it is carried over.
pub const SUMMARY_REQUEST: &str = "Summarize our conversation so far so it can continue in a new \
    chat without the full history. Keep facts about my situation, decisions made, options \
    considered and why, open questions and agreed next steps. The new chat gets your \
    instructions and my saved facts again, so leave out what they already say unless our \
    conversation changed it. Any earlier summary is replaced, so carry over what still matters \
    from it. Write compact notes in the language we have been using. Do not search the web.";

const PROMPT_HEADER: &str = "Summary of the earlier part of this conversation:";

/// Reply when the chat has no conversation to summarize.
pub const NOTHING_TO_SUMMARIZE: &str =
    "Nothing to summarize: this chat has no conversation yet. /new starts a new one.";

/// Reply in message mode, where every message stands alone.
pub const NOTHING_TO_SUMMARIZE_IN_MESSAGE_MODE: &str = "Nothing to summarize: in message mode \
    each message stands alone. /mode chat starts a conversation.";

/// Error text for a summary reply without text.
pub const EMPTY_SUMMARY_ERROR: &str = "the model returned no summary text";
/// Error text for a summary reply the provider stopped before finishing.
pub const INCOMPLETE_SUMMARY_ERROR: &str = "the summary was cut off before it finished";

/// The system-prompt block of a conversation that continues from a summary.
pub fn prompt_block(summary: &str) -> String {
    format!("{PROMPT_HEADER}\n{summary}")
}

/// The most requests one summary has answered, the answers to a refused tool
/// call and to a paused reply included. A second part goes on where the first
/// one stopped, so no turn is sent in both. A request that the provider turns
/// down as too large costs nothing and doesn't count.
pub const MAX_REQUESTS: usize = 2;

/// How many of the oldest turns one summary request takes in, given the
/// conversation's size after each of them: as many as leave room for the
/// notes and the thinking before them, since both share the model's window
/// with the input. A first turn that is too large for that goes alone.
pub fn turns_that_fit(sizes: &[u64], window: Window) -> usize {
    let most = window.input_with_room();
    let fitting = sizes.iter().take_while(|size| **size <= most);
    fitting.count().max(1).min(sizes.len())
}

/// What the chat gets once the summary has been carried over. `kept` counts
/// the newest turns, which the new chat has as they were.
pub fn carried_reply(notes: &str, kept: usize) -> String {
    let kept = match kept {
        0 => String::new(),
        1 => ", which keeps the latest exchange word for word".to_string(),
        count => format!(", which keeps the latest {count} exchanges word for word"),
    };
    format!("Summary carried into a new chat{kept}:\n\n{notes}")
}

/// What the chat gets, as a reply to the message, when a summary had no room
/// for it and its answer.
pub fn left_out_notice(name: &str) -> String {
    format!(
        "I left this message ({name}) and its answer out of the chat: they take up so much of \
         the model's context window that a summary has no room for them. Everything else is \
         still there. Reply to that message to bring it back."
    )
}

/// Why a summary stopped before it covered all it was to cover.
#[derive(Debug, Clone, Copy)]
pub enum Stopped<'a> {
    /// The last request failed with this error.
    Failed(&'a str),
    OutOfRequests,
    /// It has no room for the next exchange and can't leave it out.
    NoRoom,
}

const NO_ROOM: &str = "an exchange takes up so much of the model's context window that a summary \
    has no room for it";

/// What the chat gets when a summary can't even start.
pub fn no_room_reply() -> String {
    format!("This chat can't be summarized: {NO_ROOM}. It goes on unchanged. /new starts fresh.")
}

/// What the chat gets when a summary covered only a part of what it was to
/// cover. The notes are in place already.
pub fn partly_done_reply(notes: &str, stopped: Stopped) -> String {
    let again = " Running /summary again goes on from there with a new request that may incur \
        another charge or use more plan quota.";
    let (again, why) = match stopped {
        Stopped::Failed(error) => (again, format!("The last request failed: {error}")),
        Stopped::OutOfRequests => (
            again,
            format!("One summary takes at most {MAX_REQUESTS} requests, and both are used."),
        ),
        Stopped::NoRoom => ("", format!("The summary stopped there: {NO_ROOM}.")),
    };
    format!(
        "Only the oldest part of this chat is summarized so far; everything after it stays \
         word for word.{again}\n{why}\n\n\
         Notes so far:\n\n{notes}"
    )
}

/// What the chat gets when the summary request failed. The conversation is
/// still the one it was, and retrying `/summary` sends a new provider request
/// that may incur another charge or use more plan quota.
pub fn failed_reply(error: &str) -> String {
    format!(
        "Couldn't summarize this chat, so it continues unchanged. Running /summary again \
         sends a new request that may incur another charge or use more plan quota.\n\
         Provider error: {error}"
    )
}

/// What the chat gets when a summary reply was cut off before finishing.
/// The conversation stays intact, and retrying `/summary` sends a new
/// provider request that may incur another charge or use more plan quota.
pub fn incomplete_reply() -> String {
    format!(
        "Couldn't summarize this chat: {INCOMPLETE_SUMMARY_ERROR}, so your conversation \
         history is intact. Another /summary runs a new request that may incur another \
         charge or use more plan quota."
    )
}

/// What the chat gets when its history was cut to the byte cap.
pub fn pruned_notice(dropped: usize) -> String {
    format!(
        "To keep this chat's history under {} MiB, I dropped its oldest {}; the model no longer sees them.",
        MAX_HISTORY_BYTES / (1024 * 1024),
        turns(dropped)
    )
}

/// What the chat gets when its history was cut to the byte cap in chat mode
/// before any summary offer had been delivered (for example after an
/// undelivered byte-cap offer). Tells the user what was dropped without
/// claiming dropped turns can be recovered by a summary.
pub fn pruned_without_offer_notice(dropped: usize, has_remaining: bool) -> String {
    let next = if has_remaining {
        "/summary summarizes what remains into a new chat, or /new starts fresh."
    } else {
        "/new starts fresh."
    };
    format!(
        "{} Dropped turns can't be included in a summary; {next}",
        pruned_notice(dropped)
    )
}

fn turns(count: usize) -> String {
    match count {
        1 => "turn".to_string(),
        count => format!("{count} turns"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_block_puts_the_summary_under_a_header() {
        assert_eq!(
            prompt_block("- Moving to Sofia in May."),
            "Summary of the earlier part of this conversation:\n- Moving to Sofia in May."
        );
    }

    #[test]
    fn the_question_about_a_full_chat_says_what_each_choice_does() {
        let full = |waits, can_summarize, leaves_out: Option<&str>| FullChat {
            waits,
            can_summarize,
            kept: 2,
            files: false,
            leaves_out: leaves_out.map(str::to_string),
        };
        let no_room = |ran| Waits::NoRoom {
            error: "prompt is too long",
            ran,
        };
        assert_eq!(
            full(no_room(false), true, None).question(),
            "This chat has no room left for this message, so it waits.\n\
             (prompt is too long)\n\n\
             Summarize and answer: turns the older part into notes for a new chat and then \
             answers this message there. Right now, your latest 2 exchanges would stay word \
             for word. This sends the older part once more, in one request, or in two if one \
             isn't enough.\n\
             Answer in a new chat: starts fresh, without anything from this chat.\n\
             Don't send it: this chat stays as it is.\n\n\
             Messages you send meanwhile wait behind it."
        );
        let ran = full(no_room(true), true, None).question();
        assert!(ran.contains("probably billed"), "{ran}");
        let left_out = full(Waits::Still, true, Some("a.pdf")).question();
        assert!(left_out.contains("an earlier message (a.pdf) and its answer"));
        assert!(left_out.starts_with("This message still waits.\n\nSummarize and answer:"));
        let refused = full(Waits::Refused("Provider error: no"), false, None).question();
        assert!(refused.starts_with("Provider error: no\n\n"), "{refused}");
        assert!(refused.contains("\n\nA summary can't make room: "));
        assert!(!refused.contains("Summarize and answer"), "{refused}");

        let long = "e".repeat(5_000);
        for waits in [
            Waits::Refused(&long),
            Waits::NoRoom {
                error: &long,
                ran: true,
            },
        ] {
            let question = full(waits, true, Some("a.pdf")).question();
            assert!(question.len() < 4_096, "Telegram takes it with its buttons");
            assert!(question.contains("e…"), "{question}");
        }
    }

    #[test]
    fn the_request_asks_for_portable_notes_without_searching() {
        assert!(SUMMARY_REQUEST.contains("continue in a new chat"));
        assert!(SUMMARY_REQUEST.contains("instructions and my saved facts again"));
        assert!(SUMMARY_REQUEST.contains("carry over what still matters"));
        assert!(SUMMARY_REQUEST.contains("Do not search the web."));
        assert!(!SUMMARY_REQUEST.contains("  "), "{SUMMARY_REQUEST}");
    }

    #[test]
    fn replies_show_the_summary_or_why_there_is_none() {
        assert_eq!(
            carried_reply("Notes.", 0),
            "Summary carried into a new chat:\n\nNotes."
        );
        assert_eq!(
            carried_reply("Notes.", 1),
            "Summary carried into a new chat, which keeps the latest exchange word for word:\n\n\
             Notes."
        );
        assert_eq!(
            carried_reply("Notes.", 3),
            "Summary carried into a new chat, which keeps the latest 3 exchanges word for \
             word:\n\nNotes."
        );
        assert_eq!(
            partly_done_reply("Notes.", Stopped::Failed("api error 500: boom")),
            "Only the oldest part of this chat is summarized so far; everything after it stays \
             word for word. Running /summary again goes on from there with a new request that \
             may incur another charge or use more plan quota.\n\
             The last request failed: api error 500: boom\n\n\
             Notes so far:\n\nNotes."
        );
        assert!(
            partly_done_reply("Notes.", Stopped::OutOfRequests)
                .contains("\nOne summary takes at most 2 requests, and both are used.\n\nNotes")
        );
        assert_eq!(
            failed_reply("api error 500: boom"),
            "Couldn't summarize this chat, so it continues unchanged. Running /summary again \
             sends a new request that may incur another charge or use more plan quota.\n\
             Provider error: api error 500: boom"
        );
        assert_eq!(
            incomplete_reply(),
            "Couldn't summarize this chat: the summary was cut off before it finished, so your \
             conversation history is intact. Another /summary runs a new request that may incur \
             another charge or use more plan quota."
        );
        assert!(
            !failed_reply("api error 500: boom").contains("cut off"),
            "unrelated summary errors must keep their own wording"
        );
        assert_eq!(
            pruned_notice(1),
            "To keep this chat's history under 4 MiB, I dropped its oldest turn; the model no longer sees them."
        );
        assert!(pruned_notice(2).contains("its oldest 2 turns;"));
        assert_eq!(
            pruned_without_offer_notice(1, true),
            "To keep this chat's history under 4 MiB, I dropped its oldest turn; the model no \
             longer sees them. Dropped turns can't be included in a summary; /summary summarizes \
             what remains into a new chat, or /new starts fresh."
        );
        assert_eq!(
            pruned_without_offer_notice(2, false),
            "To keep this chat's history under 4 MiB, I dropped its oldest 2 turns; the model no \
             longer sees them. Dropped turns can't be included in a summary; /new starts fresh."
        );
    }

    #[test]
    fn an_offer_says_why_and_what_each_choice_does() {
        assert_eq!(
            Trigger::TokenBudget(CONTEXT_SUMMARY_TOKENS).offer(3),
            "This chat reached 150k tokens, so each reply now sends all of it again.\n\n\
             Summarize: turns the older part into notes for a new chat. Right now, your latest \
             3 exchanges would stay word for word. This sends the older part once more, in one \
             request, or in two if one isn't enough.\n\
             New chat: start fresh, at no cost.\n\
             Keep going: stay in this chat. I won't ask again in this chat."
        );
        assert_eq!(
            Trigger::HistoryBytes.offer(0),
            "This chat's history reached 4 MiB, mostly files and pictures.\n\n\
             Summarize: turns the whole chat into notes for a new chat. Right now, nothing \
             would stay word for word, because the latest exchange is over a quarter of the \
             chat. This sends the whole chat once more, in one request, or in two if one isn't \
             enough. Files and pictures in the whole chat carry over only as what the notes say \
             about them.\n\
             New chat: start fresh, at no cost.\n\
             Keep going: stay in this chat; before your next message I drop its oldest turns \
             to get back under 4 MiB. I won't ask again in this chat."
        );
        assert_eq!(
            Trigger::Both(24_000).offer(1),
            "This chat reached 24k tokens (each reply now sends all of it again) and its \
             history reached 4 MiB, mostly files and pictures.\n\n\
             Summarize: turns the older part into notes for a new chat. Right now, your latest \
             exchange would stay word for word. This sends the older part once more, in one \
             request, or in two if one isn't enough. Files and pictures in the older part carry \
             over only as what the notes say about them.\n\
             New chat: start fresh, at no cost.\n\
             Keep going: stay in this chat; before your next message I drop its oldest turns \
             to get back under 4 MiB. I won't ask again in this chat."
        );
    }

    #[test]
    fn an_offer_without_buttons_names_the_commands_and_how_to_go_on() {
        for trigger in [
            Trigger::TokenBudget(200_000),
            Trigger::HistoryBytes,
            Trigger::Both(200_000),
        ] {
            let expected = trigger
                .offer(2)
                .replace("\nSummarize: ", "\n/summary: ")
                .replace("\nNew chat: ", "\n/new: ")
                .replace(" I won't ask", " Just send your next message; I won't ask");
            assert_eq!(trigger.offer_fallback(2), expected);
        }
    }

    #[test]
    fn a_request_leaves_room_for_the_notes_in_the_window() {
        let fit = |sizes: &[u64], tokens| turns_that_fit(sizes, Window::shared(tokens));
        let sizes = [200_000, 400_000, 600_000, 940_000, 970_000];
        assert_eq!(fit(&sizes, 1_000_000), 3);
        assert_eq!(fit(&sizes, 1_100_000), 5);
        // 4,000 tokens in a window of 32k, a quarter in one of 4k.
        assert_eq!(fit(&[20_000, 28_000, 28_001], 32_000), 2);
        assert_eq!(fit(&[1_000, 3_000, 3_001], 4_000), 2);
        // What can't be split goes alone, even without that room.
        assert_eq!(fit(&[990_000, 995_000], 1_000_000), 1);
        assert_eq!(fit(&[], 1_000_000), 0);
    }
}
