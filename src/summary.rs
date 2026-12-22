//! Carrying a conversation into a new one as a summary: `/summary`, or its
//! button under tellm's offer once a chat reaches its budget, asks the
//! room's model to summarize the chat, then starts a new conversation whose
//! system prompt holds the summary. tellm never summarizes on its own: each
//! summary is one more request over the whole conversation.
//!
//! The summary request is an ordinary turn of the conversation: same model,
//! system prompt, tools and effort, and the full history. Only the user
//! message differs, so the provider can serve everything before it from its
//! prompt cache.

use crate::cost::format_tokens;
use crate::rooms::MAX_HISTORY_BYTES;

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
    fn offer_parts(self) -> (String, &'static str, String) {
        let cap = MAX_HISTORY_BYTES / (1024 * 1024);
        let files_note = " Files and pictures carry over only as what the notes say about them.";
        let prune_note = format!(
            "stay in this chat; before your next message I drop its oldest turns \
             to get back under {cap} MiB."
        );
        match self {
            Self::TokenBudget(threshold) => {
                let tokens = format_tokens(threshold);
                (
                    format!(
                        "This chat reached {tokens} tokens, so each reply now sends all of it again."
                    ),
                    "",
                    "stay in this chat.".to_string(),
                )
            }
            Self::HistoryBytes => (
                format!("This chat's history reached {cap} MiB, mostly files and pictures."),
                files_note,
                prune_note,
            ),
            Self::Both(threshold) => {
                let tokens = format_tokens(threshold);
                (
                    format!(
                        "This chat reached {tokens} tokens (each reply now sends all of it again) \
                         and its history reached {cap} MiB, mostly files and pictures."
                    ),
                    files_note,
                    prune_note,
                )
            }
        }
    }

    /// The offer sent above its buttons: what each choice does and costs.
    /// Text reaches the token budget long before the byte cap, so the cap
    /// is nearly always reached by files, which a summary keeps only as
    /// text, and which go first when the history is cut to the cap.
    pub fn offer(self) -> String {
        let (reached, summarized, kept) = self.offer_parts();
        format!(
            "{reached}\n\n\
             Summarize: one more request over the whole chat writes notes, and a new chat \
             continues from them.{summarized}\n\
             New chat: start fresh, at no cost.\n\
             Keep going: {kept} I won't ask again in this chat."
        )
    }

    /// The text-only fallback when Telegram refuses the inline keyboard.
    /// Avoids listing `/summary later` because Telegram auto-links only the
    /// command word (`/summary`), which would let tapping the free choice
    /// buy a summary (checked 2026-12-21 against
    /// core.telegram.org/bots/features#commands).
    pub fn offer_fallback(self) -> String {
        let (reached, summarized, kept) = self.offer_parts();
        format!(
            "{reached}\n\n\
             /summary: one more request over the whole chat writes notes, and a new chat \
             continues from them.{summarized}\n\
             /new: start fresh, at no cost.\n\
             Keep going: {kept} Just send your next message; I won't ask again in this chat."
        )
    }
}

/// The argument of `/summary later`, the offer's "Keep going" button.
pub const LATER: &str = "later";

/// Reply to `/summary later`.
pub const KEPT_GOING: &str =
    "This chat goes on. /summary carries it into a new chat whenever you like.";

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

/// How many turns the next summary request sends after the provider said
/// `sent` turns are over the model's context window: the older half is left
/// out. `None` once a single turn was too much, since nothing is left to cut.
pub fn fewer_turns(sent: usize) -> Option<usize> {
    (sent > 1).then(|| sent - sent / 2)
}

/// What the chat gets once the summary has been carried over. `left_out`
/// counts the oldest turns that had to stay out of the summary request.
pub fn carried_reply(summary: &str, left_out: usize) -> String {
    if left_out == 0 {
        return format!("Summary carried into a new chat:\n\n{summary}");
    }
    format!(
        "Summary carried into a new chat. The oldest {} didn't fit the model's context window, \
         so the summary leaves them out:\n\n{summary}",
        turns(left_out)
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
            carried_reply("Notes.", 3),
            "Summary carried into a new chat. The oldest 3 turns didn't fit the model's \
             context window, so the summary leaves them out:\n\nNotes."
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
            Trigger::TokenBudget(CONTEXT_SUMMARY_TOKENS).offer(),
            "This chat reached 150k tokens, so each reply now sends all of it again.\n\n\
             Summarize: one more request over the whole chat writes notes, and a new chat \
             continues from them.\n\
             New chat: start fresh, at no cost.\n\
             Keep going: stay in this chat. I won't ask again in this chat."
        );
        assert_eq!(
            Trigger::TokenBudget(24_000).offer(),
            "This chat reached 24k tokens, so each reply now sends all of it again.\n\n\
             Summarize: one more request over the whole chat writes notes, and a new chat \
             continues from them.\n\
             New chat: start fresh, at no cost.\n\
             Keep going: stay in this chat. I won't ask again in this chat."
        );
        assert_eq!(
            Trigger::HistoryBytes.offer(),
            "This chat's history reached 4 MiB, mostly files and pictures.\n\n\
             Summarize: one more request over the whole chat writes notes, and a new chat \
             continues from them. Files and pictures carry over only as what the notes say \
             about them.\n\
             New chat: start fresh, at no cost.\n\
             Keep going: stay in this chat; before your next message I drop its oldest turns \
             to get back under 4 MiB. I won't ask again in this chat."
        );
        assert_eq!(
            Trigger::TokenBudget(CONTEXT_SUMMARY_TOKENS).offer_fallback(),
            "This chat reached 150k tokens, so each reply now sends all of it again.\n\n\
             /summary: one more request over the whole chat writes notes, and a new chat \
             continues from them.\n\
             /new: start fresh, at no cost.\n\
             Keep going: stay in this chat. Just send your next message; I won't ask again in \
             this chat."
        );
        assert_eq!(
            Trigger::HistoryBytes.offer_fallback(),
            "This chat's history reached 4 MiB, mostly files and pictures.\n\n\
             /summary: one more request over the whole chat writes notes, and a new chat \
             continues from them. Files and pictures carry over only as what the notes say \
             about them.\n\
             /new: start fresh, at no cost.\n\
             Keep going: stay in this chat; before your next message I drop its oldest turns \
             to get back under 4 MiB. Just send your next message; I won't ask again in this \
             chat."
        );
        assert_eq!(
            Trigger::Both(CONTEXT_SUMMARY_TOKENS).offer(),
            "This chat reached 150k tokens (each reply now sends all of it again) and its \
             history reached 4 MiB, mostly files and pictures.\n\n\
             Summarize: one more request over the whole chat writes notes, and a new chat \
             continues from them. Files and pictures carry over only as what the notes say \
             about them.\n\
             New chat: start fresh, at no cost.\n\
             Keep going: stay in this chat; before your next message I drop its oldest turns \
             to get back under 4 MiB. I won't ask again in this chat."
        );
        assert_eq!(
            Trigger::Both(200_000).offer_fallback(),
            "This chat reached 200k tokens (each reply now sends all of it again) and its \
             history reached 4 MiB, mostly files and pictures.\n\n\
             /summary: one more request over the whole chat writes notes, and a new chat \
             continues from them. Files and pictures carry over only as what the notes say \
             about them.\n\
             /new: start fresh, at no cost.\n\
             Keep going: stay in this chat; before your next message I drop its oldest turns \
             to get back under 4 MiB. Just send your next message; I won't ask again in this \
             chat."
        );
    }

    #[test]
    fn each_retry_leaves_the_older_half_out_until_one_turn_is_left() {
        let mut sent = 5;
        let mut sequence = vec![sent];
        while let Some(next) = fewer_turns(sent) {
            sent = next;
            sequence.push(sent);
        }
        assert_eq!(sequence, vec![5, 3, 2, 1]);
        assert_eq!(fewer_turns(2), Some(1));
        assert_eq!(fewer_turns(1), None);
        assert_eq!(fewer_turns(0), None);
    }
}
