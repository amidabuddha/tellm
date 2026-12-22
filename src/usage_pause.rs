//! A chat paused by a ChatGPT plan usage limit (DESIGN.md § ChatGPT
//! sign-in). The chat's worker keeps the message that hit the limit and
//! tries it again on a timer; messages sent meanwhile wait behind it, and
//! commands run at once. Everything here is in memory: a restart drops a
//! pause and its messages.

use std::collections::VecDeque;
use std::time::{Duration, SystemTime};

use tellm_openai::chatgpt::USAGE_SETTINGS_URL;
use tellm_telegram::IncomingMessage;
use tokio::time::Instant;

use crate::console::local_clock;
use crate::{model_turn, prompts};

/// How long the chat waits between tries of the stopped message.
pub(crate) const RETRY_EVERY: Duration = Duration::from_secs(15 * 60);
/// Tries before the chat gives up: six hours of them.
pub(crate) const MAX_TRIES: u32 = 24;
/// Messages kept behind the stopped one; more are dropped, with one notice.
pub(crate) const MAX_HELD: usize = 32;

pub(crate) struct Pause {
    /// The message that hit the limit; each try sends it again.
    pub(crate) stopped: IncomingMessage,
    held: VecDeque<IncomingMessage>,
    /// The room's model and conversation when the limit was hit. A command
    /// that changes either ends the pause.
    pub(crate) model_key: String,
    pub(crate) conversation: u64,
    pub(crate) next_try: Instant,
    retry_every: Duration,
    tries: u32,
    held_notice_sent: bool,
    overflow_notice_sent: bool,
}

/// What a failed try leaves.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum AfterTry {
    Wait,
    GiveUp,
}

impl Pause {
    pub(crate) fn new(
        stopped: IncomingMessage,
        held: VecDeque<IncomingMessage>,
        model_key: String,
        conversation: u64,
    ) -> Self {
        Self {
            stopped,
            held,
            model_key,
            conversation,
            next_try: Instant::now() + RETRY_EVERY,
            retry_every: RETRY_EVERY,
            tries: 0,
            held_notice_sent: false,
            overflow_notice_sent: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_retry_every(mut self, retry_every: Duration) -> Self {
        self.retry_every = retry_every;
        self.next_try = Instant::now() + retry_every;
        self
    }

    /// Keeps a message until the pause ends. Returns the notice to send:
    /// one for the first message held, and one when the chat holds too many.
    pub(crate) fn hold(&mut self, message: IncomingMessage) -> Option<String> {
        if self.held.len() >= MAX_HELD {
            if self.overflow_notice_sent {
                return None;
            }
            self.overflow_notice_sent = true;
            return Some(format!(
                "{MAX_HELD} messages are already waiting for the ChatGPT plan limit; \
                 this one was dropped."
            ));
        }
        self.held.push_back(message);
        if self.held_notice_sent {
            return None;
        }
        self.held_notice_sent = true;
        Some(format!(
            "This waits for the ChatGPT plan limit and is answered after the message \
             that stopped (next try at {}).",
            local_clock(self.next_try_time())
        ))
    }

    /// Counts a limited or temporarily unavailable try and schedules the
    /// next one, or says to give up after [`MAX_TRIES`].
    pub(crate) fn tried(&mut self) -> AfterTry {
        self.tries += 1;
        if self.tries >= MAX_TRIES {
            return AfterTry::GiveUp;
        }
        self.next_try = Instant::now() + self.retry_every;
        AfterTry::Wait
    }

    pub(crate) fn held_count(&self) -> usize {
        self.held.len()
    }

    /// The messages that waited, in the order they came.
    pub(crate) fn into_held(self) -> VecDeque<IncomingMessage> {
        self.held
    }

    fn next_try_time(&self) -> SystemTime {
        SystemTime::now() + self.next_try.saturating_duration_since(Instant::now())
    }
}

/// Whether a message runs while the chat is paused instead of waiting: a
/// command, a button press, or an answer to one of tellm's prompts.
pub(crate) fn runs_while_paused(message: &IncomingMessage, bot_user_id: Option<i64>) -> bool {
    message.button_press.is_some()
        || prompts::answered_command(message, bot_user_id).is_some()
        || model_turn::message_text(message).is_some_and(|text| text.trim_start().starts_with('/'))
}

/// "The message that stopped was dropped", with the later messages counted
/// in.
fn dropped(waiting: usize) -> String {
    match waiting {
        0 => "the message that stopped was dropped".to_string(),
        1 => "the message that stopped and 1 later message were dropped".to_string(),
        count => format!("the message that stopped and {count} later messages were dropped"),
    }
}

pub(crate) fn paused_notice(error: &str) -> String {
    format!(
        "ChatGPT plan usage limit reached at {}. OpenAI gives no reset time; \
         {USAGE_SETTINGS_URL} shows your limits.\n\
         I'll try this message again every {} minutes for up to {} hours. Messages \
         you send meanwhile wait and are answered in order after it. Commands still \
         work: /model to another model answers this message now and drops the waiting \
         ones, and /new drops them all.\n({error})",
        local_clock(SystemTime::now()),
        RETRY_EVERY.as_secs() / 60,
        RETRY_EVERY.as_secs() * u64::from(MAX_TRIES) / 3600,
    )
}

pub(crate) fn resumed_notice(waiting: usize) -> String {
    let rest = match waiting {
        0 => String::new(),
        1 => " The message sent meanwhile comes next.".to_string(),
        count => format!(" The {count} messages sent meanwhile come next, in order."),
    };
    format!(
        "ChatGPT plan usage is back ({}); the reply above answers the message that \
         waited.{rest}",
        local_clock(SystemTime::now())
    )
}

pub(crate) fn gave_up_notice(waiting: usize) -> String {
    format!(
        "Gave up at {}: ChatGPT couldn't answer after {} hours of retries, so {}. \
         Send again later, or /model to another model.",
        local_clock(SystemTime::now()),
        RETRY_EVERY.as_secs() * u64::from(MAX_TRIES) / 3600,
        dropped(waiting),
    )
}

pub(crate) fn switched_notice(model_key: &str, dropped: usize) -> String {
    let dropped = match dropped {
        0 => String::new(),
        1 => " The message sent meanwhile was dropped.".to_string(),
        count => format!(" The {count} messages sent meanwhile were dropped."),
    };
    format!("{model_key} answers the message that stopped at the ChatGPT plan limit.{dropped}")
}

pub(crate) fn reset_notice(waiting: usize) -> String {
    format!(
        "New conversation, so {} (they waited for the ChatGPT plan limit).",
        dropped(waiting)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(text: &str) -> IncomingMessage {
        serde_json::from_value(serde_json::json!({
            "message_id": 1,
            "chat": { "id": 42, "type": "private" },
            "date": 1000,
            "text": text
        }))
        .unwrap()
    }

    fn pause() -> Pause {
        Pause::new(message("stopped"), VecDeque::new(), "plan".into(), 3)
    }

    #[test]
    fn held_messages_keep_their_order_with_one_notice_and_a_cap() {
        let mut pause = pause();
        let first = pause.hold(message("one")).expect("the first gets a notice");
        assert!(first.contains("next try at"), "{first}");
        assert_eq!(pause.hold(message("two")), None);
        for n in 2..MAX_HELD {
            assert_eq!(pause.hold(message(&n.to_string())), None);
        }
        let overflow = pause
            .hold(message("too many"))
            .expect("one overflow notice");
        assert!(overflow.contains("dropped"), "{overflow}");
        assert_eq!(pause.hold(message("still too many")), None);

        let held = pause.into_held();
        assert_eq!(held.len(), MAX_HELD);
        assert_eq!(held[0].text.as_deref(), Some("one"));
        assert_eq!(held[1].text.as_deref(), Some("two"));
    }

    #[tokio::test]
    async fn tries_go_on_for_six_hours_then_give_up() {
        let mut pause = pause();
        for _ in 1..MAX_TRIES {
            assert_eq!(pause.tried(), AfterTry::Wait);
            assert!(pause.next_try > Instant::now());
        }
        assert_eq!(pause.tried(), AfterTry::GiveUp);
        assert_eq!(
            RETRY_EVERY.as_secs() * u64::from(MAX_TRIES),
            6 * 3600,
            "the notices promise six hours"
        );
    }

    #[test]
    fn commands_buttons_and_prompt_answers_run_while_paused() {
        assert!(runs_while_paused(&message("/model neon"), None));
        assert!(runs_while_paused(&message("  /new"), None));
        assert!(!runs_while_paused(&message("what about Lyulin?"), None));
        let mut button = message("");
        button.button_press = Some("query".to_string());
        assert!(runs_while_paused(&button, None));
    }

    #[test]
    fn notices_name_the_time_the_page_and_what_was_dropped() {
        let paused = paused_notice("Limit (subscription_sharing_usage_limit_exceeded)");
        assert!(paused.contains(USAGE_SETTINGS_URL), "{paused}");
        assert!(
            paused.contains("every 15 minutes for up to 6 hours"),
            "{paused}"
        );
        assert!(paused.contains("subscription_sharing_usage_limit_exceeded"));

        assert!(resumed_notice(0).ends_with("waited."));
        assert!(resumed_notice(2).contains("The 2 messages sent meanwhile"));
        assert!(gave_up_notice(0).contains("so the message that stopped was dropped."));
        assert!(gave_up_notice(3).contains("and 3 later messages were dropped"));
        assert!(switched_notice("neon", 1).contains("The message sent meanwhile was dropped."));
        assert!(reset_notice(1).contains("and 1 later message were dropped"));
    }
}
