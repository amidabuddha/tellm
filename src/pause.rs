//! A chat with a message that can't be answered yet: the ChatGPT plan's usage
//! limit is reached (DESIGN.md § Usage-limit pause), or the chat leaves the
//! message no room in the model's context window (§ Full chats). The chat's
//! worker keeps that message. For the plan it tries it again on a timer; about
//! a full chat the user decides. Messages sent meanwhile wait behind it, and
//! commands run at once. Everything here is in memory: a restart drops a pause
//! and its messages.

use std::collections::VecDeque;
use std::time::{Duration, SystemTime};

use tellm_openai::chatgpt::USAGE_SETTINGS_URL;
use tellm_telegram::IncomingMessage;
use tokio::time::Instant;

use crate::console::local_clock;
use crate::{commands, groups, model_turn, prompts};

/// How long the chat waits between tries of a message stopped at the limit.
pub(crate) const RETRY_EVERY: Duration = Duration::from_secs(15 * 60);
/// Tries before the chat gives up: six hours of them.
pub(crate) const MAX_TRIES: u32 = 24;
/// Messages kept behind the stopped one; more are dropped, with one notice.
pub(crate) const MAX_HELD: usize = 32;

pub(crate) struct Pause {
    /// The message that couldn't be answered.
    pub(crate) stopped: IncomingMessage,
    held: VecDeque<IncomingMessage>,
    /// The room's model and conversation when it stopped. A command that
    /// changes either ends the pause.
    pub(crate) model_key: String,
    pub(crate) conversation: u64,
    /// When a message stopped at the plan's limit is sent again. A full chat
    /// waits for the user instead.
    retries: Option<Retries>,
    held_notice_sent: bool,
    overflow_notice_sent: bool,
}

struct Retries {
    next_try: Instant,
    every: Duration,
    tries: u32,
}

/// What a failed try leaves.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum AfterTry {
    Wait,
    GiveUp,
}

impl Pause {
    /// A pause for a message that stopped at the plan's usage limit, tried
    /// again every `every`.
    pub(crate) fn for_plan_limit(
        stopped: IncomingMessage,
        held: VecDeque<IncomingMessage>,
        model_key: String,
        conversation: u64,
        every: Duration,
    ) -> Self {
        Self {
            retries: Some(Retries {
                next_try: Instant::now() + every,
                every,
                tries: 0,
            }),
            ..Self::for_full_chat(stopped, held, model_key, conversation)
        }
    }

    /// A pause for a message that the chat leaves no room.
    pub(crate) fn for_full_chat(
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
            retries: None,
            held_notice_sent: false,
            overflow_notice_sent: false,
        }
    }

    pub(crate) fn is_for_full_chat(&self) -> bool {
        self.retries.is_none()
    }

    /// When to send the stopped message again without being asked.
    pub(crate) fn next_try(&self) -> Option<Instant> {
        self.retries.as_ref().map(|retries| retries.next_try)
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
                "{MAX_HELD} messages are already waiting; this one was dropped."
            ));
        }
        self.held.push_back(message);
        if self.held_notice_sent {
            return None;
        }
        self.held_notice_sent = true;
        Some(match self.next_try() {
            Some(next_try) => format!(
                "This waits for the ChatGPT plan limit and is answered after the message \
                 that stopped (next try at {}).",
                local_clock(SystemTime::now() + next_try.saturating_duration_since(Instant::now()))
            ),
            None => "This waits behind the message that has no room in this chat. Answer my \
                     question about that one first, or send /summary to make room or /new to \
                     start over without them."
                .to_string(),
        })
    }

    /// Counts a limited or temporarily unavailable try and schedules the
    /// next one, or says to give up after [`MAX_TRIES`].
    pub(crate) fn tried(&mut self) -> AfterTry {
        match &mut self.retries {
            Some(retries) if retries.tries + 1 < MAX_TRIES => {
                retries.tries += 1;
                retries.next_try = Instant::now() + retries.every;
                AfterTry::Wait
            }
            _ => AfterTry::GiveUp,
        }
    }

    pub(crate) fn held_count(&self) -> usize {
        self.held.len()
    }

    /// The message that stopped and those behind it, in the order they came.
    pub(crate) fn into_messages(self) -> (IncomingMessage, VecDeque<IncomingMessage>) {
        (self.stopped, self.held)
    }

    /// What the chat gets when another model answers the stopped message.
    /// Those behind it follow only in a full chat.
    pub(crate) fn switched_notice(&self, model_key: &str) -> String {
        let count = self.held.len();
        if self.is_for_full_chat() {
            return format!(
                "{model_key} answers the message that waited.{}",
                next(count)
            );
        }
        let dropped = match count {
            0 => String::new(),
            1 => " The message sent meanwhile was dropped.".to_string(),
            count => format!(" The {count} messages sent meanwhile were dropped."),
        };
        format!("{model_key} answers the message that stopped at the ChatGPT plan limit.{dropped}")
    }

    /// What the chat gets when a new conversation drops everything.
    pub(crate) fn reset_notice(&self) -> String {
        let why = match self.is_for_full_chat() {
            true => "",
            false => " (they waited for the ChatGPT plan limit)",
        };
        format!("New conversation, so {}{why}.", dropped(self.held.len()))
    }
}

/// Whether a message runs while the chat is paused instead of waiting: a
/// command, a button press, an answer to one of tellm's prompts, or one with
/// nothing for the model, such as that someone joined. Text that only starts
/// like a command waits like any other.
pub(crate) fn runs_while_paused(message: &IncomingMessage, bot: groups::Bot<'_>) -> bool {
    message.button_press.is_some()
        || !model_turn::message_has_input(message)
        || prompts::answered_command(message, bot.user_id).is_some()
        || model_turn::message_text(message).is_some_and(|text| {
            commands::parse(text, bot.username) != commands::ParsedRoute::UserMessage
        })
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

/// That the messages held behind the stopped one follow it.
fn next(waiting: usize) -> String {
    match waiting {
        0 => String::new(),
        1 => " The message sent meanwhile comes next.".to_string(),
        count => format!(" The {count} messages sent meanwhile come next, in order."),
    }
}

pub(crate) fn resumed_notice(waiting: usize) -> String {
    format!(
        "ChatGPT plan usage is back ({}); the reply above answers the message that \
         waited.{}",
        local_clock(SystemTime::now()),
        next(waiting)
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
        let stopped = message("stopped");
        Pause::for_plan_limit(stopped, VecDeque::new(), "plan".into(), 3, RETRY_EVERY)
    }

    fn full_chat() -> Pause {
        Pause::for_full_chat(message("stopped"), VecDeque::new(), "neon".into(), 3)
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

        let (stopped, held) = pause.into_messages();
        assert_eq!(stopped.text.as_deref(), Some("stopped"));
        assert_eq!(held.len(), MAX_HELD);
        assert_eq!(held[0].text.as_deref(), Some("one"));
        assert_eq!(held[1].text.as_deref(), Some("two"));
    }

    #[tokio::test]
    async fn tries_go_on_for_six_hours_then_give_up() {
        let mut pause = pause();
        for _ in 1..MAX_TRIES {
            assert_eq!(pause.tried(), AfterTry::Wait);
            assert!(pause.next_try().unwrap() > Instant::now());
        }
        assert_eq!(pause.tried(), AfterTry::GiveUp);
        assert_eq!(
            RETRY_EVERY.as_secs() * u64::from(MAX_TRIES),
            6 * 3600,
            "the notices promise six hours"
        );
    }

    #[test]
    fn a_full_chat_waits_for_the_user_and_says_how_to_go_on() {
        let mut pause = full_chat();
        assert_eq!(pause.next_try(), None);
        let notice = pause.hold(message("one")).unwrap();
        assert!(
            notice.contains("/summary") && notice.contains("/new"),
            "{notice}"
        );
        assert_eq!(pause.hold(message("two")), None);

        assert_eq!(
            pause.switched_notice("astra"),
            "astra answers the message that waited. The 2 messages sent meanwhile come \
             next, in order."
        );
        assert_eq!(
            pause.reset_notice(),
            "New conversation, so the message that stopped and 2 later messages were dropped."
        );
    }

    #[test]
    fn commands_buttons_and_prompt_answers_run_while_paused() {
        let bot = groups::Bot::default();
        assert!(runs_while_paused(&message("/model neon"), bot));
        assert!(runs_while_paused(&message("  /new"), bot));
        assert!(runs_while_paused(&message("/unknown"), bot));
        assert!(!runs_while_paused(&message("what about Lyulin?"), bot));
        assert!(!runs_while_paused(
            &message("/etc/hosts: what is this?"),
            bot
        ));
        let mut joined = message("");
        joined.text = None;
        assert!(runs_while_paused(&joined, bot));
        let mut button = message("");
        button.button_press = Some("query".to_string());
        assert!(runs_while_paused(&button, bot));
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
        let mut pause = pause();
        pause.hold(message("one"));
        let switched = pause.switched_notice("neon");
        assert!(switched.contains("The message sent meanwhile was dropped."));
        let reset = pause.reset_notice();
        assert!(reset.contains("and 1 later message were dropped (they waited for the"));
    }
}
