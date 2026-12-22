//! Commands whose argument is free text. Telegram's command menu sends a
//! command without arguments, so a bare one asks for its argument instead:
//! a message that opens Telegram's reply interface, and a reply to it runs
//! the command with the reply's text. The prompt is recognized by its
//! question, the last line of a message from the bot, so a reply still
//! works after a restart.

use tellm_telegram::IncomingMessage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Prompt {
    Role,
    Remember,
    Allow,
    Deny,
}

impl Prompt {
    const ALL: [Prompt; 4] = [Prompt::Role, Prompt::Remember, Prompt::Allow, Prompt::Deny];

    /// The command a reply runs, without the slash.
    fn command(self) -> &'static str {
        match self {
            Prompt::Role => "role",
            Prompt::Remember => "remember",
            Prompt::Allow => "allow",
            Prompt::Deny => "deny",
        }
    }

    /// The prompt's last line, by which a reply to it is recognized.
    pub fn question(self) -> &'static str {
        match self {
            Prompt::Role => "Reply to this message with the new role, or with clear to remove it.",
            Prompt::Remember => "Reply to this message with a fact to save for new chats.",
            Prompt::Allow => "Reply to this message with the id of the chat to allow.",
            Prompt::Deny => "Reply to this message with the id of the chat to deny.",
        }
    }

    /// The hint in the input field while the reply is open; at most 64
    /// characters (core.telegram.org/bots/api#forcereply, checked
    /// 2026-11-29).
    pub fn placeholder(self) -> &'static str {
        match self {
            Prompt::Role => "The new role",
            Prompt::Remember => "A fact to remember",
            Prompt::Allow | Prompt::Deny => "Chat id",
        }
    }
}

/// The command a reply to one of the bot's prompts stands for: the
/// prompt's command with the reply's text as its argument. A reply that is
/// itself a command, or has no text, answers nothing and is handled as it
/// would be anyway.
pub fn answered_command(message: &IncomingMessage, bot_user_id: Option<i64>) -> Option<String> {
    let bot_user_id = bot_user_id?;
    let prompt = message.replied_to_here()?;
    if prompt.from.as_ref().map(|user| user.id) != Some(bot_user_id) {
        return None;
    }
    let asked = prompt.text.as_deref()?.trim_end();
    let prompt = Prompt::ALL
        .into_iter()
        .find(|prompt| asked.ends_with(prompt.question()))?;
    let answer = message.text.as_deref()?.trim();
    if answer.is_empty() || answer.starts_with('/') {
        return None;
    }
    Some(format!("/{} {answer}", prompt.command()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOT: i64 = 99;

    fn message(from: i64, text: &str) -> IncomingMessage {
        serde_json::from_value(serde_json::json!({
            "message_id": 1,
            "date": 0,
            "chat": { "id": 42 },
            "from": { "id": from, "is_bot": from == BOT, "first_name": "Ivo" },
            "text": text,
        }))
        .unwrap()
    }

    fn reply(to: IncomingMessage, text: &str) -> IncomingMessage {
        let mut reply = message(42, text);
        reply.reply_to_message = Some(Box::new(to));
        reply
    }

    #[test]
    fn a_reply_to_a_prompt_runs_its_command_with_the_reply() {
        let asked = message(BOT, &format!("Role: (none)\n\n{}", Prompt::Role.question()));
        assert_eq!(
            answered_command(&reply(asked.clone(), "  You are terse. "), Some(BOT)),
            Some("/role You are terse.".to_string())
        );
        let asked = message(BOT, Prompt::Deny.question());
        assert_eq!(
            answered_command(&reply(asked, "-1001234"), Some(BOT)),
            Some("/deny -1001234".to_string())
        );
    }

    #[test]
    fn other_replies_answer_nothing() {
        let asked = message(BOT, Prompt::Remember.question());
        assert_eq!(
            answered_command(&reply(asked.clone(), "/new"), Some(BOT)),
            None,
            "a command is handled as one"
        );
        assert_eq!(
            answered_command(&reply(asked.clone(), "  "), Some(BOT)),
            None
        );
        assert_eq!(
            answered_command(&reply(asked.clone(), "A fact"), None),
            None,
            "without its own id the bot can't tell its messages"
        );
        let quoted = message(42, Prompt::Remember.question());
        assert_eq!(
            answered_command(&reply(quoted, "A fact"), Some(BOT)),
            None,
            "only the bot's own prompt asks"
        );
        let mut elsewhere = reply(asked.clone(), "A fact");
        elsewhere.external_reply = Some(Box::new(message(42, "")));
        assert_eq!(
            answered_command(&elsewhere, Some(BOT)),
            None,
            "it replies to a message of another chat"
        );
        let answer = message(BOT, "Sure, here is a summary.");
        assert_eq!(answered_command(&reply(answer, "Thanks"), Some(BOT)), None);
        assert_eq!(answered_command(&message(42, "A fact"), Some(BOT)), None);
    }
}
