//! The choices a bare command offers as buttons under its reply, so a
//! command picked from Telegram's menu, which sends it without arguments,
//! still reaches every setting. Each button stands for the command with its
//! argument; the room's current choice is checked.

use tellm_core::ThinkingLevel;
use tellm_telegram::Button;

use crate::memory::Memory;
use crate::rooms::ChatMode;

/// What precedes a fact's id in a `/forget` button's command, where a typed
/// one has the fact's number.
pub const FACT_ID: &str = "id:";

/// The longest fact shown on a `/forget` button, in characters.
const FACT_LABEL_CHARS: usize = 48;

/// A button for `command`, labelled `label`, checked when it is the room's
/// current choice.
pub fn choice(label: &str, command: &str, checked: bool) -> Button {
    Button {
        label: if checked {
            format!("✓ {label}")
        } else {
            label.to_string()
        },
        data: command.to_string(),
    }
}

/// `/mode chat` and `/mode message`.
pub fn mode(current: ChatMode) -> Vec<Vec<Button>> {
    vec![vec![
        choice("chat", "/mode chat", current == ChatMode::Chat),
        choice("message", "/mode message", current == ChatMode::Message),
    ]]
}

/// What `/mode` explains under its buttons.
pub const MODE_CHOICES: &str = "chat: one conversation, remembered until /new.\n\
message: each message on its own.";

/// `/reasoning default` (naming the model's own level) and each level,
/// three to a row.
pub fn reasoning(current: Option<ThinkingLevel>, model_default: ThinkingLevel) -> Vec<Vec<Button>> {
    let default = format!("default ({})", level_name(model_default));
    let mut buttons = vec![choice(&default, "/reasoning default", current.is_none())];
    for level in [
        ThinkingLevel::Off,
        ThinkingLevel::Low,
        ThinkingLevel::Medium,
        ThinkingLevel::High,
        ThinkingLevel::Max,
    ] {
        let name = level_name(level);
        buttons.push(choice(
            name,
            &format!("/reasoning {name}"),
            current == Some(level),
        ));
    }
    buttons.chunks(3).map(<[Button]>::to_vec).collect()
}

/// The argument naming a reasoning level.
pub fn level_name(level: ThinkingLevel) -> &'static str {
    match level {
        ThinkingLevel::Off => "off",
        ThinkingLevel::Low => "low",
        ThinkingLevel::Medium => "medium",
        ThinkingLevel::High => "high",
        ThinkingLevel::Max => "max",
    }
}

/// The button under `/role`'s prompt when a role is set.
pub fn clear_role() -> Vec<Vec<Button>> {
    vec![vec![choice("Clear role", "/role clear", false)]]
}

/// The buttons under tellm's offer to summarize a chat that reached its
/// budget. They are the only buttons for these commands, so a press of one
/// is always an answer to the offer.
pub fn summary_offer() -> Vec<Vec<Button>> {
    vec![vec![
        choice("Summarize", "/summary", false),
        choice("New chat", "/new", false),
        choice(
            "Keep going",
            &format!("/summary {}", crate::summary::LATER),
            false,
        ),
    ]]
}

/// The buttons under tellm's question about a message that has no room in the
/// chat. Like those of an offer, they are the only ones for these commands.
pub fn full_chat(can_summarize: bool) -> Vec<Vec<Button>> {
    let summarize = can_summarize.then(|| choice("Summarize and answer", "/summary", false));
    let not_now = format!("/summary {}", crate::summary::LATER);
    summarize
        .into_iter()
        .chain([
            choice("Answer in a new chat", "/new answer", false),
            choice("Don't send it", &not_now, false),
        ])
        .map(|button| vec![button])
        .collect()
}

/// The one button under `/cost`: turn the cost line the other way.
pub fn cost(shown: bool) -> Vec<Vec<Button>> {
    let button = if shown {
        choice("Hide the cost line", "/cost off", false)
    } else {
        choice("Show the cost line", "/cost on", false)
    };
    vec![vec![button]]
}

/// The one button under `/memory`: use memory here or stop.
pub fn memory(enabled_here: bool) -> Vec<Vec<Button>> {
    let button = if enabled_here {
        choice("Stop using memory here", "/memory off", false)
    } else {
        choice("Use memory here", "/memory on", false)
    };
    vec![vec![button]]
}

/// A button per saved fact, one to a row, each showing its number and the
/// start of the fact. It names the fact itself: the numbers shift with every
/// fact that is removed.
pub fn forget(memory: &Memory) -> Vec<Vec<Button>> {
    memory
        .facts()
        .iter()
        .enumerate()
        .map(|(index, fact)| {
            let label = format!("{}. {}", index + 1, cut(fact, FACT_LABEL_CHARS));
            let command = format!("/forget {FACT_ID}{}", memory.fact_id(fact));
            vec![choice(&label, &command, false)]
        })
        .collect()
}

/// The first `max` characters of `text`, ending in "…" when cut.
pub fn cut(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut cut: String = text.chars().take(max.saturating_sub(1)).collect();
    cut.push('…');
    cut
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(rows: &[Vec<Button>]) -> Vec<Vec<&str>> {
        rows.iter()
            .map(|row| row.iter().map(|button| button.label.as_str()).collect())
            .collect()
    }

    #[test]
    fn the_current_mode_is_checked() {
        let rows = mode(ChatMode::Message);
        assert_eq!(labels(&rows), [["chat", "✓ message"]]);
        assert_eq!(rows[0][0].data, "/mode chat");
        assert_eq!(rows[0][1].data, "/mode message");
    }

    #[test]
    fn reasoning_offers_the_default_and_each_level_three_to_a_row() {
        let rows = reasoning(None, ThinkingLevel::High);
        assert_eq!(
            labels(&rows),
            [
                vec!["✓ default (high)", "off", "low"],
                vec!["medium", "high", "max"],
            ]
        );
        assert_eq!(rows[0][0].data, "/reasoning default");
        assert_eq!(rows[1][2].data, "/reasoning max");

        let rows = reasoning(Some(ThinkingLevel::Low), ThinkingLevel::High);
        assert_eq!(labels(&rows)[0], ["default (high)", "off", "✓ low"]);
    }

    #[test]
    fn cost_and_memory_offer_the_other_setting() {
        assert_eq!(cost(true)[0][0].data, "/cost off");
        assert_eq!(cost(false)[0][0].data, "/cost on");
        assert_eq!(memory(true)[0][0].data, "/memory off");
        assert_eq!(memory(false)[0][0].data, "/memory on");
    }

    #[test]
    fn forget_numbers_and_names_each_fact_and_cuts_long_ones() {
        let long = "a".repeat(60);
        let memory = Memory::parse(&format!("- Prefers metric units\n- {long}\n"));
        let rows = forget(&memory);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0][0].label, "1. Prefers metric units");
        assert_eq!(rows[1][0].label, format!("2. {}…", "a".repeat(47)));
        for (row, fact) in rows.iter().zip(["Prefers metric units", &long]) {
            let data = format!("/forget id:{}", memory.fact_id(fact));
            assert_eq!(row[0].data, data);
            assert!(data.len() <= tellm_telegram::MAX_BUTTON_DATA);
        }
    }
}
