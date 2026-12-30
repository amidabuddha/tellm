//! Translate Council's public session view into blind messages and a
//! single-use menu. A recommendation describes an offer, never a command
//! line to run. No prompts, error strings or paths are part of the view.
use std::fmt;

use serde_json::Value;

use super::round::BAD;
use super::{Action, Member, Result, Session, Step};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Cost {
    calls: u64,
    upper: bool,
}

impl Cost {
    fn exact(calls: usize) -> Self {
        Self {
            calls: calls as u64,
            upper: false,
        }
    }

    pub fn preview(value: &Value, by: Member, members: usize) -> Result<Self> {
        if value["ok"] != true
            || value["dry_run"] != true
            || value["flow"] != "deep"
            || value["by"] != by.key()
            || !value["id"].is_null()
        {
            return Err(
                "Council couldn’t preview a full review. No calls made. Check its version on the Mac.",
            );
        }
        let calls = value["calls"]
            .as_u64()
            .filter(|n| *n >= members as u64)
            .ok_or(BAD)?;
        Ok(Self {
            calls,
            upper: value["upper_bound"].as_bool().ok_or(BAD)?,
        })
    }

    fn from_step(value: &Value) -> Option<Self> {
        match (value["calls"].as_u64(), value["calls_max"].as_u64()) {
            (Some(calls), None) => Some(Self {
                calls,
                upper: false,
            }),
            (None, Some(calls)) => Some(Self { calls, upper: true }),
            _ => None,
        }
    }
}

impl fmt::Display for Cost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let prefix = if self.upper { "up to " } else { "" };
        let unit = if self.calls == 1 { "call" } else { "calls" };
        write!(f, "{prefix}{} {unit}", self.calls)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum Stage {
    Answers,
    Discussion,
    Defense,
    Reassessment,
}

impl Stage {
    fn key(self) -> &'static str {
        match self {
            Self::Answers => "answers",
            Self::Discussion => "discussion",
            Self::Defense => "defense",
            Self::Reassessment => "reassessment",
        }
    }
}

const STAGES: [Stage; 4] = [
    Stage::Answers,
    Stage::Discussion,
    Stage::Defense,
    Stage::Reassessment,
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Offer {
    pub step: Step,
    pub after: Option<Stage>,
    cost: Cost,
    suggested: bool,
}

impl Offer {
    pub fn saved_synthesis(self) -> Option<Member> {
        match self.step {
            Step::Synthesize(by) if self.cost.calls == 0 => Some(by),
            _ => None,
        }
    }

    fn label(self) -> String {
        let name = match self.step {
            Step::Discuss => "Discuss".into(),
            Step::Defend => "Defend".into(),
            Step::Reassess => "Reassess".into(),
            Step::Resume => "Resume missing replies".into(),
            Step::Synthesize(by) => format!("Synthesize · {}", by.name()),
            Step::Full(by) => format!("Full review · {}", by.name()),
        };
        let prefix = if self.suggested { "Yes · " } else { "" };
        format!("{prefix}{name} · {}", self.cost)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Display {
    All,
    After(Option<Stage>),
    Options,
    Revealed,
}

pub(super) struct View<'a> {
    session: &'a Session,
    value: &'a Value,
    latest: Option<Stage>,
    incomplete: Option<Stage>,
    messages: Vec<(Option<Stage>, String, &'a str)>,
}

impl<'a> View<'a> {
    pub fn read(session: &'a Session, value: &'a Value) -> Result<Self> {
        if value["ok"] != true || value["id"] != session.id {
            return Err(BAD);
        }
        let (mut latest, mut incomplete) = match value["status"].as_str() {
            Some("complete" | "revealed") => (Some(Stage::Answers), None),
            Some("incomplete") => (None, Some(Stage::Answers)),
            _ => return Err(BAD),
        };
        for stage in STAGES.into_iter().skip(1) {
            let round = &value[stage.key()];
            if round.is_null() && (latest.is_none() || stage > Stage::Discussion) {
                // Incomplete answers, or a CLI predating the extra stages.
                break;
            }
            match round["status"].as_str() {
                Some("complete") if incomplete.is_none() => latest = Some(stage),
                Some("incomplete") if incomplete.is_none() => incomplete = Some(stage),
                Some("none" | "skipped") => break,
                _ => return Err(BAD),
            }
        }
        let mut view = Self {
            session,
            value,
            latest,
            incomplete,
            messages: Vec::new(),
        };
        view.read_messages()?;
        Ok(view)
    }

    // Only borrow the text. A full show can be many MiB, and the same
    // answer may appear again inside Council's structured analysis.
    fn read_messages(&mut self) -> Result<()> {
        let Some(latest) = self.latest else {
            return Ok(());
        };
        let messages = &mut self.messages;
        let n = self.session.members.len();
        for stage in STAGES {
            if stage > latest {
                break;
            }
            let (labels, title) = match stage {
                Stage::Answers => ("ABC", "Answer"),
                Stage::Discussion => ("XYZ", "Reviewer"),
                Stage::Defense => ("ABC", "Defense"),
                Stage::Reassessment => ("XYZ", "Reassessment"),
            };
            let rows = if stage == Stage::Answers {
                &self.value["answers"]
            } else {
                &self.value[stage.key()]["replies"]
            };
            let rows = rows.as_array().ok_or(BAD)?;
            // Only challengers reassess. They keep their discussion labels,
            // so the entire round can consist of just Y or Z.
            if rows.is_empty()
                || rows.len() > n
                || (stage != Stage::Reassessment && rows.len() != n)
            {
                return Err(BAD);
            }
            let before = messages.len();
            for label in labels.chars().take(n) {
                if let Some(row) = rows.iter().find(|r| r["label"] == label.to_string()) {
                    messages.push((Some(stage), format!("**{title} {label}**"), body(row)?));
                }
            }
            if messages.len() - before != rows.len() {
                return Err(BAD);
            }
        }
        let syntheses = array(&self.value["syntheses"]);
        if syntheses.len() > STAGES.len() * n {
            return Err(BAD);
        }
        for item in syntheses {
            let stage = STAGES.into_iter().find(|s| item["stage"] == s.key());
            if stage > self.latest {
                return Err(BAD);
            }
            let by = self
                .session
                .members
                .iter()
                .find(|m| item["by"] == m.key())
                .ok_or(BAD)?;
            let when = stage
                .map(|s| format!(" after {}", s.key()))
                .unwrap_or_default();
            messages.push((
                stage,
                format!("Synthesis by {}{when} · {}", by.name(), self.session.id),
                body(item)?,
            ));
        }
        Ok(())
    }

    pub fn messages(&self, display: Display) -> impl Iterator<Item = (&str, &str)> {
        self.messages
            .iter()
            .filter(move |(stage, ..)| match display {
                Display::All => true,
                Display::After(previous) => *stage > previous,
                Display::Options | Display::Revealed => false,
            })
            .map(|(_, title, text)| (title.as_str(), *text))
    }

    // Whitelist the actions this bridge supports. Council decides what
    // should happen and who needs to reply, including whether to skip a
    // stage. Never infer that decision from the objections or their text.
    fn recommendation(&self) -> Option<(Vec<Step>, Cost)> {
        let next = &self.value["next_step"];
        let cost = Cost::from_step(next)?;
        let action = next["action"].as_str()?;
        if action == "synthesize" && self.incomplete.is_none() && cost.calls == 1 {
            let writers = self.writers(next, false);
            return Some((writers.into_iter().map(Step::Synthesize).collect(), cost));
        }
        if !next["needs"].as_array()?.is_empty() || (cost.calls == 0 && action != "resume") {
            return None;
        }
        let step = match (action, self.latest, self.incomplete) {
            ("resume", _, Some(_)) => Step::Resume,
            ("discuss", Some(Stage::Answers), None) => Step::Discuss,
            ("defend", Some(Stage::Discussion), None) => Step::Defend,
            ("reassess", Some(Stage::Defense), None) => Step::Reassess,
            _ => return None,
        };
        Some((vec![step], cost))
    }

    /// Build the same offers when issuing and when redeeming a button.
    /// The CLI can advance a session outside Telegram while a panel is open.
    pub fn offers(&self) -> Vec<Offer> {
        let mut offers = Vec::new();
        let offer = |step, cost, suggested| Offer {
            step,
            cost,
            suggested,
            after: self.latest,
        };
        let next = &self.value["next_step"];
        if next.is_null() {
            // Compatibility with the original compare/discuss CLI only.
            let count = self.session.members.len();
            if self.incomplete.is_some() {
                offers.push(offer(
                    Step::Resume,
                    Cost {
                        calls: count as u64,
                        upper: true,
                    },
                    false,
                ));
            } else if self.latest == Some(Stage::Answers) {
                offers.push(offer(Step::Discuss, Cost::exact(count), false));
            }
        } else if let Some((steps, cost)) = self.recommendation() {
            offers.extend(steps.into_iter().map(|step| offer(step, cost, true)));
            let finish = &next["finish"];
            if !offers.is_empty()
                && let Some(calls) = finish["calls_max"]
                    .as_u64()
                    .filter(|n| *n >= cost.calls && *n > 0)
            {
                let bound = Cost { calls, upper: true };
                for by in self.writers(finish, true) {
                    offers.push(offer(Step::Full(by), bound, false));
                }
            }
        }
        if self.incomplete.is_none() && next["action"] != "start_over" {
            for &by in &self.session.members {
                let step = Step::Synthesize(by);
                if !offers.iter().any(|o| o.step == step) {
                    let cost = Cost::exact(usize::from(self.cached(by).is_none()));
                    offers.push(offer(step, cost, false));
                }
            }
        }
        offers
    }

    pub fn cached(&self, by: Member) -> Option<&'a str> {
        let stage = self.latest?.key();
        array(&self.value["syntheses"])
            .iter()
            .find(|s| s["by"] == by.key() && s["stage"] == stage)
            .and_then(|s| body(s).ok())
    }

    pub fn menu(&self, note: &str, revealed: bool) -> (String, Vec<(String, Action)>) {
        let mut lines = vec![format!("Council {}", self.session.id)];
        if !note.is_empty() {
            lines.push(note.to_owned());
        }
        if let Some(stage) = self.incomplete {
            lines.push(format!(
                "⚠ Incomplete {}. Council keeps this round’s replies private until it finishes.",
                stage.key()
            ));
        }
        warnings(self.value, &mut lines);
        let offers = self.offers();
        let next = &self.value["next_step"];
        let terminal = matches!(
            next["action"].as_str(),
            Some("done" | "decide" | "start_over")
        );
        if terminal || offers.iter().any(|o| o.suggested) {
            if let Some(reason) = next["reason"].as_str() {
                // Terminal advice can mention drafting a local change.
                // Telegram offers no writing or apply operation.
                let reason = reason
                    .split(" To draft a change:")
                    .next()
                    .unwrap_or_default();
                lines.push(crate::buttons::cut(reason, 480));
            }
            if !terminal && let Some(question) = next["question"].as_str() {
                lines.push(crate::buttons::cut(question, 260));
            }
            match next["action"].as_str() {
                Some("start_over") => {
                    lines.push("Send a new /council request to start over.".into())
                }
                Some("decide") => {
                    lines.push("Decide which points you accept. No further calls required.".into())
                }
                Some("done") => lines.push("No further calls recommended.".into()),
                _ => (),
            }
            if let Some(finish) = offers.iter().find(|o| matches!(o.step, Step::Full(_))) {
                lines.push(format!("Full review · {} to finish this session, including synthesis. Choose who writes it.", finish.cost));
            }
        } else if !next.is_null() {
            lines.push("Council’s recommendation is unavailable in Telegram.".into());
        }
        let mut choices: Vec<_> = offers
            .into_iter()
            .map(|offer| (offer.label(), Action::Continue(self.session.clone(), offer)))
            .collect();
        // Discussion has separate labels even when answers were revealed.
        if self.incomplete.is_none()
            && !revealed
            && (self.value["status"] != "revealed" || self.latest > Some(Stage::Answers))
        {
            choices.push((
                "Reveal authors".into(),
                Action::Reveal(self.session.clone()),
            ));
        }
        if self.incomplete.is_some() || choices.is_empty() {
            choices.push(("Later".into(), Action::Cancel));
        }
        (lines.join("\n"), choices)
    }

    fn writers(&self, step: &Value, full: bool) -> Vec<Member> {
        // Council puts a previously chosen name only in its command hint.
        // Match a whole known template, never split or execute CLI text.
        let Some(needs) = step["needs"].as_array() else {
            return Vec::new();
        };
        if needs.len() == 1 && needs[0] == "by" {
            return self.session.members.clone();
        }
        if !needs.is_empty() {
            return Vec::new();
        }
        self.session
            .members
            .iter()
            .copied()
            .filter(|m| {
                let command = if full {
                    format!(
                        "council run --from {} --flow deep --by {}",
                        self.session.id,
                        m.key()
                    )
                } else {
                    format!("council synthesize {} --by {}", self.session.id, m.key())
                };
                step["command"] == command
            })
            .collect()
    }
}

fn array(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or_default()
}

fn body(row: &Value) -> Result<&str> {
    row["text"]
        .as_str()
        .filter(|t| !t.trim().is_empty())
        .ok_or(BAD)
}

fn warnings(value: &Value, lines: &mut Vec<String>) {
    let coverage = &value["coverage"];
    let missing = coverage["discussion"]["missing_positions"]
        .as_u64()
        .unwrap_or_default();
    if missing > 0 {
        let unit = if missing == 1 {
            "position"
        } else {
            "positions"
        };
        lines.push(format!("⚠ Incomplete coverage · {missing} missing reviewer {unit}. Skipped points do not imply agreement."));
    }
    let warnings = array(&coverage["warnings"]);
    if !warnings.is_empty()
        || array(&coverage["answers"])
            .iter()
            .any(|a| a["structure"] == "missing_structure")
    {
        if missing == 0 {
            lines.push("⚠ Coverage may be incomplete.".into());
        }
        for warning in warnings.iter().take(3) {
            if let Some(message) = warning["message"].as_str() {
                lines.push(crate::buttons::cut(message, 110));
            }
        }
        if warnings.len() > 3 {
            lines.push(format!("{} more coverage warnings.", warnings.len() - 3));
        }
    }

    // Tallies are historical once Council has reassessed. Only Council's
    // evolution records say which objections are still open.
    let reassessed = value["reassessment"]["status"] == "complete";
    let rows = if reassessed {
        &value["reassessment"]["evolution"]
    } else {
        &value["discussion"]["tally"]
    };
    let mut ids = Vec::new();
    let mut count = 0;
    for row in array(rows) {
        let open = if reassessed {
            row["unresolved"] == true
        } else {
            ["dispute", "unsure"]
                .iter()
                .any(|k| row[*k].as_u64().is_some_and(|n| n > 0))
        };
        if open {
            count += 1;
            if ids.len() < 8
                && let Some(id) = row["claim"].as_str()
                && id.len() <= 16
                && id.starts_with(['A', 'B', 'C'])
                && id[1..].bytes().all(|b| b.is_ascii_digit())
                && !ids.contains(&id)
            {
                ids.push(id);
            }
        }
    }
    if count > 0 {
        let what = if reassessed {
            "Unresolved objections"
        } else {
            "Disputed or uncertain points"
        };
        let points = if ids.is_empty() {
            String::new()
        } else {
            format!(" ({})", ids.join(", "))
        };
        lines.push(format!("⚠ {what} · {count}{points}"));
    }
}
