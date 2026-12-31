//! A single conclusion for Telegram. Only explicit downloads include the
//! blind replies. Never pass through prompts, diagnostics or command hints.
use std::fmt;
use std::fmt::Write as _;

use serde_json::Value;

use super::round::BAD;
use super::{Action, Member, Result, Rows, Session};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Cost {
    calls: u64,
    upper: bool,
}

impl Cost {
    pub fn preview(value: &Value, by: Member, members: usize) -> Result<Self> {
        if value["ok"] != true
            || value["dry_run"] != true
            || value["flow"] != "deep"
            || value["by"] != by.key()
            || !value["id"].is_null()
        {
            return Err(
                "Council couldn’t preview the review. No calls made. Check its version on the Mac.",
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

    pub fn calls(self) -> u64 {
        self.calls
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
    pub fn parse(key: &str) -> Option<Self> {
        STAGES.into_iter().find(|stage| stage.key() == key)
    }

    pub fn doing(self) -> &'static str {
        match self {
            Self::Answers => "everyone answers on their own",
            Self::Discussion => "they check each other’s answers",
            Self::Defense => "they reply to the objections",
            Self::Reassessment => "they reconsider what is still disputed",
        }
    }

    pub fn while_doing(self) -> &'static str {
        match self {
            Self::Answers => " while the reviewers were answering",
            Self::Discussion => " while the reviewers checked each other’s answers",
            Self::Defense => " while the reviewers replied to the objections",
            Self::Reassessment => " while the reviewers reconsidered what was disputed",
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Answers => "answers",
            Self::Discussion => "discussion",
            Self::Defense => "defense",
            Self::Reassessment => "reassessment",
        }
    }

    fn labels(self) -> (&'static str, &'static str) {
        match self {
            Self::Answers => ("ABC", "Answer"),
            Self::Discussion => ("XYZ", "Reviewer"),
            Self::Defense => ("ABC", "Defense"),
            Self::Reassessment => ("XYZ", "Reassessment"),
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
    pub cost: Cost,
    pub synthesis_only: bool,
    pub writer: Member,
}

#[derive(Clone, Copy)]
pub(super) enum Document {
    Synthesis,
    Answers,
    Debate,
}

impl Document {
    pub fn key(self) -> &'static str {
        match self {
            Self::Synthesis => "synthesis",
            Self::Answers => "answers",
            Self::Debate => "debate",
        }
    }

    pub fn parse(key: &str) -> Option<Self> {
        [Self::Synthesis, Self::Answers, Self::Debate]
            .into_iter()
            .find(|which| which.key() == key)
    }

    pub fn filename(self) -> &'static str {
        match self {
            Self::Synthesis => "council-synthesis.txt",
            Self::Answers => "council-answers.txt",
            Self::Debate => "council-debate.txt",
        }
    }
}

pub(super) struct View<'a> {
    session: &'a Session,
    value: &'a Value,
    latest: Option<Stage>,
    incomplete: Option<Stage>,
    replies: Vec<(Stage, char, &'a str)>,
    /// The approved writer's conclusion and the short answer it opens with.
    synthesis: Option<(&'a str, Option<&'a str>)>,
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
            replies: Vec::new(),
            synthesis: None,
        };
        view.read_messages()?;
        Ok(view)
    }

    // Only borrow text. A saved report can be many MiB, including copies
    // of the same text in the structured analysis.
    fn read_messages(&mut self) -> Result<()> {
        let Some(latest) = self.latest else {
            return Ok(());
        };
        let n = self.session.members.len();
        for stage in STAGES {
            if stage > latest {
                break;
            }
            let rows = if stage == Stage::Answers {
                &self.value["answers"]
            } else {
                &self.value[stage.key()]["replies"]
            };
            let rows = rows.as_array().ok_or(BAD)?;
            // Every author responds when defense runs. Only challengers
            // reassess, keeping their discussion labels.
            if rows.is_empty()
                || rows.len() > n
                || (stage != Stage::Reassessment && rows.len() != n)
            {
                return Err(BAD);
            }
            let before = self.replies.len();
            for label in stage.labels().0.chars().take(n) {
                if let Some(row) = rows.iter().find(|r| r["label"] == label.to_string()) {
                    self.replies.push((stage, label, body(row)?));
                }
            }
            if self.replies.len() - before != rows.len() {
                return Err(BAD);
            }
        }

        // A synthesis from a previous round or a different writer is not
        // the approved final result. A damaged review must never look final.
        if self.incomplete.is_none()
            && !matches!(
                self.value["next_step"]["action"].as_str(),
                Some("discuss" | "defend" | "reassess" | "resume" | "retry_truncated")
            )
        {
            for item in array(&self.value["syntheses"]) {
                if item["stage"] == latest.key() && item["by"] == self.session.writer.key() {
                    if self.synthesis.is_some() {
                        return Err(BAD);
                    }
                    let summary = item["summary"].as_str().filter(|s| !s.trim().is_empty());
                    self.synthesis = Some((body(item)?, summary));
                }
            }
        }
        Ok(())
    }

    pub fn finished(&self) -> bool {
        self.synthesis.is_some()
    }

    pub fn incomplete_stage(&self) -> Option<&'static str> {
        self.incomplete.map(Stage::key)
    }

    // Follow only an explicit offer to finish this review. A failed
    // synthesis can also be the only remaining call. Never run CLI hints.
    pub fn offer(&self, writer: Member) -> Option<Offer> {
        if self.synthesis.is_some() || !self.session.members.contains(&writer) {
            return None;
        }
        let next = &self.value["next_step"];
        let synthesis_only = match (next["action"].as_str()?, self.latest, self.incomplete) {
            ("resume", _, Some(_))
            | ("discuss", Some(Stage::Answers), None)
            | ("defend", Some(Stage::Discussion), None)
            | ("reassess", Some(Stage::Defense), None) => false,
            ("synthesize", Some(_), None) if next["calls"] == 1 => true,
            _ => return None,
        };
        let (spec, cost) = if synthesis_only {
            (
                next,
                Cost {
                    calls: 1,
                    upper: false,
                },
            )
        } else {
            let finish = &next["finish"];
            let calls = finish["calls_max"].as_u64()?;
            let first = next["calls"]
                .as_u64()
                .or_else(|| next["calls_max"].as_u64())?;
            if !next["needs"].as_array()?.is_empty() || calls == 0 || calls < first {
                return None;
            }
            (finish, Cost { calls, upper: true })
        };
        let needs = spec["needs"].as_array()?;
        // Change writers only by explicit selection for the last call, and
        // only if Council still asks who should write it.
        if writer != self.session.writer && (!synthesis_only || needs.is_empty()) {
            return None;
        }
        if needs.is_empty() {
            let id = &self.session.id;
            let name = self.session.writer.key();
            let expected = if synthesis_only {
                format!("council synthesize {id} --by {name}")
            } else {
                format!("council run --from {id} --flow deep --by {name}")
            };
            if spec["command"] != expected {
                return None;
            }
        } else if needs.len() != 1 || needs[0] != "by" {
            return None;
        }
        Some(Offer {
            cost,
            synthesis_only,
            writer,
        })
    }

    /// The conclusion or, without one, `note` and the ways to continue.
    /// `order` lists the reviewers who could write it, the best first.
    pub fn panel(&self, note: &str, order: &[Member]) -> (String, Rows) {
        let mut rows: Rows = Vec::new();
        let writer = self.session.writer;
        let id = &self.session.id;
        let file = |label: &str, which| (label.to_owned(), Action::File(which, writer, id.clone()));
        let text = if let Some((full, summary)) = self.synthesis {
            let mut footer = format!("\n\nCouncil · {}", writer.name());
            warnings(self.value, &mut footer);
            // Without the short answer, an excerpt of the whole is the next
            // best thing. Another call would cost more than it's worth.
            let (text, _) = compact(summary.unwrap_or(full), &footer);
            rows.push(vec![file("Full conclusion · file", Document::Synthesis)]);
            text
        } else {
            let mut text = if note.is_empty() {
                "This review isn’t finished.".to_owned()
            } else {
                note.to_owned()
            };
            text.push_str("\n\n");
            let offers: Vec<_> = order.iter().filter_map(|&by| self.offer(by)).collect();
            if offers.iter().any(|offer| offer.synthesis_only) {
                text.push_str("Only the conclusion is missing. Who should write it?");
            } else if !offers.is_empty() {
                let _ = write!(
                    text,
                    "Finished replies are kept, so continuing asks only for the rest. {} writes the conclusion.",
                    writer.name()
                );
            } else if self.value["next_step"]["action"] == "retry_truncated" {
                text.push_str(
                    "A reviewer didn’t see all of the text. Repair the saved review on the Mac.",
                );
            } else {
                text.push_str("It can’t continue from here. Check the saved review on the Mac.");
            }
            for offer in offers {
                let who = if offer.synthesis_only {
                    offer.writer.name()
                } else {
                    "Continue"
                };
                let action = Action::Continue(offer.writer, offer.cost.calls, id.clone());
                rows.push(vec![(format!("{who} · {}", offer.cost), action)]);
            }
            let _ = write!(text, "\nSession {id}");
            warnings(self.value, &mut text);
            text
        };
        let mut files = Vec::new();
        if self.latest.is_some() {
            files.push(file("Answers · file", Document::Answers));
        }
        if self.latest > Some(Stage::Answers) {
            files.push(file("Debate · file", Document::Debate));
        }
        if !files.is_empty() {
            rows.push(files);
        }
        (text, rows)
    }

    pub fn document(&self, which: Document) -> Result<String> {
        if matches!(which, Document::Synthesis) {
            return self.synthesis.map(|(text, _)| text.to_owned()).ok_or(BAD);
        }
        let mut text = String::new();
        for &(stage, label, reply) in &self.replies {
            if stage != Stage::Answers && matches!(which, Document::Answers) {
                break;
            }
            let _ = writeln!(text, "{} {label}\n\n{reply}\n", stage.labels().1);
        }
        if text.is_empty() {
            return Err(BAD);
        }
        Ok(text)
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

// A model may ignore the requested length or form. Keep the opening and closing recommendation, mark the omission and retain the whole
// response for download. Reserve room for warnings and keyboard fallback.
pub(super) fn compact(text: &str, footer: &str) -> (String, bool) {
    let text = text.trim();
    if text.encode_utf16().take(3401).count() <= 3400
        && text.split_whitespace().count() + footer.split_whitespace().count() <= 500
    {
        return (format!("{text}{footer}"), false);
    }
    fn bytes(chars: impl Iterator<Item = char>, mut units: usize, mut words: usize) -> usize {
        let mut len = 0;
        let mut boundary = 0;
        let mut in_word = false;
        for c in chars {
            if c.len_utf16() > units {
                break;
            }
            if c.is_whitespace() {
                boundary = len;
                in_word = false;
            } else if !in_word {
                if words == 0 {
                    break;
                }
                words -= 1;
                in_word = true;
            }
            len += c.len_utf8();
            units -= c.len_utf16();
        }
        if boundary > 0 { boundary } else { len }
    }
    let head = &text[..bytes(text.chars(), 2200, 300)];
    let tail = &text[text.len() - bytes(text.chars().rev(), 1100, 150)..];
    (
        format!(
            "{}\n\n[… excerpt · full text in the file …]\n\n{}{footer}",
            head.trim_end(),
            tail.trim_start()
        ),
        true,
    )
}

fn warnings(value: &Value, text: &mut String) {
    let coverage = &value["coverage"];
    let missing = coverage["discussion"]["missing_positions"]
        .as_u64()
        .unwrap_or_default();
    if missing > 0 {
        let position = if missing == 1 {
            "position"
        } else {
            "positions"
        };
        let _ = write!(
            text,
            "\n⚠ {missing} missing reviewer {position}. Silence doesn’t imply agreement."
        );
    } else if !array(&coverage["warnings"]).is_empty()
        || array(&coverage["answers"])
            .iter()
            .any(|a| a["structure"] == "missing_structure")
    {
        text.push_str("\n⚠ Review coverage may be incomplete.");
    }
    // Historical tallies never change. Prefer the challengers' latest positions.
    if value["reassessment"]["status"] == "complete" {
        let count = array(&value["reassessment"]["evolution"])
            .iter()
            .filter(|row| row["unresolved"] == true)
            .count();
        if count > 0 {
            let _ = write!(text, "\n⚠ Unresolved objections · {count}");
        }
    } else {
        let count = array(&value["discussion"]["tally"])
            .iter()
            .filter(|row| {
                ["dispute", "unsure"]
                    .iter()
                    .any(|k| row[*k].as_u64().is_some_and(|n| n > 0))
            })
            .count();
        if count > 0 {
            let _ = write!(text, "\n⚠ Disputed or uncertain points · {count}");
        }
    }
}
