//! Selection, approval and the blind CLI views exposed to Telegram.
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;

use super::client::{self, Call, Checks};
use super::{ALL, Action, Assignment, Author, Context, Member, Result, Session};

const BAD: &str = "Council didn’t return a complete result. Check the saved session on the Mac.";
const UNAVAILABLE: &str = "Council couldn’t start. Check its setup on the Mac. No automatic retry.";
const QUOTA_MEMORY: Duration = Duration::from_secs(30 * 60);

pub(super) enum Consent {
    Direct,
    Preview,
    Approved(Plan),
}

/// Freeze the selected model and effort as well as the seat names. A
/// participant returning or changing during approval needs a fresh choice.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Plan {
    members: Vec<Member>,
    models: Vec<(String, String)>,
    excluded: Option<Member>,
    missing: Vec<(Member, &'static str)>,
}

impl Plan {
    fn new(checks: &Checks, author: &Author, limited: &BTreeMap<Member, Instant>) -> Self {
        let excluded = match author {
            Author::Model(name) => ALL
                .into_iter()
                .find(|m| checks.get(m).is_some_and(|p| p.matches(name))),
            Author::Chosen(member) => *member,
            _ => None,
        };
        let mut plan = Plan {
            members: Vec::new(),
            models: Vec::new(),
            excluded,
            missing: Vec::new(),
        };
        for member in ALL {
            if Some(member) == excluded {
                continue;
            }
            match checks.get(&member) {
                None => plan.missing.push((member, "missing")),
                Some(check) if !check.ready() => plan.missing.push((member, check.reason())),
                Some(_)
                    if limited
                        .get(&member)
                        .is_some_and(|time| time.elapsed() < QUOTA_MEMORY) =>
                {
                    plan.missing
                        .push((member, "paused or recently rate limited"))
                }
                Some(check) => {
                    plan.members.push(member);
                    plan.models
                        .push((check.model.clone(), check.effort.clone()));
                }
            }
        }
        plan
    }

    fn names(&self) -> String {
        self.members
            .iter()
            .map(|m| m.name())
            .collect::<Vec<_>>()
            .join(", ")
    }

    fn warning(&self) -> String {
        let mut text = String::new();
        if let Some(excluded) = self.excluded {
            text.push_str(&format!(
                "{} wrote the answer and won’t review it.\n",
                excluded.name()
            ));
        }
        for (member, reason) in &self.missing {
            text.push_str(&format!("⚠ {} unavailable ({reason}).\n", member.name()));
        }
        text
    }
}

impl Context {
    pub(super) async fn availability(&self, change: Option<(Member, bool)>) -> Result<()> {
        let checks = self.call(Call::Doctor).await?.checks()?;
        let mut lines = vec!["Council availability · sign-in and isolation checks cannot guarantee quota. A pause applies to new rounds in all rooms for 30 minutes.".to_owned()];
        let mut choices = Vec::new();
        {
            let mut state = self.bridge().state();
            if let Some((member, pause)) = change {
                if pause {
                    state.limited.insert(member, Instant::now());
                } else {
                    state.limited.remove(&member);
                }
            }
            state
                .limited
                .retain(|_, since| since.elapsed() < QUOTA_MEMORY);
            for member in ALL {
                let name = member.name();
                let paused = state.limited.contains_key(&member);
                let label = match checks.get(&member) {
                    None => "missing",
                    Some(check) if !check.ready() => check.reason(),
                    _ if paused => "paused",
                    _ => "ready",
                };
                lines.push(format!("{name} · {label}"));
                let change = if paused { "Unpause" } else { "Pause" };
                choices.push((
                    format!("{change} {name}"),
                    Action::Availability(member, !paused),
                ));
            }
        }
        choices.push(("Done".into(), Action::Cancel));
        self.panel(&lines.join("\n"), choices).await
    }

    pub(super) async fn plan(&self, assignment: Arc<Assignment>, consent: Consent) -> Result<()> {
        let checks = self.call(Call::Doctor).await?.checks()?;
        let plan = Plan::new(&checks, &assignment.author, &self.bridge().state().limited);
        let count = plan.members.len();
        let single = count == 1 && assignment.source.is_some();
        let ready = count >= 2 || single;
        let confirmed = match &consent {
            Consent::Direct => !assignment.draft && plan.missing.is_empty(),
            Consent::Preview => false,
            Consent::Approved(previous) => previous == &plan,
        };
        if ready && confirmed {
            return self.start(assignment, plan).await;
        }
        let mut text = String::new();
        if assignment.draft {
            text.push_str("Proposed brief\n\n");
            text.push_str(&assignment.question);
            text.push_str("\n\n");
        }
        if matches!(consent, Consent::Approved(_)) {
            text.push_str("Availability changed. Please check the new lineup.\n");
        }
        text.push_str(&plan.warning());
        let mut choices = Vec::new();
        if ready {
            let label = if single {
                text.push_str(&format!("Only {} can review this. One named review, no blind comparison or discussion. Council saves review notes on a temporary copy. No edits will be applied.", plan.names()));
                "Request one review".to_owned()
            } else {
                text.push_str(&format!(
                    "Send to {}? This uses {count} subscription calls.",
                    plan.names()
                ));
                format!("Ask {count} members")
            };
            choices.push((label, Action::Start(assignment.clone(), plan)));
        } else {
            text.push_str("Too few members are available. No Council calls made.");
        }
        choices.push(("Check again".into(), Action::Recheck(assignment)));
        choices.push(("Cancel".into(), Action::Cancel));
        self.panel(&text, choices).await
    }

    async fn start(&self, assignment: Arc<Assignment>, plan: Plan) -> Result<()> {
        if let [member] = plan.members.as_slice() {
            self.say(&format!("Single review by {} in progress.", member.name()))
                .await?;
            let result = self.call(Call::Single(&assignment, *member)).await?;
            // Council keeps a record only once the member has answered.
            if result.json["ok"] != true && result.json["id"].is_null() {
                let reason = self
                    .failure(*member, &result.json["error"])
                    .unwrap_or("check its setup on the Mac");
                return self
                    .panel(
                        &format!(
                            "{} couldn’t finish the review ({reason}). Nothing was saved. No automatic retry.",
                            member.name()
                        ),
                        vec![
                            ("Check again".into(), Action::Recheck(assignment)),
                            ("Cancel".into(), Action::Cancel),
                        ],
                    )
                    .await;
            }
            let text = single_review(&result.json, *member)?;
            return self.say(&text).await;
        }
        self.say(&format!(
            "{}Council is asking {} independently. You can keep chatting.",
            plan.warning(),
            plan.names()
        ))
        .await?;
        let output = self.call(Call::Compare(&assignment, &plan.members)).await?;
        let Some(id) = output.id else {
            // A preflight race happens before Council creates the session.
            // Offer a fresh check, never resubmit on our own.
            if output.json["error"]
                .as_str()
                .is_some_and(|e| e.starts_with("preflight failed:"))
            {
                return self
                    .panel(
                        "Council’s final readiness check failed. No calls made.",
                        vec![
                            ("Check again".into(), Action::Recheck(assignment)),
                            ("Cancel".into(), Action::Cancel),
                        ],
                    )
                    .await;
            }
            return Err(UNAVAILABLE);
        };
        let session = Session {
            id,
            members: plan.members,
            discussed: false,
            revealed: false,
        };
        {
            let mut state = self.bridge().state();
            if *self.stop.borrow() {
                return Err(super::EXPIRED);
            }
            state.sessions.push_back((self.scope, session.clone()));
            if state.sessions.len() > 32 {
                state.sessions.pop_front();
            }
        }
        if output.json["ok"] != true {
            return self.incomplete(&session, &output.json).await;
        }
        self.show(&session, false).await
    }

    pub(super) async fn follow_up(&self, action: Action) -> Result<()> {
        match action {
            Action::Show(session) => self.show(&session, false).await,
            Action::Reveal(mut session) => {
                let output = self.call(Call::Reveal(&session)).await?;
                let text = reveal(&output.json, &session)?;
                self.say(&text).await?;
                session.revealed = true;
                self.options(&session).await
            }
            Action::Synthesize(session, by) => {
                if !session.members.contains(&by) {
                    return Err(BAD);
                }
                self.say(&format!("Asking {} for a synthesis.", by.name()))
                    .await?;
                let output = self.call(Call::Synthesize(&session, by)).await?;
                let value = output.json;
                if value["ok"] != true || value["by"] != by.key() {
                    let reason = self
                        .failure(by, &value["error"])
                        .map(|reason| format!(" ({reason})"))
                        .unwrap_or_default();
                    let note = format!("Synthesis unavailable{reason}. Your answers are saved.");
                    return self.retry(&session, &note).await;
                }
                let text = value["text"].as_str().ok_or(BAD)?;
                self.say(&format!(
                    "Synthesis by {} · {}\n\n{text}",
                    by.name(),
                    session.id
                ))
                .await?;
                self.options(&session).await
            }
            Action::Discuss(ref session) | Action::Resume(ref session) => {
                let discuss = matches!(action, Action::Discuss(_));
                let call = if discuss {
                    // A discussion belongs to the original panel. Substituting
                    // another member would disclose all its answers to them.
                    let checks = self.call(Call::Doctor).await?.checks()?;
                    if session
                        .members
                        .iter()
                        .any(|m| !checks.get(m).is_some_and(|p| p.ready()))
                    {
                        return self.retry(session, "A discussion needs the original members. One is unavailable. No calls made.").await;
                    }
                    self.say("Council is discussing the answers.").await?;
                    Call::Discuss(session)
                } else {
                    self.say("Resuming only missing Council replies.").await?;
                    Call::Resume(session)
                };
                let result = self.call(call).await?;
                if result.json["ok"] != true {
                    return self.incomplete(session, &result.json).await;
                }
                if !discuss {
                    let mut state = self.bridge().state();
                    for member in &session.members {
                        state.limited.remove(member);
                    }
                }
                self.show(session, result.json["discussion"] == "complete")
                    .await
            }
            _ => Err(BAD),
        }
    }

    /// Why a member's call failed, if known. One that is out of quota sits
    /// out new rounds for a while.
    fn failure(&self, member: Member, error: &Value) -> Option<&'static str> {
        let reason = error.as_str().and_then(client::reason)?;
        if reason == client::QUOTA {
            self.bridge().state().limited.insert(member, Instant::now());
        }
        Some(reason)
    }

    async fn retry(&self, session: &Session, note: &str) -> Result<()> {
        self.panel(
            note,
            vec![("Show saved answers".into(), Action::Show(session.clone()))],
        )
        .await
    }

    async fn incomplete(&self, session: &Session, value: &Value) -> Result<()> {
        let mut lines = vec![format!("Council {} is incomplete.", session.id)];
        if let Some(rows) = value["participants"].as_array() {
            for row in rows {
                let Some(member) = session.members.iter().find(|m| row["name"] == m.key()) else {
                    continue;
                };
                if row["state"] == "saved" {
                    continue;
                }
                let reason = self.failure(*member, &row["error"]).unwrap_or("not ready");
                lines.push(format!("⚠ {} ({reason})", member.name()));
            }
        }
        lines.push("Council keeps successful replies private until the round is complete. Resume later to request only missing replies.".into());
        self.panel(
            &lines.join("\n"),
            vec![
                (
                    "Resume missing replies".into(),
                    Action::Resume(session.clone()),
                ),
                ("Later".into(), Action::Cancel),
            ],
        )
        .await
    }

    async fn show(&self, session: &Session, discussion_only: bool) -> Result<()> {
        let result = self.call(Call::Show(session)).await?;
        let value = &result.json;
        if value["status"] == "incomplete" {
            return self.incomplete(session, value).await;
        }
        if value["ok"] != true {
            return Err(BAD);
        }
        let status = value["discussion"]["status"].as_str().ok_or(BAD)?;
        let n = session.members.len();
        let mut messages = Vec::new();
        if !discussion_only {
            messages.extend(blind(&value["answers"], "ABC", n, "Answer")?);
        }
        if status == "complete" {
            messages.extend(blind(
                &value["discussion"]["replies"],
                "XYZ",
                n,
                "Reviewer",
            )?);
        }
        if !discussion_only && let Some(syntheses) = value["syntheses"].as_array() {
            for item in syntheses {
                let by = session
                    .members
                    .iter()
                    .find(|m| item["by"] == m.key())
                    .ok_or(BAD)?;
                let text = item["text"].as_str().ok_or(BAD)?;
                messages.push(format!(
                    "Synthesis by {} · {}\n\n{text}",
                    by.name(),
                    session.id
                ));
            }
        }
        for message in messages {
            self.say(&message).await?;
        }
        if status == "incomplete" {
            return self.incomplete(session, value).await;
        }
        let mut session = session.clone();
        session.discussed = status == "complete";
        // A discussion gets its own labels, and Council doesn't say whether
        // it was revealed before or after that. Revealing again is free.
        session.revealed = value["status"] == "revealed" && !session.discussed;
        self.options(&session).await
    }

    async fn options(&self, session: &Session) -> Result<()> {
        let mut choices = Vec::new();
        if !session.discussed {
            choices.push((
                format!("Discuss · {} calls", session.members.len()),
                Action::Discuss(session.clone()),
            ));
        }
        for &by in &session.members {
            choices.push((
                format!("Synthesize · {} · 1 call", by.name()),
                Action::Synthesize(session.clone(), by),
            ));
        }
        if !session.revealed {
            choices.push(("Reveal authors".into(), Action::Reveal(session.clone())));
        }
        self.panel(
            &format!(
                "Council {} · choose another step or leave it here.",
                session.id
            ),
            choices,
        )
        .await
    }
}

fn blind(rows: &Value, labels: &str, count: usize, title: &str) -> Result<Vec<String>> {
    let rows = rows
        .as_array()
        .filter(|rows| rows.len() == count)
        .ok_or(BAD)?;
    labels
        .chars()
        .take(count)
        .map(|label| {
            let row = rows
                .iter()
                .find(|row| row["label"] == label.to_string())
                .ok_or(BAD)?;
            let text = row["text"]
                .as_str()
                .filter(|t| !t.trim().is_empty())
                .ok_or(BAD)?;
            Ok(format!("**{title} {label}**\n\n{text}"))
        })
        .collect()
}

fn reveal(value: &Value, session: &Session) -> Result<String> {
    if value["ok"] != true {
        return Err(BAD);
    }
    let mut lines = vec![format!("Council {} · authors", session.id)];
    for (field, labels) in [("participants", "ABC"), ("reviewers", "XYZ")] {
        if field == "reviewers" && value[field].is_null() {
            continue;
        }
        let rows = value[field]
            .as_array()
            .filter(|rows| rows.len() == session.members.len())
            .ok_or(BAD)?;
        for label in labels.chars().take(rows.len()) {
            let row = rows
                .iter()
                .find(|r| r["label"] == label.to_string())
                .ok_or(BAD)?;
            let member = session
                .members
                .iter()
                .find(|m| row["participant"] == m.key())
                .ok_or(BAD)?;
            let suffix = if row["served_model"] == "unverified" {
                " (model unverified)"
            } else {
                ""
            };
            lines.push(format!("{label} · {}{suffix}", member.name()));
        }
    }
    Ok(lines.join("\n"))
}

fn single_review(value: &Value, member: Member) -> Result<String> {
    let id = value["id"]
        .as_str()
        .filter(|id| id.strip_prefix('p').is_some_and(client::valid_id))
        .ok_or(BAD)?;
    if value["ok"] != true
        || value["status"] != "unchanged"
        || value["by"] != member.key()
        || value["diff"] != ""
        || !value["files"].as_array().is_some_and(Vec::is_empty)
    {
        return Err("The reviewer did not return notes only. No changes were applied.");
    }
    let notes = value["notes"].as_str().ok_or(BAD)?;
    let text = notes.strip_prefix("NO CHANGES").unwrap_or(notes).trim();
    if text.is_empty() {
        return Err(BAD);
    }
    Ok(format!(
        "**Single review by {}** · {id}\n\n{text}",
        member.name()
    ))
}
