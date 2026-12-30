//! Selection, approval and the blind CLI views exposed to Telegram.
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;

use super::client::{self, Call, Checks};
use super::view::{Cost, Display, Offer, View};
use super::{ALL, Action, Assignment, Author, Context, Member, Result, Session, Step};

pub(super) const BAD: &str =
    "Council didn’t return a complete result. Check the saved session on the Mac.";
const UNAVAILABLE: &str = "Council couldn’t start. Check its setup on the Mac. No automatic retry.";
const QUOTA_MEMORY: Duration = Duration::from_secs(30 * 60);

pub(super) enum Consent {
    Direct,
    Preview,
    Approved(Plan, Option<Member>),
}

/// Freeze the selected model and effort as well as the seat names. A
/// participant returning or changing during approval needs a fresh choice.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Plan {
    members: Vec<Member>,
    models: Vec<(String, String)>,
    excluded: Option<Member>,
    missing: Vec<(Member, &'static str)>,
    full: Option<Cost>,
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
            full: None,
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

impl Session {
    // Pauses affect new lineups. A continuation always uses the original
    // models, including when retrying a previous quota failure.
    fn ready(&self, checks: &Checks, step: Step) -> bool {
        self.members
            .iter()
            .zip(&self.models)
            .all(|(m, (model, effort))| {
                matches!(step, Step::Synthesize(by) if by != *m)
                    || checks
                        .get(m)
                        .is_some_and(|p| p.ready() && p.model == *model && p.effort == *effort)
            })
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
        let mut plan = Plan::new(&checks, &assignment.author, &self.bridge().state().limited);
        let count = plan.members.len();
        let single = count == 1 && assignment.source.is_some();
        let ready = count >= 2 || single;
        let by = match &consent {
            Consent::Approved(_, by) => *by,
            _ => None,
        };
        if assignment.full && count >= 2 {
            // A fresh run has no cached synthesis. Preview once with any
            // eligible member, then verify the cost with the chosen one.
            let writer = by
                .filter(|m| plan.members.contains(m))
                .unwrap_or(plan.members[0]);
            let preview = self
                .call(Call::Preview(&assignment, &plan.members, writer))
                .await?;
            plan.full = Some(Cost::preview(&preview.json, writer, count)?);
        }
        let confirmed = match &consent {
            Consent::Direct => {
                !assignment.full && !assignment.draft && !single && plan.missing.is_empty()
            }
            Consent::Preview => false,
            Consent::Approved(previous, _) => {
                previous == &plan && by.is_some() == plan.full.is_some()
            }
        };
        if ready && confirmed {
            return self.start(assignment, plan, by).await;
        }
        let mut text = String::new();
        if assignment.draft {
            text.push_str("Proposed brief\n\n");
            text.push_str(&assignment.question);
            text.push_str("\n\n");
        }
        if matches!(consent, Consent::Approved(..)) {
            text.push_str(
                "Availability changed or the call estimate changed. Please check the new plan.\n",
            );
        }
        text.push_str(&plan.warning());
        let mut choices = Vec::new();
        if let Some(cost) = plan.full {
            text.push_str(&format!(
                "Full review with {} · {cost}.\nCouncil will collect answers, discuss them, run defense and reassessment where needed, then summarize. Choose who writes the synthesis to approve the whole review.",
                plan.names()
            ));
            for &member in &plan.members {
                choices.push((
                    format!("Full review · {}", member.name()),
                    Action::Start(assignment.clone(), plan.clone(), Some(member)),
                ));
            }
        } else if ready {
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
            choices.push((label, Action::Start(assignment.clone(), plan, None)));
        } else {
            text.push_str("Too few members are available. No Council calls made.");
        }
        choices.push(("Check again".into(), Action::Recheck(assignment)));
        choices.push(("Cancel".into(), Action::Cancel));
        self.panel(&text, choices).await
    }

    async fn start(
        &self,
        assignment: Arc<Assignment>,
        plan: Plan,
        by: Option<Member>,
    ) -> Result<()> {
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
        let call = if let Some(by) = by {
            self.say(&format!("Starting the full review with {}. {} will write the synthesis. You can keep chatting.", plan.names(), by.name())).await?;
            Call::Full(&assignment, &plan.members, by)
        } else {
            self.say(&format!(
                "{}Council is asking {} independently. You can keep chatting.",
                plan.warning(),
                plan.names()
            ))
            .await?;
            Call::Compare(&assignment, &plan.members)
        };
        let output = self.call(call).await?;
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
            models: plan.models,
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
            return self
                .interrupted(&session, &output.json, Display::All, by)
                .await;
        }
        if by.is_some() {
            return self.present(&session, &output.json, Display::All, "").await;
        }
        self.show(&session, Display::All, "").await
    }

    pub(super) async fn follow_up(&self, action: Action) -> Result<()> {
        match action {
            Action::Show(session) => self.show(&session, Display::All, "").await,
            Action::Options(session) => self.show(&session, Display::Options, "").await,
            Action::Reveal(session) => {
                let output = self.call(Call::Reveal(&session)).await?;
                self.say(&reveal(&output.json, &session)?).await?;
                self.show(&session, Display::Revealed, "").await
            }
            Action::Continue(session, offer) => self.advance(&session, offer).await,
            _ => Err(BAD),
        }
    }

    async fn advance(&self, session: &Session, offer: Offer) -> Result<()> {
        let step = offer.step;
        let cached = offer.saved_synthesis();
        if cached.is_none() {
            let checks = self.call(Call::Doctor).await?.checks()?;
            if !session.ready(&checks, step) {
                return self
                    .retry(
                        session,
                        "The original members or settings are unavailable. No calls made.",
                    )
                    .await;
            }
        }
        {
            let current = self.call(Call::Show(session)).await?;
            let view = View::read(session, &current.json)?;
            if !view.offers().contains(&offer) {
                let (text, choices) = view.menu(
                    "The review or call estimate changed. No calls made. Please choose again.",
                    false,
                );
                return self.panel(&text, choices).await;
            }
            if let Some(by) = cached {
                // A zero-call button must stay free even if the session changed.
                self.synthesis(session, by, view.cached(by).ok_or(BAD)?)
                    .await?;
                let (text, choices) = view.menu("", false);
                return self.panel(&text, choices).await;
            }
        }
        let message = match step {
            Step::Discuss => "Council is discussing the answers.".into(),
            Step::Defend => "The authors are responding to objections.".into(),
            Step::Reassess => {
                "Council is asking the challengers to reassess their objections.".into()
            }
            Step::Resume => "Resuming only missing Council replies.".into(),
            Step::Synthesize(by) => format!("Getting the synthesis by {}.", by.name()),
            Step::Full(by) => format!(
                "Continuing the full review in {}. {} will write the synthesis.",
                session.id,
                by.name()
            ),
        };
        self.say(&message).await?;
        let output = self.call(Call::Continue(session, step)).await?;
        let value = &output.json;
        let display = Display::After(offer.after);
        if let Step::Synthesize(by) = step {
            if value["ok"] != true || value["by"] != by.key() {
                let reason = self
                    .failure(by, &value["error"])
                    .map(|reason| format!(" ({reason})"))
                    .unwrap_or_default();
                let note = format!("Synthesis unavailable{reason}. Your answers are saved.");
                return self.retry(session, &note).await;
            }
            self.synthesis(session, by, value["text"].as_str().ok_or(BAD)?)
                .await?;
            drop(output);
            return self.show(session, Display::Options, "").await;
        }
        if value["ok"] != true {
            let writer = if let Step::Full(by) = step {
                Some(by)
            } else {
                None
            };
            return self.interrupted(session, value, display, writer).await;
        }
        if matches!(step, Step::Full(_)) {
            return self.present(session, value, display, "").await;
        }
        // A reassessment may already contain all the challengers' replies.
        // Release it before reading those replies again in the session view.
        drop(output);
        self.show(session, display, "").await
    }

    async fn synthesis(&self, session: &Session, by: Member, text: &str) -> Result<()> {
        self.say(&format!(
            "Synthesis by {} · {}\n\n{text}",
            by.name(),
            session.id
        ))
        .await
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
            &format!("Council {}\n{note}", session.id),
            vec![("Show saved answers".into(), Action::Show(session.clone()))],
        )
        .await
    }

    async fn interrupted(
        &self,
        session: &Session,
        value: &Value,
        display: Display,
        by: Option<Member>,
    ) -> Result<()> {
        // A workflow error may contain just a stage and a CLI hint. Read
        // the saved view for actual progress, including a failed synthesis.
        // Never disclose which subset was asked to reassess.
        let saved = match self.call(Call::Show(session)).await {
            Ok(output) if output.json["ok"] == true => output.json,
            Ok(_) => return self.retry(session, BAD).await,
            Err(error) => return self.retry(session, error).await,
        };
        let mut note = String::from("⚠ Council stopped before finishing. No automatic retry.");
        if value["stage"] == "synthesize"
            && let Some(by) = by
        {
            self.failure(by, &value["error"]);
            note.push_str(" Synthesis unavailable.");
        } else if value["stage"] != "reassessment"
            && let Some(rows) = value["participants"]
                .as_array()
                .or_else(|| saved["participants"].as_array())
        {
            for member in &session.members {
                if let Some(row) = rows
                    .iter()
                    .find(|r| r["name"] == member.key() && r["state"] != "saved")
                {
                    let reason = self.failure(*member, &row["error"]).unwrap_or("not ready");
                    note.push_str(&format!("\n⚠ {} ({reason})", member.name()));
                }
            }
        }
        self.present(session, &saved, display, &note).await
    }

    async fn show(&self, session: &Session, display: Display, note: &str) -> Result<()> {
        let result = self.call(Call::Show(session)).await?;
        self.present(session, &result.json, display, note).await
    }

    async fn present(
        &self,
        session: &Session,
        value: &Value,
        display: Display,
        note: &str,
    ) -> Result<()> {
        let view = View::read(session, value)?;
        for (title, text) in view.messages(display) {
            self.say(&format!("{title}\n\n{text}")).await?;
        }
        let (text, choices) = view.menu(note, matches!(display, Display::Revealed));
        self.panel(&text, choices).await
    }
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
