//! Confirm one review and deliver its conclusion. Continuations require a new approval.
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;

use super::client::{self, Call, Checks};
use super::view::{Cost, Document, Offer, View, compact};
use super::{ALL, Action, Assignment, Author, Context, Member, Result, Session};

pub(super) const BAD: &str =
    "Council didn’t return a complete result. Check the saved session on the Mac.";
const UNAVAILABLE: &str = "Council couldn’t start. Check its setup on the Mac. No automatic retry.";
const QUOTA_MEMORY: Duration = Duration::from_secs(30 * 60);

/// Freeze the selected model and effort as well as the seat names. A
/// participant returning or changing during approval needs a fresh choice.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Plan {
    members: Vec<Member>,
    models: Vec<(String, String)>,
    excluded: Option<Member>,
    missing: Vec<(Member, &'static str)>,
    estimate: Option<Cost>,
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
            estimate: None,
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
                    plan.missing.push((member, "recently rate limited"))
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
    fn ready(&self, checks: &Checks, offer: Offer) -> bool {
        self.members
            .iter()
            .zip(&self.models)
            .all(|(m, (model, effort))| {
                (offer.synthesis_only && *m != offer.writer)
                    || checks
                        .get(m)
                        .is_some_and(|p| p.ready() && p.model == *model && p.effort == *effort)
            })
    }
}

impl Context {
    pub(super) async fn plan(
        &self,
        assignment: Arc<Assignment>,
        approval: Option<(Plan, Member)>,
    ) -> Result<()> {
        let checks = self.call(Call::Doctor).await?.checks()?;
        let mut plan = Plan::new(&checks, &assignment.author, &self.bridge().state().limited);
        let count = plan.members.len();
        let single = count == 1 && assignment.source.is_some();
        let by = approval.as_ref().map(|(_, by)| *by);
        if count >= 2 {
            // A new session has no cached synthesis. Get one estimate, then
            // recheck it with the chosen writer before making any calls.
            let writer = by
                .filter(|m| plan.members.contains(m))
                .unwrap_or(plan.members[0]);
            let preview = self
                .call(Call::Preview(&assignment, &plan.members, writer))
                .await?;
            plan.estimate = Some(Cost::preview(&preview.json, writer, count)?);
        }
        if let Some((previous, writer)) = &approval
            && previous == &plan
            && plan.members.contains(writer)
        {
            if count >= 2 {
                return self.start(assignment, plan, *writer).await;
            }
            if single {
                return self.single(assignment, *writer).await;
            }
        }

        let mut text = String::new();
        if let Some(heading) = &assignment.draft_heading {
            text.push_str(heading);
            text.push_str("\n\n");
            text.push_str(&assignment.question);
            text.push_str("\n\n");
        }
        if approval.is_some() {
            text.push_str("Availability or the call estimate changed. Check the new plan.\n");
        }
        text.push_str(&plan.warning());
        let mut choices = Vec::new();
        if let Some(cost) = plan.estimate {
            text.push_str(&format!(
                "Review with {} · {cost}.\nChoose who writes the conclusion to start the review.",
                plan.names()
            ));
            for &member in &plan.members {
                choices.push((
                    member.name().to_owned(),
                    Action::Start(assignment.clone(), plan.clone(), member),
                ));
            }
        } else if single {
            text.push_str(&format!(
                "Only {} can review this. One independent review, without comparison or edits.",
                plan.names()
            ));
            choices.push((
                "Request one review · 1 call".into(),
                Action::Start(assignment.clone(), plan.clone(), plan.members[0]),
            ));
        } else {
            text.push_str("Too few members are available. No Council calls made.");
        }
        if !plan.missing.is_empty() {
            choices.push(("Check again".into(), Action::Review(assignment)));
        }
        choices.push(("Cancel".into(), Action::Cancel));
        self.panel(&text, choices).await
    }

    async fn single(&self, assignment: Arc<Assignment>, member: Member) -> Result<()> {
        let result = self.call(Call::Single(&assignment, member)).await?;
        if result.json["ok"] != true && result.json["id"].is_null() {
            let reason = self
                .failure(member, &result.json["error"])
                .unwrap_or("check its setup on the Mac");
            return self
                .panel(
                    &format!(
                        "{} couldn’t finish the review ({reason}). Nothing was saved.",
                        member.name()
                    ),
                    vec![("Check again".into(), Action::Review(assignment))],
                )
                .await;
        }
        let notes = single_review(&result.json, member)?;
        let footer = format!("\n\nSingle review by {}", member.name());
        let (text, clipped) = compact(notes, &footer);
        if clipped {
            self.panel(
                &text,
                vec![("Full review · txt".into(), Action::Notes(notes.into()))],
            )
            .await
        } else {
            self.say(&text).await
        }
    }

    async fn start(&self, assignment: Arc<Assignment>, plan: Plan, writer: Member) -> Result<()> {
        let output = self
            .call(Call::Full(&assignment, &plan.members, writer))
            .await?;
        let Some(id) = output.id else {
            if output.json["error"]
                .as_str()
                .is_some_and(|e| e.starts_with("preflight failed:"))
            {
                return self
                    .panel(
                        "Council’s final readiness check failed. No calls made.",
                        vec![("Check again".into(), Action::Review(assignment))],
                    )
                    .await;
            }
            return Err(UNAVAILABLE);
        };
        let session = Session {
            id,
            members: plan.members,
            models: plan.models,
            writer,
        };
        {
            let mut state = self.bridge().state();
            if *self.stop.borrow() {
                return Err(super::EXPIRED);
            }
            state.sessions.retain(|(scope, _)| *scope != self.scope);
            state.sessions.push_back((self.scope, session.clone()));
            if state.sessions.len() > 32 {
                state.sessions.pop_front();
            }
        }
        self.deliver(&session, &output.json).await
    }

    pub(super) async fn show(&self, session: &Session) -> Result<()> {
        let result = self.call(Call::Show(session)).await?;
        self.present(session, &result.json).await
    }

    pub(super) async fn finish(&self, mut session: Session, offer: Offer) -> Result<()> {
        let checks = self.call(Call::Doctor).await?.checks()?;
        {
            let current = self.call(Call::Show(&session)).await?;
            let view = View::read(&session, &current.json)?;
            let note = if view.offer(offer.writer) != Some(offer) {
                Some("The review or call estimate changed. No calls made.")
            } else if !session.ready(&checks, offer) {
                Some(if offer.synthesis_only {
                    "That writer or its original settings are unavailable. No calls made."
                } else {
                    "The original members or settings are unavailable. No calls made."
                })
            } else {
                None
            };
            if let Some(note) = note {
                let (text, choices) = view.panel(note);
                return self.panel(&text, choices).await;
            }
        }
        if session.writer != offer.writer {
            // Record the approved writer before the call so a lost response
            // can still be recovered through Last Council result.
            let mut state = self.bridge().state();
            if *self.stop.borrow() {
                return Err(super::EXPIRED);
            }
            let (_, saved) = state
                .sessions
                .iter_mut()
                .find(|(scope, s)| *scope == self.scope && s.id == session.id)
                .ok_or(super::EXPIRED)?;
            saved.writer = offer.writer;
            session.writer = offer.writer;
        }
        let result = self.call(Call::Finish(&session)).await?;
        self.deliver(&session, &result.json).await
    }

    async fn deliver(&self, session: &Session, result: &Value) -> Result<()> {
        if result["ok"] == true {
            self.present(session, result).await
        } else {
            self.interrupted(session, result).await
        }
    }

    async fn present(&self, session: &Session, value: &Value) -> Result<()> {
        let (text, choices) = View::read(session, value)?.panel("");
        self.panel(&text, choices).await
    }

    pub(super) async fn download(&self, session: &Session, document: Document) -> Result<()> {
        let text = {
            let result = self.call(Call::Show(session)).await?;
            View::read(session, &result.json)?.document(document)?
        };
        self.document(document.filename(), text).await
    }

    pub(super) async fn document(&self, name: &'static str, text: String) -> Result<()> {
        if !self.current().await {
            return Err(super::EXPIRED);
        }
        let mut stop = self.stop.clone();
        tokio::select! {
            biased;
            _ = stop.changed() => Err(super::EXPIRED),
            result = self.handles.telegram.send_text_document(self.target(), name, text) =>
                result.map_err(|_| "Couldn’t send the file. The review is saved on the Mac."),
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
            &format!("{note}\nSession {}", session.id),
            vec![("Check saved review".into(), Action::Show(session.clone()))],
        )
        .await
    }

    async fn interrupted(&self, session: &Session, value: &Value) -> Result<()> {
        // A workflow error may contain just a stage and a CLI hint. Read
        // the saved view for actual progress, including a failed synthesis.
        // Never disclose which subset was asked to reassess.
        let saved = match self.call(Call::Show(session)).await {
            Ok(output) if output.json["ok"] == true => output.json,
            Ok(_) => return self.retry(session, BAD).await,
            Err(error) => return self.retry(session, error).await,
        };
        let view = View::read(session, &saved)?;
        let reported = value["stage"].as_str();
        let stage = view.incomplete_stage().or(reported);
        let mut note = match stage {
            Some("synthesize") => "⚠ Synthesis unavailable".to_owned(),
            Some(s @ ("answers" | "discussion" | "defense" | "reassessment")) => {
                format!("⚠ Council stopped during {s}")
            }
            _ => "⚠ Council stopped before finishing".to_owned(),
        };
        // Only incomplete initial answers have participant errors in show.
        // A stage-wide diagnostic is never grounds to rest a specific seat.
        let rows = match stage {
            Some("answers") if reported.is_none() || stage == reported => value["participants"]
                .as_array()
                .or_else(|| saved["participants"].as_array()),
            Some("discussion" | "defense") if stage == reported => value["participants"].as_array(),
            _ => None,
        };
        let reason = match stage {
            Some("synthesize") => self.failure(session.writer, &value["error"]),
            Some("answers" | "discussion" | "defense") if stage == reported && rows.is_none() => {
                value["error"].as_str().and_then(client::reason)
            }
            _ => None,
        };
        if let Some(reason) = reason {
            note.push_str(&format!(" ({reason})"));
        }
        note.push_str(". No automatic retry.");
        if let Some(rows) = rows {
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
        let (text, choices) = view.panel(&note);
        self.panel(&text, choices).await
    }
}

fn single_review(value: &Value, member: Member) -> Result<&str> {
    value["id"]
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
    Ok(text)
}
