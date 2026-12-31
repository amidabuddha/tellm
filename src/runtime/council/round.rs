//! Plan and approve one review, continue a saved one and reopen its result.
use std::sync::Arc;
use std::time::Duration;

use super::client::{self, Call, Checks};
use super::saved::{Kind, Run, Saved, now};
use super::view::{Cost, Document, Offer, View};
use super::{
    ALL, Action, Assignment, Author, Context, DROPPED, Member, RUNNING, Result, Rows, Session,
    follow, remove_buttons,
};
use crate::buttons;

pub(super) const BAD: &str =
    "Council didn’t return a complete result. Check the saved session on the Mac.";
const CHECKING: &str = "Checking the reviewers…";
const GONE: &str = "tellm no longer knows this review. Council still has it on the Mac.";
const CHANGED: &str = "Something changed since you saw the plan. Please check it again.";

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
    fn new(checks: &Checks, author: &Author, saved: &Saved) -> Self {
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
                None => plan.missing.push((member, "not set up")),
                Some(check) if !check.ready() => plan.missing.push((member, check.reason())),
                Some(_) if saved.rests(member) => {
                    plan.missing.push((member, "usage limit reached recently"))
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
        let names: Vec<_> = self.members.iter().map(|m| m.name()).collect();
        match names.split_last() {
            Some((last, [])) => (*last).to_owned(),
            Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
            None => String::new(),
        }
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

impl Assignment {
    /// One line that tells this review from others.
    fn title(&self) -> String {
        let words: Vec<_> = self.about.split_whitespace().collect();
        buttons::cut(&words.join(" "), 80)
    }
}

impl Context {
    pub(super) async fn plan(
        &mut self,
        assignment: Arc<Assignment>,
        approval: Option<(Plan, Member)>,
    ) -> Result<()> {
        if self.bridge().state().saved.run.is_some() {
            return Err(RUNNING);
        }
        self.show(CHECKING, vec![]).await?;
        let checks = client::checks(&self.call(Call::Doctor).await?)?;
        let (mut plan, last_writer) = {
            let state = self.bridge().state();
            let plan = Plan::new(&checks, &assignment.author, &state.saved);
            (plan, state.saved.writer)
        };
        let count = plan.members.len();
        let writer = approval
            .as_ref()
            .map(|(_, by)| *by)
            .or(last_writer)
            .filter(|by| plan.members.contains(by))
            .or(plan.members.first().copied());
        if let Some(writer) = writer.filter(|_| count >= 2) {
            // A new session has no cached synthesis. Get one estimate, then
            // recheck it before making any calls.
            let preview = self
                .call(Call::Preview(&assignment, &plan.members, writer))
                .await?;
            plan.estimate = Some(Cost::preview(&preview, writer, count)?);
        }
        let changed = match approval {
            Some((approved, by)) if approved == plan && writer == Some(by) => {
                return self.start(&assignment, plan, by);
            }
            approval => approval.is_some(),
        };
        let Some(writer) = writer.filter(|_| count >= 2 || assignment.source.is_some()) else {
            let who = if count == 0 {
                "Nobody".into()
            } else {
                format!("Only {}", plan.names())
            };
            let text = format!(
                "{}{who} can take part, and Council needs at least two. Nothing was sent.",
                absent(&plan)
            );
            let rows = vec![vec![
                ("Check again".into(), Action::Review(assignment)),
                ("Cancel".into(), Action::Cancel),
            ]];
            return self.show(&text, rows).await;
        };
        let note = if changed { CHANGED } else { "" };
        self.screen(assignment, plan, writer, note).await
    }

    /// What will happen and the one button that lets it happen.
    pub(super) async fn screen(
        &mut self,
        assignment: Arc<Assignment>,
        plan: Plan,
        writer: Member,
        note: &str,
    ) -> Result<()> {
        let mut text = String::new();
        for part in [note, assignment.draft.as_deref().unwrap_or_default()] {
            if !part.is_empty() {
                text.push_str(part);
                text.push_str("\n\n");
            }
        }
        text.push_str(&if assignment.draft.is_some() {
            assignment.question.clone()
        } else {
            buttons::cut(&assignment.about, 600)
        });
        text.push_str("\n\n");
        text.push_str(&absent(&plan));

        let mut rows: Rows = Vec::new();
        let start = Action::Start(assignment.clone(), plan.clone(), writer);
        if let Some(cost) = plan.estimate {
            text.push_str(&format!(
                "{} answer on their own and check each other. {} writes the conclusion.\n\nThis takes {cost}. {}",
                plan.names(),
                writer.name(),
                self.bridge().state().saved.usual_time(),
            ));
            rows.push(vec![("Start review".into(), start)]);
            rows.push(
                plan.members
                    .iter()
                    .map(|&by| {
                        let mark = if by == writer { "✓ " } else { "" };
                        (
                            format!("{mark}{}", by.name()),
                            Action::Writer(assignment.clone(), plan.clone(), by),
                        )
                    })
                    .collect(),
            );
        } else {
            text.push_str(&format!(
                "Only {} can review this, so there is nothing to compare it with. This takes 1 call.",
                writer.name()
            ));
            rows.push(vec![("Start review by one".into(), start)]);
        }
        let mut last = vec![("Cancel".into(), Action::Cancel)];
        if !plan.missing.is_empty() {
            last.insert(0, ("Check again".into(), Action::Review(assignment)));
        }
        rows.push(last);
        self.show(&text, rows).await
    }

    fn start(&self, assignment: &Assignment, plan: Plan, writer: Member) -> Result<()> {
        let one = plan.members.len() == 1;
        let (kind, args, question) = if one {
            // Council's one-participant command supports notes without
            // edits. Only the temporary copy can be a proposal target.
            let args = ["propose", "-", "--by", writer.key()].map(str::to_owned);
            let question = format!(
                "{}\nThis is a read-only review. Do not edit the source. Use the NO CHANGES format and put your independent review in the explanation. Lead with your conclusion, recommendation, reasoning and any important uncertainty. Use the user’s language and plain text, at most 500 words and 3000 characters.",
                assignment.question
            );
            (Kind::Single, args.to_vec(), question)
        } else {
            (
                Kind::Full,
                client::review_args(&plan.members, writer),
                assignment.question.clone(),
            )
        };
        let session = Session {
            id: String::new(),
            members: plan.members,
            models: plan.models,
            writer,
        };
        self.launch(
            kind,
            assignment.title(),
            session,
            &args,
            &question,
            assignment.source.as_deref(),
        )
    }

    /// Starts the approved calls. From here the review runs without tellm.
    fn launch(
        &self,
        kind: Kind,
        title: String,
        session: Session,
        args: &[String],
        question: &str,
        source: Option<&str>,
    ) -> Result<()> {
        let bridge = self.bridge();
        let settings = bridge.settings.as_ref().ok_or(DROPPED)?;
        let mut state = bridge.state();
        if *self.stop.borrow() {
            return Err(DROPPED);
        }
        if state.saved.run.is_some() {
            return Err(RUNNING);
        }
        let started = now();
        let pid = bridge
            .files()
            .launch(&settings.binary, args, question, source)
            .map_err(|error| {
                log::error!(target: "tellm::council", "starting Council failed error=\"{error}\"");
                "Council couldn’t start, so nothing was spent. Check its setup on the Mac."
            })?;
        if kind != Kind::Single {
            state.saved.writer = Some(session.writer);
        }
        state.asking = false;
        state.asked = false;
        state.watched = Duration::ZERO;
        state.saved.run = Some(Run {
            scope: self.scope,
            kind,
            title,
            session,
            pid,
            started,
            message: self.message,
            stopped: None,
            late: None,
            quiet: false,
        });
        state.saved.store(&bridge.dir);
        state.follower = Some(tokio::spawn(follow::follow(self.handles.clone())));
        Ok(())
    }

    fn known(&self, id: &str) -> Result<(String, Session)> {
        let state = self.bridge().state();
        let review = state.saved.review(self.scope, id).ok_or(GONE)?;
        Ok((review.title.clone(), review.session.clone()))
    }

    /// Finishes a saved review after a press on the price shown for it.
    pub(super) async fn resume(&mut self, writer: Member, calls: u64, id: &str) -> Result<()> {
        let (title, mut session) = self.known(id)?;
        if self.bridge().state().saved.run.is_some() {
            return Err(RUNNING);
        }
        // The pressed button goes once something replaced it, not before.
        let pressed = self.reply_to;
        self.show(CHECKING, vec![]).await?;
        let checks = client::checks(&self.call(Call::Doctor).await?)?;
        let current = self.call(Call::Show(&session)).await?;
        let view = View::read(&session, &current)?;
        let note = match view.offer(writer) {
            Some(offer) if offer.cost.calls() != calls => CHANGED,
            Some(offer) if session.ready(&checks, offer) => {
                drop(view);
                session.writer = writer;
                let args = ["run", "--from", id, "--flow", "deep", "--by", writer.key()];
                let args = args.map(str::to_owned);
                self.launch(Kind::Continued, title, session, &args, "", None)?;
                self.retire(pressed).await;
                return Ok(());
            }
            Some(offer) if offer.synthesis_only => {
                "This reviewer isn’t ready, or its model changed since the review began. Nothing was spent."
            }
            Some(_) => {
                "The original reviewers aren’t all ready, or a model changed since the review began. Nothing was spent."
            }
            None => "This review can’t continue that way any more. Nothing was spent.",
        };
        let order = self.bridge().state().saved.order(&session.members);
        let (text, rows) = view.panel(note, &order);
        self.show(&text, rows).await?;
        self.retire(pressed).await;
        Ok(())
    }

    async fn retire(&self, message: Option<i64>) {
        if let Some(id) = message {
            remove_buttons(self.scope.chat, id, &self.handles).await;
        }
    }

    pub(super) async fn open(&mut self, id: &str) -> Result<()> {
        let (_, session) = self.known(id)?;
        let value = self.call(Call::Show(&session)).await?;
        let order = self.bridge().state().saved.order(&session.members);
        let (text, rows) = View::read(&session, &value)?.panel("", &order);
        self.show(&text, rows).await
    }

    pub(super) async fn download(&self, which: Document, by: Member, id: &str) -> Result<()> {
        let (_, mut session) = self.known(id)?;
        if !session.members.contains(&by) {
            return Err(GONE);
        }
        session.writer = by;
        let value = self.call(Call::Show(&session)).await?;
        let text = View::read(&session, &value)?.document(which)?;
        self.document(which.filename(), text).await
    }

    pub(super) async fn document(&self, name: &'static str, text: String) -> Result<()> {
        if !self.current().await {
            return Err(DROPPED);
        }
        let target = tellm_telegram::Target {
            chat_id: self.scope.chat,
            reply_to: self.reply_to,
        };
        self.handles
            .telegram
            .send_text_document(target, name, text)
            .await
            .map_err(|_| "Couldn’t send the file. The review is saved on the Mac.")
    }
}

fn absent(plan: &Plan) -> String {
    let mut text = String::new();
    if let Some(author) = plan.excluded {
        text.push_str(&format!(
            "{} wrote the answer, so it won’t review it.\n",
            author.name()
        ));
    }
    for (member, reason) in &plan.missing {
        text.push_str(&format!(
            "⚠ {} can’t take part ({reason}).\n",
            member.name()
        ));
    }
    text
}
