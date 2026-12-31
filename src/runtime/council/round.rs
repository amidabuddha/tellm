//! Plan and approve one review, continue a saved one and reopen its result.
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

use super::client::{self, Call, Checks};
use super::later::SLACK;
use super::saved::{Kind, Later, Run, Saved, now};
use super::view::{Cost, Document, Next, View};
use super::{
    ALL, Action, Assignment, Author, Context, DROPPED, Member, RUNNING, Result, Rows, Session,
    follow, remove_buttons,
};
use crate::buttons;
use crate::console::local_moment;

pub(super) const BAD: &str =
    "Council didn’t return a complete result. Check the saved session on the Mac.";
const CHECKING: &str = "Checking the reviewers…";
const INTERRUPTED: &str = "tellm was interrupted just as this review was about to continue, so it may have done so. It won’t try again by itself.";
const GONE: &str = "tellm no longer knows this review. Council still has it on the Mac.";
pub(super) const UNSAVED: &str =
    "tellm can’t save its state on the Mac, so nothing was started. Check its free disk space.";
pub(super) const CHANGED: &str = "Something changed since you saw the plan. Please check it again.";

/// Freeze the selected model and effort as well as the seat names. A
/// participant returning or changing during approval needs a fresh choice.
#[derive(Clone, Debug)]
pub(super) struct Plan {
    members: Vec<Member>,
    models: Vec<(String, String)>,
    excluded: Option<Member>,
    missing: Vec<(Member, String)>,
    estimate: Option<Cost>,
    /// What is left of each plan. It changes all the time, unlike the rest.
    left: String,
}

impl Plan {
    /// Whether an approval of the other plan holds for this one.
    fn same(&self, other: &Self) -> bool {
        let terms = |p: &Self| (p.excluded, p.estimate);
        self.members == other.members
            && self.models == other.models
            && self.missing == other.missing
            && terms(self) == terms(other)
    }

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
            left: String::new(),
        };
        let now = now();
        let mut known = false;
        for member in ALL {
            if Some(member) == excluded {
                continue;
            }
            match checks.get(&member) {
                None => plan.missing.push((member, "not set up".into())),
                Some(check) if !check.ready() => plan.missing.push((member, check.reason().into())),
                Some(_) if saved.rests(member) => {
                    let reason = match saved.resets(&[member]) {
                        Some(at) => format!("{}, resets {}", client::QUOTA, local_moment(at, now)),
                        None => format!("{} recently", client::QUOTA),
                    };
                    plan.missing.push((member, reason));
                }
                Some(check) => {
                    let left = check.quota.as_ref().and_then(|q| q.tightest(now));
                    known |= left.is_some();
                    let left = left.as_deref().unwrap_or("unknown");
                    plan.left.push_str(&format!("\n{}: {left}", member.name()));
                    plan.members.push(member);
                    plan.models
                        .push((check.model.clone(), check.effort.clone()));
                }
            }
        }
        if !known {
            plan.left.clear();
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
        let checks = self.check().await?;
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
            Some((approved, by)) if approved.same(&plan) && writer == Some(by) => {
                return self.start(&assignment, plan, by);
            }
            approval => approval.is_some(),
        };
        let Some(writer) = writer.filter(|_| count >= 2) else {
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

        let cost = plan.estimate.ok_or(BAD)?;
        text.push_str(&format!(
            "{} answer on their own and check each other. {} writes the conclusion.\n\nThis takes {cost}. {}",
            plan.names(),
            writer.name(),
            self.bridge().state().saved.usual_time(),
        ));
        if !plan.left.is_empty() {
            text.push_str("\n\nLeft of each plan");
            text.push_str(&plan.left);
        }
        let start = Action::Start(assignment.clone(), plan.clone(), writer);
        let writers = plan.members.iter().map(|&by| {
            let mark = if by == writer { "✓ " } else { "" };
            (
                format!("{mark}{}", by.name()),
                Action::Writer(assignment.clone(), plan.clone(), by),
            )
        });
        let mut rows: Rows = vec![vec![("Start review".into(), start)], writers.collect()];
        let mut last = vec![("Cancel".into(), Action::Cancel)];
        if !plan.missing.is_empty() {
            last.insert(0, ("Check again".into(), Action::Review(assignment)));
        }
        rows.push(last);
        self.show(&text, rows).await
    }

    fn start(&self, assignment: &Assignment, plan: Plan, writer: Member) -> Result<()> {
        let args = client::review_args(&plan.members, writer);
        let session = Session {
            id: String::new(),
            members: plan.members,
            models: plan.models,
            writer,
        };
        self.launch(assignment.title(), session, &args, Some(assignment), None)
    }

    /// Starts the approved calls. From here the review runs without tellm.
    /// Without an assignment it continues. One that `waited` for a limit has
    /// to be waiting still, so that nobody can call it off in vain.
    pub(super) fn launch(
        &self,
        title: String,
        session: Session,
        args: &[String],
        assignment: Option<&Assignment>,
        waited: Option<&Later>,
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
        if waited.is_some() && state.saved.waits(&session.id) != waited {
            return Err(DROPPED);
        }
        // An approval is used up before anything starts. If that can't be
        // saved, a restart could find it and start the same calls again.
        let waiting = state.saved.waits(&session.id).cloned();
        if let Some(later) = &waiting {
            let ended = Later {
                ended: Some(INTERRUPTED.into()),
                ..later.clone()
            };
            state.saved.wait(&session.id, Some(ended));
        }
        if !state.saved.store(&bridge.dir) {
            state.saved.wait(&session.id, waiting);
            return Err(UNSAVED);
        }
        let started = now();
        let question = assignment.map_or("", |a| &a.question);
        let source = assignment.and_then(|a| a.source.as_deref());
        let pid = match bridge
            .files()
            .launch(&settings.binary, args, question, source)
        {
            Ok(pid) => pid,
            Err(error) => {
                log::error!(target: "tellm::council", "starting Council failed error=\"{error}\"");
                state.saved.wait(&session.id, waiting);
                state.saved.store(&bridge.dir);
                return Err(
                    "Council couldn’t start, so nothing was spent. Check its setup on the Mac.",
                );
            }
        };
        state.saved.writer = Some(session.writer);
        state.saved.wait(&session.id, None);
        state.asking = false;
        state.asked = false;
        state.watched = Duration::ZERO;
        state.saved.run = Some(Run {
            scope: self.scope,
            kind: if assignment.is_some() {
                Kind::Full
            } else {
                Kind::Continued
            },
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

    pub(super) fn known(&self, id: &str) -> Result<(String, Session)> {
        let state = self.bridge().state();
        let review = state.saved.review(self.scope, id).ok_or(GONE)?;
        Ok((review.title.clone(), review.session.clone()))
    }

    /// What the providers say about their setup and limits right now.
    pub(super) async fn check(&self) -> Result<Checks> {
        let checks = client::checks(&self.call(Call::Doctor).await?)?;
        self.bridge().change(|state| state.saved.learn(&checks));
        Ok(checks)
    }

    /// Finishes a saved review after a press on the price shown for it. With
    /// `wait` the press was for the time a limit resets.
    pub(super) async fn resume(
        &mut self,
        writer: Member,
        calls: u64,
        id: &str,
        wait: Option<u64>,
    ) -> Result<()> {
        let (title, mut session) = self.known(id)?;
        let earlier = {
            let state = self.bridge().state();
            if wait.is_none() && state.saved.run.is_some() {
                return Err(RUNNING);
            }
            state.saved.waits(id).and_then(|later| later.message)
        };
        // The pressed button goes once something replaced it, not before.
        let pressed = self.reply_to;
        self.show(CHECKING, vec![]).await?;
        let checks = self.check().await?;
        let current = self.call(Call::Show(&session)).await?;
        let view = View::read(&session, &current)?;
        let next = view.next(&checks, writer, calls, &self.bridge().state().saved);
        let mut waiting = None;
        let note = match next {
            Next::Go => {
                session.writer = writer;
                let args = continue_args(id, writer);
                self.launch(title, session.clone(), &args, None, None)?;
                None
            }
            Next::Wait(at) if wait.is_some_and(|approved| at <= approved + SLACK) => {
                waiting = Some(Later::new(writer, calls, at, self.message));
                Some("")
            }
            Next::Wait(_) if wait.is_some() => Some(CHANGED),
            Next::Wait(_) => Some(""),
            Next::NotReady(note) | Next::No(note) => Some(note),
        };
        if let Some(later) = &waiting {
            {
                let mut state = self.bridge().state();
                let before = state.saved.waits(id).cloned();
                state.saved.wait(id, waiting.clone());
                if !state.saved.store(&self.bridge().dir) {
                    state.saved.wait(id, before);
                    return Err(UNSAVED);
                }
            }
            let shown = self.panel(&session, &current, "").await;
            // Without its message nobody could call it off.
            let kept = shown.is_ok().then(|| Later {
                message: self.message,
                ..later.clone()
            });
            self.bridge().replace(id, later, kept);
            shown?;
        } else if let Some(note) = note {
            self.panel(&session, &current, note).await?;
        }
        self.retire(pressed).await;
        if earlier != self.message {
            self.retire(earlier).await;
        }
        Ok(())
    }

    pub(super) async fn panel(
        &mut self,
        session: &Session,
        value: &Value,
        note: &str,
    ) -> Result<()> {
        let view = View::read(session, value)?;
        let (text, rows) = view.panel(note, &self.bridge().state().saved);
        self.show(&text, rows).await
    }

    pub(super) async fn retire(&self, message: Option<i64>) {
        if let Some(id) = message {
            remove_buttons(self.scope.chat, id, &self.handles).await;
        }
    }

    pub(super) async fn open(&mut self, id: &str, note: &str) -> Result<()> {
        let (_, session) = self.known(id)?;
        let value = self.call(Call::Show(&session)).await?;
        self.panel(&session, &value, note).await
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

pub(super) fn continue_args(id: &str, by: Member) -> Vec<String> {
    ["run", "--from", id, "--flow", "deep", "--by", by.key()]
        .map(str::to_owned)
        .to_vec()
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
