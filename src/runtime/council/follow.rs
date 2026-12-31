//! Follow the running review: show its progress, stop it on request and
//! deliver what it ends with, also when tellm was restarted meanwhile.
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;
use tellm_telegram::TelegramError;
use tokio::sync::watch;

use super::client::{self, Call};
use super::process::Progress;
use super::round::BAD;
use super::saved::{Kind, Review, Run, now};
use super::view::{Stage, View, compact};
use super::{Action, Bridge, Context, Member, Result, Rows, RuntimeHandles, keyboard};

const POLL: Duration = Duration::from_millis(if cfg!(test) { 20 } else { 2000 });
const RETRY: Duration = Duration::from_millis(if cfg!(test) { 50 } else { 5000 });
/// Council ends its own calls within a few seconds when asked to stop.
const GRACE: u64 = if cfg!(test) { 1 } else { 30 };

impl Kind {
    fn minutes(self) -> u64 {
        if self == Self::Single { 30 } else { 150 }
    }
}

/// Picks up a review that was running when tellm last stopped.
pub(in crate::runtime) fn resume(handles: &RuntimeHandles) {
    let mut state = handles.council.state();
    if state.saved.run.is_some() {
        state.follower = Some(tokio::spawn(follow(handles.clone())));
    }
}

struct Seen {
    run: Run,
    running: bool,
    progress: Progress,
    asking: bool,
    asked: bool,
}

impl Bridge {
    /// Looks at the running review and keeps what it reports. Ends one that
    /// takes too long or doesn't stop when asked. The time limit is a safety
    /// net that starts again with tellm, on top of Council's own for a call.
    fn observe(&self) -> Option<Seen> {
        let files = self.files();
        let mut state = self.state();
        let (asking, asked, watched) = (state.asking, state.asked, state.watched);
        let saved = &mut state.saved;
        let run = saved.run.as_mut()?;
        // In this order, what ended has also written all of its progress.
        let running = files.running();
        let progress = files.progress();
        let mut changed = false;
        if run.session.id.is_empty()
            && let Some(id) = &progress.id
        {
            run.session.id.clone_from(id);
            changed = true;
        }
        let ending = run.stopped.or(run.late);
        if running && ending.is_none() && watched.as_secs() >= run.kind.minutes() * 60 {
            run.late = Some(now());
            changed = true;
            files.stop(run.pid, false);
        } else if running && ending.is_some_and(|at| now() >= at + GRACE) {
            files.stop(run.pid, true);
        }
        let run = run.clone();
        // Known before it ends, so that nothing can lose it.
        if changed && !run.quiet && !run.session.id.is_empty() {
            saved.remember(Review {
                scope: run.scope,
                session: run.session.clone(),
                title: run.title.clone(),
            });
        }
        if changed {
            saved.store(&self.dir);
        }
        Some(Seen {
            run,
            running,
            progress,
            asking,
            asked,
        })
    }

    /// Forgets the review and its files once there is nothing left to tell.
    fn end(&self, run: &Run, took: Option<u64>) {
        self.change(|state| {
            state.asking = false;
            state.saved.run = None;
            if !run.quiet
                && let Some(review) = state.saved.review(run.scope, &run.session.id).cloned()
            {
                let session = run.session.clone();
                state.saved.remember(Review { session, ..review });
            }
            if let Some(minutes) = took {
                state.saved.took(minutes);
            }
            self.files().clear();
        });
    }

    /// Why a member's call failed, if known. One that is out of quota sits
    /// out new reviews for a while.
    fn failure(&self, member: Member, error: &Value) -> Option<&'static str> {
        let reason = error.as_str().and_then(client::reason)?;
        if reason == client::QUOTA {
            self.change(|state| state.saved.limited.insert(member, now()));
        }
        Some(reason)
    }
}

/// The one task that edits the review's message, until its end is delivered.
pub(super) async fn follow(handles: RuntimeHandles) {
    let bridge = Arc::clone(&handles.council);
    let mut closing = bridge.closing.subscribe();
    let mut shown = None;
    while !*closing.borrow() {
        let Some(seen) = bridge.observe() else {
            return;
        };
        let run = &seen.run;
        let ctx = Context::of(run, &handles, closing.clone());
        if !run.quiet && !ctx.permitted().await {
            // Its room lost the access while nobody was looking.
            bridge.forget(run.scope.chat);
            continue;
        }
        if !seen.running {
            if run.quiet {
                bridge.end(run, None);
            } else {
                ctx.deliver(run, &mut closing).await;
            }
            return;
        }
        if !run.quiet {
            ctx.report(&seen, &mut shown).await;
        }
        let since = Instant::now();
        tokio::select! {
            _ = tokio::time::sleep(POLL) => {}
            _ = bridge.wake.notified() => {}
            _ = closing.changed() => {}
        }
        bridge.state().watched += since.elapsed();
    }
}

fn status(seen: &Seen) -> (String, Rows) {
    let run = &seen.run;
    let minutes = now().saturating_sub(run.started) / 60;
    let mut text = format!("Council review · {minutes} min\n{}\n\n", run.title);
    let button = |label: &str, action| vec![(label.to_owned(), action)];
    if !seen.running {
        text.push_str("Done. Sending the result…");
        return (text, vec![]);
    }
    if run.stopped.or(run.late).is_some() {
        text.push_str("Stopping…");
        return (text, vec![]);
    }
    if seen.asking {
        text.push_str(
            "Stop this review? Finished replies are kept and you can continue later. Replies still being written are lost, and their calls are spent.",
        );
        let rows = vec![
            button("Stop now", Action::StopNow(run.started)),
            button("Keep running", Action::KeepRunning(run.started)),
        ];
        return (text, rows);
    }
    let progress = &seen.progress;
    let writer = run.session.writer.name();
    if run.kind == Kind::Single {
        text.push_str(&format!("{writer} is reviewing."));
    } else if let (Some((step, of)), Some(stage)) = (progress.step, &progress.stage) {
        let doing = Stage::parse(stage).map_or_else(
            || format!("{writer} writes the conclusion"),
            |stage| stage.doing().to_owned(),
        );
        text.push_str(&format!("Step {step} of {of}: {doing}."));
        if let Some((replies, of)) = progress.replies {
            text.push_str(&format!("\n{replies} of {of} replies are in."));
        }
    } else {
        text.push_str("Starting…");
    }
    text.push_str("\n\nYou can keep chatting. The result arrives as a new message.");
    if seen.asked {
        text.push_str(" Only one review runs at a time, so ask your next question after that.");
    }
    (text, vec![button("Stop", Action::Stop(run.started))])
}

impl Context {
    /// The running review's own context, which nobody has to ask for.
    fn of(run: &Run, handles: &RuntimeHandles, stop: watch::Receiver<bool>) -> Self {
        let mut handles = handles.clone();
        if let Some(topic) = run.scope.topic {
            handles.telegram = handles.telegram.in_topic(run.scope.chat, topic);
        }
        Self {
            handles,
            scope: run.scope,
            conversation: 0,
            message: run.message,
            reply_to: run.message,
            nonce: None,
            stop,
        }
    }

    async fn report(&self, seen: &Seen, shown: &mut Option<(Option<i64>, String)>) {
        let (text, rows) = status(seen);
        let now_shown = Some((self.message, text));
        if *shown == now_shown {
            return;
        }
        let (rows, _) = keyboard(rows, 0);
        let text = &now_shown.as_ref().expect("just set").1;
        let telegram = &self.handles.telegram;
        let edited = match self.message {
            Some(id) => {
                telegram
                    .edit_plain_message(self.scope.chat, id, text, &rows)
                    .await
            }
            None => Err(gone()),
        };
        match edited {
            Err(TelegramError::Api { code: 400, .. }) => {
                // Without its message nobody could follow or stop the review.
                if let Ok(id) = self.send(text, &rows).await {
                    self.bridge().change(|state| {
                        if let Some(run) = &mut state.saved.run {
                            run.message = id;
                        }
                    });
                    *shown = Some((id, text.clone()));
                    return;
                }
            }
            Err(error) => {
                log::debug!(target: "tellm::council", "showing progress failed error=\"{error}\"")
            }
            Ok(()) => {}
        }
        *shown = now_shown;
    }

    /// Brings the running review's message to the end of the chat.
    pub(super) async fn repost(&mut self, asked: bool) -> Result<()> {
        self.bridge().state().asked = asked;
        let Some(seen) = self.bridge().observe() else {
            return Err(super::ENDED);
        };
        let (text, rows) = status(&seen);
        self.show(&text, rows).await?;
        let old = self.bridge().change(|state| {
            let run = state.saved.run.as_mut()?;
            std::mem::replace(&mut run.message, self.message)
        });
        if let Some(old) = old.filter(|old| Some(*old) != self.message) {
            let text = format!(
                "Council review\n{}\n\nIts progress is shown below.",
                seen.run.title
            );
            let _ = self
                .handles
                .telegram
                .edit_plain_message(self.scope.chat, old, &text, &[])
                .await;
        }
        Ok(())
    }

    /// Sends the end of the review as a new message, because an edit
    /// notifies nobody. Until that worked, the review counts as running.
    async fn deliver(&self, run: &Run, closing: &mut watch::Receiver<bool>) {
        let bridge = self.bridge();
        let files = bridge.files();
        let value = files.result();
        let (text, rows, attachment) = self.outcome(run, &value).await;
        if *closing.borrow() {
            return;
        }
        let (rows, _) = keyboard(rows, 0);
        let mut wait = RETRY;
        loop {
            let quiet = bridge.state().saved.run.as_ref().is_none_or(|r| r.quiet);
            if quiet || !self.permitted().await {
                return bridge.end(
                    &Run {
                        quiet: true,
                        ..run.clone()
                    },
                    None,
                );
            }
            match self.send(&text, &rows).await {
                Ok(_) => break,
                Err(
                    error @ TelegramError::Api {
                        code: 400..=403, ..
                    },
                ) => {
                    log::error!(target: "tellm::council", "Telegram refused the result error=\"{error}\"");
                    break;
                }
                Err(error) => {
                    log::warn!(target: "tellm::council", "sending the result failed, will retry error=\"{error}\"");
                }
            }
            tokio::select! {
                _ = tokio::time::sleep(wait) => {}
                _ = bridge.wake.notified() => {}
                _ = closing.changed() => return,
            }
            wait = (wait * 2).min(Duration::from_secs(300));
        }
        let minutes = files
            .ended()
            .unwrap_or_else(now)
            .saturating_sub(run.started)
            / 60;
        let finished = value["ok"] == true;
        // One that slept with the computer says nothing about the next.
        let usual = finished && run.kind == Kind::Full && minutes <= run.kind.minutes();
        bridge.end(run, usual.then_some(minutes));
        if let Some(notes) = attachment
            && let Err(note) = self.document("council-review.txt", notes).await
        {
            let _ = self.send(note, &[]).await;
        }
        let end = match () {
            _ if finished => "finished",
            _ if run.stopped.is_some() => "stopped",
            _ => "interrupted",
        };
        if let Some(id) = self.message {
            let text = format!("Council review · {end} after {minutes} min\n{}", run.title);
            let _ = self
                .handles
                .telegram
                .edit_plain_message(self.scope.chat, id, &text, &[])
                .await;
        }
    }

    async fn outcome(&self, run: &Run, value: &Value) -> (String, Rows, Option<String>) {
        if run.kind == Kind::Single {
            return self.notes(run, value);
        }
        let session = &run.session;
        if session.id.is_empty() {
            // Council reports the id before it asks anyone.
            let text = if run.stopped.is_some() {
                "You stopped the review before it asked anyone. Nothing was spent."
            } else {
                "Council ended before it asked anyone, so nothing was spent. Send /council again, or check its setup on the Mac."
            };
            return (text.to_owned(), vec![], None);
        }
        let order = self.bridge().state().saved.order(&session.members);
        let (text, rows) = if value["ok"] == true {
            match View::read(session, value) {
                Ok(view) => view.panel("", &order),
                Err(note) => unreadable(note, &session.id),
            }
        } else {
            self.interrupted(run, value).await
        };
        (text, rows, None)
    }

    async fn interrupted(&self, run: &Run, value: &Value) -> (String, Rows) {
        let session = &run.session;
        let mut note = match () {
            _ if run.stopped.is_some() => "You stopped the review".to_owned(),
            _ if run.late.is_some() => format!(
                "The review was stopped because it took longer than {} minutes",
                run.kind.minutes()
            ),
            _ if value.is_null() => "The review ended unexpectedly".to_owned(),
            _ => "The review couldn’t finish".to_owned(),
        };
        // A workflow error may contain just a stage and a CLI hint. Read
        // the saved view for actual progress, including a failed synthesis.
        // Never disclose which subset was asked to reassess.
        let saved = match self.call(Call::Show(session)).await {
            Ok(saved) if saved["ok"] == true => saved,
            Ok(_) => return unreadable(&format!("{note}. {BAD}"), &session.id),
            Err(error) => return unreadable(&format!("{note}. {error}"), &session.id),
        };
        let view = match View::read(session, &saved) {
            Ok(view) => view,
            Err(error) => return unreadable(&format!("{note}. {error}"), &session.id),
        };
        let order = |bridge: &Bridge| bridge.state().saved.order(&session.members);
        if view.finished() {
            return view.panel("", &order(self.bridge()));
        }
        let reported = value["stage"].as_str();
        let stage = view.incomplete_stage().or(reported);
        note.push_str(match stage.map(Stage::parse) {
            Some(Some(stage)) => stage.while_doing(),
            Some(None) => " before the conclusion was written",
            None => "",
        });
        // What Council says about this run only explains its own stage. A
        // stage-wide diagnostic is never grounds to rest a specific seat.
        let here = stage == reported;
        let rows = match stage {
            _ if run.stopped.is_some() => None,
            Some("answers") if reported.is_none() || here => value["participants"]
                .as_array()
                .or_else(|| saved["participants"].as_array()),
            Some("discussion" | "defense") if here => value["participants"].as_array(),
            _ => None,
        };
        let reason = match stage {
            _ if run.stopped.is_some() || !here || rows.is_some() => None,
            Some("synthesize") => self.bridge().failure(session.writer, &value["error"]),
            _ => value["error"].as_str().and_then(client::reason),
        };
        if let Some(reason) = reason {
            note.push_str(&format!(" ({reason})"));
        }
        note.push('.');
        for member in &session.members {
            let failed = rows
                .into_iter()
                .flatten()
                .find(|r| r["name"] == member.key() && r["state"] == "failed");
            if let Some(row) = failed {
                let reason = self.bridge().failure(*member, &row["error"]);
                note.push_str(&format!(
                    "\n⚠ {}: {}",
                    member.name(),
                    reason.unwrap_or("no usable reply")
                ));
            }
        }
        view.panel(&note, &order(self.bridge()))
    }

    fn notes(&self, run: &Run, value: &Value) -> (String, Rows, Option<String>) {
        let writer = run.session.writer;
        let text = if run.stopped.is_some() && value["ok"] != true {
            "You stopped the review. Nothing was saved.".to_owned()
        } else if value["ok"] != true {
            let reason = self
                .bridge()
                .failure(writer, &value["error"])
                .map(|reason| format!(" ({reason})"))
                .unwrap_or_default();
            format!(
                "{} couldn’t finish the review{reason}. Nothing was saved. Send /council again to retry.",
                writer.name()
            )
        } else {
            match single_review(value, writer) {
                Ok(notes) => {
                    let footer = format!("\n\nReview by {} alone", writer.name());
                    let (text, clipped) = compact(notes, &footer);
                    return (text, vec![], clipped.then(|| notes.to_owned()));
                }
                Err(note) => note.to_owned(),
            }
        };
        (text, vec![], None)
    }
}

/// Stands for a message that was never sent.
fn gone() -> TelegramError {
    TelegramError::Api {
        code: 400,
        description: "no message to edit".into(),
        retry_after: None,
    }
}

fn unreadable(note: &str, id: &str) -> (String, Rows) {
    (
        format!("{note}\nSession {id}"),
        vec![vec![(
            "Check the saved review".into(),
            Action::Open(id.to_owned()),
        )]],
    )
}

fn single_review(value: &Value, member: Member) -> Result<&str> {
    value["id"]
        .as_str()
        .filter(|id| id.strip_prefix('p').is_some_and(client::valid_id))
        .ok_or(BAD)?;
    if value["status"] != "unchanged"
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
