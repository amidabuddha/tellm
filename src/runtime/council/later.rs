//! Continue a review by itself once a usage limit resets. The calls were
//! approved with the button that names the time. Anything else than what was
//! approved ends the wait with a message instead of a call.
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

use super::client::Call;
use super::follow::unreadable;
use super::round::continue_args;
use super::saved::{Later, Review, now};
use super::view::{Next, View};
use super::{Bridge, Context, DROPPED, RUNNING, Result, RuntimeHandles, Session};

const POLL: Duration = Duration::from_millis(if cfg!(test) { 20 } else { 15_000 });
/// How much later than approved a limit may reset without asking again.
pub(super) const SLACK: u64 = 60 * 60;
/// A limit is hardly over in the very second it resets.
const MARGIN: u64 = if cfg!(test) { 0 } else { 60 };
/// Limits can clear late, and there may be no network after a sleep.
const RETRY: u64 = if cfg!(test) { 0 } else { 5 * 60 };
const TRIES: u8 = 12;
const COMES_BACK: &str = "tellm couldn’t save this on the Mac and keeps trying. A restart before that would bring the wait back, so check the free disk space first.";

impl Later {
    pub fn new(writer: super::Member, calls: u64, at: u64, message: Option<i64>) -> Self {
        Self {
            writer,
            calls,
            at,
            check: at + MARGIN,
            tries: 0,
            message,
            ended: None,
        }
    }
}

impl Bridge {
    /// A review whose time has come, or that has to say why it won't. Only
    /// one runs at a time.
    fn due(&self) -> Option<(Review, Later)> {
        let state = self.state();
        let busy = state.saved.run.is_some();
        state.saved.reviews.iter().find_map(|review| {
            let later = review.later.as_ref()?;
            let due = now() >= later.check && (!busy || later.ended.is_some());
            due.then(|| (review.clone(), later.clone()))
        })
    }

    /// Changes a wait, unless it was called off or changed meanwhile.
    pub(super) fn replace(&self, id: &str, old: &Later, new: Option<Later>) -> bool {
        self.change(|state| {
            let same = state.saved.waits(id) == Some(old);
            if same {
                state.saved.wait(id, new);
            }
            same
        })
    }
}

/// Runs for as long as tellm does. The clock decides, not a timer, because
/// the computer can sleep in between.
pub(super) async fn watch(handles: RuntimeHandles) {
    let bridge = Arc::clone(&handles.council);
    let mut closing = bridge.closing.subscribe();
    while !*closing.borrow() {
        {
            let mut state = bridge.state();
            if state.saved.unsaved {
                state.saved.store(&bridge.dir);
            }
        }
        if let Some((review, later)) = bridge.due() {
            let mut ctx = Context::of(review.scope, later.message, &handles, closing.clone());
            if ctx.permitted().await {
                ctx.wake_up(&review, later).await;
            } else {
                bridge.forget(review.scope.chat);
            }
        }
        tokio::select! {
            _ = tokio::time::sleep(POLL) => {}
            _ = closing.changed() => {}
        }
    }
}

impl Context {
    /// An error says why it can't be told yet, so another look is worth it.
    async fn look(
        &self,
        session: &Session,
        later: &Later,
        found: &mut Option<Value>,
    ) -> Result<Next> {
        let checks = self.check().await?;
        let value = found.insert(self.call(Call::Show(session)).await?);
        let view = View::read(session, value)?;
        let state = self.bridge().state();
        match view.next(&checks, later.writer, later.calls, &state.saved) {
            Next::Go if !view.measured(&checks, later.writer) => {
                Err("The usage limits can’t be checked. Nothing was spent.")
            }
            Next::Wait(at) if at <= later.at + SLACK => {
                Err("The usage limit still isn’t over. Nothing was spent.")
            }
            Next::NotReady(note) => Err(note),
            next => Ok(next),
        }
    }

    /// Continues the review if that is what was approved. Returns why not,
    /// once another look is of no use.
    async fn go_on(
        &mut self,
        review: &Review,
        later: &Later,
        found: &mut Option<Value>,
    ) -> Option<&'static str> {
        let id = &review.session.id;
        let mut session = review.session.clone();
        match self.look(&session, later, found).await {
            _ if *self.stop.borrow() => None,
            Ok(Next::Go) => {
                session.writer = later.writer;
                let args = continue_args(id, later.writer);
                match self.launch(review.title.clone(), session, &args, None, Some(later)) {
                    Ok(()) | Err(DROPPED | RUNNING) => None,
                    Err(note) => Some(note),
                }
            }
            Ok(Next::Wait(_)) => {
                Some("The usage limit resets later than you approved. Nothing was spent.")
            }
            Ok(Next::NotReady(note) | Next::No(note)) => Some(note),
            Err(_) if later.tries < TRIES => {
                let mut next = Later {
                    check: now() + RETRY,
                    tries: later.tries + 1,
                    ..later.clone()
                };
                if !self.handles.council.replace(id, later, Some(next.clone())) {
                    return None;
                }
                // The time it showed has passed, so say what it waits for.
                if later.tries == 0
                    && let Some(value) = found
                    && self.panel(&session, value, "").await.is_ok()
                    && self.message != later.message
                {
                    let shown = next.clone();
                    next.message = self.message;
                    self.handles.council.replace(id, &shown, Some(next));
                }
                None
            }
            Err(note) => Some(note),
        }
    }

    async fn wake_up(&mut self, review: &Review, later: Later) {
        let bridge = Arc::clone(&self.handles.council);
        let id = &review.session.id;
        let mut found = None;
        let note = match &later.ended {
            Some(note) => note.clone(),
            None => match self.go_on(review, &later, &mut found).await {
                Some(note) => note.to_owned(),
                None => return,
            },
        };
        // From here the approval is used up, whether the message arrives or
        // not. Only the message is worth another try.
        let ended = Later {
            check: now() + RETRY,
            ended: Some(note.clone()),
            ..later.clone()
        };
        if !bridge.replace(id, &later, Some(ended.clone())) {
            return;
        }
        let note = if bridge.state().saved.unsaved {
            format!("{note} {COMES_BACK}")
        } else {
            note
        };
        if found.is_none() {
            found = self.call(Call::Show(&review.session)).await.ok();
        }
        let view = found.as_ref().map(|v| View::read(&review.session, v));
        let (text, rows) = match view {
            Some(Ok(view)) => view.panel(&note, &bridge.state().saved),
            _ => unreadable(&note, id),
        };
        // It won't happen, which deserves a message that notifies.
        self.message = None;
        if self.show(&text, rows).await.is_ok() {
            bridge.replace(id, &ended, None);
            self.retire(later.message).await;
        }
    }

    /// Calls off a review that waits for a limit.
    pub(super) async fn call_off(&mut self, id: &str) -> Result<()> {
        self.known(id)?;
        let (runs, saved) = {
            let mut state = self.bridge().state();
            state.saved.wait(id, None);
            let saved = state.saved.store(&self.bridge().dir);
            let run = state.saved.run.as_ref();
            (run.is_some_and(|run| run.session.id == id), saved)
        };
        if runs {
            // Its own message shows the progress by now.
            self.message = None;
            return Err("This review already continues.");
        }
        if saved {
            return self.open(id, "It won’t continue by itself.").await;
        }
        let note = format!("It won’t continue as long as tellm runs. {COMES_BACK}");
        self.open(id, &note).await
    }
}
