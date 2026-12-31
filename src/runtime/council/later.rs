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

impl Later {
    pub fn new(writer: super::Member, calls: u64, at: u64, message: Option<i64>) -> Self {
        Self {
            writer,
            calls,
            at,
            check: at + MARGIN,
            tries: 0,
            message,
        }
    }
}

impl Bridge {
    /// A review whose wait is over, unless another one runs.
    fn due(&self) -> Option<(Review, Later)> {
        let state = self.state();
        if state.saved.run.is_some() {
            return None;
        }
        state.saved.reviews.iter().find_map(|review| {
            let later = review.later.filter(|later| now() >= later.check)?;
            Some((review.clone(), later))
        })
    }
}

/// Runs for as long as tellm does. The clock decides, not a timer, because
/// the computer can sleep in between.
pub(super) async fn watch(handles: RuntimeHandles) {
    let bridge = Arc::clone(&handles.council);
    let mut closing = bridge.closing.subscribe();
    while !*closing.borrow() {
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
        later: Later,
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

    async fn wake_up(&mut self, review: &Review, later: Later) {
        let bridge = Arc::clone(&self.handles.council);
        let id = &review.session.id;
        let mut session = review.session.clone();
        // Changes the wait only if nobody called it off meanwhile.
        let update = |new: Option<Later>| {
            bridge.change(|state| {
                if state.saved.waits(id) == Some(later) {
                    state.saved.wait(id, new);
                }
            });
        };
        let mut found = None;
        let note = match self.look(&session, later, &mut found).await {
            _ if *self.stop.borrow() => return,
            Ok(Next::Go) => {
                session.writer = later.writer;
                let args = continue_args(id, later.writer);
                match self.launch(review.title.clone(), session, &args, None, Some(later)) {
                    Ok(()) | Err(DROPPED | RUNNING) => return,
                    Err(note) => note,
                }
            }
            Ok(Next::Wait(_)) => {
                "The usage limit resets later than you approved. Nothing was spent."
            }
            Ok(Next::NotReady(note) | Next::No(note)) => note,
            Err(_) if later.tries < TRIES => {
                // The time it showed has passed, so say what it waits for.
                let waiting = bridge.state().saved.waits(id) == Some(later);
                if waiting
                    && later.tries == 0
                    && let Some(value) = &found
                {
                    let _ = self.panel(&session, value, "").await;
                }
                return update(Some(Later {
                    check: now() + RETRY,
                    tries: later.tries + 1,
                    message: self.message,
                    ..later
                }));
            }
            Err(note) => note,
        };
        if bridge.state().saved.waits(id) != Some(later) {
            return;
        }
        // It won't happen now. That deserves a message that notifies.
        update(None);
        self.message = None;
        let (text, rows) = match found
            .as_ref()
            .map(|value| View::read(&review.session, value))
        {
            Some(Ok(view)) => view.panel(note, &bridge.state().saved),
            _ => unreadable(note, id),
        };
        if self.show(&text, rows).await.is_ok() {
            self.retire(later.message).await;
        } else {
            // Nobody knows yet, so it has to come up again.
            let check = now() + RETRY;
            bridge.change(|state| state.saved.wait(id, Some(Later { check, ..later })));
        }
    }

    /// Calls off a review that waits for a limit.
    pub(super) async fn call_off(&mut self, id: &str) -> Result<()> {
        self.known(id)?;
        let runs = self.bridge().change(|state| {
            state.saved.wait(id, None);
            let run = state.saved.run.as_ref();
            run.is_some_and(|run| run.session.id == id)
        });
        if runs {
            // Its own message shows the progress by now.
            self.message = None;
            return Err("This review already continues.");
        }
        self.open(id, "It won’t continue by itself.").await
    }
}
