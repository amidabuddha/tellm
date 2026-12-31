//! What Council's front end remembers across restarts: the running review,
//! the reviews each room can reopen and the choices behind them. Council
//! keeps the replies themselves.
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::{Member, Scope, Session};

const FILE: &str = "council-state.json";
/// A member out of quota sits out new reviews this long.
const QUOTA_MEMORY: u64 = 30 * 60;

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub(super) struct Saved {
    /// Who wrote the last conclusion, offered first next time.
    pub writer: Option<Member>,
    /// When a member last ran out of quota, in Unix seconds.
    pub limited: BTreeMap<Member, u64>,
    /// How many minutes the latest full reviews took.
    pub minutes: VecDeque<u64>,
    pub reviews: VecDeque<Review>,
    /// The one review that runs or whose result is not delivered yet.
    pub run: Option<Run>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Review {
    pub scope: Scope,
    pub session: Session,
    pub title: String,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Kind {
    Full,
    Continued,
    /// Notes by one reviewer, which Council saves outside its sessions.
    Single,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Run {
    pub scope: Scope,
    pub kind: Kind,
    pub title: String,
    /// The id is empty until Council reports it.
    pub session: Session,
    pub pid: u32,
    pub started: u64,
    /// The message that shows the progress.
    pub message: Option<i64>,
    /// When the owner stopped it.
    pub stopped: Option<u64>,
    /// When it ran into the time limit.
    pub late: Option<u64>,
    /// Its room lost the access, so nothing more is said about it.
    #[serde(default)]
    pub quiet: bool,
}

pub(super) fn now() -> u64 {
    u64::try_from(crate::runtime::unix_now()).unwrap_or_default()
}

impl Saved {
    pub fn load(dir: &Path) -> Self {
        let Ok(text) = std::fs::read_to_string(dir.join(FILE)) else {
            return Self::default();
        };
        serde_json::from_str(&text).unwrap_or_else(|_| {
            log::warn!(target: "tellm::council", "ignoring an unreadable {FILE}");
            Self::default()
        })
    }

    pub fn store(&self, dir: &Path) {
        let written = serde_json::to_string(self)
            .map_err(std::io::Error::from)
            .and_then(|text| tellm_config::write_atomic_private(&dir.join(FILE), &text));
        if let Err(error) = written {
            log::error!(target: "tellm::council", "saving {FILE} failed error=\"{error}\"");
        }
    }

    pub fn rests(&self, member: Member) -> bool {
        self.limited
            .get(&member)
            .is_some_and(|since| now().saturating_sub(*since) < QUOTA_MEMORY)
    }

    /// Who can best write a missing conclusion, the likely ones first.
    pub fn order(&self, members: &[Member]) -> Vec<Member> {
        let mut order = members.to_vec();
        order.sort_by_key(|&m| (self.rests(m), Some(m) != self.writer));
        order
    }

    pub fn review(&self, scope: Scope, id: &str) -> Option<&Review> {
        self.reviews
            .iter()
            .rev()
            .find(|r| r.scope == scope && r.session.id == id)
    }

    /// Moves a review to the end, where a room's last result is looked up.
    pub fn remember(&mut self, review: Review) {
        self.reviews.retain(|r| r.session.id != review.session.id);
        self.reviews.push_back(review);
        if self.reviews.len() > 32 {
            self.reviews.pop_front();
        }
    }

    /// What the latest full reviews took, for the start screen.
    pub fn usual_time(&self) -> String {
        match (self.minutes.iter().min(), self.minutes.iter().max()) {
            (Some(min), Some(max)) if min < max => {
                format!("The latest reviews took {min} to {max} minutes.")
            }
            (Some(1), _) => "The latest review took a minute.".into(),
            (Some(n), _) => format!("The latest review took {n} minutes."),
            _ => "It can take half an hour or more.".into(),
        }
    }

    pub fn took(&mut self, minutes: u64) {
        self.minutes.push_back(minutes.max(1));
        if self.minutes.len() > 10 {
            self.minutes.pop_front();
        }
    }
}
