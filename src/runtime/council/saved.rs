//! What Council's front end remembers across restarts: the running review,
//! the reviews each room can reopen and the choices behind them. Council
//! keeps the replies themselves.
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::client::Checks;
use super::{Member, Scope, Session};

const FILE: &str = "council-state.json";
/// How long a member out of quota sits out if nobody knows when it resets.
const QUOTA_MEMORY: u64 = 30 * 60;

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub(super) struct Saved {
    /// Who wrote the last conclusion, offered first next time.
    pub writer: Option<Member>,
    /// The members that ran out of quota.
    pub limits: BTreeMap<Member, Limit>,
    /// How many minutes the latest full reviews took.
    pub minutes: VecDeque<u64>,
    pub reviews: VecDeque<Review>,
    /// The one review that runs or whose result is not delivered yet.
    pub run: Option<Run>,
    /// Whether the file is behind, because writing it failed.
    #[serde(skip)]
    pub unsaved: bool,
    /// Every version of the file, to see what a crash in between would leave.
    #[cfg(test)]
    #[serde(skip)]
    pub versions: Vec<String>,
}

/// Times are Unix seconds.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub(super) struct Limit {
    pub hit: u64,
    /// When it is over, if the provider says so.
    pub resets: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Review {
    pub scope: Scope,
    pub session: Session,
    pub title: String,
    #[serde(default)]
    pub later: Option<Later>,
}

/// Approved calls that wait for a usage limit to reset.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(super) struct Later {
    pub writer: Member,
    pub calls: u64,
    /// The reset that was approved.
    pub at: u64,
    /// When to look next, and how often that was in vain.
    pub check: u64,
    pub tries: u8,
    /// The message that shows it is waiting.
    pub message: Option<i64>,
    /// Why the wait is over. The approval is used up from then on, and all
    /// that is left to do is to say this.
    #[serde(default)]
    pub ended: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Kind {
    Full,
    Continued,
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

    /// Returns whether a restart would find it. If not, `later` keeps trying.
    pub fn store(&mut self, dir: &Path) -> bool {
        let written = serde_json::to_string(self)
            .map_err(std::io::Error::from)
            .and_then(|text| {
                tellm_config::write_atomic_private(&dir.join(FILE), &text)?;
                #[cfg(test)]
                self.versions.push(text);
                Ok(())
            });
        self.unsaved = written.is_err();
        if let Err(error) = written {
            log::error!(target: "tellm::council", "saving {FILE} failed error=\"{error}\"");
        }
        !self.unsaved
    }

    /// Takes over what the providers say about their limits now.
    pub fn learn(&mut self, checks: &Checks) {
        for (&member, check) in checks {
            match &check.quota {
                Some(quota) if quota.reached => {
                    // A reset that has passed without effect says nothing
                    // about when the limit is over.
                    let hit = now();
                    let resets = quota.resets().filter(|at| *at > hit);
                    self.limits.insert(member, Limit { hit, resets });
                }
                Some(_) => drop(self.limits.remove(&member)),
                None => {}
            }
        }
    }

    pub fn rests(&self, member: Member) -> bool {
        self.limits
            .get(&member)
            .is_some_and(|limit| now() < limit.resets.unwrap_or(limit.hit + QUOTA_MEMORY))
    }

    /// When all of these members have quota again. None if they have some
    /// now, or if nobody knows.
    pub fn resets(&self, members: &[Member]) -> Option<u64> {
        let resting = members.iter().filter(|&&m| self.rests(m));
        let times: Option<Vec<_>> = resting.map(|m| self.limits[m].resets).collect();
        times?.into_iter().max()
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

    /// What a review waits for, or why it no longer does.
    pub fn waits(&self, id: &str) -> Option<&Later> {
        let review = self.reviews.iter().find(|r| r.session.id == id)?;
        review.later.as_ref()
    }

    pub fn wait(&mut self, id: &str, later: Option<Later>) {
        if let Some(review) = self.reviews.iter_mut().find(|r| r.session.id == id) {
            review.later = later;
        }
    }

    /// Moves a review to the end, where a room's last result is looked up.
    pub fn remember(&mut self, review: Review) {
        self.reviews.retain(|r| r.session.id != review.session.id);
        self.reviews.push_back(review);
        // One that waits to continue was promised to.
        if self.reviews.len() > 32
            && let Some(oldest) = self.reviews.iter().position(|r| r.later.is_none())
        {
            self.reviews.remove(oldest);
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

    /// Whether a full review takes longer than a few earlier ones did.
    pub fn unusual(&self, minutes: u64) -> bool {
        self.minutes.len() >= 3 && self.minutes.iter().all(|&m| minutes > m)
    }

    pub fn took(&mut self, minutes: u64) {
        self.minutes.push_back(minutes.max(1));
        if self.minutes.len() > 10 {
            self.minutes.pop_front();
        }
    }
}
