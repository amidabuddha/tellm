//! Council owns all model calls, blind labels and session storage. Only
//! exchange public CLI records. In particular, never follow answers_dir.
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use serde::Deserialize;
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::watch;

use super::{Assignment, Member, Session};
use crate::console::local_moment;

const BAD_OUTPUT: &str = "Council returned an unexpected response. Check its version on the Mac.";
const FAILED: &str = "Council couldn’t answer. Check its setup on the Mac.";
const TIMEOUT: &str = "Council took too long to answer. Try again, or check it on the Mac.";
const TIME_LIMIT: Duration = Duration::from_secs(90);
pub(super) const QUOTA: &str = "usage limit reached";
/// The version of Council's output that this front end reads, as the samples
/// in `contract` show it.
const FORMAT: u64 = 1;
const OLD_COUNCIL: &str = "Council on the Mac is too old for this tellm. Update Council, then try again. Nothing was spent.";
const OLD_TELLM: &str = "Council on the Mac is newer than this tellm understands. Update tellm, then try again. Nothing was spent.";
const LIMIT: u64 = 16 * 1024 * 1024;
// A public session view now includes four rounds of replies, parsed
// positions, their evolution and earlier syntheses in the same object.
const SESSION_LIMIT: u64 = 64 * 1024 * 1024;
const TOO_LARGE: &str =
    "Council’s report is too large for Telegram. Check the saved session on the Mac.";

// Fail as soon as the cap is reached, instead of leaving a child blocked
// writing to a pipe that nobody is reading while we await its exit.
async fn read_bounded(
    reader: impl AsyncRead + Unpin,
    out: &mut Vec<u8>,
    limit: u64,
) -> std::io::Result<()> {
    let count = reader.take(limit + 1).read_to_end(out).await?;
    if count as u64 > limit {
        return Err(std::io::Error::other("Council output limit reached"));
    }
    Ok(())
}

#[derive(Clone, Deserialize, Debug, Eq, PartialEq)]
pub(super) struct Check {
    pub ok: bool,
    pub model: String,
    pub effort: String,
    pub isolation_verified: bool,
    #[serde(default)]
    problems: Vec<String>,
    /// What is left of the member's plan, if its provider says so.
    pub quota: Option<Quota>,
}

#[derive(Clone, Deserialize, Debug, Eq, PartialEq)]
pub(super) struct Quota {
    pub reached: bool,
    windows: Vec<Window>,
}

#[derive(Clone, Deserialize, Debug, Eq, PartialEq)]
struct Window {
    minutes: u64,
    left_percent: u64,
    resets_unix: Option<u64>,
}

impl Quota {
    /// When a reached limit is over. That takes all of what is used up.
    pub fn resets(&self) -> Option<u64> {
        let spent = self.windows.iter().filter(|w| w.left_percent == 0);
        let times: Option<Vec<_>> = spent.map(|w| w.resets_unix).collect();
        times?.into_iter().max().filter(|_| self.reached)
    }

    /// The window that will run out first, if one can tell.
    pub fn tightest(&self, now: u64) -> Option<String> {
        let window = self
            .windows
            .iter()
            .min_by_key(|w| (w.left_percent, std::cmp::Reverse(w.minutes)))?;
        let name = match window.minutes {
            10_080 => "the week".to_owned(),
            n if n % 1440 == 0 => format!("{} days", n / 1440),
            n if n % 60 == 0 => format!("{} hours", n / 60),
            n => format!("{n} minutes"),
        };
        let mut text = format!("{}% of {name}", window.left_percent);
        if let Some(at) = window.resets_unix.filter(|at| *at > now) {
            text.push_str(&format!(", resets {}", local_moment(at, now)));
        }
        Some(text)
    }
}

impl Check {
    pub fn ready(&self) -> bool {
        self.ok && self.isolation_verified && !self.model.is_empty() && self.problems.is_empty()
    }

    pub fn spent(&self) -> bool {
        self.quota.as_ref().is_some_and(|quota| quota.reached)
    }

    pub fn reason(&self) -> &'static str {
        self.problems
            .iter()
            .find_map(|problem| reason(problem))
            .unwrap_or("not ready")
    }

    pub fn matches(&self, name: &str) -> bool {
        self.model == name
            || self
                .model
                .strip_prefix(name)
                .and_then(|suffix| suffix.strip_prefix('-'))
                == Some(self.effort.as_str())
    }
}

// Report only known categories. CLI diagnostics can contain paths, account
// details and provider output that must never go to logs or Telegram.
pub(super) fn reason(error: &str) -> Option<&'static str> {
    let lower = error.to_ascii_lowercase();
    // Match whole words in both prose and codes such as RATE_LIMIT_EXCEEDED.
    let words = || {
        lower
            .split(|c: char| !c.is_ascii_alphabetic())
            .filter(|w| !w.is_empty())
    };
    let mut previous = "";
    for word in words() {
        if word == "quota"
            || (matches!(previous, "rate" | "usage")
                && matches!(
                    word,
                    "limit" | "limits" | "limited" | "limiting" | "limiter"
                ))
        {
            return Some(QUOTA);
        }
        previous = word;
    }
    if words().any(|w| {
        matches!(
            w,
            "auth" | "authenticated" | "unauthenticated" | "authentication" | "unauthorized"
        )
    }) {
        Some("sign-in needed on the Mac")
    } else if lower.contains("isolation") {
        Some("isolation check needed on the Mac")
    } else if lower.contains("preflight failed") {
        Some("a reviewer wasn’t ready")
    } else if lower.contains("timed out") || lower.contains("timeout") {
        Some("took too long")
    } else {
        lower.contains("unavailable").then_some("unavailable")
    }
}

pub(super) type Checks = BTreeMap<Member, Check>;

/// Short calls that never ask a model. A review runs in `process`.
pub(super) enum Call<'a> {
    Doctor,
    Preview(&'a Assignment, &'a [Member], Member),
    Show(&'a Session),
}

/// The arguments of a deep review of a question on stdin.
pub(super) fn review_args(members: &[Member], by: Member) -> Vec<String> {
    let members: Vec<_> = members.iter().map(|m| m.key()).collect();
    [
        "run",
        "-",
        "--flow",
        "deep",
        "--by",
        by.key(),
        "--participants",
    ]
    .into_iter()
    .map(str::to_owned)
    .chain([members.join(",")])
    .collect()
}

pub(super) fn valid_id(id: &str) -> bool {
    id.len() == 16 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn parse(stdout: &[u8], success: bool, expected: Option<&str>) -> Result<Value, &'static str> {
    let json: Value = serde_json::from_slice(stdout).unwrap_or(Value::Null);
    let other = expected.is_some_and(|id| json["id"].as_str().is_some_and(|found| found != id));
    if other || success && (json["ok"] != true || expected.is_some() && json["id"].is_null()) {
        return Err(BAD_OUTPUT);
    }
    if !success && json["ok"] != false {
        return Err(FAILED);
    }
    Ok(json)
}

/// A nonzero exit of `doctor` is normal when just one participant failed.
/// It comes before anything is spent, so a mismatch shows here in time.
pub(super) fn checks(doctor: &Value) -> Result<Checks, &'static str> {
    match doctor["format"].as_u64() {
        Some(FORMAT) => {}
        Some(newer) if newer > FORMAT => return Err(OLD_TELLM),
        _ if doctor["participants"].is_null() => return Err(BAD_OUTPUT),
        _ => return Err(OLD_COUNCIL),
    }
    serde_json::from_value(doctor["participants"].clone()).map_err(|_| BAD_OUTPUT)
}

// Use a generated, owner-only file so Council places this text inside
// its SOURCE boundary. No Telegram path is ever used.
fn attach(
    command: &mut Command,
    assignment: &Assignment,
) -> Result<Option<tempfile::NamedTempFile>, &'static str> {
    let Some(text) = &assignment.source else {
        return Ok(None);
    };
    let mut file = tempfile::Builder::new()
        .prefix("source-")
        .suffix(".txt")
        .tempfile()
        .map_err(|_| FAILED)?;
    file.write_all(text.as_bytes()).map_err(|_| FAILED)?;
    command.arg("--file").arg(file.path());
    Ok(Some(file))
}

pub(super) async fn invoke(
    binary: &Path,
    call: Call<'_>,
    stop: &mut watch::Receiver<bool>,
) -> Result<Value, &'static str> {
    if *stop.borrow() {
        return Err(FAILED);
    }
    let mut command = Command::new(binary);
    command
        .arg("--json")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut source = None;
    let mut input = "";
    let mut expected = None;
    let mut limit = LIMIT;
    match call {
        Call::Doctor => {
            command.arg("doctor");
        }
        Call::Preview(assignment, members, by) => {
            command.args(review_args(members, by)).arg("--dry-run");
            input = &assignment.question;
            source = attach(&mut command, assignment)?;
        }
        Call::Show(session) => {
            if !valid_id(&session.id) {
                return Err(BAD_OUTPUT);
            }
            command.args(["show", &session.id]);
            expected = Some(session.id.as_str());
            limit = SESSION_LIMIT;
        }
    }
    let mut child = command.spawn().map_err(|_| FAILED)?;
    let mut stdin = child.stdin.take().ok_or(FAILED)?;
    let stdout = child.stdout.take().ok_or(FAILED)?;
    let stderr = child.stderr.take().ok_or(FAILED)?;
    let mut data = Vec::new();
    let mut diagnostics = Vec::new();
    let write = async move {
        stdin.write_all(input.as_bytes()).await?;
        drop(stdin);
        Ok::<_, std::io::Error>(())
    };
    let result = tokio::select! {
        biased;
        _ = stop.changed() => Err(FAILED),
        _ = tokio::time::sleep(TIME_LIMIT) => Err(TIMEOUT),
        result = async {
            tokio::try_join!(write, read_bounded(stdout, &mut data, limit),
                read_bounded(stderr, &mut diagnostics, 128 * 1024), child.wait())
        } => result.map_err(|_| FAILED),
    };
    drop(source);
    match result {
        Ok((_, _, _, status)) => parse(&data, status.success(), expected),
        Err(_) if data.len() as u64 > limit => Err(TOO_LARGE),
        Err(error) => Err(error),
    }
}
