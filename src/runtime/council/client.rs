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

const BAD_OUTPUT: &str = "Council returned an unexpected response. Check its version on the Mac.";
const FAILED: &str = "Council could not finish. Check its setup on the Mac.";
const TIMEOUT: &str = "Council timed out. Check its saved session on the Mac before retrying.";
pub(super) const QUOTA: &str = "quota or rate limit";
const LIMIT: u64 = 16 * 1024 * 1024;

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
}

impl Check {
    pub fn ready(&self) -> bool {
        self.ok && self.isolation_verified && !self.model.is_empty() && self.problems.is_empty()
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
    ["quota", "rate limit", "usage limit"]
        .iter()
        .any(|s| lower.contains(s))
        .then_some(QUOTA)
        .or_else(|| lower.contains("auth").then_some("sign-in needed"))
        .or_else(|| {
            lower
                .contains("isolation")
                .then_some("isolation check needed")
        })
        .or_else(|| lower.contains("unavailable").then_some("unavailable"))
}

pub(super) type Checks = BTreeMap<Member, Check>;

pub(super) enum Call<'a> {
    Doctor,
    Compare(&'a Assignment, &'a [Member]),
    Single(&'a Assignment, Member),
    Show(&'a Session),
    Discuss(&'a Session),
    Resume(&'a Session),
    Synthesize(&'a Session, Member),
    Reveal(&'a Session),
}

pub(super) fn valid_id(id: &str) -> bool {
    id.len() == 16 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// A failure may still carry a valid, resumable session. Keep the two
/// streams separate and retain only the early id from stderr.
pub(super) struct Output {
    pub json: Value,
    pub id: Option<String>,
}

impl Output {
    fn parse(
        stdout: &[u8],
        stderr: &[u8],
        success: bool,
        expected: Option<&str>,
    ) -> Result<Self, &'static str> {
        let early = std::str::from_utf8(stderr).ok().and_then(|lines| {
            lines
                .lines()
                .filter_map(|line| line.strip_prefix("session: "))
                .find(|id| valid_id(id))
        });
        let json: Value = serde_json::from_slice(stdout).unwrap_or(Value::Null);
        let id = json["id"].as_str().filter(|id| valid_id(id));
        if expected.zip(id).is_some_and(|(a, b)| a != b)
            || early.zip(id).is_some_and(|(a, b)| a != b)
        {
            return Err(BAD_OUTPUT);
        }
        let id = id.or(early).or(expected).map(str::to_owned);
        if success && (json["ok"] != true || expected.is_some() && json["id"].as_str() != expected)
        {
            return Err(BAD_OUTPUT);
        }
        if !success && json["ok"] != false && early.is_none() {
            return Err(FAILED);
        }
        Ok(Self { json, id })
    }

    pub fn checks(&self) -> Result<Checks, &'static str> {
        // A nonzero exit is normal when just one participant failed.
        serde_json::from_value(self.json["participants"].clone()).map_err(|_| BAD_OUTPUT)
    }
}

pub(super) async fn invoke(
    binary: &Path,
    call: Call<'_>,
    stop: &mut watch::Receiver<bool>,
) -> Result<Output, &'static str> {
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
    let single_task;
    let mut input = "";
    let mut expected = None;
    let mut timeout = Duration::from_secs(30 * 60);
    match call {
        Call::Doctor => {
            command.arg("doctor");
            timeout = Duration::from_secs(90);
        }
        Call::Compare(assignment, _) | Call::Single(assignment, _) => {
            if let Call::Compare(_, members) = call {
                command
                    .args(["compare", "-", "--claims", "--participants"])
                    .arg(
                        members
                            .iter()
                            .map(|m| m.key())
                            .collect::<Vec<_>>()
                            .join(","),
                    );
                input = &assignment.question;
            } else if let Call::Single(_, by) = call {
                // Council's one-participant command supports notes without
                // edits. Only the temporary copy can be a proposal target.
                if assignment.source.is_none() {
                    return Err(FAILED);
                }
                command.args(["propose", "-", "--by", by.key()]);
                single_task = format!(
                    "{}\nThis is a read-only review. Do not edit the source. Use the NO CHANGES format and put your full independent review in the explanation.",
                    assignment.question
                );
                input = &single_task;
            }
            if let Some(text) = &assignment.source {
                // Use a generated, owner-only file so Council places this text
                // inside its SOURCE boundary. No Telegram path is ever used.
                let mut file = tempfile::Builder::new()
                    .prefix("source-")
                    .suffix(".txt")
                    .tempfile()
                    .map_err(|_| FAILED)?;
                file.write_all(text.as_bytes()).map_err(|_| FAILED)?;
                command.arg("--file").arg(file.path());
                source = Some(file);
            }
        }
        Call::Show(session)
        | Call::Discuss(session)
        | Call::Resume(session)
        | Call::Synthesize(session, _)
        | Call::Reveal(session) => {
            if !valid_id(&session.id) {
                return Err(BAD_OUTPUT);
            }
            expected = Some(session.id.as_str());
            match call {
                Call::Show(_) => {
                    command.args(["show", &session.id]);
                }
                Call::Discuss(_) => {
                    command.args(["discuss", &session.id]);
                }
                Call::Resume(_) => {
                    command.args(["resume", &session.id]);
                }
                Call::Synthesize(_, by) => {
                    command.args(["synthesize", &session.id, "--by", by.key()]);
                }
                Call::Reveal(_) => {
                    command.args(["reveal", &session.id]);
                }
                _ => unreachable!(),
            }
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
        _ = tokio::time::sleep(timeout) => Err(TIMEOUT),
        result = async {
            tokio::try_join!(write, read_bounded(stdout, &mut data, LIMIT),
                read_bounded(stderr, &mut diagnostics, 128 * 1024), child.wait())
        } => result.map_err(|_| FAILED),
    };
    drop(source);
    match result {
        Ok((_, _, _, status)) => Output::parse(&data, &diagnostics, status.success(), expected),
        Err(error) => {
            // Let Council stop its CLI children and clean up their workspaces.
            #[cfg(unix)]
            if let Some(pid) = child.id() {
                // SAFETY: this is our own child, not yet reaped.
                unsafe {
                    libc::kill(pid as libc::pid_t, libc::SIGTERM);
                }
            }
            if tokio::time::timeout(Duration::from_secs(10), child.wait())
                .await
                .is_err()
            {
                let _ = child.kill().await;
            }
            // The CLI prints its session id before it starts a paid call.
            // Retain that id on interruption even without a JSON response.
            if !*stop.borrow() && matches!(call, Call::Compare(..)) {
                return Output::parse(&[], &diagnostics, false, expected).map_err(|_| error);
            }
            Err(error)
        }
    }
}
