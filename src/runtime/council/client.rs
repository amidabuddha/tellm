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
        Some("sign-in needed")
    } else if lower.contains("isolation") {
        Some("isolation check needed")
    } else if lower.contains("timed out") || lower.contains("timeout") {
        Some("timed out")
    } else {
        lower.contains("unavailable").then_some("unavailable")
    }
}

pub(super) type Checks = BTreeMap<Member, Check>;

pub(super) enum Call<'a> {
    Doctor,
    Preview(&'a Assignment, &'a [Member], Member),
    Full(&'a Assignment, &'a [Member], Member),
    Single(&'a Assignment, Member),
    Show(&'a Session),
    Finish(&'a Session),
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
            || expected.zip(early).is_some_and(|(a, b)| a != b)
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

// Council reuses the assignment in every round, including on --from. Only
// the synthesis header asks for a synthesis before the ASSIGNMENT block.
// Describe the separator inline so an initial answer has no template to copy.
const SYNTHESIS: &str = "

[Delivery note. Ignore this entire note during answers, discussion, defense and reassessment. Follow each round’s required format. Never turn this note into a claim or review it.
Only if the instructions BEFORE the ASSIGNMENT block ask you to write a synthesis, begin with a self-contained plain-text answer in the language of the original question or selected material.
Lead with the conclusion, recommended action and main reason. Summarize genuine agreement, material disagreements and remaining uncertainty. Never infer consensus from silence. Omit Markdown, labels and debate history here.
Use 2–4 sentences for simple questions. Stay within 500 words and 3000 characters even for complex questions.
Then print \"--- DETAILS ---\" alone on a line and give the full synthesis with evidence, blind labels and remaining objections.]";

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
    let task;
    let mut input = "";
    let expected = match call {
        Call::Show(s) | Call::Finish(s) => {
            if !valid_id(&s.id) {
                return Err(BAD_OUTPUT);
            }
            Some(s.id.as_str())
        }
        _ => None,
    };
    let timeout = match call {
        Call::Doctor | Call::Preview(..) => Duration::from_secs(90),
        // A deep workflow can run all five stages in one process.
        Call::Full(..) | Call::Finish(_) => Duration::from_secs(5 * 30 * 60),
        _ => Duration::from_secs(30 * 60),
    };
    let limit = match call {
        Call::Full(..) | Call::Show(_) | Call::Finish(_) => SESSION_LIMIT,
        _ => LIMIT,
    };
    match call {
        Call::Doctor => {
            command.arg("doctor");
        }
        Call::Preview(assignment, members, by) | Call::Full(assignment, members, by) => {
            if !members.contains(&by) {
                return Err(BAD_OUTPUT);
            }
            command.args(["run", "-", "--flow", "deep", "--by", by.key()]);
            if matches!(call, Call::Preview(..)) {
                command.arg("--dry-run");
            }
            command.arg("--participants").arg(
                members
                    .iter()
                    .map(|m| m.key())
                    .collect::<Vec<_>>()
                    .join(","),
            );
            task = format!("{}{SYNTHESIS}", assignment.question);
            input = &task;
            source = attach(&mut command, assignment)?;
        }
        Call::Single(assignment, by) => {
            // Council's one-participant command supports notes without
            // edits. Only the temporary copy can be a proposal target.
            if assignment.source.is_none() {
                return Err(FAILED);
            }
            command.args(["propose", "-", "--by", by.key()]);
            task = format!(
                "{}\nThis is a read-only review. Do not edit the source. Use the NO CHANGES format and put your independent review in the explanation. Lead with your conclusion, recommendation, reasoning and any important uncertainty. Use the user’s language and plain text, at most 500 words and 3000 characters.",
                assignment.question
            );
            input = &task;
            source = attach(&mut command, assignment)?;
        }
        Call::Show(session) => {
            command.args(["show", &session.id]);
        }
        Call::Finish(session) => {
            if !session.members.contains(&session.writer) {
                return Err(BAD_OUTPUT);
            }
            command.args([
                "run",
                "--from",
                &session.id,
                "--flow",
                "deep",
                "--by",
                session.writer.key(),
            ]);
        }
    }
    if input.len() > 1024 * 1024 {
        return Err("The Council question is too long. No calls made.");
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
            tokio::try_join!(write, read_bounded(stdout, &mut data, limit),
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
            if !*stop.borrow() && matches!(call, Call::Full(..) | Call::Finish(_)) {
                return Output::parse(&[], &diagnostics, false, expected).map_err(|_| error);
            }
            if data.len() as u64 > limit {
                return Err(TOO_LARGE);
            }
            Err(error)
        }
    }
}
