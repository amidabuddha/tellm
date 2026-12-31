//! One review in a process of its own. Council reads its question from a
//! file and writes to files, so a restart of tellm neither ends the review
//! nor loses its result, and following it is the same before and after.
//!
//! The process holds a lock on its result file for as long as it lives. That
//! lock, not the saved process id, says whether it still runs, so a reused id
//! can never be taken for the review and stopped.
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::UNIX_EPOCH;

use serde_json::Value;
use tokio::process::Command;

use super::client::valid_id;

// A finished review prints every reply, its analysis and all syntheses.
const RESULT_LIMIT: u64 = 64 * 1024 * 1024;
const PROGRESS_LIMIT: u64 = 1024 * 1024;

pub(super) struct Files(PathBuf);

/// The public progress lines. Anything else Council reports is ignored and
/// never shown, because it can name files or accounts.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct Progress {
    pub id: Option<String>,
    pub step: Option<(u64, u64)>,
    pub stage: Option<String>,
    pub replies: Option<(u64, u64)>,
}

impl Progress {
    pub fn parse(text: &str) -> Self {
        let pair = |text: &str| -> Option<(u64, u64)> {
            let (n, of) = text.split_once(" of ")?;
            Some((n.parse().ok()?, of.parse().ok()?))
        };
        let mut progress = Self::default();
        for line in text.lines() {
            if let Some(id) = line.strip_prefix("session: ") {
                if progress.id.is_none() && valid_id(id) {
                    progress.id = Some(id.to_owned());
                }
            } else if let Some((step, name)) = line
                .strip_prefix("stage ")
                .and_then(|rest| rest.split_once(": "))
            {
                if let Some(step) = pair(step) {
                    progress.step = Some(step);
                    progress.stage = name.split_whitespace().next().map(str::to_owned);
                    progress.replies = None;
                }
            } else if let Some(replies) = line.strip_prefix("replies: ").and_then(pair) {
                progress.replies = Some(replies);
            }
        }
        progress
    }
}

impl Files {
    pub fn new(dir: &Path) -> Self {
        Self(dir.join("council-run"))
    }

    fn result_path(&self) -> PathBuf {
        self.0.join("result.json")
    }

    pub fn running(&self) -> bool {
        File::open(self.result_path())
            .is_ok_and(|file| matches!(file.try_lock_shared(), Err(TryLockError::WouldBlock)))
    }

    /// Starts Council with `args`, the question on stdin and the source as
    /// the only file, and returns its process id.
    pub fn launch(
        &self,
        binary: &Path,
        args: &[String],
        question: &str,
        source: Option<&str>,
    ) -> io::Result<u32> {
        // Only possible when the saved state was lost.
        if self.running() {
            return Err(io::Error::other("an unknown review is still running"));
        }
        self.clear();
        let started = self.spawn(binary, args, question, source);
        if started.is_err() {
            self.clear();
        }
        started
    }

    fn spawn(
        &self,
        binary: &Path,
        args: &[String],
        question: &str,
        source: Option<&str>,
    ) -> io::Result<u32> {
        let mut dir = fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut dir, 0o700);
        dir.create(&self.0)?;
        let create = |name: &str| {
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
            options.open(self.0.join(name))
        };
        create("question.txt")?.write_all(question.as_bytes())?;
        let result = create("result.json")?;
        result.try_lock().map_err(io::Error::from)?;

        let mut command = Command::new(binary);
        command
            .arg("--json")
            .args(args)
            .stdin(File::open(self.0.join("question.txt"))?)
            .stdout(Stdio::from(result))
            .stderr(create("progress.txt")?);
        if let Some(source) = source {
            create("source.txt")?.write_all(source.as_bytes())?;
            command.arg("--file").arg(self.0.join("source.txt"));
        }
        // Out of the terminal's reach, where Ctrl-C or closing the window
        // would end the review along with tellm.
        #[cfg(unix)]
        // SAFETY: setsid is async-signal-safe and touches no memory.
        unsafe {
            command.pre_exec(|| match libc::setsid() {
                -1 => Err(io::Error::last_os_error()),
                _ => Ok(()),
            });
        }
        // tokio reaps the child after its handle is dropped.
        let child = command.spawn()?;
        child
            .id()
            .ok_or_else(|| io::Error::other("Council ended at once"))
    }

    /// Asks the review to stop, or ends it when it doesn't listen.
    pub fn stop(&self, pid: u32, force: bool) {
        #[cfg(unix)]
        if pid > 1 && self.running() {
            let pid = pid as libc::pid_t;
            // It leads its own group. Asked nicely, it ends its children by
            // itself. Otherwise they have to go with it.
            let (target, signal) = if force {
                (-pid, libc::SIGKILL)
            } else {
                (pid, libc::SIGTERM)
            };
            // SAFETY: the lock shows that this process of ours still lives,
            // so its id belongs to it.
            unsafe {
                libc::kill(target, signal);
            }
        }
    }

    pub fn progress(&self) -> Progress {
        let mut bytes = Vec::new();
        if let Ok(file) = File::open(self.0.join("progress.txt")) {
            let _ = file.take(PROGRESS_LIMIT).read_to_end(&mut bytes);
        }
        Progress::parse(&String::from_utf8_lossy(&bytes))
    }

    /// What Council printed when it ended. Null after a crash.
    pub fn result(&self) -> Value {
        let read = || -> io::Result<Value> {
            let file = File::open(self.result_path())?;
            if file.metadata()?.len() > RESULT_LIMIT {
                return Err(io::Error::other("the result is too large"));
            }
            Ok(serde_json::from_reader(io::BufReader::new(file))?)
        };
        read().unwrap_or(Value::Null)
    }

    /// When Council last wrote something, for a review that ended while
    /// tellm was off.
    pub fn ended(&self) -> Option<u64> {
        ["result.json", "progress.txt"]
            .iter()
            .filter_map(|name| {
                let modified = fs::metadata(self.0.join(name)).ok()?.modified().ok()?;
                Some(modified.duration_since(UNIX_EPOCH).ok()?.as_secs())
            })
            .max()
    }

    pub fn clear(&self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
