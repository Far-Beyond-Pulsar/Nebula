//! Builder host processes. Each runs one job at a time and is kept for the
//! next job of the same plugin set. Dropping one kills it.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nebula_proto::host::{HostReply, HostRequest, MAX_MESSAGE};
use nebula_proto::{BuilderInfo, BuilderRef};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::task::JoinHandle;

use crate::lock;

/// How long a host has to say what it offers.
const DESCRIBE_TIMEOUT: Duration = Duration::from_secs(60);
/// The last of a host's standard error, kept to explain a crash.
const TAIL_LINES: usize = 20;
const TAIL_LINE: usize = 1000;

pub(crate) struct Host {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
    tail: Arc<Mutex<VecDeque<String>>>,
    stderr: JoinHandle<()>,
    pub version: String,
    pub builders: Vec<BuilderInfo>,
}

impl Drop for Host {
    fn drop(&mut self) {
        // The host leads its own process group, so this also ends what it
        // started. `id` is `None` once the child has been waited for, after
        // which the number may name another process.
        #[cfg(unix)]
        if let Some(id) = self.child.id() {
            // SAFETY: `killpg` only sends a signal.
            unsafe {
                libc::killpg(id as libc::pid_t, libc::SIGKILL);
            }
        }
        let _ = self.child.start_kill();
    }
}

async fn keep_tail(from: impl AsyncRead + Unpin, tail: Arc<Mutex<VecDeque<String>>>) {
    let mut from = from;
    let mut chunk = [0; 4096];
    let mut line = Vec::new();
    let push = |line: &mut Vec<u8>| {
        let mut tail = lock(&tail);
        if tail.len() == TAIL_LINES {
            tail.pop_front();
        }
        tail.push_back(String::from_utf8_lossy(line).into_owned());
        line.clear();
    };
    while let Ok(n @ 1..) = from.read(&mut chunk).await {
        for &byte in &chunk[..n] {
            if byte == b'\n' {
                push(&mut line);
            } else if line.len() < TAIL_LINE {
                line.push(byte);
            }
        }
    }
    if !line.is_empty() {
        push(&mut line);
    }
}

impl Host {
    async fn spawn(program: &Path, plugin_dir: &Path) -> Result<Self, String> {
        let mut command = std::process::Command::new(program);
        command.arg("--plugin-dir").arg(plugin_dir);
        // Plugins have no business with the cluster's keys.
        for key in [
            "NEBULA_CLUSTER_KEY",
            "NEBULA_SUBMIT_KEY",
            "NEBULA_ADMIN_KEY",
        ] {
            command.env_remove(key);
        }
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
        crate::low_priority(&mut command);
        let mut command = Command::from(command);
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let mut child = command
            .spawn()
            .map_err(|e| format!("cannot start {}: {e}", program.display()))?;
        let (Some(stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            return Err("the host has no pipes".into());
        };
        let tail = Arc::default();
        let mut host = Self {
            stderr: tokio::spawn(keep_tail(stderr, Arc::clone(&tail))),
            child,
            stdin,
            stdout,
            tail,
            version: String::new(),
            builders: Vec::new(),
        };
        let answer = tokio::time::timeout(DESCRIBE_TIMEOUT, async {
            host.send(&HostRequest::Describe).await?;
            host.recv().await
        })
        .await;
        match answer {
            Ok(Ok(HostReply::Builders {
                host_version,
                builders,
            })) => {
                host.version = host_version;
                host.builders = builders;
                Ok(host)
            }
            Ok(Ok(_)) => Err("the host did not describe itself".into()),
            Ok(Err(error)) => {
                let (status, tail) = host.died().await;
                let tail = tail.join("; ");
                Err(format!("the host did not start: {error}, {status}; {tail}"))
            }
            Err(_) => Err("the host did not answer in time".into()),
        }
    }

    pub async fn send(&mut self, request: &HostRequest) -> Result<(), String> {
        let body = bincode::serde::encode_to_vec(request, bincode::config::standard())
            .map_err(|e| e.to_string())?;
        let len = u32::try_from(body.len()).map_err(|_| "message too large")?;
        let mut frame = len.to_le_bytes().to_vec();
        frame.extend_from_slice(&body);
        let write = async {
            self.stdin.write_all(&frame).await?;
            self.stdin.flush().await
        };
        write.await.map_err(|e: std::io::Error| e.to_string())
    }

    /// The next reply. Not cancel safe: drop the host if this future is
    /// dropped half way.
    pub async fn recv(&mut self) -> Result<HostReply, String> {
        let len = self.stdout.read_u32_le().await.map_err(|e| e.to_string())?;
        if len > MAX_MESSAGE {
            return Err("message too large".into());
        }
        let mut body = vec![0; len as usize];
        self.stdout
            .read_exact(&mut body)
            .await
            .map_err(|e| e.to_string())?;
        bincode::serde::decode_from_slice(&body, bincode::config::standard())
            .map(|(reply, _)| reply)
            .map_err(|e| e.to_string())
    }

    /// How a host that stopped answering ended, and the last it said.
    pub async fn died(&mut self) -> (String, Vec<String>) {
        let wait = tokio::time::timeout(Duration::from_secs(1), self.child.wait());
        let status = match wait.await {
            Ok(Ok(status)) => status.to_string(),
            _ => {
                let _ = self.child.start_kill();
                "it had to be killed".into()
            }
        };
        // Something the host started may hold the pipe open, so do not wait
        // for long.
        let _ = tokio::time::timeout(Duration::from_secs(1), &mut self.stderr).await;
        (status, lock(&self.tail).iter().cloned().collect())
    }
}

/// The idle hosts of each plugin set.
pub(crate) struct Hosts {
    program: Option<PathBuf>,
    /// The most idle hosts kept for one set.
    keep: usize,
    idle: Mutex<HashMap<u64, Vec<Host>>>,
}

impl Hosts {
    pub fn new(program: Option<PathBuf>, keep: usize) -> Self {
        Self {
            program,
            keep,
            idle: Mutex::default(),
        }
    }

    async fn spawn(&self, plugin_dir: &Path) -> Result<Host, String> {
        let program = self
            .program
            .as_deref()
            .ok_or("this agent has no builder host")?;
        Host::spawn(program, plugin_dir).await
    }

    /// The version the host program says it is.
    pub async fn probe(&self, empty_dir: &Path) -> Result<String, String> {
        Ok(self.spawn(empty_dir).await?.version.clone())
    }

    /// A host of `set`, preferably an idle one that offers `builder`.
    pub async fn take(
        &self,
        set: u64,
        plugin_dir: &Path,
        builder: &BuilderRef,
    ) -> Result<Host, String> {
        loop {
            let idle = lock(&self.idle).get_mut(&set).and_then(Vec::pop);
            match idle {
                // One that ended while it waited is of no use, and one without
                // the builder may have started before its plugin arrived.
                Some(mut host) => {
                    let offers = host.builders.iter().any(|i| i.builder == *builder);
                    if offers && matches!(host.child.try_wait(), Ok(None)) {
                        return Ok(host);
                    }
                }
                None => return self.spawn(plugin_dir).await,
            }
        }
    }

    pub fn put(&self, set: u64, host: Host) {
        let mut idle = lock(&self.idle);
        let hosts = idle.entry(set).or_default();
        if hosts.len() < self.keep {
            hosts.push(host);
        }
    }

    pub fn forget(&self, set: u64) {
        lock(&self.idle).remove(&set);
    }

    pub fn clear(&self) {
        lock(&self.idle).clear();
    }
}
