//! Running the jobs an agent is given, from fetching to a delivered result.

use std::cell::RefCell;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use nebula_proto::host::{HostReply, HostRequest};
use nebula_proto::wire::{AgentEvent, JobResult, Lease, Request, Response, Running};
use nebula_proto::{BlobId, BuildId, EventKind, JobId, LaneKind, Outcome, Step};
use tokio::task::AbortHandle;

use crate::blobs::Unfetched;
use crate::store::Pin;
use crate::{lock, Builtin, BuiltinJob, Shared};

pub(crate) type Key = (BuildId, JobId);

/// The longest log line kept, in bytes.
const MAX_LINE: usize = 4096;

/// A job the agent holds, until its result is accepted.
pub(crate) struct Job {
    pub running: Running,
    pub set: u64,
    task: AbortHandle,
}

/// Take a job, or note the new leader's term for one already held.
pub(crate) fn start(shared: &Arc<Shared>, lease: Lease) {
    let key = (lease.running.build, lease.running.job);
    let mut jobs = lock(&shared.jobs);
    if let Some(job) = jobs.get_mut(&key) {
        if lease.running.term >= job.running.term {
            job.running = lease.running;
        }
        return;
    }
    let running = lease.running;
    let set = lease.set;
    // The task cannot remove itself before it is inserted: that takes the
    // lock held here.
    let task = tokio::spawn(run(shared.clone(), lease)).abort_handle();
    jobs.insert(key, Job { running, set, task });
}

/// Stop a job, killing what runs it. No result is sent.
pub(crate) fn cancel(shared: &Shared, key: Key) {
    if let Some(job) = lock(&shared.jobs).remove(&key) {
        job.task.abort();
        shared.outbox.poke();
    }
}

pub(crate) fn stop_all(shared: &Shared) {
    for (_, job) in lock(&shared.jobs).drain() {
        job.task.abort();
    }
}

pub(crate) fn sets_in_use(shared: &Shared) -> HashSet<u64> {
    lock(&shared.jobs).values().map(|job| job.set).collect()
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos() as u64)
}

/// What one job reports while it runs.
struct Report {
    shared: Arc<Shared>,
    key: Key,
    lines: AtomicU32,
}

impl Report {
    fn send(&self, kind: EventKind) {
        self.shared.outbox.push(AgentEvent {
            build: self.key.0,
            job: self.key.1,
            at_ns: now_ns(),
            kind,
        });
    }

    fn step(&self, step: Step) {
        self.send(EventKind::Step(step));
    }

    /// Add to the job's log, within the limits on its lines.
    fn log(&self, text: &str) {
        let max = self.shared.config.max_log_lines;
        for line in text.lines() {
            let n = self.lines.fetch_add(1, Ordering::Relaxed);
            if n >= max {
                if n == max {
                    self.send(EventKind::Log(format!("(the log stops after {max} lines)")));
                }
                return;
            }
            let mut end = line.len().min(MAX_LINE);
            while !line.is_char_boundary(end) {
                end -= 1;
            }
            self.send(EventKind::Log(line[..end].to_string()));
        }
    }
}

/// A job's own folder, removed with it.
struct JobDir(PathBuf);

impl Drop for JobDir {
    fn drop(&mut self) {
        // On a thread of its own: deleting waits for a busy disk, and this
        // may be one of the threads the heartbeats are sent from.
        let dir = std::mem::take(&mut self.0);
        std::thread::spawn(move || {
            let _ = std::fs::remove_dir_all(dir);
        });
    }
}

/// The files of a job, kept in place while it runs.
struct Files {
    input: PathBuf,
    needed: Vec<PathBuf>,
    output: PathBuf,
    _dir: JobDir,
    _pins: Vec<Pin>,
}

/// Why a job made no output.
enum Ended {
    /// It failed, and the leader is told so.
    Failed(String),
    /// This machine could not get what the job needs. That says nothing about
    /// the job, so no result is sent: the leader misses it from the jobs held
    /// here and gives it out again.
    GivenUp(String),
}

impl From<String> for Ended {
    fn from(error: String) -> Self {
        Ended::Failed(error)
    }
}

impl From<Unfetched> for Ended {
    fn from(error: Unfetched) -> Self {
        if error.away {
            Ended::GivenUp(error.message)
        } else {
            Ended::Failed(error.message)
        }
    }
}

async fn run(shared: Arc<Shared>, lease: Lease) {
    let key = (lease.running.build, lease.running.job);
    let report = Arc::new(Report {
        shared: shared.clone(),
        key,
        lines: AtomicU32::new(0),
    });
    // The output stays pinned until a leader has the result.
    let (outcome, output, _pin) = match execute(&report, &lease).await {
        Ok((blob, pin)) => (Outcome::Succeeded, Some(blob), Some(pin)),
        Err(Ended::Failed(error)) => {
            tracing::warn!(build = %key.0, job = key.1 .0, builder = %lease.builder.id, "the job failed: {error}");
            (Outcome::Failed(error), None, None)
        }
        Err(Ended::GivenUp(why)) => {
            tracing::warn!(build = %key.0, job = key.1 .0, "giving the job up: {why}");
            report.log(&format!("giving the job up: {why}"));
            lock(&shared.jobs).remove(&key);
            shared.outbox.poke();
            return;
        }
    };
    deliver(&shared, key, outcome, output).await;
    lock(&shared.jobs).remove(&key);
    shared.outbox.poke();
}

async fn fetch_files(shared: &Shared, lease: &Lease) -> Result<Files, Ended> {
    let blobs: Vec<BlobId> = std::iter::once(lease.input)
        .chain(lease.needed.iter().copied())
        .collect();
    let pins = blobs.iter().map(|&blob| shared.store.pin(blob)).collect();
    let mut paths = Vec::new();
    for blob in blobs {
        let sources: Vec<String> = lease
            .sources
            .iter()
            .filter(|(id, _)| *id == blob)
            .flat_map(|(_, addresses)| addresses.iter().cloned())
            .collect();
        paths.push(shared.blobs.fetch(&shared.cluster, blob, &sources).await?);
    }
    let n = shared.next_job.fetch_add(1, Ordering::Relaxed);
    let dir = JobDir(shared.config.data_dir.join("jobs").join(n.to_string()));
    std::fs::create_dir_all(&dir.0).map_err(|e| e.to_string())?;
    let input = paths.remove(0);
    Ok(Files {
        input,
        needed: paths,
        output: dir.0.join("output"),
        _dir: dir,
        _pins: pins,
    })
}

async fn execute(report: &Arc<Report>, lease: &Lease) -> Result<(BlobId, Pin), Ended> {
    let shared = &report.shared;
    report.step(Step::Fetch);
    let files = fetch_files(shared, lease).await?;
    let gpu = (lease.running.lane == LaneKind::Gpu).then_some(lease.running.index);
    let builtin = shared
        .config
        .builtins
        .iter()
        .find(|builtin| builtin.builder() == lease.builder);
    let files = match builtin {
        Some(builtin) => {
            report.step(Step::Run);
            run_builtin(report, builtin.clone(), files, gpu).await?
        }
        None => run_hosted(report, lease, files, gpu).await?,
    };
    report.step(Step::Upload);
    let store = shared.store.clone();
    let output = tokio::task::spawn_blocking(move || {
        let temp = store.temp_path();
        std::fs::rename(&files.output, &temp)
            .map_err(|e| format!("the builder wrote no output: {e}"))?;
        // Pin before adopting, so that it cannot be evicted in between.
        let (blob, _) = crate::store::hash_file(&temp).map_err(|e| e.to_string())?;
        let pin = store.pin(blob);
        store.adopt(&temp, Some(blob)).map_err(|e| e.to_string())?;
        Ok((blob, pin))
    })
    .await
    .map_err(|e| e.to_string())?;
    output.map_err(Ended::Failed)
}

/// Raises a flag when the job's task ends, also by being cancelled.
struct Cancel(Arc<AtomicBool>);

impl Drop for Cancel {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

async fn run_builtin(
    report: &Arc<Report>,
    builtin: Arc<dyn Builtin>,
    files: Files,
    gpu: Option<u32>,
) -> Result<Files, Ended> {
    let cancel = Cancel(Arc::default());
    let cancelled = cancel.0.clone();
    let report = report.clone();
    let (done, result) = tokio::sync::oneshot::channel();
    let runtime = tokio::runtime::Handle::current();
    // The thread owns the files, so they stay while it works even if the job
    // is cancelled under it.
    std::thread::Builder::new()
        .name("nebula-builtin".into())
        .spawn(move || {
            crate::machine::low_thread_priority();
            let shared = &report.shared;
            let pins = RefCell::new(Vec::new());
            // Why a fetch failed, if the machines that have a blob were away.
            let away = RefCell::new(None);
            let outcome = builtin.run(BuiltinJob {
                input: &files.input,
                needed: &files.needed,
                output: &files.output,
                fetch: &|blob| {
                    pins.borrow_mut().push(shared.store.pin(blob));
                    runtime
                        .block_on(shared.blobs.fetch(&shared.cluster, blob, &[]))
                        .map_err(|error| {
                            // The client uploaded it, so only the client can
                            // bring back a file that no machine has: fail at
                            // once, with the reason, and it sends it again.
                            if error.away && !error.nowhere {
                                *away.borrow_mut() = Some(error.message.clone());
                            }
                            error.message
                        })
                },
                log: &|line| report.log(line),
                cancelled: &cancelled,
                gpu,
            });
            let _ = done.send(match (outcome, away.take()) {
                (Ok(()), _) => Ok(files),
                (Err(_), Some(why)) => Err(Ended::GivenUp(why)),
                (Err(error), None) => Err(Ended::Failed(error)),
            });
        })
        .map_err(|e| e.to_string())?;
    result
        .await
        .map_err(|_| Ended::Failed("the builder crashed".to_string()))?
}

async fn run_hosted(
    report: &Report,
    lease: &Lease,
    files: Files,
    gpu: Option<u32>,
) -> Result<Files, Ended> {
    let shared = &report.shared;
    // A set that is not here says nothing about the job.
    let plugin_dir: PathBuf = shared.sets.dir(lease.set).await.map_err(Ended::GivenUp)?;
    let mut host = shared
        .hosts
        .take(lease.set, Path::new(&plugin_dir), &lease.builder)
        .await?;
    let offered = host
        .builders
        .iter()
        .any(|info| info.builder == lease.builder);
    if !offered {
        let message = format!(
            "the host offers no builder \"{}\" version {} in plugin set {}",
            lease.builder.id, lease.builder.version, lease.set
        );
        shared.hosts.put(lease.set, host);
        return Err(message.into());
    }
    report.step(Step::Run);
    let request = HostRequest::Run {
        builder: lease.builder.clone(),
        input: files.input.clone(),
        needed: files.needed.clone(),
        output: files.output.clone(),
        gpu,
    };
    let mut answer = host.send(&request).await;
    while answer.is_ok() {
        match host.recv().await {
            Ok(HostReply::Log(line)) => report.log(&line),
            Ok(HostReply::Done) => {
                shared.hosts.put(lease.set, host);
                return Ok(files);
            }
            Ok(HostReply::Failed(error)) => {
                shared.hosts.put(lease.set, host);
                return Err(error.into());
            }
            Ok(HostReply::Builders { .. }) => answer = Err("an unexpected reply".into()),
            Err(error) => answer = Err(error),
        }
    }
    let error = answer.err().unwrap_or_default();
    let (status, tail) = host.died().await;
    for line in tail {
        report.log(&format!("host stderr: {line}"));
    }
    Err(format!("the builder host crashed ({status}; {error})").into())
}

/// Send the result until a leader takes it.
async fn deliver(shared: &Shared, key: Key, outcome: Outcome, output: Option<BlobId>) {
    // The job's last lines, and that the output is here, go out first.
    let mark = shared.outbox.mark();
    let mut wait = Duration::from_millis(50);
    loop {
        shared.outbox.wait_sent(mark).await;
        let Some(running) = lock(&shared.jobs).get(&key).map(|job| job.running) else {
            return;
        };
        let result = Request::Finished(Box::new(JobResult {
            name: shared.config.name.clone(),
            running,
            outcome: outcome.clone(),
            output,
        }));
        match shared.cluster.call(&result, Duration::from_secs(1)).await {
            Ok(Response::Ok | Response::Orders(_)) => return,
            Ok(Response::Unknown) => {
                shared.register_needed.store(true, Ordering::SeqCst);
                shared.outbox.poke();
            }
            Ok(other) => tracing::warn!("a result was answered with {other:?}"),
            Err(error) => tracing::debug!("a result cannot be delivered yet: {error}"),
        }
        tokio::time::sleep(wait).await;
        wait = (wait * 2).min(Duration::from_secs(1));
    }
}
