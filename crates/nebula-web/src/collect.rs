//! What the page shows, gathered from the cluster. Nothing here changes the
//! cluster: it asks for its status, what ran on each lane, its plugin set and
//! the output of a build.
//!
//! A cluster forgets finished builds, so what was seen is kept here, with
//! limits, for as long as this program runs.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use nebula_client::Client;
use nebula_proto::wire::{BuildSummary, ClusterStatus, LaneRun};
use nebula_proto::{BuildId, Event, EventKind, LaneKind, Outcome, SetInfo};
use serde::Serialize;

/// The most lane runs, builds and compile lines that are kept.
pub const MAX_JOBS: usize = 20_000;
pub const MAX_BUILDS: usize = 20_000;
/// The most lines of one build's output that are given.
const MAX_LOG: usize = 3_000;
/// How long the next event of a build is waited for before the lines that
/// came are given.
const WAIT: Duration = Duration::from_millis(250);
/// The most askings for lane runs in one pass.
const PAGES: usize = 10;
const MAX_COMPILES: usize = 5_000;
/// How often the cluster is asked. A coordinator keeps 128 finished builds, so
/// a busy cluster must be asked often.
const EVERY: Duration = Duration::from_millis(500);

pub fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

#[derive(Clone, Serialize)]
pub struct Build {
    pub rev: u64,
    pub id: String,
    pub label: String,
    pub set: u64,
    pub jobs: u32,
    pub done: u32,
    pub failed: u32,
    pub seen_ns: u64,
}

/// One job on one lane.
#[derive(Clone, Serialize)]
pub struct Job {
    pub rev: u64,
    pub build: String,
    pub job: u32,
    pub label: String,
    pub title: String,
    pub machine: String,
    pub gpu: bool,
    pub index: u32,
    pub start_ns: u64,
    /// When its inputs were in and the work began.
    pub run_ns: Option<u64>,
    pub end_ns: Option<u64>,
    pub failed: bool,
}

/// Names one run: the cluster tells of it again when it changes.
pub type RunKey = (String, u32, String, bool, u32, u64);

/// A line a job wrote, or why it failed.
#[derive(Clone, Serialize)]
pub struct LogLine {
    pub title: String,
    pub text: String,
}

#[derive(Clone, Serialize)]
pub struct Compile {
    pub seq: u64,
    pub line: serde_json::Value,
}

#[derive(Default)]
pub struct State {
    /// Goes up with every change, so that a reader asks for what is newer than
    /// what it has.
    pub rev: u64,
    pub status: Option<ClusterStatus>,
    pub set: SetInfo,
    /// Why the cluster did not answer the last time.
    pub lost: Option<String>,
    pub builds: BTreeMap<String, Build>,
    build_order: VecDeque<String>,
    pub jobs: BTreeMap<RunKey, Job>,
    job_order: VecDeque<RunKey>,
    pub compiles: VecDeque<Compile>,
}

impl State {
    fn next(&mut self) -> u64 {
        self.rev += 1;
        self.rev
    }

    pub fn compile(&mut self, line: serde_json::Value) {
        let seq = self.next();
        self.compiles.push_back(Compile { seq, line });
        while self.compiles.len() > MAX_COMPILES {
            self.compiles.pop_front();
        }
    }

    /// Take in a build as the status lists it.
    fn build(&mut self, summary: &BuildSummary) {
        let id = summary.build.to_string();
        if let Some(known) = self.builds.get(&id) {
            if (known.done, known.failed) == (summary.done, summary.failed) {
                return;
            }
        }
        let rev = self.next();
        let known = self.builds.get(&id);
        let new = known.is_none();
        let seen_ns = known.map_or_else(now_ns, |b| b.seen_ns);
        self.builds.insert(
            id.clone(),
            Build {
                rev,
                id: id.clone(),
                label: summary.label.clone(),
                set: summary.set,
                jobs: summary.jobs,
                done: summary.done,
                failed: summary.failed,
                seen_ns,
            },
        );
        if new {
            self.build_order.push_back(id);
            while self.build_order.len() > MAX_BUILDS {
                if let Some(old) = self.build_order.pop_front() {
                    self.builds.remove(&old);
                }
            }
        }
    }

    /// Take in one run of the lane history, new or changed.
    pub fn run(&mut self, run: LaneRun) {
        let rev = self.next();
        let key: RunKey = (
            run.build.to_string(),
            run.job.0,
            run.machine.clone(),
            run.lane == LaneKind::Gpu,
            run.index,
            run.start_ns,
        );
        if !self.jobs.contains_key(&key) {
            self.job_order.push_back(key.clone());
            while self.job_order.len() > MAX_JOBS {
                if let Some(old) = self.job_order.pop_front() {
                    self.jobs.remove(&old);
                }
            }
        }
        let job = Job {
            rev,
            build: key.0.clone(),
            job: run.job.0,
            label: run.label,
            title: run.title,
            machine: run.machine,
            gpu: key.3,
            index: run.index,
            start_ns: run.start_ns,
            run_ns: run.run_ns,
            end_ns: run.end_ns,
            failed: run.succeeded == Some(false),
        };
        self.jobs.insert(key, job);
    }

    /// Take in a status.
    fn take(&mut self, mut status: ClusterStatus) {
        self.lost = None;
        let builds = std::mem::take(&mut status.builds);
        // Oldest first, so that the oldest are dropped first.
        for summary in builds.iter().rev() {
            self.build(summary);
        }
        self.next();
        self.status = Some(status);
    }

    fn unreachable(&mut self, why: String) {
        self.next();
        self.lost = Some(why);
    }
}

pub type Shared = Arc<Mutex<State>>;

pub fn lock(state: &Shared) -> MutexGuard<'_, State> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The line `event` adds to the output of its build, if any.
fn line(event: &Event, titles: &[String]) -> Option<LogLine> {
    let text = match &event.kind {
        EventKind::Log(text) => text,
        EventKind::Finished(Outcome::Failed(why)) => why,
        _ => return None,
    };
    let job = event.job.0;
    Some(LogLine {
        title: titles
            .get(job as usize)
            .cloned()
            .unwrap_or_else(|| format!("job {job}")),
        text: text.clone(),
    })
}

/// What the jobs of `build` wrote so far.
pub async fn output(client: &Client, build: BuildId) -> Result<Vec<LogLine>, String> {
    let titles = client
        .status(build)
        .await
        .map_err(|e| e.to_string())?
        .titles;
    let mut follow = client.follow(build);
    let mut lines = VecDeque::new();
    while let Ok(next) = tokio::time::timeout(WAIT, follow.next()).await {
        let Some(event) = next.map_err(|e| e.to_string())? else {
            break;
        };
        lines.extend(line(&event, &titles));
        if lines.len() > MAX_LOG {
            lines.pop_front();
        }
    }
    Ok(lines.into())
}

/// Ask the cluster until the program ends.
pub async fn collect(client: Arc<Client>, state: Shared) {
    let mut tick = tokio::time::interval(EVERY);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let (mut after, mut term) = (0, 0);
    loop {
        tick.tick().await;
        let status = match client.cluster().await {
            Ok(status) => status,
            Err(error) => {
                lock(&state).unreachable(error.to_string());
                continue;
            }
        };
        // A new leader numbers the history from its own start.
        if status.term != term {
            (after, term) = (0, status.term);
        }
        let stale_set = lock(&state).set.number != status.set;
        lock(&state).take(status);
        for _ in 0..PAGES {
            let Ok((runs, next)) = client.history(after).await else {
                break;
            };
            after = next;
            if runs.is_empty() {
                break;
            }
            let mut state = lock(&state);
            for run in runs {
                state.run(run);
            }
        }
        if stale_set {
            if let Ok(set) = client.plugins().await {
                let mut state = lock(&state);
                state.set = set;
                state.next();
            }
        }
    }
}
