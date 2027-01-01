//! What the page shows, gathered from the cluster. Nothing here changes the
//! cluster: it asks for its status and its plugin set, and follows builds.
//!
//! A cluster forgets finished builds, so what was seen is kept here, with
//! limits, for as long as this program runs.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use nebula_client::Client;
use nebula_proto::wire::{BuildSummary, ClusterStatus, JobState};
use nebula_proto::{BuildId, Event, EventKind, LaneKind, Outcome, SetInfo, Step};
use serde::Serialize;

/// The most jobs, builds, log lines and compile lines that are kept.
pub const MAX_JOBS: usize = 20_000;
pub const MAX_BUILDS: usize = 20_000;
const MAX_LOG: usize = 3_000;
const MAX_COMPILES: usize = 5_000;
/// How often the cluster is asked for its status. A coordinator keeps 128
/// finished builds, so a busy cluster must be asked often.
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

#[derive(Clone, Default, Serialize)]
pub struct Job {
    pub rev: u64,
    pub build: String,
    pub job: u32,
    pub title: String,
    /// The agent that ran it, by name.
    pub machine: Option<String>,
    pub gpu: bool,
    pub index: u32,
    pub start_ns: Option<u64>,
    /// When its inputs were in and the work began.
    pub run_ns: Option<u64>,
    pub end_ns: Option<u64>,
    /// "ok", "cached", "failed" or "skipped".
    pub outcome: Option<&'static str>,
    pub error: Option<String>,
}

/// A line a job wrote, or why it failed.
#[derive(Clone, Serialize)]
pub struct LogLine {
    pub seq: u64,
    pub build: String,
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
    pub jobs: BTreeMap<(String, u32), Job>,
    job_order: VecDeque<(String, u32)>,
    pub log: VecDeque<LogLine>,
    pub compiles: VecDeque<Compile>,
}

impl State {
    fn next(&mut self) -> u64 {
        self.rev += 1;
        self.rev
    }

    fn log(&mut self, build: &str, title: &str, text: String) {
        let seq = self.next();
        self.log.push_back(LogLine {
            seq,
            build: build.to_owned(),
            title: title.to_owned(),
            text,
        });
        while self.log.len() > MAX_LOG {
            self.log.pop_front();
        }
    }

    pub fn compile(&mut self, line: serde_json::Value) {
        let seq = self.next();
        self.compiles.push_back(Compile { seq, line });
        while self.compiles.len() > MAX_COMPILES {
            self.compiles.pop_front();
        }
    }

    /// Take in a build as the status lists it. True the first time.
    fn build(&mut self, summary: &BuildSummary) -> bool {
        let id = summary.build.to_string();
        if let Some(known) = self.builds.get(&id) {
            if (known.done, known.failed) == (summary.done, summary.failed) {
                return false;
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
        new
    }

    /// The record of one job, made on first use.
    fn job(&mut self, build: &str, job: u32) -> &mut Job {
        let rev = self.next();
        let key = (build.to_owned(), job);
        if !self.jobs.contains_key(&key) {
            self.job_order.push_back(key.clone());
            while self.job_order.len() > MAX_JOBS {
                if let Some(old) = self.job_order.pop_front() {
                    self.jobs.remove(&old);
                }
            }
        }
        let record = self.jobs.entry(key).or_insert_with(|| Job {
            build: build.to_owned(),
            job,
            title: format!("job {job}"),
            ..Job::default()
        });
        record.rev = rev;
        record
    }

    /// Take in one event of `build`. `titles` and `machines` are the build's,
    /// as its status names them.
    pub fn event(&mut self, build: &str, event: &Event, titles: &[String], machines: &[String]) {
        let id = event.job.0;
        let title = titles.get(id as usize).cloned();
        let record = self.job(build, id);
        if let Some(title) = title {
            record.title = title;
        }
        match &event.kind {
            EventKind::Started {
                machine,
                lane,
                index,
            } => {
                record.machine = machines.get(machine.0 as usize).cloned();
                record.gpu = *lane == LaneKind::Gpu;
                record.index = *index;
                record.start_ns = Some(event.at_ns);
                record.run_ns = None;
                record.end_ns = None;
                record.outcome = None;
                record.error = None;
            }
            EventKind::Step(Step::Run) => record.run_ns = Some(event.at_ns),
            EventKind::Step(_) => {}
            EventKind::Log(line) => {
                let title = record.title.clone();
                let line = line.clone();
                self.log(build, &title, line);
            }
            EventKind::Finished(outcome) => {
                record.end_ns = Some(event.at_ns);
                let (word, error) = match outcome {
                    Outcome::Succeeded => ("ok", None),
                    Outcome::Cached => ("cached", None),
                    Outcome::Skipped => ("skipped", None),
                    Outcome::Failed(why) => ("failed", Some(why.clone())),
                };
                record.outcome = Some(word);
                record.error.clone_from(&error);
                if let Some(why) = error {
                    let title = record.title.clone();
                    self.log(build, &title, why);
                }
            }
        }
    }

    /// Take in a status; gives the builds not seen before.
    fn take(&mut self, mut status: ClusterStatus) -> Vec<BuildId> {
        self.lost = None;
        let builds = std::mem::take(&mut status.builds);
        // Oldest first, so that the oldest are dropped first.
        let new = builds
            .iter()
            .rev()
            .filter(|summary| self.build(summary))
            .map(|summary| summary.build)
            .collect();
        self.next();
        self.status = Some(status);
        new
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

/// Follow one build until every event of it was taken in.
async fn follow(client: Arc<Client>, state: Shared, build: BuildId) {
    let id = build.to_string();
    let mut titles = Vec::new();
    let mut machines = Vec::new();
    let mut states = Vec::new();
    if let Ok(status) = client.status(build).await {
        titles = status.titles;
        machines = status.machines;
        states = status.jobs;
    }
    let mut events = client.follow(build);
    let mut failures = 0;
    loop {
        match events.next().await {
            Ok(Some(event)) => {
                failures = 0;
                // A machine is numbered when it first takes a job of the build.
                let unnamed = matches!(
                    &event.kind,
                    EventKind::Started { machine, .. } if machine.0 as usize >= machines.len()
                );
                if unnamed {
                    if let Ok(status) = client.status(build).await {
                        titles = status.titles;
                        machines = status.machines;
                    }
                }
                lock(&state).event(&id, &event, &titles, &machines);
            }
            Ok(None) => break,
            Err(_) => {
                failures += 1;
                if failures > 10 {
                    break;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
    }
    // The cluster may have dropped a finished build's events before they were
    // asked for. Keep what its status said, without times.
    let mut state = lock(&state);
    for (job, done) in states.iter().enumerate() {
        let JobState::Done { outcome, .. } = done else {
            continue;
        };
        if state.jobs.contains_key(&(id.clone(), job as u32)) {
            continue;
        }
        let record = state.job(&id, job as u32);
        if let Some(title) = titles.get(job) {
            record.title.clone_from(title);
        }
        record.outcome = Some(match outcome {
            Outcome::Succeeded => "ok",
            Outcome::Cached => "cached",
            Outcome::Skipped => "skipped",
            Outcome::Failed(_) => "failed",
        });
    }
}

/// Ask the cluster until the program ends.
pub async fn collect(client: Client, state: Shared) {
    let client = Arc::new(client);
    let mut tick = tokio::time::interval(EVERY);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tick.tick().await;
        let status = match client.cluster().await {
            Ok(status) => status,
            Err(error) => {
                lock(&state).unreachable(error.to_string());
                continue;
            }
        };
        let stale_set = lock(&state).set.number != status.set;
        let new = lock(&state).take(status);
        for build in new {
            tokio::spawn(follow(client.clone(), state.clone(), build));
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
