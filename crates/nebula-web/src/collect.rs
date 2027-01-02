//! What the page shows, gathered from the cluster. Nothing here changes the
//! cluster: it asks for its status, what ran on each lane, why a failed run
//! failed, the compiles `nebula-rustc` told it of, its plugin set and the
//! output of a build.
//!
//! A cluster forgets finished builds, so what was seen is kept here, with
//! limits, for as long as this program runs.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use nebula_client::Client;
use nebula_proto::wire::{BuildSummary, ClusterStatus, CompileNote, JobState, LaneRun};
use nebula_proto::{BuildId, Event, EventKind, LaneKind, Outcome, SetInfo, Step};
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
/// The most of a failed run's reason and lines that is kept.
const MAX_WHY: usize = 4_000;
const MAX_LINES: usize = 40;
const MAX_LINE: usize = 400;
/// How often a failed run's reason is asked for, and how many at once.
const TRIES: u8 = 3;
const ASKED_AT_ONCE: usize = 8;

const FORGOTTEN: &str = "The cluster no longer remembers this compile (it keeps the latest 128 \
    finished builds), so what it wrote is gone.";
const NO_REASON: &str = "The cluster gave no reason.";
const NO_ANSWER: &str = "The cluster did not answer when asked why.";
const GIVEN_UP: &str = "The agent gave it up before it ran, while taking in its inputs, or was \
    lost then. The cluster does not record why.";
const LOST: &str = "The agent was lost, or gave it up, while it ran. The cluster does not record \
    why.";
/// How an agent says in the log of a job why it gives the job up.
const GIVING_UP: &str = "giving the job up: ";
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
    /// The cache answered it: no agent ran it.
    pub cached: bool,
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
    /// Why the cluster says it failed, once asked.
    pub why: Option<String>,
    /// The lines it wrote, once asked.
    pub lines: Vec<String>,
    /// Why there is no reason to show.
    pub missing: Option<&'static str>,
}

/// What the cluster said about a failed run.
#[derive(Default)]
pub struct Told {
    why: Option<String>,
    lines: Vec<String>,
    missing: Option<&'static str>,
}

/// A failed run whose reason is to be asked for.
pub struct Ask {
    key: RunKey,
    build: BuildId,
    tries: u8,
}

/// Names one compile line.
type CompileKey = (String, u64, u64, String);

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
    /// The crate and times of each compile kept, so that one told both by the
    /// report and by the cluster is shown once.
    compile_keys: BTreeSet<CompileKey>,
    asks: VecDeque<Ask>,
    /// The builds that had a run on a lane.
    ran: BTreeSet<String>,
    /// Finished compiles of which no run was seen, to ask whether the cache
    /// answered them.
    unsure: VecDeque<BuildId>,
}

impl State {
    fn next(&mut self) -> u64 {
        self.rev += 1;
        self.rev
    }

    pub fn compile(&mut self, line: serde_json::Value) {
        if let Some(key) = compile_key(&line) {
            if !self.compile_keys.insert(key) {
                return;
            }
        }
        let seq = self.next();
        self.compiles.push_back(Compile { seq, line });
        while self.compiles.len() > MAX_COMPILES {
            if let Some(key) = self.compiles.pop_front().and_then(|c| compile_key(&c.line)) {
                self.compile_keys.remove(&key);
            }
        }
    }

    /// Take in a compile `nebula-rustc` told the cluster of, as the report
    /// would have said it.
    pub fn note(&mut self, note: CompileNote) {
        self.compile(serde_json::json!({
            "crate": note.name,
            "package": note.package,
            "version": note.version,
            "place": note.place,
            "code": note.code,
            "why": note.why,
            "exit": note.exit,
            "host": note.host,
            "start_ms": note.start_ms,
            "end_ms": note.end_ms,
        }));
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
        let cached = known.is_some_and(|b| b.cached);
        let just_done = summary.done == summary.jobs && !known.is_some_and(|b| b.done == b.jobs);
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
                cached,
            },
        );
        if just_done && summary.failed == 0 && summary.label.starts_with("rustc ") {
            self.unsure.push_back(summary.build);
        }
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
        let failed = run.succeeded == Some(false);
        if failed && !self.jobs.get(&key).is_some_and(|j| j.failed) {
            self.asks.push_back(Ask {
                key: key.clone(),
                build: run.build,
                tries: 0,
            });
        }
        self.ran.insert(key.0.clone());
        if let Some(build) = self.builds.get_mut(&key.0).filter(|b| b.cached) {
            // Its run came after the build was taken to need none.
            (build.cached, build.rev) = (false, rev);
        }
        let known = self.jobs.get(&key);
        let (why, lines, missing) = known
            .map(|j| (j.why.clone(), j.lines.clone(), j.missing))
            .unwrap_or_default();
        if !self.jobs.contains_key(&key) {
            self.job_order.push_back(key.clone());
            while self.job_order.len() > MAX_JOBS {
                if let Some(old) = self.job_order.pop_front() {
                    self.jobs.remove(&old);
                    self.ran.remove(&old.0);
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
            failed,
            why,
            lines,
            missing,
        };
        self.jobs.insert(key, job);
    }

    /// Finished compiles that no run was seen of, at most `at_most`.
    fn unsure(&mut self, at_most: usize) -> Vec<BuildId> {
        let mut out = Vec::new();
        while out.len() < at_most {
            let Some(build) = self.unsure.pop_front() else {
                break;
            };
            if !self.ran.contains(&build.to_string()) {
                out.push(build);
            }
        }
        out
    }

    fn cached(&mut self, build: BuildId) {
        let rev = self.next();
        if let Some(build) = self.builds.get_mut(&build.to_string()) {
            (build.cached, build.rev) = (true, rev);
        }
    }

    fn told(&mut self, key: &RunKey, told: Told) {
        let rev = self.next();
        if let Some(job) = self.jobs.get_mut(key) {
            job.rev = rev;
            job.why = told.why;
            job.lines = told.lines;
            job.missing = told.missing;
        }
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

    pub fn unreachable(&mut self, why: String) {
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

/// The crate, times and code of a compile line. A compile that was sent again
/// has a note of its own beside its line, which can end in the same
/// millisecond.
fn compile_key(line: &serde_json::Value) -> Option<CompileKey> {
    Some((
        line["crate"].as_str()?.to_owned(),
        line["start_ms"].as_u64()?,
        line["end_ms"].as_u64()?,
        line["code"].as_str().unwrap_or_default().to_owned(),
    ))
}

fn cut(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

/// What the events of one job say of the run of it that started at `start_ns`.
/// A job runs more than once when an agent is lost or gives it up.
#[derive(Default)]
struct Reading {
    lines: VecDeque<String>,
    why: Option<String>,
    /// The part of its work the run had come to.
    step: Option<Step>,
    /// The run asked for was seen to start.
    mine: bool,
    /// A later run of the job was seen to start: this one ended with no result.
    again: bool,
}

impl Reading {
    /// Take in the next event of the job. `true` once no more can be said of
    /// the run.
    fn take(&mut self, event: Event, start_ns: u64) -> bool {
        match event.kind {
            EventKind::Started { .. } => {
                if self.mine && event.at_ns != start_ns {
                    self.again = true;
                    return true;
                }
                // What came before was of an earlier run.
                *self = Self {
                    mine: event.at_ns == start_ns,
                    ..Self::default()
                };
            }
            EventKind::Step(step) => self.step = Some(step),
            EventKind::Log(text) => {
                self.lines.push_back(cut(&text, MAX_LINE));
                if self.lines.len() > MAX_LINES {
                    self.lines.pop_front();
                }
            }
            EventKind::Finished(Outcome::Failed(why)) => {
                self.why = Some(cut(&why, MAX_WHY));
                return self.mine;
            }
            EventKind::Finished(_) => return self.mine,
        }
        false
    }

    fn told(mut self) -> Told {
        if self.why.is_none() {
            let said = self.lines.iter().rposition(|l| l.starts_with(GIVING_UP));
            if let Some(line) = said.and_then(|at| self.lines.remove(at)) {
                self.why = Some(format!(
                    "The agent gave it up: {}",
                    &line[GIVING_UP.len()..]
                ));
            }
        }
        let missing = self.why.is_none().then_some(match (self.again, self.step) {
            (false, _) => NO_REASON,
            (true, Some(Step::Run | Step::Upload)) => LOST,
            (true, _) => GIVEN_UP,
        });
        Told {
            why: self.why,
            lines: self.lines.into(),
            missing,
        }
    }
}

/// Why the run of job `job` of `build` that started at `start_ns` failed, and
/// what it wrote.
async fn why_failed(
    client: &Client,
    build: BuildId,
    job: u32,
    start_ns: u64,
) -> Result<Told, String> {
    let mut follow = client.follow(build);
    let mut reading = Reading::default();
    loop {
        let event = match tokio::time::timeout(WAIT * 4, follow.next()).await {
            Ok(Ok(Some(event))) => event,
            Ok(Ok(None)) | Err(_) => break,
            Ok(Err(nebula_client::Error::Cluster(message))) if message == "unknown build" => {
                return Ok(Told {
                    missing: Some(FORGOTTEN),
                    ..Told::default()
                });
            }
            Ok(Err(error)) => return Err(error.to_string()),
        };
        if event.job.0 == job && reading.take(event, start_ns) {
            break;
        }
    }
    Ok(reading.told())
}

/// Ask for the reasons of the runs that just failed, at once: a cluster soon
/// forgets a finished build.
fn ask(client: &Arc<Client>, state: &Shared) {
    let asks: Vec<Ask> = {
        let mut state = lock(state);
        let n = state.asks.len().min(ASKED_AT_ONCE);
        state.asks.drain(..n).collect()
    };
    for ask in asks {
        let (client, state) = (client.clone(), state.clone());
        tokio::spawn(async move {
            match why_failed(&client, ask.build, ask.key.1, ask.key.5).await {
                Ok(told) => lock(&state).told(&ask.key, told),
                Err(_) if ask.tries + 1 < TRIES => lock(&state).asks.push_back(Ask {
                    tries: ask.tries + 1,
                    ..ask
                }),
                Err(_) => lock(&state).told(
                    &ask.key,
                    Told {
                        missing: Some(NO_ANSWER),
                        ..Told::default()
                    },
                ),
            }
        });
    }
}

/// A compile that finished with no run on a lane was answered by the cache, or
/// its run is not in the history: ask which, while the cluster remembers it.
fn ask_cached(client: &Arc<Client>, state: &Shared) {
    let builds = lock(state).unsure(ASKED_AT_ONCE * 4);
    for build in builds {
        let (client, state) = (client.clone(), state.clone());
        tokio::spawn(async move {
            let Ok(status) = client.status(build).await else {
                return;
            };
            let cached = |job: &JobState| {
                matches!(
                    job,
                    JobState::Done {
                        outcome: Outcome::Cached,
                        ..
                    }
                )
            };
            if !status.jobs.is_empty() && status.jobs.iter().all(cached) {
                lock(&state).cached(build);
            }
        });
    }
}

/// Take the compiles `nebula-rustc` tells the cluster of. A cluster that does
/// not know them closes the connection, so it is asked less and less.
pub async fn notes(client: Arc<Client>, state: Shared) {
    let (mut after, mut wait) = (0, EVERY);
    loop {
        tokio::time::sleep(wait).await;
        match client.notes(after).await {
            Ok((notes, next)) => {
                after = next;
                wait = EVERY;
                let mut state = lock(&state);
                for note in notes {
                    state.note(note);
                }
            }
            Err(_) => wait = (wait * 2).clamp(Duration::from_secs(2), Duration::from_secs(60)),
        }
    }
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
        let mut caught_up = false;
        for _ in 0..PAGES {
            let Ok((runs, next)) = client.history(after).await else {
                break;
            };
            after = next;
            if runs.is_empty() {
                caught_up = true;
                break;
            }
            let mut state = lock(&state);
            for run in runs {
                state.run(run);
            }
        }
        ask(&client, &state);
        // Only once every run the cluster told of is here.
        if caught_up {
            ask_cached(&client, &state);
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

#[cfg(test)]
mod tests {
    use nebula_proto::{JobId, MachineId};

    use super::*;

    fn event(at_ns: u64, kind: EventKind) -> Event {
        Event {
            seq: at_ns,
            at_ns,
            job: JobId(0),
            kind,
        }
    }

    fn started(at_ns: u64) -> Event {
        let kind = EventKind::Started {
            machine: MachineId(0),
            lane: LaneKind::Cpu,
            index: 0,
        };
        event(at_ns, kind)
    }

    fn read(events: &[Event], start_ns: u64) -> Told {
        let mut reading = Reading::default();
        for event in events {
            if reading.take(event.clone(), start_ns) {
                break;
            }
        }
        reading.told()
    }

    #[test]
    fn a_run_given_up_is_told_apart_from_the_one_that_followed() {
        let events = [
            started(10),
            event(11, EventKind::Step(Step::Fetch)),
            started(20),
            event(21, EventKind::Step(Step::Fetch)),
            event(
                22,
                EventKind::Log("giving the job up: nobody holds it".into()),
            ),
            started(30),
            event(31, EventKind::Step(Step::Run)),
            event(32, EventKind::Log("rustc exited with 1".into())),
            event(
                33,
                EventKind::Finished(Outcome::Failed("no such linker".into())),
            ),
        ];
        // Nothing was said of the first.
        let first = read(&events, 10);
        assert_eq!((first.why, first.missing), (None, Some(GIVEN_UP)));
        assert!(first.lines.is_empty());
        // The second agent said why.
        let second = read(&events, 20);
        assert_eq!(
            second.why.as_deref(),
            Some("The agent gave it up: nobody holds it")
        );
        assert_eq!(second.missing, None);
        assert!(second.lines.is_empty());
        // The third failed by itself.
        let third = read(&events, 30);
        assert_eq!(third.why.as_deref(), Some("no such linker"));
        assert_eq!(third.lines, ["rustc exited with 1"]);
    }

    #[test]
    fn only_a_compile_with_no_run_is_asked_about_the_cache() {
        let summary = |done| BuildSummary {
            build: BuildId::new(),
            label: "rustc ui".into(),
            set: 0,
            jobs: 1,
            done,
            failed: 0,
        };
        let (ran, not) = (summary(0), summary(1));
        let mut state = State::default();
        state.build(&ran);
        state.build(&not);
        state.run(LaneRun {
            machine: "a".into(),
            lane: LaneKind::Cpu,
            index: 0,
            build: ran.build,
            job: JobId(0),
            label: ran.label.clone(),
            title: ran.label.clone(),
            start_ns: 1,
            run_ns: None,
            end_ns: Some(2),
            succeeded: Some(true),
        });
        state.build(&BuildSummary { done: 1, ..ran });
        assert_eq!(state.unsure(8), [not.build]);
        assert_eq!(state.unsure(8), [], "asked once");
    }

    #[test]
    fn a_compile_a_cluster_was_told_of_keeps_its_exit_code() {
        let mut state = State::default();
        let note = CompileNote {
            host: "pc".into(),
            package: "ui".into(),
            version: "0.1.0".into(),
            name: "ui".into(),
            place: "pc".into(),
            code: "failed-there".into(),
            why: "the remote compile exited with 1 on a: error".into(),
            exit: Some(0),
            start_ms: 1,
            end_ms: 2,
        };
        state.note(note.clone());
        state.note(note.clone());
        assert_eq!(state.compiles.len(), 1, "one compile, told twice");
        assert_eq!(state.compiles[0].line["exit"], 0);

        // Said to have been sent again, in the same millisecond as its line:
        // both are kept.
        state.note(CompileNote {
            code: "retried".into(),
            ..note
        });
        assert_eq!(state.compiles.len(), 2);
    }
}
