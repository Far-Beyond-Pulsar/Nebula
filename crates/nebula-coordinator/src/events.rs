//! The events of builds. The leader appends them; followers hold a copy, which
//! the leader sends in batches. They are kept in memory only, so a new leader
//! tells again the outcomes that did not reach it.

use std::collections::{BTreeMap, HashMap, VecDeque};

use nebula_proto::wire::LaneRun;
use nebula_proto::{BuildId, Event, EventKind, JobId, MachineId, Step};
use serde::{Deserialize, Serialize};

use crate::sched::{Scheduler, Tick};
use crate::state::{truncate, State};

/// The longest log line kept.
pub const MAX_LINE_BYTES: usize = 4096;
/// The most events one build keeps before old lines and steps are dropped.
const MAX_BUILD_EVENTS: usize = 20_000;
/// The most bytes of log lines kept over all builds.
const MAX_LOG_BYTES: usize = 128 << 20;
/// About the most bytes one batch to a follower carries.
const BATCH_BYTES: usize = 1 << 20;

/// The most lane runs kept, over all builds, finished and forgotten ones too.
const MAX_RUNS: usize = 20_000;
/// About the most runs one answer carries.
const RUNS_PER_ANSWER: usize = 2_000;

/// What ran on which lane, kept apart from the builds so that it outlasts them.
#[derive(Default)]
pub struct History {
    /// By the revision at which each run last changed.
    runs: BTreeMap<u64, LaneRun>,
    /// The revision of each run that has not ended.
    open: HashMap<(BuildId, JobId), u64>,
    last: u64,
}

impl History {
    /// Take in one event of `build`. Only starts and ends say anything.
    fn note(&mut self, build: BuildId, event: &Event, machines: &[String], state: &State) {
        let key = (build, event.job);
        let term = event.seq >> 32;
        match &event.kind {
            EventKind::Started {
                machine,
                lane,
                index,
            } => {
                let (Some(built), Some(machine)) =
                    (state.builds.get(&build), machines.get(machine.0 as usize))
                else {
                    return;
                };
                // It starts again: the run before it was lost.
                self.end(key, term, event.at_ns, false);
                let run = LaneRun {
                    machine: machine.clone(),
                    lane: *lane,
                    index: *index,
                    build,
                    job: event.job,
                    label: built.label.clone(),
                    title: built.title_of(event.job.0 as usize),
                    start_ns: event.at_ns,
                    run_ns: None,
                    end_ns: None,
                    succeeded: None,
                };
                let revision = self.put(term, run);
                self.open.insert(key, revision);
            }
            EventKind::Step(Step::Run) => {
                if let Some(mut run) = self.open.remove(&key).and_then(|r| self.runs.remove(&r)) {
                    run.run_ns = Some(event.at_ns);
                    let revision = self.put(term, run);
                    self.open.insert(key, revision);
                }
            }
            EventKind::Finished(outcome) => {
                self.end(key, term, event.at_ns, outcome.is_success());
            }
            _ => {}
        }
    }

    fn end(&mut self, key: (BuildId, JobId), term: u64, at_ns: u64, succeeded: bool) {
        let Some(mut run) = self.open.remove(&key).and_then(|r| self.runs.remove(&r)) else {
            return;
        };
        run.end_ns = Some(at_ns);
        run.succeeded = Some(succeeded);
        self.put(term, run);
    }

    fn put(&mut self, term: u64, run: LaneRun) -> u64 {
        self.last = (self.last + 1).max((term << 32) | 1);
        self.runs.insert(self.last, run);
        while self.runs.len() > MAX_RUNS {
            if let Some((revision, run)) = self.runs.pop_first() {
                let key = (run.build, run.job);
                if self.open.get(&key) == Some(&revision) {
                    self.open.remove(&key);
                }
            }
        }
        self.last
    }

    /// The runs changed after `after`, oldest change first, and the revision to
    /// ask after next.
    pub fn after(&self, after: u64) -> (Vec<LaneRun>, u64) {
        let mut next = after;
        let runs = self
            .runs
            .range(after.saturating_add(1)..)
            .take(RUNS_PER_ANSWER)
            .map(|(&revision, run)| {
                next = revision;
                run.clone()
            })
            .collect();
        (runs, next)
    }
}

/// Part of one build's events, as a follower takes it: everything it holds
/// after `after` is replaced.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BuildEvents {
    pub build: BuildId,
    pub after: u64,
    pub events: Vec<Event>,
    pub machines: Vec<String>,
}

/// How far a follower has been sent each build.
pub type Cursors = BTreeMap<BuildId, u64>;

#[derive(Default)]
pub struct EventLog {
    events: VecDeque<Event>,
    /// Machine names by [`MachineId`].
    pub machines: Vec<String>,
    /// Whether the last `Finished` here of each job was a success, by job.
    finished: Vec<Option<bool>>,
    pub finished_count: u32,
    log_bytes: usize,
    /// When it last changed, in the node's milliseconds.
    pub touched: u64,
}

impl EventLog {
    pub fn last_seq(&self) -> u64 {
        self.events.back().map_or(0, |e| e.seq)
    }

    /// Every event, in order.
    pub fn events(&self) -> impl Iterator<Item = &Event> {
        self.events.iter()
    }

    /// The events of one job, in order.
    pub fn of(&self, job: JobId) -> impl Iterator<Item = &Event> {
        self.events.iter().filter(move |e| e.job == job)
    }

    pub fn has_finished(&self, job: usize) -> bool {
        self.told(job).is_some()
    }

    fn told(&self, job: usize) -> Option<bool> {
        self.finished.get(job).copied().flatten()
    }

    /// The job runs again, so its end is to be told again.
    fn unmark(&mut self, job: usize) {
        if let Some(told) = self.finished.get_mut(job) {
            if told.take().is_some() {
                self.finished_count -= 1;
            }
        }
    }

    pub fn machine(&mut self, name: &str) -> MachineId {
        let i = match self.machines.iter().position(|m| m == name) {
            Some(i) => i,
            None => {
                self.machines.push(name.to_string());
                self.machines.len() - 1
            }
        };
        MachineId(i as u32)
    }

    fn mark(&mut self, job: JobId, success: bool) {
        let job = job.0 as usize;
        if self.finished.len() <= job {
            self.finished.resize(job + 1, None);
        }
        if self.finished[job].replace(success).is_none() {
            self.finished_count += 1;
        }
    }

    fn add(&mut self, mut event: Event) {
        match &mut event.kind {
            EventKind::Log(line) => {
                truncate(line, MAX_LINE_BYTES);
                self.log_bytes += line.len();
            }
            EventKind::Finished(outcome) => self.mark(event.job, outcome.is_success()),
            _ => {}
        }
        self.events.push_back(event);
        if self.events.len() > MAX_BUILD_EVENTS {
            self.drop_old(MAX_BUILD_EVENTS / 10);
        }
    }

    /// Drop up to `count` of the oldest lines and steps. What started and how
    /// it ended stays.
    fn drop_old(&mut self, mut count: usize) {
        let mut bytes = 0;
        self.events.retain(|event| {
            let drop = count > 0 && matches!(event.kind, EventKind::Log(_) | EventKind::Step(_));
            if drop {
                count -= 1;
                if let EventKind::Log(line) = &event.kind {
                    bytes += line.len();
                }
            }
            !drop
        });
        self.log_bytes -= bytes;
    }

    /// Append what the leader of `term` saw happen.
    pub fn append(&mut self, term: u64, at_ns: u64, job: JobId, kind: EventKind) {
        let seq = (self.last_seq() + 1).max((term << 32) | 1);
        self.add(Event {
            seq,
            at_ns,
            job,
            kind,
        });
    }

    /// Up to `max` events numbered after `after`, and whether there are more.
    pub fn after(&self, after: u64, max: usize) -> (Vec<Event>, bool) {
        let from = self.events.partition_point(|e| e.seq <= after);
        let events: Vec<Event> = self.events.range(from..).take(max).cloned().collect();
        let more = from + events.len() < self.events.len();
        (events, more)
    }

    fn replace_after(&mut self, after: u64, events: Vec<Event>) {
        let keep = self.events.partition_point(|e| e.seq <= after);
        if keep < self.events.len() {
            self.events.truncate(keep);
            self.finished.clear();
            self.finished_count = 0;
            self.log_bytes = 0;
            let kept: Vec<Event> = self.events.drain(..).collect();
            for event in kept {
                self.add(event);
            }
        }
        for event in events {
            self.add(event);
        }
    }
}

#[derive(Default)]
pub struct Events {
    pub logs: BTreeMap<BuildId, EventLog>,
    pub history: History,
}

impl Events {
    pub fn log(&mut self, build: BuildId, now: u64) -> &mut EventLog {
        let log = self.logs.entry(build).or_default();
        log.touched = now;
        log
    }

    /// One pass of the leader of `term`: tell the outcomes that have no event
    /// here, then schedule and tell what started. In that order, so that a job
    /// is told to have finished before any job that needs it starts, also when
    /// an earlier leader's event for it never arrived. Returns whether events
    /// were added.
    pub fn record(
        &mut self,
        scheduler: &mut Scheduler,
        state: &State,
        now: u64,
        at_ns: u64,
    ) -> (Tick, bool) {
        let term = scheduler.term();
        let mut changed = false;
        self.logs.retain(|id, _| state.builds.contains_key(id));
        for (&id, build) in &state.builds {
            let log = self.logs.entry(id).or_default();
            log.touched = now;
            if log.finished_count == build.done && build.rebuilds.is_empty() {
                continue;
            }
            for (job, done) in build.jobs.iter().enumerate() {
                let Some(done) = done else {
                    log.unmark(job);
                    continue;
                };
                if log.told(job) != Some(done.outcome.is_success()) {
                    let kind = EventKind::Finished(done.outcome.clone());
                    log.append(term, at_ns, JobId(job as u32), kind);
                    if let Some(event) = log.events.back() {
                        self.history.note(id, event, &log.machines, state);
                    }
                    changed = true;
                }
            }
        }
        let tick = scheduler.tick(now, state);
        for start in &tick.started {
            let log = self.logs.entry(start.build).or_default();
            log.touched = now;
            let machine = log.machine(&start.machine);
            let kind = EventKind::Started {
                machine,
                lane: start.lane,
                index: start.index,
            };
            log.append(term, at_ns, start.job, kind);
            if let Some(event) = log.events.back() {
                self.history.note(start.build, event, &log.machines, state);
            }
            changed = true;
        }
        self.trim();
        (tick, changed)
    }

    /// Keep the log lines of all builds within their limit, dropping from the
    /// builds that changed longest ago.
    pub fn trim(&mut self) {
        let mut total: usize = self.logs.values().map(|l| l.log_bytes).sum();
        if total <= MAX_LOG_BYTES {
            return;
        }
        let mut oldest: Vec<&mut EventLog> = self.logs.values_mut().collect();
        oldest.sort_by_key(|l| l.touched);
        for log in oldest {
            if total <= MAX_LOG_BYTES {
                break;
            }
            total -= log.log_bytes;
            log.drop_old(usize::MAX);
        }
    }

    /// The next batch for a follower that has been sent up to `cursors`, and
    /// the cursors it will be at once it has taken it.
    pub fn batch(&self, cursors: &Cursors) -> (Vec<BuildEvents>, Cursors) {
        let mut next = cursors.clone();
        next.retain(|build, _| self.logs.contains_key(build));
        let mut batch = Vec::new();
        let mut bytes = 0;
        for (&build, log) in &self.logs {
            let cursor = cursors.get(&build).copied();
            if cursor.is_some_and(|c| log.last_seq() <= c) {
                continue;
            }
            if bytes >= BATCH_BYTES {
                break;
            }
            // A build not sent before is sent from 0, which replaces whatever
            // an earlier leader left there.
            let after = cursor.unwrap_or(0);
            let from = log.events.partition_point(|e| e.seq <= after);
            let mut events = Vec::new();
            for event in log.events.range(from..) {
                if bytes >= BATCH_BYTES {
                    break;
                }
                bytes +=
                    32 + matches!(&event.kind, EventKind::Log(_)) as usize * MAX_LINE_BYTES / 16;
                if let EventKind::Log(line) = &event.kind {
                    bytes += line.len();
                }
                events.push(event.clone());
            }
            bytes += 64;
            next.insert(build, events.last().map_or(after, |e| e.seq));
            batch.push(BuildEvents {
                build,
                after,
                events,
                machines: log.machines.clone(),
            });
        }
        (batch, next)
    }

    /// Take a batch from the leader.
    pub fn mirror(&mut self, batch: Vec<BuildEvents>, state: &State, now: u64) {
        for part in batch {
            let log = self.logs.entry(part.build).or_default();
            log.touched = now;
            log.machines = part.machines;
            // Only what is new: a batch may repeat what is held.
            let held = log.last_seq();
            for event in part.events.iter().filter(|e| e.seq > held) {
                self.history.note(part.build, event, &log.machines, state);
            }
            log.replace_after(part.after, part.events);
        }
        self.trim();
    }
}

#[cfg(test)]
mod tests {
    use nebula_proto::wire::{AgentInfo, Submission};
    use nebula_proto::{BlobId, BuilderRef, Graph, JobSpec, LaneKind, Outcome};

    use super::*;
    use crate::sched::SchedConfig;
    use crate::state::{Command, Report};

    #[test]
    fn a_new_leader_numbers_after_the_old_one_and_followers_mirror_it() {
        let build = BuildId::new();
        let mut leader = Events::default();
        let log = leader.log(build, 0);
        log.append(2, 0, JobId(0), EventKind::Log("a".into()));
        log.append(3, 0, JobId(0), EventKind::Finished(Outcome::Succeeded));
        assert_eq!(log.after(0, 10).0[0].seq, (2 << 32) | 1);
        assert_eq!(log.last_seq(), (3 << 32) | 1);

        let mut follower = Events::default();
        follower
            .log(build, 0)
            .append(2, 0, JobId(1), EventKind::Finished(Outcome::Skipped));
        let (batch, cursors) = leader.batch(&Cursors::new());
        follower.mirror(batch, &State::default(), 0);
        let log = &follower.logs[&build];
        assert_eq!(log.after(0, 10), leader.logs[&build].after(0, 10));
        assert!(log.has_finished(0) && !log.has_finished(1));
        assert!(leader.batch(&cursors).0.is_empty());
    }

    #[test]
    fn a_need_is_told_to_have_finished_before_its_waiter_starts() {
        let (mut state, build) = two_jobs();
        let mut old = Scheduler::new(1, 0, config());
        old.register(0, agent(), &state);
        let mut leader = Events::default();
        leader.record(&mut old, &state, 0, 0);
        // The first job is done, and the second is given out in the same pass
        // that tells of it.
        finish_first(&mut state, build);
        leader.record(&mut old, &state, 1, 0);
        check_order(&leader.logs[&build]);

        // A new leader that only got the first start tells the end first.
        let mut copy = Events::default();
        let mut part = leader.batch(&Cursors::new()).0;
        part[0].events.truncate(1);
        copy.mirror(part, &state, 0);
        let mut new = Scheduler::new(2, 0, config());
        new.register(0, agent(), &state);
        copy.record(&mut new, &state, 1, 0);
        check_order(&copy.logs[&build]);
    }

    fn check_order(log: &EventLog) {
        let seq = |job, finished: bool| {
            log.events
                .iter()
                .find(|e| {
                    e.job == JobId(job)
                        && match e.kind {
                            EventKind::Finished(_) => finished,
                            EventKind::Started { .. } => !finished,
                            _ => false,
                        }
                })
                .map(|e| e.seq)
        };
        assert!(seq(0, true).unwrap() < seq(1, false).unwrap());
    }

    fn config() -> SchedConfig {
        SchedConfig {
            grace_ms: 0,
            memory_floor: 0,
            ..SchedConfig::default()
        }
    }

    fn agent() -> AgentInfo {
        AgentInfo {
            name: "a".into(),
            blob_addr: "a:1".into(),
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_lanes: 1,
            gpus: Vec::new(),
            memory_bytes: 1,
            toolchains: Vec::new(),
            host_version: None,
            ready_set: 0,
            refused: Vec::new(),
            builtin: vec![BuilderRef {
                id: "k".into(),
                version: 0,
            }],
            running: Vec::new(),
            blobs: vec![BlobId::of(b"in")],
        }
    }

    fn two_jobs() -> (State, BuildId) {
        let mut graph = Graph::new();
        let first = graph.add(JobSpec::new("a", "k", LaneKind::Cpu)).unwrap();
        graph
            .add(JobSpec::new("b", "k", LaneKind::Cpu).after(first))
            .unwrap();
        let build = BuildId::new();
        let submission = Submission {
            build,
            label: "b".into(),
            inputs: vec![BlobId::of(b"in"); 2],
            graph,
            requirements: Vec::new(),
            policy: Default::default(),
        };
        let mut state = State::default();
        let command = Command::Submit {
            submission: Box::new(submission),
            set: 0,
        };
        state.apply(1, command);
        (state, build)
    }

    fn finish_first(state: &mut State, build: BuildId) {
        let report = Report {
            build,
            job: JobId(0),
            outcome: Outcome::Succeeded,
            output: Some(BlobId::of(b"in")),
        };
        state.apply(1, Command::Finish(vec![report]));
    }

    #[test]
    fn what_ran_on_a_lane_is_kept_and_a_follower_has_it_too() {
        let (mut state, build) = two_jobs();
        let mut scheduler = Scheduler::new(1, 0, config());
        scheduler.register(0, agent(), &state);
        let mut leader = Events::default();
        leader.record(&mut scheduler, &state, 0, 10);
        let (running, next) = leader.history.after(0);
        assert_eq!(running.len(), 1);
        assert_eq!((running[0].title.as_str(), running[0].end_ns), ("a", None));
        finish_first(&mut state, build);
        leader.record(&mut scheduler, &state, 1, 20);
        // The run that ended is told again, and the one that started.
        let (changed, _) = leader.history.after(next);
        assert_eq!(changed.len(), 2);
        assert_eq!(changed[0].end_ns, Some(20));
        assert_eq!(changed[0].succeeded, Some(true));
        assert_eq!(changed[1].title, "b");

        let mut follower = Events::default();
        let batch = leader.batch(&Cursors::new()).0;
        follower.mirror(batch.clone(), &state, 2);
        follower.mirror(batch, &state, 3);
        assert_eq!(follower.history.after(0).0, leader.history.after(0).0);

        // The work beginning changes the run that is still open.
        let step = Event {
            seq: 1,
            at_ns: 25,
            job: changed[1].job,
            kind: EventKind::Step(Step::Run),
        };
        let (_, next) = leader.history.after(0);
        leader.history.note(build, &step, &[], &state);
        assert_eq!(leader.history.after(next).0[0].run_ns, Some(25));
    }

    #[test]
    fn old_lines_are_dropped_and_outcomes_kept() {
        let mut log = EventLog::default();
        log.append(1, 0, JobId(0), EventKind::Finished(Outcome::Succeeded));
        for _ in 0..MAX_BUILD_EVENTS + 10 {
            log.append(1, 0, JobId(1), EventKind::Log("x".into()));
        }
        assert!(log.events.len() <= MAX_BUILD_EVENTS);
        assert!(matches!(log.events[0].kind, EventKind::Finished(_)));
    }
}
