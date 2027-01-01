//! The events of builds. The leader appends them; followers hold a copy, which
//! the leader sends in batches. They are kept in memory only, so a new leader
//! tells again the outcomes that did not reach it.

use std::collections::{BTreeMap, VecDeque};

use nebula_proto::{BuildId, Event, EventKind, JobId, MachineId};
use serde::{Deserialize, Serialize};

use crate::state::truncate;

/// The longest log line kept.
pub const MAX_LINE_BYTES: usize = 4096;
/// The most events one build keeps before old lines and steps are dropped.
const MAX_BUILD_EVENTS: usize = 20_000;
/// The most bytes of log lines kept over all builds.
const MAX_LOG_BYTES: usize = 128 << 20;
/// About the most bytes one batch to a follower carries.
const BATCH_BYTES: usize = 1 << 20;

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
    /// Which jobs have a `Finished` event here, by job.
    finished: Vec<bool>,
    pub finished_count: u32,
    log_bytes: usize,
    /// When it last changed, in the node's milliseconds.
    pub touched: u64,
}

impl EventLog {
    pub fn last_seq(&self) -> u64 {
        self.events.back().map_or(0, |e| e.seq)
    }

    pub fn has_finished(&self, job: usize) -> bool {
        self.finished.get(job).copied().unwrap_or(false)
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

    fn mark(&mut self, job: JobId) {
        let job = job.0 as usize;
        if self.finished.len() <= job {
            self.finished.resize(job + 1, false);
        }
        if !self.finished[job] {
            self.finished[job] = true;
            self.finished_count += 1;
        }
    }

    fn add(&mut self, mut event: Event) {
        match &mut event.kind {
            EventKind::Log(line) => {
                truncate(line, MAX_LINE_BYTES);
                self.log_bytes += line.len();
            }
            EventKind::Finished(_) => self.mark(event.job),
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
}

impl Events {
    pub fn log(&mut self, build: BuildId, now: u64) -> &mut EventLog {
        let log = self.logs.entry(build).or_default();
        log.touched = now;
        log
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
    pub fn mirror(&mut self, batch: Vec<BuildEvents>, now: u64) {
        for part in batch {
            let log = self.log(part.build, now);
            log.machines = part.machines;
            log.replace_after(part.after, part.events);
        }
        self.trim();
    }
}

#[cfg(test)]
mod tests {
    use nebula_proto::Outcome;

    use super::*;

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
        follower.mirror(batch, 0);
        let log = &follower.logs[&build];
        assert_eq!(log.after(0, 10), leader.logs[&build].after(0, 10));
        assert!(log.has_finished(0) && !log.has_finished(1));
        assert!(leader.batch(&cursors).0.is_empty());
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
