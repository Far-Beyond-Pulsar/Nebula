//! The scheduler: agents, their leases and where blobs are. It is leader
//! memory, rebuilt from what agents report, and does no I/O: heartbeats,
//! results and the clock go in, and orders and results to be agreed on come
//! out. Times are milliseconds from any fixed origin.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::Bound;

use nebula_proto::wire::{
    AgentInfo, AgentStatus, CheckAnswer, Gpu, Heartbeat, JobResult, Lease, Location, MachineLoad,
    Orders, RefusedPlugin, Requirements, Running, Verdict,
};
use nebula_proto::{
    BlobId, BuildId, BuilderInfo, BuilderRef, JobId, JobSpec, LaneKind, Outcome, PluginEntry,
    PluginSet,
};
use serde::{Deserialize, Serialize};

use crate::state::{result_key, Build, Lost, Report, State};

/// How many machines each blob should be on.
const REPLICAS: usize = 3;
/// After losing this many machines, a job fails.
const MAX_LOST: u32 = 3;
/// The most blobs one agent may report.
const MAX_AGENT_BLOBS: usize = 200_000;
/// How often missing copies are looked for, and how long one is given before it
/// is ordered again.
const COPY_EVERY_MS: u64 = 500;
const COPY_RETRY_MS: u64 = 10_000;
/// The most copies ordered in one pass.
const COPIES_PER_PASS: usize = 256;
/// The most refused plugins kept of one agent.
const MAX_REFUSED: usize = 1_000;
/// How long a lost agent is still listed, and the most that are.
const LOST_LISTED_MS: u64 = 10 * 60_000;
const MAX_DEPARTED: usize = 256;
/// The most holders of a blob looked at when choosing where a job runs.
const AFFINITY_SCAN: usize = 64;
/// How long after a job is done its machine's last lines are still taken.
const LAST_LINES_MS: u64 = 10_000;
/// A machine that holds a blob must have been heard from this long after a
/// job that read it failed, before the failure is believed. Longer than a
/// live agent goes without a heartbeat.
const ALIVE_AFTER_MS: u64 = nebula_proto::wire::HOLD_MS + 100;

#[derive(Clone, Debug)]
pub struct SchedConfig {
    /// An agent not heard from for this long is lost.
    pub lost_after_ms: u64,
    /// How long a new leader waits for agents to report what they run before
    /// it gives out jobs of builds an earlier leader accepted.
    pub grace_ms: u64,
    /// A machine with less free memory than this gets no new job.
    pub memory_floor: u64,
    /// A job whose blobs no agent holds fails after this long.
    pub blob_wait_ms: u64,
    /// A job whose builder every agent that could run it refuses fails after
    /// this long, in which one that accepts the plugin may join.
    pub refused_wait_ms: u64,
}

impl Default for SchedConfig {
    fn default() -> Self {
        Self {
            lost_after_ms: 5_000,
            grace_ms: 3_000,
            memory_floor: 1 << 30,
            blob_wait_ms: 60_000,
            refused_wait_ms: 30_000,
        }
    }
}

type Key = (BuildId, JobId);

struct Agent {
    /// As registered, with `running`, `blobs` and `refused` taken out.
    info: AgentInfo,
    blobs: HashSet<BlobId>,
    free_memory: u64,
    load: MachineLoad,
    paused: bool,
    ready_set: u64,
    held_sets: Vec<u64>,
    sync_error: Option<String>,
    refused: Vec<RefusedPlugin>,
    seen: u64,
    /// The jobs leased to it.
    leases: BTreeSet<Key>,
    /// What its last heartbeat said it runs.
    reported: Vec<Running>,
    cancel: BTreeSet<Key>,
    copy: Vec<(BlobId, Vec<String>)>,
    /// Sets it has been told to sync or forget, so that only news hurries the
    /// answer to a heartbeat.
    told_sync: BTreeSet<u64>,
    told_forget: BTreeSet<u64>,
}

struct Held {
    agent: String,
    running: Running,
    memory: u64,
    /// The agent has said it runs it.
    confirmed: bool,
    /// The agent gave its result, which is being agreed on.
    finished: bool,
    sent: Option<u64>,
    /// When it was made or last reported.
    heard: u64,
}

/// A job that took a lane.
#[derive(Debug, PartialEq, Eq)]
pub struct Started {
    pub build: BuildId,
    pub job: JobId,
    pub machine: String,
    pub lane: LaneKind,
    pub index: u32,
}

/// How busy the machines are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Load {
    pub agents: u32,
    pub lanes: u32,
    pub running: u32,
}

/// What one pass of the scheduler decided.
#[derive(Debug, Default)]
pub struct Tick {
    pub started: Vec<Started>,
    /// Results to agree on: cached jobs and jobs that cannot be run.
    pub finish: Vec<Report>,
    /// Outputs no machine holds, whose jobs must run again.
    pub reopen: Vec<Lost>,
    /// Agents that have new orders.
    pub wake: BTreeSet<String>,
}

/// A failure that may only mean the machine holding what the job read is gone.
struct Suspect {
    report: Report,
    reads: Vec<BlobId>,
    at: u64,
}

/// A free machine during one pass.
struct Slot {
    name: String,
    cpu: Vec<u32>,
    gpu: Vec<u32>,
    memory: u64,
}

impl Slot {
    /// A lane this machine could give `lane` work with these needs.
    fn lane(&self, agent: &Agent, lane: LaneKind, needs: &Requirements) -> Option<u32> {
        match lane {
            LaneKind::Cpu => self.cpu.last().copied(),
            LaneKind::Gpu => self.gpu.iter().copied().find(|&i| {
                agent
                    .info
                    .gpus
                    .get(i as usize)
                    .is_some_and(|g| card_fits(g, needs))
            }),
        }
    }
}

/// Whether the job can run on this card.
fn card_fits(card: &Gpu, needs: &Requirements) -> bool {
    card.video_memory_bytes >= needs.video_memory_bytes
        && needs.gpu.as_ref().is_none_or(|name| *name == card.name)
}

/// Whether the machine has what the job needs, whatever it is doing now.
fn meets(info: &AgentInfo, lane: LaneKind, needs: &Requirements) -> bool {
    has(info, needs)
        && match lane {
            LaneKind::Cpu => info.cpu_lanes > 0,
            LaneKind::Gpu => info.gpus.iter().any(|g| card_fits(g, needs)),
        }
}

/// Whether the machine meets the requirements, on any lane.
fn has(info: &AgentInfo, needs: &Requirements) -> bool {
    let wants_card = needs.video_memory_bytes > 0 || needs.gpu.is_some();
    needs.os.as_ref().is_none_or(|os| *os == info.os)
        && needs.arch.as_ref().is_none_or(|a| *a == info.arch)
        && needs
            .toolchain
            .as_ref()
            .is_none_or(|t| info.toolchains.contains(t))
        && info.memory_bytes >= needs.memory_bytes
        && (!wants_card || info.gpus.iter().any(|g| card_fits(g, needs)))
}

/// Whether this machine's builder host can load `plugin`.
fn can_load(info: &AgentInfo, plugin: &PluginEntry) -> bool {
    if plugin.files.is_empty() {
        return true;
    }
    info.host_version.as_ref() == Some(&plugin.host_version)
        && plugin.files.iter().any(|file| {
            file.platform
                .split_once('-')
                .is_some_and(|(os, arch)| os == info.os && arch == info.arch)
        })
}

fn offering<'a>(
    plugins: &'a [PluginEntry],
    builder: &'a BuilderRef,
) -> impl Iterator<Item = &'a PluginEntry> {
    plugins
        .iter()
        .filter(move |p| p.builders.iter().any(|b| b.builder == *builder))
}

/// What the agent said of `plugin` of set `set`, if it left it out.
fn left_out<'a>(agent: &'a Agent, set: u64, plugin: &PluginEntry) -> Option<&'a RefusedPlugin> {
    agent
        .refused
        .iter()
        .find(|r| r.set == set && r.id == plugin.id && r.version == plugin.version)
}

/// Why the agent refused `plugin` of set `set` for good, if it did.
fn refusal<'a>(agent: &'a Agent, set: u64, plugin: &PluginEntry) -> Option<&'a str> {
    left_out(agent, set, plugin)
        .filter(|r| !r.retrying)
        .map(|r| r.reason.as_str())
}

/// Whether the machine's host can load `plugin` of set `set`, and it has not
/// left it out.
fn takes(agent: &Agent, set: u64, plugin: &PluginEntry) -> bool {
    can_load(&agent.info, plugin) && left_out(agent, set, plugin).is_none()
}

/// Whether the machine can run `builder` of set `set` now.
fn ready(agent: &Agent, state: &State, set: u64, builder: &BuilderRef) -> bool {
    agent.info.builtin.contains(builder)
        || ((agent.ready_set == set || agent.held_sets.contains(&set))
            && offering(state.plugins(set), builder).any(|p| takes(agent, set, p)))
}

/// Mix a machine's name and a blob into a score, the same on every coordinator.
fn score(name: &str, blob: BlobId) -> u64 {
    let mut hash = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let mut part = [0; 8];
    part.copy_from_slice(&blob.0[..8]);
    hash ^= u64::from_le_bytes(part);
    hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^ (hash >> 31)
}

/// One kind of job to place: what it needs and who could take it.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Class {
    lane: LaneKind,
    set: u64,
    builder: BuilderRef,
    os: Option<String>,
    arch: Option<String>,
    toolchain: Option<String>,
    memory: u64,
    video: u64,
    gpu: Option<String>,
    only: Vec<String>,
    never: Vec<String>,
}

/// A piece of work to answer [`Scheduler::check`] about.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Need {
    pub builder: Option<BuilderRef>,
    /// `None` when the lane is the builder's.
    pub lane: Option<LaneKind>,
    pub requirements: Requirements,
}

impl Need {
    /// What `job` with these requirements needs.
    pub fn of(job: &JobSpec, requirements: Option<&Requirements>) -> Self {
        Self {
            builder: Some(BuilderRef {
                id: job.kind.clone(),
                version: job.version,
            }),
            lane: Some(job.lane),
            requirements: requirements.cloned().unwrap_or_default(),
        }
    }
}

/// A connected agent as clients are told of it.
fn status_of(a: &Agent) -> AgentStatus {
    AgentStatus {
        name: a.info.name.clone(),
        os: a.info.os.clone(),
        arch: a.info.arch.clone(),
        cpu_lanes: a.info.cpu_lanes,
        gpus: a.info.gpus.clone(),
        memory_bytes: a.info.memory_bytes,
        free_memory_bytes: a.free_memory,
        running: a.leases.len() as u32,
        ready_set: a.ready_set,
        sync_error: a.sync_error.clone(),
        refused: a.refused.clone(),
        paused: a.paused,
        alive: true,
        load: a.load.clone(),
    }
}

pub struct Scheduler {
    term: u64,
    since: u64,
    config: SchedConfig,
    agents: BTreeMap<String, Agent>,
    /// Agents lost a short while ago, and when each was.
    departed: BTreeMap<String, (u64, AgentStatus)>,
    leases: BTreeMap<Key, Held>,
    /// The machine that ran each job done a short time ago, and when it was.
    ran: HashMap<Key, (String, u64)>,
    holders: HashMap<BlobId, BTreeSet<String>>,
    lost: HashMap<Key, u32>,
    /// Jobs whose result this scheduler gave out to be agreed on.
    proposed: HashSet<Key>,
    /// Jobs already looked up in the cache.
    looked: HashSet<Key>,
    missing: HashMap<Key, u64>,
    suspects: BTreeMap<Key, Suspect>,
    /// Since when every agent that could run a job has refused its plugin.
    refusing: HashMap<Key, u64>,
    /// Since when each output of an unfinished build has had no holder, and
    /// `None` once its job was given out to be run again.
    gone: HashMap<(Key, BlobId), Option<u64>>,
    chains: HashMap<BuildId, Vec<u64>>,
    /// Copies on their way, by blob and then machine.
    copied: BTreeMap<(BlobId, String), u64>,
    next_copy: u64,
    /// Where machines of other cells have blobs, by address.
    external: HashMap<BlobId, Vec<String>>,
}

impl Scheduler {
    /// The scheduler of a leader that took over at `now`.
    pub fn new(term: u64, now: u64, config: SchedConfig) -> Self {
        Self {
            term,
            since: now,
            config,
            agents: BTreeMap::new(),
            departed: BTreeMap::new(),
            leases: BTreeMap::new(),
            ran: HashMap::new(),
            holders: HashMap::new(),
            lost: HashMap::new(),
            proposed: HashSet::new(),
            looked: HashSet::new(),
            missing: HashMap::new(),
            suspects: BTreeMap::new(),
            refusing: HashMap::new(),
            gone: HashMap::new(),
            chains: HashMap::new(),
            copied: BTreeMap::new(),
            next_copy: now,
            external: HashMap::new(),
        }
    }

    pub fn term(&self) -> u64 {
        self.term
    }

    /// Whether agents may still be on their way to this leader.
    pub fn in_grace(&self, now: u64) -> bool {
        now < self.since + self.config.grace_ms
    }

    /// The machine a job runs on.
    pub fn runner(&self, build: BuildId, job: JobId) -> Option<&str> {
        self.leases.get(&(build, job)).map(|l| l.agent.as_str())
    }

    fn hold(&mut self, name: &str, blob: BlobId) {
        let Some(agent) = self.agents.get_mut(name) else {
            return;
        };
        if agent.blobs.len() < MAX_AGENT_BLOBS && agent.blobs.insert(blob) {
            self.holders
                .entry(blob)
                .or_default()
                .insert(name.to_string());
        }
    }

    fn let_go(&mut self, name: &str, blob: BlobId) {
        if let Some(holders) = self.holders.get_mut(&blob) {
            holders.remove(name);
            if holders.is_empty() {
                self.holders.remove(&blob);
            }
        }
    }

    pub fn register(&mut self, now: u64, mut info: AgentInfo, state: &State) {
        let name = info.name.clone();
        let running = std::mem::take(&mut info.running);
        let mut refused = std::mem::take(&mut info.refused);
        refused.truncate(MAX_REFUSED);
        let blobs = std::mem::take(&mut info.blobs);
        self.departed.remove(&name);
        // An agent that registers again may have restarted: what it was seen to
        // run and no longer does is lost. What it never confirmed is sent again.
        if let Some(old) = self.agents.get_mut(&name) {
            let gone: Vec<Key> = old
                .leases
                .iter()
                .filter(|key| !running.iter().any(|r| (r.build, r.job) == **key))
                .copied()
                .collect();
            for key in gone {
                match self.leases.get_mut(&key) {
                    Some(held) if held.confirmed && !held.finished => self.requeue(key),
                    Some(held) => held.sent = None,
                    None => {}
                }
            }
        }
        let leases = match self.agents.remove(&name) {
            Some(old) => {
                for blob in &old.blobs {
                    self.let_go(&name, *blob);
                }
                old.leases
            }
            None => BTreeSet::new(),
        };
        self.agents.insert(
            name.clone(),
            Agent {
                free_memory: info.memory_bytes,
                load: MachineLoad::default(),
                paused: false,
                ready_set: info.ready_set,
                held_sets: Vec::new(),
                sync_error: None,
                refused,
                seen: now,
                leases,
                reported: Vec::new(),
                cancel: BTreeSet::new(),
                copy: Vec::new(),
                told_sync: BTreeSet::new(),
                told_forget: BTreeSet::new(),
                blobs: HashSet::new(),
                info,
            },
        );
        for blob in blobs {
            self.hold(&name, blob);
        }
        self.take_running(now, &name, running, state);
    }

    /// Take in a heartbeat. False when the agent must register again.
    pub fn heartbeat(&mut self, now: u64, beat: &Heartbeat, state: &State) -> bool {
        let Some(agent) = self.agents.get_mut(&beat.name) else {
            return false;
        };
        agent.seen = now;
        agent.free_memory = beat.free_memory_bytes;
        agent.load.clone_from(&beat.load);
        agent.paused = beat.paused;
        agent.ready_set = beat.ready_set;
        agent.held_sets.clone_from(&beat.held_sets);
        agent.sync_error.clone_from(&beat.sync_error);
        agent.refused = beat.refused.iter().take(MAX_REFUSED).cloned().collect();
        let dropped: Vec<BlobId> = beat
            .dropped_blobs
            .iter()
            .copied()
            .filter(|blob| agent.blobs.remove(blob))
            .collect();
        for blob in dropped {
            self.let_go(&beat.name, blob);
        }
        for &blob in &beat.added_blobs {
            self.hold(&beat.name, blob);
        }
        self.take_running(now, &beat.name, beat.running.clone(), state);
        true
    }

    fn take_running(&mut self, now: u64, name: &str, running: Vec<Running>, state: &State) {
        let Some(agent) = self.agents.get_mut(name) else {
            return;
        };
        for r in &running {
            let key = (r.build, r.job);
            let open = state
                .builds
                .get(&r.build)
                .filter(|b| matches!(b.jobs.get(r.job.0 as usize), Some(None)))
                .and_then(|b| b.work.as_ref());
            let Some(work) = open else {
                agent.cancel.insert(key);
                continue;
            };
            match self.leases.get_mut(&key) {
                Some(held) if held.agent == name => {
                    held.confirmed = true;
                    held.heard = now;
                }
                // It was given to another machine since.
                Some(_) => {
                    agent.cancel.insert(key);
                }
                // A job an earlier leader gave out goes on.
                None => {
                    agent.cancel.remove(&key);
                    agent.leases.insert(key);
                    let needs = work.requirements.get(r.job.0 as usize);
                    self.leases.insert(
                        key,
                        Held {
                            agent: name.to_string(),
                            running: *r,
                            memory: needs.map_or(0, |n| n.memory_bytes),
                            confirmed: true,
                            finished: false,
                            sent: Some(now),
                            heard: now,
                        },
                    );
                }
            }
        }
        agent.reported = running;
    }

    /// Take a result from an agent: what to agree on now, if anything.
    pub fn result(&mut self, now: u64, result: &JobResult, state: &State) -> Option<Report> {
        let key = (result.running.build, result.running.job);
        if let Some(agent) = self.agents.get_mut(&result.name) {
            agent.reported.retain(|r| (r.build, r.job) != key);
        }
        if let Some(output) = result.output {
            self.hold(&result.name, output);
        }
        match self.leases.get_mut(&key) {
            Some(held) if held.agent == result.name => held.finished = true,
            // A late failure from a machine the job was taken from says nothing
            // about the machine that has it now.
            Some(_) if !result.outcome.is_success() => return None,
            Some(held) => held.finished = true,
            // This leader gave it out and took it back, so it may only be
            // saying that it was told to stop.
            None if result.running.term == self.term && !result.outcome.is_success() => {
                return None
            }
            None => {
                self.proposed.insert(key);
            }
        }
        let report = Report {
            build: key.0,
            job: key.1,
            outcome: result.outcome.clone(),
            output: result.output,
        };
        // A job that read other jobs' outputs may have failed only because the
        // machine holding them is gone, which is not known yet.
        let reads = state
            .builds
            .get(&key.0)
            .and_then(|b| b.needed(key.1 .0 as usize));
        match reads {
            Some(reads)
                if !report.outcome.is_success()
                    && !reads.is_empty()
                    && self.leases.contains_key(&key) =>
            {
                let suspect = Suspect {
                    report,
                    reads,
                    at: now,
                };
                self.suspects.insert(key, suspect);
                None
            }
            _ => Some(report),
        }
    }

    /// Believe the failures whose blobs are still held, and run the others
    /// again.
    fn judge(&mut self, now: u64, tick: &mut Tick) {
        let keys: Vec<Key> = self.suspects.keys().copied().collect();
        for key in keys {
            let Some(suspect) = self.suspects.get(&key) else {
                continue;
            };
            let heard = |blob: &BlobId| {
                if self.external.contains_key(blob) {
                    return true;
                }
                self.holders.get(blob).is_some_and(|names| {
                    names.iter().any(|n| {
                        self.agents
                            .get(n)
                            .is_some_and(|a| a.seen >= suspect.at + ALIVE_AFTER_MS)
                    })
                })
            };
            if suspect.reads.iter().any(|&b| !self.available(b)) {
                self.suspects.remove(&key);
                self.requeue(key);
            } else if suspect.reads.iter().all(heard)
                || now >= suspect.at + self.config.lost_after_ms + ALIVE_AFTER_MS
            {
                if let Some(suspect) = self.suspects.remove(&key) {
                    tick.finish.push(suspect.report);
                }
            }
        }
    }

    /// Find the outputs of unfinished builds that no machine holds, and have
    /// their jobs run again. An output waits a moment for a holder to report.
    fn find_lost(&mut self, now: u64, state: &State, tick: &mut Tick) {
        if self.in_grace(now) || self.agents.is_empty() {
            return;
        }
        let mut gone = HashMap::new();
        for (&id, build) in state.open_builds() {
            for (i, done) in build.jobs.iter().enumerate() {
                let Some(output) = done.as_ref().and_then(|d| d.output) else {
                    continue;
                };
                if self.available(output) {
                    continue;
                }
                let key = (id, JobId(i as u32));
                let mut since = self.gone.get(&(key, output)).copied().unwrap_or(Some(now));
                if since.is_some_and(|at| now - at >= self.config.lost_after_ms / 2) {
                    since = None;
                    tick.reopen.push(Lost {
                        build: id,
                        job: key.1,
                        output,
                    });
                }
                gone.insert((key, output), since);
            }
        }
        self.gone = gone;
    }

    /// The outputs given out to be run again could not be agreed on.
    pub fn keep(&mut self, lost: &[Lost]) {
        for lost in lost {
            self.gone.remove(&((lost.build, lost.job), lost.output));
        }
    }

    /// The results given out could not be agreed on.
    pub fn reopen(&mut self, reports: &[Report]) {
        for report in reports {
            let key = (report.build, report.job);
            self.proposed.remove(&key);
            self.looked.remove(&key);
            if self.leases.get(&key).is_some_and(|held| held.finished) {
                self.drop_lease(key);
            }
        }
    }

    /// Whether the events an agent sends for this job count: it holds the job,
    /// or did until a moment ago and may still be sending its last lines.
    pub fn speaks_for(&self, name: &str, build: BuildId, job: JobId) -> bool {
        self.runner(build, job).map_or_else(
            || {
                self.ran
                    .get(&(build, job))
                    .is_some_and(|(ran, _)| ran == name)
            },
            |runner| runner == name,
        )
    }

    fn drop_lease(&mut self, key: Key) -> Option<Held> {
        let held = self.leases.remove(&key)?;
        if let Some(agent) = self.agents.get_mut(&held.agent) {
            agent.leases.remove(&key);
        }
        Some(held)
    }

    /// Take back a lease whose machine is gone or silent about it.
    fn requeue(&mut self, key: Key) {
        if let Some(held) = self.drop_lease(key) {
            if let Some(agent) = self.agents.get_mut(&held.agent) {
                agent.cancel.insert(key);
            }
            *self.lost.entry(key).or_default() += 1;
        }
    }

    fn expire(&mut self, now: u64) {
        let limit = self.config.lost_after_ms;
        let gone: Vec<String> = self
            .agents
            .iter()
            .filter(|(_, a)| now.saturating_sub(a.seen) > limit)
            .map(|(name, _)| name.clone())
            .collect();
        let kept = LOST_LISTED_MS;
        self.departed
            .retain(|_, (at, _)| now.saturating_sub(*at) <= kept);
        for name in gone {
            let Some(agent) = self.agents.get(&name) else {
                continue;
            };
            let status = AgentStatus {
                running: 0,
                alive: false,
                ..status_of(agent)
            };
            self.departed.insert(name.clone(), (now, status));
            if self.departed.len() > MAX_DEPARTED {
                let oldest = self.departed.iter().min_by_key(|(_, (at, _))| *at);
                if let Some(oldest) = oldest.map(|(name, _)| name.clone()) {
                    self.departed.remove(&oldest);
                }
            }
            #[expect(clippy::needless_collect, reason = "requeueing changes all of `self`")]
            for key in agent.leases.iter().copied().collect::<Vec<_>>() {
                match self.leases.get(&key) {
                    Some(held) if held.finished => {}
                    _ => self.requeue(key),
                }
            }
            if let Some(agent) = self.agents.remove(&name) {
                for blob in agent.blobs {
                    self.let_go(&name, blob);
                }
            }
            self.copied.retain(|(_, to), _| *to != name);
        }
        // An agent that is there but does not run what it was given.
        let silent: Vec<Key> = self
            .leases
            .iter()
            .filter(|(_, held)| {
                let patience = if held.confirmed { limit } else { 2 * limit };
                !held.finished && now.saturating_sub(held.heard) > patience
            })
            .map(|(key, _)| *key)
            .collect();
        for key in silent {
            self.requeue(key);
        }
    }

    /// Let go of the leases of jobs that are done, and of what is remembered
    /// about builds that are gone.
    fn settle(&mut self, now: u64, state: &State) {
        let open = |key: &Key| {
            state.builds.get(&key.0).is_some_and(|b| {
                b.finished.is_none() && matches!(b.jobs.get(key.1 .0 as usize), Some(None))
            })
        };
        let done: Vec<Key> = self.leases.keys().filter(|k| !open(k)).copied().collect();
        for key in done {
            self.suspects.remove(&key);
            let Some(held) = self.drop_lease(key) else {
                continue;
            };
            if held.finished {
                self.ran.insert(key, (held.agent, now));
                continue;
            }
            if let Some(agent) = self.agents.get_mut(&held.agent) {
                // Cancelled, failed as unsafe, or another machine was first.
                agent.cancel.insert(key);
            }
        }
        // A job given out but not taken up whose needed output is being remade
        // is taken back.
        let early: Vec<Key> = self
            .leases
            .iter()
            .filter(|(key, held)| {
                !held.confirmed
                    && !held.finished
                    && state
                        .builds
                        .get(&key.0)
                        .is_some_and(|b| b.needed(key.1 .0 as usize).is_none())
            })
            .map(|(key, _)| *key)
            .collect();
        for key in early {
            if let Some(held) = self.drop_lease(key) {
                if let Some(agent) = self.agents.get_mut(&held.agent) {
                    agent.cancel.insert(key);
                }
            }
        }
        self.ran
            .retain(|_, (_, at)| now.saturating_sub(*at) < LAST_LINES_MS);
        self.proposed.retain(&open);
        self.looked.retain(&open);
        self.lost.retain(|k, _| open(k));
        self.missing.retain(|k, _| open(k));
        self.refusing.retain(|k, _| open(k));
        self.chains
            .retain(|id, _| state.builds.get(id).is_some_and(|b| b.finished.is_none()));
        // A copy here makes the word of another cell needless.
        let holders = &self.holders;
        self.external.retain(|blob, _| !holders.contains_key(blob));
    }

    /// Give out what can be given out.
    pub fn tick(&mut self, now: u64, state: &State) -> Tick {
        let mut tick = Tick::default();
        self.expire(now);
        self.settle(now, state);
        self.judge(now, &mut tick);
        self.find_lost(now, state, &mut tick);
        self.assign(now, state, &mut tick);
        if now >= self.next_copy && !self.in_grace(now) {
            self.next_copy = now + COPY_EVERY_MS;
            self.order_copies(now, state);
        }
        for (name, agent) in &self.agents {
            if !agent.cancel.is_empty() || !agent.copy.is_empty() || self.has_set_news(agent, state)
            {
                tick.wake.insert(name.clone());
            }
        }
        tick.wake
            .extend(tick.started.iter().map(|s| s.machine.clone()));
        tick
    }

    fn ready_jobs<'s>(&mut self, state: &'s State) -> Vec<(Key, &'s Build)> {
        let mut jobs = Vec::new();
        let lent: HashSet<Key> = state
            .loans
            .values()
            .flat_map(|loan| loan.jobs.iter().map(|&job| (loan.build, job)))
            .collect();
        for (&id, build) in state.open_builds() {
            let Some(work) = &build.work else { continue };
            let chain = self
                .chains
                .entry(id)
                .or_insert_with(|| work.graph.remaining_chain_ms());
            for (i, spec) in work.graph.jobs().iter().enumerate() {
                let key = (id, JobId(i as u32));
                if build.jobs[i].is_none()
                    && spec.needs.iter().all(|n| {
                        build.jobs[n.0 as usize]
                            .as_ref()
                            .is_some_and(|d| d.outcome.is_success())
                    })
                    && !self.leases.contains_key(&key)
                    && !self.proposed.contains(&key)
                    && !lent.contains(&key)
                {
                    // The cell's own builds go before what it runs for others.
                    let priority = Reverse(work.policy.priority);
                    let order = (build.lent, priority, Reverse(chain[i]), build.order, i);
                    jobs.push((order, key, build));
                }
            }
        }
        jobs.sort_unstable_by_key(|j| j.0);
        jobs.into_iter()
            .map(|(_, key, build)| (key, build))
            .collect()
    }

    /// The machines that could take new work now.
    fn slots(&self) -> Vec<Slot> {
        self.agents
            .iter()
            .filter(|(_, a)| !a.paused && a.free_memory >= self.config.memory_floor)
            .filter_map(|(name, agent)| {
                let mut cpu: Vec<bool> = vec![true; agent.info.cpu_lanes.min(4096) as usize];
                let mut gpu: Vec<bool> = vec![true; agent.info.gpus.len()];
                let mut memory = agent.info.memory_bytes;
                let mut take = |lane, index: u32| {
                    let lanes = match lane {
                        LaneKind::Cpu => &mut cpu,
                        LaneKind::Gpu => &mut gpu,
                    };
                    if let Some(free) = lanes.get_mut(index as usize) {
                        *free = false;
                    }
                };
                let leased = agent.leases.iter().filter_map(|k| self.leases.get(k));
                for held in leased.filter(|held| !held.finished) {
                    take(held.running.lane, held.running.index);
                    memory = memory.saturating_sub(held.memory);
                }
                for r in &agent.reported {
                    take(r.lane, r.index);
                }
                let free = |lanes: Vec<bool>| -> Vec<u32> {
                    (0..lanes.len() as u32)
                        .rev()
                        .filter(|&i| lanes[i as usize])
                        .collect()
                };
                let (cpu, gpu) = (free(cpu), free(gpu));
                (!cpu.is_empty() || !gpu.is_empty()).then(|| Slot {
                    name: name.clone(),
                    cpu,
                    gpu,
                    memory,
                })
            })
            .collect()
    }

    fn assign(&mut self, now: u64, state: &State, tick: &mut Tick) {
        let jobs = self.ready_jobs(state);
        if jobs.is_empty() {
            return;
        }
        let mut slots = self.slots();
        let by_name: HashMap<String, usize> = slots
            .iter()
            .enumerate()
            .map(|(i, s)| (s.name.clone(), i))
            .collect();
        let mut classes: HashMap<Class, VecDeque<usize>> = HashMap::new();
        let grace = self.in_grace(now);
        let any_refused = self.agents.values().any(|a| !a.refused.is_empty());
        let mut refusals: HashMap<Class, Option<String>> = HashMap::new();
        let none = Requirements::default();
        for (key, build) in jobs {
            let Some(work) = &build.work else { continue };
            let job = key.1 .0 as usize;
            let spec = &work.graph.jobs()[job];
            let needs = work.requirements.get(job).unwrap_or(&none);
            let builder = work.builder(job);
            let input = work.inputs[job];
            let Some(needed) = build.needed(job) else {
                continue;
            };
            if !work.policy.fresh && self.looked.insert(key) {
                let cached = state
                    .results
                    .get(&result_key(&builder, input, &needed))
                    .filter(|c| self.available(c.output));
                if let Some(cached) = cached {
                    self.proposed.insert(key);
                    tick.finish.push(Report {
                        build: key.0,
                        job: key.1,
                        outcome: Outcome::Cached,
                        output: Some(cached.output),
                    });
                    continue;
                }
            }
            // A job an earlier leader gave out may be running unreported.
            if grace && build.term != self.term {
                continue;
            }
            if self.lost.get(&key).is_some_and(|&n| n >= MAX_LOST) {
                self.fail(key, format!("lost its machine {MAX_LOST} times"), tick);
                continue;
            }
            // Only an input a client uploaded cannot be made again.
            if !self.available(input) {
                if !grace && !self.agents.is_empty() {
                    let since = *self.missing.entry(key).or_insert(now);
                    if now.saturating_sub(since) > self.config.blob_wait_ms {
                        self.fail(key, format!("no agent holds its input {input}"), tick);
                    }
                }
                continue;
            }
            self.missing.remove(&key);
            if needed.iter().any(|&b| !self.available(b)) {
                continue;
            }
            let blobs = std::iter::once(input).chain(needed.iter().copied());
            let class = Class {
                lane: spec.lane,
                set: build.set,
                builder,
                os: needs.os.clone(),
                arch: needs.arch.clone(),
                toolchain: needs.toolchain.clone(),
                memory: needs.memory_bytes,
                video: needs.video_memory_bytes,
                gpu: needs.gpu.clone(),
                only: work.policy.only.clone(),
                never: work.policy.never.clone(),
            };
            if any_refused {
                let why = refusals
                    .entry(class.clone())
                    .or_insert_with(|| self.refused_by_all(state, &class, needs));
                if let Some(why) = why.clone() {
                    if grace {
                        continue;
                    }
                    let since = *self.refusing.entry(key).or_insert(now);
                    if now.saturating_sub(since) >= self.config.refused_wait_ms {
                        self.fail(key, why, tick);
                    }
                    continue;
                }
            }
            self.refusing.remove(&key);
            let agents = &self.agents;
            let candidates = classes.entry(class).or_insert_with_key(|class| {
                (0..slots.len())
                    .filter(|&i| {
                        agents.get(&slots[i].name).is_some_and(|a| {
                            work.policy.allows(&slots[i].name)
                                && meets(&a.info, class.lane, needs)
                                && ready(a, state, class.set, &class.builder)
                        })
                    })
                    .collect()
            });
            if candidates.is_empty() {
                continue;
            }
            let fits = |i: usize, slots: &[Slot]| -> Option<u32> {
                let slot = &slots[i];
                let agent = agents.get(&slot.name)?;
                if slot.memory < needs.memory_bytes {
                    return None;
                }
                slot.lane(agent, spec.lane, needs)
            };
            // The machine that holds most of what the job reads.
            let mut held: BTreeMap<usize, u32> = BTreeMap::new();
            for blob in blobs {
                for name in self
                    .holders
                    .get(&blob)
                    .into_iter()
                    .flatten()
                    .take(AFFINITY_SCAN)
                {
                    if let Some(&i) = by_name.get(name) {
                        *held.entry(i).or_default() += 1;
                    }
                }
            }
            let mut best = held
                .iter()
                .filter(|&(&i, _)| {
                    fits(i, &slots).is_some()
                        && work.policy.allows(&slots[i].name)
                        && agents.get(&slots[i].name).is_some_and(|a| {
                            meets(&a.info, spec.lane, needs)
                                && ready(a, state, build.set, &work.builder(job))
                        })
                })
                .max_by_key(|&(&i, &count)| (count, slots[i].cpu.len(), Reverse(i)))
                .map(|(&i, _)| i)
                .and_then(|i| Some((i, fits(i, &slots)?)));
            // Otherwise the next in turn, so that work spreads.
            while best.is_none() {
                let Some(i) = candidates.pop_front() else {
                    break;
                };
                if let Some(index) = fits(i, &slots) {
                    best = Some((i, index));
                    candidates.push_back(i);
                }
            }
            let Some((i, index)) = best else { continue };
            let slot = &mut slots[i];
            match spec.lane {
                LaneKind::Cpu => slot.cpu.retain(|&l| l != index),
                LaneKind::Gpu => slot.gpu.retain(|&l| l != index),
            }
            slot.memory -= needs.memory_bytes;
            let name = slot.name.clone();
            if let Some(agent) = self.agents.get_mut(&name) {
                agent.leases.insert(key);
                agent.cancel.remove(&key);
            }
            let running = Running {
                build: key.0,
                job: key.1,
                term: self.term,
                lane: spec.lane,
                index,
            };
            self.leases.insert(
                key,
                Held {
                    agent: name.clone(),
                    running,
                    memory: needs.memory_bytes,
                    confirmed: false,
                    finished: false,
                    sent: None,
                    heard: now,
                },
            );
            tick.started.push(Started {
                build: key.0,
                job: key.1,
                machine: name,
                lane: spec.lane,
                index,
            });
        }
    }

    /// Why no agent will run this kind of job, if every agent that otherwise
    /// could has refused the plugins that offer it.
    fn refused_by_all(&self, state: &State, class: &Class, needs: &Requirements) -> Option<String> {
        let mut why = None;
        for agent in self.agents.values() {
            if !meets(&agent.info, class.lane, needs) {
                continue;
            }
            if agent.info.builtin.contains(&class.builder) {
                return None;
            }
            for plugin in offering(state.plugins(class.set), &class.builder) {
                if !can_load(&agent.info, plugin) {
                    continue;
                }
                // One that has not said it refuses may yet run it.
                let reason = refusal(agent, class.set, plugin)?;
                why.get_or_insert_with(|| {
                    format!(
                        "every agent that could run it refused plugin {} {}: {reason}",
                        plugin.id, plugin.version
                    )
                });
            }
        }
        why
    }

    fn fail(&mut self, key: Key, why: String, tick: &mut Tick) {
        self.proposed.insert(key);
        tick.finish.push(Report {
            build: key.0,
            job: key.1,
            outcome: Outcome::Failed(why),
            output: None,
        });
    }

    /// The `count` machines `blob` belongs on, best first, leaving out those
    /// `skip` names.
    fn placed(&self, blob: BlobId, count: usize, skip: impl Fn(&str) -> bool) -> Vec<&str> {
        let mut best: Vec<(u64, &str)> = Vec::with_capacity(count + 1);
        for name in self.agents.keys().filter(|n| !skip(n)) {
            let entry = (score(name, blob), name.as_str());
            let at = best.partition_point(|b| *b > entry);
            if at < count {
                best.insert(at, entry);
                best.truncate(count);
            }
        }
        best.into_iter().map(|(_, name)| name).collect()
    }

    fn addresses<'a>(&self, names: impl IntoIterator<Item = &'a str>) -> Vec<String> {
        names
            .into_iter()
            .filter_map(|n| Some(self.agents.get(n)?.info.blob_addr.clone()))
            .collect()
    }

    /// The addresses of this cell's machines that have `blob`.
    fn held_at(&self, blob: BlobId) -> Vec<String> {
        let holders = self.holders.get(&blob).into_iter().flatten();
        self.addresses(holders.take(8).map(String::as_str))
    }

    /// Where an agent can fetch `blob` from, in this cell or another.
    fn sources(&self, blob: BlobId) -> Vec<String> {
        let held = self.held_at(blob);
        match self.external.get(&blob) {
            Some(elsewhere) if held.is_empty() => elsewhere.clone(),
            _ => held,
        }
    }

    /// Whether some machine can be asked for `blob`.
    fn available(&self, blob: BlobId) -> bool {
        self.holders.contains_key(&blob) || self.external.contains_key(&blob)
    }

    /// Where this cell's machines have those of `blobs` that they have. It
    /// does not work out where blobs belong, which takes long for many.
    pub fn held(&self, blobs: &[BlobId]) -> Vec<(BlobId, Vec<String>)> {
        blobs
            .iter()
            .filter(|b| self.holders.contains_key(b))
            .map(|&blob| (blob, self.held_at(blob)))
            .collect()
    }

    /// What this cell's machines hold of `blobs`, and where they belong.
    pub fn locate(&self, blobs: &[BlobId]) -> Vec<Location> {
        blobs
            .iter()
            .map(|&blob| Location {
                blob,
                holders: self.held_at(blob),
                belongs: self.addresses(self.placed(blob, REPLICAS, |_| false)),
            })
            .collect()
    }

    /// What unfinished builds and the plugin sets read.
    fn needed_blobs(state: &State) -> BTreeSet<BlobId> {
        let mut needed = BTreeSet::new();
        for (_, build) in state.open_builds() {
            let Some(work) = &build.work else { continue };
            for (input, done) in work.inputs.iter().zip(&build.jobs) {
                match done {
                    None => needed.insert(*input),
                    Some(done) => done.output.is_some_and(|o| needed.insert(o)),
                };
            }
            needed.extend(work.outside.iter().flatten());
        }
        for set in state.retained_sets() {
            let files = state.plugins(set).iter().flat_map(|p| &p.files);
            needed.extend(files.map(|f| f.blob));
        }
        needed
    }

    /// The needed blobs no machine of this cell has, which another cell may.
    /// What was learned of blobs that are not needed any more is forgotten.
    pub fn wanted(&mut self, state: &State) -> Vec<BlobId> {
        let mut wanted = Self::needed_blobs(state);
        self.external.retain(|blob, _| wanted.contains(blob));
        wanted.retain(|blob| !self.holders.contains_key(blob));
        wanted.into_iter().collect()
    }

    /// Take what other cells answered about `asked`. While one of them did not
    /// answer, what was known is kept.
    pub fn set_external(
        &mut self,
        asked: &[BlobId],
        mut found: HashMap<BlobId, Vec<String>>,
        all_answered: bool,
    ) {
        for &blob in asked {
            match found.remove(&blob).filter(|f| !f.is_empty()) {
                Some(addresses) => {
                    self.external.insert(blob, addresses);
                }
                None if all_answered => {
                    self.external.remove(&blob);
                }
                None => {}
            }
        }
    }

    pub fn load(&self) -> Load {
        let lanes = |a: &Agent| a.info.cpu_lanes + a.info.gpus.len() as u32;
        Load {
            agents: self.agents.len() as u32,
            lanes: self.agents.values().map(lanes).sum(),
            running: self.leases.len() as u32,
        }
    }

    /// The jobs that could run but have no lane, the least urgent last.
    pub fn backlog(&mut self, state: &State) -> Vec<(BuildId, JobId)> {
        let jobs = self.ready_jobs(state);
        jobs.into_iter().map(|(key, _)| key).collect()
    }

    /// Order copies of what is needed and on too few machines.
    fn order_copies(&mut self, now: u64, state: &State) {
        self.copied
            .retain(|_, at| now.saturating_sub(*at) < COPY_RETRY_MS);
        let mut needed = Self::needed_blobs(state);
        needed.extend(state.results.values().map(|c| c.output));
        let mut orders = Vec::new();
        for blob in needed {
            if orders.len() >= COPIES_PER_PASS {
                break;
            }
            if !self.available(blob) {
                continue;
            }
            let none = BTreeSet::new();
            let holders = self.holders.get(&blob).unwrap_or(&none);
            let from = (Bound::Included((blob, String::new())), Bound::Unbounded);
            let on_the_way: Vec<&str> = self
                .copied
                .range(from)
                .take_while(|((b, _), _)| *b == blob)
                .map(|((_, name), _)| name.as_str())
                .collect();
            let have = holders.len() + on_the_way.len();
            if have >= REPLICAS {
                continue;
            }
            let targets = self.placed(blob, REPLICAS - have, |name| {
                holders.contains(name) || on_the_way.contains(&name)
            });
            for to in targets {
                orders.push((to.to_string(), blob, self.sources(blob)));
            }
        }
        for (to, blob, sources) in orders {
            self.copied.insert((blob, to.clone()), now);
            if let Some(agent) = self.agents.get_mut(&to) {
                agent.copy.push((blob, sources));
            }
        }
    }

    /// The sets the agent should sync and those it should forget.
    fn set_orders(agent: &Agent, state: &State) -> (Vec<u64>, Vec<u64>) {
        let retained = state.retained_sets();
        let sync = retained
            .iter()
            .copied()
            .filter(|&set| {
                // Set 0 is nothing to sync.
                set != 0
                    && agent.ready_set != set
                    && (set == state.current || !agent.held_sets.contains(&set))
            })
            .collect();
        let forget = agent
            .held_sets
            .iter()
            .copied()
            .filter(|set| !retained.contains(set))
            .collect();
        (sync, forget)
    }

    fn has_set_news(&self, agent: &Agent, state: &State) -> bool {
        let (sync, forget) = Self::set_orders(agent, state);
        sync.iter().any(|s| !agent.told_sync.contains(s))
            || forget.iter().any(|s| !agent.told_forget.contains(s))
    }

    fn unsent(&self, held: &Held, now: u64) -> bool {
        let again = self.config.lost_after_ms / 2;
        !held.confirmed
            && !held.finished
            && held.sent.is_none_or(|at| now.saturating_sub(at) >= again)
    }

    /// Whether a heartbeat from `name` should be answered at once.
    pub fn has_news(&self, name: &str, now: u64, state: &State) -> bool {
        let Some(agent) = self.agents.get(name) else {
            return true;
        };
        !agent.cancel.is_empty()
            || !agent.copy.is_empty()
            || agent
                .leases
                .iter()
                .any(|k| self.leases.get(k).is_some_and(|h| self.unsent(h, now)))
            || self.has_set_news(agent, state)
    }

    /// The orders for `name`, which are then counted as sent.
    pub fn orders(&mut self, name: &str, now: u64, state: &State) -> Orders {
        let mut orders = Orders {
            term: self.term,
            current_set: state.current,
            ..Orders::default()
        };
        let Some(agent) = self.agents.get(name) else {
            return orders;
        };
        let keys: Vec<Key> = agent.leases.iter().copied().collect();
        for key in keys {
            let Some(held) = self.leases.get(&key) else {
                continue;
            };
            if !self.unsent(held, now) {
                continue;
            }
            let running = held.running;
            let Some(build) = state.builds.get(&key.0) else {
                continue;
            };
            let Some(work) = &build.work else { continue };
            let job = key.1 .0 as usize;
            let input = work.inputs[job];
            let Some(needed) = build.needed(job) else {
                continue;
            };
            let sources = std::iter::once(input)
                .chain(needed.iter().copied())
                .map(|blob| (blob, self.sources(blob)))
                .collect();
            orders.start.push(Lease {
                running,
                set: build.set,
                builder: work.builder(job),
                input,
                needed,
                sources,
            });
            if let Some(held) = self.leases.get_mut(&key) {
                held.sent = Some(now);
            }
        }
        if let Some(agent) = self.agents.get_mut(name) {
            let (sync, forget) = Self::set_orders(agent, state);
            orders.cancel = std::mem::take(&mut agent.cancel).into_iter().collect();
            orders.copy = std::mem::take(&mut agent.copy);
            agent.told_sync = sync.iter().copied().collect();
            agent.told_forget = forget.iter().copied().collect();
            orders.sync = sync.iter().map(|&s| state.set_info(s)).collect();
            orders.forget_sets = forget;
        }
        orders
    }

    /// The agents by name, with those lost a short while ago as not alive.
    pub fn agent_status(&self) -> Vec<AgentStatus> {
        let mut all: Vec<AgentStatus> = self
            .agents
            .values()
            .map(status_of)
            .chain(self.departed.values().map(|(_, status)| status.clone()))
            .collect();
        all.sort_by(|a, b| a.name.cmp(&b.name));
        all
    }

    /// Whether the cluster can do all of `needs` with the current plugin set.
    pub fn check(&self, state: &State, needs: &[Need]) -> CheckAnswer {
        let plugins = state.plugins(state.current);
        let mut offered = state.set_info(state.current).builders();
        let builtin: BTreeSet<&BuilderRef> =
            self.agents.values().flat_map(|a| &a.info.builtin).collect();
        offered
            .builders
            .extend(builtin.into_iter().map(|b| BuilderInfo {
                builder: b.clone(),
                plugin: "engine".into(),
                lane: LaneKind::Cpu,
            }));
        let offered = PluginSet {
            number: state.current,
            builders: offered.builders,
        };
        let mismatches = offered.check(needs.iter().filter_map(|n| n.builder.as_ref()));
        let mut missing: Vec<String> = mismatches
            .iter()
            .map(|m| {
                let id = match m {
                    nebula_proto::Mismatch::Missing(b) => &b.id,
                    nebula_proto::Mismatch::Version { needed, .. } => &needed.id,
                };
                let plugin = plugins
                    .iter()
                    .find(|p| p.builders.iter().any(|b| b.builder.id == *id))
                    .map(|p| format!(" (plugin {} {})", p.id, p.version))
                    .unwrap_or_default();
                format!("{m}{plugin}, plugin set {}", state.current)
            })
            .collect();
        let mut few = Vec::new();
        for need in needs {
            if need
                .builder
                .as_ref()
                .is_some_and(|b| !offered.check([b]).is_empty())
            {
                continue;
            }
            match self.capable(state.current, plugins, need) {
                Err(why) => missing.push(why),
                Ok(count @ 1..=2) => {
                    let what = need.builder.as_ref().map_or("a job".to_string(), |b| {
                        format!("builder \"{}\" version {}", b.id, b.version)
                    });
                    few.push(format!("only {count} agent(s) can take {what}"));
                }
                Ok(_) => {}
            }
        }
        missing.sort();
        missing.dedup();
        few.sort();
        few.dedup();
        let verdict = if !missing.is_empty() {
            Verdict::WillNot(missing)
        } else if !few.is_empty() {
            Verdict::Slowly(few)
        } else {
            Verdict::WillRun
        };
        CheckAnswer {
            set: state.current,
            verdict,
            mismatches,
        }
    }

    /// How many agents could take `need`, or what none of them has.
    fn capable(&self, set: u64, plugins: &[PluginEntry], need: &Need) -> Result<usize, String> {
        let mut left: Vec<&Agent> = self.agents.values().collect();
        if left.is_empty() {
            return Err("no agent is connected".into());
        }
        let mut lane = need.lane;
        let mut what = "a job".to_string();
        if let Some(builder) = &need.builder {
            what = format!("builder \"{}\" version {}", builder.id, builder.version);
            let offers: Vec<&PluginEntry> = offering(plugins, builder).collect();
            let builtin = |a: &Agent| a.info.builtin.contains(builder);
            left.retain(|a| builtin(a) || offers.iter().any(|p| can_load(&a.info, p)));
            if left.is_empty() {
                let (id, version, host) = offers
                    .first()
                    .map_or(("engine", "", ""), |p| (&p.id, &p.version, &p.host_version));
                return Err(format!(
                    "no agent can load plugin {id} {version} (host {host}, for its platform), which offers {what}"
                ));
            }
            let refused = left
                .iter()
                .find_map(|a| offers.iter().find_map(|&p| Some((p, refusal(a, set, p)?))));
            // One that is still fetching a plugin may yet take it.
            left.retain(|a| {
                builtin(a)
                    || offers
                        .iter()
                        .any(|p| can_load(&a.info, p) && refusal(a, set, p).is_none())
            });
            if let (true, Some((p, reason))) = (left.is_empty(), refused) {
                return Err(format!(
                    "plugin {} {}, which offers {what}, is refused by every agent that could run it: {reason}",
                    p.id, p.version
                ));
            }
            if let Some(info) = offers
                .iter()
                .find_map(|p| p.builders.iter().find(|b| b.builder == *builder))
            {
                lane = lane.or(Some(info.lane));
            }
        }
        let needs = &need.requirements;
        let lane = lane.unwrap_or(LaneKind::Cpu);
        // Add one requirement at a time, to name the one nobody meets.
        let mut so_far = Requirements::default();
        type Step = (
            fn(&mut Requirements, &Requirements),
            fn(&Requirements) -> String,
        );
        let steps: [Step; 6] = [
            (
                |s, n| s.os.clone_from(&n.os),
                |n| format!("os {}", n.os.as_deref().unwrap_or("any")),
            ),
            (
                |s, n| s.arch.clone_from(&n.arch),
                |n| format!("arch {}", n.arch.as_deref().unwrap_or("any")),
            ),
            (
                |s, n| s.toolchain.clone_from(&n.toolchain),
                |n| format!("toolchain {}", n.toolchain.as_deref().unwrap_or("any")),
            ),
            (
                |s, n| s.memory_bytes = n.memory_bytes,
                |n| format!("{} MiB of memory", n.memory_bytes >> 20),
            ),
            (
                |s, n| s.video_memory_bytes = n.video_memory_bytes,
                |n| {
                    format!(
                        "a GPU with {} MiB of video memory",
                        n.video_memory_bytes >> 20
                    )
                },
            ),
            (
                |s, n| s.gpu.clone_from(&n.gpu),
                |n| format!("a GPU named {}", n.gpu.as_deref().unwrap_or("any")),
            ),
        ];
        for (add, name) in steps {
            add(&mut so_far, needs);
            let last = left.len();
            left.retain(|a| has(&a.info, &so_far));
            if left.is_empty() && last > 0 {
                return Err(format!("no agent that can run {what} has {}", name(needs)));
            }
        }
        left.retain(|a| meets(&a.info, lane, needs));
        if left.is_empty() {
            return Err(format!(
                "no agent that can run {what} has a {} lane for it",
                lane.label()
            ));
        }
        Ok(left.len())
    }
}

#[cfg(test)]
mod tests;
