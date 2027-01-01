//! One coordinator: it answers requests, drives the scheduler while it leads,
//! and copies events to the others.

mod federation;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use nebula_net::{Cluster, Handler, Keys};
use nebula_proto::wire::{
    AgentInfo, BuildStatus, BuildSummary, CheckAnswer, ClusterStatus, CompileNote,
    CoordinatorStatus, Heartbeat, JobResult, JobState, PluginChange, Request, Response, Role,
    Submission, Verdict, HOLD_MS, PROTOCOL,
};
use nebula_proto::{BuildId, BuilderRef, EventKind, JobId};
use openraft::error::{ClientWriteError, RaftError};
use openraft::ServerState;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot, watch, Notify};
use tokio::task::JoinSet;
use tokio::time::{timeout, Instant};

use crate::cells::{RootView, Welcome};
use crate::codec::{decode, encode};
use crate::events::{Cursors, Events};
use crate::peer::{Network, Peer, PeerReply, PeerRequest};
use crate::raft::Raft;
use crate::sched::{Need, SchedConfig, Scheduler};
use crate::state::{
    encoded_size, Applied, Command, Lost, Report, State, MAX_BUILD_JOBS, MAX_SUBMISSION_BYTES,
};
use crate::store::{blocking, lock, LogStore, StateMachine};

/// How long a change may take to be agreed on before it counts as no quorum.
const PROPOSE_TIMEOUT: Duration = Duration::from_secs(5);
/// A snapshot is taken early when the log takes more than this on disk.
const MAX_LOG_BYTES: usize = 64 << 20;
/// The most results one log entry carries.
const REPORTS_PER_ENTRY: usize = 512;
/// The most events one answer carries.
const EVENTS_PER_ANSWER: usize = 5_000;
/// The most builds `Cluster` lists.
const LISTED_BUILDS: usize = 100;
/// How often the events are copied to the followers.
const COPY_INTERVAL: Duration = Duration::from_millis(100);

/// Where a coordinator group stands in a large cluster.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Place {
    /// The whole cluster.
    #[default]
    Alone,
    /// One cell, named by [`Config::cell`], of the cluster whose root
    /// coordinators are at these addresses.
    Cell(Vec<String>),
    /// The root, which records the cells and which has each build.
    Root,
}

/// What one coordinator is started with.
#[derive(Clone, Debug)]
pub struct Config {
    pub id: u64,
    /// Every coordinator of the group, this one included, by id, with the
    /// address others reach it at.
    pub peers: BTreeMap<u64, String>,
    pub data_dir: PathBuf,
    /// The name of the cell this cluster is, if it is one of several.
    pub cell: Option<String>,
    pub place: Place,
    /// How often a cell reports to the root.
    pub report_ms: u64,
    /// The root declares a cell down when it has been silent this long.
    pub down_after_ms: u64,
    /// The cluster key is required.
    pub keys: Keys,
    pub heartbeat_ms: u64,
    pub election_min_ms: u64,
    pub election_max_ms: u64,
    /// A snapshot is taken, and the log purged, every this many entries.
    pub snapshot_every: u64,
    pub sched: SchedConfig,
}

impl Config {
    pub fn new(id: u64, peers: BTreeMap<u64, String>, data_dir: PathBuf, keys: Keys) -> Self {
        Self {
            id,
            peers,
            data_dir,
            cell: None,
            place: Place::Alone,
            report_ms: 500,
            down_after_ms: 15_000,
            keys,
            heartbeat_ms: 200,
            election_min_ms: 1_000,
            election_max_ms: 2_000,
            snapshot_every: 1_024,
            sched: SchedConfig::default(),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum StartError {
    #[error("configuration: {0}")]
    Config(String),
    #[error("data directory: {0}")]
    Data(#[from] std::io::Error),
    #[error("raft: {0}")]
    Raft(String),
}

/// What only the leader holds.
struct Session {
    scheduler: Scheduler,
    /// Rung when an agent has new orders.
    bells: HashMap<String, Arc<Notify>>,
    /// The cells, in the root.
    view: RootView,
    /// Where lent jobs run, in a cell.
    lent: HashMap<(BuildId, JobId), String>,
    /// The last line taken of each lent job, by the loan and the job of its own build.
    seen: HashMap<(BuildId, JobId), u64>,
}

impl Session {
    fn bell(&mut self, name: &str) -> Arc<Notify> {
        self.bells.entry(name.to_string()).or_default().clone()
    }

    fn ring(&self, name: &str) {
        if let Some(bell) = self.bells.get(name) {
            bell.notify_one();
        }
    }
}

/// The latest compiles kept off the agents, by revision.
#[derive(Default)]
struct Notes {
    held: VecDeque<(u64, CompileNote)>,
    last: u64,
}

impl Notes {
    /// `now` keeps revisions rising across leaders, so that a viewer's `after`
    /// stays good when another one takes over.
    fn add(&mut self, note: CompileNote, now: u64) {
        self.last = (self.last + 1).max(now << 10);
        self.held.push_back((self.last, note));
        if self.held.len() > MAX_NOTES {
            self.held.pop_front();
        }
    }

    fn after(&self, after: u64) -> (Vec<CompileNote>, u64) {
        let new = self.held.iter().filter(|(at, _)| *at > after);
        let new: Vec<_> = new.take(NOTES_PER_ANSWER).collect();
        let next = new.last().map_or(after, |(at, _)| *at);
        (new.into_iter().map(|(_, n)| n.clone()).collect(), next)
    }
}

const MAX_NOTES: usize = 5_000;
const NOTES_PER_ANSWER: usize = 1_000;

struct Core {
    session: Option<Session>,
    events: Events,
    notes: Notes,
    /// What the root last told this cell.
    welcome: Welcome,
}

type Proposal = (Vec<Report>, Option<oneshot::Sender<Result<(), Response>>>);

struct Node {
    config: Config,
    raft: Raft,
    log: LogStore,
    state: Arc<RwLock<State>>,
    core: Mutex<Core>,
    /// Wakes the leader's loop.
    wake: Notify,
    /// Changes when events do.
    changed: watch::Sender<u64>,
    /// When each other coordinator last answered.
    alive: Mutex<BTreeMap<u64, Instant>>,
    proposals: mpsc::UnboundedSender<Proposal>,
    reopenings: mpsc::UnboundedSender<Vec<Lost>>,
    /// Commands nobody waits for.
    commands: mpsc::UnboundedSender<Command>,
    /// The root, in a cell.
    root: Option<Cluster>,
    /// The connections to cells, by name, with the addresses they were made
    /// for.
    links: Mutex<HashMap<String, (Vec<String>, Arc<Cluster>)>>,
    started: Instant,
    boot: u64,
    stopped: AtomicBool,
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

impl Node {
    fn now(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    fn state(&self) -> RwLockReadGuard<'_, State> {
        self.state.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// The term this node leads in and can answer for, or where to go.
    fn leading(&self) -> Result<u64, Option<String>> {
        let metrics = self.raft.metrics();
        let m = metrics.borrow();
        if self.stopped.load(Ordering::Relaxed) {
            return Err(None);
        }
        if m.state != ServerState::Leader {
            let leader = m.current_leader.filter(|&id| id != m.id);
            return Err(leader.and_then(|id| self.config.peers.get(&id).cloned()));
        }
        let quorum = self.config.peers.len() == 1
            || m.millis_since_quorum_ack
                .is_some_and(|ms| ms <= 2 * self.config.election_max_ms);
        // Until this term's first entry is applied, the state may be behind.
        let current = m
            .last_applied
            .is_some_and(|id| id.leader_id.term == m.current_term);
        if quorum && current {
            Ok(m.current_term)
        } else {
            Err(None)
        }
    }

    /// The core with its session matching what Raft says, or where to go.
    fn session(&self) -> Result<MutexGuard<'_, Core>, Response> {
        let mut core = lock(&self.core);
        match self.leading() {
            Ok(term) => {
                if core
                    .session
                    .as_ref()
                    .is_none_or(|s| s.scheduler.term() != term)
                {
                    tracing::info!(term, "leading");
                    let scheduler = Scheduler::new(term, self.now(), self.config.sched.clone());
                    core.session = Some(Session {
                        scheduler,
                        bells: HashMap::new(),
                        view: RootView::new(self.now(), self.config.down_after_ms),
                        lent: HashMap::new(),
                        seen: HashMap::new(),
                    });
                }
                Ok(core)
            }
            Err(hint) => {
                if let Some(session) = core.session.take() {
                    tracing::info!("no longer leading");
                    session.bells.values().for_each(|b| b.notify_one());
                    self.changed.send_modify(|v| *v += 1);
                }
                Err(Response::NotLeader(hint))
            }
        }
    }

    async fn propose(&self, command: Command) -> Result<Applied, Response> {
        match timeout(PROPOSE_TIMEOUT, self.raft.client_write(command)).await {
            Ok(Ok(written)) => {
                self.wake.notify_one();
                Ok(written.data)
            }
            Ok(Err(RaftError::APIError(ClientWriteError::ForwardToLeader(to)))) => {
                Err(Response::NotLeader(to.leader_node.map(|n| n.addr)))
            }
            Ok(Err(error)) => Err(Response::Error(error.to_string())),
            Err(_) => Err(Response::NotLeader(None)),
        }
    }

    /// Agree on the results that come in, many to an entry.
    async fn proposer(self: Arc<Self>, mut proposals: mpsc::UnboundedReceiver<Proposal>) {
        while let Some((mut reports, reply)) = proposals.recv().await {
            let mut replies = vec![reply];
            while reports.len() < REPORTS_PER_ENTRY {
                let Ok((more, reply)) = proposals.try_recv() else {
                    break;
                };
                reports.extend(more);
                replies.push(reply);
            }
            let outcome = self.propose(Command::Finish(reports.clone())).await;
            if outcome.is_err() {
                if let Some(session) = lock(&self.core).session.as_mut() {
                    session.scheduler.reopen(&reports);
                }
            }
            let outcome = outcome.map(|_| ());
            for reply in replies.into_iter().flatten() {
                let _ = reply.send(outcome.clone());
            }
        }
    }

    /// Agree that jobs whose outputs are lost run again.
    async fn reopener(self: Arc<Self>, mut reopenings: mpsc::UnboundedReceiver<Vec<Lost>>) {
        while let Some(lost) = reopenings.recv().await {
            tracing::info!(outputs = lost.len(), "making lost outputs again");
            if self.propose(Command::Reopen(lost.clone())).await.is_err() {
                if let Some(session) = lock(&self.core).session.as_mut() {
                    session.scheduler.keep(&lost);
                }
            }
        }
    }

    /// Agree on the commands nobody waits for.
    async fn commander(self: Arc<Self>, mut commands: mpsc::UnboundedReceiver<Command>) {
        while let Some(command) = commands.recv().await {
            // What was not agreed on is found to be needed again.
            let _ = self.propose(command).await;
        }
    }

    /// One pass of the leader's work.
    fn pass(&self) {
        let Ok(mut core) = self.session() else {
            self.forget_old_events();
            return;
        };
        let state = self.state();
        let now = self.now();
        let Core {
            session, events, ..
        } = &mut *core;
        let Some(session) = session else { return };
        if self.config.place == Place::Root {
            for command in session.view.silent(now, &state) {
                let _ = self.commands.send(command);
            }
        }
        let (tick, changed) = events.record(&mut session.scheduler, &state, now, now_ns());
        if !tick.finish.is_empty() {
            let _ = self.proposals.send((tick.finish, None));
        }
        if !tick.reopen.is_empty() {
            let _ = self.reopenings.send(tick.reopen);
        }
        for name in &tick.wake {
            session.ring(name);
        }
        if changed {
            self.changed.send_modify(|v| *v += 1);
        }
    }

    fn forget_old_events(&self) {
        let state = self.state();
        let now = self.now();
        // A build's events may arrive before this node applies its submission.
        lock(&self.core).events.logs.retain(|id, log| {
            state.builds.contains_key(id) || now.saturating_sub(log.touched) < 30_000
        });
    }

    async fn lead(self: Arc<Self>) {
        loop {
            self.pass();
            if self.log.bytes() > MAX_LOG_BYTES {
                self.shrink_log().await;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
            let _ = timeout(Duration::from_millis(80), self.wake.notified()).await;
        }
    }

    /// Bring a log that takes too much disk under a snapshot and purge it.
    async fn shrink_log(&self) {
        let (applied, snapshot) = {
            let metrics = self.raft.metrics();
            let m = metrics.borrow();
            (m.last_applied, m.snapshot)
        };
        let done = match snapshot.filter(|_| snapshot >= applied) {
            Some(id) => self.raft.trigger().purge_log(id.index).await,
            None => self.raft.trigger().snapshot().await,
        };
        if let Err(error) = done {
            tracing::error!(%error, "could not shrink the log");
        }
    }

    /// Copy the events to one follower while this node leads. An empty batch
    /// also shows that the follower is there.
    async fn copy_to(self: Arc<Self>, id: u64, addr: String) {
        let Some(key) = self.config.keys.cluster.clone() else {
            return;
        };
        let mut peer = Peer::new(id, addr, key);
        let mut cursors = Cursors::new();
        let mut boot = None;
        let mut led = 0;
        loop {
            tokio::time::sleep(COPY_INTERVAL).await;
            let Ok(term) = self.leading() else {
                continue;
            };
            if term != led {
                led = term;
                cursors.clear();
            }
            let (builds, next) = lock(&self.core).events.batch(&cursors);
            let more = !builds.is_empty();
            let bytes = encode(&PeerRequest::Events { term, boot, builds });
            let Ok(Ok(PeerReply::Events {
                boot: theirs,
                taken,
            })) = timeout(Duration::from_secs(2), peer.send(bytes)).await
            else {
                continue;
            };
            lock(&self.alive).insert(id, Instant::now());
            if boot.replace(theirs).is_some_and(|old| old != theirs) {
                cursors.clear();
            } else if taken && more {
                cursors = next;
            }
        }
    }

    async fn peer_request(&self, bytes: &[u8]) -> Response {
        let request = match decode::<PeerRequest>(bytes) {
            Ok(request) => request,
            Err(error) => return Response::Error(error.to_string()),
        };
        let reply = match request {
            PeerRequest::Append(rpc) => PeerReply::Append(self.raft.append_entries(rpc).await),
            PeerRequest::Vote(rpc) => PeerReply::Vote(self.raft.vote(rpc).await),
            PeerRequest::Snapshot(rpc) => {
                PeerReply::Snapshot(self.raft.install_snapshot(rpc).await)
            }
            PeerRequest::Cell(request) => {
                // A refusal goes as it is, so that the sender can follow it.
                match self.cell_request(request).await {
                    Ok(reply) => PeerReply::Cell(reply),
                    Err(refusal) => return refusal,
                }
            }
            PeerRequest::Events { term, boot, builds } => {
                let (current, leader) = {
                    let metrics = self.raft.metrics();
                    let m = metrics.borrow();
                    (m.current_term, m.state == ServerState::Leader)
                };
                // A batch that follows on what an earlier run of this node
                // held would leave a hole.
                let follows = boot.is_none_or(|boot| boot == self.boot);
                let taken = term >= current && !leader && follows;
                if taken {
                    let now = self.now();
                    let state = self.state();
                    lock(&self.core).events.mirror(builds, &state, now);
                }
                PeerReply::Events {
                    boot: self.boot,
                    taken,
                }
            }
        };
        Response::Peer(encode(&reply))
    }

    fn check(&self, needs: &[Need]) -> Result<(CheckAnswer, bool), Response> {
        let core = self.session()?;
        let Some(session) = &core.session else {
            return Err(Response::NotLeader(None));
        };
        let state = self.state();
        Ok((
            session.scheduler.check(&state, needs),
            session.scheduler.in_grace(self.now()),
        ))
    }

    async fn submit(&self, submission: Submission) -> Result<Response, Response> {
        let jobs = submission.graph.jobs();
        let n = jobs.len();
        let well_formed = n <= MAX_BUILD_JOBS
            && submission.inputs.len() == n
            && (submission.requirements.is_empty() || submission.requirements.len() == n)
            && jobs
                .iter()
                .enumerate()
                .all(|(i, j)| j.needs.iter().all(|need| (need.0 as usize) < i));
        if !well_formed {
            return Err(Response::Error("malformed or too large submission".into()));
        }
        if encoded_size(&submission) > MAX_SUBMISSION_BYTES {
            return Err(Response::Error("the submission is too large".into()));
        }
        let mut needs: Vec<Need> = Vec::new();
        for (i, job) in jobs.iter().enumerate() {
            let need = Need::of(job, submission.requirements.get(i));
            // Builds repeat the same few needs.
            if !needs.contains(&need) {
                if needs.len() >= 1_000 {
                    return Err(Response::Error("too many kinds of job".into()));
                }
                needs.push(need);
            }
        }
        if let Some(answer) = self.place(submission.build, &needs, n as u64).await? {
            return Ok(answer);
        }
        loop {
            drop(self.session()?);
            let known = self.state().builds.get(&submission.build).map(|b| b.set);
            if let Some(set) = known {
                return Ok(Response::Accepted { set });
            }
            let (answer, grace) = self.check(&needs)?;
            if matches!(answer.verdict, Verdict::WillNot(_)) {
                // Agents may not have found this leader yet.
                if grace {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                }
                self.release(submission.build).await;
                return Ok(Response::Refused(answer));
            }
            let command = Command::Submit {
                submission: Box::new(submission.clone()),
                set: answer.set,
            };
            match self.propose(command).await? {
                Applied::Accepted { set } => return Ok(Response::Accepted { set }),
                Applied::Stale => {}
                Applied::Error(error) => return Err(Response::Error(error)),
                _ => return Err(Response::Error("unexpected result".into())),
            }
        }
    }

    async fn check_build(
        &self,
        builders: Vec<BuilderRef>,
        requirements: Vec<nebula_proto::wire::Requirements>,
    ) -> Result<Response, Response> {
        let paired = builders.len() == requirements.len();
        let mut needs: Vec<Need> = builders
            .into_iter()
            .enumerate()
            .map(|(i, builder)| Need {
                builder: Some(builder),
                lane: None,
                requirements: paired
                    .then(|| requirements.get(i).cloned())
                    .flatten()
                    .unwrap_or_default(),
            })
            .collect();
        if !paired {
            needs.extend(requirements.into_iter().map(|requirements| Need {
                builder: None,
                lane: None,
                requirements,
            }));
        }
        needs.truncate(1_000);
        // Agents may not have found a new leader yet: do not say no meanwhile.
        while let Ok((answer, true)) = self.check(&needs) {
            if !matches!(answer.verdict, Verdict::WillNot(_)) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        self.check_anywhere(needs).await
    }

    async fn events(&self, build: BuildId, after: u64) -> Result<Response, Response> {
        let mut changed = self.changed.subscribe();
        let until = Instant::now() + Duration::from_millis(HOLD_MS);
        loop {
            changed.borrow_and_update();
            let answer = {
                let core = self.session()?;
                let state = self.state();
                let Some(known) = state.builds.get(&build) else {
                    return Err(Response::Error("unknown build".into()));
                };
                let log = core.events.logs.get(&build);
                let (events, more) =
                    log.map_or((Vec::new(), false), |l| l.after(after, EVENTS_PER_ANSWER));
                let told = log.map_or(0, |l| l.finished_count) as usize;
                let finished = known.finished.is_some() && told >= known.jobs.len() && !more;
                (events, finished)
            };
            let (events, finished) = answer;
            if !events.is_empty()
                || finished
                || timeout(until - Instant::now().min(until), changed.changed())
                    .await
                    .is_err()
            {
                return Ok(Response::Events { events, finished });
            }
        }
    }

    fn status(&self, id: BuildId) -> Result<Response, Response> {
        let core = self.session()?;
        let state = self.state();
        let Some(build) = state.builds.get(&id) else {
            return Err(Response::Error("unknown build".into()));
        };
        let jobs = build
            .jobs
            .iter()
            .enumerate()
            .map(|(i, done)| match done {
                Some(done) => JobState::Done {
                    outcome: done.outcome.clone(),
                    output: done.output,
                },
                None => core
                    .session
                    .as_ref()
                    .and_then(|s| {
                        let job = JobId(i as u32);
                        let lent = || s.lent.get(&(id, job)).map(String::as_str);
                        s.scheduler.runner(id, job).or_else(lent)
                    })
                    .map_or(JobState::Waiting, |machine| JobState::Running {
                        machine: machine.to_string(),
                    }),
            })
            .collect();
        let machines = core
            .events
            .logs
            .get(&id)
            .map_or_else(Vec::new, |l| l.machines.clone());
        Ok(Response::Status(Box::new(BuildStatus {
            build: id,
            set: build.set,
            jobs,
            titles: build.titles(),
            machines,
        })))
    }

    fn cluster(&self) -> Result<Response, Response> {
        let core = self.session()?;
        let Some(session) = &core.session else {
            return Err(Response::NotLeader(None));
        };
        let state = self.state();
        let alive = lock(&self.alive);
        let coordinators = self
            .config
            .peers
            .iter()
            .map(|(&id, addr)| CoordinatorStatus {
                id,
                addr: addr.clone(),
                alive: id == self.config.id
                    || alive
                        .get(&id)
                        .is_some_and(|at| at.elapsed() < Duration::from_secs(2)),
            })
            .collect();
        let mut builds: Vec<_> = state.builds.iter().collect();
        builds.sort_by_key(|(_, b)| (b.finished.is_some(), std::cmp::Reverse(b.order)));
        let cells = if self.config.place == Place::Root {
            session.view.cells(&state)
        } else {
            core.welcome.cells.clone()
        };
        let mut waiting_jobs: u64 = state
            .open_builds()
            .map(|(&id, b)| {
                (0..b.jobs.len())
                    .filter(|&j| {
                        b.jobs[j].is_none()
                            && session.scheduler.runner(id, JobId(j as u32)).is_none()
                    })
                    .count() as u64
            })
            .sum();
        if self.config.place == Place::Root {
            waiting_jobs = cells.iter().filter(|c| c.alive).map(|c| c.waiting).sum();
        }
        let builds = builds
            .into_iter()
            .take(LISTED_BUILDS)
            .map(|(&build, b)| BuildSummary {
                build,
                label: b.label.clone(),
                set: b.set,
                jobs: b.jobs.len() as u32,
                done: b.done,
                failed: b.failed,
            })
            .collect();
        Ok(Response::Cluster(Box::new(ClusterStatus {
            cell: self.config.cell.clone(),
            term: session.scheduler.term(),
            leader: self.config.peers.get(&self.config.id).cloned(),
            coordinators,
            agents: session.scheduler.agent_status(),
            set: state.current,
            settings: state.settings.clone(),
            builds,
            waiting_jobs,
            cells,
        })))
    }

    fn register(&self, info: AgentInfo) -> Result<Response, Response> {
        if self.config.place == Place::Root {
            return Err(Response::Error("agents join a cell, not the root".into()));
        }
        let mut core = self.session()?;
        let now = self.now();
        let state = self.state();
        let Some(session) = core.session.as_mut() else {
            return Err(Response::NotLeader(None));
        };
        tracing::info!(agent = %info.name, "registered");
        session.scheduler.register(now, info, &state);
        self.wake.notify_one();
        Ok(Response::Ok)
    }

    /// Take in a heartbeat's report: the agent's bell, and whether there is
    /// something to answer with at once.
    fn heard(&self, beat: &Heartbeat) -> Result<(Arc<Notify>, bool), Response> {
        let mut core = self.session()?;
        let now = self.now();
        let state = self.state();
        let Core {
            session, events, ..
        } = &mut *core;
        let Some(session) = session else {
            return Err(Response::NotLeader(None));
        };
        if !session.scheduler.heartbeat(now, beat, &state) {
            return Err(Response::Unknown);
        }
        let term = session.scheduler.term();
        let mut changed = false;
        for event in &beat.events {
            if !session
                .scheduler
                .speaks_for(&beat.name, event.build, event.job)
                || !state.builds.contains_key(&event.build)
            {
                continue;
            }
            let log = events.log(event.build, now);
            let wanted = match event.kind {
                EventKind::Log(_) => true,
                EventKind::Step(_) => !log.has_finished(event.job.0 as usize),
                _ => false,
            };
            if wanted {
                log.append(term, event.at_ns, event.job, event.kind.clone());
                changed = true;
            }
        }
        events.trim();
        if changed {
            self.changed.send_modify(|v| *v += 1);
        }
        if !beat.added_blobs.is_empty() {
            self.wake.notify_one();
        }
        let news = session.scheduler.has_news(&beat.name, now, &state);
        Ok((session.bell(&beat.name), news))
    }

    async fn heartbeat(&self, beat: Heartbeat) -> Result<Response, Response> {
        let (bell, news) = self.heard(&beat)?;
        let until = Instant::now() + Duration::from_millis(HOLD_MS);
        let mut news = news;
        while !news && Instant::now() < until {
            if timeout(until - Instant::now().min(until), bell.notified())
                .await
                .is_err()
            {
                break;
            }
            let core = self.session()?;
            let state = self.state();
            news = core
                .session
                .as_ref()
                .is_none_or(|s| s.scheduler.has_news(&beat.name, self.now(), &state));
        }
        let mut core = self.session()?;
        let now = self.now();
        let state = self.state();
        let Some(session) = core.session.as_mut() else {
            return Err(Response::NotLeader(None));
        };
        let orders = session.scheduler.orders(&beat.name, now, &state);
        Ok(Response::Orders(Box::new(orders)))
    }

    async fn finished(&self, result: JobResult) -> Result<Response, Response> {
        let report = {
            let mut core = self.session()?;
            let key = (result.running.build, result.running.job);
            let open = self
                .state()
                .builds
                .get(&key.0)
                .is_some_and(|b| matches!(b.jobs.get(key.1 .0 as usize), Some(None)));
            let Some(session) = core.session.as_mut() else {
                return Err(Response::NotLeader(None));
            };
            if !open {
                return Ok(Response::Ok);
            }
            session.scheduler.result(self.now(), &result, &self.state())
        };
        let Some(report) = report else {
            return Ok(Response::Ok);
        };
        let (reply, agreed) = oneshot::channel();
        let _ = self.proposals.send((vec![report], Some(reply)));
        agreed.await.map_err(|_| Response::NotLeader(None))??;
        Ok(Response::Ok)
    }

    async fn change(&self, command: Command) -> Result<Response, Response> {
        drop(self.session()?);
        // The root's set and settings are those of every cell.
        let cancel = matches!(command, Command::Cancel(_));
        if !cancel && matches!(self.config.place, Place::Cell(_)) {
            return Err(self.to_root());
        }
        let settings = matches!(command, Command::SetSettings(_));
        match self.propose(command).await? {
            Applied::Changed { set } => {
                self.cells_follow(set).await;
                Ok(Response::Changed { set })
            }
            Applied::Done if settings => {
                let set = self.state().current;
                self.cells_follow(set).await;
                Ok(Response::Ok)
            }
            Applied::Done if cancel => Ok(Response::Ok),
            Applied::Error(error) => Err(Response::Error(error)),
            _ => Err(Response::Error("unexpected result".into())),
        }
    }

    async fn answer(&self, request: Request) -> Result<Response, Response> {
        match request {
            Request::Peer(bytes) => Ok(self.peer_request(&bytes).await),
            Request::Submit(submission) => self.submit(submission).await,
            Request::Cancel(build) => {
                self.route(build, false).await?;
                self.change(Command::Cancel(build)).await
            }
            Request::Events { build, after } => {
                self.route(build, true).await?;
                self.events(build, after).await
            }
            Request::Status(build) => {
                self.route(build, true).await?;
                self.status(build)
            }
            Request::Plugins => {
                drop(self.session()?);
                let state = self.state();
                Ok(Response::Plugins(Box::new(state.set_info(state.current))))
            }
            Request::CheckBuild {
                builders,
                requirements,
            } => self.check_build(builders, requirements).await,
            Request::Locate(blobs) => Ok(Response::Located(self.locate(blobs).await?)),
            Request::Cluster => self.cluster(),
            Request::History { after } => {
                drop(self.session()?);
                let (runs, next) = lock(&self.core).events.history.after(after);
                Ok(Response::History { runs, next })
            }
            Request::Note(mut note) => {
                drop(self.session()?);
                // One note never takes much memory.
                let mut end = note.why.len().min(2_000);
                while !note.why.is_char_boundary(end) {
                    end -= 1;
                }
                note.why.truncate(end);
                let now = self.now();
                lock(&self.core).notes.add(*note, now);
                Ok(Response::Ok)
            }
            Request::Notes { after } => {
                drop(self.session()?);
                let (notes, next) = lock(&self.core).notes.after(after);
                Ok(Response::Notes { notes, next })
            }
            Request::ChangePlugins(change) => {
                let large = matches!(&change, PluginChange::Put(entry)
                    if encoded_size(entry) > MAX_SUBMISSION_BYTES);
                if large {
                    return Err(Response::Error("the plugin entry is too large".into()));
                }
                self.change(Command::ChangePlugins(Box::new(change))).await
            }
            Request::SetSettings(settings) => self.change(Command::SetSettings(settings)).await,
            Request::Register(info) => self.register(*info),
            Request::Heartbeat(beat) => self.heartbeat(*beat).await,
            Request::Finished(result) => self.finished(*result).await,
            Request::HasBlobs(_) | Request::PutBlob { .. } | Request::GetBlob { .. } => {
                Err(Response::Error("blobs are held by agents".into()))
            }
        }
    }
}

impl Handler for Node {
    async fn handle(&self, _role: Role, request: Request) -> Response {
        self.answer(request).await.unwrap_or_else(|refusal| refusal)
    }
}

/// A running coordinator.
pub struct Coordinator {
    node: Arc<Node>,
    tasks: JoinSet<()>,
}

impl Coordinator {
    /// Start serving `listener`. On a new data directory, the node with the
    /// lowest id forms the group.
    pub async fn start(config: Config, listener: TcpListener) -> Result<Self, StartError> {
        if !config.peers.contains_key(&config.id) {
            return Err(StartError::Config(
                "this node is not among the peers".into(),
            ));
        }
        let Some(key) = config.keys.cluster.clone() else {
            return Err(StartError::Config("the cluster key is missing".into()));
        };
        let root = match &config.place {
            Place::Cell(root) if root.is_empty() || config.cell.is_none() => {
                return Err(StartError::Config(
                    "a cell needs a name and the root's addresses".into(),
                ));
            }
            Place::Cell(root) => Some(Cluster::new(root.clone(), Role::Peer, key.clone())),
            Place::Alone | Place::Root => None,
        };
        let raft_config = openraft::Config {
            cluster_name: "nebula".into(),
            heartbeat_interval: config.heartbeat_ms,
            election_timeout_min: config.election_min_ms,
            election_timeout_max: config.election_max_ms,
            install_snapshot_timeout: 5_000,
            snapshot_max_chunk_size: 1 << 20,
            max_payload_entries: 64,
            snapshot_policy: openraft::SnapshotPolicy::LogsSinceLast(config.snapshot_every),
            max_in_snapshot_log_to_keep: config.snapshot_every / 4,
            replication_lag_threshold: config.snapshot_every.saturating_mul(2),
            ..openraft::Config::default()
        }
        .validate()
        .map_err(|e| StartError::Config(e.to_string()))?;
        let state = Arc::new(RwLock::new(State::default()));
        let dir = config.data_dir.join("raft");
        let (machine, log) = {
            let state = state.clone();
            blocking(move || {
                crate::store::prepare(&dir)?;
                Ok((StateMachine::open(&dir, state)?, LogStore::open(&dir)?))
            })
            .await?
        };
        let raft = Raft::new(
            config.id,
            Arc::new(raft_config),
            Network { key },
            log.clone(),
            machine,
        )
        .await
        .map_err(|e| StartError::Raft(e.to_string()))?;
        let lowest = config.peers.keys().next() == Some(&config.id);
        let fresh = !raft
            .is_initialized()
            .await
            .map_err(|e| StartError::Raft(e.to_string()))?;
        if lowest && fresh {
            let members: BTreeMap<u64, openraft::BasicNode> = config
                .peers
                .iter()
                .map(|(&id, addr)| (id, openraft::BasicNode::new(addr)))
                .collect();
            raft.initialize(members)
                .await
                .map_err(|e| StartError::Raft(e.to_string()))?;
        }
        tracing::info!(id = config.id, protocol = PROTOCOL, "coordinator started");
        let (proposals, proposed) = mpsc::unbounded_channel();
        let (reopenings, reopened) = mpsc::unbounded_channel();
        let (commands, commanded) = mpsc::unbounded_channel();
        let keys = config.keys.clone();
        let node = Arc::new(Node {
            config,
            raft,
            log,
            state,
            core: Mutex::new(Core {
                session: None,
                events: Events::default(),
                notes: Notes::default(),
                welcome: Welcome::default(),
            }),
            wake: Notify::new(),
            changed: watch::Sender::new(0),
            alive: Mutex::default(),
            proposals,
            reopenings,
            commands,
            root,
            links: Mutex::default(),
            started: Instant::now(),
            boot: BuildId::new().0.as_u64_pair().0,
            stopped: AtomicBool::new(false),
        });
        let mut tasks = JoinSet::new();
        tasks.spawn(nebula_net::serve(listener, keys, node.clone()));
        tasks.spawn(node.clone().lead());
        tasks.spawn(node.clone().proposer(proposed));
        tasks.spawn(node.clone().reopener(reopened));
        tasks.spawn(node.clone().commander(commanded));
        if node.root.is_some() {
            tasks.spawn(node.clone().report());
            tasks.spawn(node.clone().borrow());
        }
        for (&id, addr) in &node.config.peers {
            if id != node.config.id {
                tasks.spawn(node.clone().copy_to(id, addr.clone()));
            }
        }
        Ok(Self { node, tasks })
    }

    /// Whether this node leads and answers requests.
    pub fn is_leader(&self) -> bool {
        self.node.leading().is_ok()
    }

    /// The index of the last log entry a snapshot covers, if one was taken.
    pub fn snapshot_index(&self) -> Option<u64> {
        self.node
            .raft
            .metrics()
            .borrow()
            .snapshot
            .map(|id| id.index)
    }

    /// Resolves if Raft stops by itself, as it does when the disk fails.
    pub async fn failed(&self) {
        let mut metrics = self.node.raft.metrics();
        while metrics.borrow_and_update().running_state.is_ok() {
            if metrics.changed().await.is_err() {
                break;
            }
        }
    }

    /// Stop as if the process ended: connections drop and nothing more is sent.
    pub async fn shutdown(mut self) {
        self.node.stopped.store(true, Ordering::Relaxed);
        self.tasks.shutdown().await;
        let _ = self.node.raft.shutdown().await;
    }
}
