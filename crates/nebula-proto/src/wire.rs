//! What is said between the parts of a cluster.
//!
//! Every exchange is one [`Request`] and one [`Response`] on an encrypted
//! connection. Clients, agents and administrators send to any coordinator; one
//! that is not the leader answers [`Response::NotLeader`] and the sender goes
//! there. Agents dial out: work reaches them in the answers to their
//! heartbeats, which the leader may hold open until there is something to say
//! (at most [`HOLD_MS`]). An agent also listens, only for blob requests.
//!
//! Which key a connection was made with says what it may send (see [`Role`]).
//!
//! A large cluster is divided into cells, each a group of coordinators with its
//! own agents, and a root group that records which cell owns which build. All
//! of them share the keys. A coordinator that does not own the build a request
//! is about answers [`Response::NotLeader`] with the address of the one that
//! does, so a sender needs no other way to find it. What the groups say to each
//! other travels in [`Request::Peer`].

use serde::{Deserialize, Serialize};

use crate::{
    BlobId, BuildId, BuilderRef, Event, EventKind, Graph, JobId, LaneKind, Mismatch, Outcome,
    PluginEntry, SetInfo, Settings,
};

/// Changes whenever a message does. Both ends must match.
pub const PROTOCOL: u32 = 6;
/// The longest a leader holds a heartbeat or event request before answering.
pub const HOLD_MS: u64 = 500;
/// The most blob bytes one message carries.
pub const BLOB_CHUNK: usize = 1 << 20;
/// Starts the [`Response::Error`] about a build whose cell is down. Sending the
/// same build again places it on another cell.
pub const UNAVAILABLE: &str = "unavailable: ";

/// Who a connection is, decided by the key it was made with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Role {
    /// Submits and follows builds (the submit key).
    Client,
    /// Also changes the plugin set and settings (the administrator key).
    Admin,
    /// Runs jobs (the cluster key).
    Agent,
    /// Another coordinator (the cluster key).
    Peer,
}

/// What a job needs of the machine that runs it. Empty means anything.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Requirements {
    /// "linux", "windows", "macos".
    pub os: Option<String>,
    /// "x86_64", "aarch64".
    pub arch: Option<String>,
    /// A toolchain the agent has ("rustc 1.99.1").
    pub toolchain: Option<String>,
    pub memory_bytes: u64,
    pub video_memory_bytes: u64,
    /// The name of the graphics card a GPU job runs on ([`Gpu::name`]), for
    /// jobs whose outputs must come from one kind of card.
    pub gpu: Option<String>,
}

/// How a build is to be run. The default leaves it all to the cluster.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Policy {
    /// Only these machines run it; empty means any.
    pub only: Vec<String>,
    /// These machines never run it.
    pub never: Vec<String>,
    /// Builds with a higher number are placed first; 0 is usual.
    pub priority: i32,
    /// Run every job, also one whose result the cluster has kept.
    pub fresh: bool,
}

impl Policy {
    /// Whether `machine` may run the build's jobs.
    pub fn allows(&self, machine: &str) -> bool {
        (self.only.is_empty() || self.only.iter().any(|m| m == machine))
            && !self.never.iter().any(|m| m == machine)
    }
}

/// One compile of a cargo build that ran on no agent, or failed on one, for
/// viewers of the cluster. The leader keeps the latest in memory only.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompileNote {
    /// The machine cargo runs on.
    pub host: String,
    pub package: String,
    pub version: String,
    pub name: String,
    /// "pc" or "cluster".
    pub place: String,
    /// A short word for why ("small", "no-cluster", "compile-error"), and the
    /// whole reason.
    pub code: String,
    pub why: String,
    /// The exit code cargo got in the end.
    pub exit: Option<i32>,
    /// Milliseconds since the Unix epoch on `host`.
    pub start_ms: u64,
    pub end_ms: u64,
}

/// A build as a client sends it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Submission {
    pub build: BuildId,
    pub label: String,
    /// Every job's `version` is set: work that cannot leave the process is not
    /// submitted.
    pub graph: Graph,
    /// Each job's input, by [`JobId`]. Uploaded before the build is sent.
    pub inputs: Vec<BlobId>,
    /// Each job's requirements, by [`JobId`]; may be empty.
    pub requirements: Vec<Requirements>,
    pub policy: Policy,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Verdict {
    WillRun,
    /// It runs, but some jobs have very few agents that can take them.
    Slowly(Vec<String>),
    /// Names what is missing.
    WillNot(Vec<String>),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckAnswer {
    pub set: u64,
    pub verdict: Verdict,
    pub mismatches: Vec<Mismatch>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JobState {
    Waiting,
    Running {
        machine: String,
    },
    Done {
        outcome: Outcome,
        output: Option<BlobId>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildStatus {
    pub build: BuildId,
    /// The plugin set it was accepted under.
    pub set: u64,
    pub jobs: Vec<JobState>,
    /// The title of each of `jobs`, cut short if it is very long.
    pub titles: Vec<String>,
    /// The names of the machines that events number, by `MachineId`.
    pub machines: Vec<String>,
}

impl BuildStatus {
    pub fn finished(&self) -> bool {
        self.jobs
            .iter()
            .all(|job| matches!(job, JobState::Done { .. }))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gpu {
    pub name: String,
    pub video_memory_bytes: u64,
}

/// A job an agent holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Running {
    pub build: BuildId,
    pub job: JobId,
    /// The term of the leader that gave it out.
    pub term: u64,
    pub lane: LaneKind,
    pub index: u32,
}

/// A plugin of a set an agent synced without: it runs none of its builders.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefusedPlugin {
    pub set: u64,
    pub id: String,
    pub version: String,
    pub reason: String,
    /// It could not be fetched and is being tried again, so jobs that need it
    /// wait rather than fail.
    pub retrying: bool,
}

/// What an agent says when it connects, and again to a new leader.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentInfo {
    /// Unique in the cluster.
    pub name: String,
    /// Where others fetch blobs from it ("10.0.0.5:7450").
    pub blob_addr: String,
    pub os: String,
    pub arch: String,
    pub cpu_lanes: u32,
    pub gpus: Vec<Gpu>,
    pub memory_bytes: u64,
    pub toolchains: Vec<String>,
    pub host_version: Option<String>,
    /// The plugin set it is ready for; 0 for none.
    pub ready_set: u64,
    /// The plugins it refused, in the sets it holds.
    pub refused: Vec<RefusedPlugin>,
    /// The builders it can run without any plugin.
    pub builtin: Vec<BuilderRef>,
    pub running: Vec<Running>,
    pub blobs: Vec<BlobId>,
}

/// Progress of a running job, as its agent saw it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentEvent {
    pub build: BuildId,
    pub job: JobId,
    pub at_ns: u64,
    /// `Step` or `Log`; the leader writes `Started` and `Finished`.
    pub kind: EventKind,
}

/// One graphics card of a machine as it is now. A figure the machine does not
/// tell is `None`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuLoad {
    pub name: String,
    pub busy_percent: Option<u8>,
    pub memory_used_bytes: Option<u64>,
    pub memory_total_bytes: Option<u64>,
}

/// How busy a machine is, measured by its agent about once a second. It is the
/// whole machine's load, not only the agent's jobs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachineLoad {
    /// Each logical processor, 0 to 100.
    pub core_percent: Vec<u8>,
    /// The disk that holds the agent's data folder.
    pub disk_total_bytes: u64,
    pub disk_free_bytes: u64,
    /// Bytes per second over every disk.
    pub disk_read_rate: u64,
    pub disk_write_rate: u64,
    /// Bytes per second over every network interface but the loopback.
    pub net_receive_rate: u64,
    pub net_send_rate: u64,
    /// The cards the machine has, whether or not the agent gives them lanes.
    pub gpus: Vec<GpuLoad>,
}

/// One job on one lane, from its start to its end.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaneRun {
    pub machine: String,
    pub lane: LaneKind,
    pub index: u32,
    pub build: BuildId,
    pub job: JobId,
    /// The build's label and the job's title.
    pub label: String,
    pub title: String,
    /// Nanoseconds since the Unix epoch on the leader's clock.
    pub start_ns: u64,
    /// When it had its inputs and began the work; the time before is spent
    /// fetching. `None` until then.
    pub run_ns: Option<u64>,
    /// `None` while it runs.
    pub end_ns: Option<u64>,
    /// `None` while it runs.
    pub succeeded: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Heartbeat {
    pub name: String,
    pub free_memory_bytes: u64,
    /// Somebody is using the machine, so it takes no new work.
    pub paused: bool,
    pub ready_set: u64,
    /// Why it is not ready for the current set, if it refused or failed.
    pub sync_error: Option<String>,
    pub running: Vec<Running>,
    pub added_blobs: Vec<BlobId>,
    pub dropped_blobs: Vec<BlobId>,
    pub events: Vec<AgentEvent>,
    /// Plugin sets it keeps for builds that may still run.
    pub held_sets: Vec<u64>,
    /// The plugins it refused, in the sets it holds.
    pub refused: Vec<RefusedPlugin>,
    pub load: MachineLoad,
}

/// A job given to an agent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lease {
    pub running: Running,
    /// The plugin set its build was accepted under.
    pub set: u64,
    pub builder: BuilderRef,
    pub input: BlobId,
    /// The outputs of the jobs it needs, in their order.
    pub needed: Vec<BlobId>,
    /// Who holds each blob named above, by address.
    pub sources: Vec<(BlobId, Vec<String>)>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Orders {
    pub term: u64,
    /// The plugin sets to sync: the current one if the agent is not ready for
    /// it, and older ones that leases still need.
    pub sync: Vec<SetInfo>,
    pub current_set: u64,
    pub start: Vec<Lease>,
    pub cancel: Vec<(BuildId, JobId)>,
    /// Blobs to copy from another agent, so enough machines hold them.
    pub copy: Vec<(BlobId, Vec<String>)>,
    /// Sets no build needs any more.
    pub forget_sets: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobResult {
    pub name: String,
    pub running: Running,
    pub outcome: Outcome,
    /// Present when it succeeded; the agent holds the blob.
    pub output: Option<BlobId>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentStatus {
    pub name: String,
    pub os: String,
    pub arch: String,
    pub cpu_lanes: u32,
    pub gpus: Vec<Gpu>,
    pub memory_bytes: u64,
    pub free_memory_bytes: u64,
    pub running: u32,
    pub ready_set: u64,
    pub sync_error: Option<String>,
    /// The plugins it refused, in the sets it holds.
    pub refused: Vec<RefusedPlugin>,
    pub paused: bool,
    pub alive: bool,
    pub load: MachineLoad,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoordinatorStatus {
    pub id: u64,
    pub addr: String,
    pub alive: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildSummary {
    pub build: BuildId,
    pub label: String,
    pub set: u64,
    pub jobs: u32,
    pub done: u32,
    pub failed: u32,
}

/// One cell of a large cluster, as its leader last told the root.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellStatus {
    pub name: String,
    /// The address of the coordinator that led it.
    pub leader: String,
    pub coordinators: Vec<String>,
    /// False once the root has declared it down.
    pub alive: bool,
    pub agents: u32,
    /// The jobs its agents can run at once.
    pub lanes: u32,
    pub running: u32,
    /// Jobs that could run now if there were a lane for them.
    pub waiting: u64,
    /// Unfinished builds it owns.
    pub builds: u32,
    /// The plugin set it is on.
    pub set: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterStatus {
    /// The cell this cluster is, if it is one of several.
    pub cell: Option<String>,
    pub term: u64,
    pub leader: Option<String>,
    pub coordinators: Vec<CoordinatorStatus>,
    pub agents: Vec<AgentStatus>,
    pub set: u64,
    pub settings: Settings,
    /// Newest first, unfinished before finished.
    pub builds: Vec<BuildSummary>,
    pub waiting_jobs: u64,
    /// Every cell, when there is a root; empty otherwise. The root itself
    /// lists no agents and no builds.
    pub cells: Vec<CellStatus>,
}

/// A change to the plugin set, which gets a new number.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PluginChange {
    /// Add a plugin, or replace the one with its id. Its files are already
    /// uploaded.
    Put(PluginEntry),
    Remove {
        id: String,
        /// The version is unsafe: cancel its jobs, forget its results and
        /// fail its builds.
        r#unsafe: Option<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Request {
    // Client (and admin).
    Submit(Submission),
    Cancel(BuildId),
    /// Events numbered after `after`; held until there are some.
    Events {
        build: BuildId,
        after: u64,
    },
    Status(BuildId),
    Plugins,
    CheckBuild {
        builders: Vec<BuilderRef>,
        requirements: Vec<Requirements>,
    },
    /// Where each blob is, or where to upload it if nowhere.
    Locate(Vec<BlobId>),
    Cluster,
    /// The lane runs that started or ended after revision `after`, which the
    /// last answer gave as `next`; 0 asks for all that are kept.
    History {
        after: u64,
    },

    // Admin only.
    ChangePlugins(PluginChange),
    SetSettings(Settings),

    // Agents only.
    Register(Box<AgentInfo>),
    Heartbeat(Box<Heartbeat>),
    Finished(Box<JobResult>),

    // Blobs, answered by agents.
    HasBlobs(Vec<BlobId>),
    /// A chunk of a blob being uploaded; the last one completes it if the
    /// bytes hash to `blob`.
    PutBlob {
        blob: BlobId,
        offset: u64,
        total: u64,
        data: Vec<u8>,
    },
    GetBlob {
        blob: BlobId,
        offset: u64,
    },

    // Coordinators only: consensus, the batched copy of events, and what the
    // cells and the root say to each other, encoded by the coordinator.
    Peer(Vec<u8>),

    // New variants go here, at the end, so that the others keep their numbers.
    /// A compile that `nebula-rustc` did not have done by an agent.
    Note(Box<CompileNote>),
    /// The notes after revision `after`, as with [`Request::History`].
    Notes {
        after: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Location {
    pub blob: BlobId,
    /// Agents holding it.
    pub holders: Vec<String>,
    /// Agents it belongs on; upload to these.
    pub belongs: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Response {
    Ok,
    /// Ask the coordinator at this address; `None` while there is no leader.
    NotLeader(Option<String>),
    /// The build is accepted (now or before), under this plugin set.
    Accepted {
        set: u64,
    },
    Refused(CheckAnswer),
    Events {
        events: Vec<Event>,
        /// No more will come.
        finished: bool,
    },
    Status(Box<BuildStatus>),
    Plugins(Box<SetInfo>),
    Checked(CheckAnswer),
    Located(Vec<Location>),
    Cluster(Box<ClusterStatus>),
    /// A run that ends is told again. With more than one answer's worth, ask
    /// again with `next`.
    History {
        runs: Vec<LaneRun>,
        next: u64,
    },
    /// Answers `ChangePlugins`: the new set's number.
    Changed {
        set: u64,
    },
    /// The leader does not know this agent: register again.
    Unknown,
    Orders(Box<Orders>),
    Has(Vec<bool>),
    Blob {
        total: u64,
        data: Vec<u8>,
    },
    Peer(Vec<u8>),
    Denied,
    Error(String),
    Notes {
        notes: Vec<CompileNote>,
        next: u64,
    },
}

impl Role {
    /// Whether this role may send `request`.
    pub fn may(self, request: &Request) -> bool {
        use Request::*;
        match request {
            ChangePlugins(_) | SetSettings(_) => self == Role::Admin,
            Submit(_)
            | Cancel(_)
            | Events { .. }
            | History { .. }
            | Note(_)
            | Notes { .. }
            | Status(_)
            | CheckBuild { .. } => {
                matches!(self, Role::Client | Role::Admin)
            }
            Plugins | Cluster | Locate(_) => self != Role::Peer,
            Register(_) | Heartbeat(_) | Finished(_) => self == Role::Agent,
            HasBlobs(_) | PutBlob { .. } | GetBlob { .. } => self != Role::Peer,
            Peer(_) => self == Role::Peer,
        }
    }
}
