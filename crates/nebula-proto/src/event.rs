use serde::{Deserialize, Serialize};

use crate::{JobId, LaneKind, MachineId};

/// A part of a job's time, as a viewer draws it inside the job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Step {
    /// Taking in what the job reads.
    Fetch,
    /// Doing the work.
    Run,
    /// Giving out what it made.
    Upload,
}

impl Step {
    pub const ALL: [Step; 3] = [Step::Fetch, Step::Run, Step::Upload];

    pub fn name(self) -> &'static str {
        match self {
            Step::Fetch => "fetch",
            Step::Run => "run",
            Step::Upload => "upload",
        }
    }
}

/// How a job ended.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outcome {
    Succeeded,
    /// The result was already there, so nothing ran.
    Cached,
    Failed(String),
    /// Not run, because a job it needs failed.
    Skipped,
}

impl Outcome {
    /// Whether jobs that need this one may run.
    pub fn is_success(&self) -> bool {
        matches!(self, Outcome::Succeeded | Outcome::Cached)
    }
}

/// Something that happened in a build.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EventKind {
    /// A job took a lane. Lanes are numbered per machine and kind from 0.
    Started {
        machine: MachineId,
        lane: LaneKind,
        index: u32,
    },
    /// A running job moved to another part of its work.
    Step(Step),
    /// A line of the job's output.
    Log(String),
    Finished(Outcome),
}

/// One [`EventKind`] of one job.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Event {
    /// Increases within a build, so a reader that reconnects (to any leader)
    /// asks for what comes after the last it saw. On one machine it counts up
    /// from 1; a cluster leaves a gap when its leader changes (the term is in
    /// the upper bits), and may then tell an outcome it had told before.
    pub seq: u64,
    /// Nanoseconds since the Unix epoch.
    pub at_ns: u64,
    pub job: JobId,
    pub kind: EventKind,
}
