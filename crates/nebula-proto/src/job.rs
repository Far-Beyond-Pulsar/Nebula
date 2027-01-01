use std::fmt;

use serde::{Deserialize, Serialize};

/// One build, named by whoever asked for it. The same id is the same build.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BuildId(pub uuid::Uuid);

impl BuildId {
    /// A new, unused id.
    pub fn new() -> Self {
        Self(uuid::Uuid::new_v4())
    }
}

impl Default for BuildId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for BuildId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// A job's place in its build.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct JobId(pub u32);

/// A machine that runs jobs, as the build numbers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MachineId(pub u32);

/// What a job occupies while it runs. A lane runs one job at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LaneKind {
    /// One compile slot of a processor.
    Cpu,
    /// One graphics card.
    Gpu,
}

impl LaneKind {
    /// The name a viewer shows ("CPU", "GPU").
    pub fn label(self) -> &'static str {
        match self {
            LaneKind::Cpu => "CPU",
            LaneKind::Gpu => "GPU",
        }
    }
}

/// One piece of work.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobSpec {
    /// What a person sees ("Lightmap: Courtyard").
    pub title: String,
    /// The registered kind of work ("bake.lightmap"), which says how to run it.
    pub kind: String,
    /// The version of the builder the job needs, or 0 for work that only the
    /// process that made it can run.
    pub version: u32,
    pub lane: LaneKind,
    /// Jobs of the same build that must succeed first.
    pub needs: Vec<JobId>,
    /// How long it took before, in milliseconds. The scheduler starts the
    /// longest remaining chain first; 0 when nothing is known.
    pub expected_ms: u64,
}

impl JobSpec {
    pub fn new(title: impl Into<String>, kind: impl Into<String>, lane: LaneKind) -> Self {
        Self {
            title: title.into(),
            kind: kind.into(),
            version: 0,
            lane,
            needs: Vec::new(),
            expected_ms: 0,
        }
    }

    pub fn after(mut self, job: JobId) -> Self {
        self.needs.push(job);
        self
    }

    pub fn expected_ms(mut self, ms: u64) -> Self {
        self.expected_ms = ms;
        self
    }
}
