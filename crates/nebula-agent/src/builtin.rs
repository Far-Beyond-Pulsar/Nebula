//! Builders that are part of the agent and need no plugin.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use nebula_proto::{BlobId, BuilderRef, LaneKind};

/// What a [`Builtin`] is given to run one job.
pub struct BuiltinJob<'a> {
    pub input: &'a Path,
    /// The outputs of the jobs this one needs, in their order.
    pub needed: &'a [PathBuf],
    /// Where the output is to be written.
    pub output: &'a Path,
    /// The file of a further blob the job reads, fetched from the cluster if
    /// it is not here. It is kept until the job is done.
    pub fetch: &'a dyn Fn(BlobId) -> Result<PathBuf, String>,
    /// Adds a line to the job's log.
    pub log: &'a dyn Fn(&str),
    /// Becomes true when the job is cancelled; stop as soon as possible.
    pub cancelled: &'a AtomicBool,
    /// The graphics card of a GPU job.
    pub gpu: Option<u32>,
}

/// One kind of work the agent does itself. The agent reports it as it
/// registers, and prefers it to a plugin builder of the same id and version.
pub trait Builtin: Send + Sync + 'static {
    fn builder(&self) -> BuilderRef;

    fn lane(&self) -> LaneKind;

    /// Do one job, on a thread of its own. Programs started from here should
    /// get [`crate::low_priority`].
    fn run(&self, job: BuiltinJob<'_>) -> Result<(), String>;
}
