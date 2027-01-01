//! What a Nebula build is made of.
//!
//! A build is a [`Graph`] of jobs. Each job says what [`LaneKind`] it needs
//! and which jobs must finish first. What happens to them is a stream of
//! [`Event`]s, numbered so that a reader can stop and carry on from where it
//! was.
//!
//! Nothing here assumes where a build runs, or that there is one server: a
//! client chooses the [`BuildId`], so sending the same build twice (to the same
//! leader or another) starts it once, and it resumes an event stream with the
//! last sequence number it saw.

mod blob;
mod builder;
mod event;
mod graph;
pub mod host;
mod job;
mod plugin;
pub mod wire;

pub use blob::BlobId;
pub use builder::{BuilderInfo, BuilderRef, Mismatch, PluginSet};
pub use event::{Event, EventKind, Outcome, Step};
pub use graph::{Graph, GraphError};
pub use job::{BuildId, JobId, JobSpec, LaneKind, MachineId};
pub use plugin::{PluginEntry, PluginFile, Settings, SetInfo, signed_message};
