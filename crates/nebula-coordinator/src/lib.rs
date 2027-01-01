//! A Nebula coordinator. Run three or five: they agree on builds, results and
//! plugin sets through Raft, and the one that leads schedules the jobs.
//!
//! The binary is a thin shell over [`Coordinator`], which tests run in process.

mod codec;
mod events;
mod node;
mod peer;
mod raft;
pub mod sched;
pub mod state;
mod store;

pub use node::{Config, Coordinator, StartError};
