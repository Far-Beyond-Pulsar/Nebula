//! A Nebula coordinator. Run three or five: they agree on builds, results and
//! plugin sets through Raft, and the one that leads schedules the jobs.
//!
//! The binary is a thin shell over [`Coordinator`], which tests run in process.
//!
//! A large cluster is several such groups, the cells, each with its own agents,
//! and one more in the root role (see `cells`). A small cluster is one cell and
//! no root.

mod cells;
mod codec;
mod events;
mod node;
mod peer;
mod raft;
pub mod sched;
pub mod state;
mod store;

#[cfg(test)]
mod sim;

pub use node::{Config, Coordinator, Place, StartError};
