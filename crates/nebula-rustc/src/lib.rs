//! Sending cargo's compiles to a Nebula cluster.
//!
//! Cargo stays in charge: it runs `nebula-rustc` as `RUSTC_WRAPPER`, once for
//! each compile. [`wrapper::run`] decides whether the compile is worth sending
//! ([`decide`]), finds what it reads ([`gather`]), sends that as a build of one
//! job of the builtin builder `rust.compile` ([`remote`]), and puts the outputs
//! where the compiler would have. Whenever the cluster cannot help, the compile
//! runs here, and only the debug log says why.
//!
//! An agent runs the job with [`run_compile`]. It does not depend on the agent,
//! which depends on it to offer the builder: the agent implements its `Builtin`
//! trait by giving [`builder_ref`] and calling [`run_compile`].

pub mod args;
pub mod cluster;
pub mod config;
pub mod decide;
pub mod gather;
mod inputs;
mod log;
pub mod manifest;
pub mod proxy;
mod remote;
mod report;
mod run;
mod temp;
mod toolchain;
pub mod wrapper;

pub use manifest::{builder_ref, BUILDER_ID, BUILDER_VERSION};
pub use run::run_compile;
pub use toolchain::Toolchain;
