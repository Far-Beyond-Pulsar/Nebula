//! A compile as it travels: the job's input and output.

use std::io;

use nebula_proto::{BlobId, BuilderRef};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::args::Arg;

/// The builder's id.
pub const BUILDER_ID: &str = "rust.compile";
/// Changes whenever [`Manifest`], [`Answer`] or the way a compile is run does.
pub const BUILDER_VERSION: u32 = 2;

pub fn builder_ref() -> BuilderRef {
    BuilderRef {
        id: BUILDER_ID.into(),
        version: BUILDER_VERSION,
    }
}

/// One file the compile reads. Its bytes are the blob `blob`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputFile {
    /// Absolute, on the machine that asked.
    pub path: String,
    pub blob: BlobId,
    pub size: u64,
}

/// Everything an agent needs to run one compile. This is the job's input.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// "rustc 1.99.1".
    pub toolchain: String,
    /// Of the compiler that asked; the agent's must be the same.
    pub commit_hash: String,
    /// Where the compiler was run from.
    pub cwd: String,
    pub args: Vec<Arg>,
    /// A name with `None` must not be set.
    pub env: Vec<(String, Option<String>)>,
    pub files: Vec<InputFile>,
    /// Folders that must exist even if no file goes in them.
    pub dirs: Vec<String>,
    /// Where the compiler writes. Only files here, and `--emit` paths, are
    /// returned.
    pub out_dir: String,
    pub emit_paths: Vec<String>,
    /// For a compile that links, the linker and system libraries it must be
    /// run with.
    pub linker: Option<String>,
}

/// One file the compiler wrote, with its path on the machine that asked.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputFile {
    pub path: String,
    pub bytes: Vec<u8>,
}

/// What the compiler said and made. This is the job's output.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Answer {
    pub code: i32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub files: Vec<OutputFile>,
}

pub fn encode(value: &impl Serialize) -> io::Result<Vec<u8>> {
    bincode::serde::encode_to_vec(value, bincode::config::standard()).map_err(io::Error::other)
}

pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> io::Result<T> {
    bincode::serde::decode_from_slice(bytes, bincode::config::standard())
        .map(|(value, _)| value)
        .map_err(io::Error::other)
}
