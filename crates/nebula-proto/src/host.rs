//! What an agent and its builder host say to each other, over the host's
//! standard input and output. Each message is a little-endian `u32` length and
//! then that many bytes of bincode (serde, standard configuration). Job bytes
//! go through files, which the agent names.
//!
//! The agent starts the host as `<host> --plugin-dir <dir>`, sends
//! [`HostRequest::Describe`] once, and then one [`HostRequest::Run`] at a time.
//! The host exits when its input closes. The agent cancels by killing it.

use std::io::{self, Read, Write};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::{BuilderInfo, BuilderRef};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum HostRequest {
    Describe,
    Run {
        builder: BuilderRef,
        input: PathBuf,
        /// The outputs of the jobs this one needs, in their order.
        needed: Vec<PathBuf>,
        /// Where the host writes the output before it answers
        /// [`HostReply::Done`].
        output: PathBuf,
        /// The graphics card of a GPU job, as the agent numbers them.
        gpu: Option<u32>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum HostReply {
    /// Answers [`HostRequest::Describe`].
    Builders {
        host_version: String,
        builders: Vec<BuilderInfo>,
    },
    /// A line of a running job's output.
    Log(String),
    Done,
    Failed(String),
}

/// The largest message either side accepts.
pub const MAX_MESSAGE: u32 = 16 << 20;

/// Write one framed message whose encoded bytes are `body`, and flush.
pub fn write_frame(to: &mut impl Write, body: &[u8]) -> io::Result<()> {
    let len = u32::try_from(body.len())
        .ok()
        .filter(|&len| len <= MAX_MESSAGE)
        .ok_or_else(|| io::Error::other("message too large"))?;
    to.write_all(&len.to_le_bytes())?;
    to.write_all(body)?;
    to.flush()
}

/// Read one framed message's bytes; `None` when the other side closed.
pub fn read_frame(from: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    let mut len = [0; 4];
    match from.read_exact(&mut len) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let len = u32::from_le_bytes(len);
    if len > MAX_MESSAGE {
        return Err(io::Error::other("message too large"));
    }
    let mut body = vec![0; len as usize];
    from.read_exact(&mut body)?;
    Ok(Some(body))
}
