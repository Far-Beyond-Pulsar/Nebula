//! Encrypted, keyed connections between the parts of a cluster.
//!
//! A connection is TCP carrying the Noise protocol `NNpsk0`: both ends hold
//! the same 32-byte key, which encrypts the traffic and is what lets one in.
//! The connecting side names its [`Role`] in the clear and the listener picks
//! the key of that role, so a wrong key or a claimed role without its key
//! fails the handshake.

mod conn;
mod keys;
mod peers;
mod pool;
mod server;
pub mod sign;

pub use conn::{Conn, Error};
pub use keys::{Key, Keys};
pub use peers::Peers;
pub use pool::Cluster;
pub use server::{serve, Handler};
