//! The one encoding used for the log, snapshots and what coordinators say to
//! each other.

use serde::de::DeserializeOwned;
use serde::Serialize;

/// Encode `value`. The types encoded here have no representation that can
/// fail, so an error gives no bytes, which then fail to decode.
pub fn encode(value: &impl Serialize) -> Vec<u8> {
    bincode::serde::encode_to_vec(value, bincode::config::standard()).unwrap_or_default()
}

pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> std::io::Result<T> {
    bincode::serde::decode_from_slice(bytes, bincode::config::standard())
        .map(|(value, _)| value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}
