//! Connections to machines that are asked again and again. A new one for every
//! request leaves the old one's port waiting, and a machine that moves many
//! small files runs out of ports (on Windows after some thousands).

use std::collections::HashMap;
use std::sync::Mutex;

use nebula_proto::wire::Role;

use crate::{Conn, Error, Key};

/// The most idle connections kept to one address.
const IDLE_PER_ADDRESS: usize = 16;

/// Idle connections by address, all made with one role and key.
pub struct Peers {
    role: Role,
    key: Key,
    idle: Mutex<HashMap<String, Vec<Conn>>>,
}

impl Peers {
    pub fn new(role: Role, key: Key) -> Self {
        Self {
            role,
            key,
            idle: Mutex::default(),
        }
    }

    fn idle(&self) -> std::sync::MutexGuard<'_, HashMap<String, Vec<Conn>>> {
        self.idle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A connection to `addr`, and whether it was used before: such a one may
    /// have died while idle, so what fails on it is worth trying on a new one.
    pub async fn take(&self, addr: &str) -> Result<(Conn, bool), Error> {
        let kept = self.idle().get_mut(addr).and_then(Vec::pop);
        match kept {
            Some(conn) => Ok((conn, true)),
            None => Ok((Conn::connect(addr, self.role, &self.key).await?, false)),
        }
    }

    /// Keep `conn`, which has answered all it was asked.
    pub fn give(&self, addr: &str, conn: Conn) {
        let mut idle = self.idle();
        let kept = idle.entry(addr.to_owned()).or_default();
        if kept.len() < IDLE_PER_ADDRESS {
            kept.push(conn);
        }
    }

    /// Drop what is idle to `addr`, which has stopped answering.
    pub fn forget(&self, addr: &str) {
        self.idle().remove(addr);
    }
}
