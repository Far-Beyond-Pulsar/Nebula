use std::fmt;
use std::str::FromStr;

use nebula_proto::wire::Role;
use rand::RngCore;

/// A 32-byte shared key, written as 64 hexadecimal digits.
#[derive(Clone, PartialEq, Eq)]
pub struct Key(pub(crate) [u8; 32]);

impl Key {
    pub fn generate() -> Self {
        let mut key = [0; 32];
        rand::rng().fill_bytes(&mut key);
        Self(key)
    }

    pub fn to_hex(&self) -> String {
        nebula_proto::BlobId(self.0).to_string()
    }
}

impl FromStr for Key {
    type Err = &'static str;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        text.trim()
            .parse::<nebula_proto::BlobId>()
            .map(|id| Self(id.0))
            .map_err(|_| "a key is 64 hexadecimal digits")
    }
}

impl fmt::Debug for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Key(..)")
    }
}

/// The keys one program holds. A listener accepts the roles it has keys for.
#[derive(Clone, Debug, Default)]
pub struct Keys {
    /// Agents and coordinators.
    pub cluster: Option<Key>,
    /// Clients.
    pub submit: Option<Key>,
    /// Administrators.
    pub admin: Option<Key>,
}

impl Keys {
    pub fn of(&self, role: Role) -> Option<&Key> {
        match role {
            Role::Client => self.submit.as_ref(),
            Role::Admin => self.admin.as_ref(),
            Role::Agent | Role::Peer => self.cluster.as_ref(),
        }
    }

    /// From `NEBULA_CLUSTER_KEY`, `NEBULA_SUBMIT_KEY` and `NEBULA_ADMIN_KEY`.
    pub fn from_env() -> Result<Self, &'static str> {
        let read = |name: &str| std::env::var(name).ok().map(|v| v.parse()).transpose();
        Ok(Self {
            cluster: read("NEBULA_CLUSTER_KEY")?,
            submit: read("NEBULA_SUBMIT_KEY")?,
            admin: read("NEBULA_ADMIN_KEY")?,
        })
    }
}
