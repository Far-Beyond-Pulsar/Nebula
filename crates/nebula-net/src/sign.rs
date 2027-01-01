//! Signing plugin files. The signing key stays with an administrator; agents
//! hold the public half in their own configuration.

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use nebula_proto::{signed_message, PluginEntry};

use crate::Key;

/// The private half, kept off every coordinator.
pub struct Private(SigningKey);

/// The public half.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Public(VerifyingKey);

impl Private {
    /// From a 32-byte secret, as [`Key::generate`] makes.
    pub fn new(secret: &Key) -> Self {
        Self(SigningKey::from_bytes(&secret.0))
    }

    pub fn public(&self) -> Public {
        Public(self.0.verifying_key())
    }

    /// Sign every file of `plugin`.
    pub fn sign(&self, plugin: &mut PluginEntry) {
        let signatures: Vec<Vec<u8>> = plugin
            .files
            .iter()
            .map(|file| {
                self.0
                    .sign(&signed_message(plugin, file))
                    .to_bytes()
                    .to_vec()
            })
            .collect();
        for (file, signature) in plugin.files.iter_mut().zip(signatures) {
            file.signature = Some(signature);
        }
    }
}

impl Public {
    pub fn to_hex(&self) -> String {
        nebula_proto::BlobId(self.0.to_bytes()).to_string()
    }

    /// Whether the file at `index` of `plugin` is signed by the matching key.
    pub fn verify(&self, plugin: &PluginEntry, index: usize) -> bool {
        let Some(file) = plugin.files.get(index) else {
            return false;
        };
        file.signature
            .as_deref()
            .and_then(|bytes| Signature::from_slice(bytes).ok())
            .is_some_and(|signature| {
                self.0
                    .verify(&signed_message(plugin, file), &signature)
                    .is_ok()
            })
    }
}

impl std::str::FromStr for Public {
    type Err = &'static str;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let id: nebula_proto::BlobId = text
            .trim()
            .parse()
            .map_err(|_| "a public key is 64 hexadecimal digits")?;
        VerifyingKey::from_bytes(&id.0)
            .map(Self)
            .map_err(|_| "not a public key")
    }
}
