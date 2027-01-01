use serde::{Deserialize, Serialize};

use crate::{BlobId, BuilderInfo, PluginSet};

/// One file of a plugin, for one platform.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginFile {
    /// "linux-x86_64", "windows-aarch64", "macos-aarch64".
    pub platform: String,
    /// The name it has in the plugin folder.
    pub name: String,
    pub blob: BlobId,
    pub size: u64,
    /// Over [`signed_message`], by the signing key, which no coordinator holds.
    pub signature: Option<Vec<u8>>,
}

/// One plugin of a cluster's set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginEntry {
    pub id: String,
    pub version: String,
    /// The builder host version its files were built with. An agent loads them
    /// only into a host of this version.
    pub host_version: String,
    pub builders: Vec<BuilderInfo>,
    pub files: Vec<PluginFile>,
}

/// The bytes a [`PluginFile::signature`] signs: what the file is and what it
/// claims to build, so neither can be changed.
pub fn signed_message(plugin: &PluginEntry, file: &PluginFile) -> Vec<u8> {
    let mut out = b"nebula-plugin-1".to_vec();
    let mut field = |bytes: &[u8]| {
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(bytes);
    };
    field(plugin.id.as_bytes());
    field(plugin.version.as_bytes());
    field(plugin.host_version.as_bytes());
    field(file.platform.as_bytes());
    field(file.name.as_bytes());
    field(&file.blob.0);
    for info in &plugin.builders {
        field(info.builder.id.as_bytes());
        field(&info.builder.version.to_le_bytes());
    }
    out
}

/// Cluster settings, changed with the administrator key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Settings {
    /// Agents take a plugin file only if it is signed. On by default; an agent
    /// can also insist in its own configuration.
    pub require_signed_plugins: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            require_signed_plugins: true,
        }
    }
}

/// A numbered plugin set with everything an agent needs to sync it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetInfo {
    pub number: u64,
    pub plugins: Vec<PluginEntry>,
    pub settings: Settings,
}

impl SetInfo {
    /// The builders this set offers.
    pub fn builders(&self) -> PluginSet {
        let mut builders: Vec<BuilderInfo> = self
            .plugins
            .iter()
            .flat_map(|plugin| plugin.builders.iter().cloned())
            .collect();
        builders.sort_by(|a, b| a.builder.cmp(&b.builder));
        PluginSet {
            number: self.number,
            builders,
        }
    }
}
