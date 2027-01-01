//! Changing what a cluster runs, which takes the administrator key.

use std::path::PathBuf;

use nebula_net::sign::Private;
use nebula_proto::wire::{PluginChange, Request, Response};
use nebula_proto::{BuilderInfo, PluginEntry, PluginFile, Settings};

use crate::{Client, Error};

/// A file of a plugin that is still on this machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewFile {
    /// "linux-x86_64", "windows-aarch64", "macos-aarch64".
    pub platform: String,
    /// The name it has in the plugin folder.
    pub name: String,
    pub path: PathBuf,
}

/// A plugin to add to a cluster's set, or to replace the one with its id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewPlugin {
    pub id: String,
    pub version: String,
    /// The builder host version the files were built with.
    pub host_version: String,
    pub builders: Vec<BuilderInfo>,
    pub files: Vec<NewFile>,
}

impl Client {
    async fn administer(&self, request: &Request) -> Result<Response, Error> {
        let cluster = self
            .admin
            .as_ref()
            .ok_or(Error::MissingKey("administrator"))?;
        self.call(cluster, request).await
    }

    async fn change(&self, change: PluginChange) -> Result<u64, Error> {
        match self.administer(&Request::ChangePlugins(change)).await? {
            Response::Changed { set } => Ok(set),
            _ => Err(Error::Unexpected("ChangePlugins")),
        }
    }

    /// Upload the files of `plugin`, sign them if a signing key is given, and
    /// add the plugin to the set. Returns the new set's number.
    pub async fn put_plugin(
        &self,
        plugin: &NewPlugin,
        signing: Option<&Private>,
    ) -> Result<u64, Error> {
        let mut entry = PluginEntry {
            id: plugin.id.clone(),
            version: plugin.version.clone(),
            host_version: plugin.host_version.clone(),
            builders: plugin.builders.clone(),
            files: Vec::new(),
        };
        for file in &plugin.files {
            let bytes = tokio::fs::read(&file.path)
                .await
                .map_err(|source| Error::File {
                    path: file.path.clone(),
                    source,
                })?;
            let size = bytes.len() as u64;
            entry.files.push(PluginFile {
                platform: file.platform.clone(),
                name: file.name.clone(),
                blob: self.upload(bytes).await?,
                size,
                signature: None,
            });
        }
        if let Some(key) = signing {
            key.sign(&mut entry);
        }
        self.change(PluginChange::Put(entry)).await
    }

    /// Take a plugin out of the set. Naming a version as `unsafe_version` also
    /// cancels its jobs, forgets its results and fails its builds. Returns the
    /// new set's number.
    pub async fn remove_plugin(
        &self,
        id: impl Into<String>,
        unsafe_version: Option<String>,
    ) -> Result<u64, Error> {
        self.change(PluginChange::Remove {
            id: id.into(),
            r#unsafe: unsafe_version,
        })
        .await
    }

    pub async fn set_settings(&self, settings: Settings) -> Result<(), Error> {
        match self.administer(&Request::SetSettings(settings)).await? {
            Response::Ok | Response::Changed { .. } => Ok(()),
            _ => Err(Error::Unexpected("SetSettings")),
        }
    }
}
