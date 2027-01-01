//! The client for code that is not asynchronous. It runs a runtime of its own,
//! so it must not be used from inside another one.

use std::path::Path;
use std::time::Duration;

use nebula_net::sign::Private;
use nebula_proto::wire::{
    BuildStatus, CheckAnswer, ClusterStatus, Location, Requirements, Submission,
};
use nebula_proto::{BlobId, BuildId, BuilderRef, Event, SetInfo, Settings};
use tokio::runtime::Runtime;

use crate::follow::Cursor;
use crate::{Error, Key, Keys, NewPlugin};

/// [`crate::Client`], one call at a time on each thread that uses it.
pub struct Client {
    inner: crate::Client,
    runtime: Runtime,
}

/// The events of one build, as [`crate::Follow`] gives them.
pub struct Follow<'a> {
    client: &'a Client,
    state: Cursor,
}

impl Iterator for Follow<'_> {
    type Item = Result<Event, Error>;

    /// An error does not end the iteration for good: asking again carries on.
    fn next(&mut self) -> Option<Self::Item> {
        self.client
            .runtime
            .block_on(self.state.next(&self.client.inner))
            .transpose()
    }
}

impl Client {
    pub fn connect(coordinators: Vec<String>, submit_key: Key) -> Result<Self, Error> {
        let keys = Keys {
            submit: Some(submit_key),
            ..Keys::default()
        };
        Self::connect_with(coordinators, &keys, crate::PATIENCE)
    }

    pub fn connect_with(
        coordinators: Vec<String>,
        keys: &Keys,
        patience: Duration,
    ) -> Result<Self, Error> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .map_err(Error::Runtime)?;
        let inner = runtime.block_on(crate::Client::connect_with(coordinators, keys, patience))?;
        Ok(Self { inner, runtime })
    }

    pub fn locate(&self, blobs: Vec<BlobId>) -> Result<Vec<Location>, Error> {
        self.runtime.block_on(self.inner.locate(blobs))
    }

    pub fn upload(&self, bytes: impl Into<Vec<u8>>) -> Result<BlobId, Error> {
        self.runtime.block_on(self.inner.upload(bytes))
    }

    pub fn upload_file(&self, path: impl AsRef<Path>) -> Result<BlobId, Error> {
        self.runtime.block_on(self.inner.upload_file(path))
    }

    pub fn download(&self, blob: BlobId) -> Result<Vec<u8>, Error> {
        self.runtime.block_on(self.inner.download(blob))
    }

    pub fn download_file(&self, blob: BlobId, path: impl AsRef<Path>) -> Result<(), Error> {
        self.runtime.block_on(self.inner.download_file(blob, path))
    }

    pub fn submit(&self, submission: &Submission) -> Result<u64, Error> {
        self.runtime.block_on(self.inner.submit(submission))
    }

    pub fn follow(&self, build: BuildId) -> Follow<'_> {
        self.follow_after(build, 0)
    }

    pub fn follow_after(&self, build: BuildId, after: u64) -> Follow<'_> {
        Follow {
            client: self,
            state: Cursor::new(build, after),
        }
    }

    pub fn status(&self, build: BuildId) -> Result<BuildStatus, Error> {
        self.runtime.block_on(self.inner.status(build))
    }

    pub fn cancel(&self, build: BuildId) -> Result<(), Error> {
        self.runtime.block_on(self.inner.cancel(build))
    }

    pub fn plugins(&self) -> Result<SetInfo, Error> {
        self.runtime.block_on(self.inner.plugins())
    }

    pub fn check_build(
        &self,
        builders: Vec<BuilderRef>,
        requirements: Vec<Requirements>,
    ) -> Result<CheckAnswer, Error> {
        self.runtime
            .block_on(self.inner.check_build(builders, requirements))
    }

    pub fn cluster(&self) -> Result<ClusterStatus, Error> {
        self.runtime.block_on(self.inner.cluster())
    }

    pub fn put_plugin(&self, plugin: &NewPlugin, signing: Option<&Private>) -> Result<u64, Error> {
        self.runtime
            .block_on(self.inner.put_plugin(plugin, signing))
    }

    pub fn remove_plugin(
        &self,
        id: impl Into<String>,
        unsafe_version: Option<String>,
    ) -> Result<u64, Error> {
        self.runtime
            .block_on(self.inner.remove_plugin(id, unsafe_version))
    }

    pub fn set_settings(&self, settings: Settings) -> Result<(), Error> {
        self.runtime.block_on(self.inner.set_settings(settings))
    }
}
