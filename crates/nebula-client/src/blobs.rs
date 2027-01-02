//! Moving blobs to and from the agents that keep them.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use nebula_net::{Cluster, Conn, Peers};
use nebula_proto::wire::{Location, Request, Response, BLOB_CHUNK};
use nebula_proto::BlobId;
use tokio::task::JoinSet;

use crate::{Client, Error};

/// How often a download asks again where a blob is, when nobody it was told of
/// could give it. The waits double, about three seconds in all: a new leader
/// does not know who holds what until the agents have registered with it.
const DOWNLOAD_ROUNDS: u32 = 5;

fn failed(blob: BlobId, reason: impl Into<String>) -> Error {
    Error::Blob {
        blob,
        reason: reason.into(),
    }
}

/// Send the whole of `bytes` to the agent behind `conn`, a chunk at a time.
async fn put(conn: &mut Conn, blob: BlobId, bytes: &[u8]) -> Result<(), Error> {
    let total = bytes.len() as u64;
    let mut offset = 0;
    loop {
        let end = bytes.len().min(offset + BLOB_CHUNK);
        let request = Request::PutBlob {
            blob,
            offset: offset as u64,
            total,
            data: bytes[offset..end].to_vec(),
        };
        match Cluster::exchange(conn, &request).await? {
            Response::Ok => {}
            Response::Denied => return Err(Error::Denied),
            Response::Error(message) => return Err(failed(blob, message)),
            _ => return Err(Error::Unexpected("PutBlob")),
        }
        offset = end;
        // An empty blob is one empty chunk.
        if offset == bytes.len() {
            return Ok(());
        }
    }
}

/// Fetch a blob from the agent behind `conn` and check that it is that blob.
async fn get(conn: &mut Conn, blob: BlobId) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    loop {
        let request = Request::GetBlob {
            blob,
            offset: bytes.len() as u64,
        };
        let (total, data) = match Cluster::exchange(conn, &request).await? {
            Response::Blob { total, data } => (total, data),
            Response::Denied => return Err(Error::Denied),
            Response::Error(message) => return Err(failed(blob, message)),
            _ => return Err(Error::Unexpected("GetBlob")),
        };
        let empty = data.is_empty();
        bytes.extend_from_slice(&data);
        if bytes.len() as u64 > total || (empty && (bytes.len() as u64) < total) {
            return Err(failed(blob, "the holder sent a wrong number of bytes"));
        }
        if bytes.len() as u64 == total {
            break;
        }
    }
    if BlobId::of(&bytes) != blob {
        return Err(failed(blob, "the holder sent other bytes"));
    }
    Ok(bytes)
}

async fn read(path: &Path) -> Result<Vec<u8>, Error> {
    tokio::fs::read(path).await.map_err(|source| Error::File {
        path: path.into(),
        source,
    })
}

/// Which of `blobs` the agent at `addr` says it has.
async fn has(peers: &Peers, addr: &str, blobs: Vec<BlobId>) -> Result<Vec<BlobId>, Error> {
    let mut there = Vec::new();
    for part in blobs.chunks(4_000) {
        loop {
            let (mut conn, reused) = peers.take(addr).await?;
            let request = Request::HasBlobs(part.to_vec());
            match Cluster::exchange(&mut conn, &request).await {
                Ok(Response::Has(has)) => {
                    peers.give(addr, conn);
                    there.extend(part.iter().zip(has).filter(|(_, h)| *h).map(|(b, _)| *b));
                    break;
                }
                Ok(_) => return Err(Error::Unexpected("HasBlobs")),
                Err(_) if reused => peers.forget(addr),
                Err(error) => return Err(error.into()),
            }
        }
    }
    Ok(there)
}

/// [`put`] over a kept connection, on a new one if the kept one had died.
async fn put_to(peers: &Peers, addr: &str, blob: BlobId, bytes: &[u8]) -> Result<(), Error> {
    loop {
        let (mut conn, reused) = peers.take(addr).await?;
        match put(&mut conn, blob, bytes).await {
            Ok(()) => {
                peers.give(addr, conn);
                return Ok(());
            }
            Err(_) if reused => peers.forget(addr),
            Err(error) => return Err(error),
        }
    }
}

async fn get_from(peers: &Peers, addr: &str, blob: BlobId) -> Result<Vec<u8>, Error> {
    loop {
        let (mut conn, reused) = peers.take(addr).await?;
        match get(&mut conn, blob).await {
            Ok(bytes) => {
                peers.give(addr, conn);
                return Ok(bytes);
            }
            Err(_) if reused => peers.forget(addr),
            Err(error) => return Err(error),
        }
    }
}

impl Client {
    /// Where each of `blobs` is, and where it belongs.
    pub async fn locate(&self, blobs: Vec<BlobId>) -> Result<Vec<Location>, Error> {
        match self.ask(&Request::Locate(blobs)).await? {
            Response::Located(locations) => Ok(locations),
            _ => Err(Error::Unexpected("Locate")),
        }
    }

    async fn location(&self, blob: BlobId) -> Result<Location, Error> {
        self.locate(vec![blob])
            .await?
            .into_iter()
            .find(|location| location.blob == blob)
            .ok_or(Error::Unexpected("Locate"))
    }

    /// Which of `blobs` no agent has: each holder the leader names is asked,
    /// since its word is some seconds old. Asking also tells a holder that the
    /// file is wanted, so that it keeps it.
    pub async fn missing(&self, blobs: Vec<BlobId>) -> Result<Vec<BlobId>, Error> {
        let mut at: HashMap<String, Vec<BlobId>> = HashMap::new();
        for location in self.locate(blobs.clone()).await? {
            for addr in location.holders {
                at.entry(addr).or_default().push(location.blob);
            }
        }
        let mut asks = JoinSet::new();
        for (addr, held) in at {
            let peers = self.peers.clone();
            asks.spawn(async move { has(&peers, &addr, held).await });
        }
        let mut there = HashSet::new();
        while let Some(answer) = asks.join_next().await {
            // One that does not answer confirms nothing.
            if let Ok(Ok(confirmed)) = answer {
                there.extend(confirmed);
            }
        }
        Ok(blobs
            .into_iter()
            .filter(|blob| !there.contains(blob))
            .collect())
    }

    /// Give `bytes` to the cluster, unless an agent already holds them. Fails
    /// with [`Error::NoAgents`] while there is no agent to keep them.
    pub async fn upload(&self, bytes: impl Into<Vec<u8>>) -> Result<BlobId, Error> {
        let bytes = Arc::new(bytes.into());
        let blob = BlobId::of(&bytes);
        if !self.location(blob).await?.holders.is_empty() {
            return Ok(blob);
        }
        self.send(blob, bytes).await
    }

    /// [`Client::upload`] without asking whether it is held, for a blob that
    /// [`Client::missing`] named.
    pub async fn upload_missing_file(&self, path: impl AsRef<Path>) -> Result<BlobId, Error> {
        let bytes = Arc::new(read(path.as_ref()).await?);
        self.send(BlobId::of(&bytes), bytes).await
    }

    async fn send(&self, blob: BlobId, bytes: Arc<Vec<u8>>) -> Result<BlobId, Error> {
        let location = self.location(blob).await?;
        if location.belongs.is_empty() {
            return Err(Error::NoAgents);
        }
        let mut uploads = JoinSet::new();
        for addr in location.belongs {
            let bytes = bytes.clone();
            let peers = self.peers.clone();
            uploads.spawn(async move { put_to(&peers, &addr, blob, &bytes).await });
        }
        // One copy is enough: the leader has agents copy it to the others.
        let mut stored = false;
        let mut failure = None;
        while let Some(upload) = uploads.join_next().await {
            match upload {
                Ok(Ok(())) => stored = true,
                Ok(Err(error)) => {
                    tracing::warn!(%blob, %error, "an agent did not take a blob");
                    failure = Some(error);
                }
                Err(error) => failure = Some(failed(blob, error.to_string())),
            }
        }
        match failure {
            Some(error) if !stored => Err(error),
            _ => Ok(blob),
        }
    }

    /// [`Client::upload`] the contents of a file.
    pub async fn upload_file(&self, path: impl AsRef<Path>) -> Result<BlobId, Error> {
        self.upload(read(path.as_ref()).await?).await
    }

    /// The bytes of a blob, from whichever holder gives the right ones.
    pub async fn download(&self, blob: BlobId) -> Result<Vec<u8>, Error> {
        let mut failure = failed(blob, "no agent holds it");
        for round in 0..DOWNLOAD_ROUNDS {
            if round > 0 {
                tokio::time::sleep(Duration::from_millis(100 << round)).await;
            }
            let location = self.location(blob).await?;
            // A blob that was just uploaded is on the agents it belongs on
            // before the leader has heard that they hold it.
            let mut candidates = location.holders;
            for addr in location.belongs {
                if !candidates.contains(&addr) {
                    candidates.push(addr);
                }
            }
            for addr in candidates {
                match get_from(&self.peers, &addr, blob).await {
                    Ok(bytes) => return Ok(bytes),
                    Err(error) => {
                        tracing::debug!(%blob, %addr, %error, "trying another holder");
                        failure = error;
                    }
                }
            }
        }
        Err(failure)
    }

    /// [`Client::download`] into a file.
    pub async fn download_file(&self, blob: BlobId, path: impl AsRef<Path>) -> Result<(), Error> {
        let path = path.as_ref();
        let bytes = self.download(blob).await?;
        tokio::fs::write(path, bytes)
            .await
            .map_err(|source| Error::File {
                path: path.into(),
                source,
            })
    }
}
