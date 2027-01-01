//! Serving the store to others, and fetching from theirs.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

use nebula_net::{Cluster, Conn, Handler, Key, Peers};
use nebula_proto::wire::{Request, Response, Role};
use nebula_proto::BlobId;

use crate::lock;
use crate::store::Store;

/// Answers the blob requests that reach an agent.
pub(crate) struct Server(pub Arc<Store>);

impl Handler for Server {
    async fn handle(&self, _role: Role, request: Request) -> Response {
        let store = self.0.clone();
        tokio::task::spawn_blocking(move || match request {
            Request::HasBlobs(blobs) => {
                Response::Has(blobs.into_iter().map(|blob| store.has(blob)).collect())
            }
            Request::PutBlob {
                blob,
                offset,
                total,
                data,
            } => match store.put_chunk(blob, offset, total, &data) {
                Ok(()) => Response::Ok,
                Err(error) => Response::Error(error),
            },
            Request::GetBlob { blob, offset } => match store.read(blob, offset) {
                Some((total, data)) => Response::Blob { total, data },
                None => Response::Error(format!("no blob {blob} here")),
            },
            _ => Response::Error("an agent answers only blob requests".into()),
        })
        .await
        .unwrap_or_else(|error| Response::Error(error.to_string()))
    }
}

/// Why a blob could not be brought here.
pub(crate) struct Unfetched {
    pub message: String,
    /// The machines that have it could not give it: nothing is wrong with the
    /// blob or with this machine, and it may work later or elsewhere.
    pub away: bool,
    /// No machine is known to have it at all.
    pub nowhere: bool,
}

impl std::fmt::Display for Unfetched {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

fn away(message: impl ToString) -> Unfetched {
    Unfetched {
        message: message.to_string(),
        away: true,
        nowhere: false,
    }
}

fn here(message: impl ToString) -> Unfetched {
    Unfetched {
        message: message.to_string(),
        away: false,
        nowhere: false,
    }
}

/// Brings blobs from other agents into the store.
pub(crate) struct Fetcher {
    store: Arc<Store>,
    peers: Peers,
    own_address: String,
    /// One fetch of a blob at a time.
    under_way: Mutex<HashMap<BlobId, Arc<tokio::sync::Mutex<()>>>>,
}

impl Fetcher {
    pub fn new(store: Arc<Store>, key: Key, own_address: String) -> Self {
        Self {
            store,
            peers: Peers::new(Role::Agent, key),
            own_address,
            under_way: Mutex::default(),
        }
    }

    async fn stored(&self, blob: BlobId) -> Option<PathBuf> {
        let store = self.store.clone();
        tokio::task::spawn_blocking(move || store.get(blob))
            .await
            .ok()
            .flatten()
    }

    /// The file of `blob`, fetched if it is not here: from `sources` first,
    /// and then from whoever the leader says holds it. The caller pins it.
    pub async fn fetch(
        &self,
        cluster: &Cluster,
        blob: BlobId,
        sources: &[String],
    ) -> Result<PathBuf, Unfetched> {
        let turn = lock(&self.under_way).entry(blob).or_default().clone();
        let _turn = turn.lock().await;
        let result = self.fetch_alone(cluster, blob, sources).await;
        lock(&self.under_way).remove(&blob);
        result
    }

    async fn fetch_alone(
        &self,
        cluster: &Cluster,
        blob: BlobId,
        sources: &[String],
    ) -> Result<PathBuf, Unfetched> {
        let mut last = Unfetched {
            nowhere: true,
            ..away("nobody holds it")
        };
        let mut addresses = sources.to_vec();
        for attempt in 0..3 {
            if let Some(path) = self.stored(blob).await {
                return Ok(path);
            }
            if attempt > 0 {
                tokio::time::sleep(Duration::from_millis(200 << attempt)).await;
            }
            if attempt > 0 || addresses.is_empty() {
                let located = cluster
                    .call(&Request::Locate(vec![blob]), Duration::from_secs(2))
                    .await;
                if let Ok(Response::Located(locations)) = located {
                    addresses = locations
                        .into_iter()
                        .filter(|location| location.blob == blob)
                        // One just uploaded is where it belongs before the
                        // leader has heard of it.
                        .flat_map(|location| location.holders.into_iter().chain(location.belongs))
                        .collect();
                }
            }
            for address in &addresses {
                if *address == self.own_address {
                    continue;
                }
                match self.download(address, blob).await {
                    Ok(path) => return Ok(path),
                    Err(error) => {
                        last = Unfetched {
                            message: format!("{address}: {error}"),
                            nowhere: last.nowhere && error.message.contains("no blob"),
                            ..error
                        }
                    }
                }
            }
        }
        Err(Unfetched {
            message: format!("cannot fetch blob {blob}: {last}"),
            ..last
        })
    }

    async fn download(&self, address: &str, blob: BlobId) -> Result<PathBuf, Unfetched> {
        loop {
            let (conn, reused) = self.peers.take(address).await.map_err(away)?;
            let temp = self.store.temp_path();
            match self.download_to(conn, address, blob, &temp).await {
                Ok(path) => return Ok(path),
                Err(error) => {
                    let _ = std::fs::remove_file(&temp);
                    // The kept connection may have died while idle.
                    if !reused {
                        return Err(error);
                    }
                    self.peers.forget(address);
                }
            }
        }
    }

    async fn download_to(
        &self,
        mut conn: Conn,
        address: &str,
        blob: BlobId,
        temp: &std::path::Path,
    ) -> Result<PathBuf, Unfetched> {
        let mut file = tokio::fs::File::create(temp).await.map_err(here)?;
        let mut offset = 0;
        loop {
            let request = Request::GetBlob { blob, offset };
            let (total, data) = match Cluster::exchange(&mut conn, &request).await {
                Ok(Response::Blob { total, data }) => (total, data),
                Ok(Response::Error(error)) => return Err(away(error)),
                Ok(_) => return Err(here("an unexpected answer")),
                Err(error) => return Err(away(error)),
            };
            offset += data.len() as u64;
            if total > self.store.limit() || offset > total || (data.is_empty() && offset < total) {
                return Err(here("the blob does not fit"));
            }
            file.write_all(&data).await.map_err(here)?;
            if offset == total {
                break;
            }
        }
        file.flush().await.map_err(here)?;
        drop(file);
        self.peers.give(address, conn);
        let store = self.store.clone();
        let temp = temp.to_path_buf();
        tokio::task::spawn_blocking(move || {
            store.adopt(&temp, Some(blob)).map_err(here)?;
            store.get(blob).ok_or_else(|| here("removed at once"))
        })
        .await
        .map_err(here)?
    }
}
