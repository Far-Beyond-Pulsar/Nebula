//! Serving the store to others, and fetching from theirs.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nebula_net::{Cluster, Conn, Handler, Key};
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

/// Brings blobs from other agents into the store.
pub(crate) struct Fetcher {
    store: Arc<Store>,
    key: Key,
    own_address: String,
    /// One fetch of a blob at a time.
    under_way: Mutex<HashMap<BlobId, Arc<tokio::sync::Mutex<()>>>>,
}

impl Fetcher {
    pub fn new(store: Arc<Store>, key: Key, own_address: String) -> Self {
        Self {
            store,
            key,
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
    ) -> Result<PathBuf, String> {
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
    ) -> Result<PathBuf, String> {
        let mut last = "nobody holds it".to_string();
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
                        .flat_map(|location| location.holders)
                        .collect();
                }
            }
            for address in &addresses {
                if *address == self.own_address {
                    continue;
                }
                match self.download(address, blob).await {
                    Ok(path) => return Ok(path),
                    Err(error) => last = format!("{address}: {error}"),
                }
            }
        }
        Err(format!("cannot fetch blob {blob}: {last}"))
    }

    async fn download(&self, address: &str, blob: BlobId) -> Result<PathBuf, String> {
        let temp = self.store.temp_path();
        let result = self.download_to(address, blob, &temp).await;
        if result.is_err() {
            let _ = std::fs::remove_file(&temp);
        }
        result
    }

    async fn download_to(
        &self,
        address: &str,
        blob: BlobId,
        temp: &std::path::Path,
    ) -> Result<PathBuf, String> {
        let mut conn = Conn::connect(address, Role::Agent, &self.key)
            .await
            .map_err(|e| e.to_string())?;
        let mut file = std::fs::File::create(temp).map_err(|e| e.to_string())?;
        let mut offset = 0;
        loop {
            let request = Request::GetBlob { blob, offset };
            let (total, data) = match Cluster::exchange(&mut conn, &request).await {
                Ok(Response::Blob { total, data }) => (total, data),
                Ok(Response::Error(error)) => return Err(error),
                Ok(_) => return Err("an unexpected answer".into()),
                Err(error) => return Err(error.to_string()),
            };
            offset += data.len() as u64;
            if total > self.store.limit() || offset > total || (data.is_empty() && offset < total) {
                return Err("the blob does not fit".into());
            }
            file.write_all(&data).map_err(|e| e.to_string())?;
            if offset == total {
                break;
            }
        }
        drop(file);
        let store = self.store.clone();
        let temp = temp.to_path_buf();
        tokio::task::spawn_blocking(move || {
            store.adopt(&temp, Some(blob)).map_err(|e| e.to_string())?;
            store.get(blob).ok_or_else(|| "removed at once".to_string())
        })
        .await
        .map_err(|e| e.to_string())?
    }
}
