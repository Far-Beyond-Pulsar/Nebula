//! The blobs an agent keeps on disk, each in a file named by its hash.
//!
//! A blob appears under its name only whole and verified. When the store is
//! over its limit, the blobs used longest ago are removed, except those that
//! are pinned because a job or a sync needs them.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nebula_proto::wire::BLOB_CHUNK;
use nebula_proto::BlobId;
use sha2::{Digest, Sha256};

use crate::lock;

/// How long a blob is kept after it was last asked for, when over the limit.
pub(crate) const KEEP: Duration = Duration::from_secs(15 * 60);

/// The most uploads that can be under way at once.
const MAX_UPLOADS: usize = 64;
/// An upload that gets no chunk for this long is given up.
const UPLOAD_PATIENCE: Duration = Duration::from_secs(600);

pub(crate) struct Store {
    dir: PathBuf,
    tmp: PathBuf,
    limit: u64,
    /// A blob asked for this recently stays, whatever the limit (up to twice
    /// of it): a build that is queued or running may be about to read it, and
    /// the agent cannot know which files those are.
    keep: Duration,
    next_tmp: AtomicU64,
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    entries: HashMap<BlobId, Entry>,
    pins: HashMap<BlobId, u32>,
    total: u64,
    tick: u64,
    changes: Changes,
    /// Each upload under way and the size it will have.
    uploads: HashMap<BlobId, (u64, Arc<Mutex<Upload>>)>,
}

struct Entry {
    size: u64,
    used: u64,
    /// When it was last asked for; `None` for one found at start and not since.
    at: Option<Instant>,
    /// False for a file found at start, until it has been hashed.
    verified: bool,
}

struct Upload {
    path: PathBuf,
    received: u64,
    total: u64,
    touched: Instant,
}

impl Drop for Upload {
    fn drop(&mut self) {
        // A finished upload has been moved away, so this finds nothing.
        let _ = fs::remove_file(&self.path);
    }
}

/// What was added and removed since the last heartbeat.
#[derive(Clone, Debug, Default)]
pub(crate) struct Changes {
    pub added: HashSet<BlobId>,
    pub dropped: HashSet<BlobId>,
}

/// Keeps one blob from being removed, whether or not it is there yet.
pub(crate) struct Pin {
    store: Arc<Store>,
    blob: BlobId,
}

impl Drop for Pin {
    fn drop(&mut self) {
        let mut inner = lock(&self.store.inner);
        if let Some(count) = inner.pins.get_mut(&self.blob) {
            *count -= 1;
            if *count == 0 {
                inner.pins.remove(&self.blob);
                self.store.evict(&mut inner, None);
            }
        }
    }
}

/// The name and size of the file at `path`.
pub(crate) fn hash_file(path: &Path) -> io::Result<(BlobId, u64)> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut chunk = vec![0; BLOB_CHUNK];
    let mut size = 0;
    loop {
        match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                hash.update(&chunk[..n]);
                size += n as u64;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok((BlobId(hash.finalize().into()), size))
}

impl Store {
    #[cfg(test)]
    fn open(data_dir: &Path, limit: u64) -> io::Result<Self> {
        Self::open_keeping(data_dir, limit, KEEP)
    }

    pub fn open_keeping(data_dir: &Path, limit: u64, keep: Duration) -> io::Result<Self> {
        let dir = data_dir.join("blobs");
        let tmp = data_dir.join("tmp");
        crate::remove_dir(&tmp)?;
        fs::create_dir_all(&dir)?;
        fs::create_dir_all(&tmp)?;
        let mut found = Vec::new();
        for file in fs::read_dir(&dir)? {
            let file = file?;
            let name = file.file_name();
            let Some(id) = name.to_str().and_then(|n| n.parse::<BlobId>().ok()) else {
                continue;
            };
            let meta = file.metadata()?;
            found.push((meta.modified()?, id, meta.len()));
        }
        found.sort();
        let mut inner = Inner::default();
        for (_, id, size) in found {
            inner.tick += 1;
            inner.total += size;
            let used = inner.tick;
            inner.entries.insert(
                id,
                Entry {
                    size,
                    used,
                    at: None,
                    verified: false,
                },
            );
        }
        let store = Self {
            dir,
            tmp,
            limit,
            keep,
            next_tmp: AtomicU64::new(0),
            inner: Mutex::new(inner),
        };
        store.evict(&mut lock(&store.inner), None);
        Ok(store)
    }

    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// A new name for a file that may become a blob.
    pub fn temp_path(&self) -> PathBuf {
        let n = self.next_tmp.fetch_add(1, Ordering::Relaxed);
        self.tmp.join(n.to_string())
    }

    fn path_of(&self, blob: BlobId) -> PathBuf {
        self.dir.join(blob.to_string())
    }

    pub fn pin(self: &Arc<Self>, blob: BlobId) -> Pin {
        *lock(&self.inner).pins.entry(blob).or_default() += 1;
        Pin {
            store: self.clone(),
            blob,
        }
    }

    /// Whether the blob is here. Asking counts as wanting it.
    pub fn has(&self, blob: BlobId) -> bool {
        let mut inner = lock(&self.inner);
        inner.tick += 1;
        let tick = inner.tick;
        let Some(entry) = inner.entries.get_mut(&blob) else {
            return false;
        };
        entry.used = tick;
        entry.at = Some(Instant::now());
        true
    }

    /// The file of a blob, if it is here and its bytes are right.
    pub fn get(&self, blob: BlobId) -> Option<PathBuf> {
        let path = self.path_of(blob);
        let verified = {
            let mut inner = lock(&self.inner);
            inner.tick += 1;
            let tick = inner.tick;
            let entry = inner.entries.get_mut(&blob)?;
            entry.used = tick;
            entry.at = Some(Instant::now());
            entry.verified
        };
        if !verified {
            let right = hash_file(&path).is_ok_and(|(id, _)| id == blob);
            let mut inner = lock(&self.inner);
            if right {
                inner.entries.get_mut(&blob)?.verified = true;
            } else {
                self.remove(&mut inner, blob);
                return None;
            }
        }
        Some(path)
    }

    /// Take the file at `from` into the store under the hash of its bytes,
    /// which must be `expected` if that is given.
    pub fn adopt(&self, from: &Path, expected: Option<BlobId>) -> io::Result<BlobId> {
        let (blob, size) = hash_file(from)?;
        if expected.is_some_and(|expected| expected != blob) {
            let _ = fs::remove_file(from);
            return Err(io::Error::other("the bytes do not match their name"));
        }
        let mut inner = lock(&self.inner);
        if inner.entries.get(&blob).is_some_and(|entry| entry.verified) {
            let _ = fs::remove_file(from);
            return Ok(blob);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(from, fs::Permissions::from_mode(0o555))?;
        }
        fs::rename(from, self.path_of(blob))?;
        inner.tick += 1;
        let entry = Entry {
            size,
            used: inner.tick,
            at: Some(Instant::now()),
            verified: true,
        };
        if let Some(old) = inner.entries.insert(blob, entry) {
            inner.total -= old.size;
        }
        inner.total += size;
        inner.changes.dropped.remove(&blob);
        inner.changes.added.insert(blob);
        self.evict(&mut inner, Some(blob));
        Ok(blob)
    }

    fn remove(&self, inner: &mut Inner, blob: BlobId) {
        if let Some(entry) = inner.entries.remove(&blob) {
            inner.total -= entry.size;
            let _ = fs::remove_file(self.path_of(blob));
            inner.changes.added.remove(&blob);
            inner.changes.dropped.insert(blob);
        }
    }

    fn evict(&self, inner: &mut Inner, keep: Option<BlobId>) {
        if inner.total <= self.limit {
            return;
        }
        let mut oldest: Vec<(u64, BlobId)> = inner
            .entries
            .iter()
            .filter(|(id, _)| Some(**id) != keep && !inner.pins.contains_key(id))
            .map(|(id, entry)| (entry.used, *id))
            .collect();
        oldest.sort_unstable();
        for (_, blob) in oldest {
            if inner.total <= self.limit {
                break;
            }
            let recent = inner
                .entries
                .get(&blob)
                .and_then(|entry| entry.at)
                .is_some_and(|at| at.elapsed() < self.keep);
            // Those that follow were asked for later still.
            if recent && inner.total <= self.limit.saturating_mul(2) {
                break;
            }
            self.remove(inner, blob);
        }
    }

    /// A part of a blob, at most [`BLOB_CHUNK`] long, and the blob's size.
    pub fn read(&self, blob: BlobId, offset: u64) -> Option<(u64, Vec<u8>)> {
        let path = self.get(blob)?;
        let mut file = File::open(path).ok()?;
        let total = file.metadata().ok()?.len();
        file.seek(SeekFrom::Start(offset.min(total))).ok()?;
        let mut data = Vec::new();
        file.take(BLOB_CHUNK as u64).read_to_end(&mut data).ok()?;
        Some((total, data))
    }

    /// One chunk of an upload. Sending a chunk again does no harm.
    pub fn put_chunk(
        &self,
        blob: BlobId,
        offset: u64,
        total: u64,
        data: &[u8],
    ) -> Result<(), String> {
        if total > self.limit {
            return Err(format!("{total} bytes is more than this agent stores"));
        }
        let end = offset.checked_add(data.len() as u64);
        if data.len() > BLOB_CHUNK || end.is_none_or(|end| end > total) {
            return Err("a chunk outside the blob".into());
        }
        let upload = {
            let mut inner = lock(&self.inner);
            if inner.entries.contains_key(&blob) {
                inner.tick += 1;
                let tick = inner.tick;
                if let Some(entry) = inner.entries.get_mut(&blob) {
                    entry.used = tick;
                    entry.at = Some(Instant::now());
                }
                // Somebody thinks this agent lacks it: say again that it has it.
                inner.changes.added.insert(blob);
                return Ok(());
            }
            // One that is being written to right now is not stale.
            inner.uploads.retain(|_, (_, upload)| {
                upload
                    .try_lock()
                    .map_or(true, |u| u.touched.elapsed() < UPLOAD_PATIENCE)
            });
            if !inner.uploads.contains_key(&blob) {
                if offset != 0 {
                    return Err("this upload has to start again".into());
                }
                let coming: u64 = inner.uploads.values().map(|(total, _)| total).sum();
                if inner.uploads.len() >= MAX_UPLOADS || coming.saturating_add(total) > self.limit {
                    return Err("too much is being uploaded at once".into());
                }
            }
            inner
                .uploads
                .entry(blob)
                .or_insert_with(|| {
                    let upload = Upload {
                        path: self.temp_path(),
                        received: 0,
                        total,
                        touched: Instant::now(),
                    };
                    (total, Arc::new(Mutex::new(upload)))
                })
                .1
                .clone()
        };
        let mut upload = lock(&upload);
        upload.touched = Instant::now();
        if upload.total != total || offset > upload.received {
            return Err("this upload has to start again".into());
        }
        if offset == upload.received {
            let write = || -> io::Result<()> {
                let mut file = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&upload.path)?;
                file.write_all(data)
            };
            if let Err(error) = write() {
                lock(&self.inner).uploads.remove(&blob);
                return Err(error.to_string());
            }
            upload.received += data.len() as u64;
        }
        if upload.received < total {
            return Ok(());
        }
        // An empty blob has had no bytes to create its file with.
        if total == 0 {
            File::create(&upload.path).map_err(|e| e.to_string())?;
        }
        let adopted = self.adopt(&upload.path, Some(blob));
        lock(&self.inner).uploads.remove(&blob);
        adopted.map(drop).map_err(|e| e.to_string())
    }

    pub fn list(&self) -> Vec<BlobId> {
        lock(&self.inner).entries.keys().copied().collect()
    }

    pub fn take_changes(&self) -> Changes {
        std::mem::take(&mut lock(&self.inner).changes)
    }

    /// Give back changes that did not reach a coordinator.
    pub fn restore_changes(&self, old: Changes) {
        let mut inner = lock(&self.inner);
        for blob in old.added {
            if inner.entries.contains_key(&blob) {
                inner.changes.added.insert(blob);
            }
        }
        for blob in old.dropped {
            if !inner.entries.contains_key(&blob) {
                inner.changes.dropped.insert(blob);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(name: &str, limit: u64) -> (Arc<Store>, PathBuf) {
        let dir = std::env::temp_dir().join(format!("nebula-store-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = Store::open_keeping(&dir, limit, Duration::ZERO).unwrap();
        (Arc::new(store), dir)
    }

    fn put(store: &Store, bytes: &[u8]) -> BlobId {
        let id = BlobId::of(bytes);
        store.put_chunk(id, 0, bytes.len() as u64, bytes).unwrap();
        id
    }

    #[test]
    fn the_oldest_unpinned_blob_goes_first() {
        let (store, dir) = store("lru", 25);
        let a = put(&store, &[1; 10]);
        let b = put(&store, &[2; 10]);
        let pin = store.pin(a);
        let c = put(&store, &[3; 10]);
        assert!(store.has(a) && store.has(c) && !store.has(b));
        let changes = store.take_changes();
        assert!(changes.dropped.contains(&b) && changes.added.contains(&c));
        drop(pin);
        store.get(a);
        let d = put(&store, &[4; 10]);
        assert!(store.has(a) && store.has(d) && !store.has(c));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn what_was_just_asked_for_stays_until_twice_the_limit() {
        let dir = std::env::temp_dir().join(format!("nebula-store-keep-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = Arc::new(Store::open_keeping(&dir, 25, KEEP).unwrap());
        let first: Vec<_> = (1..=5).map(|n| put(&store, &[n; 10])).collect();
        assert!(first.iter().all(|&blob| store.has(blob)));
        let sixth = put(&store, &[6; 10]);
        assert!(!store.has(first[0]) && store.has(first[1]) && store.has(sixth));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wrong_bytes_never_become_a_blob() {
        let (store, dir) = store("wrong", 100);
        let id = BlobId::of(b"right");
        assert!(store.put_chunk(id, 0, 5, b"wrong").is_err());
        assert!(!store.has(id));
        assert!(store.put_chunk(id, 3, 5, b"ht").is_err());
        store.put_chunk(id, 0, 5, b"rig").unwrap();
        store.put_chunk(id, 0, 5, b"rig").unwrap();
        store.put_chunk(id, 3, 5, b"ht").unwrap();
        assert_eq!(store.read(id, 2).unwrap(), (5, b"ght".to_vec()));
        assert!(store.put_chunk(id, 0, 500, b"x").is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_file_damaged_on_disk_is_dropped_after_a_restart() {
        let (first, dir) = store("damaged", 100);
        let id = put(&first, b"whole");
        drop(first);
        let file = dir.join("blobs").join(id.to_string());
        fs::remove_file(&file).unwrap();
        fs::write(&file, b"broken").unwrap();
        let second = Store::open(&dir, 100).unwrap();
        assert!(second.has(id));
        assert!(second.get(id).is_none() && !second.has(id));
        fs::remove_dir_all(dir).unwrap();
    }
}
