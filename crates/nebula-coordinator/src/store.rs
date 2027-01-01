//! The Raft log, vote and snapshot on disk. Every file is written beside its
//! place and renamed over it. The log holds one file for each entry; snapshots
//! let it be purged, which bounds it.

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::fs::{self, File};
use std::io::{self, Cursor, Write};
use std::ops::RangeBounds;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

use openraft::storage::{LogFlushed, RaftLogStorage, RaftStateMachine};
use openraft::{
    BasicNode, Entry, EntryPayload, LogId, LogState, RaftLogReader, RaftSnapshotBuilder, Snapshot,
    SnapshotMeta, StorageError, StorageIOError, StoredMembership, Vote,
};
use serde::de::DeserializeOwned;

use crate::codec::{decode, encode};
use crate::raft::Types;
use crate::state::{Applied, State};

type StoreError = StorageError<u64>;

/// Lock, whatever happened to whoever held it last.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn write_error(error: io::Error) -> StoreError {
    StorageIOError::write(&error).into()
}

fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let temporary = path.with_extension("tmp");
    let mut file = File::create(&temporary)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::rename(temporary, path)
}

/// Make renames and removals in `dir` last.
fn sync_dir(dir: &Path) -> io::Result<()> {
    if cfg!(unix) {
        File::open(dir)?.sync_all()?;
    }
    Ok(())
}

/// Replace the file at `path` with `bytes`, all or nothing.
fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_new(path, bytes)?;
    path.parent().map_or(Ok(()), sync_dir)
}

fn read_file<T: DeserializeOwned>(path: &Path) -> io::Result<Option<T>> {
    match fs::read(path) {
        Ok(bytes) => decode(&bytes).map(Some),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

struct Log {
    dir: PathBuf,
    /// Each entry with the size of its file.
    entries: BTreeMap<u64, (Entry<Types>, usize)>,
    bytes: usize,
    purged: Option<LogId<u64>>,
}

impl Log {
    fn path(&self, index: u64) -> PathBuf {
        self.dir.join("log").join(format!("{index:020}"))
    }

    fn remove(&mut self, indexes: Vec<u64>) -> io::Result<()> {
        for index in indexes {
            fs::remove_file(self.path(index))?;
            if let Some((_, size)) = self.entries.remove(&index) {
                self.bytes -= size;
            }
        }
        sync_dir(&self.dir.join("log"))
    }
}

#[derive(Clone)]
pub struct LogStore(Arc<Mutex<Log>>);

impl LogStore {
    pub fn open(dir: &Path) -> io::Result<Self> {
        let mut log = Log {
            dir: dir.to_path_buf(),
            entries: BTreeMap::new(),
            bytes: 0,
            purged: read_file(&dir.join("purged"))?,
        };
        fs::create_dir_all(dir.join("log"))?;
        for file in fs::read_dir(dir.join("log"))? {
            let path = file?.path();
            if path.extension().is_some() {
                // A write that did not finish.
                fs::remove_file(path)?;
                continue;
            }
            let bytes = fs::read(&path)?;
            let entry: Entry<Types> = decode(&bytes)?;
            log.bytes += bytes.len();
            log.entries.insert(entry.log_id.index, (entry, bytes.len()));
        }
        Ok(Self(Arc::new(Mutex::new(log))))
    }

    /// The bytes the log takes on disk.
    pub fn bytes(&self) -> usize {
        lock(&self.0).bytes
    }
}

impl RaftLogReader<Types> for LogStore {
    async fn try_get_log_entries<R: RangeBounds<u64> + Clone + Debug + Send>(
        &mut self,
        range: R,
    ) -> Result<Vec<Entry<Types>>, StoreError> {
        let log = lock(&self.0);
        Ok(log.entries.range(range).map(|(_, e)| e.0.clone()).collect())
    }
}

impl RaftLogStorage<Types> for LogStore {
    type LogReader = Self;

    async fn get_log_state(&mut self) -> Result<LogState<Types>, StoreError> {
        let log = lock(&self.0);
        let last = log.entries.values().next_back().map(|(e, _)| e.log_id);
        Ok(LogState {
            last_purged_log_id: log.purged,
            last_log_id: last.or(log.purged),
        })
    }

    async fn get_log_reader(&mut self) -> Self::LogReader {
        self.clone()
    }

    async fn save_vote(&mut self, vote: &Vote<u64>) -> Result<(), StoreError> {
        let path = lock(&self.0).dir.join("vote");
        write_atomic(&path, &encode(vote)).map_err(write_error)
    }

    async fn read_vote(&mut self) -> Result<Option<Vote<u64>>, StoreError> {
        let path = lock(&self.0).dir.join("vote");
        read_file(&path).map_err(|e| StorageIOError::read_vote(&e).into())
    }

    async fn append<I>(&mut self, entries: I, callback: LogFlushed<Types>) -> Result<(), StoreError>
    where
        I: IntoIterator<Item = Entry<Types>> + Send,
        I::IntoIter: Send,
    {
        let mut log = lock(&self.0);
        for entry in entries {
            let bytes = encode(&entry);
            let index = entry.log_id.index;
            write_new(&log.path(index), &bytes).map_err(write_error)?;
            log.bytes += bytes.len();
            if let Some((_, old)) = log.entries.insert(index, (entry, bytes.len())) {
                log.bytes -= old;
            }
        }
        sync_dir(&log.dir.join("log")).map_err(write_error)?;
        callback.log_io_completed(Ok(()));
        Ok(())
    }

    async fn truncate(&mut self, log_id: LogId<u64>) -> Result<(), StoreError> {
        let mut log = lock(&self.0);
        // Newest first, so that a crash leaves no hole.
        let gone = log
            .entries
            .range(log_id.index..)
            .map(|(&i, _)| i)
            .rev()
            .collect();
        log.remove(gone).map_err(write_error)
    }

    async fn purge(&mut self, log_id: LogId<u64>) -> Result<(), StoreError> {
        let mut log = lock(&self.0);
        write_atomic(&log.dir.join("purged"), &encode(&log_id)).map_err(write_error)?;
        log.purged = Some(log_id);
        let gone = log
            .entries
            .range(..=log_id.index)
            .map(|(&i, _)| i)
            .collect();
        log.remove(gone).map_err(write_error)
    }
}

type Saved = (SnapshotMeta<u64, BasicNode>, Vec<u8>);

pub struct StateMachine {
    dir: PathBuf,
    /// Shared with the node, which reads it.
    state: Arc<RwLock<State>>,
    applied: Option<LogId<u64>>,
    membership: StoredMembership<u64, BasicNode>,
    snapshot: Arc<Mutex<Option<Saved>>>,
}

impl StateMachine {
    /// Open the state the last snapshot in `dir` holds; the log is applied to
    /// it again.
    pub fn open(dir: &Path, state: Arc<RwLock<State>>) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        let saved: Option<Saved> = read_file(&dir.join("snapshot"))?;
        let mut machine = Self {
            dir: dir.to_path_buf(),
            state,
            applied: None,
            membership: StoredMembership::default(),
            snapshot: Arc::default(),
        };
        if let Some((meta, data)) = &saved {
            machine.load(meta, data)?;
        }
        *lock(&machine.snapshot) = saved;
        Ok(machine)
    }

    fn load(&mut self, meta: &SnapshotMeta<u64, BasicNode>, data: &[u8]) -> io::Result<()> {
        let state = decode(data)?;
        *self.state.write().unwrap_or_else(PoisonError::into_inner) = state;
        self.applied = meta.last_log_id;
        self.membership = meta.last_membership.clone();
        Ok(())
    }
}

pub struct SnapshotBuilder {
    dir: PathBuf,
    state: State,
    applied: Option<LogId<u64>>,
    membership: StoredMembership<u64, BasicNode>,
    snapshot: Arc<Mutex<Option<Saved>>>,
}

fn as_snapshot((meta, data): Saved) -> Snapshot<Types> {
    Snapshot {
        meta,
        snapshot: Box::new(Cursor::new(data)),
    }
}

impl RaftSnapshotBuilder<Types> for SnapshotBuilder {
    async fn build_snapshot(&mut self) -> Result<Snapshot<Types>, StoreError> {
        let data = encode(&self.state);
        let last = self.applied.map_or(0, |id| id.index);
        let saved = (
            SnapshotMeta {
                last_log_id: self.applied,
                last_membership: self.membership.clone(),
                snapshot_id: format!("{last}"),
            },
            data,
        );
        let mut current = lock(&self.snapshot);
        // One installed while this was built is newer.
        if current
            .as_ref()
            .is_none_or(|(m, _)| m.last_log_id <= self.applied)
        {
            write_atomic(&self.dir.join("snapshot"), &encode(&saved)).map_err(write_error)?;
            *current = Some(saved.clone());
        }
        Ok(as_snapshot(saved))
    }
}

impl RaftStateMachine<Types> for StateMachine {
    type SnapshotBuilder = SnapshotBuilder;

    async fn applied_state(
        &mut self,
    ) -> Result<(Option<LogId<u64>>, StoredMembership<u64, BasicNode>), StoreError> {
        Ok((self.applied, self.membership.clone()))
    }

    async fn apply<I>(&mut self, entries: I) -> Result<Vec<Applied>, StoreError>
    where
        I: IntoIterator<Item = Entry<Types>> + Send,
        I::IntoIter: Send,
    {
        let mut replies = Vec::new();
        let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
        for entry in entries {
            self.applied = Some(entry.log_id);
            replies.push(match entry.payload {
                EntryPayload::Blank => Applied::Done,
                EntryPayload::Normal(command) => state.apply(entry.log_id.leader_id.term, command),
                EntryPayload::Membership(membership) => {
                    self.membership = StoredMembership::new(Some(entry.log_id), membership);
                    Applied::Done
                }
            });
        }
        Ok(replies)
    }

    async fn get_snapshot_builder(&mut self) -> Self::SnapshotBuilder {
        SnapshotBuilder {
            dir: self.dir.clone(),
            state: self
                .state
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .clone(),
            applied: self.applied,
            membership: self.membership.clone(),
            snapshot: self.snapshot.clone(),
        }
    }

    async fn begin_receiving_snapshot(&mut self) -> Result<Box<Cursor<Vec<u8>>>, StoreError> {
        Ok(Box::default())
    }

    async fn install_snapshot(
        &mut self,
        meta: &SnapshotMeta<u64, BasicNode>,
        snapshot: Box<Cursor<Vec<u8>>>,
    ) -> Result<(), StoreError> {
        let saved = (meta.clone(), snapshot.into_inner());
        write_atomic(&self.dir.join("snapshot"), &encode(&saved)).map_err(write_error)?;
        self.load(meta, &saved.1)
            .map_err(|e| StorageIOError::read_snapshot(Some(meta.signature()), &e))?;
        *lock(&self.snapshot) = Some(saved);
        Ok(())
    }

    async fn get_current_snapshot(&mut self) -> Result<Option<Snapshot<Types>>, StoreError> {
        Ok(lock(&self.snapshot).clone().map(as_snapshot))
    }
}
