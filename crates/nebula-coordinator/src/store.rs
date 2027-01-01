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

use tokio::sync::Mutex as AsyncMutex;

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

/// Run disk work on a thread that may block. The caller waits for it, so what
/// raft asks to be written stays in the order it asked.
pub async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> io::Result<T> + Send + 'static,
) -> io::Result<T> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(io::Error::other)?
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

/// The format of what a coordinator saves. Raise it with any change to a type
/// that is written to the log or a snapshot: the encoding does not describe
/// itself, so data of another format cannot be read. The test
/// `the_saved_format_is_the_one_that_is_named` fails on such a change.
pub const DATA_FORMAT: u32 = 2;

/// Make `dir` ready for [`StateMachine::open`] and [`LogStore::open`]. Data of
/// another format is moved aside, and the group starts empty: builds, settings
/// and the plugin set are gone, and plugins have to be published again. Only
/// the newest such copy is kept.
pub fn prepare(dir: &Path) -> io::Result<()> {
    let marker = dir.join("format");
    let held = dir.join("snapshot").exists()
        || dir.join("vote").exists()
        || fs::read_dir(dir.join("log")).is_ok_and(|mut log| log.next().is_some());
    let named = match fs::read_to_string(&marker) {
        Ok(text) => text.trim().parse::<u32>().ok(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e),
    };
    let stale = held
        && match named {
            Some(named) => named != DATA_FORMAT,
            // Saved before formats were named: readable or not.
            None => {
                let read = StateMachine::open(dir, Arc::default())
                    .map(drop)
                    .and_then(|()| LogStore::open(dir).map(drop));
                match read {
                    Ok(()) => false,
                    Err(e) if e.kind() == io::ErrorKind::InvalidData => true,
                    Err(e) => return Err(e),
                }
            }
        };
    if stale {
        let aside = dir.with_extension("old");
        if aside.exists() {
            fs::remove_dir_all(&aside)?;
        }
        fs::rename(dir, &aside)?;
        tracing::warn!(
            "the saved data is of an older format that this version cannot read. It was moved to \
             {} and this coordinator starts empty: publish the plugins again",
            aside.display()
        );
    }
    fs::create_dir_all(dir)?;
    write_atomic(&marker, DATA_FORMAT.to_string().as_bytes())
}

/// What is in memory of the log. Raft writes one thing at a time, so the lock
/// is never held over disk work, only over changes to this.
struct Log {
    dir: PathBuf,
    /// Each entry with the size of its file.
    entries: BTreeMap<u64, (Entry<Types>, usize)>,
    bytes: usize,
    purged: Option<LogId<u64>>,
}

impl Log {
    /// Drop `indexes` from memory and return their files, in the same order.
    fn forget(&mut self, indexes: Vec<u64>) -> Vec<PathBuf> {
        for index in &indexes {
            if let Some((_, size)) = self.entries.remove(index) {
                self.bytes -= size;
            }
        }
        indexes
            .into_iter()
            .map(|i| entry_path(&self.dir, i))
            .collect()
    }
}

fn entry_path(dir: &Path, index: u64) -> PathBuf {
    dir.join("log").join(format!("{index:020}"))
}

fn remove_files(dir: &Path, files: Vec<PathBuf>) -> io::Result<()> {
    for file in files {
        fs::remove_file(file)?;
    }
    sync_dir(&dir.join("log"))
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
        let bytes = encode(vote);
        blocking(move || write_atomic(&path, &bytes))
            .await
            .map_err(write_error)
    }

    async fn read_vote(&mut self) -> Result<Option<Vote<u64>>, StoreError> {
        let path = lock(&self.0).dir.join("vote");
        blocking(move || read_file(&path))
            .await
            .map_err(|e| StorageIOError::read_vote(&e).into())
    }

    async fn append<I>(&mut self, entries: I, callback: LogFlushed<Types>) -> Result<(), StoreError>
    where
        I: IntoIterator<Item = Entry<Types>> + Send,
        I::IntoIter: Send,
    {
        let dir = lock(&self.0).dir.clone();
        let entries: Vec<Entry<Types>> = entries.into_iter().collect();
        let written = blocking(move || {
            let mut written = Vec::with_capacity(entries.len());
            for entry in entries {
                let bytes = encode(&entry);
                write_new(&entry_path(&dir, entry.log_id.index), &bytes)?;
                written.push((entry, bytes.len()));
            }
            sync_dir(&dir.join("log"))?;
            Ok(written)
        })
        .await
        .map_err(write_error)?;
        let mut log = lock(&self.0);
        for (entry, size) in written {
            log.bytes += size;
            if let Some((_, old)) = log.entries.insert(entry.log_id.index, (entry, size)) {
                log.bytes -= old;
            }
        }
        drop(log);
        callback.log_io_completed(Ok(()));
        Ok(())
    }

    async fn truncate(&mut self, log_id: LogId<u64>) -> Result<(), StoreError> {
        let (dir, files) = {
            let mut log = lock(&self.0);
            // Newest first, so that a crash leaves no hole.
            let gone = log
                .entries
                .range(log_id.index..)
                .map(|(&i, _)| i)
                .rev()
                .collect();
            (log.dir.clone(), log.forget(gone))
        };
        blocking(move || remove_files(&dir, files))
            .await
            .map_err(write_error)
    }

    async fn purge(&mut self, log_id: LogId<u64>) -> Result<(), StoreError> {
        let dir = lock(&self.0).dir.clone();
        // That it is purged is on disk before any entry goes.
        let path = dir.join("purged");
        let bytes = encode(&log_id);
        blocking(move || write_atomic(&path, &bytes))
            .await
            .map_err(write_error)?;
        let files = {
            let mut log = lock(&self.0);
            log.purged = Some(log_id);
            let gone = log
                .entries
                .range(..=log_id.index)
                .map(|(&i, _)| i)
                .collect();
            log.forget(gone)
        };
        blocking(move || remove_files(&dir, files))
            .await
            .map_err(write_error)
    }
}

type Saved = (SnapshotMeta<u64, BasicNode>, Vec<u8>);

pub struct StateMachine {
    dir: PathBuf,
    /// Shared with the node, which reads it.
    state: Arc<RwLock<State>>,
    applied: Option<LogId<u64>>,
    membership: StoredMembership<u64, BasicNode>,
    /// Held while the snapshot file is written, so that an older one never
    /// replaces a newer one.
    snapshot: Arc<AsyncMutex<Option<Saved>>>,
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
            machine.load(meta, decode(data)?);
        }
        machine.snapshot = Arc::new(AsyncMutex::new(saved));
        Ok(machine)
    }

    fn load(&mut self, meta: &SnapshotMeta<u64, BasicNode>, state: State) {
        *self.state.write().unwrap_or_else(PoisonError::into_inner) = state;
        self.applied = meta.last_log_id;
        self.membership = meta.last_membership.clone();
    }
}

pub struct SnapshotBuilder {
    dir: PathBuf,
    state: State,
    applied: Option<LogId<u64>>,
    membership: StoredMembership<u64, BasicNode>,
    snapshot: Arc<AsyncMutex<Option<Saved>>>,
}

fn as_snapshot((meta, data): Saved) -> Snapshot<Types> {
    Snapshot {
        meta,
        snapshot: Box::new(Cursor::new(data)),
    }
}

impl RaftSnapshotBuilder<Types> for SnapshotBuilder {
    async fn build_snapshot(&mut self) -> Result<Snapshot<Types>, StoreError> {
        let state = std::mem::take(&mut self.state);
        let last = self.applied.map_or(0, |id| id.index);
        let meta = SnapshotMeta {
            last_log_id: self.applied,
            last_membership: self.membership.clone(),
            snapshot_id: format!("{last}"),
        };
        let mut current = self.snapshot.clone().lock_owned().await;
        let path = self.dir.join("snapshot");
        let saved = blocking(move || {
            let saved = (meta, encode(&state));
            // One installed since the state was taken is newer.
            if current
                .as_ref()
                .is_none_or(|(m, _)| m.last_log_id <= saved.0.last_log_id)
            {
                write_atomic(&path, &encode(&saved))?;
                *current = Some(saved.clone());
            }
            Ok(saved)
        })
        .await
        .map_err(write_error)?;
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
        let mut current = self.snapshot.clone().lock_owned().await;
        let path = self.dir.join("snapshot");
        let state = blocking(move || {
            write_atomic(&path, &encode(&saved))?;
            let state = decode(&saved.1)?;
            *current = Some(saved);
            Ok(state)
        })
        .await
        .map_err(|e| StorageIOError::write_snapshot(Some(meta.signature()), &e))?;
        self.load(meta, state);
        Ok(())
    }

    async fn get_current_snapshot(&mut self) -> Result<Option<Snapshot<Types>>, StoreError> {
        Ok(self.snapshot.lock().await.clone().map(as_snapshot))
    }
}

#[cfg(test)]
mod format_tests {
    use super::*;

    #[test]
    fn data_of_another_format_is_set_aside() {
        let home = std::env::temp_dir().join(format!("nebula-format-{}", std::process::id()));
        let dir = home.join("raft");
        let _ = fs::remove_dir_all(&home);
        // A new folder is only marked.
        prepare(&dir).unwrap();
        assert!(!dir.with_extension("old").exists());
        // Data from before formats were named that cannot be read.
        fs::remove_file(dir.join("format")).unwrap();
        fs::write(dir.join("snapshot"), [1, 0xff, 0xff]).unwrap();
        prepare(&dir).unwrap();
        assert!(dir.with_extension("old").join("snapshot").exists());
        assert!(!dir.join("snapshot").exists());
        // Data that names another format.
        fs::write(dir.join("vote"), b"x").unwrap();
        fs::write(dir.join("format"), "1").unwrap();
        prepare(&dir).unwrap();
        assert!(dir.with_extension("old").join("vote").exists());
        assert!(!dir.join("vote").exists());
        fs::remove_dir_all(&home).unwrap();
    }
}

#[cfg(test)]
mod format_pin {
    use std::hash::{DefaultHasher, Hash, Hasher};

    use nebula_proto::wire::{Policy, Requirements, Submission};
    use nebula_proto::{BuildId, Graph, JobSpec, LaneKind};

    use super::*;
    use crate::state::{Command, State};

    /// What is saved, with every list and option filled, so that a field that
    /// is added, removed or changed changes these bytes.
    fn sample() -> (Vec<u8>, Vec<u8>) {
        let mut graph = Graph::new();
        graph
            .add(JobSpec::new("t", "k", LaneKind::Cpu))
            .expect("a job");
        let submission = Submission {
            build: BuildId(Default::default()),
            label: "l".into(),
            graph,
            inputs: vec![nebula_proto::BlobId::of(b"i")],
            requirements: vec![Requirements::default()],
            policy: Policy {
                only: vec!["a".into()],
                never: vec!["b".into()],
                priority: 1,
                fresh: true,
            },
        };
        let command = Command::Submit {
            submission: Box::new(submission),
            set: 0,
        };
        let mut state = State::default();
        let written = encode(&command);
        state.apply(1, command);
        (written, encode(&state))
    }

    #[test]
    fn the_saved_format_is_the_one_that_is_named() {
        let mut hash = DefaultHasher::new();
        sample().hash(&mut hash);
        assert_eq!(
            (DATA_FORMAT, hash.finish()),
            (2, 9687782115354571293),
            "what is saved has changed: raise DATA_FORMAT and put both here"
        );
    }
}
