//! The plugin sets an agent has synced, each in a folder of its own.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nebula_proto::wire::RefusedPlugin;
use nebula_proto::{PluginEntry, PluginFile, SetInfo};
use tokio::sync::watch;

use crate::{lock, Shared};

/// How soon a set that failed to sync is tried again.
const RETRY_AFTER: Duration = Duration::from_secs(2);

enum State {
    Syncing,
    Ready {
        dir: PathBuf,
        size: u64,
        /// Its signatures were checked.
        verified: bool,
        /// The plugins left out of the folder.
        refused: Vec<RefusedPlugin>,
    },
    Failed {
        error: String,
        at: Instant,
    },
}

pub(crate) struct Sets {
    root: PathBuf,
    empty: PathBuf,
    next_dir: AtomicU64,
    states: Mutex<HashMap<u64, State>>,
    changed: watch::Sender<()>,
}

/// What a heartbeat says about the sets.
pub(crate) struct Report {
    pub ready_set: u64,
    pub sync_error: Option<String>,
    pub held_sets: Vec<u64>,
    pub refused: Vec<RefusedPlugin>,
}

impl Sets {
    pub fn open(root: PathBuf) -> std::io::Result<Self> {
        crate::remove_dir(&root)?;
        let empty = root.join("empty");
        fs::create_dir_all(&empty)?;
        Ok(Self {
            root,
            empty,
            next_dir: AtomicU64::new(0),
            states: Mutex::default(),
            changed: watch::Sender::new(()),
        })
    }

    /// A plugin folder with nothing in it.
    pub fn empty_dir(&self) -> &Path {
        &self.empty
    }

    /// The folder of a set, once its sync is over.
    pub async fn dir(&self, number: u64) -> Result<PathBuf, String> {
        let mut changed = self.changed.subscribe();
        loop {
            match lock(&self.states).get(&number) {
                Some(State::Ready { dir, .. }) => return Ok(dir.clone()),
                Some(State::Failed { error, .. }) => {
                    return Err(format!("plugin set {number} is not synced: {error}"));
                }
                Some(State::Syncing) => {}
                None => return Err(format!("plugin set {number} is not held here")),
            }
            changed.changed().await.map_err(|e| e.to_string())?;
        }
    }

    pub fn report(&self, current: u64) -> Report {
        let states = lock(&self.states);
        let mut held_sets: Vec<u64> = states
            .iter()
            .filter(|(_, state)| matches!(state, State::Ready { .. }))
            .map(|(&number, _)| number)
            .collect();
        held_sets.sort_unstable();
        let ready_set = if held_sets.contains(&current) {
            current
        } else {
            held_sets.last().copied().unwrap_or(0)
        };
        let sync_error = match states.get(&current) {
            Some(State::Failed { error, .. }) => Some(error.clone()),
            _ => None,
        };
        let refused = held_sets
            .iter()
            .filter_map(|number| match states.get(number) {
                Some(State::Ready { refused, .. }) => Some(refused),
                _ => None,
            })
            .flatten()
            .cloned()
            .collect();
        Report {
            refused,
            ready_set,
            sync_error,
            held_sets,
        }
    }

    fn remove(&self, shared: &Shared, number: u64) {
        shared.hosts.forget(number);
        if let Some(State::Ready { dir, .. }) = lock(&self.states).remove(&number) {
            let _ = fs::remove_dir_all(dir);
        }
    }

    /// Drop the sets no build needs, apart from those running jobs use.
    pub fn forget(&self, shared: &Shared, numbers: &[u64], in_use: &HashSet<u64>) {
        for &number in numbers {
            if !in_use.contains(&number) {
                self.remove(shared, number);
            }
        }
    }

    /// Remove the oldest sets until they fit the limit.
    fn trim(&self, shared: &Shared, keep: u64) {
        let in_use = crate::jobs::sets_in_use(shared);
        loop {
            let oldest = {
                let states = lock(&self.states);
                let ready = states.iter().filter_map(|(&number, state)| match state {
                    State::Ready { size, .. } => Some((number, *size)),
                    _ => None,
                });
                if ready.clone().map(|(_, size)| size).sum::<u64>() <= shared.config.set_limit {
                    return;
                }
                ready
                    .map(|(number, _)| number)
                    .filter(|number| *number != keep && !in_use.contains(number))
                    .min()
            };
            let Some(oldest) = oldest else { return };
            self.remove(shared, oldest);
        }
    }
}

/// Start syncing `info`, unless it is synced or being synced.
pub(crate) fn request(shared: &Arc<Shared>, info: SetInfo) {
    let require = shared.config.require_signed || info.settings.require_signed_plugins;
    let number = info.number;
    let old = {
        let mut states = lock(&shared.sets.states);
        match states.get(&number) {
            Some(State::Syncing) => return,
            Some(State::Ready { verified, .. }) if *verified || !require => return,
            Some(State::Failed { at, .. }) if at.elapsed() < RETRY_AFTER => return,
            _ => states.insert(number, State::Syncing),
        }
    };
    if let Some(State::Ready { dir, .. }) = old {
        shared.hosts.forget(number);
        let _ = fs::remove_dir_all(dir);
    }
    let shared = shared.clone();
    tokio::spawn(async move {
        let sets = &shared.sets;
        let n = sets.next_dir.fetch_add(1, Ordering::Relaxed);
        let dir = sets.root.join(format!("{number}-{n}"));
        let state = match sync(&shared, &info, require, &dir).await {
            Ok((size, refused)) => {
                if refused.iter().any(|r| r.retrying) {
                    tokio::spawn(fetch_again(
                        shared.clone(),
                        info.clone(),
                        require,
                        dir.clone(),
                    ));
                }
                State::Ready {
                    dir,
                    size,
                    verified: require,
                    refused,
                }
            }
            Err(error) => {
                tracing::warn!("plugin set {number}: {error}");
                let _ = fs::remove_dir_all(&dir);
                State::Failed {
                    error,
                    at: Instant::now(),
                }
            }
        };
        lock(&sets.states).insert(number, state);
        sets.trim(&shared, number);
        sets.changed.send_replace(());
        shared.outbox.poke();
    });
}

/// Whether a plugin file's name stays inside the folder it is put in.
fn plain_name(name: &str) -> bool {
    let mut parts = Path::new(name).components();
    matches!(parts.next(), Some(Component::Normal(part)) if part == name) && parts.next().is_none()
}

/// This platform's files of `plugin`, or why the plugin is refused.
fn accept<'a>(
    shared: &Shared,
    plugin: &'a PluginEntry,
    require: bool,
    names: &HashSet<&str>,
) -> Result<Vec<&'a PluginFile>, String> {
    let platform = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    let mut files: Vec<&PluginFile> = Vec::new();
    for (index, file) in plugin.files.iter().enumerate() {
        if file.platform != platform {
            continue;
        }
        let name = &file.name;
        let Some(host_version) = &shared.host_version else {
            return Err("this agent has no builder host".into());
        };
        if plugin.host_version != *host_version {
            return Err(format!(
                "{name} was built for host {}, not {host_version}",
                plugin.host_version
            ));
        }
        if require {
            let Some(key) = &shared.config.public_key else {
                return Err("signed plugins are required and this agent has no public key".into());
            };
            if !key.verify(plugin, index) {
                return Err(format!("{name} is not signed by this agent's key"));
            }
        }
        if !plain_name(name)
            || names.contains(name.as_str())
            || files.iter().any(|other| other.name == *name)
        {
            return Err(format!("{name} has a name that cannot be used"));
        }
        files.push(file);
    }
    Ok(files)
}

/// Put this platform's files of the plugins of `info` that are accepted into
/// `dir`, which is what the host is given. Returns their size and the plugins
/// refused.
async fn sync(
    shared: &Shared,
    info: &SetInfo,
    require: bool,
    dir: &Path,
) -> Result<(u64, Vec<RefusedPlugin>), String> {
    let mut names = HashSet::new();
    let mut files = Vec::new();
    let mut refused = Vec::new();
    let mut size = 0u64;
    for plugin in &info.plugins {
        match accept(shared, plugin, require, &names) {
            Ok(accepted) => {
                for file in accepted {
                    names.insert(file.name.as_str());
                    size = size.saturating_add(file.size);
                    files.push(file);
                }
            }
            Err(reason) => {
                tracing::warn!(
                    "plugin set {}: refusing plugin {} {}: {reason}",
                    info.number,
                    plugin.id,
                    plugin.version
                );
                refused.push(RefusedPlugin {
                    set: info.number,
                    id: plugin.id.clone(),
                    version: plugin.version.clone(),
                    reason,
                    retrying: false,
                });
            }
        }
    }
    if size > shared.config.set_limit {
        return Err(format!(
            "the set's {size} bytes are over this agent's limit"
        ));
    }
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    for plugin in &info.plugins {
        let mine = |file: &&PluginFile| files.iter().any(|f| std::ptr::eq(*f, *file));
        let files: Vec<&PluginFile> = plugin.files.iter().filter(mine).collect();
        if let Err(reason) = install(shared, &files, dir).await {
            tracing::warn!(
                "plugin set {}: plugin {} {} is left out for now: {reason}",
                info.number,
                plugin.id,
                plugin.version
            );
            refused.push(RefusedPlugin {
                set: info.number,
                id: plugin.id.clone(),
                version: plugin.version.clone(),
                reason: format!("{reason} (trying again)"),
                retrying: true,
            });
        }
    }
    Ok((size, refused))
}

/// Put the files of one plugin into `dir`, all of them or none.
async fn install(shared: &Shared, files: &[&PluginFile], dir: &Path) -> Result<(), String> {
    let mut pins = Vec::new();
    let mut fetched = Vec::new();
    for file in files {
        pins.push(shared.store.pin(file.blob));
        let from = shared
            .blobs
            .fetch(&shared.cluster, file.blob, &[])
            .await
            .map_err(|e| e.message)?;
        fetched.push((from, dir.join(&file.name)));
    }
    for (from, to) in fetched {
        if fs::hard_link(&from, &to).is_err() {
            fs::copy(&from, &to).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Go on fetching the plugins of a synced set that could not be, for as long
/// as the set is kept in `dir`.
async fn fetch_again(shared: Arc<Shared>, info: SetInfo, require: bool, dir: PathBuf) {
    loop {
        tokio::time::sleep(RETRY_AFTER).await;
        let waiting: Vec<(String, String)> = match lock(&shared.sets.states).get(&info.number) {
            Some(State::Ready {
                dir: held, refused, ..
            }) if *held == dir => refused
                .iter()
                .filter(|r| r.retrying)
                .map(|r| (r.id.clone(), r.version.clone()))
                .collect(),
            _ => return,
        };
        if waiting.is_empty() {
            return;
        }
        for (id, version) in waiting {
            let plugin = info
                .plugins
                .iter()
                .find(|p| p.id == id && p.version == version);
            // It was accepted the first time, so this gives the same files.
            let accepted = plugin.map(|p| accept(&shared, p, require, &HashSet::new()));
            let Some(Ok(files)) = accepted else { continue };
            if install(&shared, &files, &dir).await.is_err() {
                continue;
            }
            if let Some(State::Ready {
                dir: held, refused, ..
            }) = lock(&shared.sets.states).get_mut(&info.number)
            {
                if *held == dir {
                    refused.retain(|r| r.id != id || r.version != version);
                }
            }
            // Idle hosts started without it.
            shared.hosts.forget(info.number);
            shared.outbox.poke();
        }
    }
}
