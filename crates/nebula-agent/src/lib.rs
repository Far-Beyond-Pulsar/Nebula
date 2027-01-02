//! The part of a Nebula cluster that runs jobs, one to a machine.
//!
//! An agent dials the coordinators and asks for work in its heartbeats. It
//! keeps the blobs it has seen in a store on disk, which it serves to clients
//! and other agents, syncs the cluster's plugin sets, and runs each job in a
//! builder host process (see [`nebula_proto::host`]) or with a [`Builtin`] that
//! needs no plugin.

mod blobs;
mod builtin;
mod host;
mod jobs;
mod link;
mod load;
mod machine;
mod sets;
mod store;

use std::collections::HashMap;
use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use nebula_net::sign::Public;
use nebula_net::{Cluster, Keys};
use nebula_proto::wire::MachineLoad;
use nebula_proto::wire::{Gpu, Role};
use tokio::net::TcpListener;

pub use builtin::{Builtin, BuiltinJob};
pub use machine::{low_priority, toolchains};

/// How an agent is set up. Nothing here can be changed by the cluster.
pub struct Config {
    /// Unique in the cluster.
    pub name: String,
    /// Every coordinator's address.
    pub coordinators: Vec<String>,
    /// The cluster key is required. With the submit and administrator keys,
    /// clients can also reach the blob store.
    pub keys: Keys,
    pub data_dir: PathBuf,
    /// The most bytes of blobs kept, apart from those of running jobs.
    pub blob_limit: u64,
    /// A blob asked for this recently is not removed until the store is at
    /// twice its limit.
    pub blob_keep: Duration,
    /// The most bytes of synced plugin sets kept.
    pub set_limit: u64,
    pub blob_listen: String,
    /// Where others reach `blob_listen`; by default the host name and port.
    pub advertise: Option<String>,
    pub cpu_lanes: u32,
    pub gpus: Vec<Gpu>,
    /// The builder host program. Without one only builtins run.
    pub host: Option<PathBuf>,
    pub public_key: Option<Public>,
    /// Refuse unsigned plugins whatever the cluster's settings say.
    pub require_signed: bool,
    /// The agent takes no new work while this file exists.
    pub pause_file: Option<PathBuf>,
    /// The agent takes no new work while less memory than this is free.
    pub min_free_memory: u64,
    pub builtins: Vec<Arc<dyn Builtin>>,
    /// The most log lines one job reports.
    pub max_log_lines: u32,
    /// How long running jobs get to finish when the agent is asked to stop.
    pub drain: Duration,
}

impl Config {
    /// A configuration with the usual limits, for one CPU lane.
    pub fn new(name: String, coordinators: Vec<String>, keys: Keys, data_dir: PathBuf) -> Self {
        Self {
            name,
            coordinators,
            keys,
            data_dir,
            blob_limit: 10 << 30,
            blob_keep: store::KEEP,
            set_limit: 4 << 30,
            blob_listen: "0.0.0.0:7450".into(),
            advertise: None,
            cpu_lanes: 1,
            gpus: Vec::new(),
            host: None,
            public_key: None,
            require_signed: false,
            pause_file: None,
            min_free_memory: 256 << 20,
            builtins: Vec::new(),
            max_log_lines: 10_000,
            drain: Duration::from_secs(8),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("the agent needs the cluster key")]
    NoClusterKey,
    #[error("the builder host: {0}")]
    Host(String),
}

/// What every task of a running agent reaches.
struct Shared {
    config: Config,
    cluster: Cluster,
    store: Arc<store::Store>,
    blobs: blobs::Fetcher,
    sets: sets::Sets,
    hosts: host::Hosts,
    /// What the builder host says it is.
    host_version: Option<String>,
    jobs: Mutex<HashMap<jobs::Key, jobs::Job>>,
    outbox: link::Outbox,
    /// Set when a leader does not know this agent.
    register_needed: AtomicBool,
    draining: AtomicBool,
    /// Names job folders.
    next_job: AtomicU64,
    toolchains: Vec<String>,
    /// The machine's load as last measured.
    load: Arc<Mutex<MachineLoad>>,
}

/// A lock that a panic elsewhere does not break.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Run an agent until `stop` completes, then let its jobs finish for at most
/// [`Config::drain`].
pub async fn run(mut config: Config, stop: impl Future<Output = ()>) -> Result<(), Error> {
    let cluster_key = config.keys.cluster.clone().ok_or(Error::NoClusterKey)?;
    let listener = TcpListener::bind(&config.blob_listen).await?;
    let port = listener.local_addr()?.port();
    let advertise = match config.advertise.clone() {
        Some(address) => address,
        None => {
            let ip = listener.local_addr()?.ip();
            if ip.is_unspecified() {
                format!("{}:{port}", machine::host_name())
            } else {
                format!("{ip}:{port}")
            }
        }
    };
    config.advertise = Some(advertise.clone());
    // The host is started in the plugin folder's parent, so make paths whole.
    std::fs::create_dir_all(&config.data_dir)?;
    config.data_dir = std::path::absolute(&config.data_dir)?;

    let store = Arc::new(store::Store::open_keeping(
        &config.data_dir,
        config.blob_limit,
        config.blob_keep,
    )?);
    // Job folders and synced sets do not outlive the agent.
    let jobs_dir = config.data_dir.join("jobs");
    remove_dir(&jobs_dir)?;
    std::fs::create_dir_all(&jobs_dir)?;
    let sets = sets::Sets::open(config.data_dir.join("sets"))?;
    let hosts = host::Hosts::new(
        config.host.clone(),
        config.cpu_lanes as usize + config.gpus.len(),
    );
    let host_version = match &config.host {
        Some(_) => Some(hosts.probe(sets.empty_dir()).await.map_err(Error::Host)?),
        None => None,
    };
    let load = load::watch(&config.data_dir);
    let shared = Arc::new(Shared {
        load,
        cluster: Cluster::new(
            config.coordinators.clone(),
            Role::Agent,
            cluster_key.clone(),
        ),
        blobs: blobs::Fetcher::new(store.clone(), cluster_key, advertise),
        store: store.clone(),
        sets,
        hosts,
        host_version,
        jobs: Mutex::default(),
        outbox: link::Outbox::default(),
        register_needed: AtomicBool::new(true),
        draining: AtomicBool::new(false),
        next_job: AtomicU64::new(0),
        toolchains: machine::toolchains(),
        config,
    });

    let server = tokio::spawn(nebula_net::serve(
        listener,
        shared.config.keys.clone(),
        Arc::new(blobs::Server(store)),
    ));
    let mut link = tokio::spawn(link::run(shared.clone()));
    let finished = tokio::select! {
        finished = &mut link => Some(finished),
        () = stop => None,
    };
    if finished.is_none() {
        shared.draining.store(true, Ordering::SeqCst);
        shared.outbox.poke();
        // The link ends by itself once nothing is left to deliver.
        if tokio::time::timeout(shared.config.drain, &mut link)
            .await
            .is_err()
        {
            link.abort();
        }
    }
    jobs::stop_all(&shared);
    // Builtins notice and end what they started.
    tokio::time::sleep(Duration::from_millis(50)).await;
    if finished.is_none() {
        link::goodbye(&shared).await;
    }
    shared.hosts.clear();
    server.abort();
    Ok(())
}

/// Remove a folder and what is in it, if it is there.
fn remove_dir(path: &std::path::Path) -> std::io::Result<()> {
    match std::fs::remove_dir_all(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}
