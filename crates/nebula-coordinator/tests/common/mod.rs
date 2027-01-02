//! Coordinators on localhost, with agents and clients that speak the protocol
//! and do no real work.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nebula_coordinator::{Config, Coordinator, Place};
use nebula_net::{Cluster, Conn, Key, Keys};
use nebula_proto::wire::{
    AgentEvent, AgentInfo, Heartbeat, JobResult, Lease, Orders, Request, Response, Role, Submission,
};
use nebula_proto::{
    BlobId, BuildId, BuilderRef, EventKind, Graph, JobId, JobSpec, LaneKind, Outcome,
};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

pub const PATIENCE: Duration = Duration::from_secs(30);

pub fn keys() -> Keys {
    Keys {
        cluster: Some(Key::generate()),
        submit: Some(Key::generate()),
        admin: Some(Key::generate()),
    }
}

/// One group of coordinators: a cluster of its own, a cell, or the root.
pub struct Group {
    pub keys: Keys,
    pub peers: BTreeMap<u64, String>,
    dir: PathBuf,
    snapshot_every: u64,
    cell: String,
    place: Place,
    pub nodes: BTreeMap<u64, Coordinator>,
}

impl Group {
    pub async fn start(
        keys: Keys,
        size: u64,
        place: Place,
        cell: &str,
        snapshot_every: u64,
    ) -> Self {
        let mut listeners = Vec::new();
        for id in 1..=size {
            listeners.push((id, TcpListener::bind("127.0.0.1:0").await.unwrap()));
        }
        let mut group = Self {
            keys,
            peers: listeners
                .iter()
                .map(|(id, l)| (*id, l.local_addr().unwrap().to_string()))
                .collect(),
            dir: std::env::temp_dir().join(format!("nebula-test-{}", BuildId::new())),
            snapshot_every,
            cell: cell.into(),
            place,
            nodes: BTreeMap::new(),
        };
        for (id, listener) in listeners {
            group.run(id, listener).await;
        }
        group
    }

    async fn run(&mut self, id: u64, listener: TcpListener) {
        let mut config = Config::new(
            id,
            self.peers.clone(),
            self.dir.join(id.to_string()),
            self.keys.clone(),
        );
        config.heartbeat_ms = 100;
        config.election_min_ms = 500;
        config.election_max_ms = 1_000;
        config.snapshot_every = self.snapshot_every;
        config.sched.lost_after_ms = 2_000;
        config.sched.grace_ms = 1_000;
        config.sched.memory_floor = 0;
        config.cell = Some(self.cell.clone());
        config.place = self.place.clone();
        config.report_ms = 100;
        config.down_after_ms = 4_000;
        let node = Coordinator::start(config, listener).await.unwrap();
        self.nodes.insert(id, node);
    }

    pub async fn restart(&mut self, id: u64) {
        let listener = TcpListener::bind(&self.peers[&id]).await.unwrap();
        self.run(id, listener).await;
    }

    pub async fn stop(&mut self, id: u64) {
        self.nodes.remove(&id).unwrap().shutdown().await;
    }

    pub async fn leader(&self) -> u64 {
        let until = Instant::now() + PATIENCE;
        loop {
            if let Some((&id, _)) = self.nodes.iter().find(|(_, n)| n.is_leader()) {
                return id;
            }
            assert!(Instant::now() < until, "no leader");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    pub fn addrs(&self) -> Vec<String> {
        self.peers.values().cloned().collect()
    }

    pub fn client(&self) -> Cluster {
        let key = self.keys.submit.clone().unwrap();
        Cluster::new(self.addrs(), Role::Client, key)
    }

    pub fn admin(&self) -> Cluster {
        let key = self.keys.admin.clone().unwrap();
        Cluster::new(self.addrs(), Role::Admin, key)
    }

    /// One request to one coordinator, without following redirects.
    pub async fn ask(&self, id: u64, request: &Request) -> Response {
        let key = self.keys.submit.clone().unwrap();
        let mut conn = Conn::connect(&self.peers[&id], Role::Client, &key)
            .await
            .unwrap();
        Cluster::exchange(&mut conn, request).await.unwrap()
    }

    pub async fn end(mut self) {
        #[expect(
            clippy::needless_collect,
            reason = "stopping a node removes it from the map"
        )]
        for id in self.nodes.keys().copied().collect::<Vec<_>>() {
            self.stop(id).await;
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[derive(Default)]
pub struct Seen {
    pub blobs: HashSet<BlobId>,
    pub added: Vec<BlobId>,
    pub running: Vec<Lease>,
    /// How many times each job was started here.
    pub runs: HashMap<(BuildId, JobId), u32>,
    pub cancelled: Vec<(BuildId, JobId)>,
    pub copies: Vec<BlobId>,
    pub ready_set: u64,
    pub held_sets: Vec<u64>,
    /// Where the leases said their inputs are.
    pub sources: HashSet<String>,
    /// Ignore orders to copy blobs.
    pub no_copies: bool,
    pub dead: bool,
    /// Lines to send with the next heartbeat.
    pub said: Vec<AgentEvent>,
}

pub struct Agent {
    pub seen: Arc<Mutex<Seen>>,
    task: JoinHandle<()>,
}

impl Drop for Agent {
    fn drop(&mut self) {
        self.seen.lock().unwrap().dead = true;
        self.task.abort();
    }
}

pub fn builtin() -> BuilderRef {
    BuilderRef {
        id: "work".into(),
        version: 1,
    }
}

/// An agent that takes `job_ms` for every job.
pub fn agent(group: &Group, name: &str, lanes: u32, job_ms: u64, blobs: &[BlobId]) -> Agent {
    let key = group.keys.cluster.clone().unwrap();
    let cluster = Arc::new(Cluster::new(group.addrs(), Role::Agent, key));
    let seen = Arc::new(Mutex::new(Seen {
        blobs: blobs.iter().copied().collect(),
        ..Seen::default()
    }));
    let name = name.to_string();
    let task = tokio::spawn(run_agent(cluster, name, lanes, job_ms, seen.clone()));
    Agent { seen, task }
}

async fn run_agent(
    cluster: Arc<Cluster>,
    name: String,
    lanes: u32,
    job_ms: u64,
    seen: Arc<Mutex<Seen>>,
) {
    let info = |seen: &Seen| AgentInfo {
        name: name.clone(),
        blob_addr: format!("{name}:1"),
        os: "linux".into(),
        arch: "x86_64".into(),
        cpu_lanes: lanes,
        gpus: Vec::new(),
        memory_bytes: 1 << 33,
        toolchains: Vec::new(),
        host_version: None,
        ready_set: seen.ready_set,
        refused: Vec::new(),
        builtin: vec![builtin()],
        running: seen.running.iter().map(|l| l.running).collect(),
        blobs: seen.blobs.iter().copied().collect(),
    };
    let mut registered = false;
    loop {
        let request = {
            let mut seen = seen.lock().unwrap();
            if registered {
                Request::Heartbeat(Box::new(Heartbeat {
                    name: name.clone(),
                    free_memory_bytes: 1 << 32,
                    paused: false,
                    ready_set: seen.ready_set,
                    sync_error: None,
                    running: seen.running.iter().map(|l| l.running).collect(),
                    added_blobs: std::mem::take(&mut seen.added),
                    dropped_blobs: Vec::new(),
                    events: std::mem::take(&mut seen.said),
                    held_sets: seen.held_sets.clone(),
                    refused: Vec::new(),
                    load: Default::default(),
                }))
            } else {
                Request::Register(Box::new(info(&seen)))
            }
        };
        match cluster.call(&request, PATIENCE).await {
            Ok(Response::Ok) => registered = true,
            Ok(Response::Orders(orders)) => {
                obey(&cluster, &name, job_ms, &seen, *orders);
            }
            Ok(Response::Unknown) => registered = false,
            _ => tokio::time::sleep(Duration::from_millis(50)).await,
        }
    }
}

fn obey(
    cluster: &Arc<Cluster>,
    name: &str,
    job_ms: u64,
    shared: &Arc<Mutex<Seen>>,
    orders: Orders,
) {
    let mut seen = shared.lock().unwrap();
    // Syncing takes no time here.
    for set in orders.sync {
        seen.held_sets.push(set.number);
        if set.number == orders.current_set {
            seen.ready_set = set.number;
        }
    }
    seen.held_sets.retain(|s| !orders.forget_sets.contains(s));
    let copies = if seen.no_copies {
        Vec::new()
    } else {
        orders.copy
    };
    for (blob, _) in copies {
        seen.copies.push(blob);
        seen.blobs.insert(blob);
        seen.added.push(blob);
    }
    for key in orders.cancel {
        seen.cancelled.push(key);
        seen.running
            .retain(|l| (l.running.build, l.running.job) != key);
    }
    for lease in orders.start {
        let key = (lease.running.build, lease.running.job);
        if seen
            .running
            .iter()
            .any(|l| (l.running.build, l.running.job) == key)
        {
            continue;
        }
        *seen.runs.entry(key).or_default() += 1;
        seen.sources
            .extend(lease.sources.iter().flat_map(|(_, from)| from.clone()));
        seen.running.push(lease.clone());
        seen.said.push(AgentEvent {
            build: lease.running.build,
            job: lease.running.job,
            at_ns: 0,
            kind: EventKind::Log(format!("running on {name}")),
        });
        let (cluster, shared, name) = (cluster.clone(), shared.clone(), name.to_string());
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(job_ms)).await;
            let output = BlobId::of(format!("{}{}", lease.input, lease.builder.id).as_bytes());
            {
                let mut seen = shared.lock().unwrap();
                if seen.dead || !seen.running.contains(&lease) {
                    return;
                }
                seen.blobs.insert(output);
                seen.added.push(output);
            }
            let result = Request::Finished(Box::new(JobResult {
                name,
                running: lease.running,
                outcome: Outcome::Succeeded,
                output: Some(output),
            }));
            while !matches!(cluster.call(&result, PATIENCE).await, Ok(Response::Ok)) {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            shared.lock().unwrap().running.retain(|l| *l != lease);
        });
    }
}

pub fn inputs(label: &str, jobs: usize) -> Vec<BlobId> {
    (0..jobs)
        .map(|i| BlobId::of(format!("{label} {i}").as_bytes()))
        .collect()
}

/// Chains of three jobs.
pub fn submission(label: &str, builder: &str, jobs: usize) -> Submission {
    let mut graph = Graph::new();
    for i in 0..jobs {
        let mut job = JobSpec::new(format!("job {i}"), builder, LaneKind::Cpu);
        job.version = 1;
        if i % 3 != 0 {
            job = job.after(JobId(i as u32 - 1));
        }
        graph.add(job).unwrap();
    }
    Submission {
        build: BuildId::new(),
        label: label.into(),
        graph,
        inputs: inputs(label, jobs),
        requirements: Vec::new(),
        policy: Default::default(),
    }
}

pub async fn submit(client: &Cluster, submission: &Submission) {
    let response = client
        .call(&Request::Submit(submission.clone()), PATIENCE)
        .await
        .unwrap();
    assert!(
        matches!(response, Response::Accepted { .. }),
        "{response:?}"
    );
}

/// Follow a build to its end from a cursor, telling `on_outcome` of each one.
pub async fn follow(
    client: &Cluster,
    build: &Submission,
    mut on_outcome: impl FnMut(usize),
) -> BTreeMap<u32, Outcome> {
    let until = Instant::now() + PATIENCE;
    let mut after = 0;
    let mut outcomes = BTreeMap::new();
    loop {
        assert!(Instant::now() < until, "{} outcomes", outcomes.len());
        let request = Request::Events {
            build: build.build,
            after,
        };
        let (events, finished) = match client.call(&request, PATIENCE).await.unwrap() {
            Response::Events { events, finished } => (events, finished),
            other => panic!("{other:?}"),
        };
        for event in events {
            assert!(event.seq > after, "events must count up");
            after = event.seq;
            if matches!(event.kind, EventKind::Started { .. }) {
                for need in &build.graph.jobs()[event.job.0 as usize].needs {
                    assert!(outcomes.contains_key(&need.0), "{need:?} not told first");
                }
            }
            if let EventKind::Finished(outcome) = event.kind {
                outcomes.insert(event.job.0, outcome);
                on_outcome(outcomes.len());
            }
        }
        if finished {
            return outcomes;
        }
    }
}
