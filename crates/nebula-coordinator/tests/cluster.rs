//! Three real coordinators on localhost, with agents and clients that speak
//! the protocol and do no real work.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nebula_coordinator::{Config, Coordinator};
use nebula_net::{Cluster, Conn, Key, Keys};
use nebula_proto::wire::{
    AgentInfo, Heartbeat, JobResult, JobState, Lease, Orders, PluginChange, Request, Response,
    Role, Submission,
};
use nebula_proto::{
    BlobId, BuildId, BuilderInfo, BuilderRef, EventKind, Graph, JobId, JobSpec, LaneKind, Outcome,
    PluginEntry,
};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

const PATIENCE: Duration = Duration::from_secs(30);

struct Group {
    keys: Keys,
    peers: BTreeMap<u64, String>,
    dir: PathBuf,
    snapshot_every: u64,
    nodes: BTreeMap<u64, Coordinator>,
}

impl Group {
    async fn start(snapshot_every: u64) -> Self {
        let keys = Keys {
            cluster: Some(Key::generate()),
            submit: Some(Key::generate()),
            admin: Some(Key::generate()),
        };
        let mut listeners = Vec::new();
        for id in 1..=3 {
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
        config.cell = Some("test".into());
        let node = Coordinator::start(config, listener).await.unwrap();
        self.nodes.insert(id, node);
    }

    async fn restart(&mut self, id: u64) {
        let listener = TcpListener::bind(&self.peers[&id]).await.unwrap();
        self.run(id, listener).await;
    }

    async fn stop(&mut self, id: u64) {
        self.nodes.remove(&id).unwrap().shutdown().await;
    }

    async fn leader(&self) -> u64 {
        let until = Instant::now() + PATIENCE;
        loop {
            if let Some((&id, _)) = self.nodes.iter().find(|(_, n)| n.is_leader()) {
                return id;
            }
            assert!(Instant::now() < until, "no leader");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    fn addrs(&self) -> Vec<String> {
        self.peers.values().cloned().collect()
    }

    fn client(&self) -> Cluster {
        let key = self.keys.submit.clone().unwrap();
        Cluster::new(self.addrs(), Role::Client, key)
    }

    fn admin(&self) -> Cluster {
        let key = self.keys.admin.clone().unwrap();
        Cluster::new(self.addrs(), Role::Admin, key)
    }

    /// One request to one coordinator, without following redirects.
    async fn ask(&self, id: u64, request: &Request) -> Response {
        let key = self.keys.submit.clone().unwrap();
        let mut conn = Conn::connect(&self.peers[&id], Role::Client, &key)
            .await
            .unwrap();
        Cluster::exchange(&mut conn, request).await.unwrap()
    }

    async fn end(mut self) {
        for id in self.nodes.keys().copied().collect::<Vec<_>>() {
            self.stop(id).await;
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[derive(Default)]
struct Seen {
    blobs: HashSet<BlobId>,
    added: Vec<BlobId>,
    running: Vec<Lease>,
    /// How many times each job was started here.
    runs: HashMap<(BuildId, JobId), u32>,
    cancelled: Vec<(BuildId, JobId)>,
    copies: Vec<BlobId>,
    ready_set: u64,
    held_sets: Vec<u64>,
    /// Ignore orders to copy blobs.
    no_copies: bool,
    dead: bool,
}

struct Agent {
    seen: Arc<Mutex<Seen>>,
    task: JoinHandle<()>,
}

impl Drop for Agent {
    fn drop(&mut self) {
        self.seen.lock().unwrap().dead = true;
        self.task.abort();
    }
}

fn builtin() -> BuilderRef {
    BuilderRef {
        id: "work".into(),
        version: 1,
    }
}

/// An agent that takes `job_ms` for every job.
fn agent(group: &Group, name: &str, lanes: u32, job_ms: u64, blobs: &[BlobId]) -> Agent {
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
                    events: Vec::new(),
                    held_sets: seen.held_sets.clone(),
                    refused: Vec::new(),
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
        seen.running.push(lease.clone());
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

fn inputs(label: &str, jobs: usize) -> Vec<BlobId> {
    (0..jobs)
        .map(|i| BlobId::of(format!("{label} {i}").as_bytes()))
        .collect()
}

/// Chains of three jobs.
fn submission(label: &str, builder: &str, jobs: usize) -> Submission {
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
    }
}

async fn submit(client: &Cluster, submission: &Submission) {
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
async fn follow(
    client: &Cluster,
    build: BuildId,
    mut on_outcome: impl FnMut(usize),
) -> BTreeMap<u32, Outcome> {
    let until = Instant::now() + PATIENCE;
    let mut after = 0;
    let mut outcomes = BTreeMap::new();
    loop {
        assert!(Instant::now() < until, "{} outcomes", outcomes.len());
        let request = Request::Events { build, after };
        let (events, finished) = match client.call(&request, PATIENCE).await.unwrap() {
            Response::Events { events, finished } => (events, finished),
            other => panic!("{other:?}"),
        };
        for event in events {
            assert!(event.seq > after, "events must count up");
            after = event.seq;
            // Jobs come in chains of three.
            if matches!(event.kind, EventKind::Started { .. }) && event.job.0 % 3 != 0 {
                let need = event.job.0 - 1;
                assert!(outcomes.contains_key(&need), "job {need} not told first");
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_build_finishes_after_its_leader_is_killed() {
    let mut group = Group::start(1_024).await;
    let build = submission("failover", "work", 24);
    let agents = [
        agent(&group, "a", 2, 300, &build.inputs),
        agent(&group, "b", 2, 300, &build.inputs),
    ];
    let leader = group.leader().await;
    let client = Arc::new(group.client());
    submit(&client, &build).await;
    let (some, mut told) = tokio::sync::mpsc::unbounded_channel();
    let follower = {
        let (client, id) = (client.clone(), build.build);
        tokio::spawn(async move {
            follow(&client, id, |n| {
                if n == 5 {
                    let _ = some.send(());
                }
            })
            .await
        })
    };
    told.recv().await.unwrap();
    group.stop(leader).await;
    let outcomes = follower.await.unwrap();
    assert_eq!(outcomes.len(), 24);
    assert!(outcomes.values().all(Outcome::is_success), "{outcomes:?}");
    assert_ne!(group.leader().await, leader);
    // Jobs that were running went on, and were not started a second time.
    let runs: u32 = agents
        .iter()
        .map(|a| a.seen.lock().unwrap().runs.values().sum::<u32>())
        .sum();
    assert!(runs <= 26, "{runs} runs of 24 jobs");
    // The same build again is the same build.
    submit(&client, &build).await;
    let response = client
        .call(&Request::Status(build.build), PATIENCE)
        .await
        .unwrap();
    let Response::Status(status) = response else {
        panic!("{response:?}")
    };
    assert!(status.finished());
    group.end().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn followers_redirect_and_without_quorum_nothing_is_taken() {
    let mut group = Group::start(1_024).await;
    let leader = group.leader().await;
    let follower = *group.peers.keys().find(|&&id| id != leader).unwrap();
    // The follower learns who leads with the first heartbeat.
    let until = Instant::now() + PATIENCE;
    loop {
        match group.ask(follower, &Request::Cluster).await {
            Response::NotLeader(Some(addr)) => {
                assert_eq!(addr, group.peers[&leader]);
                break;
            }
            Response::NotLeader(None) if Instant::now() < until => {}
            other => panic!("{other:?}"),
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    for id in group.peers.keys().copied().collect::<Vec<_>>() {
        if id != leader {
            group.stop(id).await;
        }
    }
    let until = Instant::now() + PATIENCE;
    while group.nodes[&leader].is_leader() {
        assert!(Instant::now() < until);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let build = submission("nobody", "work", 1);
    assert_eq!(
        group.ask(leader, &Request::Submit(build)).await,
        Response::NotLeader(None)
    );
    group.end().await;
}

fn plugin() -> PluginEntry {
    PluginEntry {
        id: "plug".into(),
        version: "1.0".into(),
        host_version: "h".into(),
        builders: vec![BuilderInfo {
            builder: BuilderRef {
                id: "plug.work".into(),
                version: 1,
            },
            plugin: "plug".into(),
            lane: LaneKind::Cpu,
        }],
        files: Vec::new(),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn removing_an_unsafe_plugin_cancels_and_fails_its_builds() {
    let group = Group::start(1_024).await;
    let build = submission("unsafe", "plug.work", 6);
    let worker = agent(&group, "a", 2, 60_000, &build.inputs);
    let (client, admin) = (group.client(), group.admin());
    let put = Request::ChangePlugins(PluginChange::Put(plugin()));
    assert_eq!(
        admin.call(&put, PATIENCE).await.unwrap(),
        Response::Changed { set: 1 }
    );
    submit(&client, &build).await;
    let until = Instant::now() + PATIENCE;
    while worker.seen.lock().unwrap().running.is_empty() {
        assert!(Instant::now() < until);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let remove = Request::ChangePlugins(PluginChange::Remove {
        id: "plug".into(),
        r#unsafe: Some("it eats disks".into()),
    });
    assert_eq!(
        admin.call(&remove, PATIENCE).await.unwrap(),
        Response::Changed { set: 2 }
    );
    let outcomes = follow(&client, build.build, |_| {}).await;
    assert_eq!(outcomes.len(), 6);
    assert!(outcomes
        .values()
        .all(|o| matches!(o, Outcome::Failed(why) if why.contains("it eats disks"))));
    while worker.seen.lock().unwrap().cancelled.len() < 2 {
        assert!(Instant::now() < until);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let again = submission("again", "plug.work", 1);
    let refused = client
        .call(&Request::Submit(again), PATIENCE)
        .await
        .unwrap();
    assert!(
        matches!(&refused, Response::Refused(a) if !a.mismatches.is_empty()),
        "{refused:?}"
    );
    group.end().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_was_agreed_on_survives_a_restart() {
    // Snapshots every few entries, so that the log is purged and both the
    // restart and the returning follower go through a snapshot.
    let mut group = Group::start(8).await;
    let first = submission("kept", "work", 3);
    let agents = [agent(&group, "a", 4, 10, &first.inputs)];
    let (client, admin) = (group.client(), group.admin());
    submit(&client, &first).await;
    assert_eq!(follow(&client, first.build, |_| {}).await.len(), 3);

    // One follower misses enough entries to need the snapshot.
    let leader = group.leader().await;
    let behind = *group.peers.keys().find(|&&id| id != leader).unwrap();
    group.stop(behind).await;
    let put = Request::ChangePlugins(PluginChange::Put(plugin()));
    admin.call(&put, PATIENCE).await.unwrap();
    for _ in 0..12 {
        let mut same = first.clone();
        same.build = BuildId::new();
        submit(&client, &same).await;
        let outcomes = follow(&client, same.build, |_| {}).await;
        assert!(
            outcomes.values().all(|o| *o == Outcome::Cached),
            "{outcomes:?}"
        );
    }
    assert!(group.nodes[&leader].snapshot_index().is_some());
    group.restart(behind).await;
    let until = Instant::now() + PATIENCE;
    while group.nodes[&behind].snapshot_index().is_none() {
        assert!(Instant::now() < until, "no snapshot reached the follower");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    drop(agents);
    for id in [1, 2, 3] {
        group.stop(id).await;
    }
    for id in [1, 2, 3] {
        group.restart(id).await;
    }
    let client = group.client();
    let response = client
        .call(&Request::Status(first.build), PATIENCE)
        .await
        .unwrap();
    let Response::Status(status) = response else {
        panic!("{response:?}")
    };
    assert!(status.jobs.iter().all(|j| matches!(
        j,
        JobState::Done {
            outcome: Outcome::Succeeded,
            output: Some(_)
        }
    )));
    // The outcomes are told again, though the events were only in memory.
    assert_eq!(follow(&client, first.build, |_| {}).await.len(), 3);
    let response = client.call(&Request::Plugins, PATIENCE).await.unwrap();
    assert!(
        matches!(&response, Response::Plugins(set) if set.number == 1 && set.plugins.len() == 1),
        "{response:?}"
    );
    group.end().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn blobs_on_one_machine_are_ordered_copied() {
    let group = Group::start(1_024).await;
    let build = submission("copies", "work", 1);
    let blob = build.inputs[0];
    let holder = agent(&group, "holder", 1, 60_000, &build.inputs);
    let others: Vec<Agent> = (0..3)
        .map(|i| agent(&group, &format!("other{i}"), 0, 0, &[]))
        .collect();
    let client = group.client();
    submit(&client, &build).await;
    let until = Instant::now() + PATIENCE;
    loop {
        let request = Request::Locate(vec![blob]);
        let response = client.call(&request, PATIENCE).await.unwrap();
        let Response::Located(located) = response else {
            panic!("{response:?}")
        };
        if located[0].holders.len() == 3 {
            assert_eq!(located[0].belongs.len(), 3);
            break;
        }
        assert!(Instant::now() < until, "{located:?}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    tokio::time::sleep(Duration::from_secs(1)).await;
    let copies: usize = others
        .iter()
        .map(|a| a.seen.lock().unwrap().copies.len())
        .sum();
    assert_eq!(copies, 2);
    assert!(holder.seen.lock().unwrap().copies.is_empty());
    let response = client.call(&Request::Cluster, PATIENCE).await.unwrap();
    let Response::Cluster(status) = response else {
        panic!("{response:?}")
    };
    assert_eq!(status.cell.as_deref(), Some("test"));
    assert_eq!(status.agents.len(), 4);
    assert!(status.coordinators.iter().all(|c| c.alive));
    group.end().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lost_outputs_are_made_again_by_another_machine() {
    let group = Group::start(1_024).await;
    let build = submission("lost", "work", 3);
    let first = agent(&group, "first", 1, 700, &build.inputs);
    first.seen.lock().unwrap().no_copies = true;
    let client = Arc::new(group.client());
    submit(&client, &build).await;
    let follower = {
        let (client, id) = (client.clone(), build.build);
        tokio::spawn(async move { follow(&client, id, |_| {}).await })
    };
    // Kill the only machine while it runs the last job, which takes the
    // outputs of the first two with it.
    let until = Instant::now() + PATIENCE;
    let last = (build.build, JobId(2));
    while !first.seen.lock().unwrap().runs.contains_key(&last) {
        assert!(Instant::now() < until);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    drop(first);
    let second = agent(&group, "second", 1, 50, &build.inputs);
    // A copy here is only pretended, even from a dead machine.
    second.seen.lock().unwrap().no_copies = true;
    let outcomes = follower.await.unwrap();
    assert_eq!(outcomes.len(), 3);
    assert!(outcomes.values().all(Outcome::is_success), "{outcomes:?}");
    assert_eq!(second.seen.lock().unwrap().runs.len(), 3);
    group.end().await;
}
