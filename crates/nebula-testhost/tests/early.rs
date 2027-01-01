//! Builds sent while a cluster is starting, against real coordinators and
//! agents: the jobs wait for the machines, and do not fail.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

use nebula_client::{Client, Error};
use nebula_coordinator::{Config as CoordinatorConfig, Coordinator};
use nebula_net::sign::Private;
use nebula_net::{Key, Keys};
use nebula_proto::wire::{JobState, PluginChange, Request, Response, Role, Submission};
use nebula_proto::{
    BlobId, BuildId, BuilderInfo, BuilderRef, Graph, JobSpec, LaneKind, Outcome, PluginEntry,
    PluginFile,
};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio::time::Instant;

const TESTHOST: &str = env!("CARGO_BIN_EXE_nebula-testhost");
const PATIENCE: Duration = Duration::from_secs(30);
const AGENTS: usize = 4;

struct World {
    dir: PathBuf,
    keys: Keys,
    signing: Key,
    peers: BTreeMap<u64, String>,
    blob_addrs: Vec<String>,
    coordinators: Vec<Coordinator>,
    agents: Mutex<Vec<(oneshot::Sender<()>, JoinHandle<()>)>>,
}

fn free_address() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().to_string()
}

impl World {
    fn new() -> Self {
        Self {
            dir: std::env::temp_dir().join(format!("nebula-early-{}", BuildId::new())),
            keys: Keys {
                cluster: Some(Key::generate()),
                submit: Some(Key::generate()),
                admin: Some(Key::generate()),
            },
            signing: Key::generate(),
            peers: (1..=3).map(|id| (id, free_address())).collect(),
            blob_addrs: (0..AGENTS).map(|_| free_address()).collect(),
            coordinators: Vec::new(),
            agents: Mutex::default(),
        }
    }

    fn addrs(&self) -> Vec<String> {
        self.peers.values().cloned().collect()
    }

    async fn start_coordinators(&mut self) {
        for (&id, address) in &self.peers {
            let listener = TcpListener::bind(address).await.unwrap();
            let dir = self.dir.join(format!("coordinator-{id}"));
            let config = CoordinatorConfig::new(id, self.peers.clone(), dir, self.keys.clone());
            let node = Coordinator::start(config, listener).await.unwrap();
            self.coordinators.push(node);
        }
    }

    fn start_agent(&self, i: usize) {
        let mut config = nebula_agent::Config::new(
            format!("agent-{i}"),
            self.addrs(),
            self.keys.clone(),
            self.dir.join(format!("agent-{i}")),
        );
        config.blob_listen = self.blob_addrs[i].clone();
        config.cpu_lanes = 2;
        config.host = Some(TESTHOST.into());
        config.public_key = Some(Private::new(&self.signing).public());
        config.min_free_memory = 0;
        let (stop, stopped) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            nebula_agent::run(config, async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
        });
        self.agents.lock().unwrap().push((stop, task));
    }

    async fn stop(&mut self) {
        let agents = std::mem::take(&mut *self.agents.lock().unwrap());
        for (stop, task) in agents {
            let _ = stop.send(());
            let _ = task.await;
        }
        for node in self.coordinators.drain(..) {
            node.shutdown().await;
        }
    }

    async fn client(&self) -> Client {
        let until = Instant::now() + PATIENCE;
        loop {
            match Client::connect_with(self.addrs(), &self.keys, PATIENCE).await {
                Ok(client) => return client,
                Err(error) => assert!(Instant::now() < until, "{error}"),
            }
        }
    }

    /// Add the plugin that offers `test.sleep`, once agents can keep it.
    async fn add_plugin(&self, client: &Client, version: &str) {
        let manifest =
            format!(r#"{{"version":"{version}","builders":[{{"id":"test.sleep","version":1}}]}}"#);
        let size = manifest.len() as u64;
        let until = Instant::now() + PATIENCE;
        let blob = loop {
            match client.upload(manifest.clone().into_bytes()).await {
                Ok(blob) => break blob,
                Err(Error::NoAgents) => tokio::time::sleep(Duration::from_millis(100)).await,
                Err(error) => panic!("{error}"),
            }
            assert!(Instant::now() < until, "no agent joined");
        };
        let mut entry = PluginEntry {
            id: "core".into(),
            version: version.into(),
            host_version: "testhost-1".into(),
            builders: vec![BuilderInfo {
                builder: BuilderRef {
                    id: "test.sleep".into(),
                    version: 1,
                },
                plugin: "core".into(),
                lane: LaneKind::Cpu,
            }],
            files: vec![PluginFile {
                platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
                name: "core".into(),
                blob,
                size,
                signature: None,
            }],
        };
        Private::new(&self.signing).sign(&mut entry);
        let key = self.keys.admin.clone().unwrap();
        let admin = nebula_net::Cluster::new(self.addrs(), Role::Admin, key);
        let change = Request::ChangePlugins(PluginChange::Put(entry));
        let answer = admin.call(&change, PATIENCE).await.unwrap();
        assert!(matches!(answer, Response::Changed { .. }), "{answer:?}");
    }

    /// Send 12 jobs as soon as anything will take them, and return how they
    /// ended.
    async fn build(&self, client: &Client, label: &str) -> Vec<Outcome> {
        let until = Instant::now() + PATIENCE;
        let mut graph = Graph::new();
        let mut inputs: Vec<BlobId> = Vec::new();
        for i in 0..12 {
            // Milliseconds to sleep, spaced so that no two builds share an
            // input and nothing is cached.
            let input = format!("{}200{}", " ".repeat(i + 1), "\n".repeat(label.len()));
            inputs.push(loop {
                match client.upload(input.clone().into_bytes()).await {
                    Ok(blob) => break blob,
                    Err(error) => assert!(Instant::now() < until, "{error}"),
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            });
            let mut job = JobSpec::new(format!("job {i}"), "test.sleep", LaneKind::Cpu);
            job.version = 1;
            graph.add(job).unwrap();
        }
        let submission = Submission {
            build: BuildId::new(),
            label: label.into(),
            graph,
            inputs,
            requirements: Vec::new(),
            policy: Default::default(),
        };
        loop {
            match client.submit(&submission).await {
                Ok(_) => break,
                // Refused is an answer to send again, not a failed build.
                Err(error) => {
                    assert!(Instant::now() < until, "{label}: {error}");
                    println!("{label}: {error}");
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        loop {
            let status = client.status(submission.build).await.unwrap();
            if status.finished() {
                let ended = |job: &JobState| match job {
                    JobState::Done { outcome, .. } => outcome.clone(),
                    _ => unreachable!(),
                };
                return status.jobs.iter().map(ended).collect();
            }
            assert!(Instant::now() < until, "{label}: {status:?}");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
}

fn check(label: &str, outcomes: &[Outcome]) {
    assert!(
        outcomes.iter().all(Outcome::is_success),
        "{label}: {outcomes:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn builds_sent_while_the_cluster_starts_wait_for_it() {
    let mut world = World::new();
    world.start_coordinators().await;
    for i in 0..AGENTS {
        world.start_agent(i);
    }
    let client = world.client().await;
    world.add_plugin(&client, "1").await;
    // Before any agent has synced.
    check("first", &world.build(&client, "first").await);

    for (round, delay) in [0, 1_000, 2_000].into_iter().enumerate() {
        world.stop().await;
        world.start_coordinators().await;
        // The agents arrive one by one.
        for i in 0..AGENTS {
            world.start_agent(i);
        }
        tokio::time::sleep(Duration::from_millis(delay)).await;
        let client = world.client().await;
        let label = format!("after {delay} ms");
        println!("round {round}: {label}");
        check(&label, &world.build(&client, &label).await);
    }

    // The agents first, then the coordinators, then more agents as it builds.
    for delay in [0, 2_500] {
        world.stop().await;
        world.start_agent(0);
        world.start_coordinators().await;
        tokio::time::sleep(Duration::from_millis(delay)).await;
        let client = world.client().await;
        let label = format!("one agent, {delay} ms in");
        println!("{label}");
        let build = world.build(&client, &label);
        tokio::pin!(build);
        let mut next = 1;
        let outcomes = loop {
            tokio::select! {
                outcomes = &mut build => break outcomes,
                () = tokio::time::sleep(Duration::from_millis(700)), if next < AGENTS => {
                    world.start_agent(next);
                    next += 1;
                }
            }
        };
        check(&label, &outcomes);
    }

    // Right after a change of the plugin set.
    let client = world.client().await;
    world.add_plugin(&client, "2").await;
    check("changed", &world.build(&client, "changed").await);
    world.stop().await;
    let _ = std::fs::remove_dir_all(&world.dir);
}
