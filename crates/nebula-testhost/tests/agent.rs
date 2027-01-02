//! An agent with the testhost, against a coordinator the test plays.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nebula_agent::{Builtin, BuiltinJob, Config};
use nebula_net::sign::Private;
use nebula_net::{serve, Cluster, Handler, Key, Keys};
use nebula_proto::wire::{
    AgentEvent, AgentInfo, Gpu, Heartbeat, JobResult, Lease, Location, Orders, Request, Response,
    Role, Running, BLOB_CHUNK,
};
use nebula_proto::{
    BlobId, BuildId, BuilderInfo, BuilderRef, EventKind, JobId, LaneKind, Outcome, PluginEntry,
    PluginFile, SetInfo, Settings, Step,
};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio::time::Instant;

const TESTHOST: &str = env!("CARGO_BIN_EXE_nebula-testhost");

#[derive(Default)]
struct Script {
    /// The agent registered with this leader.
    known: bool,
    registered: Vec<AgentInfo>,
    last: Option<Heartbeat>,
    events: Vec<AgentEvent>,
    results: Vec<JobResult>,
    added: Vec<BlobId>,
    dropped: Vec<BlobId>,
    start: Vec<Lease>,
    cancel: Vec<(BuildId, JobId)>,
    forget: Vec<u64>,
    /// The current set, sent until the agent is ready for it.
    set: SetInfo,
    /// Blobs the test itself serves, and where.
    blobs: HashMap<BlobId, Vec<u8>>,
    blob_addr: String,
}

/// Both the leader and an agent holding the test's blobs.
struct Fake(Arc<Mutex<Script>>);

impl Handler for Fake {
    async fn handle(&self, _role: Role, request: Request) -> Response {
        let held = matches!(request, Request::Heartbeat(_));
        let response = self.answer(request);
        let idle = matches!(
            &response,
            Response::Orders(orders) if orders.start.is_empty() && orders.cancel.is_empty()
        );
        if held && idle {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        response
    }
}

impl Fake {
    fn answer(&self, request: Request) -> Response {
        let mut script = self.0.lock().unwrap();
        match request {
            Request::Register(info) => {
                script.known = true;
                script.registered.push(*info);
                Response::Ok
            }
            Request::Heartbeat(beat) => {
                if !script.known {
                    return Response::Unknown;
                }
                script.events.extend(beat.events.clone());
                script.added.extend(beat.added_blobs.clone());
                script.dropped.extend(beat.dropped_blobs.clone());
                let sync = if script.set.number != 0 && beat.ready_set != script.set.number {
                    vec![script.set.clone()]
                } else {
                    Vec::new()
                };
                let orders = Orders {
                    term: 1,
                    current_set: script.set.number,
                    sync,
                    start: std::mem::take(&mut script.start),
                    cancel: std::mem::take(&mut script.cancel),
                    forget_sets: std::mem::take(&mut script.forget),
                    copy: Vec::new(),
                };
                script.last = Some(*beat);
                Response::Orders(Box::new(orders))
            }
            Request::Finished(result) => {
                if !script.known {
                    return Response::Unknown;
                }
                script.results.push(*result);
                Response::Ok
            }
            Request::Locate(blobs) => Response::Located(
                blobs
                    .into_iter()
                    .map(|blob| Location {
                        blob,
                        holders: vec![script.blob_addr.clone()],
                        belongs: Vec::new(),
                    })
                    .collect(),
            ),
            Request::GetBlob { blob, offset } => match script.blobs.get(&blob) {
                Some(bytes) => {
                    let from = offset as usize;
                    let to = bytes.len().min(from + BLOB_CHUNK);
                    Response::Blob {
                        total: bytes.len() as u64,
                        data: bytes[from..to].to_vec(),
                    }
                }
                None => Response::Error("no such blob".into()),
            },
            _ => Response::Error("not in this test".into()),
        }
    }
}

struct Test {
    dir: PathBuf,
    keys: Keys,
    script: Arc<Mutex<Script>>,
    leader: Option<JoinHandle<()>>,
    address: String,
    agent: Option<(oneshot::Sender<()>, JoinHandle<()>)>,
    next_job: u32,
    build: BuildId,
}

impl Drop for Test {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

async fn until<T>(what: &str, mut ready: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(value) = ready() {
            return value;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

impl Test {
    /// A leader with no agent yet.
    async fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("nebula-agent-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let keys = Keys {
            cluster: Some(Key::generate()),
            submit: Some(Key::generate()),
            admin: None,
        };
        let mut test = Test {
            dir,
            keys,
            script: Arc::default(),
            leader: None,
            address: "127.0.0.1:0".into(),
            agent: None,
            next_job: 0,
            build: BuildId::new(),
        };
        test.lead().await;
        test.script.lock().unwrap().blob_addr = test.address.clone();
        test
    }

    /// Start (again) answering at the leader's address.
    async fn lead(&mut self) {
        let listener = TcpListener::bind(&self.address).await.unwrap();
        self.address = listener.local_addr().unwrap().to_string();
        let fake = Arc::new(Fake(self.script.clone()));
        self.leader = Some(tokio::spawn(serve(listener, self.keys.clone(), fake)));
    }

    fn stop_leading(&mut self) {
        if let Some(leader) = self.leader.take() {
            leader.abort();
        }
        self.script.lock().unwrap().known = false;
    }

    fn config(&self) -> Config {
        let mut config = Config::new(
            "one".into(),
            vec![self.address.clone()],
            self.keys.clone(),
            self.dir.clone(),
        );
        config.blob_listen = "127.0.0.1:0".into();
        config.host = Some(TESTHOST.into());
        config.cpu_lanes = 2;
        config.min_free_memory = 0;
        config
    }

    /// Run an agent and wait until it has registered.
    async fn start(&mut self, config: Config) -> AgentInfo {
        let (stop, stopped) = oneshot::channel();
        let task = tokio::spawn(async move {
            let stop = async {
                let _ = stopped.await;
            };
            nebula_agent::run(config, stop).await.unwrap();
        });
        self.agent = Some((stop, task));
        let script = self.script.clone();
        until("registration", || {
            script.lock().unwrap().registered.last().cloned()
        })
        .await
    }

    async fn stop(&mut self) {
        let (stop, task) = self.agent.take().unwrap();
        stop.send(()).unwrap();
        task.await.unwrap();
    }

    /// Serve `bytes` from the test, and name them.
    fn blob(&self, bytes: &[u8]) -> BlobId {
        let id = BlobId::of(bytes);
        self.script.lock().unwrap().blobs.insert(id, bytes.to_vec());
        id
    }

    /// A plugin of testhost builders, for this platform.
    fn plugin(&self, builders: &[&str]) -> PluginEntry {
        let listed: Vec<String> = builders
            .iter()
            .map(|id| format!(r#"{{"id":"{id}","version":1}}"#))
            .collect();
        let manifest = format!(r#"{{"builders":[{}]}}"#, listed.join(","));
        PluginEntry {
            id: "tests".into(),
            version: "1".into(),
            host_version: "testhost-1".into(),
            builders: builders
                .iter()
                .map(|id| BuilderInfo {
                    builder: builder(id),
                    plugin: "tests".into(),
                    lane: LaneKind::Cpu,
                })
                .collect(),
            files: vec![PluginFile {
                platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
                name: "tests.json".into(),
                blob: self.blob(manifest.as_bytes()),
                size: manifest.len() as u64,
                signature: None,
            }],
        }
    }

    /// Make `plugin` the cluster's set number `number`.
    fn publish(&self, number: u64, plugin: PluginEntry, require_signed_plugins: bool) {
        self.script.lock().unwrap().set = SetInfo {
            number,
            plugins: vec![plugin],
            settings: Settings {
                require_signed_plugins,
            },
        };
    }

    async fn ready(&self, number: u64) {
        let script = self.script.clone();
        until("the set to sync", || {
            let script = script.lock().unwrap();
            let beat = script.last.as_ref()?;
            (beat.ready_set == number && beat.held_sets.contains(&number)).then_some(())
        })
        .await
    }

    /// Wait until the agent holds set `number` with its one plugin refused,
    /// for a reason that names `what`.
    async fn refused(&self, number: u64, what: &[&str]) {
        let script = self.script.clone();
        until("a refused plugin", || {
            let script = script.lock().unwrap();
            let beat = script.last.as_ref()?;
            let refused = beat.refused.iter().find(|r| r.set == number)?;
            assert_eq!(beat.sync_error, None);
            let told = format!("{} {}: {}", refused.id, refused.version, refused.reason);
            what.iter().all(|part| told.contains(part)).then_some(())
        })
        .await
    }

    /// A set of every testhost builder, synced.
    async fn with_plugins(&mut self) {
        let all = [
            "test.echo",
            "test.sleep",
            "test.fail",
            "test.crash",
            "test.gpu",
        ];
        let plugin = self.plugin(&all);
        self.publish(1, plugin, false);
        self.ready(1).await;
    }

    fn lease(&mut self, id: &str, input: &[u8], needed: &[&[u8]]) -> (JobId, Lease) {
        let job = JobId(self.next_job);
        self.next_job += 1;
        let input = self.blob(input);
        let needed: Vec<BlobId> = needed.iter().map(|bytes| self.blob(bytes)).collect();
        let from = vec![self.address.clone()];
        let sources = std::iter::once(input)
            .chain(needed.iter().copied())
            .map(|blob| (blob, from.clone()))
            .collect();
        let lease = Lease {
            running: Running {
                build: self.build,
                job,
                term: 1,
                lane: LaneKind::Cpu,
                index: job.0 % 2,
            },
            set: 1,
            builder: builder(id),
            input,
            needed,
            sources,
        };
        (job, lease)
    }

    fn give(&mut self, id: &str, input: &[u8], needed: &[&[u8]]) -> JobId {
        let (job, lease) = self.lease(id, input, needed);
        self.script.lock().unwrap().start.push(lease);
        job
    }

    async fn result(&self, job: JobId) -> JobResult {
        let script = self.script.clone();
        until("a result", || {
            let script = script.lock().unwrap();
            script
                .results
                .iter()
                .find(|r| r.running.job == job)
                .cloned()
        })
        .await
    }

    fn logs(&self, job: JobId) -> Vec<String> {
        let script = self.script.lock().unwrap();
        script
            .events
            .iter()
            .filter(|e| e.job == job)
            .filter_map(|e| match &e.kind {
                EventKind::Log(line) => Some(line.clone()),
                _ => None,
            })
            .collect()
    }

    /// The process a testhost job said it runs in.
    async fn process(&self, job: JobId) -> u32 {
        until("the job's process", || {
            let lines = self.logs(job);
            let line = lines.iter().find(|line| line.contains(" in process "))?;
            line.rsplit(' ').next()?.parse().ok()
        })
        .await
    }

    /// A connection to the agent's blob store.
    fn store(&self, role: Role) -> Cluster {
        let address = self.script.lock().unwrap().registered[0].blob_addr.clone();
        let key = self.keys.of(role).unwrap().clone();
        Cluster::new(vec![address], role, key)
    }
}

fn builder(id: &str) -> BuilderRef {
    BuilderRef {
        id: id.into(),
        version: 1,
    }
}

async fn ask(store: &Cluster, request: Request) -> Response {
    store.call(&request, Duration::from_secs(5)).await.unwrap()
}

async fn put(store: &Cluster, bytes: &[u8]) -> BlobId {
    let blob = BlobId::of(bytes);
    for (i, chunk) in bytes.chunks(BLOB_CHUNK).enumerate() {
        let request = Request::PutBlob {
            blob,
            offset: (i * BLOB_CHUNK) as u64,
            total: bytes.len() as u64,
            data: chunk.to_vec(),
        };
        assert_eq!(ask(store, request).await, Response::Ok);
    }
    blob
}

async fn get(store: &Cluster, blob: BlobId) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    loop {
        let offset = bytes.len() as u64;
        match ask(store, Request::GetBlob { blob, offset }).await {
            Response::Blob { total, data } => {
                bytes.extend(data);
                if bytes.len() as u64 == total {
                    return Some(bytes);
                }
            }
            _ => return None,
        }
    }
}

/// Whether a process runs; one that ended and waits to be reaped does not.
#[cfg(target_os = "linux")]
fn runs(process: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{process}/stat"))
        .is_ok_and(|stat| !stat.rsplit(')').next().unwrap_or("").starts_with(" Z"))
}

#[tokio::test]
async fn registers_syncs_and_runs_jobs() {
    let mut test = Test::new().await;
    let mut config = test.config();
    config.gpus = vec![Gpu {
        name: "pretend".into(),
        video_memory_bytes: 1 << 30,
    }];
    let info = test.start(config).await;
    assert_eq!(info.name, "one");
    assert_eq!(info.os, std::env::consts::OS);
    assert_eq!(info.host_version.as_deref(), Some("testhost-1"));
    assert_eq!((info.cpu_lanes, info.gpus.len()), (2, 1));
    assert!(info.memory_bytes > 0);
    test.with_plugins().await;

    let job = test.give("test.echo", b"in,", &[b"a,", b"b"]);
    let result = test.result(job).await;
    assert_eq!(result.outcome, Outcome::Succeeded);
    let output = result.output.unwrap();
    assert_eq!(output, BlobId::of(b"in,a,b"));
    // Everything was told before the result.
    {
        let script = test.script.lock().unwrap();
        let steps: Vec<Step> = script
            .events
            .iter()
            .filter_map(|e| match e.kind {
                EventKind::Step(step) => Some(step),
                _ => None,
            })
            .collect();
        assert_eq!(steps, Step::ALL);
        assert!(script.added.contains(&output));
    }
    let store = test.store(Role::Client);
    assert_eq!(get(&store, output).await.unwrap(), b"in,a,b");

    // The host process is kept for the next job.
    let next = test.give("test.echo", b"again", &[]);
    test.result(next).await;
    assert_eq!(test.process(job).await, test.process(next).await);

    let (gpu, mut lease) = test.lease("test.gpu", b"1", &[]);
    lease.running.lane = LaneKind::Gpu;
    lease.running.index = 0;
    test.script.lock().unwrap().start.push(lease);
    assert_eq!(test.result(gpu).await.outcome, Outcome::Succeeded);
    assert!(test.logs(gpu).contains(&"using gpu 0".into()));

    let fail = test.give("test.fail", b"as asked", &[]);
    let result = test.result(fail).await;
    assert_eq!(result.outcome, Outcome::Failed("as asked".into()));
    assert_eq!(result.output, None);

    let unknown = test.give("test.burn", b"1", &[]);
    let Outcome::Failed(why) = test.result(unknown).await.outcome else {
        panic!("a builder no plugin offers must fail");
    };
    assert!(why.contains("offers no builder"), "{why}");

    // A set no build needs is dropped.
    let next = test.plugin(&["test.echo"]);
    test.publish(2, next, false);
    test.ready(2).await;
    test.script.lock().unwrap().forget = vec![1];
    let script = test.script.clone();
    until("the old set to go", || {
        let script = script.lock().unwrap();
        (script.last.as_ref()?.held_sets == [2]).then_some(())
    })
    .await;
    test.stop().await;
}

#[tokio::test]
async fn plugins_must_be_signed_as_configured() {
    let signer = Private::new(&Key::generate());
    let stranger = Private::new(&Key::generate());

    let mut test = Test::new().await;
    let mut config = test.config();
    config.public_key = Some(signer.public());
    test.start(config).await;

    // Each set gets a version of its own, which the errors name.
    let unsigned = test.plugin(&["test.echo"]);
    test.publish(1, unsigned.clone(), true);
    test.refused(1, &["tests 1:", "not signed"]).await;

    // A job of a set that was refused fails.
    let job = test.give("test.echo", b"x", &[]);
    assert!(matches!(test.result(job).await.outcome, Outcome::Failed(_)));

    let mut wrong = unsigned.clone();
    wrong.version = "2".into();
    stranger.sign(&mut wrong);
    test.publish(2, wrong, true);
    test.refused(2, &["tests 2:", "not signed"]).await;

    let mut altered = unsigned.clone();
    altered.version = "3".into();
    signer.sign(&mut altered);
    altered.builders[0].builder.version = 2;
    test.publish(3, altered, true);
    test.refused(3, &["tests 3:", "not signed"]).await;

    let mut other_host = unsigned.clone();
    other_host.version = "4".into();
    other_host.host_version = "testhost-2".into();
    signer.sign(&mut other_host);
    test.publish(4, other_host, true);
    test.refused(4, &["tests 4:", "built for host"]).await;

    let mut signed = unsigned;
    signer.sign(&mut signed);
    test.publish(5, signed, true);
    test.ready(5).await;
    test.stop().await;
}

#[tokio::test]
async fn a_refused_plugin_does_not_hold_back_the_others() {
    let signer = Private::new(&Key::generate());
    let mut test = Test::new().await;
    let mut config = test.config();
    config.public_key = Some(signer.public());
    test.start(config).await;

    let mut good = test.plugin(&["test.echo"]);
    signer.sign(&mut good);
    let mut bad = test.plugin(&["test.sleep"]);
    bad.id = "bad".into();
    bad.files[0].name = "bad.json".into();
    test.script.lock().unwrap().set = SetInfo {
        number: 1,
        plugins: vec![bad, good],
        settings: Settings::default(),
    };
    test.ready(1).await;
    test.refused(1, &["bad.json is not signed"]).await;
    let echo = test.give("test.echo", b"x", &[]);
    assert_eq!(test.result(echo).await.outcome, Outcome::Succeeded);
    // The host was not given the refused file.
    let sleep = test.give("test.sleep", b"1", &[]);
    let Outcome::Failed(why) = test.result(sleep).await.outcome else {
        panic!("the refused builder must not run");
    };
    assert!(why.contains("offers no builder"), "{why}");
    test.stop().await;
}

#[tokio::test]
async fn the_cluster_cannot_turn_an_agents_requirement_off() {
    for (require_signed, setting) in [(true, false), (false, true)] {
        // No public key: anything that has to be signed is refused.
        let mut test = Test::new().await;
        let mut config = test.config();
        config.require_signed = require_signed;
        test.start(config).await;
        let plugin = test.plugin(&["test.echo"]);
        test.publish(1, plugin, setting);
        test.refused(1, &["no public key"]).await;
        test.stop().await;
    }
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_cancelled_job_is_killed_and_sends_nothing() {
    let mut test = Test::new().await;
    test.start(test.config()).await;
    test.with_plugins().await;
    let job = test.give("test.sleep", b"60000", &[]);
    let process = test.process(job).await;
    assert!(runs(process));
    let build = test.build;
    test.script.lock().unwrap().cancel.push((build, job));
    until("the host to die", || (!runs(process)).then_some(())).await;
    let script = test.script.clone();
    until("the lane to free", || {
        script
            .lock()
            .unwrap()
            .last
            .as_ref()?
            .running
            .is_empty()
            .then_some(())
    })
    .await;
    assert!(test.script.lock().unwrap().results.is_empty());
    test.stop().await;
}

#[tokio::test]
async fn a_crashed_host_fails_only_its_job() {
    let mut test = Test::new().await;
    test.start(test.config()).await;
    test.with_plugins().await;
    let beside = test.give("test.sleep", b"500", &[]);
    let crash = test.give("test.crash", b"out of luck", &[]);
    let Outcome::Failed(why) = test.result(crash).await.outcome else {
        panic!("a crash must fail the job");
    };
    assert!(why.contains("crashed"), "{why}");
    assert!(test
        .logs(crash)
        .contains(&"host stderr: out of luck".into()));
    assert_eq!(test.result(beside).await.outcome, Outcome::Succeeded);
    let after = test.give("test.echo", b"fine", &[]);
    assert_eq!(test.result(after).await.outcome, Outcome::Succeeded);
    test.stop().await;
}

#[tokio::test]
async fn a_job_whose_input_cannot_be_reached_is_given_up_not_failed() {
    let mut test = Test::new().await;
    test.start(test.config()).await;
    test.with_plugins().await;

    // Nobody the agent is told of has this input, as when its holder died.
    let (lost, mut lease) = test.lease("test.echo", b"held elsewhere", &[]);
    lease.input = BlobId::of(b"on a machine that is gone");
    lease.sources = vec![(lease.input, vec!["127.0.0.1:1".into()])];
    test.script.lock().unwrap().start.push(lease);
    let script = test.script.clone();
    until("the agent to take the job and let it go", || {
        let script = script.lock().unwrap();
        let beat = script.last.as_ref()?;
        (script.start.is_empty()
            && beat.running.is_empty()
            && script.events.iter().any(|e| e.job == lost))
        .then_some(())
    })
    .await;

    // The agent goes on working, and said nothing about the other.
    let job = test.give("test.echo", b"next", &[]);
    assert_eq!(test.result(job).await.outcome, Outcome::Succeeded);
    let results = test.script.lock().unwrap().results.clone();
    assert!(results.iter().all(|r| r.running.job != lost), "{results:?}");
    test.stop().await;
}

#[tokio::test]
async fn a_result_waits_for_a_leader_to_come_back() {
    let mut test = Test::new().await;
    test.start(test.config()).await;
    test.with_plugins().await;
    let job = test.give("test.sleep", b"600", &[]);
    test.process(job).await;
    test.stop_leading();
    // The job ends while there is nobody to tell.
    tokio::time::sleep(Duration::from_millis(1200)).await;
    assert!(test.script.lock().unwrap().results.is_empty());
    test.lead().await;
    let result = test.result(job).await;
    assert_eq!(result.outcome, Outcome::Succeeded);
    assert_eq!(result.output, Some(BlobId::of(b"600")));
    {
        let script = test.script.lock().unwrap();
        let again = script.registered.last().unwrap();
        assert_eq!(script.registered.len(), 2);
        assert_eq!(again.running.len(), 1);
        assert!(again.blobs.contains(&BlobId::of(b"600")));
        assert!(script
            .events
            .iter()
            .any(|e| e.kind == EventKind::Log("slept 100%".into())));
    }
    test.stop().await;
}

#[tokio::test]
async fn blobs_are_kept_up_to_the_limit() {
    let mut test = Test::new().await;
    let mut config = test.config();
    config.host = None;
    config.blob_limit = 5 << 20;
    config.blob_keep = Duration::ZERO;
    test.start(config).await;
    let store = test.store(Role::Client);

    let big: Vec<u8> = (0..(5 << 19)).map(|i| (i % 251) as u8).collect();
    let first = put(&store, &big).await;
    let second = put(&store, &vec![2; 2 << 20]).await;
    assert_eq!(get(&store, first).await.unwrap(), big);
    let third = put(&store, &vec![3; 2 << 20]).await;
    // The second was used longest ago.
    assert_eq!(
        ask(&store, Request::HasBlobs(vec![first, second, third])).await,
        Response::Has(vec![true, false, true])
    );
    let script = test.script.clone();
    until("the heartbeat to tell", || {
        let script = script.lock().unwrap();
        (script.added.contains(&third) && script.dropped.contains(&second)).then_some(())
    })
    .await;

    let lie = Request::PutBlob {
        blob: BlobId::of(b"one thing"),
        offset: 0,
        total: 7,
        data: b"another".to_vec(),
    };
    assert!(matches!(ask(&store, lie).await, Response::Error(_)));
    assert!(get(&store, BlobId::of(b"one thing")).await.is_none());
    let huge = Request::PutBlob {
        blob: BlobId::of(b"huge"),
        offset: 0,
        total: 1 << 30,
        data: vec![0],
    };
    assert!(matches!(ask(&store, huge).await, Response::Error(_)));
    assert_eq!(
        ask(&store, Request::Cluster).await,
        Response::Error("an agent answers only blob requests".into())
    );
    test.stop().await;
}

/// Joins the input to a blob it names, and talks too much.
struct Join;

impl Builtin for Join {
    fn builder(&self) -> BuilderRef {
        builder("join")
    }

    fn lane(&self) -> LaneKind {
        LaneKind::Cpu
    }

    fn run(&self, job: BuiltinJob<'_>) -> Result<(), String> {
        let text = std::fs::read_to_string(job.input).map_err(|e| e.to_string())?;
        let more = (job.fetch)(text.parse::<BlobId>()?)?;
        let more = std::fs::read(more).map_err(|e| e.to_string())?;
        for line in 0..10 {
            (job.log)(&format!("line {line}"));
        }
        std::fs::write(job.output, more).map_err(|e| e.to_string())
    }
}

#[tokio::test]
async fn a_builtin_needs_no_plugin() {
    let mut test = Test::new().await;
    let mut config = test.config();
    config.host = None;
    config.builtins = vec![Arc::new(Join)];
    config.max_log_lines = 3;
    let info = test.start(config).await;
    assert_eq!(info.builtin, [builder("join")]);
    let more = test.blob(b"fetched on the way");
    let job = test.give("join", more.to_string().as_bytes(), &[]);
    let result = test.result(job).await;
    assert_eq!(result.output, Some(more));
    assert_eq!(
        test.logs(job),
        [
            "line 0",
            "line 1",
            "line 2",
            "(the log stops after 3 lines)"
        ]
    );
    test.stop().await;
}

#[tokio::test]
async fn pausing_and_stopping() {
    let mut test = Test::new().await;
    let pause = test.dir.join("pause");
    let mut config = test.config();
    config.pause_file = Some(pause.clone());
    test.start(config).await;
    test.with_plugins().await;
    let script = test.script.clone();
    let paused = |wanted| {
        let script = script.clone();
        move || (script.lock().unwrap().last.as_ref()?.paused == wanted).then_some(())
    };
    until("work to be welcome", paused(false)).await;
    std::fs::write(&pause, "").unwrap();
    until("the pause", paused(true)).await;
    std::fs::remove_file(&pause).unwrap();
    until("the pause to end", paused(false)).await;

    // Asked to stop, the agent finishes what it runs.
    let job = test.give("test.sleep", b"300", &[]);
    test.process(job).await;
    test.stop().await;
    let script = test.script.lock().unwrap();
    assert_eq!(script.results.len(), 1);
    assert_eq!(script.results[0].outcome, Outcome::Succeeded);
    assert!(script.last.as_ref().unwrap().paused);
}

#[tokio::test]
async fn a_plugin_that_cannot_be_fetched_is_tried_again_alone() {
    let mut test = Test::new().await;
    let config = test.config();
    test.start(config).await;

    let good = test.plugin(&["test.echo"]);
    let mut late = test.plugin(&["test.sleep"]);
    late.id = "late".into();
    late.files[0].name = "late.json".into();
    // Nobody can give its file yet.
    let blob = late.files[0].blob;
    let bytes = test.script.lock().unwrap().blobs.remove(&blob).unwrap();
    test.script.lock().unwrap().set = SetInfo {
        number: 1,
        plugins: vec![late, good],
        settings: Settings {
            require_signed_plugins: false,
        },
    };
    test.ready(1).await;
    test.refused(1, &["late 1:", "trying again"]).await;
    // A host that started without it is kept.
    let echo = test.give("test.echo", b"x", &[]);
    assert_eq!(test.result(echo).await.outcome, Outcome::Succeeded);

    test.script.lock().unwrap().blobs.insert(blob, bytes);
    let script = test.script.clone();
    until("the plugin to arrive", || {
        let script = script.lock().unwrap();
        script.last.as_ref()?.refused.is_empty().then_some(())
    })
    .await;
    let sleep = test.give("test.sleep", b"1", &[]);
    assert_eq!(test.result(sleep).await.outcome, Outcome::Succeeded);
    test.stop().await;
}
