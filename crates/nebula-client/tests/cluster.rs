//! The client against a fake coordinator and fake blob holders.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nebula_client::{blocking, sign, Client, Error, Key, Keys, NewFile, NewPlugin};
use nebula_net::{serve, Handler};
use nebula_proto::wire::{
    CheckAnswer, Location, PluginChange, Request, Response, Role, Submission, Verdict, BLOB_CHUNK,
};
use nebula_proto::{
    BlobId, BuildId, Event, EventKind, Graph, JobId, JobSpec, LaneKind, Outcome, PluginEntry,
};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

const PATIENCE: Duration = Duration::from_secs(10);

/// What the fake coordinator answers and what it was asked.
#[derive(Default)]
struct Coordinator {
    holders: HashMap<BlobId, Vec<String>>,
    belongs: Vec<String>,
    /// Answers to `Submit` and `Events`, in order.
    script: VecDeque<Response>,
    seen: Vec<Request>,
}

struct FakeCoordinator(Arc<Mutex<Coordinator>>);

impl Handler for FakeCoordinator {
    async fn handle(&self, _role: Role, request: Request) -> Response {
        let mut state = self.0.lock().unwrap();
        state.seen.push(request.clone());
        match request {
            Request::Cluster => Response::Cluster(Box::default()),
            Request::Locate(blobs) => Response::Located(
                blobs
                    .into_iter()
                    .map(|blob| Location {
                        blob,
                        holders: state.holders.get(&blob).cloned().unwrap_or_default(),
                        belongs: state.belongs.clone(),
                    })
                    .collect(),
            ),
            Request::Submit(_) | Request::Events { .. } => state
                .script
                .pop_front()
                .unwrap_or(Response::Error("script ended".into())),
            Request::ChangePlugins(_) => Response::Changed { set: 7 },
            _ => Response::Error("not faked".into()),
        }
    }
}

#[derive(Default)]
struct Store {
    blobs: HashMap<BlobId, Vec<u8>>,
    partial: HashMap<BlobId, Vec<u8>>,
    chunks: u32,
}

struct FakeAgent {
    store: Arc<Mutex<Store>>,
    /// Give other bytes than were asked for.
    corrupt: bool,
}

impl Handler for FakeAgent {
    async fn handle(&self, _role: Role, request: Request) -> Response {
        let mut store = self.store.lock().unwrap();
        match request {
            Request::PutBlob {
                blob,
                offset,
                total,
                data,
            } => {
                store.chunks += 1;
                let partial = store.partial.entry(blob).or_default();
                assert_eq!(partial.len() as u64, offset);
                partial.extend_from_slice(&data);
                if partial.len() as u64 == total {
                    let bytes = store.partial.remove(&blob).unwrap();
                    assert_eq!(BlobId::of(&bytes), blob);
                    store.blobs.insert(blob, bytes);
                }
                Response::Ok
            }
            Request::GetBlob { blob, offset } => match store.blobs.get(&blob) {
                Some(bytes) => {
                    let from = offset as usize;
                    let mut data = bytes[from..bytes.len().min(from + BLOB_CHUNK)].to_vec();
                    if self.corrupt {
                        data.iter_mut().for_each(|byte| *byte ^= 1);
                    }
                    Response::Blob {
                        total: bytes.len() as u64,
                        data,
                    }
                }
                None => Response::Error("not held".into()),
            },
            _ => Response::Denied,
        }
    }
}

fn key(digit: char) -> Key {
    digit.to_string().repeat(64).parse().unwrap()
}

fn keys() -> Keys {
    Keys {
        cluster: Some(key('1')),
        submit: Some(key('2')),
        admin: Some(key('3')),
    }
}

async fn listen(handler: impl Handler) -> (String, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let task = tokio::spawn(serve(listener, keys(), Arc::new(handler)));
    (addr, task)
}

async fn coordinator() -> (String, Arc<Mutex<Coordinator>>, JoinHandle<()>) {
    let state = Arc::new(Mutex::new(Coordinator::default()));
    let (addr, task) = listen(FakeCoordinator(state.clone())).await;
    (addr, state, task)
}

async fn agent(corrupt: bool) -> (String, Arc<Mutex<Store>>) {
    let store = Arc::new(Mutex::new(Store::default()));
    let (addr, _) = listen(FakeAgent {
        store: store.clone(),
        corrupt,
    })
    .await;
    (addr, store)
}

async fn client(coordinators: Vec<String>) -> Client {
    Client::connect_with(coordinators, &keys(), PATIENCE)
        .await
        .unwrap()
}

fn large() -> Vec<u8> {
    (0..BLOB_CHUNK * 2 + 17).map(|i| (i % 251) as u8).collect()
}

#[tokio::test]
async fn a_blob_goes_up_in_chunks_and_comes_back_past_a_corrupt_holder() {
    let (bad, bad_store) = agent(true).await;
    let (good, good_store) = agent(false).await;
    let (addr, state, _task) = coordinator().await;
    state.lock().unwrap().belongs = vec![bad.clone(), good.clone()];
    let client = client(vec![addr]).await;

    let bytes = large();
    let blob = client.upload(bytes.clone()).await.unwrap();
    assert_eq!(blob, BlobId::of(&bytes));
    for store in [&bad_store, &good_store] {
        assert_eq!(store.lock().unwrap().chunks, 3);
        assert_eq!(store.lock().unwrap().blobs[&blob], bytes);
    }

    // A holder that is gone and one that lies come before the good one.
    state
        .lock()
        .unwrap()
        .holders
        .insert(blob, vec!["127.0.0.1:1".into(), bad, good]);
    assert_eq!(client.download(blob).await.unwrap(), bytes);

    // What is held is not sent again.
    client.upload(bytes).await.unwrap();
    assert_eq!(good_store.lock().unwrap().chunks, 3);

    let empty = client.upload(Vec::new()).await.unwrap();
    assert_eq!(client.download(empty).await.unwrap(), Vec::<u8>::new());
}

#[tokio::test]
async fn bytes_that_no_holder_gives_rightly_are_an_error() {
    let (bad, store) = agent(true).await;
    store
        .lock()
        .unwrap()
        .blobs
        .insert(BlobId::of(b"abc"), b"abc".to_vec());
    let (addr, state, _task) = coordinator().await;
    state.lock().unwrap().belongs = vec![bad];
    let client = client(vec![addr]).await;
    let error = client.download(BlobId::of(b"abc")).await.unwrap_err();
    assert!(matches!(error, Error::Blob { .. }), "{error}");
}

#[tokio::test]
async fn uploading_without_agents_says_so() {
    let (addr, _state, _task) = coordinator().await;
    let client = client(vec![addr]).await;
    let error = client.upload(b"abc".to_vec()).await.unwrap_err();
    assert!(matches!(error, Error::NoAgents), "{error}");
}

fn event(seq: u64, job: u32, kind: EventKind) -> Event {
    Event {
        seq,
        at_ns: seq,
        job: JobId(job),
        kind,
    }
}

fn events(events: Vec<Event>, finished: bool) -> Response {
    Response::Events { events, finished }
}

fn done(seq: u64, job: u32) -> Event {
    event(seq, job, EventKind::Finished(Outcome::Succeeded))
}

fn cursors(state: &Mutex<Coordinator>) -> Vec<u64> {
    state
        .lock()
        .unwrap()
        .seen
        .iter()
        .filter_map(|request| match request {
            Request::Events { after, .. } => Some(*after),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn following_carries_on_at_a_new_leader_without_losing_or_repeating() {
    let (first, old, _old_task) = coordinator().await;
    let (second, new, _new_task) = coordinator().await;
    let term = 1u64 << 48;
    old.lock().unwrap().script = VecDeque::from([
        events(
            vec![event(1, 0, EventKind::Log("a".into())), done(2, 0)],
            false,
        ),
        events(Vec::new(), false),
        Response::NotLeader(Some(second.clone())),
    ]);
    new.lock().unwrap().script = VecDeque::from([
        // The new leader tells the first outcome again, and nothing else.
        events(vec![done(term + 1, 0)], false),
        events(vec![done(term + 2, 1)], true),
    ]);
    let client = client(vec![first, second]).await;

    let mut follow = client.follow(BuildId::new());
    let mut seen = Vec::new();
    while let Some(event) = follow.next().await.unwrap() {
        seen.push((event.seq, event.job.0));
    }
    assert_eq!(seen, [(1, 0), (2, 0), (term + 2, 1)]);
    assert_eq!(follow.cursor(), term + 2);
    assert_eq!(cursors(&old), [0, 2, 2]);
    assert_eq!(cursors(&new), [2, term + 1]);
}

#[tokio::test]
async fn following_moves_on_when_a_coordinator_dies() {
    let (first, old, old_task) = coordinator().await;
    let (second, new, _new_task) = coordinator().await;
    old.lock().unwrap().script = VecDeque::from([events(vec![done(1, 0)], false)]);
    new.lock().unwrap().script = VecDeque::from([events(vec![done(5, 1)], true)]);
    let client = client(vec![first, second]).await;

    let mut follow = client.follow(BuildId::new());
    assert_eq!(follow.next().await.unwrap().unwrap().seq, 1);
    old_task.abort();
    assert!(old_task.await.is_err());
    assert_eq!(follow.next().await.unwrap().unwrap().seq, 5);
    assert_eq!(follow.next().await.unwrap(), None);
    assert_eq!(cursors(&new), [1]);
}

fn submission() -> Submission {
    let mut graph = Graph::new();
    graph
        .add(JobSpec::new("a", "demo.a", LaneKind::Cpu))
        .unwrap();
    Submission {
        build: BuildId::new(),
        label: "test".into(),
        graph,
        inputs: vec![BlobId::of(b"a")],
        requirements: Vec::new(),
        policy: Default::default(),
    }
}

#[tokio::test]
async fn a_submission_is_sent_again_until_a_leader_takes_it() {
    let (first, old, _old_task) = coordinator().await;
    let (second, new, _new_task) = coordinator().await;
    old.lock().unwrap().script = VecDeque::from([
        Response::NotLeader(None),
        Response::NotLeader(Some(second.clone())),
    ]);
    new.lock().unwrap().script = VecDeque::from([
        Response::NotLeader(Some(first.clone())),
        Response::Accepted { set: 3 },
    ]);
    // While there is no leader the client asks around.
    old.lock()
        .unwrap()
        .script
        .push_back(Response::NotLeader(Some(second.clone())));
    let client = client(vec![first, second]).await;
    let submission = submission();
    assert_eq!(client.submit(&submission).await.unwrap(), 3);
    for state in [&old, &new] {
        let seen = &state.lock().unwrap().seen;
        let sent = seen
            .iter()
            .filter(|request| matches!(request, Request::Submit(s) if *s == submission));
        assert!(sent.count() >= 1);
    }
}

#[tokio::test]
async fn a_refusal_names_what_is_missing() {
    let (addr, state, _task) = coordinator().await;
    state.lock().unwrap().script = VecDeque::from([Response::Refused(CheckAnswer {
        set: 1,
        verdict: Verdict::WillNot(vec!["no builder \"demo.a\"".into()]),
        mismatches: Vec::new(),
    })]);
    let client = client(vec![addr]).await;
    let error = client.submit(&submission()).await.unwrap_err();
    assert!(matches!(error, Error::Refused(_)));
    assert!(error.to_string().contains("no builder \"demo.a\""));
}

#[test]
fn a_plugin_is_uploaded_signed_and_added_from_blocking_code() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (agent_addr, store, addr, state) = runtime.block_on(async {
        let (agent_addr, store) = agent(false).await;
        let (addr, state, _) = coordinator().await;
        (agent_addr, store, addr, state)
    });
    state.lock().unwrap().belongs = vec![agent_addr];
    let path = std::env::temp_dir().join(format!("nebula-client-{}", BuildId::new()));
    std::fs::write(&path, b"library").unwrap();

    let client = blocking::Client::connect_with(vec![addr], &keys(), PATIENCE).unwrap();
    let plugin = NewPlugin {
        id: "demo".into(),
        version: "1".into(),
        host_version: "h".into(),
        builders: Vec::new(),
        files: vec![NewFile {
            platform: "linux-x86_64".into(),
            name: "demo.so".into(),
            path: path.clone(),
        }],
    };
    let signing = sign::Private::new(&key('4'));
    let set = client.put_plugin(&plugin, Some(&signing));
    std::fs::remove_file(&path).unwrap();
    assert_eq!(set.unwrap(), 7);

    let entry: PluginEntry = state
        .lock()
        .unwrap()
        .seen
        .iter()
        .find_map(|request| match request {
            Request::ChangePlugins(PluginChange::Put(entry)) => Some(entry.clone()),
            _ => None,
        })
        .unwrap();
    assert!(signing.public().verify(&entry, 0));
    assert_eq!(entry.files[0].size, 7);
    assert!(store
        .lock()
        .unwrap()
        .blobs
        .contains_key(&entry.files[0].blob));
}
