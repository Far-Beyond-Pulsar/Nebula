use std::sync::Arc;
use std::time::Duration;

use nebula_net::{serve, sign, Cluster, Conn, Handler, Key, Keys};
use nebula_proto::wire::{Request, Response, Role};
use nebula_proto::{BlobId, PluginEntry, PluginFile};
use tokio::net::TcpListener;

struct Answer(Response);

impl Handler for Answer {
    async fn handle(&self, _: Role, request: Request) -> Response {
        match request {
            Request::PutBlob { data, .. } => Response::Blob {
                total: data.len() as u64,
                data,
            },
            _ => self.0.clone(),
        }
    }
}

async fn start(keys: Keys, response: Response) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    tokio::spawn(serve(listener, keys, Arc::new(Answer(response))));
    addr
}

fn keys() -> Keys {
    Keys {
        cluster: Some(Key::generate()),
        submit: Some(Key::generate()),
        admin: Some(Key::generate()),
    }
}

#[tokio::test]
async fn only_the_right_key_gets_in_and_roles_are_kept() {
    let keys = keys();
    let addr = start(keys.clone(), Response::Ok).await;
    let submit = keys.submit.clone().unwrap();
    assert!(Conn::connect(&addr, Role::Client, &Key::generate())
        .await
        .is_err());
    assert!(Conn::connect(&addr, Role::Admin, &submit).await.is_err());
    let mut conn = Conn::connect(&addr, Role::Client, &submit).await.unwrap();
    let denied = Cluster::exchange(&mut conn, &Request::SetSettings(Default::default()))
        .await
        .unwrap();
    assert_eq!(denied, Response::Denied);
}

#[tokio::test]
async fn large_messages_arrive_whole() {
    let keys = keys();
    let addr = start(keys.clone(), Response::Ok).await;
    let mut conn = Conn::connect(&addr, Role::Client, &keys.submit.unwrap())
        .await
        .unwrap();
    let data: Vec<u8> = (0..1_000_000u32).map(|i| i as u8).collect();
    let request = Request::PutBlob {
        blob: BlobId::of(&data),
        offset: 0,
        total: data.len() as u64,
        data: data.clone(),
    };
    for _ in 0..3 {
        let response = Cluster::exchange(&mut conn, &request).await.unwrap();
        assert!(matches!(response, Response::Blob { data: d, .. } if d == data));
    }
}

#[tokio::test]
async fn a_call_finds_the_leader_past_dead_and_following_coordinators() {
    let keys = keys();
    let leader = start(keys.clone(), Response::Ok).await;
    let follower = start(keys.clone(), Response::NotLeader(Some(leader))).await;
    let cluster = Cluster::new(
        vec!["127.0.0.1:1".into(), follower],
        Role::Client,
        keys.submit.unwrap(),
    );
    let response = cluster
        .call(&Request::Cluster, Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(response, Response::Ok);
}

/// A coordinator that is cut off the network: it has the connection and the
/// request, and no answer ever comes.
struct Silent;

impl Handler for Silent {
    async fn handle(&self, _: Role, _: Request) -> Response {
        std::future::pending().await
    }
}

#[tokio::test]
async fn a_call_leaves_a_coordinator_that_never_answers() {
    let keys = keys();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let silent = listener.local_addr().unwrap().to_string();
    tokio::spawn(serve(listener, keys.clone(), Arc::new(Silent)));
    let leader = start(keys.clone(), Response::Ok).await;
    let cluster = Cluster::new(vec![silent, leader], Role::Client, keys.submit.unwrap());
    let started = std::time::Instant::now();
    let response = cluster
        .call(&Request::Cluster, Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(response, Response::Ok);
    assert!(
        started.elapsed() < Duration::from_secs(8),
        "{:?}",
        started.elapsed()
    );
}

#[test]
fn an_altered_plugin_does_not_verify() {
    let private = sign::Private::new(&Key::generate());
    let mut plugin = PluginEntry {
        id: "p".into(),
        version: "1".into(),
        host_version: "h".into(),
        builders: Vec::new(),
        files: vec![PluginFile {
            platform: "linux-x86_64".into(),
            name: "p.so".into(),
            blob: BlobId::of(b"code"),
            size: 4,
            signature: None,
        }],
    };
    let public = private.public();
    assert!(!public.verify(&plugin, 0));
    private.sign(&mut plugin);
    assert!(public.verify(&plugin, 0));
    assert_eq!(public.to_hex().parse::<sign::Public>().unwrap(), public);
    plugin.files[0].blob = BlobId::of(b"other");
    assert!(!public.verify(&plugin, 0));
}
