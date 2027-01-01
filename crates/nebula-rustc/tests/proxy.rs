//! The cache proxy against a cluster of stand-ins: two primaries and a replica
//! that a failover promotes, each of which can be made to die or hang.

use std::collections::HashMap;
use std::io::{BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nebula_rustc::cluster::{self, Reply};
use nebula_rustc::proxy::{serve, Settings};

const PASSWORD: &str = "secret";
/// The patience the proxy is given here.
const PATIENCE: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Health {
    Up,
    Dead,
    Hung,
}

struct Cluster {
    addrs: Vec<String>,
    health: Vec<Health>,
    /// Which node serves the lower and the upper half of the slots.
    primaries: [usize; 2],
    epoch: u64,
    /// What each half holds; a replica has what its primary has.
    stored: [HashMap<Vec<u8>, Vec<u8>>; 2],
}

impl Cluster {
    fn nodes(&self) -> String {
        (0..self.addrs.len())
            .map(|i| match self.primaries.iter().position(|p| *p == i) {
                Some(half) => {
                    let slots = ["0-8191", "8192-16383"][half];
                    format!(
                        "n{i} {}@0 master - 0 0 {} connected {slots}\n",
                        self.addrs[i], self.epoch
                    )
                }
                None => format!("n{i} {}@0 slave n0 0 0 0 connected\n", self.addrs[i]),
            })
            .collect()
    }

    fn answer(&mut self, node: usize, words: &[Vec<u8>]) -> Reply {
        match words[0].as_slice() {
            b"AUTH" => Reply::Simple("OK".into()),
            b"CLUSTER" => Reply::Bulk(Some(self.nodes().into_bytes())),
            name => {
                let half = usize::from(cluster::slot(&words[1]) >= 8192);
                let owner = self.primaries[half];
                if owner != node {
                    let slot = cluster::slot(&words[1]);
                    return Reply::Error(format!("MOVED {slot} {}", self.addrs[owner]));
                }
                match name {
                    b"GET" => Reply::Bulk(self.stored[half].get(&words[1]).cloned()),
                    b"SET" => {
                        self.stored[half].insert(words[1].clone(), words[2].clone());
                        Reply::Simple("OK".into())
                    }
                    _ => Reply::Error("ERR unknown".into()),
                }
            }
        }
    }
}

fn node(cluster: Arc<Mutex<Cluster>>, index: usize, listener: TcpListener) {
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let cluster = cluster.clone();
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut writer = stream;
                while let Ok(words) = cluster::read_command(&mut reader) {
                    let health = cluster.lock().unwrap().health[index];
                    match health {
                        Health::Dead => return,
                        Health::Hung => std::thread::sleep(Duration::from_secs(60)),
                        Health::Up => {}
                    }
                    let reply = cluster.lock().unwrap().answer(index, &words);
                    if reply.write(&mut writer).is_err() {
                        return;
                    }
                }
            });
        }
    });
}

/// A cluster of three stand-ins and a client of a proxy in front of it.
struct Bed {
    cluster: Arc<Mutex<Cluster>>,
    proxy: String,
    client: BufReader<TcpStream>,
}

impl Bed {
    fn new() -> Self {
        let listeners: Vec<_> = (0..3)
            .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
            .collect();
        let cluster = Arc::new(Mutex::new(Cluster {
            addrs: listeners
                .iter()
                .map(|l| l.local_addr().unwrap().to_string())
                .collect(),
            health: vec![Health::Up; 3],
            primaries: [0, 1],
            epoch: 1,
            stored: Default::default(),
        }));
        for (i, listener) in listeners.into_iter().enumerate() {
            node(cluster.clone(), i, listener);
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy = listener.local_addr().unwrap().to_string();
        let settings = Settings {
            nodes: vec![cluster.lock().unwrap().addrs[1].clone()],
            password: PASSWORD.into(),
            read_patience: PATIENCE,
            write_patience: PATIENCE,
        };
        std::thread::spawn(move || serve(listener, settings));
        let client = connect(&proxy, PASSWORD);
        Self {
            cluster,
            proxy,
            client,
        }
    }

    fn send(&mut self, words: &[&str]) -> (Reply, Duration) {
        let start = Instant::now();
        let reply = cluster::exchange(&mut self.client, words).unwrap();
        (reply, start.elapsed())
    }

    fn health(&self, node: usize, health: Health) {
        self.cluster.lock().unwrap().health[node] = health;
    }

    /// A key served by the first primary, and one by the second.
    fn keys() -> [String; 2] {
        [0, 1].map(|half| {
            (0..)
                .map(|n| format!("key{n}"))
                .find(|k| usize::from(cluster::slot(k.as_bytes()) >= 8192) == half)
                .unwrap()
        })
    }
}

fn connect(proxy: &str, password: &str) -> BufReader<TcpStream> {
    cluster::connect(
        proxy,
        Some(password),
        Duration::from_secs(2),
        Duration::from_secs(30),
    )
    .unwrap()
}

fn value(text: &str) -> Reply {
    Reply::Bulk(Some(text.as_bytes().to_vec()))
}

fn ok() -> Reply {
    Reply::Simple("OK".into())
}

#[test]
fn keys_reach_the_primary_that_serves_them() {
    let mut bed = Bed::new();
    for key in Bed::keys() {
        assert_eq!(bed.send(&["GET", &key]).0, Reply::Bulk(None));
        assert_eq!(bed.send(&["SET", &key, "v"]).0, ok());
        assert_eq!(bed.send(&["GET", &key]).0, value("v"));
    }
    let stored = &bed.cluster.lock().unwrap().stored;
    assert!(stored.iter().all(|half| half.len() == 1));
}

#[test]
fn a_failover_is_followed_without_a_restart() {
    let mut bed = Bed::new();
    let [low, high] = Bed::keys();
    bed.send(&["SET", &low, "kept"]);
    bed.health(0, Health::Dead);
    // The replica is promoted while the read waits.
    let cluster = bed.cluster.clone();
    std::thread::spawn(move || {
        std::thread::sleep(PATIENCE / 3);
        let mut cluster = cluster.lock().unwrap();
        cluster.primaries[0] = 2;
        cluster.epoch += 1;
    });
    let (reply, took) = bed.send(&["GET", &low]);
    assert_eq!(reply, value("kept"));
    assert!(took < PATIENCE * 2, "{took:?}");
    let (reply, took) = bed.send(&["SET", &low, "new"]);
    assert_eq!(reply, ok());
    assert!(took < PATIENCE / 2, "{took:?}");
    assert_eq!(bed.send(&["GET", &high]).0, Reply::Bulk(None));
}

#[test]
fn a_dead_cluster_is_a_miss_and_not_a_wait() {
    let mut bed = Bed::new();
    let [low, _] = Bed::keys();
    bed.send(&["SET", &low, "kept"]);
    (0..3).for_each(|n| bed.health(n, Health::Dead));
    let (reply, first) = bed.send(&["GET", &low]);
    assert_eq!(reply, Reply::Bulk(None));
    assert!(first < PATIENCE * 2, "{first:?}");
    // Once it is known to be dead, nothing waits for it.
    let start = Instant::now();
    for _ in 0..20 {
        assert_eq!(bed.send(&["GET", &low]).0, Reply::Bulk(None));
        // A refusal would stop sccache from writing for good.
        assert_eq!(bed.send(&["SET", &low, "lost"]).0, ok());
    }
    assert!(start.elapsed() < PATIENCE, "{:?}", start.elapsed());
    // Nor does a compile that comes long after.
    std::thread::sleep(PATIENCE * 6);
    let (reply, took) = bed.send(&["GET", &low]);
    assert_eq!(reply, Reply::Bulk(None));
    assert!(took < PATIENCE / 2, "{took:?}");
    (0..3).for_each(|n| bed.health(n, Health::Up));
    std::thread::sleep(Duration::from_millis(600));
    assert_eq!(bed.send(&["GET", &low]).0, value("kept"));
    let (info, _) = bed.send(&["INFO"]);
    let Reply::Bulk(Some(info)) = info else {
        panic!("{info:?}");
    };
    let info = String::from_utf8(info).unwrap();
    assert!(info.contains("dropped_writes:20\r\n"), "{info}");
}

#[test]
fn a_hung_node_does_not_hang_a_command() {
    let mut bed = Bed::new();
    let [low, high] = Bed::keys();
    bed.health(0, Health::Hung);
    let (reply, took) = bed.send(&["GET", &low]);
    assert_eq!(reply, Reply::Bulk(None));
    assert!(took < Duration::from_secs(5), "{took:?}");
    let (reply, took) = bed.send(&["SET", &high, "v"]);
    assert_eq!(reply, ok());
    assert!(took < PATIENCE, "{took:?}");
}

#[test]
fn the_password_is_asked_for() {
    let bed = Bed::new();
    let mut stranger = cluster::connect(
        &bed.proxy,
        None,
        Duration::from_secs(2),
        Duration::from_secs(5),
    )
    .unwrap();
    for words in [&["GET", "k"][..], &["AUTH", "guess"], &["SET", "k", "v"]] {
        let reply = cluster::exchange(&mut stranger, words).unwrap();
        assert!(matches!(reply, Reply::Error(_)), "{words:?}: {reply:?}");
    }
    stranger.get_mut().write_all(b"nonsense\r\n").unwrap();
    assert!(cluster::read_reply(&mut stranger).is_err());
}
