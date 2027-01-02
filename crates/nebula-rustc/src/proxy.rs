//! The proxy between one machine's sccache and the cluster of the shared cache.
//!
//! sccache's own cluster client does not recover from a failover: it sends
//! commands with no time limit, retries them with a wait that doubles up to
//! eleven minutes, and a compile waits for its write to the cache. sccache has
//! no setting for any of that. So sccache is told of one plain server, this
//! one, which follows the cluster itself and answers every command within a
//! few seconds whatever state the cluster is in. A read that cannot be served
//! is answered as a miss and a write that cannot be made is dropped, so that a
//! dead cache only means compiling without one.

use std::collections::HashMap;
use std::io::{self, BufReader, BufWriter, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::cluster::{self, Node, Reply};

/// What a proxy is told.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Addresses of nodes of the cluster; any of them will do.
    pub nodes: Vec<String>,
    /// The password of the cluster, which sccache has to give too.
    pub password: String,
    /// How long a read waits for the cluster to get well before it is a miss.
    pub read_patience: Duration,
    /// How long a write waits for it before it is dropped.
    pub write_patience: Duration,
}

impl Settings {
    /// Read `NEBULA_CACHE_NODES`, `NEBULA_CACHE_PASSWORD`,
    /// `NEBULA_CACHE_READ_MS` and `NEBULA_CACHE_WRITE_MS`.
    pub fn from_env(var: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let millis = |name: &str, default: u64| {
            Duration::from_millis(var(name).and_then(|v| v.parse().ok()).unwrap_or(default))
        };
        let nodes: Vec<String> = var("NEBULA_CACHE_NODES")
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|a| !a.is_empty())
            .map(str::to_owned)
            .collect();
        if nodes.is_empty() {
            return Err("set NEBULA_CACHE_NODES".into());
        }
        Ok(Self {
            nodes,
            password: var("NEBULA_CACHE_PASSWORD")
                .filter(|p| !p.is_empty())
                .ok_or("set NEBULA_CACHE_PASSWORD")?,
            read_patience: millis("NEBULA_CACHE_READ_MS", 2000),
            write_patience: millis("NEBULA_CACHE_WRITE_MS", 3000),
        })
    }
}

/// How long a node gets to take a connection.
const CONNECT: Duration = Duration::from_millis(500);
/// How long one read from or write to a node may take. A large value is many
/// of them, so this does not limit its size.
const EXCHANGE: Duration = Duration::from_secs(2);
/// Between two attempts of one command.
const PAUSE: Duration = Duration::from_millis(50);
/// The key a node that has been failing is asked for, to see if it is well
/// again. Any answer will do, also that the key is served elsewhere.
const PROBE_KEY: &str = "nebula-cache-probe";
/// How often the cluster is asked who serves what, in calm and while a node is
/// failing.
const CALM: Duration = Duration::from_secs(2);
const TROUBLE: Duration = Duration::from_millis(200);
/// The most clients at once. sccache opens at most ten.
const MAX_CLIENTS: u64 = 256;

#[derive(Default)]
struct State {
    /// The primary of each range of slots.
    owners: Vec<(u16, u16, String)>,
    /// Single slots a node has said are elsewhere since the last look.
    moved: HashMap<u16, String>,
    /// Since when each node that is not answering has not been.
    outages: HashMap<String, Instant>,
    known: Vec<String>,
}

#[derive(Default)]
struct Counts {
    reads: AtomicU64,
    missed_for_trouble: AtomicU64,
    writes: AtomicU64,
    dropped_writes: AtomicU64,
}

struct Proxy {
    settings: Settings,
    state: Mutex<State>,
    counts: Counts,
    clients: AtomicU64,
}

/// One client's connections to the nodes.
#[derive(Default)]
struct Links(HashMap<String, BufReader<TcpStream>>);

impl Proxy {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Ask every known node who serves what, and believe the newest answer.
    fn look(&self) {
        let known = self.state().known.clone();
        let password = Some(self.settings.password.as_str());
        let views: Vec<Vec<Node>> = std::thread::scope(|scope| {
            #[expect(
                clippy::needless_collect,
                reason = "every node is asked before the first answer is waited for"
            )]
            let asked: Vec<_> = known
                .iter()
                .map(|addr| {
                    scope.spawn(move || {
                        cluster::ask(addr, password, &["CLUSTER", "NODES"], CONNECT)
                            .map(|text| cluster::parse_nodes(&text))
                    })
                })
                .collect();
            asked
                .into_iter()
                .filter_map(|a| a.join().ok()?.ok())
                .collect()
        });
        let Some(view) = views.iter().max_by_key(|v| cluster::newness(v)) else {
            return;
        };
        let mut state = self.state();
        state.outages.remove("");
        state.owners = view
            .iter()
            .filter(|n| n.primary.is_none())
            .flat_map(|n| {
                n.ranges
                    .iter()
                    .map(|(from, to)| (*from, *to, n.addr.clone()))
            })
            .collect();
        state.moved.clear();
        for node in view {
            if !state.known.contains(&node.addr) {
                state.known.push(node.addr.clone());
            }
        }
    }

    /// Ask each node that has been failing whether it is well again. Only
    /// this and a command that succeeds end an outage: commands that come
    /// while it lasts are answered at once and do not try the node, so that
    /// compiles far apart do not each wait for it again.
    fn probe(&self) {
        let failing: Vec<String> = self.state().outages.keys().cloned().collect();
        let password = Some(self.settings.password.as_str());
        for addr in failing {
            let well = cluster::connect(&addr, password, CONNECT, CONNECT)
                .and_then(|mut link| cluster::exchange(&mut link, &["GET", PROBE_KEY]))
                .is_ok_and(|reply| match reply {
                    Reply::Error(error) => error.starts_with("MOVED "),
                    _ => true,
                });
            if well {
                self.state().outages.remove(&addr);
            }
        }
    }

    fn follow(&self) {
        let mut looked = Instant::now();
        loop {
            // Short sleeps, so that trouble is acted on as soon as it starts.
            std::thread::sleep(TROUBLE);
            let in_trouble = !self.state().outages.is_empty();
            if in_trouble || looked.elapsed() >= CALM {
                self.look();
                self.probe();
                looked = Instant::now();
            }
        }
    }

    fn owner(&self, slot: u16) -> Option<String> {
        let state = self.state();
        state.moved.get(&slot).cloned().or_else(|| {
            state
                .owners
                .iter()
                .find(|(from, to, _)| (*from..=*to).contains(&slot))
                .map(|(_, _, addr)| addr.clone())
        })
    }

    /// Send a command to `addr`. A connection that was kept may have died
    /// since, so a failure on one is tried once more on a new one.
    fn send(&self, links: &mut Links, addr: &str, words: &[Vec<u8>]) -> io::Result<Reply> {
        if let Some(mut link) = links.0.remove(addr) {
            match cluster::exchange(&mut link, words) {
                Ok(reply) => {
                    links.0.insert(addr.to_owned(), link);
                    return Ok(reply);
                }
                // A node that is slow is not asked twice.
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    return Err(error)
                }
                Err(_) => {}
            }
        }
        let mut link = cluster::connect(addr, Some(&self.settings.password), CONNECT, EXCHANGE)?;
        let reply = cluster::exchange(&mut link, words)?;
        links.0.insert(addr.to_owned(), link);
        Ok(reply)
    }

    /// Run a command on the node that serves its key, waiting at most about
    /// `patience` for the cluster to get well. `None` if it could not be run.
    fn run(&self, links: &mut Links, words: &[Vec<u8>], patience: Duration) -> Option<Reply> {
        let slot = cluster::slot(&words[1]);
        let start = Instant::now();
        let mut redirects = 0;
        loop {
            let owner = self.owner(slot);
            let node = owner.as_deref().unwrap_or_default();
            let down = self.state().outages.get(node).copied();
            if down.is_some_and(|since| since.elapsed() >= patience) {
                return None;
            }
            if let Some(addr) = &owner {
                match self.send(links, addr, words) {
                    Ok(Reply::Error(error)) => {
                        // "MOVED <slot> <address>": follow it without waiting.
                        let moved = error
                            .strip_prefix("MOVED ")
                            .and_then(|rest| rest.split_whitespace().nth(1).map(str::to_owned));
                        if let Some(to) = moved.filter(|_| redirects < 3) {
                            redirects += 1;
                            self.state().moved.insert(slot, to);
                            continue;
                        }
                        // The node answers, and will not do this: say, a value
                        // it cannot hold. Waiting helps only if the cluster
                        // is changing.
                        let passing = ["MOVED", "CLUSTERDOWN", "READONLY", "LOADING", "TRYAGAIN"];
                        if !passing.iter().any(|p| error.starts_with(p)) {
                            return None;
                        }
                    }
                    Ok(reply) => {
                        self.state().outages.remove(addr);
                        return Some(reply);
                    }
                    Err(_) => {}
                }
            }
            // With no owner there is no node to remember the outage of, and
            // the empty name stands for it.
            let since = *self
                .state()
                .outages
                .entry(owner.unwrap_or_default())
                .or_insert_with(Instant::now);
            if since.elapsed() >= patience || start.elapsed() >= patience {
                return None;
            }
            std::thread::sleep(PAUSE);
        }
    }

    fn info(&self) -> String {
        let read = |n: &AtomicU64| n.load(Ordering::Relaxed);
        format!(
            "reads:{}\r\nmissed_for_trouble:{}\r\nwrites:{}\r\ndropped_writes:{}\r\n",
            read(&self.counts.reads),
            read(&self.counts.missed_for_trouble),
            read(&self.counts.writes),
            read(&self.counts.dropped_writes),
        )
    }

    /// Answer one command of sccache's.
    fn answer(&self, links: &mut Links, words: &[Vec<u8>]) -> Reply {
        let name = words[0].to_ascii_uppercase();
        let keyed = words.len() > 1;
        let count = |n: &AtomicU64| {
            n.fetch_add(1, Ordering::Relaxed);
        };
        match name.as_slice() {
            b"PING" => Reply::Simple("PONG".into()),
            // Said by the client library as it connects.
            b"CLIENT" | b"SELECT" => Reply::Simple("OK".into()),
            b"INFO" => Reply::Bulk(Some(self.info().into_bytes())),
            b"GET" | b"GETRANGE" if keyed => {
                count(&self.counts.reads);
                self.run(links, words, self.settings.read_patience)
                    .unwrap_or_else(|| {
                        count(&self.counts.missed_for_trouble);
                        Reply::Bulk(None)
                    })
            }
            b"SET" | b"SETEX" | b"DEL" if keyed => {
                count(&self.counts.writes);
                self.run(links, words, self.settings.write_patience)
                    .unwrap_or_else(|| {
                        count(&self.counts.dropped_writes);
                        // Not an error: sccache stops writing for good if its
                        // first write, when its server starts, is refused.
                        match name.as_slice() {
                            b"DEL" => Reply::Integer(0),
                            _ => Reply::Simple("OK".into()),
                        }
                    })
            }
            _ => Reply::Error("ERR the cache proxy does not know this command".into()),
        }
    }

    fn serve_client(&self, stream: TcpStream) -> io::Result<()> {
        stream.set_nodelay(true)?;
        // A client that stops reading does not hold a thread for ever.
        stream.set_write_timeout(Some(Duration::from_secs(60)))?;
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut writer = BufWriter::new(stream);
        let mut links = Links::default();
        let mut known = false;
        loop {
            let words = cluster::read_command(&mut reader)?;
            // Whoever can write the cache can run code in every build, so the
            // proxy asks for the password as the cluster does.
            let reply = if words[0].eq_ignore_ascii_case(b"AUTH") {
                known = words
                    .last()
                    .is_some_and(|p| p == self.settings.password.as_bytes());
                if known {
                    Reply::Simple("OK".into())
                } else {
                    Reply::Error("WRONGPASS invalid password".into())
                }
            } else if known {
                self.answer(&mut links, &words)
            } else {
                Reply::Error("NOAUTH Authentication required.".into())
            };
            reply.write(&mut writer)?;
            writer.flush()?;
        }
    }
}

/// Serve the clients that connect to `listener`, for ever.
pub fn serve(listener: TcpListener, settings: Settings) {
    let proxy = Arc::new(Proxy {
        state: Mutex::new(State {
            known: settings.nodes.clone(),
            ..State::default()
        }),
        settings,
        counts: Counts::default(),
        clients: AtomicU64::new(0),
    });
    // Before the first command, so that it does not have to wait.
    proxy.look();
    let follower = proxy.clone();
    std::thread::spawn(move || follower.follow());
    for stream in listener.incoming() {
        let Ok(stream) = stream else {
            // Out of file handles, say: do not spin.
            std::thread::sleep(PAUSE);
            continue;
        };
        if proxy.clients.fetch_add(1, Ordering::SeqCst) >= MAX_CLIENTS {
            proxy.clients.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        let proxy = proxy.clone();
        std::thread::spawn(move || {
            let _ = proxy.serve_client(stream);
            proxy.clients.fetch_sub(1, Ordering::SeqCst);
        });
    }
}
