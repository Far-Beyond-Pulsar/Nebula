//! Promotes a replica when a primary of the cache cluster dies.
//!
//! Garnet replicates but never fails over by itself: something outside has to
//! send a replica `CLUSTER FAILOVER TAKEOVER`. This PINGs every primary, and
//! after enough misses in a row sends that to one of its replicas. A node that
//! comes back without slots is made a replica of whoever lacks one. Run one
//! watcher for a cluster, not several: two could promote two replicas of one
//! primary.
//!
//! It is told, through the environment, `NEBULA_CACHE_NODES` (addresses
//! separated by commas; any of the nodes will do), `NEBULA_CACHE_PASSWORD`,
//! `NEBULA_CACHE_PING_MS` and `NEBULA_CACHE_MISSES`.

use std::collections::{BTreeSet, HashMap};
use std::io::{self, BufRead, BufReader, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

/// The number of slots of a cluster.
const SLOTS: u32 = 16384;
/// The longest reply read.
const MAX_REPLY: usize = 1 << 20;

/// One command on one new connection, so that a dead node is never trusted
/// for a connection it made while alive.
fn ask(
    addr: &str,
    password: Option<&str>,
    words: &[&str],
    patience: Duration,
) -> io::Result<String> {
    let socket = addr
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| io::Error::other("no such address"))?;
    let stream = TcpStream::connect_timeout(&socket, patience)?;
    stream.set_read_timeout(Some(patience))?;
    stream.set_write_timeout(Some(patience))?;
    let mut reader = BufReader::new(&stream);
    if let Some(password) = password {
        (&stream).write_all(&command(&["AUTH", password]))?;
        reply(&mut reader)?;
    }
    (&stream).write_all(&command(words))?;
    reply(&mut reader)
}

/// `words` as the Redis protocol writes a command.
fn command(words: &[&str]) -> Vec<u8> {
    let mut out = format!("*{}\r\n", words.len());
    for word in words {
        out.push_str(&format!("${}\r\n{word}\r\n", word.len()));
    }
    out.into_bytes()
}

/// Read a simple, error or bulk string. An error reply is an error.
fn reply(from: &mut impl BufRead) -> io::Result<String> {
    let mut line = String::new();
    from.read_line(&mut line)?;
    let line = line.trim_end();
    let bad = || io::Error::other(format!("unexpected reply \"{line}\""));
    match line.split_at_checked(1).ok_or_else(bad)? {
        ("+", text) => Ok(text.to_owned()),
        ("-", error) => Err(io::Error::other(error.to_owned())),
        ("$", length) => {
            let length: usize = length.parse().map_err(|_| bad())?;
            if length > MAX_REPLY {
                return Err(bad());
            }
            let mut body = vec![0; length + 2];
            from.read_exact(&mut body)?;
            body.truncate(length);
            String::from_utf8(body).map_err(io::Error::other)
        }
        _ => Err(bad()),
    }
}

/// A node as `CLUSTER NODES` tells it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Node {
    id: String,
    addr: String,
    /// The node it replicates; `None` for a primary.
    primary: Option<String>,
    epoch: u64,
    slots: u32,
}

fn parse_nodes(text: &str) -> Vec<Node> {
    text.lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            let id = words.next()?.to_owned();
            let addr = words.next()?.split(['@', ',']).next()?.to_owned();
            let flags = words.next()?;
            let primary = words.next()?;
            let epoch = words.nth(2)?.parse().ok()?;
            let _link = words.next()?;
            let slots = words
                .filter(|range| !range.starts_with('['))
                .filter_map(|range| {
                    let (from, to) = range.split_once('-').unwrap_or((range, range));
                    Some(to.parse::<u32>().ok()? + 1 - from.parse::<u32>().ok()?)
                })
                .sum();
            let replica = flags.split(',').any(|f| f == "slave" || f == "replica");
            Some(Node {
                id,
                addr,
                primary: replica.then(|| primary.to_owned()),
                epoch,
                slots,
            })
        })
        .collect()
}

/// How new a node's view of the cluster is.
fn newness(view: &[Node]) -> (u64, u32) {
    (
        view.iter().map(|n| n.epoch).max().unwrap_or(0),
        view.iter().map(|n| n.slots).sum(),
    )
}

#[derive(Debug, PartialEq, Eq)]
enum Action {
    /// Send `CLUSTER FAILOVER TAKEOVER` to the replica at this address.
    Promote { replica: String, dead: String },
    /// Make the node at `addr` a replica of `of`.
    Attach { addr: String, of: String },
}

/// What is remembered between two looks at the cluster.
#[derive(Default)]
struct Watch {
    /// Looks in a row at which a primary did not answer.
    missed: HashMap<String, u32>,
    /// Looks in a row at which a node was a primary without slots.
    idle: HashMap<String, u32>,
}

impl Watch {
    /// Decide what to do about `view`, in which the nodes of `up` answer.
    fn look(&mut self, view: &[Node], up: &BTreeSet<&str>, misses: u32) -> Vec<Action> {
        let mut actions = Vec::new();
        let serving = || view.iter().filter(|n| n.primary.is_none() && n.slots > 0);
        for primary in serving() {
            if up.contains(primary.addr.as_str()) {
                self.missed.remove(&primary.id);
                continue;
            }
            let missed = self.missed.entry(primary.id.clone()).or_default();
            *missed += 1;
            if *missed < misses {
                continue;
            }
            if let Some(replica) = view
                .iter()
                .find(|n| n.primary.as_deref() == Some(&primary.id) && up.contains(n.addr.as_str()))
            {
                // Give the promotion as long again to show before repeating it.
                *missed = 0;
                actions.push(Action::Promote {
                    replica: replica.addr.clone(),
                    dead: primary.addr.clone(),
                });
            }
        }

        // Only a whole cluster is repaired: one being formed has primaries
        // without slots on purpose.
        let whole = serving().map(|n| n.slots).sum::<u32>() == SLOTS;
        let mut lacking: Vec<&Node> = serving()
            .filter(|p| up.contains(p.addr.as_str()))
            .filter(|p| {
                !view
                    .iter()
                    .any(|n| n.primary.as_deref() == Some(&p.id) && up.contains(n.addr.as_str()))
            })
            .collect();
        for node in view {
            let spare = node.primary.is_none() && node.slots == 0;
            if !(whole && spare && up.contains(node.addr.as_str())) {
                self.idle.remove(&node.id);
                continue;
            }
            let idle = self.idle.entry(node.id.clone()).or_default();
            *idle += 1;
            if *idle >= misses {
                if let Some(primary) = lacking.pop() {
                    *idle = 0;
                    actions.push(Action::Attach {
                        addr: node.addr.clone(),
                        of: primary.id.clone(),
                    });
                }
            }
        }
        actions
    }
}

fn main() {
    let var = |name: &str| std::env::var(name).ok();
    let number =
        |name: &str, default: u64| var(name).and_then(|v| v.parse().ok()).unwrap_or(default);
    let seeds: Vec<String> = var("NEBULA_CACHE_NODES")
        .unwrap_or_else(|| "127.0.0.1:7000,127.0.0.1:7001,127.0.0.1:7002".into())
        .split(',')
        .map(str::to_owned)
        .collect();
    let password = var("NEBULA_CACHE_PASSWORD");
    let password = password.as_deref();
    let interval = Duration::from_millis(number("NEBULA_CACHE_PING_MS", 500));
    let misses = number("NEBULA_CACHE_MISSES", 4).max(1) as u32;
    let started = Instant::now();
    let say = |text: String| println!("{:.1}s {text}", started.elapsed().as_secs_f64());
    say(format!(
        "watching, {misses} misses {interval:?} apart before a failover"
    ));

    let mut watch = Watch::default();
    let mut known: BTreeSet<String> = seeds.into_iter().collect();
    loop {
        let views: Vec<(String, Vec<Node>)> = known
            .iter()
            .filter_map(|addr| {
                let text = ask(addr, password, &["CLUSTER", "NODES"], interval).ok()?;
                Some((addr.clone(), parse_nodes(&text)))
            })
            .collect();
        if let Some((_, view)) = views.iter().max_by_key(|(_, view)| newness(view)) {
            known.extend(view.iter().map(|n| n.addr.clone()));
            let up: BTreeSet<&str> = view
                .iter()
                .map(|n| n.addr.as_str())
                .filter(|addr| ask(addr, password, &["PING"], interval).is_ok_and(|r| r == "PONG"))
                .collect();
            for action in watch.look(view, &up, misses) {
                let (addr, words, what) = match &action {
                    Action::Promote { replica, dead } => (
                        replica,
                        vec!["CLUSTER", "FAILOVER", "TAKEOVER"],
                        format!("{dead} is not answering: promoting {replica}"),
                    ),
                    Action::Attach { addr, of } => (
                        addr,
                        vec!["CLUSTER", "REPLICATE", of.as_str()],
                        format!("{addr} serves nothing: making it a replica of {of}"),
                    ),
                };
                match ask(addr, password, &words, Duration::from_secs(10)) {
                    Ok(answer) => say(format!("{what}: {answer}")),
                    Err(error) => say(format!("{what} failed: {error}")),
                }
            }
        } else {
            say("no node answers".into());
        }
        std::thread::sleep(interval);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NODES: &str = "\
aa 127.0.0.1:7000@17000,host myself,master - 0 0 1 connected 0-5460
bb 127.0.0.1:7001@17001,host master - 0 0 2 connected 5461-10922
cc 127.0.0.1:7002@17002 master - 0 0 3 connected 10923-16383
dd 127.0.0.1:7003@17003,host slave aa 0 0 7 connected
";

    fn all<'a>(view: &'a [Node], but: &str) -> BTreeSet<&'a str> {
        view.iter()
            .map(|n| n.addr.as_str())
            .filter(|a| !a.ends_with(but))
            .collect()
    }

    #[test]
    fn nodes_are_read() {
        let view = parse_nodes(NODES);
        assert_eq!(view.len(), 4);
        assert_eq!(view[0].addr, "127.0.0.1:7000");
        assert_eq!(view[0].slots, 5461);
        assert_eq!(view[3].primary.as_deref(), Some("aa"));
        assert_eq!(newness(&view), (7, SLOTS));
    }

    #[test]
    fn a_replica_is_promoted_after_enough_misses() {
        let view = parse_nodes(NODES);
        let mut watch = Watch::default();
        let up = all(&view, "7000");
        assert_eq!(watch.look(&view, &up, 2), []);
        assert_eq!(
            watch.look(&view, &up, 2),
            [Action::Promote {
                replica: "127.0.0.1:7003".into(),
                dead: "127.0.0.1:7000".into()
            }]
        );
        // It is not sent again at once.
        assert_eq!(watch.look(&view, &up, 2), []);
    }

    #[test]
    fn a_node_that_came_back_is_attached() {
        let view = parse_nodes(&format!(
            "{NODES}ee 127.0.0.1:7004@17004 master - 0 0 4 connected\n"
        ));
        let mut watch = Watch::default();
        let up = all(&view, "none");
        assert_eq!(watch.look(&view, &up, 2), []);
        let actions = watch.look(&view, &up, 2);
        assert!(
            matches!(&actions[..], [Action::Attach { addr, of }] if addr.ends_with("7004") && of != "aa"),
            "{actions:?}"
        );
    }

    #[test]
    fn replies_are_read() {
        assert_eq!(reply(&mut &b"+PONG\r\n"[..]).unwrap(), "PONG");
        assert_eq!(reply(&mut &b"$3\r\nabc\r\n"[..]).unwrap(), "abc");
        assert!(reply(&mut &b"-ERR no\r\n"[..]).is_err());
        assert_eq!(command(&["PING"]), b"*1\r\n$4\r\nPING\r\n");
    }
}
