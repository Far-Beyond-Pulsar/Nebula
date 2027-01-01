//! The little of the Redis protocol and of cluster mode that the watcher and
//! the proxy of the shared cache need. See `deploy/cache/README.md`.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

/// The number of slots of a cluster.
pub const SLOTS: u16 = 16384;
/// The longest value read, which is Redis's own limit.
const MAX_BULK: usize = 512 << 20;
/// The longest line read.
const MAX_LINE: u64 = 64 << 10;

/// A reply of a node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reply {
    Simple(String),
    Error(String),
    Integer(i64),
    /// `None` is the reply for a value that is not there.
    Bulk(Option<Vec<u8>>),
}

impl Reply {
    /// Write the reply as the protocol does.
    pub fn write(&self, to: &mut impl Write) -> io::Result<()> {
        match self {
            Reply::Simple(text) => write!(to, "+{text}\r\n"),
            Reply::Error(text) => write!(to, "-{text}\r\n"),
            Reply::Integer(n) => write!(to, ":{n}\r\n"),
            Reply::Bulk(None) => to.write_all(b"$-1\r\n"),
            Reply::Bulk(Some(bytes)) => write_bulk(to, bytes),
        }
    }
}

fn write_bulk(to: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    write!(to, "${}\r\n", bytes.len())?;
    to.write_all(bytes)?;
    to.write_all(b"\r\n")
}

/// Write `words` as the protocol writes a command.
pub fn write_command<W: AsRef<[u8]>>(to: &mut impl Write, words: &[W]) -> io::Result<()> {
    write!(to, "*{}\r\n", words.len())?;
    for word in words {
        write_bulk(to, word.as_ref())?;
    }
    Ok(())
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("unexpected \"{what}\""))
}

fn read_line(from: &mut impl BufRead) -> io::Result<String> {
    let mut line = String::new();
    if from.take(MAX_LINE).read_line(&mut line)? == 0 {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    match line.strip_suffix('\n') {
        Some(text) => Ok(text.trim_end_matches('\r').to_owned()),
        None => Err(bad("a line with no end")),
    }
}

fn read_bulk(from: &mut impl BufRead, length: &str) -> io::Result<Vec<u8>> {
    let length: usize = length.parse().map_err(|_| bad(length))?;
    if length > MAX_BULK {
        return Err(bad("a value that is too large"));
    }
    // Memory is taken as the bytes arrive, not as the length claims.
    let mut body = Vec::new();
    from.take(length as u64 + 2).read_to_end(&mut body)?;
    if body.len() != length + 2 {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    body.truncate(length);
    Ok(body)
}

/// Read one reply. Arrays are not read, since nothing asked here answers one.
pub fn read_reply(from: &mut impl BufRead) -> io::Result<Reply> {
    let line = read_line(from)?;
    let (kind, rest) = line.split_at_checked(1).ok_or_else(|| bad(&line))?;
    Ok(match kind {
        "+" => Reply::Simple(rest.to_owned()),
        "-" => Reply::Error(rest.to_owned()),
        ":" => Reply::Integer(rest.parse().map_err(|_| bad(&line))?),
        "$" if rest == "-1" => Reply::Bulk(None),
        "$" => Reply::Bulk(Some(read_bulk(from, rest)?)),
        _ => return Err(bad(&line)),
    })
}

/// Read one command a client sent: an array of strings.
pub fn read_command(from: &mut impl BufRead) -> io::Result<Vec<Vec<u8>>> {
    let line = read_line(from)?;
    let count: usize = line
        .strip_prefix('*')
        .and_then(|n| n.parse().ok())
        .filter(|n| (1..=64).contains(n))
        .ok_or_else(|| bad(&line))?;
    (0..count)
        .map(|_| {
            let line = read_line(from)?;
            let length = line.strip_prefix('$').ok_or_else(|| bad(&line))?;
            read_bulk(from, length)
        })
        .collect()
}

/// Connect to `addr` and say the password. Every read and write then gives up
/// after `patience`.
pub fn connect(
    addr: &str,
    password: Option<&str>,
    connect: Duration,
    patience: Duration,
) -> io::Result<BufReader<TcpStream>> {
    let socket = addr
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| io::Error::other("no such address"))?;
    let stream = TcpStream::connect_timeout(&socket, connect)?;
    stream.set_read_timeout(Some(patience))?;
    stream.set_write_timeout(Some(patience))?;
    stream.set_nodelay(true)?;
    let mut stream = BufReader::new(stream);
    if let Some(password) = password {
        if let Reply::Error(error) = exchange(&mut stream, &["AUTH", password])? {
            return Err(io::Error::other(error));
        }
    }
    Ok(stream)
}

/// Send one command and read its reply.
pub fn exchange<W: AsRef<[u8]>>(
    stream: &mut BufReader<TcpStream>,
    words: &[W],
) -> io::Result<Reply> {
    let mut command = Vec::new();
    write_command(&mut command, words)?;
    stream.get_mut().write_all(&command)?;
    read_reply(stream)
}

/// One command on one new connection, so that a dead node is never trusted
/// for a connection it made while alive. An error reply is an error.
pub fn ask(
    addr: &str,
    password: Option<&str>,
    words: &[&str],
    patience: Duration,
) -> io::Result<String> {
    let mut stream = connect(addr, password, patience, patience)?;
    match exchange(&mut stream, words)? {
        Reply::Simple(text) => Ok(text),
        Reply::Bulk(Some(bytes)) => String::from_utf8(bytes).map_err(io::Error::other),
        Reply::Error(error) => Err(io::Error::other(error)),
        other => Err(bad(&format!("{other:?}"))),
    }
}

/// A node as `CLUSTER NODES` tells it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub id: String,
    pub addr: String,
    /// The node it replicates; `None` for a primary.
    pub primary: Option<String>,
    pub epoch: u64,
    /// The slots it serves, as ranges that include both ends.
    pub ranges: Vec<(u16, u16)>,
}

impl Node {
    /// How many slots it serves.
    pub fn slots(&self) -> u32 {
        self.ranges
            .iter()
            .map(|(from, to)| u32::from(*to) + 1 - u32::from(*from))
            .sum()
    }
}

pub fn parse_nodes(text: &str) -> Vec<Node> {
    text.lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            let id = words.next()?.to_owned();
            let addr = words.next()?.split(['@', ',']).next()?.to_owned();
            let flags = words.next()?;
            let primary = words.next()?;
            let epoch = words.nth(2)?.parse().ok()?;
            let _link = words.next()?;
            let ranges = words
                .filter(|range| !range.starts_with('['))
                .filter_map(|range| {
                    let (from, to) = range.split_once('-').unwrap_or((range, range));
                    let (from, to) = (from.parse().ok()?, to.parse().ok()?);
                    (from <= to && to < SLOTS).then_some((from, to))
                })
                .collect();
            let replica = flags.split(',').any(|f| f == "slave" || f == "replica");
            Some(Node {
                id,
                addr,
                primary: replica.then(|| primary.to_owned()),
                epoch,
                ranges,
            })
        })
        .collect()
}

/// How new a node's view of the cluster is.
pub fn newness(view: &[Node]) -> (u64, u32) {
    (
        view.iter().map(|n| n.epoch).max().unwrap_or(0),
        view.iter().map(Node::slots).sum(),
    )
}

/// The slot a key belongs to: CRC16 (XMODEM) of the key, or of the part
/// between the first braces if there is one and it is not empty.
pub fn slot(key: &[u8]) -> u16 {
    let tag = key
        .iter()
        .position(|b| *b == b'{')
        .map(|open| &key[open + 1..])
        .and_then(|rest| {
            let close = rest.iter().position(|b| *b == b'}')?;
            (close > 0).then(|| &rest[..close])
        });
    let mut crc: u16 = 0;
    for byte in tag.unwrap_or(key) {
        crc ^= u16::from(*byte) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x1021
            } else {
                crc << 1
            };
        }
    }
    crc % SLOTS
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

    #[test]
    fn nodes_are_read() {
        let view = parse_nodes(NODES);
        assert_eq!(view.len(), 4);
        assert_eq!(view[0].addr, "127.0.0.1:7000");
        assert_eq!(view[0].slots(), 5461);
        assert_eq!(view[3].primary.as_deref(), Some("aa"));
        assert_eq!(newness(&view), (7, u32::from(SLOTS)));
    }

    #[test]
    fn keys_have_the_slots_of_redis() {
        assert_eq!(slot(b"foo"), 12182);
        assert_eq!(slot(b"123456789"), 0x31C3);
        assert_eq!(slot(b"{foo}.bar"), slot(b"foo"));
        assert_eq!(slot(b"a{}b"), slot(b"a{}b"));
        assert_ne!(slot(b"a{}b"), slot(b""));
    }

    #[test]
    fn the_protocol_is_read_back() {
        for reply in [
            Reply::Simple("OK".into()),
            Reply::Error("ERR no".into()),
            Reply::Integer(-3),
            Reply::Bulk(None),
            Reply::Bulk(Some(b"a\r\n\0b".to_vec())),
        ] {
            let mut bytes = Vec::new();
            reply.write(&mut bytes).unwrap();
            assert_eq!(read_reply(&mut &bytes[..]).unwrap(), reply);
        }
        let mut bytes = Vec::new();
        write_command(&mut bytes, &["PING"]).unwrap();
        assert_eq!(bytes, b"*1\r\n$4\r\nPING\r\n");
        assert_eq!(read_command(&mut &bytes[..]).unwrap(), [b"PING".to_vec()]);
        assert!(read_reply(&mut &b"$10\r\nshort"[..]).is_err());
        assert!(read_reply(&mut &b"+no end"[..]).is_err());
    }
}
