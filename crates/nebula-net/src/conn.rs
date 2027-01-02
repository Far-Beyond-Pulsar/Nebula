use std::time::Duration;

use nebula_proto::wire::{Role, PROTOCOL};
use serde::de::DeserializeOwned;
use serde::Serialize;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::{Key, Keys};

const NOISE: &str = "Noise_NNpsk0_25519_ChaChaPoly_SHA256";
/// The largest Noise message, and of it the largest plain part.
const NOISE_MAX: usize = 65535;
const PLAIN_MAX: usize = NOISE_MAX - 16;
/// The largest message a side accepts.
const MESSAGE_MAX: usize = 64 << 20;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("connection: {0}")]
    Io(#[from] std::io::Error),
    /// The key is wrong, or the other end is not Nebula.
    #[error("handshake: {0}")]
    Handshake(String),
    #[error("malformed message: {0}")]
    Malformed(String),
    #[error("no key for this role")]
    NoKey,
    #[error("timed out")]
    Timeout,
}

impl From<snow::Error> for Error {
    fn from(error: snow::Error) -> Self {
        Error::Handshake(error.to_string())
    }
}

/// A TCP connection to `addr`. Windows refuses one for a moment when very many
/// were opened and closed ("only one usage of each socket address"), so that is
/// waited out, within the caller's patience.
async fn open(addr: &str) -> std::io::Result<TcpStream> {
    use std::io::ErrorKind::{AddrInUse, AddrNotAvailable};
    let mut wait = std::time::Duration::from_millis(50);
    loop {
        match TcpStream::connect(addr).await {
            Err(error) if matches!(error.kind(), AddrInUse | AddrNotAvailable) => {
                tokio::time::sleep(wait).await;
                wait *= 2;
            }
            other => return other,
        }
    }
}

/// One encrypted connection.
pub struct Conn {
    stream: TcpStream,
    noise: snow::TransportState,
    buffer: Vec<u8>,
}

fn role_byte(role: Role) -> u8 {
    match role {
        Role::Client => 1,
        Role::Admin => 2,
        Role::Agent => 3,
        Role::Peer => 4,
    }
}

fn builder<'a>(key: &'a Key, prologue: &'a [u8]) -> Result<snow::Builder<'a>, Error> {
    let params = NOISE
        .parse()
        .map_err(|_| Error::Handshake("parameters".into()))?;
    Ok(snow::Builder::new(params)
        .psk(0, &key.0)?
        .prologue(prologue)?)
}

fn prologue(role: u8) -> [u8; 5] {
    let v = PROTOCOL.to_le_bytes();
    [v[0], v[1], v[2], v[3], role]
}

async fn write_raw(stream: &mut TcpStream, body: &[u8]) -> std::io::Result<()> {
    stream.write_all(&(body.len() as u16).to_le_bytes()).await?;
    stream.write_all(body).await
}

async fn read_raw(stream: &mut TcpStream) -> std::io::Result<Vec<u8>> {
    let mut len = [0; 2];
    stream.read_exact(&mut len).await?;
    let mut body = vec![0; u16::from_le_bytes(len) as usize];
    stream.read_exact(&mut body).await?;
    Ok(body)
}

impl Conn {
    /// Connect to `addr` as `role`.
    pub async fn connect(addr: &str, role: Role, key: &Key) -> Result<Self, Error> {
        tokio::time::timeout(HANDSHAKE_TIMEOUT, async {
            let mut stream = open(addr).await?;
            stream.set_nodelay(true)?;
            let prologue = prologue(role_byte(role));
            let mut noise = builder(key, &prologue)?.build_initiator()?;
            let mut buffer = vec![0; NOISE_MAX];
            stream.write_all(&prologue).await?;
            let n = noise.write_message(&[], &mut buffer)?;
            write_raw(&mut stream, &buffer[..n]).await?;
            let reply = read_raw(&mut stream).await?;
            noise.read_message(&reply, &mut buffer)?;
            Ok(Self {
                stream,
                noise: noise.into_transport_mode()?,
                buffer,
            })
        })
        .await
        .map_err(|_| Error::Timeout)?
    }

    /// Answer a connection, with the key of the role it claims.
    pub async fn accept(mut stream: TcpStream, keys: &Keys) -> Result<(Self, Role), Error> {
        tokio::time::timeout(HANDSHAKE_TIMEOUT, async {
            stream.set_nodelay(true)?;
            let mut hello = [0; 5];
            stream.read_exact(&mut hello).await?;
            let role = match hello[4] {
                1 => Role::Client,
                2 => Role::Admin,
                3 => Role::Agent,
                4 => Role::Peer,
                _ => return Err(Error::Handshake("unknown role".into())),
            };
            if hello != prologue(hello[4]) {
                return Err(Error::Handshake("another protocol version".into()));
            }
            let key = keys.of(role).ok_or(Error::NoKey)?;
            let mut noise = builder(key, &hello)?.build_responder()?;
            let mut buffer = vec![0; NOISE_MAX];
            let first = read_raw(&mut stream).await?;
            noise.read_message(&first, &mut buffer)?;
            let n = noise.write_message(&[], &mut buffer)?;
            write_raw(&mut stream, &buffer[..n]).await?;
            let conn = Self {
                stream,
                noise: noise.into_transport_mode()?,
                buffer,
            };
            Ok((conn, role))
        })
        .await
        .map_err(|_| Error::Timeout)?
    }

    pub async fn send<T: Serialize>(&mut self, message: &T) -> Result<(), Error> {
        let body = bincode::serde::encode_to_vec(message, bincode::config::standard())
            .map_err(|e| Error::Malformed(e.to_string()))?;
        if body.len() > MESSAGE_MAX {
            return Err(Error::Malformed("message too large".into()));
        }
        // The length goes first, inside the encryption, then the body in as
        // many Noise messages as it takes.
        let mut plain = (body.len() as u32).to_le_bytes().to_vec();
        plain.extend_from_slice(&body);
        for chunk in plain.chunks(PLAIN_MAX) {
            let n = self.noise.write_message(chunk, &mut self.buffer)?;
            write_raw(&mut self.stream, &self.buffer[..n]).await?;
        }
        Ok(())
    }

    async fn read_chunk(&mut self, into: &mut Vec<u8>) -> Result<(), Error> {
        let cipher = read_raw(&mut self.stream).await?;
        let n = self.noise.read_message(&cipher, &mut self.buffer)?;
        into.extend_from_slice(&self.buffer[..n]);
        Ok(())
    }

    /// The next message. Not cancel safe: drop the connection if this future
    /// is dropped half way.
    pub async fn recv<T: DeserializeOwned>(&mut self) -> Result<T, Error> {
        let mut plain = Vec::new();
        self.read_chunk(&mut plain).await?;
        let len = plain
            .get(..4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap_or_default()) as usize)
            .filter(|&len| len <= MESSAGE_MAX)
            .ok_or_else(|| Error::Malformed("bad length".into()))?;
        while plain.len() < len + 4 {
            self.read_chunk(&mut plain).await?;
        }
        bincode::serde::decode_from_slice(&plain[4..], bincode::config::standard())
            .map(|(message, _)| message)
            .map_err(|e| Error::Malformed(e.to_string()))
    }
}
