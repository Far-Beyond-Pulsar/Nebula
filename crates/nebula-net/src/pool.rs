use std::time::Duration;

use nebula_proto::wire::{Request, Response, Role};
use tokio::sync::Mutex;
use tokio::time::Instant;

use crate::{Conn, Error, Key};

/// The longest one exchange may take, well over the time a leader holds one.
const EXCHANGE_TIMEOUT: Duration = Duration::from_secs(20);

/// A way to talk to whichever coordinator leads. Give it every coordinator's
/// address: it follows [`Response::NotLeader`], and moves to another when one
/// does not answer.
///
/// [`Cluster::call`] sends the same request again after a failure, so every
/// request must be safe to repeat, which all of them are.
pub struct Cluster {
    addrs: Vec<String>,
    role: Role,
    key: Key,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    /// Idle connections to `target`.
    idle: Vec<Conn>,
    target: Option<String>,
    next: usize,
}

impl Cluster {
    pub fn new(addrs: Vec<String>, role: Role, key: Key) -> Self {
        Self {
            addrs,
            role,
            key,
            state: Mutex::new(State::default()),
        }
    }

    pub fn addrs(&self) -> &[String] {
        &self.addrs
    }

    /// One request to one address, on its own connection.
    pub async fn exchange(conn: &mut Conn, request: &Request) -> Result<Response, Error> {
        tokio::time::timeout(EXCHANGE_TIMEOUT, async {
            conn.send(request).await?;
            conn.recv().await
        })
        .await
        .map_err(|_| Error::Timeout)?
    }

    /// Ask the leader, trying for at most `patience` while there is none or it
    /// cannot be reached. The last error is returned after that.
    pub async fn call(&self, request: &Request, patience: Duration) -> Result<Response, Error> {
        let deadline = Instant::now() + patience;
        let mut wait = Duration::from_millis(20);
        loop {
            let (addr, conn) = {
                let mut state = self.state.lock().await;
                let addr = match &state.target {
                    Some(addr) => addr.clone(),
                    None => {
                        let i = state.next % self.addrs.len().max(1);
                        let addr = self
                            .addrs
                            .get(i)
                            .cloned()
                            .ok_or_else(|| std::io::Error::other("no coordinator given"))?;
                        state.target = Some(addr.clone());
                        addr
                    }
                };
                (addr, state.idle.pop())
            };
            let outcome = async {
                let mut conn = match conn {
                    Some(conn) => conn,
                    None => Conn::connect(&addr, self.role, &self.key).await?,
                };
                let response = Self::exchange(&mut conn, request).await?;
                Ok::<_, Error>((conn, response))
            }
            .await;
            let mut state = self.state.lock().await;
            let failure = match outcome {
                Ok((_, Response::NotLeader(leader))) => {
                    if state.target.as_ref() == Some(&addr) {
                        state.idle.clear();
                        match leader {
                            Some(leader) if leader != addr => state.target = Some(leader),
                            _ => {
                                state.target = None;
                                state.next += 1;
                            }
                        }
                    }
                    std::io::Error::other("no leader").into()
                }
                Ok((conn, response)) => {
                    if state.target.as_ref() == Some(&addr) {
                        state.idle.push(conn);
                    }
                    return Ok(response);
                }
                Err(error) => {
                    if state.target.as_ref() == Some(&addr) {
                        state.idle.clear();
                        state.target = None;
                        state.next += 1;
                    }
                    error
                }
            };
            drop(state);
            if Instant::now() + wait >= deadline {
                return Err(failure);
            }
            tokio::time::sleep(wait).await;
            wait = (wait * 2).min(Duration::from_millis(500));
        }
    }
}
