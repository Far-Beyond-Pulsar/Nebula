use std::time::Duration;

use nebula_proto::wire::{Request, Response, Role};
use tokio::sync::Mutex;
use tokio::time::Instant;

use crate::{Conn, Error, Key};

/// The longest one exchange may take, well over the time a leader holds one.
const EXCHANGE_TIMEOUT: Duration = Duration::from_secs(20);

/// How long [`Cluster::call`] first waits for an answer before it tries another
/// coordinator. A leader that is cut off the network takes a request and never
/// answers, so this bounds how long after an election it is still being asked.
/// Doubles with each timeout in a row, up to [`EXCHANGE_TIMEOUT`], so that a
/// large message on a slow network gets through.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(3);
/// The same for a request that waits for the coordinators to agree on a
/// change, which they are given five seconds to do.
const CHANGE_TIMEOUT: Duration = Duration::from_secs(8);

fn first_timeout(request: &Request) -> Duration {
    match request {
        Request::Submit(_)
        | Request::Cancel(_)
        | Request::ChangePlugins(_)
        | Request::SetSettings(_)
        | Request::Finished(_) => CHANGE_TIMEOUT,
        _ => ANSWER_TIMEOUT,
    }
}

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
    /// Answers in a row that did not come in time.
    unanswered: u32,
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
            let (addr, conn, answer_in) = {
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
                let answer_in = first_timeout(request)
                    .saturating_mul(1 << state.unanswered.min(3))
                    .min(EXCHANGE_TIMEOUT);
                (addr, state.idle.pop(), answer_in)
            };
            let outcome = async {
                let mut conn = match conn {
                    Some(conn) => conn,
                    None => Conn::connect(&addr, self.role, &self.key).await?,
                };
                let response = tokio::time::timeout(answer_in, Self::exchange(&mut conn, request))
                    .await
                    .map_err(|_| Error::Timeout)??;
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
                    state.unanswered = 0;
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
                        if matches!(error, Error::Timeout) {
                            state.unanswered += 1;
                        }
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
