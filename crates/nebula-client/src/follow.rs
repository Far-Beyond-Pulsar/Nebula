//! Reading what happens in a build.

use std::collections::{HashSet, VecDeque};
use std::time::Duration;

use nebula_proto::wire::{Request, Response};
use nebula_proto::{BuildId, Event, EventKind, JobId};
use tokio::time::Instant;

use crate::{Client, Error};

/// The shortest time between two requests that both bring nothing, in case a
/// leader does not hold them.
const IDLE: Duration = Duration::from_millis(50);

/// The events of one build, in order. It carries on from its cursor when the
/// leader changes, tells each job's outcome once, and ends when the build is
/// finished.
pub struct Follow<'a> {
    client: &'a Client,
    state: Cursor,
}

/// What a [`Follow`] remembers, apart from the client it asks.
pub(crate) struct Cursor {
    build: BuildId,
    after: u64,
    ready: VecDeque<Event>,
    ended: HashSet<JobId>,
    finished: bool,
}

impl Cursor {
    pub(crate) fn new(build: BuildId, after: u64) -> Self {
        Self {
            build,
            after,
            ready: VecDeque::new(),
            ended: HashSet::new(),
            finished: false,
        }
    }

    pub(crate) async fn next(&mut self, client: &Client) -> Result<Option<Event>, Error> {
        loop {
            if let Some(event) = self.ready.pop_front() {
                self.after = event.seq;
                return Ok(Some(event));
            }
            if self.finished {
                return Ok(None);
            }
            let asked = Instant::now();
            let request = Request::Events {
                build: self.build,
                after: self.after,
            };
            let Response::Events { events, finished } = client.ask(&request).await? else {
                return Err(Error::Unexpected("Events"));
            };
            let empty = events.is_empty();
            let mut newest = self.after;
            for event in events {
                if event.seq <= newest {
                    continue;
                }
                newest = event.seq;
                // A new leader may tell an outcome again under a new number.
                if matches!(event.kind, EventKind::Finished(_)) && !self.ended.insert(event.job) {
                    continue;
                }
                self.ready.push_back(event);
            }
            if self.ready.is_empty() {
                // Nothing to give, so pass over what was dropped.
                self.after = newest;
            }
            self.finished = finished;
            if empty && !finished {
                tokio::time::sleep_until(asked + IDLE).await;
            }
        }
    }
}

impl<'a> Follow<'a> {
    pub(crate) fn new(client: &'a Client, build: BuildId, after: u64) -> Self {
        Self {
            client,
            state: Cursor::new(build, after),
        }
    }

    /// The next event, waiting for one; `None` once the build is finished and
    /// every event was given. After an error, calling again carries on where
    /// it was.
    pub async fn next(&mut self) -> Result<Option<Event>, Error> {
        self.state.next(self.client).await
    }

    /// The number of the last event given. [`Client::follow_after`] carries on
    /// from it.
    pub fn cursor(&self) -> u64 {
        self.state.after
    }
}
