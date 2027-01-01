//! The agent's side of the conversation with the leader: registering,
//! heartbeats, and what they carry each way.
//!
//! A leader may hold a heartbeat for [`nebula_proto::wire::HOLD_MS`]. So that
//! a job's progress does not wait for that, another heartbeat is sent beside
//! the held one when there is something new.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use nebula_net::Error;
use nebula_proto::wire::{AgentEvent, AgentInfo, Heartbeat, Orders, Request, Response, Running};
use nebula_proto::EventKind;
use tokio::sync::{watch, Notify};
use tokio::task::JoinSet;
use tokio::time::Instant;

use crate::store::Changes;
use crate::{jobs, lock, machine, sets, Shared};

/// How long a heartbeat and a registration may take. A registration lists
/// every blob, and on a machine whose disk and processors are all in use either
/// can take seconds; giving up early loses the agent for nothing.
const HEARTBEAT_PATIENCE: Duration = Duration::from_secs(10);
const REGISTER_PATIENCE: Duration = Duration::from_secs(30);
/// The longest without a new heartbeat.
const QUIET: Duration = Duration::from_secs(2);
/// The most events kept while no leader takes them.
const MAX_QUEUED: usize = 50_000;
/// The most events one heartbeat carries.
const MAX_BATCH: usize = 2_000;
/// The most heartbeats under way at once.
const MAX_FLYING: usize = 3;
/// The shortest time between two heartbeats with nothing new.
const IDLE_GAP: Duration = Duration::from_millis(50);
/// How long new lines wait for others to go with them.
const GATHER: Duration = Duration::from_millis(10);
/// How long a result waits to hear that the leader has its job's events. The
/// leader reads them when they arrive, but answers only after holding.
const ACK_PATIENCE: Duration = Duration::from_millis(50);

/// What waits to be told to the leader. Everything is numbered, so that a
/// result can wait for what came before it.
pub(crate) struct Outbox {
    queue: Mutex<Queue>,
    changed: Notify,
    progress: watch::Sender<Progress>,
}

#[derive(Default)]
struct Queue {
    events: VecDeque<(u64, AgentEvent)>,
    last: u64,
    /// A number was taken that no heartbeat has covered yet.
    unsent: bool,
}

#[derive(Clone, Copy, Default)]
struct Progress {
    sent: u64,
    acked: u64,
    connected: bool,
}

impl Default for Outbox {
    fn default() -> Self {
        Self {
            queue: Mutex::default(),
            changed: Notify::new(),
            progress: watch::Sender::default(),
        }
    }
}

impl Outbox {
    pub fn push(&self, event: AgentEvent) {
        {
            let mut queue = lock(&self.queue);
            queue.last += 1;
            queue.unsent = true;
            let number = queue.last;
            if queue.events.len() >= MAX_QUEUED {
                // Lose the oldest line rather than a step.
                let line = queue
                    .events
                    .iter()
                    .position(|(_, e)| matches!(e.kind, EventKind::Log(_)));
                queue.events.remove(line.unwrap_or(0));
            }
            queue.events.push_back((number, event));
        }
        self.poke();
    }

    /// A number that is sent once everything before now has been.
    pub fn mark(&self) -> u64 {
        let number = {
            let mut queue = lock(&self.queue);
            queue.last += 1;
            queue.unsent = true;
            queue.last
        };
        self.poke();
        number
    }

    /// Send a heartbeat soon.
    pub fn poke(&self) {
        self.changed.notify_one();
    }

    /// Wait until a leader can be reached and has been sent everything up to
    /// `mark`, and for a short while until it says so.
    pub async fn wait_sent(&self, mark: u64) {
        let mut progress = self.progress.subscribe();
        // The sender lives as long as `self`, so neither wait can fail.
        let _ = progress
            .wait_for(|p| p.connected && p.sent >= mark)
            .await
            .map(drop);
        let _ = tokio::time::timeout(ACK_PATIENCE, progress.wait_for(|p| p.acked >= mark)).await;
    }

    fn pending(&self) -> bool {
        lock(&self.queue).unsent
    }

    /// The next events, and the number they reach.
    fn take(&self) -> (Vec<(u64, AgentEvent)>, u64) {
        let mut queue = lock(&self.queue);
        let n = queue.events.len().min(MAX_BATCH);
        let events: Vec<_> = queue.events.drain(..n).collect();
        let reached = match queue.events.front() {
            Some((next, _)) => next - 1,
            None => queue.last,
        };
        queue.unsent = !queue.events.is_empty();
        (events, reached)
    }

    fn give_back(&self, events: Vec<(u64, AgentEvent)>) {
        // What is given back has not been sent after all.
        if let Some(&(first, _)) = events.first() {
            self.progress
                .send_modify(|p| p.sent = p.sent.min(first - 1));
        }
        let mut queue = lock(&self.queue);
        for event in events.into_iter().rev() {
            queue.events.push_front(event);
        }
        queue.events.truncate(MAX_QUEUED);
        queue.unsent = true;
    }
}

/// What a heartbeat took, to be given back if it does not arrive.
struct Sent {
    events: Vec<(u64, AgentEvent)>,
    changes: Changes,
    reached: u64,
}

fn running(shared: &Shared) -> Vec<Running> {
    lock(&shared.jobs).values().map(|job| job.running).collect()
}

fn paused(shared: &Shared, free_memory: u64) -> bool {
    shared.draining.load(Ordering::SeqCst)
        || free_memory < shared.config.min_free_memory
        || shared
            .config
            .pause_file
            .as_ref()
            .is_some_and(|file| file.exists())
}

fn heartbeat(shared: &Shared, current_set: u64) -> (Request, Sent) {
    let (events, reached) = shared.outbox.take();
    let changes = shared.store.take_changes();
    let (_, free_memory) = machine::memory();
    let sets = shared.sets.report(current_set);
    let heartbeat = Heartbeat {
        name: shared.config.name.clone(),
        free_memory_bytes: free_memory,
        paused: paused(shared, free_memory),
        ready_set: sets.ready_set,
        sync_error: sets.sync_error,
        running: running(shared),
        added_blobs: changes.added.iter().copied().collect(),
        dropped_blobs: changes.dropped.iter().copied().collect(),
        events: events.iter().map(|(_, event)| event.clone()).collect(),
        held_sets: sets.held_sets,
        refused: sets.refused,
        load: lock(&shared.load).clone(),
    };
    let sent = Sent {
        events,
        changes,
        reached,
    };
    (Request::Heartbeat(Box::new(heartbeat)), sent)
}

async fn register(shared: &Arc<Shared>, current_set: u64) -> Result<Response, Error> {
    // What is listed below makes earlier changes old news.
    let _ = shared.store.take_changes();
    let config = &shared.config;
    let sets = shared.sets.report(current_set);
    let info = AgentInfo {
        name: config.name.clone(),
        blob_addr: config.advertise.clone().unwrap_or_default(),
        os: std::env::consts::OS.into(),
        arch: std::env::consts::ARCH.into(),
        cpu_lanes: config.cpu_lanes,
        gpus: config.gpus.clone(),
        memory_bytes: machine::memory().0,
        toolchains: shared.toolchains.clone(),
        host_version: shared.host_version.clone(),
        ready_set: sets.ready_set,
        refused: sets.refused,
        builtin: config.builtins.iter().map(|b| b.builder()).collect(),
        running: running(shared),
        blobs: shared.store.list(),
    };
    shared
        .cluster
        .call(&Request::Register(Box::new(info)), REGISTER_PATIENCE)
        .await
}

/// Do what a leader said.
fn obey(shared: &Arc<Shared>, orders: Orders) {
    for set in orders.sync {
        sets::request(shared, set);
    }
    for key in orders.cancel {
        jobs::cancel(shared, key);
    }
    if !shared.draining.load(Ordering::SeqCst) {
        for lease in orders.start {
            jobs::start(shared, lease);
        }
    }
    let mut in_use = jobs::sets_in_use(shared);
    in_use.insert(orders.current_set);
    shared.sets.forget(shared, &orders.forget_sets, &in_use);
    for (blob, sources) in orders.copy {
        let shared = shared.clone();
        tokio::spawn(async move {
            let _pin = shared.store.pin(blob);
            match shared.blobs.fetch(&shared.cluster, blob, &sources).await {
                Ok(_) => shared.outbox.poke(),
                Err(error) => tracing::warn!("{error}"),
            }
        });
    }
}

/// Talk to the leader until the agent is told to stop and has delivered what
/// it had.
pub(crate) async fn run(shared: Arc<Shared>) {
    let mut flying: JoinSet<(Sent, Result<Response, Error>)> = JoinSet::new();
    let mut current_set = 0;
    let mut last_sent = Instant::now();
    loop {
        if shared.draining.load(Ordering::SeqCst)
            && lock(&shared.jobs).is_empty()
            && !shared.outbox.pending()
        {
            // What is on its way may still fail and have to go again.
            while let Some(done) = flying.join_next().await {
                if let Ok((sent, response)) = done {
                    answered(&shared, &mut current_set, sent, response).await;
                }
            }
            if !shared.outbox.pending() {
                return;
            }
        }
        if flying.is_empty() && shared.register_needed.swap(false, Ordering::SeqCst) {
            match register(&shared, current_set).await {
                // Results wait for a heartbeat to get through, so that
                // what came before them is sent first.
                Ok(Response::Ok) => {}
                Ok(Response::Orders(orders)) => {
                    current_set = orders.current_set;
                    obey(&shared, *orders);
                }
                other => {
                    tracing::debug!("cannot register yet: {other:?}");
                    shared.register_needed.store(true, Ordering::SeqCst);
                    disconnected(&shared);
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    continue;
                }
            }
        }
        let registering = shared.register_needed.load(Ordering::SeqCst);
        // A heartbeat that is long on its way does not keep the next one back.
        let quiet = last_sent.elapsed() > QUIET;
        let wanted =
            flying.is_empty() || ((shared.outbox.pending() || quiet) && flying.len() < MAX_FLYING);
        if wanted && !registering {
            if !shared.outbox.pending() {
                tokio::select! {
                    () = tokio::time::sleep_until(last_sent + IDLE_GAP) => {}
                    () = shared.outbox.changed.notified() => tokio::time::sleep(GATHER).await,
                }
            }
            let (request, sent) = heartbeat(&shared, current_set);
            shared
                .outbox
                .progress
                .send_modify(|p| p.sent = p.sent.max(sent.reached));
            last_sent = Instant::now();
            let shared = shared.clone();
            flying.spawn(async move {
                let response = shared.cluster.call(&request, HEARTBEAT_PATIENCE).await;
                (sent, response)
            });
        }
        tokio::select! {
            Some(done) = flying.join_next() => {
                if let Ok((sent, response)) = done {
                    answered(&shared, &mut current_set, sent, response).await;
                }
            }
            () = shared.outbox.changed.notified() => tokio::time::sleep(GATHER).await,
            () = tokio::time::sleep(Duration::from_millis(500)) => {}
        }
    }
}

fn disconnected(shared: &Shared) {
    shared.outbox.progress.send_modify(|p| p.connected = false);
}

/// Take in the answer to a heartbeat.
async fn answered(
    shared: &Arc<Shared>,
    current_set: &mut u64,
    sent: Sent,
    response: Result<Response, Error>,
) {
    match response {
        Ok(Response::Orders(orders)) => {
            shared.outbox.progress.send_modify(|p| {
                p.acked = p.acked.max(sent.reached);
                p.connected = true;
            });
            *current_set = orders.current_set;
            obey(shared, *orders);
        }
        other => {
            shared.outbox.give_back(sent.events);
            shared.store.restore_changes(sent.changes);
            disconnected(shared);
            if matches!(other, Ok(Response::Unknown)) {
                shared.register_needed.store(true, Ordering::SeqCst);
            } else {
                tracing::debug!("a heartbeat failed: {other:?}");
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        }
    }
}

/// One last heartbeat as the agent stops, holding no jobs, so that the leader
/// can give them to another at once.
pub(crate) async fn goodbye(shared: &Shared) {
    let (request, _) = heartbeat(shared, 0);
    let _ = shared
        .cluster
        .call(&request, Duration::from_millis(500))
        .await;
}
