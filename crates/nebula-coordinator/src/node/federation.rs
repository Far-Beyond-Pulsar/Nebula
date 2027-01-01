//! What a coordinator does as part of a large cluster (see [`crate::cells`]):
//! it sends requests on to where the build is, answers the other groups, and in
//! a cell reports to the root, learns where blobs are and lends jobs.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use nebula_net::Cluster;
use nebula_proto::wire::{CellStatus, JobState, Location, Request, Response, Role, Verdict};
use nebula_proto::{BlobId, BuildId, JobId};

use super::{now_ns, Core, Node, Place};
use crate::cells::{
    self, CellReply, CellReport, CellRequest, Choosing, Lending, LoanState, Owned, Placed,
};
use crate::codec::{decode, encode};
use crate::peer::{PeerReply, PeerRequest};
use crate::sched::Need;
use crate::state::{Applied, Command};
use crate::store::lock;

/// How long another group is tried before it counts as not answering.
const PATIENCE: Duration = Duration::from_secs(1);
/// How often a cell looks for blobs elsewhere and asks about its loans.
const BORROW_EVERY: Duration = Duration::from_millis(200);
/// The most blobs asked about at once.
const ASKED_BLOBS: usize = 4096;
/// How long a cell that refused a loan is not asked again.
const AVOID_MS: u64 = 10_000;
/// How long a finished loan is kept once its owner has what it needs.
const LINGER: Duration = Duration::from_secs(5);
/// The longest a change of the plugin set waits for the cells to take it.
const FOLLOW_PATIENCE: Duration = Duration::from_secs(5);

/// Ask the leader of another group.
async fn call(cluster: &Cluster, request: CellRequest) -> Option<CellReply> {
    let request = Request::Peer(encode(&PeerRequest::Cell(request)));
    let Ok(Response::Peer(bytes)) = cluster.call(&request, PATIENCE).await else {
        return None;
    };
    match decode(&bytes) {
        Ok(PeerReply::Cell(reply)) => Some(reply),
        _ => None,
    }
}

/// Add what `from` says to `into`, blob by blob.
fn merge(into: &mut [Location], from: &[Location]) {
    for location in into {
        let Some(other) = from.iter().find(|o| o.blob == location.blob) else {
            continue;
        };
        location.holders.extend(other.holders.iter().cloned());
        if location.belongs.is_empty() {
            location.belongs.clone_from(&other.belongs);
        }
    }
}

impl Node {
    fn name(&self) -> Option<&str> {
        match self.config.place {
            Place::Cell(_) => self.config.cell.as_deref(),
            Place::Alone | Place::Root => None,
        }
    }

    fn link(&self, cell: &str, coordinators: &[String]) -> Option<Arc<Cluster>> {
        let key = self.config.keys.cluster.clone()?;
        let mut links = lock(&self.links);
        let link = links.entry(cell.to_string()).or_insert_with(|| {
            let cluster = Cluster::new(coordinators.to_vec(), Role::Peer, key.clone());
            (coordinators.to_vec(), Arc::new(cluster))
        });
        if link.0 != coordinators {
            let cluster = Cluster::new(coordinators.to_vec(), Role::Peer, key);
            *link = (coordinators.to_vec(), Arc::new(cluster));
        }
        Some(link.1.clone())
    }

    /// The other cells that are up.
    fn others(&self) -> Vec<CellStatus> {
        let core = lock(&self.core);
        let mut cells = match &core.session {
            Some(session) if self.config.place == Place::Root => session.view.cells(&self.state()),
            _ => core.welcome.cells.clone(),
        };
        cells.retain(|c| c.alive && Some(c.name.as_str()) != self.name());
        cells
    }

    /// Put `request` to every one of `cells` at once.
    async fn ask_cells(
        &self,
        cells: &[CellStatus],
        request: impl Fn() -> CellRequest,
    ) -> Vec<(String, Option<CellReply>)> {
        let mut asked = tokio::task::JoinSet::new();
        for cell in cells {
            if let Some(link) = self.link(&cell.name, &cell.coordinators) {
                let (name, request) = (cell.name.clone(), request());
                asked.spawn(async move { (name, call(&link, request).await) });
            }
        }
        asked.join_all().await
    }

    async fn ask_root(&self, request: CellRequest) -> Result<CellReply, Response> {
        let Some(root) = &self.root else {
            return Err(Response::NotLeader(None));
        };
        call(root, request).await.ok_or(Response::NotLeader(None))
    }

    /// The answer of a cell to a change that the root makes.
    pub(super) fn to_root(&self) -> Response {
        let root = lock(&self.core).welcome.root.clone();
        Response::NotLeader(Some(root).filter(|r| !r.is_empty()))
    }

    // The root.

    fn owner(&self, build: BuildId) -> Result<Owned, Response> {
        let core = self.session()?;
        let session = core.session.as_ref().ok_or(Response::NotLeader(None))?;
        Ok(session.view.owner(&self.state(), build))
    }

    /// Decide which cell gets `build`, if none that is up has it.
    async fn choose(&self, build: BuildId, needs: &[Need], jobs: u64) -> Result<Placed, Response> {
        if let Owned::At { cell, addr } = self.owner(build)? {
            return Ok(Placed::At { cell, addr });
        }
        let (candidates, cells, set) = {
            let core = self.session()?;
            let session = core.session.as_ref().ok_or(Response::NotLeader(None))?;
            let state = self.state();
            if !session.view.settled(self.now(), &state) {
                return Ok(Placed::NotYet);
            }
            let cells = session.view.cells(&state);
            (session.view.candidates(&state), cells, state.current)
        };
        let mut choosing = Choosing::default();
        for (name, _) in candidates {
            let Some(status) = cells.iter().find(|c| c.name == name) else {
                continue;
            };
            let Some(link) = self.link(&name, &status.coordinators) else {
                continue;
            };
            let request = CellRequest::Check(needs.to_vec());
            let answer = match call(&link, request).await {
                Some(CellReply::Checked(answer, grace)) => Some((answer, grace)),
                _ => None,
            };
            if !choosing.consider(answer) {
                continue;
            }
            let command = Command::Own { build, cell: name };
            let Applied::Owner(owner) = self.propose(command).await? else {
                return Err(Response::Error("unexpected result".into()));
            };
            let mut core = self.session()?;
            let session = core.session.as_mut().ok_or(Response::NotLeader(None))?;
            session.view.placed(&owner, jobs);
            return Ok(match session.view.owner(&self.state(), build) {
                Owned::At { cell, addr } => Placed::At { cell, addr },
                Owned::Down { .. } | Owned::Unknown => Placed::NotYet,
            });
        }
        Ok(choosing.none(set))
    }

    /// Wait until every cell that is up is on plugin set `set`.
    pub(super) async fn cells_follow(&self, set: u64) {
        if self.config.place != Place::Root {
            return;
        }
        let until = tokio::time::Instant::now() + FOLLOW_PATIENCE;
        while tokio::time::Instant::now() < until && self.others().iter().any(|c| c.set != set) {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    // Requests from clients.

    /// Find where `build` is to be accepted. `None` is here; otherwise the
    /// answer for the client, or the refusal that sends it on.
    pub(super) async fn place(
        &self,
        build: BuildId,
        needs: &[Need],
        jobs: u64,
    ) -> Result<Option<Response>, Response> {
        if self.config.place == Place::Alone {
            return Ok(None);
        }
        drop(self.session()?);
        if self.state().builds.contains_key(&build) {
            return Ok(None);
        }
        let placed = if self.config.place == Place::Root {
            self.choose(build, needs, jobs).await?
        } else {
            let needs = needs.to_vec();
            let request = CellRequest::Place { build, needs, jobs };
            match self.ask_root(request).await? {
                CellReply::Placed(placed) => placed,
                _ => return Err(Response::NotLeader(None)),
            }
        };
        match placed {
            Placed::At { cell, .. } if Some(cell.as_str()) == self.name() => Ok(None),
            Placed::At { addr, .. } => Err(Response::NotLeader(Some(addr))),
            Placed::Refused(answer) => Ok(Some(Response::Refused(answer))),
            Placed::NotYet => Err(Response::NotLeader(None)),
        }
    }

    /// Tell the root that this cell did not take `build` after all.
    pub(super) async fn release(&self, build: BuildId) {
        if let Some(cell) = self.name() {
            let cell = cell.to_string();
            let _ = self.ask_root(CellRequest::Release { build, cell }).await;
        }
    }

    /// Go on if a request about `build` is to be answered here. `read` is for
    /// one that only asks: a loan held here can be watched here, and not
    /// changed.
    pub(super) async fn route(&self, build: BuildId, read: bool) -> Result<(), Response> {
        if self.config.place == Place::Alone {
            return Ok(());
        }
        drop(self.session()?);
        if self
            .state()
            .builds
            .get(&build)
            .is_some_and(|b| read || !b.lent)
        {
            return Ok(());
        }
        let owned = if self.config.place == Place::Root {
            self.owner(build)?
        } else {
            match self.ask_root(CellRequest::Owner(build)).await? {
                CellReply::Owner(owned) => owned,
                _ => return Err(Response::NotLeader(None)),
            }
        };
        match owned.answer(self.name()) {
            Ok(addr) => Err(Response::NotLeader(Some(addr))),
            Err(why) => Err(Response::Error(why)),
        }
    }

    /// Where blobs are, in any cell, and where to put new ones.
    pub(super) async fn locate(&self, blobs: Vec<BlobId>) -> Result<Vec<Location>, Response> {
        let mut located = {
            let core = self.session()?;
            let session = core.session.as_ref().ok_or(Response::NotLeader(None))?;
            session.scheduler.locate(&blobs)
        };
        let missing: Vec<BlobId> = located
            .iter()
            .filter(|l| l.holders.is_empty())
            .map(|l| l.blob)
            .collect();
        if self.config.place == Place::Alone || missing.is_empty() {
            return Ok(located);
        }
        let mut cells = self.others();
        // New blobs go where the next build is likely to.
        cells.sort_by_key(|c| {
            let jobs = c.waiting + u64::from(c.running);
            (c.lanes == 0, jobs * 1_000 / u64::from(c.lanes.max(1)))
        });
        let answers = self
            .ask_cells(&cells, || CellRequest::Locate(missing.clone()))
            .await;
        for cell in &cells {
            let answer = answers.iter().find(|(name, _)| *name == cell.name);
            if let Some((_, Some(CellReply::Located(found)))) = answer {
                merge(&mut located, found);
            }
        }
        Ok(located)
    }

    /// Whether some cell would run a build with these needs.
    pub(super) async fn check_anywhere(&self, needs: Vec<Need>) -> Result<Response, Response> {
        if self.config.place != Place::Root {
            let (answer, grace) = self.check(&needs)?;
            let elsewhere = matches!(answer.verdict, Verdict::WillNot(_));
            if elsewhere && !grace && self.config.place != Place::Alone {
                return Err(self.to_root());
            }
            return Ok(Response::Checked(answer));
        }
        let (mut answer, _) = self.check(&needs)?;
        answer.verdict = Verdict::WillNot(vec!["no cell is up".into()]);
        answer.mismatches = Vec::new();
        let cells = self.others();
        let rank = |v: &Verdict| match v {
            Verdict::WillRun => 0,
            Verdict::Slowly(_) => 1,
            Verdict::WillNot(_) => 2,
        };
        let mut best = 3;
        for (_, reply) in self
            .ask_cells(&cells, || CellRequest::Check(needs.clone()))
            .await
        {
            if let Some(CellReply::Checked(theirs, _)) = reply {
                if rank(&theirs.verdict) < best {
                    best = rank(&theirs.verdict);
                    answer = theirs;
                }
            }
        }
        Ok(Response::Checked(answer))
    }

    // Requests from other groups.

    pub(super) async fn cell_request(&self, request: CellRequest) -> Result<CellReply, Response> {
        drop(self.session()?);
        let root = self.config.place == Place::Root;
        let for_root = matches!(
            request,
            CellRequest::Report(_)
                | CellRequest::Place { .. }
                | CellRequest::Owner(_)
                | CellRequest::Release { .. }
        );
        if self.config.place == Place::Alone || root != for_root {
            return Err(Response::Error("not for this coordinator".into()));
        }
        match request {
            CellRequest::Report(report) => self.reported(&report),
            CellRequest::Place { build, needs, jobs } => {
                Ok(CellReply::Placed(self.choose(build, &needs, jobs).await?))
            }
            CellRequest::Owner(build) => Ok(CellReply::Owner(self.owner(build)?)),
            CellRequest::Release { build, cell } => {
                self.propose(Command::Release { build, cell }).await?;
                Ok(CellReply::Done)
            }
            CellRequest::Check(needs) => {
                let (answer, grace) = self.check(&needs)?;
                Ok(CellReply::Checked(answer, grace))
            }
            CellRequest::Locate(blobs) => {
                let core = self.session()?;
                let session = core.session.as_ref().ok_or(Response::NotLeader(None))?;
                Ok(CellReply::Located(session.scheduler.locate(&blobs)))
            }
            CellRequest::Held(blobs) => {
                let core = self.session()?;
                let session = core.session.as_ref().ok_or(Response::NotLeader(None))?;
                Ok(CellReply::Held(session.scheduler.held(&blobs)))
            }
            CellRequest::Lend(order) => loop {
                let lending = {
                    let core = self.session()?;
                    let session = core.session.as_ref().ok_or(Response::NotLeader(None))?;
                    let state = self.state();
                    cells::lend(&state, &session.scheduler, &core.events, &order, self.now())
                };
                match lending {
                    Lending::Answer(answer) => return Ok(CellReply::Lent(Box::new(answer))),
                    Lending::Accept(command) => {
                        if let Applied::Error(_) = self.propose(*command).await? {
                            return Ok(CellReply::Lent(Box::new(LoanState::Refused)));
                        }
                    }
                }
            },
            CellRequest::Forget(build) => {
                let lent = self
                    .state()
                    .builds
                    .get(&build)
                    .filter(|b| b.lent)
                    .map(|b| b.finished.is_some());
                match lent {
                    // Those watching it are given time to hear how it ended.
                    Some(true) => {
                        let commands = self.commands.clone();
                        tokio::spawn(async move {
                            tokio::time::sleep(LINGER).await;
                            let _ = commands.send(Command::Drop(build));
                        });
                    }
                    Some(false) => {
                        self.propose(Command::Drop(build)).await?;
                    }
                    None => {}
                }
                Ok(CellReply::Done)
            }
        }
    }

    fn reported(&self, report: &CellReport) -> Result<CellReply, Response> {
        let mut core = self.session()?;
        let session = core.session.as_mut().ok_or(Response::NotLeader(None))?;
        let (commands, mut welcome) = session.view.report(self.now(), report, &self.state());
        for command in commands {
            let _ = self.commands.send(command);
        }
        let own = self.config.peers.get(&self.config.id);
        welcome.root = own.cloned().unwrap_or_default();
        Ok(CellReply::Welcome(Box::new(welcome)))
    }

    // A cell's own work.

    fn cell_report(&self) -> Option<CellReport> {
        let mut core = self.session().ok()?;
        let session = core.session.as_mut()?;
        let leader = self.config.peers.get(&self.config.id)?;
        let coordinators = self.config.peers.values().cloned().collect();
        Some(cells::report(
            self.name()?,
            leader,
            coordinators,
            &self.state(),
            &mut session.scheduler,
        ))
    }

    /// Report to the root while this node leads its cell, and follow what it
    /// answers.
    pub(super) async fn report(self: Arc<Self>) {
        loop {
            tokio::time::sleep(Duration::from_millis(self.config.report_ms)).await;
            let Some(report) = self.cell_report() else {
                continue;
            };
            let request = CellRequest::Report(Box::new(report));
            let Ok(CellReply::Welcome(welcome)) = self.ask_root(request).await else {
                continue;
            };
            let commands = cells::follow_root(&self.state(), &welcome);
            lock(&self.core).welcome = *welcome;
            for command in commands {
                let _ = self.propose(command).await;
            }
        }
    }

    /// Learn from the other cells where the blobs are that this one lacks.
    async fn find_blobs(&self) {
        let mut wanted = {
            let Ok(mut core) = self.session() else { return };
            let Some(session) = core.session.as_mut() else {
                return;
            };
            session.scheduler.wanted(&self.state())
        };
        wanted.truncate(ASKED_BLOBS);
        if wanted.is_empty() {
            return;
        }
        let cells = self.others();
        let answers = self
            .ask_cells(&cells, || CellRequest::Held(wanted.clone()))
            .await;
        let mut found: HashMap<BlobId, Vec<String>> = HashMap::new();
        let mut all = true;
        for (_, reply) in answers {
            let Some(CellReply::Held(held)) = reply else {
                all = false;
                continue;
            };
            for (blob, addresses) in held {
                found.entry(blob).or_default().extend(addresses);
            }
        }
        let Ok(mut core) = self.session() else { return };
        if let Some(session) = core.session.as_mut() {
            session.scheduler.set_external(&wanted, found, all);
        }
        self.wake.notify_one();
    }

    /// Lend out what this cell has no lanes for.
    async fn plan_loans(&self, avoid: &HashSet<String>) {
        let loans = {
            let Ok(mut core) = self.session() else { return };
            let Core {
                session, welcome, ..
            } = &mut *core;
            let (Some(session), Some(name)) = (session, self.name()) else {
                return;
            };
            // Agents that are on their way are lanes too.
            if session.scheduler.in_grace(self.now()) {
                return;
            }
            let state = self.state();
            let backlog = session.scheduler.backlog(&state);
            let lanes = session.scheduler.load().lanes as usize;
            cells::borrow(
                &state,
                &backlog,
                lanes,
                name,
                &mut welcome.cells,
                avoid,
                BuildId::new,
            )
        };
        for loan in loans {
            let _ = self.propose(loan).await;
        }
    }

    /// Take in what another cell said of the loan `id`.
    async fn lent(&self, id: BuildId, answer: LoanState) {
        let LoanState::Jobs(jobs) = answer else {
            return;
        };
        let (reports, added) = {
            let Ok(mut core) = self.session() else { return };
            let Core {
                session, events, ..
            } = &mut *core;
            let Some(session) = session else { return };
            let state = self.state();
            let Some(loan) = state.loans.get(&id) else {
                return;
            };
            for (&job, lent) in loan.jobs.iter().zip(&jobs) {
                let key = (loan.build, job);
                match &lent.state {
                    JobState::Running { machine } => {
                        let machine = format!("{}/{machine}", loan.cell);
                        session.lent.insert(key, machine);
                    }
                    JobState::Done { output, .. } => {
                        session.lent.remove(&key);
                        if let Some(output) = output {
                            let found = HashMap::from([(*output, lent.sources.clone())]);
                            session.scheduler.set_external(&[*output], found, false);
                        }
                    }
                    JobState::Waiting => {
                        session.lent.remove(&key);
                    }
                }
            }
            let term = session.scheduler.term();
            let (now, at_ns) = (self.now(), now_ns());
            let seen = &mut session.seen;
            cells::collect(&state, events, id, &jobs, term, now, at_ns, seen)
        };
        let finished = !reports.is_empty();
        if finished {
            let _ = self.propose(Command::Finish(reports)).await;
        }
        if added || finished {
            self.changed.send_modify(|v| *v += 1);
        }
    }

    /// The last line taken of each job of loan `id`.
    fn seen_of(&self, id: BuildId, seen: &mut [u64]) {
        let core = lock(&self.core);
        let state = self.state();
        let (Some(session), Some(loan)) = (&core.session, state.loans.get(&id)) else {
            return;
        };
        for (seen, &job) in seen.iter_mut().zip(&loan.jobs) {
            *seen = session.seen.get(&(id, job)).copied().unwrap_or(0);
        }
    }

    /// Send every loan's order, which also asks how it stands.
    async fn tend_loans(
        &self,
        sent: &mut HashMap<BuildId, String>,
        avoid: &mut HashMap<String, u64>,
    ) {
        let loans: Vec<(BuildId, String)> = {
            if self.session().is_err() {
                return;
            }
            let state = self.state();
            state
                .loans
                .iter()
                .map(|(&id, loan)| (id, loan.cell.clone()))
                .collect()
        };
        let cells = self.others();
        let known = !lock(&self.core).welcome.cells.is_empty();
        let mut asked = tokio::task::JoinSet::new();
        for (id, cell) in &loans {
            let link = cells
                .iter()
                .find(|c| c.name == *cell)
                .and_then(|c| self.link(&c.name, &c.coordinators));
            let mut order = cells::loan_order(&self.state(), *id);
            if let Some(order) = &mut order {
                self.seen_of(*id, &mut order.seen);
            }
            match (link, order) {
                (Some(link), Some(order)) => {
                    sent.insert(*id, cell.clone());
                    let (id, request) = (*id, CellRequest::Lend(Box::new(order)));
                    asked.spawn(async move { (id, call(&link, request).await) });
                }
                // The cell is down, or an output the loan reads is being made
                // again. Until the root has answered, a cell is not known to
                // be down.
                (link, _) if known || link.is_some() => {
                    let _ = self.propose(Command::Return(*id)).await;
                }
                _ => {}
            }
        }
        for (id, reply) in asked.join_all().await {
            match reply {
                Some(CellReply::Lent(answer)) if matches!(*answer, LoanState::Refused) => {
                    if let Some(cell) = sent.get(&id) {
                        avoid.insert(cell.clone(), self.now() + AVOID_MS);
                    }
                    let _ = self.propose(Command::Return(id)).await;
                }
                Some(CellReply::Lent(answer)) => self.lent(id, *answer).await,
                _ => {}
            }
        }
        // Tell the cells of the loans that are over.
        let over: Vec<(BuildId, String)> = {
            let state = self.state();
            sent.iter()
                .filter(|(id, _)| !state.loans.contains_key(id))
                .map(|(&id, cell)| (id, cell.clone()))
                .collect()
        };
        for (id, cell) in over {
            sent.remove(&id);
            if let Some(cell) = cells.iter().find(|c| c.name == cell) {
                if let Some(link) = self.link(&cell.name, &cell.coordinators) {
                    tokio::spawn(async move {
                        let _ = call(&link, CellRequest::Forget(id)).await;
                    });
                }
            }
        }
        let open: HashSet<(BuildId, JobId)> = {
            let state = self.state();
            state
                .loans
                .values()
                .flat_map(|l| l.jobs.iter().map(|&j| (l.build, j)))
                .collect()
        };
        if let Some(session) = lock(&self.core).session.as_mut() {
            session.lent.retain(|key, _| open.contains(key));
            session.seen.retain(|(id, _), _| sent.contains_key(id));
        }
    }

    /// A cell's work with the other cells, while this node leads it.
    pub(super) async fn borrow(self: Arc<Self>) {
        let mut sent = HashMap::new();
        let mut avoid: HashMap<String, u64> = HashMap::new();
        loop {
            tokio::time::sleep(BORROW_EVERY).await;
            if self.leading().is_err() {
                sent.clear();
                continue;
            }
            self.find_blobs().await;
            let now = self.now();
            avoid.retain(|_, until| *until > now);
            self.plan_loans(&avoid.keys().cloned().collect()).await;
            self.tend_loans(&mut sent, &mut avoid).await;
        }
    }
}
