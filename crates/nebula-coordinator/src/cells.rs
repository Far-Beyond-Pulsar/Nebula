//! A large cluster: what the root decides, what cells ask of it and of each
//! other, and how one cell runs jobs for another. Nothing here does I/O;
//! `federation` carries the messages.
//!
//! The root records the cells and which cell has each build. A cell's leader
//! reports to it a few times a second and learns the other cells, the plugin
//! set, and any build that is no longer its own. A cell with far more ready
//! jobs than lanes lends some of them to another: the other runs them as a
//! build of its own, without needs between them, and the owner asks about it
//! until every job is done. Both ends write the loan in their log, so a new
//! leader on either side carries on.

use std::collections::{BTreeMap, HashMap, HashSet};

use nebula_proto::wire::{
    CellStatus, CheckAnswer, JobState, Location, Submission, Verdict, UNAVAILABLE,
};
use nebula_proto::{BlobId, BuildId, EventKind, Graph, JobId, LaneKind, SetInfo};
use serde::{Deserialize, Serialize};

use crate::events::{EventLog, Events};
use crate::sched::{Need, Scheduler};
use crate::state::{Build, Command, Loan, Removal, State};

/// A cell borrows once it has more than this many waiting jobs for each lane.
const BORROW_OVER: usize = 2;
/// The most jobs of one loan.
const LOAN_JOBS: usize = 256;
/// The most loans a cell has out at once.
const MAX_LOANS: usize = 64;
/// The most log lines of one lent job that are passed back, the last ones, and
/// about the most bytes of them in one answer.
const LENT_LINES: usize = 1_000;
const LENT_BYTES: usize = 4 << 20;

/// What a cell's leader tells the root.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellReport {
    pub status: CellStatus,
    /// The number of the last removal of an unsafe plugin it has taken.
    pub removed: u64,
    /// The builds of its own that it holds.
    pub builds: Vec<BuildId>,
}

/// The root's answer to a report.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Welcome {
    /// The address of the root's leader.
    pub root: String,
    pub cells: Vec<CellStatus>,
    /// Builds the cell holds that another has now.
    pub disowned: Vec<BuildId>,
    /// Present when the cell is not on the root's plugin set.
    pub adopt: Option<(Box<SetInfo>, Vec<Removal>)>,
}

/// Where a build is to go.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Placed {
    At {
        cell: String,
        addr: String,
    },
    Refused(CheckAnswer),
    /// Not known yet; ask again.
    NotYet,
}

/// Where a build is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Owned {
    Unknown,
    At { cell: String, addr: String },
    Down { cell: String },
}

impl Owned {
    /// What to say to one who asked the coordinator of `cell` (the root has
    /// none) about a build it does not hold.
    pub fn answer(self, cell: Option<&str>) -> Result<String, String> {
        match self {
            Owned::At { cell: at, addr } if Some(at.as_str()) != cell => Ok(addr),
            Owned::Down { cell } => Err(format!(
                "{UNAVAILABLE}cell {cell}, which has this build, is down; send the build again"
            )),
            Owned::At { .. } | Owned::Unknown => Err("unknown build".into()),
        }
    }
}

/// Jobs of one cell for another to run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoanOrder {
    /// The loan as a build, whose jobs need no others.
    pub submission: Submission,
    /// What each job reads besides its input.
    pub needed: Vec<Vec<BlobId>>,
    pub set: u64,
    /// The number of the last line of each job that the owner has, as
    /// [`LentJob::seq`] told it.
    pub seen: Vec<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LentJob {
    pub state: JobState,
    /// Where it runs or ran, once it has started.
    pub lane: Option<(LaneKind, u32)>,
    pub machine: Option<String>,
    /// What it said after [`LoanOrder::seen`], and the number of the last of
    /// those lines.
    pub lines: Vec<String>,
    pub seq: u64,
    /// Where its output is.
    pub sources: Vec<String>,
}

/// How a loan stands.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum LoanState {
    /// The cell will not run it.
    Refused,
    /// It cannot say yet.
    NotYet,
    /// By the jobs of the loan.
    Jobs(Vec<LentJob>),
}

#[derive(Serialize, Deserialize)]
pub enum CellRequest {
    // Cell to root.
    Report(Box<CellReport>),
    Place {
        build: BuildId,
        needs: Vec<Need>,
        jobs: u64,
    },
    Owner(BuildId),
    /// `cell` did not take the build after all.
    Release {
        build: BuildId,
        cell: String,
    },
    // Root or cell to cell.
    Check(Vec<Need>),
    /// Where blobs are, and where to put new ones.
    Locate(Vec<BlobId>),
    // Cell to cell.
    /// Where those of the blobs are that the cell has.
    Held(Vec<BlobId>),
    Lend(Box<LoanOrder>),
    /// The loan is over.
    Forget(BuildId),
}

#[derive(Serialize, Deserialize)]
pub enum CellReply {
    Welcome(Box<Welcome>),
    Placed(Placed),
    Owner(Owned),
    /// The verdict, and whether the cell's agents may still be on their way.
    Checked(CheckAnswer, bool),
    Located(Vec<Location>),
    Held(Vec<(BlobId, Vec<String>)>),
    Lent(Box<LoanState>),
    Done,
}

/// Goes through the cells that could take a build, the least loaded first.
#[derive(Default)]
pub struct Choosing {
    refused: Option<CheckAnswer>,
    later: bool,
}

impl Choosing {
    /// Take one cell's answer, `None` if it gave none: whether it gets the
    /// build.
    pub fn consider(&mut self, answer: Option<(CheckAnswer, bool)>) -> bool {
        match answer {
            Some((answer, _)) if !matches!(answer.verdict, Verdict::WillNot(_)) => return true,
            Some((answer, false)) => self.refused = Some(answer),
            Some((_, true)) | None => self.later = true,
        }
        false
    }

    /// No cell took it. `set` is the root's plugin set.
    pub fn none(self, set: u64) -> Placed {
        match self.refused {
            _ if self.later => Placed::NotYet,
            Some(answer) => Placed::Refused(answer),
            None => Placed::Refused(CheckAnswer {
                set,
                verdict: Verdict::WillNot(vec!["no cell is up".into()]),
                mismatches: Vec::new(),
            }),
        }
    }
}

struct Seen {
    status: CellStatus,
    at: u64,
    /// Jobs placed on it since it last reported.
    placed: u64,
}

/// What the root's leader knows of the cells beyond its log. Times are
/// milliseconds from any fixed origin.
pub struct RootView {
    since: u64,
    /// A cell silent for this long is down.
    down_after: u64,
    seen: BTreeMap<String, Seen>,
}

impl RootView {
    pub fn new(now: u64, down_after: u64) -> Self {
        Self {
            since: now,
            down_after,
            seen: BTreeMap::new(),
        }
    }

    /// Take in a cell's report: what to agree on, and what to tell the cell.
    pub fn report(
        &mut self,
        now: u64,
        report: &CellReport,
        state: &State,
    ) -> (Vec<Command>, Welcome) {
        let name = report.status.name.clone();
        let mut commands = Vec::new();
        let known = state.cells.get(&name);
        if known.is_none_or(|c| c.down || c.coordinators != report.status.coordinators) {
            commands.push(Command::CellUp {
                cell: name.clone(),
                coordinators: report.status.coordinators.clone(),
            });
        }
        let mut disowned = Vec::new();
        for &build in &report.builds {
            match state.owners.get(&build) {
                Some(owner) if *owner != name => disowned.push(build),
                Some(_) => {}
                None => commands.push(Command::Own {
                    build,
                    cell: name.clone(),
                }),
            }
        }
        let behind = report.status.set != state.current || report.removed < state.removed;
        let adopt = behind.then(|| {
            let removals = state.removals.iter().filter(|r| r.number > report.removed);
            let set = Box::new(state.set_info(state.current));
            (set, removals.cloned().collect())
        });
        self.seen.insert(
            name,
            Seen {
                status: report.status.clone(),
                at: now,
                placed: 0,
            },
        );
        let welcome = Welcome {
            root: String::new(),
            cells: self.cells(state),
            disowned,
            adopt,
        };
        (commands, welcome)
    }

    /// The cells to be declared down.
    pub fn silent(&self, now: u64, state: &State) -> Vec<Command> {
        state
            .cells
            .iter()
            .filter(|(name, cell)| {
                let heard = self.seen.get(*name).map_or(self.since, |s| s.at);
                !cell.down && now.saturating_sub(heard) > self.down_after
            })
            .map(|(name, _)| Command::CellDown(name.clone()))
            .collect()
    }

    /// Whether every cell that is up has had the time to report to this
    /// leader, so that what it does not know of is not there.
    pub fn settled(&self, now: u64, state: &State) -> bool {
        now.saturating_sub(self.since) > self.down_after / 2
            || (!state.cells.is_empty()
                && state
                    .cells
                    .iter()
                    .all(|(name, cell)| cell.down || self.seen.contains_key(name)))
    }

    /// The cells that are up and heard from, the least loaded first.
    pub fn candidates(&self, state: &State) -> Vec<(String, String)> {
        let mut cells: Vec<(u64, &String, &Seen)> = self
            .seen
            .iter()
            .filter(|(name, _)| state.cells.get(*name).is_some_and(|c| !c.down))
            .map(|(name, seen)| {
                let s = &seen.status;
                let jobs = s.waiting + u64::from(s.running) + seen.placed;
                let load = (jobs * 1_000)
                    .checked_div(u64::from(s.lanes))
                    .unwrap_or(u64::MAX);
                (load, name, seen)
            })
            .collect();
        cells.sort_by_key(|&(load, name, _)| (load, name));
        cells
            .into_iter()
            .map(|(_, name, seen)| (name.clone(), seen.status.leader.clone()))
            .collect()
    }

    /// Count `jobs` on `cell` until it reports again.
    pub fn placed(&mut self, cell: &str, jobs: u64) {
        if let Some(seen) = self.seen.get_mut(cell) {
            seen.placed += jobs;
        }
    }

    fn address(&self, state: &State, cell: &str) -> Option<String> {
        match self.seen.get(cell) {
            Some(seen) => Some(seen.status.leader.clone()),
            None => state.cells.get(cell)?.coordinators.first().cloned(),
        }
    }

    pub fn owner(&self, state: &State, build: BuildId) -> Owned {
        let Some(cell) = state.owners.get(&build) else {
            return Owned::Unknown;
        };
        let cell = cell.clone();
        match self.address(state, &cell) {
            Some(addr) if state.cells.get(&cell).is_some_and(|c| !c.down) => {
                Owned::At { cell, addr }
            }
            _ => Owned::Down { cell },
        }
    }

    /// Every cell the root has known.
    pub fn cells(&self, state: &State) -> Vec<CellStatus> {
        state
            .cells
            .iter()
            .map(|(name, cell)| {
                let mut status = self.seen.get(name).map_or_else(
                    || CellStatus {
                        name: name.clone(),
                        coordinators: cell.coordinators.clone(),
                        ..CellStatus::default()
                    },
                    |seen| seen.status.clone(),
                );
                status.alive = !cell.down;
                status
            })
            .collect()
    }
}

/// What the leader of the cell `name`, whose group is at `coordinators`, tells
/// the root.
pub fn report(
    name: &str,
    leader: &str,
    coordinators: Vec<String>,
    state: &State,
    scheduler: &mut Scheduler,
) -> CellReport {
    let load = scheduler.load();
    let own = || state.builds.iter().filter(|(_, b)| !b.lent);
    let status = CellStatus {
        name: name.into(),
        leader: leader.into(),
        coordinators,
        alive: true,
        agents: load.agents,
        lanes: load.lanes,
        running: load.running,
        waiting: scheduler.backlog(state).len() as u64,
        builds: own().filter(|(_, b)| b.finished.is_none()).count() as u32,
        set: state.current,
    };
    CellReport {
        status,
        removed: state.removed,
        builds: own().map(|(&id, _)| id).collect(),
    }
}

/// What a cell must agree on to follow the root's answer.
pub fn follow_root(state: &State, welcome: &Welcome) -> Vec<Command> {
    let mut commands: Vec<Command> = welcome
        .disowned
        .iter()
        .filter(|build| state.builds.contains_key(build))
        .map(|&build| Command::Drop(build))
        .collect();
    if let Some((set, removals)) = &welcome.adopt {
        commands.push(Command::Adopt {
            set: set.clone(),
            removals: removals.clone(),
        });
    }
    commands
}

/// The loans to make of `backlog`, the jobs that have no lane in a cell of
/// `lanes` lanes. What is lent to a cell of `cells` is counted as waiting there
/// until it reports again.
pub fn borrow(
    state: &State,
    backlog: &[(BuildId, JobId)],
    lanes: usize,
    me: &str,
    cells: &mut [CellStatus],
    avoid: &HashSet<String>,
    mut id: impl FnMut() -> BuildId,
) -> Vec<Command> {
    if backlog.len() <= BORROW_OVER * lanes {
        return Vec::new();
    }
    // The most urgent stay for this cell's own lanes. A build accepted under
    // an older plugin set stays too, as the other cell need not have it.
    let mut spare: BTreeMap<BuildId, Vec<JobId>> = BTreeMap::new();
    for &(build, job) in &backlog[lanes..] {
        let ours = state
            .builds
            .get(&build)
            .is_some_and(|b| !b.lent && b.set == state.current);
        if ours {
            spare.entry(build).or_default().push(job);
        }
    }
    let free = |c: &CellStatus| {
        u64::from(c.lanes)
            .saturating_sub(u64::from(c.running) + c.waiting)
            .min(LOAN_JOBS as u64) as usize
    };
    cells.sort_by_key(|c| std::cmp::Reverse(free(c)));
    let mut loans = Vec::new();
    for cell in cells {
        if state.loans.len() + loans.len() >= MAX_LOANS {
            break;
        }
        let take = free(cell);
        if take == 0 || !cell.alive || cell.name == me || avoid.contains(&cell.name) {
            continue;
        }
        let Some(mut entry) = spare.first_entry() else {
            break;
        };
        let build = *entry.key();
        let jobs = entry.get_mut();
        let jobs: Vec<JobId> = jobs.split_off(jobs.len().saturating_sub(take));
        if entry.get().is_empty() {
            entry.remove();
        }
        cell.waiting += jobs.len() as u64;
        loans.push(Command::Borrow {
            id: id(),
            loan: Loan {
                build,
                cell: cell.name.clone(),
                jobs,
            },
        });
    }
    loans
}

/// The order that tells the other cell of loan `id`. `None` when an output a
/// job of it needs is being made again, so that the loan is to be taken back.
pub fn loan_order(state: &State, id: BuildId) -> Option<LoanOrder> {
    let loan = state.loans.get(&id)?;
    let build = state.builds.get(&loan.build)?;
    let work = build.work.as_ref()?;
    let mut graph = Graph::new();
    let mut inputs = Vec::new();
    let mut requirements = Vec::new();
    let mut needed = Vec::new();
    for &job in &loan.jobs {
        let i = job.0 as usize;
        let mut spec = work.graph.jobs().get(i)?.clone();
        spec.needs.clear();
        graph.add(spec).ok()?;
        inputs.push(*work.inputs.get(i)?);
        requirements.push(work.requirements.get(i).cloned().unwrap_or_default());
        let done = build.jobs.get(i)?.is_some();
        needed.push(match build.needed(i) {
            Some(needed) => needed,
            None if done => Vec::new(),
            None => return None,
        });
    }
    Some(LoanOrder {
        submission: Submission {
            build: id,
            label: format!("{} (lent)", build.label),
            graph,
            inputs,
            requirements,
            policy: Default::default(),
        },
        needed,
        set: build.set,
        seen: vec![0; loan.jobs.len()],
    })
}

/// What a cell asked to run a loan does.
pub enum Lending {
    /// Agree on this first.
    Accept(Box<Command>),
    Answer(LoanState),
}

/// Take an order: accept it, refuse it, or say how it stands.
pub fn lend(
    state: &State,
    scheduler: &Scheduler,
    events: &Events,
    order: &LoanOrder,
    now: u64,
) -> Lending {
    let submission = &order.submission;
    let jobs = submission.graph.jobs();
    if let Some(build) = state.builds.get(&submission.build) {
        let lent = lent_jobs(build, scheduler, events, order);
        return Lending::Answer(LoanState::Jobs(lent));
    }
    let n = jobs.len();
    if order.set != state.current || submission.inputs.len() != n || order.needed.len() != n {
        return Lending::Answer(LoanState::Refused);
    }
    let mut needs: Vec<Need> = Vec::new();
    for (i, job) in jobs.iter().enumerate() {
        let need = Need::of(job, submission.requirements.get(i));
        if !needs.contains(&need) {
            needs.push(need);
        }
    }
    if matches!(scheduler.check(state, &needs).verdict, Verdict::WillNot(_)) {
        return Lending::Answer(if scheduler.in_grace(now) {
            LoanState::NotYet
        } else {
            LoanState::Refused
        });
    }
    Lending::Accept(Box::new(Command::Lend {
        submission: Box::new(submission.clone()),
        needed: order.needed.clone(),
        set: order.set,
    }))
}

/// How the jobs of an accepted loan stand, with where they started and what
/// they have said that the owner has not had.
fn lent_jobs(
    build: &Build,
    scheduler: &Scheduler,
    events: &Events,
    order: &LoanOrder,
) -> Vec<LentJob> {
    let id = order.submission.build;
    let log = events.logs.get(&id);
    let mut lent: Vec<LentJob> = build
        .jobs
        .iter()
        .enumerate()
        .map(|(i, done)| {
            let mut lent = LentJob {
                state: JobState::Waiting,
                lane: None,
                machine: None,
                lines: Vec::new(),
                seq: order.seen.get(i).copied().unwrap_or(0),
                sources: Vec::new(),
            };
            match done {
                Some(done) => {
                    lent.state = JobState::Done {
                        outcome: done.outcome.clone(),
                        output: done.output,
                    };
                    if let Some(output) = done.output {
                        let located = scheduler.locate(&[output]);
                        lent.sources = located.into_iter().flat_map(|l| l.holders).collect();
                    }
                }
                None => {
                    if let Some(machine) = scheduler.runner(id, JobId(i as u32)) {
                        lent.state = JobState::Running {
                            machine: machine.to_string(),
                        };
                    }
                }
            }
            lent
        })
        .collect();
    let Some(log) = log else { return lent };
    let mut said: Vec<Vec<(u64, &String)>> = vec![Vec::new(); lent.len()];
    for event in log.events() {
        let i = event.job.0 as usize;
        let Some(job) = lent.get_mut(i) else { continue };
        match &event.kind {
            EventKind::Started {
                machine,
                lane,
                index,
            } => {
                job.machine = log.machines.get(machine.0 as usize).cloned();
                job.lane = Some((*lane, *index));
            }
            EventKind::Log(line) if event.seq > job.seq => said[i].push((event.seq, line)),
            _ => {}
        }
    }
    let mut bytes = 0;
    for (job, said) in lent.iter_mut().zip(said) {
        if bytes >= LENT_BYTES {
            // These come with a later answer.
            continue;
        }
        let Some(&(last, _)) = said.last() else {
            continue;
        };
        job.seq = last;
        let more = said.len().saturating_sub(LENT_LINES);
        job.lines = said[more..].iter().map(|&(_, line)| line.clone()).collect();
        bytes += job.lines.iter().map(String::len).sum::<usize>();
    }
    lent
}

/// Put into the events of `term` that `job` of `build` started on `machine`,
/// unless they say so already.
fn tell_start(
    log: &mut EventLog,
    job: JobId,
    machine: &str,
    (lane, index): (LaneKind, u32),
    term: u64,
    at_ns: u64,
) -> bool {
    let machine = log.machine(machine);
    let kind = EventKind::Started {
        machine,
        lane,
        index,
    };
    let last = log
        .of(job)
        .filter(|e| matches!(e.kind, EventKind::Started { .. } | EventKind::Finished(_)))
        .last();
    if last.is_some_and(|e| e.kind == kind) {
        return false;
    }
    log.append(term, at_ns, job, kind);
    true
}

/// How many lines of `job` the events have from its last run in `cell`.
fn lines_from(log: &EventLog, job: JobId, cell: &str) -> usize {
    let mut there = false;
    let mut lines = 0;
    for event in log.of(job) {
        match &event.kind {
            EventKind::Started { machine, .. } => {
                let name = log.machines.get(machine.0 as usize);
                there = name
                    .and_then(|n| n.strip_prefix(cell))
                    .is_some_and(|n| n.starts_with('/'));
                lines = 0;
            }
            EventKind::Log(_) if there => lines += 1,
            _ => {}
        }
    }
    lines
}

/// Take what the other cell said of loan `id`: the results to agree on, and
/// whether events were added. Where the jobs started and what they said goes
/// into the events of `term` as it arrives; `seen` is the last line taken of
/// each job.
#[allow(clippy::too_many_arguments)]
pub fn collect(
    state: &State,
    events: &mut Events,
    id: BuildId,
    jobs: &[LentJob],
    term: u64,
    now: u64,
    at_ns: u64,
    seen: &mut HashMap<(BuildId, JobId), u64>,
) -> (Vec<crate::state::Report>, bool) {
    let mut reports = Vec::new();
    let mut added = false;
    let Some(loan) = state.loans.get(&id) else {
        return (reports, added);
    };
    let Some(build) = state.builds.get(&loan.build) else {
        return (reports, added);
    };
    for (&job, lent) in loan.jobs.iter().zip(jobs) {
        if !matches!(build.jobs.get(job.0 as usize), Some(None)) {
            continue;
        }
        let log = events.log(loan.build, now);
        if let (Some(machine), Some(lane)) = (&lent.machine, lent.lane) {
            let machine = format!("{}/{machine}", loan.cell);
            added |= tell_start(log, job, &machine, lane, term, at_ns);
        }
        // Without a number of its own, a new leader skips as many lines as the
        // one before it had passed on.
        let have = match seen.insert((id, job), lent.seq) {
            Some(_) => 0,
            None => lines_from(log, job, &loan.cell),
        };
        for line in lent.lines.iter().skip(have) {
            log.append(term, at_ns, job, EventKind::Log(line.clone()));
            added = true;
        }
        let JobState::Done { outcome, output } = &lent.state else {
            continue;
        };
        reports.push(crate::state::Report {
            build: loan.build,
            job,
            outcome: outcome.clone(),
            output: *output,
        });
    }
    (reports, added)
}
