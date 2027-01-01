//! A large cluster in one thread: 10,000 agents in 20 cells with a root, the
//! real state machines, schedulers and cell logic, pretend machines and a
//! clock that is counted. Coordinators and whole cells fail, and every build
//! must end well or be reported as on a cell that is down.
//!
//! A leader that dies is a new scheduler and a new term over the same state,
//! which is what Raft gives; the messages between the groups are calls.

use std::collections::{BTreeMap, HashMap, HashSet};

use nebula_proto::wire::{AgentInfo, Heartbeat, JobResult, Running, Submission};
use nebula_proto::{BlobId, BuildId, BuilderRef, Graph, JobId, JobSpec, LaneKind, Outcome};

use crate::cells::{self, Choosing, Lending, LoanState, Owned, Placed, RootView, Welcome};
use crate::events::Events;
use crate::sched::{Need, SchedConfig, Scheduler};
use crate::state::{Applied, Command, Report, State};

const CELLS: usize = 20;
const AGENTS: usize = 500;
const STEP: u64 = 200;
const DOWN_AFTER: u64 = 6_000;
/// How long a cell or the root takes to elect a new leader.
const ELECTION: u64 = 1_600;
/// Builds are sent for this long, and failures made.
const SENDING: u64 = 60_000;
const DEADLINE: u64 = 400_000;

struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

struct Machine {
    name: String,
    /// Dead until this time.
    down_until: u64,
    registered: bool,
    running: Vec<(Running, u64, BlobId)>,
    blobs: HashSet<BlobId>,
    added: Vec<BlobId>,
    ready_set: u64,
}

struct Cell {
    name: String,
    state: State,
    scheduler: Scheduler,
    events: Events,
    /// The last line taken of each lent job.
    seen: HashMap<(BuildId, JobId), u64>,
    term: u64,
    machines: Vec<Machine>,
    by_name: HashMap<String, usize>,
    /// Without a leader until this time.
    elected_at: u64,
    /// The whole cell is gone until this time.
    down_until: u64,
    /// Nothing passes between it and the root until this time.
    cut_until: u64,
    welcome: Welcome,
    sent: BTreeMap<BuildId, String>,
    finish: Vec<Report>,
    /// Since when it has had both waiting jobs and many idle lanes.
    idle_since: Option<u64>,
}

struct Root {
    state: State,
    view: RootView,
    elected_at: u64,
}

struct Wanted {
    submission: Submission,
    /// Whether the client sends it again when its cell is down.
    again: bool,
    /// The cell whose agents got the inputs.
    accepted: Option<String>,
    done: bool,
    unavailable: bool,
    sent_again: u32,
}

#[derive(Default)]
struct Counts {
    leaders_killed: u32,
    cells_killed: u32,
    agents_killed: u32,
    loans: HashSet<BuildId>,
    lent_done: usize,
    disowned: usize,
    most_running: usize,
    longest_idle: u64,
}

fn config() -> SchedConfig {
    SchedConfig {
        memory_floor: 0,
        ..SchedConfig::default()
    }
}

fn builtin() -> BuilderRef {
    BuilderRef {
        id: "work".into(),
        version: 1,
    }
}

fn cell(i: usize) -> Cell {
    let name = format!("c{i:02}");
    let machines: Vec<Machine> = (0..AGENTS)
        .map(|a| Machine {
            name: format!("{name}-{a:03}"),
            down_until: 0,
            registered: false,
            running: Vec::new(),
            blobs: HashSet::new(),
            added: Vec::new(),
            ready_set: 0,
        })
        .collect();
    Cell {
        by_name: machines
            .iter()
            .enumerate()
            .map(|(i, m)| (m.name.clone(), i))
            .collect(),
        name,
        state: State::default(),
        scheduler: Scheduler::new(1, 0, config()),
        events: Events::default(),
        seen: HashMap::new(),
        term: 1,
        machines,
        elected_at: 0,
        down_until: 0,
        cut_until: 0,
        welcome: Welcome::default(),
        sent: BTreeMap::new(),
        finish: Vec::new(),
        idle_since: None,
    }
}

impl Cell {
    fn up(&self, now: u64) -> bool {
        now >= self.down_until
    }

    fn led(&self, now: u64) -> bool {
        self.up(now) && now >= self.elected_at
    }

    fn apply(&mut self, command: Command) -> Applied {
        self.state.apply(self.term, command)
    }

    fn new_leader(&mut self, now: u64) {
        self.term += 1;
        self.elected_at = now + ELECTION;
        self.scheduler = Scheduler::new(self.term, self.elected_at, config());
        self.events = Events::default();
        self.seen.clear();
        self.sent.clear();
        self.finish.clear();
        self.welcome = Welcome::default();
    }

    /// One heartbeat of machine `i`, and doing what it is answered.
    fn beat(&mut self, now: u64, i: usize, reachable: &HashSet<String>) {
        let machine = &mut self.machines[i];
        if now < machine.down_until {
            return;
        }
        if !machine.registered {
            let info = AgentInfo {
                name: machine.name.clone(),
                blob_addr: machine.name.clone(),
                os: "linux".into(),
                arch: "x86_64".into(),
                cpu_lanes: 1,
                gpus: Vec::new(),
                memory_bytes: 1 << 33,
                toolchains: Vec::new(),
                host_version: None,
                ready_set: machine.ready_set,
                refused: Vec::new(),
                builtin: vec![builtin()],
                running: machine.running.iter().map(|r| r.0).collect(),
                blobs: machine.blobs.iter().copied().collect(),
            };
            machine.added.clear();
            machine.registered = true;
            self.scheduler.register(now, info, &self.state);
        }
        let beat = Heartbeat {
            name: machine.name.clone(),
            free_memory_bytes: 1 << 32,
            paused: false,
            ready_set: machine.ready_set,
            sync_error: None,
            running: machine.running.iter().map(|r| r.0).collect(),
            added_blobs: std::mem::take(&mut machine.added),
            dropped_blobs: Vec::new(),
            events: Vec::new(),
            held_sets: Vec::new(),
            refused: Vec::new(),
            load: Default::default(),
        };
        if !self.scheduler.heartbeat(now, &beat, &self.state) {
            machine.registered = false;
            return;
        }
        let orders = self.scheduler.orders(&machine.name, now, &self.state);
        machine.ready_set = orders.current_set;
        for (blob, sources) in orders.copy {
            if sources.iter().any(|s| reachable.contains(s)) && machine.blobs.insert(blob) {
                machine.added.push(blob);
            }
        }
        for key in orders.cancel {
            machine.running.retain(|r| (r.0.build, r.0.job) != key);
        }
        for lease in orders.start {
            let key = (lease.running.build, lease.running.job);
            if machine.running.iter().any(|r| (r.0.build, r.0.job) == key) {
                continue;
            }
            // Fetch from whoever the lease names; give the job up if nobody
            // it names is there, as an agent does.
            let fetched = std::iter::once(lease.input)
                .chain(lease.needed.iter().copied())
                .all(|blob| {
                    machine.blobs.contains(&blob)
                        || lease
                            .sources
                            .iter()
                            .any(|(b, s)| *b == blob && s.iter().any(|a| reachable.contains(a)))
                });
            if !fetched {
                continue;
            }
            // Takes 3 to 9 seconds, by the input.
            let takes = 3_000 + u64::from(lease.input.0[0]) * 23;
            let output = BlobId::of(&lease.input.0);
            machine.running.push((lease.running, now + takes, output));
        }
    }

    /// Send the results of what machine `i` has finished.
    fn results(&mut self, now: u64, i: usize) -> bool {
        let machine = &mut self.machines[i];
        if now < machine.down_until || !machine.registered {
            return false;
        }
        let mut any = false;
        let mut left = Vec::new();
        for (running, until, output) in std::mem::take(&mut machine.running) {
            if until > now {
                left.push((running, until, output));
                continue;
            }
            any = true;
            machine.blobs.insert(output);
            machine.added.push(output);
            let result = JobResult {
                name: machine.name.clone(),
                running,
                outcome: Outcome::Succeeded,
                output: Some(output),
            };
            self.finish
                .extend(self.scheduler.result(now, &result, &self.state));
        }
        machine.running = left;
        any
    }

    fn pass(&mut self, now: u64, reachable: &HashSet<String>) {
        if now.is_multiple_of(1_000) {
            // A machine that died comes back empty.
            for machine in &mut self.machines {
                if machine.down_until == now {
                    machine.blobs.clear();
                }
            }
        }
        let phase = (now / STEP) as usize % 5;
        for i in 0..self.machines.len() {
            let done = self.results(now, i);
            if done || i % 5 == phase || !self.machines[i].registered {
                self.beat(now, i, reachable);
            }
        }
        if !self.finish.is_empty() {
            let reports = std::mem::take(&mut self.finish);
            self.apply(Command::Finish(reports));
        }
        let (tick, _) = self
            .events
            .record(&mut self.scheduler, &self.state, now, now);
        if !tick.finish.is_empty() {
            self.apply(Command::Finish(tick.finish));
        }
        if !tick.reopen.is_empty() {
            self.apply(Command::Reopen(tick.reopen));
        }
        // What the bells ring for.
        for name in &tick.wake {
            if let Some(&i) = self.by_name.get(name) {
                self.beat(now, i, reachable);
            }
        }
    }

    /// Note whether the machines are being kept busy.
    fn measure(&mut self, now: u64, counts: &mut Counts) -> usize {
        let alive = self.machines.iter().filter(|m| now >= m.down_until);
        let (mut busy, mut idle) = (0, 0);
        for machine in alive {
            if machine.running.is_empty() {
                idle += 1;
            } else {
                busy += 1;
            }
        }
        let settled = self.led(now) && now > self.elected_at + 5_000;
        let backlog = if settled && now.is_multiple_of(1_000) {
            self.scheduler.backlog(&self.state).len()
        } else if settled {
            return busy;
        } else {
            0
        };
        if backlog > AGENTS / 2 && idle > AGENTS / 4 {
            let since = *self.idle_since.get_or_insert(now);
            counts.longest_idle = counts.longest_idle.max(now - since);
        } else {
            self.idle_since = None;
        }
        busy
    }
}

fn blob_of(build: BuildId, job: usize) -> BlobId {
    BlobId::of(format!("{build} {job}").as_bytes())
}

fn submission(n: u128, jobs: usize, chained: bool) -> Submission {
    let build = BuildId(uuid::Uuid::from_u128(n));
    let mut graph = Graph::new();
    for i in 0..jobs {
        let mut job = JobSpec::new("j", "work", LaneKind::Cpu);
        job.version = 1;
        if chained && i % 3 != 0 {
            job = job.after(JobId(i as u32 - 1));
        }
        graph.add(job).unwrap();
    }
    Submission {
        build,
        label: "sim".into(),
        inputs: (0..jobs).map(|i| blob_of(build, i)).collect(),
        graph,
        requirements: Vec::new(),
        policy: Default::default(),
    }
}

struct World {
    now: u64,
    random: Random,
    root: Root,
    cells: Vec<Cell>,
    builds: Vec<Wanted>,
    counts: Counts,
    loan_ids: u128,
}

impl World {
    fn new(seed: u64) -> Self {
        Self {
            now: 0,
            random: Random(seed),
            root: Root {
                state: State::default(),
                view: RootView::new(0, DOWN_AFTER),
                elected_at: 0,
            },
            cells: (0..CELLS).map(cell).collect(),
            builds: Vec::new(),
            counts: Counts::default(),
            loan_ids: 1 << 100,
        }
    }

    fn index(&self, name: &str) -> usize {
        self.cells.iter().position(|c| c.name == name).unwrap()
    }

    fn root_led(&self) -> bool {
        self.now >= self.root.elected_at
    }

    /// The addresses of every machine that can be fetched from.
    fn reachable(&self) -> HashSet<String> {
        let up = self.cells.iter().filter(|c| c.up(self.now));
        up.flat_map(|c| &c.machines)
            .filter(|m| self.now >= m.down_until)
            .map(|m| m.name.clone())
            .collect()
    }

    /// Send a build, as a client does until it is accepted.
    fn send(&mut self, b: usize) {
        if !self.root_led() {
            return;
        }
        let id = self.builds[b].submission.build;
        let owned = self.root.view.owner(&self.root.state, id);
        let target = match owned {
            Owned::At { cell, .. } => cell,
            _ => {
                if !self.root.view.settled(self.now, &self.root.state) {
                    return;
                }
                let mut choosing = Choosing::default();
                let submission = &self.builds[b].submission;
                let needs = vec![Need::of(&submission.graph.jobs()[0], None)];
                let jobs = submission.graph.len() as u64;
                let mut chosen = None;
                for (name, _) in self.root.view.candidates(&self.root.state) {
                    let c = &self.cells[self.index(&name)];
                    let answer = c.led(self.now).then(|| {
                        let answer = c.scheduler.check(&c.state, &needs);
                        (answer, c.scheduler.in_grace(self.now))
                    });
                    if choosing.consider(answer) {
                        chosen = Some(name);
                        break;
                    }
                }
                let Some(cell) = chosen else {
                    assert!(
                        !matches!(choosing.none(0), Placed::Refused(_)),
                        "build {b} was refused at {}",
                        self.now
                    );
                    return;
                };
                let command = Command::Own { build: id, cell };
                let Applied::Owner(owner) = self.root.state.apply(1, command) else {
                    panic!("no owner")
                };
                self.root.view.placed(&owner, jobs);
                owner
            }
        };
        let i = self.index(&target);
        if !self.cells[i].led(self.now) {
            return;
        }
        // The client uploads to the cell it talks to, which for half the
        // builds is not the one that gets them.
        let home = if b.is_multiple_of(2) { i } else { b % 4 };
        let home = if self.cells[home].up(self.now) {
            home
        } else {
            i
        };
        for (job, &blob) in self.builds[b].submission.inputs.iter().enumerate() {
            for copy in 0..2 {
                let m = (job + copy * 7 + b) % AGENTS;
                let machine = &mut self.cells[home].machines[m];
                if machine.blobs.insert(blob) {
                    machine.added.push(blob);
                }
            }
        }
        let submission = self.builds[b].submission.clone();
        let c = &mut self.cells[i];
        let set = c.state.current;
        let applied = c.apply(Command::Submit {
            submission: Box::new(submission),
            set,
        });
        assert_eq!(applied, Applied::Accepted { set });
        self.builds[b].accepted = Some(target);
    }

    /// The client asks how its builds are.
    fn poll(&mut self) {
        if !self.root_led() {
            return;
        }
        for b in 0..self.builds.len() {
            let wanted = &self.builds[b];
            if wanted.done || wanted.unavailable {
                continue;
            }
            if wanted.accepted.is_none() {
                self.send(b);
                continue;
            }
            let id = wanted.submission.build;
            match self.root.view.owner(&self.root.state, id) {
                Owned::Down { .. } => {
                    let wanted = &mut self.builds[b];
                    if wanted.again {
                        wanted.sent_again += 1;
                        wanted.accepted = None;
                        self.send(b);
                    } else {
                        wanted.unavailable = true;
                    }
                }
                Owned::At { cell, .. } => {
                    let i = self.index(&cell);
                    let c = &self.cells[i];
                    if !c.led(self.now) {
                        continue;
                    }
                    match c.state.builds.get(&id) {
                        Some(build) if build.finished.is_some() => {
                            assert_eq!(build.failed, 0, "build {b} on {cell}: {:?}", {
                                build
                                    .jobs
                                    .iter()
                                    .flatten()
                                    .find(|j| !j.outcome.is_success())
                            });
                            self.builds[b].done = true;
                        }
                        Some(_) => {}
                        None => panic!("{cell} owns build {b} and does not have it"),
                    }
                }
                Owned::Unknown => panic!("the root forgot build {b}"),
            }
        }
    }

    /// Every cell's report to the root, and what it does with the answer.
    fn report(&mut self) {
        if !self.root_led() {
            return;
        }
        for command in self.root.view.silent(self.now, &self.root.state) {
            self.root.state.apply(1, command);
        }
        for c in &mut self.cells {
            if !c.led(self.now) || self.now < c.cut_until {
                continue;
            }
            let report = cells::report(
                &c.name,
                &c.name,
                vec![c.name.clone()],
                &c.state,
                &mut c.scheduler,
            );
            let (commands, welcome) = self.root.view.report(self.now, &report, &self.root.state);
            for command in commands {
                self.root.state.apply(1, command);
            }
            for command in cells::follow_root(&c.state, &welcome) {
                self.counts.disowned += usize::from(matches!(command, Command::Drop(_)));
                c.apply(command);
            }
            c.welcome = welcome;
        }
    }

    /// Each led cell looks for the blobs it lacks, lends what it cannot run and
    /// asks about what it lent.
    fn between_cells(&mut self) {
        for i in 0..CELLS {
            if !self.cells[i].led(self.now) {
                continue;
            }
            let others: Vec<usize> = self.cells[i]
                .welcome
                .cells
                .iter()
                .filter(|s| s.alive && s.name != self.cells[i].name)
                .map(|s| self.index(&s.name))
                .collect();
            let c = &mut self.cells[i];
            let wanted = c.scheduler.wanted(&c.state);
            let mut found: HashMap<BlobId, Vec<String>> = HashMap::new();
            let mut all = true;
            if !wanted.is_empty() {
                for &o in &others {
                    if !self.cells[o].led(self.now) {
                        all = false;
                        continue;
                    }
                    for (blob, holders) in self.cells[o].scheduler.held(&wanted) {
                        found.entry(blob).or_default().extend(holders);
                    }
                }
                self.cells[i].scheduler.set_external(&wanted, found, all);
            }
            self.borrow(i);
        }
    }

    fn borrow(&mut self, i: usize) {
        let c = &mut self.cells[i];
        if !c.scheduler.in_grace(self.now) {
            let backlog = c.scheduler.backlog(&c.state);
            let lanes = c.scheduler.load().lanes as usize;
            let ids = &mut self.loan_ids;
            let loans = cells::borrow(
                &c.state,
                &backlog,
                lanes,
                &c.name,
                &mut c.welcome.cells,
                &HashSet::new(),
                || {
                    *ids += 1;
                    BuildId(uuid::Uuid::from_u128(*ids))
                },
            );
            for loan in loans {
                if let Command::Borrow { id, .. } = &loan {
                    self.counts.loans.insert(*id);
                }
                c.apply(loan);
            }
        }
        let loans: Vec<(BuildId, String)> = self.cells[i]
            .state
            .loans
            .iter()
            .map(|(&id, l)| (id, l.cell.clone()))
            .collect();
        for (id, lender) in loans {
            let l = self.index(&lender);
            let alive = self.cells[i]
                .welcome
                .cells
                .iter()
                .any(|s| s.name == lender && s.alive);
            let mut order = cells::loan_order(&self.cells[i].state, id);
            if let (Some(order), Some(loan)) = (&mut order, self.cells[i].state.loans.get(&id)) {
                for (seen, &job) in order.seen.iter_mut().zip(&loan.jobs) {
                    *seen = self.cells[i].seen.get(&(id, job)).copied().unwrap_or(0);
                }
            }
            let (Some(order), true) = (order, alive) else {
                if !self.cells[i].welcome.cells.is_empty() {
                    self.cells[i].apply(Command::Return(id));
                }
                continue;
            };
            self.cells[i].sent.insert(id, lender);
            let now = self.now;
            if !self.cells[l].led(now) {
                continue;
            }
            let answer = loop {
                let c = &self.cells[l];
                match cells::lend(&c.state, &c.scheduler, &c.events, &order, now) {
                    Lending::Answer(answer) => break answer,
                    Lending::Accept(command) => {
                        self.cells[l].apply(*command);
                    }
                }
            };
            match answer {
                LoanState::Refused => {
                    self.cells[i].apply(Command::Return(id));
                }
                LoanState::NotYet => {}
                LoanState::Jobs(jobs) => {
                    let c = &mut self.cells[i];
                    for lent in &jobs {
                        if let nebula_proto::wire::JobState::Done {
                            output: Some(output),
                            ..
                        } = &lent.state
                        {
                            let found = HashMap::from([(*output, lent.sources.clone())]);
                            c.scheduler.set_external(&[*output], found, false);
                        }
                    }
                    let term = c.term;
                    let seen = &mut c.seen;
                    let (reports, _) =
                        cells::collect(&c.state, &mut c.events, id, &jobs, term, now, now, seen);
                    self.counts.lent_done += reports.len();
                    c.apply(Command::Finish(reports));
                }
            }
        }
        let over: Vec<(BuildId, String)> = self.cells[i]
            .sent
            .iter()
            .filter(|(id, _)| !self.cells[i].state.loans.contains_key(id))
            .map(|(&id, cell)| (id, cell.clone()))
            .collect();
        for (id, lender) in over {
            self.cells[i].sent.remove(&id);
            let l = self.index(&lender);
            self.cells[l].apply(Command::Drop(id));
        }
    }

    fn fail(&mut self) {
        let now = self.now;
        if now >= SENDING {
            return;
        }
        // A cell's leader every two seconds, and the root's now and then.
        if now.is_multiple_of(2_000) && now > 0 {
            let i = self.random.below(CELLS as u64) as usize;
            if self.cells[i].led(now) {
                self.cells[i].new_leader(now);
                self.counts.leaders_killed += 1;
            }
        }
        if now.is_multiple_of(13_000) && now > 0 {
            self.root.elected_at = now + ELECTION;
            self.root.view = RootView::new(self.root.elected_at, DOWN_AFTER);
            self.counts.leaders_killed += 1;
        }
        // Two cells die for good, one comes back, and one is only cut off from
        // the root, so that it runs what another has been given.
        for (at, i, until) in [
            (16_000, 5, u64::MAX),
            (30_000, 9, u64::MAX),
            (20_000, 12, 45_000),
        ] {
            if now == at {
                let c = &mut self.cells[i];
                c.down_until = until;
                if until != u64::MAX {
                    c.new_leader(until);
                }
                self.counts.cells_killed += 1;
            }
        }
        if now == 24_000 {
            self.cells[7].cut_until = 38_000;
        }
        if now.is_multiple_of(1_000) {
            for _ in 0..3 {
                let i = self.random.below(CELLS as u64) as usize;
                let m = self.random.below(AGENTS as u64) as usize;
                let machine = &mut self.cells[i].machines[m];
                machine.down_until = now + 8_000;
                machine.registered = false;
                machine.running.clear();
                machine.added.clear();
                self.counts.agents_killed += 1;
            }
        }
    }

    fn step(&mut self) {
        let now = self.now;
        self.fail();
        // Builds of 300 jobs, and now and then one too big for its cell.
        if (2_000..SENDING).contains(&now) && now.is_multiple_of(400) {
            let n = self.builds.len();
            let big = n % 25 == 10;
            let (jobs, chained) = if big { (3_000, false) } else { (450, true) };
            self.builds.push(Wanted {
                submission: submission(n as u128 + 1, jobs, chained),
                again: !n.is_multiple_of(3),
                accepted: None,
                done: false,
                unavailable: false,
                sent_again: 0,
            });
        }
        let reachable = self.reachable();
        let mut running = 0;
        for c in &mut self.cells {
            if c.led(now) {
                c.pass(now, &reachable);
            }
            if c.up(now) {
                running += c.measure(now, &mut self.counts);
            }
        }
        self.counts.most_running = self.counts.most_running.max(running);
        if now.is_multiple_of(600) {
            self.report();
            self.between_cells();
            self.poll();
        }
        self.now += STEP;
    }
}

#[test]
fn ten_thousand_agents_stay_scheduled_while_coordinators_and_cells_fail() {
    let mut world = World::new(0x5eed);
    let started = std::time::Instant::now();
    loop {
        if world.now.is_multiple_of(4_000) {
            eprintln!(
                "at {} s after {:?}: {} open, {} loans",
                world.now / 1000,
                started.elapsed(),
                world
                    .builds
                    .iter()
                    .filter(|b| !b.done && !b.unavailable)
                    .count(),
                world.counts.loans.len()
            );
        }
        world.step();
        let open = world.builds.iter().any(|b| !b.done && !b.unavailable);
        if world.now > SENDING && !open {
            break;
        }
        assert!(
            world.now < DEADLINE,
            "builds left: {:?}",
            world
                .builds
                .iter()
                .enumerate()
                .filter(|(_, b)| !b.done && !b.unavailable)
                .map(|(i, b)| (i, b.accepted.clone()))
                .collect::<Vec<_>>()
        );
    }
    let jobs: usize = world.builds.iter().map(|b| b.submission.graph.len()).sum();
    let done = world.builds.iter().filter(|b| b.done).count();
    let unavailable = world.builds.iter().filter(|b| b.unavailable).count();
    let again: u32 = world.builds.iter().map(|b| b.sent_again).sum();
    let c = &world.counts;
    println!(
        "{} builds of {jobs} jobs in {} s: {done} done, {unavailable} unavailable, {again} sent \
         again; {} leaders, {} cells and {} agents killed; {} loans, {} lent jobs done, {} \
         disowned; {} jobs at once; idle with work for {} ms at most",
        world.builds.len(),
        world.now / 1_000,
        c.leaders_killed,
        c.cells_killed,
        c.agents_killed,
        c.loans.len(),
        c.lent_done,
        c.disowned,
        c.most_running,
        c.longest_idle,
    );
    assert_eq!(done + unavailable, world.builds.len());
    // Only builds of cells that were down or cut off, whose client did not send them
    // again.
    for (i, wanted) in world.builds.iter().enumerate() {
        if wanted.unavailable {
            let cell = wanted.accepted.as_deref().unwrap();
            assert!(
                !wanted.again && ["c05", "c07", "c09", "c12"].contains(&cell),
                "{i}: {cell}"
            );
        }
    }
    assert!(unavailable > 0 && again > 0, "no cell took builds with it");
    assert!(c.lent_done > 0, "nothing was borrowed");
    assert!(c.disowned > 0, "no cell came back to builds that had moved");
    assert!(c.most_running > CELLS * AGENTS * 8 / 10);
    assert!(c.longest_idle < 8_000);
}
