//! A root group and cells of real coordinators on localhost, with pretend
//! agents: placement, redirects, borrowing and the failure of a cell's leader
//! and of a whole cell.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use nebula_coordinator::Place;
use nebula_net::{Cluster, Keys};
use nebula_proto::wire::{
    BuildStatus, CellStatus, ClusterStatus, JobState, PluginChange, Request, Response, Submission,
    UNAVAILABLE,
};
use nebula_proto::{BuildId, BuilderInfo, BuilderRef, EventKind, LaneKind, Outcome, PluginEntry};

/// A root of three coordinators and cells by these names and sizes.
struct World {
    root: Group,
    cells: Vec<Group>,
}

impl World {
    async fn start(cells: &[(&str, u64)]) -> Self {
        let keys: Keys = keys();
        let root = Group::start(keys.clone(), 3, Place::Root, "", 1_024).await;
        let mut groups = Vec::new();
        for &(name, size) in cells {
            let place = Place::Cell(root.addrs());
            groups.push(Group::start(keys.clone(), size, place, name, 1_024).await);
        }
        let world = Self {
            root,
            cells: groups,
        };
        world
            .until("the cells have not all reported", |status| {
                status.cells.len() == cells.len() && status.cells.iter().all(|c| c.alive)
            })
            .await;
        world
    }

    /// Wait until the root's view is as `holds` says.
    async fn until(&self, what: &str, holds: impl Fn(&ClusterStatus) -> bool) -> ClusterStatus {
        let until = Instant::now() + PATIENCE;
        let client = self.root.client();
        loop {
            let status = cluster_status(&client).await;
            if holds(&status) {
                return status;
            }
            assert!(Instant::now() < until, "{what}: {status:?}");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// Wait until cell `name` has reported `agents` agents.
    async fn agents(&self, name: &str, agents: u32) {
        self.until("the agents have not joined", |status| {
            cell(status, name).agents == agents
        })
        .await;
    }

    async fn end(self) {
        for cell in self.cells {
            cell.end().await;
        }
        self.root.end().await;
    }
}

fn cell<'a>(status: &'a ClusterStatus, name: &str) -> &'a CellStatus {
    status.cells.iter().find(|c| c.name == name).unwrap()
}

async fn cluster_status(client: &Cluster) -> ClusterStatus {
    match client.call(&Request::Cluster, PATIENCE).await.unwrap() {
        Response::Cluster(status) => *status,
        other => panic!("{other:?}"),
    }
}

async fn status(client: &Cluster, build: BuildId) -> BuildStatus {
    match client
        .call(&Request::Status(build), PATIENCE)
        .await
        .unwrap()
    {
        Response::Status(status) => *status,
        other => panic!("{other:?}"),
    }
}

/// Jobs side by side.
fn flat(label: &str, jobs: usize) -> Submission {
    let mut build = submission(label, "work", jobs);
    let mut graph = nebula_proto::Graph::new();
    for job in build.graph.jobs() {
        let mut job = job.clone();
        job.needs.clear();
        graph.add(job).unwrap();
    }
    build.graph = graph;
    build
}

fn agents(group: &Group, prefix: &str, count: u32, job_ms: u64, build: &Submission) -> Vec<Agent> {
    (0..count)
        .map(|i| agent(group, &format!("{prefix}-{i}"), 2, job_ms, &build.inputs))
        .collect()
}

/// How many jobs started on these agents, whatever build they were of: lent
/// jobs run as a build of the loan.
fn all_runs(agents: &[Agent]) -> u32 {
    let runs = |a: &Agent| a.seen.lock().unwrap().runs.values().sum::<u32>();
    agents.iter().map(runs).sum()
}

/// How many of the jobs started on these agents belong to `build`.
fn runs(agents: &[Agent], build: BuildId) -> u32 {
    agents
        .iter()
        .map(|a| {
            let seen = a.seen.lock().unwrap();
            let own = seen.runs.iter().filter(|(key, _)| key.0 == build);
            own.map(|(_, &n)| n).sum::<u32>()
        })
        .sum()
}

fn succeeded(status: &BuildStatus) -> bool {
    status
        .jobs
        .iter()
        .all(|j| matches!(j, JobState::Done { outcome, .. } if outcome.is_success()))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn builds_are_placed_and_requests_find_them() {
    let world = World::start(&[("east", 3), ("west", 1)]).await;
    let first = submission("one", "work", 12);
    // Every input is on the agents of the east, so the west has to get it there.
    let east = agents(&world.cells[0], "east", 2, 1_000, &first);
    let mut second = submission("two", "work", 12);
    second.inputs.clone_from(&first.inputs);
    let west = [
        agent(&world.cells[1], "west-0", 2, 1_000, &[]),
        agent(&world.cells[1], "west-1", 2, 1_000, &[]),
    ];
    world.agents("east", 2).await;
    world.agents("west", 2).await;

    // A client that knows only the east can send and follow either.
    let client = world.cells[0].client();
    submit(&client, &first).await;
    // The loads the root places by are a moment old.
    world
        .until("the first build does not show", |status| {
            cell(status, "east").running > 0
        })
        .await;
    submit(&client, &second).await;
    // The second went to the other cell, which is where its jobs ran.
    assert_eq!(follow(&client, &first, |_| {}).await.len(), 12);
    let outcomes = follow(&client, &second, |_| {}).await;
    assert_eq!(outcomes.len(), 12);
    assert!(outcomes.values().all(Outcome::is_success), "{outcomes:?}");
    assert_eq!(
        (runs(&east, first.build), runs(&west, first.build)),
        (12, 0)
    );
    assert_eq!(
        (runs(&east, second.build), runs(&west, second.build)),
        (0, 12)
    );
    // The west was told to fetch from the machines of the east.
    let sources = west[0].seen.lock().unwrap().sources.clone();
    assert!(
        sources.iter().any(|s| s.starts_with("east-")),
        "{sources:?}"
    );

    // A client that knows only the root, and one coordinator asked directly.
    let root = world.root.client();
    assert!(succeeded(&status(&root, first.build).await));
    assert!(succeeded(&status(&root, second.build).await));
    let leader = world.cells[0].leader().await;
    let sent_on = world.cells[0]
        .ask(leader, &Request::Status(second.build))
        .await;
    let west_addr = world.cells[1].addrs()[0].clone();
    assert_eq!(sent_on, Response::NotLeader(Some(west_addr.clone())));
    // The same build again, to anyone, is the same build.
    submit(&root, &second).await;
    submit(&client, &second).await;
    assert_eq!(runs(&west, second.build), 12);

    // The status anywhere lists the cells.
    for asked in [&root, &client] {
        let seen = cluster_status(asked).await;
        let names: Vec<&str> = seen.cells.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["east", "west"]);
        assert_eq!(cell(&seen, "east").lanes, 4);
    }

    // A change of the plugin set goes to the root, whoever is asked, and every
    // cell has it when it is answered.
    let put = Request::ChangePlugins(PluginChange::Put(plugin()));
    let changed = world.cells[0].admin().call(&put, PATIENCE).await.unwrap();
    assert_eq!(changed, Response::Changed { set: 1 });
    for group in &world.cells {
        let plugins = group.client().call(&Request::Plugins, PATIENCE).await;
        assert!(
            matches!(&plugins, Ok(Response::Plugins(set)) if set.number == 1),
            "{plugins:?}"
        );
    }
    // No agent can load it, which the root says after asking every cell.
    let check = Request::CheckBuild {
        builders: vec![BuilderRef {
            id: "nothing".into(),
            version: 1,
        }],
        requirements: Vec::new(),
    };
    let checked = client.call(&check, PATIENCE).await.unwrap();
    assert!(
        matches!(&checked, Response::Checked(a) if !a.mismatches.is_empty()),
        "{checked:?}"
    );
    world.end().await;
}

fn plugin() -> PluginEntry {
    PluginEntry {
        id: "plug".into(),
        version: "1.0".into(),
        host_version: "h".into(),
        builders: vec![BuilderInfo {
            builder: BuilderRef {
                id: "plug.work".into(),
                version: 1,
            },
            plugin: "plug".into(),
            lane: LaneKind::Cpu,
        }],
        files: Vec::new(),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_big_build_borrows_lanes_and_survives_both_leaders() {
    let mut world = World::start(&[("home", 3), ("spare", 3)]).await;
    let build = flat("big", 80);
    let home = agents(&world.cells[0], "home", 1, 600, &build);
    world.agents("home", 1).await;
    let client = Arc::new(world.root.client());
    submit(&client, &build).await;
    // Accepted where the only agent was; now the other cell gets some.
    let spare = agents(&world.cells[1], "spare", 4, 600, &flat("none", 0));
    let follower = {
        let (client, build) = (client.clone(), build.clone());
        tokio::spawn(async move { follow(&client, &build, |_| {}).await })
    };
    let until = Instant::now() + PATIENCE;
    while all_runs(&spare) < 4 {
        assert!(Instant::now() < until, "nothing was borrowed");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    // The lending cell's leader dies, then the borrowing cell's.
    let lender = world.cells[1].leader().await;
    world.cells[1].stop(lender).await;
    let until = Instant::now() + PATIENCE;
    while status(&client, build.build)
        .await
        .jobs
        .iter()
        .filter(|j| matches!(j, JobState::Done { .. }))
        .count()
        < 20
    {
        assert!(
            Instant::now() < until,
            "no progress without the lender's leader"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let borrower = world.cells[0].leader().await;
    world.cells[0].stop(borrower).await;
    let outcomes = follower.await.unwrap();
    assert_eq!(outcomes.len(), 80);
    assert!(outcomes.values().all(Outcome::is_success), "{outcomes:?}");
    assert!(succeeded(&status(&client, build.build).await));
    let (here, there) = (all_runs(&home), all_runs(&spare));
    assert!(there >= 20, "{here} at home and {there} elsewhere");
    // Jobs that were under way went on, so hardly any ran twice.
    assert!(here + there <= 90, "{here} at home and {there} elsewhere");
    let machines = status(&client, build.build).await.machines;
    assert!(
        machines.iter().any(|m| m.starts_with("spare/spare-")),
        "{machines:?}"
    );
    world.end().await;
}

/// Follow `build` on `client` to its end.
async fn all_events(client: &Cluster, build: BuildId) -> Vec<nebula_proto::Event> {
    let until = Instant::now() + PATIENCE;
    let mut all: Vec<nebula_proto::Event> = Vec::new();
    loop {
        assert!(Instant::now() < until, "{} events", all.len());
        let after = all.last().map_or(0, |e| e.seq);
        let request = Request::Events { build, after };
        match client.call(&request, PATIENCE).await.unwrap() {
            Response::Events { events, finished } => {
                all.extend(events);
                if finished {
                    return all;
                }
            }
            other => panic!(
                "{other:?} for {build} after {} events: {:?}",
                all.len(),
                all.last()
            ),
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn borrowed_jobs_are_followed_as_they_run() {
    let world = World::start(&[("home", 1), ("spare", 1)]).await;
    let build = flat("watched", 12);
    // Slow enough that the jobs elsewhere are seen well before they end.
    let _home = agents(&world.cells[0], "home", 1, 3_000, &build);
    world.agents("home", 1).await;
    let client = world.root.client();
    submit(&client, &build).await;
    let _spare = agents(&world.cells[1], "spare", 4, 3_000, &flat("none", 0));

    // The loan is listed where it runs, and can be watched there.
    let spare = world.cells[1].client();
    let until = Instant::now() + PATIENCE;
    let loan = loop {
        let seen = cluster_status(&spare).await;
        if let Some(loan) = seen.builds.iter().find(|b| b.label.ends_with("(lent)")) {
            break loan.build;
        }
        assert!(Instant::now() < until, "nothing was borrowed");
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    let listed = status(&spare, loan).await;
    assert_eq!(listed.titles.len(), listed.jobs.len());
    assert!(listed.titles[0].starts_with("job "), "{:?}", listed.titles);
    let cancel = spare.call(&Request::Cancel(loan), PATIENCE).await.unwrap();
    assert!(matches!(cancel, Response::Error(_)), "{cancel:?}");
    let (lent, own) = tokio::join!(all_events(&spare, loan), all_events(&client, build.build));
    assert!(lent.iter().any(|e| matches!(e.kind, EventKind::Log(_))));

    // Each job elsewhere was told to start, and what it said, well before it
    // was told to have ended.
    let machines = status(&client, build.build).await.machines;
    let mut there = 0;
    for job in 0..12 {
        let of: Vec<_> = own.iter().filter(|e| e.job.0 == job).collect();
        let starts: Vec<_> = of
            .iter()
            .filter_map(|e| match e.kind {
                EventKind::Started { machine, .. } => Some((machine, e.at_ns)),
                _ => None,
            })
            .collect();
        assert_eq!(starts.len(), 1, "{of:?}");
        let lines = of
            .iter()
            .filter(|e| matches!(e.kind, EventKind::Log(_)))
            .count();
        assert_eq!(lines, 1, "{of:?}");
        if machines[starts[0].0 .0 as usize].starts_with("spare/") {
            there += 1;
            let line = of.iter().find(|e| matches!(e.kind, EventKind::Log(_)));
            let end = of.iter().find(|e| matches!(e.kind, EventKind::Finished(_)));
            let early = end.unwrap().at_ns - line.unwrap().at_ns;
            assert!(early > 1_000_000_000, "told {early} ns before its end");
        }
    }
    assert!(there > 0, "no job ran elsewhere");
    // The titles outlast the build.
    let titles = status(&client, build.build).await.titles;
    let named: Vec<&str> = build.graph.jobs().iter().map(|j| &j.title[..]).collect();
    assert_eq!(titles, named);
    world.end().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dead_cell_takes_only_its_own_builds_and_they_can_be_sent_again() {
    let mut world = World::start(&[("east", 1), ("west", 3)]).await;
    let doomed = submission("doomed", "work", 6);
    // Only the west has agents, so it gets the first build.
    let west = agents(&world.cells[1], "west", 2, 60_000, &doomed);
    world.agents("west", 2).await;
    let client = world.root.client();
    submit(&client, &doomed).await;
    let fine = submission("fine", "work", 30);
    let east = agents(&world.cells[0], "east", 2, 300, &fine);
    world.agents("east", 2).await;
    submit(&client, &fine).await;
    assert_eq!(runs(&west, fine.build), 0, "the idle cell takes the second");

    // A cell keeps its builds when its leader dies.
    let leader = world.cells[1].leader().await;
    world.cells[1].stop(leader).await;
    world.cells[1].leader().await;
    assert!(!status(&client, doomed.build).await.finished());
    world.cells[1].restart(leader).await;

    // Then all of it dies.
    for id in [1, 2, 3] {
        world.cells[1].stop(id).await;
    }
    drop(west);
    world
        .until("the west was not declared down", |status| {
            !cell(status, "west").alive
        })
        .await;
    let answer = client
        .call(&Request::Status(doomed.build), PATIENCE)
        .await
        .unwrap();
    assert!(
        matches!(&answer, Response::Error(why) if why.starts_with(UNAVAILABLE)),
        "{answer:?}"
    );
    // The other cell goes on as if nothing had happened.
    let outcomes = follow(&client, &fine, |_| {}).await;
    assert_eq!(outcomes.len(), 30);
    assert!(outcomes.values().all(Outcome::is_success), "{outcomes:?}");

    // The same build again goes to a cell that is up. Its inputs went with the
    // west, so agents that have them join, as a client would upload them again.
    let again = agents(&world.cells[0], "again", 2, 100, &doomed);
    world.agents("east", 4).await;
    submit(&client, &doomed).await;
    let outcomes = follow(&client, &doomed, |_| {}).await;
    assert_eq!(outcomes.len(), 6);
    assert!(outcomes.values().all(Outcome::is_success), "{outcomes:?}");
    assert_eq!(runs(&east, doomed.build) + runs(&again, doomed.build), 6);

    // The west comes back and learns that the build is no longer its own.
    for id in [1, 2, 3] {
        world.cells[1].restart(id).await;
    }
    world
        .until("the west did not come back", |status| {
            cell(status, "west").alive
        })
        .await;
    let until = Instant::now() + PATIENCE;
    let east_addr = world.cells[0].addrs()[0].clone();
    loop {
        let leader = world.cells[1].leader().await;
        let answer = world.cells[1]
            .ask(leader, &Request::Status(doomed.build))
            .await;
        if answer == Response::NotLeader(Some(east_addr.clone())) {
            break;
        }
        assert!(Instant::now() < until, "{answer:?}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    world.end().await;
}
