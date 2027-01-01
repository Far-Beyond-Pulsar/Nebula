//! The large cluster of `compose.cells.yaml`: a root of three coordinators, a
//! cell "east" of three and a cell "west" of one, with two agents each.

use std::time::{Duration, Instant};

use nebula_client::proto::wire::{CellStatus, UNAVAILABLE};
use nebula_client::Client;

use crate::cluster::{ensure, service, Build, Cluster, Job, STUCK};
use crate::Result;

const EAST: [&str; 3] = ["east-1", "east-2", "east-3"];
const AGENTS: [(&str, [&str; 2]); 2] = [
    ("east", ["east-agent-1", "east-agent-2"]),
    ("west", ["west-agent-1", "west-agent-2"]),
];

/// The large cluster, reached through its root.
async fn open(base: &Cluster, root: &str) -> Result<Cluster> {
    let addrs: Vec<String> = root.split(',').map(str::to_owned).collect();
    let client = Client::connect_with(addrs.clone(), &base.keys, Duration::from_secs(60)).await?;
    Ok(Cluster {
        docker: crate::docker::Docker::open().await?,
        coordinators: addrs.iter().map(|a| service(a)).collect(),
        agents: AGENTS
            .iter()
            .flat_map(|(_, agents)| agents)
            .map(|a| a.to_string())
            .collect(),
        client,
        addrs,
        keys: base.keys.clone(),
        signing: crate::signing()?,
    })
}

/// Wait until the root lists the cells as `holds` says.
async fn until(c: &Cluster, what: &str, holds: impl Fn(&[CellStatus]) -> bool) -> Result<()> {
    let start = Instant::now();
    loop {
        let cells = c.status().await.map(|s| s.cells);
        if cells.as_ref().is_ok_and(|cells| holds(cells)) {
            return Ok(());
        }
        ensure(start.elapsed() < STUCK, || format!("{what}: {cells:?}"))?;
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

fn whole(cells: &[CellStatus]) -> bool {
    cells.len() == 2 && cells.iter().all(|c| c.alive && c.agents == 2)
}

/// The cells whose agents ran jobs of `build`: a lent job is named with its
/// cell first.
async fn ran_on(c: &Cluster, build: &Build) -> Result<(bool, bool)> {
    let machines = c.client.status(build.id).await?.machines;
    let on = |cell: &str| machines.iter().any(|m| m.contains(cell));
    Ok((on("east"), on("west")))
}

fn small(name: &str, ms: u64) -> Build {
    let jobs = (0..3).map(|_| Job::sleep("test.sleep", ms)).collect();
    Build::new(name, jobs)
}

pub async fn run(base: &Cluster, root: &str) -> Result<()> {
    let c = &open(base, root).await?;
    for service in c
        .coordinators
        .iter()
        .map(String::as_str)
        .chain(EAST)
        .chain(["west-1"])
        .chain(c.agents.iter().map(String::as_str))
    {
        c.docker.restore(service).await?;
    }
    until(c, "the cells did not join", whole).await?;
    c.reset_plugins().await?;

    println!("      builds spread over the cells");
    let builds: Vec<Build> = (0..6)
        .map(|i| small(&format!("spread {i}"), 1500))
        .collect();
    for build in &builds {
        c.submit(build).await?;
    }
    let (mut east, mut west) = (false, false);
    for build in &builds {
        c.finishes(build).await?;
        let (e, w) = ran_on(c, build).await?;
        (east, west) = (east || e, west || w);
    }
    ensure(east && west, || "one cell ran every build".into())?;

    println!("      a build too big for its cell borrows lanes");
    let jobs = (0..60).map(|_| Job::sleep("test.sleep", 800)).collect();
    let big = Build::new("big", jobs);
    c.submit(&big).await?;
    c.partway(&big, 4).await?;
    let leader = {
        let cells = c.status().await?.cells;
        let east = cells.iter().find(|s| s.name == "east");
        service(&east.ok_or("no cell east")?.leader)
    };
    c.docker.kill(&leader).await?;
    c.finishes(&big).await?;
    ensure(ran_on(c, &big).await? == (true, true), || {
        "the big build did not run on both cells".into()
    })?;
    c.docker.restore(&leader).await?;
    until(c, "the cells are not whole again", whole).await?;

    println!("      a whole cell dies");
    // Two builds at once go one to each cell.
    // The loads the root places by are a moment old, so each build is sent
    // once it shows what came before.
    let idle = |cells: &[CellStatus]| cells.iter().all(|c| c.running == 0 && c.waiting == 0);
    until(c, "the cells are not idle", idle).await?;
    let first = small("one cell", 15_000);
    let second = small("the other", 15_000);
    c.submit(&first).await?;
    until(c, "no cell shows the first build", |cells| {
        cells.iter().any(|c| c.running > 0)
    })
    .await?;
    c.submit(&second).await?;
    let start = Instant::now();
    let (doomed, fine) = loop {
        let places = (ran_on(c, &first).await?, ran_on(c, &second).await?);
        match places {
            ((false, true), (true, false)) => break (&first, &second),
            ((true, false), (false, true)) => break (&second, &first),
            _ => ensure(start.elapsed() < STUCK, || {
                format!("the two builds did not go one to each cell: {places:?}")
            })?,
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    let west = AGENTS[1].1;
    for service in ["west-1"].iter().chain(&west) {
        c.docker.kill(service).await?;
    }
    until(c, "the west was not declared down", |cells| {
        cells.iter().any(|s| s.name == "west" && !s.alive)
    })
    .await?;
    match c.client.status(doomed.id).await {
        Err(error) if error.to_string().contains(UNAVAILABLE) => {}
        other => return Err(format!("its build was reported as {other:?}").into()),
    }
    c.finishes(fine).await?;
    println!("      its build is sent again");
    c.submit(doomed).await?;
    c.finishes(doomed).await?;
    ensure(ran_on(c, doomed).await? == (true, false), || {
        "the build did not move to the other cell".into()
    })?;
    for service in ["west-1"].iter().chain(&west) {
        c.docker.restore(service).await?;
    }
    until(c, "the west did not come back", whole).await?;
    let after = small("after", 500);
    c.submit(&after).await?;
    c.finishes(&after).await?;
    Ok(())
}
