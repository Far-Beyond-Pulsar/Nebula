//! What is done to the cluster. Every scenario starts with a healthy cluster
//! that holds the signed plugin "core" and requires signatures.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use nebula_client::proto::wire::Verdict;
use nebula_client::proto::{BuilderRef, Outcome, Settings};
use nebula_net::{sign, Key};

use crate::cluster::{ensure, Build, Cluster, Job, STUCK};
use crate::{cache, cells, rustc, Result};

pub const NAMES: [(&str, &str); 18] = [
    ("baseline", "builds run on several agents and their GPUs"),
    (
        "kill-leader",
        "the leader is killed partway through a build",
    ),
    (
        "kill-follower",
        "a follower is killed partway through a build",
    ),
    (
        "kill-agents",
        "the agents running a build are killed, twice",
    ),
    (
        "kill-together",
        "the leader and two agents are killed at once",
    ),
    (
        "partition-leader",
        "the leader is cut off the network and comes back",
    ),
    (
        "partition-agent",
        "a working agent is cut off the network and comes back",
    ),
    (
        "quorum-loss",
        "two of three coordinators die, then come back",
    ),
    (
        "restart-coordinators",
        "every coordinator restarts and the state is kept",
    ),
    (
        "follow-failover",
        "a follower sees every outcome once across two changes of leader",
    ),
    (
        "unsigned-plugin",
        "bad plugins are refused, signed builds still run beside them",
    ),
    (
        "signing-off",
        "with signatures not required an unsigned plugin runs",
    ),
    (
        "plugin-update",
        "a build keeps its plugin set while the plugin is updated",
    ),
    (
        "cancel-and-fail",
        "failed and cancelled builds end, also across a change of leader",
    ),
    (
        "random-killer",
        "many builds at once while machines die and are cut off",
    ),
    (
        "rustc",
        "a Rust project compiles through the cluster while agents die",
    ),
    (
        "cache",
        "the shared cache answers after one of its primaries dies",
    ),
    (
        "cells",
        "a large cluster places, borrows and outlives a whole cell",
    ),
];

pub async fn run(name: &str, c: &Cluster) -> Result<()> {
    match name {
        "baseline" => baseline(c).await,
        "kill-leader" => kill_coordinator(c, true).await,
        "kill-follower" => kill_coordinator(c, false).await,
        "kill-agents" => kill_agents(c).await,
        "kill-together" => kill_together(c).await,
        "partition-leader" => partition_leader(c).await,
        "partition-agent" => partition_agent(c).await,
        "quorum-loss" => quorum_loss(c).await,
        "restart-coordinators" => restart_coordinators(c).await,
        "follow-failover" => follow_failover(c).await,
        "unsigned-plugin" => unsigned_plugin(c).await,
        "signing-off" => signing_off(c).await,
        "plugin-update" => plugin_update(c).await,
        "cancel-and-fail" => cancel_and_fail(c).await,
        "random-killer" => random_killer(c).await,
        "rustc" => rustc::run(c).await,
        "cache" => cache::run(c).await,
        "cells" => cells::run(c, &std::env::var("NEBULA_TEST_CELLS_ROOT")?).await,
        _ => Err(format!("there is no scenario {name}").into()),
    }
}

async fn baseline(c: &Cluster) -> Result<()> {
    let builds = [
        Build::standard("base a", 800),
        Build::standard("base b", 800),
    ];
    for build in &builds {
        c.submit(build).await?;
    }
    let mut logs = Vec::new();
    for build in &builds {
        logs.extend(c.finishes(build).await?.logs);
    }
    ensure(logs.iter().any(|l| l == "using gpu 0"), || {
        "no job said it used the graphics card".into()
    })?;
    let status = c.client.status(builds[0].id).await?;
    ensure(status.machines.len() > 1, || {
        format!("every job ran on {:?}", status.machines)
    })
}

async fn kill_coordinator(c: &Cluster, leader: bool) -> Result<()> {
    let build = Build::standard("coordinator dies", 2000);
    c.submit(&build).await?;
    c.partway(&build, 1).await?;
    let victim = if leader {
        c.leader().await?
    } else {
        c.follower().await?
    };
    c.docker.kill(&victim).await?;
    if leader {
        c.new_leader(&victim).await?;
    }
    c.finishes(&build).await?;
    // The cluster takes new work with the coordinator still dead.
    let after = Build::standard("without it", 200);
    c.submit(&after).await?;
    c.finishes(&after).await?;
    Ok(())
}

async fn kill_agents(c: &Cluster) -> Result<()> {
    let build = Build::standard("agents die", 3000);
    c.submit(&build).await?;
    let mut dead = BTreeSet::new();
    for done in [0, 2] {
        c.partway(&build, done).await?;
        // The cluster still counts an agent it has not yet missed as working.
        let start = Instant::now();
        let victim = loop {
            let mut workers = c.workers(&build).await?.into_keys();
            if let Some(agent) = workers.find(|a| !dead.contains(a)) {
                break agent;
            }
            ensure(start.elapsed() < STUCK, || {
                "no living agent runs the build".into()
            })?;
            tokio::time::sleep(Duration::from_millis(100)).await;
        };
        c.docker.kill(&victim).await?;
        dead.insert(victim);
    }
    let followed = c.follow(build.id).await?;
    ensure(followed.starts.values().any(|&n| n > 1), || {
        "no job was given out again".into()
    })?;
    for agent in &dead {
        c.docker.restore(agent).await?;
    }
    c.check(&build, &followed).await
}

async fn kill_together(c: &Cluster) -> Result<()> {
    let build = Build::standard("much dies", 3000);
    c.submit(&build).await?;
    c.partway(&build, 1).await?;
    let leader = c.leader().await?;
    let mut victims: Vec<String> = c.workers(&build).await?.into_keys().collect();
    for agent in &c.agents {
        if !victims.contains(agent) {
            victims.push(agent.clone());
        }
    }
    victims.truncate(2);
    c.docker.kill(&leader).await?;
    for agent in &victims {
        c.docker.kill(agent).await?;
    }
    c.new_leader(&leader).await?;
    let followed = c.follow(build.id).await?;
    for agent in &victims {
        c.docker.restore(agent).await?;
    }
    c.check(&build, &followed).await
}

async fn partition_leader(c: &Cluster) -> Result<()> {
    let build = Build::standard("leader cut off", 3000);
    c.submit(&build).await?;
    c.partway(&build, 1).await?;
    let old = c.leader().await?;
    let term = c.status().await?.term;
    c.docker.disconnect(&old).await?;
    let cut = Instant::now();
    c.new_leader(&old).await?;
    // An election takes a few seconds; nothing may go on asking the old leader
    // for much longer than that.
    ensure(cut.elapsed() < Duration::from_secs(12), || {
        format!(
            "the new leader was only reached after {:.1?}",
            cut.elapsed()
        )
    })?;
    c.finishes(&build).await?;
    println!("      the build ended {:.1?} after the cut", cut.elapsed());
    let during = Build::standard("while cut off", 300);
    c.submit(&during).await?;
    c.finishes(&during).await?;
    c.docker.restore(&old).await?;
    // The old leader joins as a follower and takes no leadership back by
    // force: the cluster keeps working.
    c.healthy().await?;
    ensure(c.status().await?.term > term, || {
        "the term did not move".into()
    })?;
    let after = Build::standard("after healing", 300);
    c.submit(&after).await?;
    c.finishes(&after).await?;
    Ok(())
}

async fn partition_agent(c: &Cluster) -> Result<()> {
    let build = Build::standard("agent cut off", 3000);
    c.submit(&build).await?;
    c.partway(&build, 0).await?;
    let victim = c
        .workers(&build)
        .await?
        .into_keys()
        .next()
        .ok_or("no agent runs the build")?;
    c.docker.disconnect(&victim).await?;
    let cut = Instant::now();
    let followed = c.follow(build.id).await?;
    println!("      the build ended {:.1?} after the cut", cut.elapsed());
    ensure(followed.starts.values().any(|&n| n > 1), || {
        "no job was given out again".into()
    })?;
    c.docker.restore(&victim).await?;
    // It comes back holding old jobs and results, which change nothing.
    c.healthy().await?;
    c.check(&build, &followed).await
}

async fn quorum_loss(c: &Cluster) -> Result<()> {
    let build = Build::standard("no quorum", 2500);
    c.submit(&build).await?;
    c.partway(&build, 1).await?;
    let first = c.leader().await?;
    let second = c.follower().await?;
    let hasty = c.client(Duration::from_secs(3)).await?;
    c.docker.kill(&first).await?;
    c.docker.kill(&second).await?;
    // Longer than a lone leader may believe it still leads.
    tokio::time::sleep(Duration::from_secs(6)).await;
    ensure(c.client(Duration::from_secs(3)).await.is_err(), || {
        "the cluster answered without a quorum".into()
    })?;
    ensure(hasty.cancel(build.id).await.is_err(), || {
        "a change was accepted without a quorum".into()
    })?;
    tokio::time::sleep(Duration::from_secs(3)).await;
    c.docker.restore(&second).await?;
    c.docker.restore(&first).await?;
    c.finishes(&build).await?;
    let after = Build::standard("quorum again", 300);
    c.submit(&after).await?;
    c.finishes(&after).await?;
    Ok(())
}

async fn restart_coordinators(c: &Cluster) -> Result<()> {
    let done = Build::standard("done before", 300);
    c.submit(&done).await?;
    c.finishes(&done).await?;
    let extra = c.plugin("extra", "7", &[("test.burn", 1)]).await?;
    c.put_signed(extra).await?;
    c.healthy().await?;
    let running = Build::standard("running across", 2500);
    c.submit(&running).await?;
    c.partway(&running, 1).await?;
    let plugins = c.client.plugins().await?;
    let states = c.client.status(done.id).await?.jobs;
    for coordinator in &c.coordinators {
        c.docker.kill(coordinator).await?;
    }
    for coordinator in &c.coordinators {
        c.docker.restore(coordinator).await?;
    }
    ensure(c.client.plugins().await? == plugins, || {
        "the plugin set or settings changed across the restart".into()
    })?;
    ensure(c.client.status(done.id).await?.jobs == states, || {
        "a finished build changed across the restart".into()
    })?;
    // Events are kept in memory only; the outcomes must be told again.
    let followed = c.follow(done.id).await?;
    c.check(&done, &followed).await?;
    c.finishes(&running).await?;
    Ok(())
}

async fn follow_failover(c: &Cluster) -> Result<()> {
    let jobs = (0..48).map(|i| Job::sleep("test.sleep", 400 + i * 7));
    let build = Build::new("followed", jobs.collect());
    c.submit(&build).await?;
    let disturb = async {
        for done in [6, 24] {
            c.partway(&build, done).await?;
            let leader = c.leader().await?;
            c.docker.kill(&leader).await?;
            c.new_leader(&leader).await?;
            c.docker.restore(&leader).await?;
        }
        Result::Ok(())
    };
    let (followed, disturbed) = tokio::join!(c.follow(build.id), disturb);
    disturbed?;
    c.check(&build, &followed?).await
}

/// Wait until every agent says it refuses the plugin of this id and version,
/// and no other.
async fn refused(c: &Cluster, id: &str, version: &str) -> Result<()> {
    let start = Instant::now();
    let why = format!("{id} {version}: {id}.json is not signed by this agent's key");
    loop {
        let refusals = c.refusals().await?;
        if refusals.len() == c.agents.len()
            && refusals.values().all(|r| r == std::slice::from_ref(&why))
        {
            println!("      every agent: {why}");
            return Ok(());
        }
        ensure(start.elapsed() < STUCK, || {
            format!("the agents did not all refuse the plugin: {refusals:?}")
        })?;
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// A job of the builder that only the plugin "bad" offers.
fn bad_job(version: u32) -> Job {
    let mut job = Job::sleep("test.burn", 100);
    job.version = version;
    job
}

async fn unsigned_plugin(c: &Cluster) -> Result<()> {
    let good = c.client.plugins().await?;
    let signed = Build::standard("signed", 2500);
    c.submit(&signed).await?;
    c.partway(&signed, 0).await?;

    // A file with no signature at all is not even taken into a set.
    let unsigned = c.plugin("bad", "1", &[("test.burn", 5)]).await?;
    let answer = c.put(unsigned).await;
    ensure(
        matches!(&answer, Err(e) if e.to_string().contains("not signed")),
        || format!("an unsigned plugin was answered with {answer:?}"),
    )?;

    let stranger = sign::Private::new(&Key::generate());
    let mut strangers = c.plugin("bad", "2", &[("test.burn", 6)]).await?;
    stranger.sign(&mut strangers);
    let mut altered_file = c.plugin("bad", "3", &[("test.burn", 7)]).await?;
    c.signing.sign(&mut altered_file);
    altered_file.files[0].blob = c.client.upload(b"something else".to_vec()).await?;
    let mut altered_claim = c.plugin("bad", "4", &[("test.burn", 8)]).await?;
    c.signing.sign(&mut altered_claim);
    altered_claim.builders[0].builder.version = 9;
    let cases = [
        ("signed with another key", strangers),
        ("with its file changed after signing", altered_file),
        ("with its builders changed after signing", altered_claim),
    ];

    for (how, entry) in cases {
        println!("      a plugin {how}");
        let version = entry.builders[0].builder.version;
        let named = entry.version.clone();
        c.put(entry).await?;
        // Sent before the agents can all have said they refuse it, this is
        // either refused at once or accepted and then failed.
        let early = Build::new(how, vec![bad_job(version)]);
        match c.submit_once(&early).await {
            Ok(_) => {
                let followed = c.follow(early.id).await?;
                let ends = followed.ends.get(&0);
                ensure(
                    matches!(ends.map(Vec::as_slice), Some([Outcome::Failed(why)]) if why.contains("refused plugin bad")),
                    || format!("the build of a plugin {how} ended with {ends:?}"),
                )?;
                println!("      accepted, then failed: {ends:?}");
            }
            Err(error) => ensure(error.to_string().contains("plugin bad"), || {
                format!("the build of a plugin {how} was refused with {error}")
            })?,
        }
        refused(c, "bad", &named).await?;
        // What is signed goes on, also under the set that holds the bad one.
        let beside = Build::standard("beside the bad one", 200);
        let set = c.submit(&beside).await?;
        ensure(set > good.number, || {
            "the new build is not under the new set".into()
        })?;
        c.finishes(&beside).await?;
        let builder = BuilderRef {
            id: "test.burn".into(),
            version,
        };
        let answer = c.client.check_build(vec![builder], Vec::new()).await?;
        ensure(
            matches!(&answer.verdict, Verdict::WillNot(why) if why.iter().any(|w| w.contains("plugin bad"))),
            || format!("the check of a plugin {how} says {:?}", answer.verdict),
        )?;
        let late = c
            .submit_once(&Build::new(how, vec![bad_job(version)]))
            .await;
        ensure(
            matches!(&late, Err(e) if e.to_string().contains("plugin bad")),
            || format!("the build of a plugin {how} was answered with {late:?}"),
        )?;
    }
    // The build accepted before runs to its end under the set it had.
    c.finishes(&signed).await?;
    ensure(c.client.status(signed.id).await?.set == good.number, || {
        "the signed build changed its plugin set".into()
    })?;
    c.client.remove_plugin("bad", None).await?;
    c.healthy().await
}

async fn signing_off(c: &Cluster) -> Result<()> {
    let entry = c.plugin("loose", "1", &[("test.burn", 5)]).await?;
    let answer = c.put(entry.clone()).await;
    ensure(
        matches!(&answer, Err(e) if e.to_string().contains("not signed")),
        || format!("an unsigned plugin was answered with {answer:?}"),
    )?;
    c.client
        .set_settings(Settings {
            require_signed_plugins: false,
        })
        .await?;
    c.put(entry).await?;
    c.healthy().await?;
    let mut jobs = vec![bad_job(5)];
    jobs.push(Job::new("test.echo", "after the unsigned one ", &[0]));
    let build = Build::new("unsigned accepted", jobs);
    c.submit(&build).await?;
    c.finishes(&build).await?;
    Ok(())
}

async fn plugin_update(c: &Cluster) -> Result<()> {
    let v1 = c.plugin("updated", "1", &[("test.burn", 1)]).await?;
    c.put_signed(v1).await?;
    c.healthy().await?;
    // A chain, so that jobs are still being given out long after the update.
    let mut jobs: Vec<Job> = (0..6).map(|_| Job::sleep("test.burn", 1500)).collect();
    for i in 1..jobs.len() {
        jobs[i].needs = vec![i - 1];
    }
    let old = Build::new("old version", jobs.clone());
    let old_set = c.submit(&old).await?;
    c.partway(&old, 1).await?;

    let v2 = c.plugin("updated", "2", &[("test.burn", 2)]).await?;
    let new_set = c.put_signed(v2).await?;
    ensure(new_set > old_set, || {
        "the update made no new plugin set".into()
    })?;
    // An agent that restarts now must fetch the old set again as well.
    let victims: Vec<String> = c.agents.iter().take(3).cloned().collect();
    for agent in &victims {
        c.docker.kill(agent).await?;
    }
    for agent in &victims {
        c.docker.restore(agent).await?;
    }
    let old_builder = BuilderRef {
        id: "test.burn".into(),
        version: 1,
    };
    let answer = c.client.check_build(vec![old_builder], Vec::new()).await?;
    ensure(matches!(answer.verdict, Verdict::WillNot(_)), || {
        "a new build could still use the old version".into()
    })?;
    let mut job = Job::sleep("test.burn", 300);
    job.version = 2;
    let new = Build::new("new version", vec![job]);
    ensure(c.submit(&new).await? == new_set, || {
        "the new build is not under the new set".into()
    })?;
    c.finishes(&new).await?;
    c.finishes(&old).await?;
    ensure(c.client.status(old.id).await?.set == old_set, || {
        "the old build changed its plugin set".into()
    })
}

async fn cancel_and_fail(c: &Cluster) -> Result<()> {
    let failing = Build::new(
        "fails",
        vec![
            Job::sleep("test.sleep", 1500),
            Job::new("test.fail", "this job fails on purpose", &[0]),
            Job::new("test.echo", "never runs ", &[1]),
            Job::sleep("test.sleep", 2500),
        ],
    );
    let cancelled = Build::standard("cancelled", 8000);
    c.submit(&failing).await?;
    c.submit(&cancelled).await?;
    c.partway(&cancelled, 0).await?;
    let leader = c.leader().await?;
    c.docker.kill(&leader).await?;
    c.new_leader(&leader).await?;
    c.client.cancel(cancelled.id).await?;
    // As it is the moment the cancel is accepted.
    let then = c.client.status(cancelled.id).await?.jobs;
    c.check_cancelled(&cancelled, &then).await?;
    c.finishes(&failing).await?;
    // Nothing keeps running for it.
    c.docker.restore(&leader).await?;
    let start = Instant::now();
    c.healthy().await?;
    println!("      the lanes were free after {:.1?}", start.elapsed());
    Ok(())
}

/// A small generator, the same for the same seed (splitmix64).
struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (x ^ (x >> 31)) % n
    }
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn random_build(random: &mut Random, n: u64) -> Build {
    let name = format!("random {n}");
    let mut jobs: Vec<Job> = Vec::new();
    for i in 0..3 + random.below(6) as usize {
        let mut needs: BTreeSet<usize> = BTreeSet::new();
        for _ in 0..random.below(3) {
            if i > 0 {
                needs.insert(random.below(i as u64) as usize);
            }
        }
        let needs: Vec<usize> = needs.into_iter().collect();
        let mut job = match random.below(20) {
            0 => Job::new("test.fail", format!("{name} job {i} fails"), &[]),
            1..=3 => Job::sleep("test.gpu", 100 + random.below(700)),
            4..=11 => Job::sleep("test.sleep", 100 + random.below(3000)),
            _ => Job::new("test.echo", format!("{name} job {i} "), &[]),
        };
        job.needs = needs;
        jobs.push(job);
    }
    Build::new(&name, jobs)
}

/// The kinds of fault the killer deals in.
#[derive(Clone, Copy, Debug)]
enum Fault {
    Leader,
    Follower,
    Agent,
    TwoAgents,
    CoordinatorAndAgent,
}

/// Kill or cut off machines until told to stop, never so many coordinators
/// that the cluster loses its quorum. Each round has every kind of fault once,
/// in an order the seed decides.
async fn killer(c: &Cluster, mut random: Random, stop: &tokio::sync::Notify) -> Result<u32> {
    use Fault::{Agent, CoordinatorAndAgent, Follower, Leader, TwoAgents};
    let mut faults = 0;
    let mut round = Vec::new();
    let stopped = stop.notified();
    tokio::pin!(stopped);
    loop {
        if round.is_empty() {
            round = vec![
                (Leader, false),
                (Leader, true),
                (Follower, false),
                (Agent, false),
                (Agent, true),
                (TwoAgents, false),
                (CoordinatorAndAgent, false),
            ];
        }
        let (fault, cut) = round.swap_remove(random.below(round.len() as u64) as usize);
        let coordinators = c.coordinators.len() as u64;
        let agents = c.agents.len() as u64;
        let coordinator = c.coordinators[random.below(coordinators) as usize].clone();
        let first = random.below(agents);
        let second = (first + 1 + random.below(agents - 1)) % agents;
        let first = c.agents[first as usize].clone();
        let second = c.agents[second as usize].clone();
        let leader = c.leader().await.unwrap_or_else(|_| coordinator.clone());
        let follower = c
            .coordinators
            .iter()
            .find(|c| **c != leader)
            .cloned()
            .unwrap_or(coordinator.clone());
        let victims = match fault {
            Leader => vec![leader],
            Follower => vec![follower],
            Agent => vec![first],
            TwoAgents => vec![first, second],
            CoordinatorAndAgent => vec![coordinator, first],
        };
        for victim in &victims {
            if cut {
                c.docker.disconnect(victim).await?;
            } else {
                c.docker.kill(victim).await?;
            }
        }
        faults += victims.len() as u32;
        tokio::time::sleep(Duration::from_millis(1000 + random.below(6000))).await;
        for victim in &victims {
            c.docker.restore(victim).await?;
        }
        let rest = Duration::from_millis(500 + random.below(2000));
        tokio::select! {
            () = &mut stopped => return Ok(faults),
            () = tokio::time::sleep(rest) => {}
        }
    }
}

async fn random_killer(c: &Cluster) -> Result<()> {
    let seed = number("NEBULA_TEST_SEED", 1);
    let count = number("NEBULA_TEST_BUILDS", 40);
    println!("      seed {seed}, {count} builds");
    let mut random = Random(seed);
    let builds: Vec<Build> = (0..count).map(|n| random_build(&mut random, n)).collect();
    let pauses: Vec<u64> = (0..count).map(|_| random.below(3000)).collect();
    let stop = tokio::sync::Notify::new();
    let work = async {
        for (build, pause) in builds.iter().zip(pauses) {
            c.submit(build).await?;
            tokio::time::sleep(Duration::from_millis(pause)).await;
        }
        let mut again = 0;
        for build in &builds {
            let followed = c.follow(build.id).await?;
            again += followed.starts.values().filter(|&&n| n > 1).count();
        }
        println!("      {again} jobs seen to start more than once");
        Result::Ok(())
    };
    let work = async {
        let result = work.await;
        stop.notify_one();
        result
    };
    let (work, faults) = tokio::join!(work, killer(c, Random(seed ^ 0x5eed), &stop));
    work?;
    let faults = faults?;
    println!("      {faults} machines killed or cut off");
    ensure(faults >= 7, || "the killer hardly did anything".into())?;
    c.healthy().await?;
    let mut wrong = Vec::new();
    for build in &builds {
        let followed = c.follow(build.id).await?;
        if let Err(error) = c.check(build, &followed).await {
            wrong.push(error.to_string());
        }
    }
    println!(
        "      {} of {count} builds ended correctly",
        count as usize - wrong.len()
    );
    ensure(wrong.is_empty(), || wrong.join("; "))
}
