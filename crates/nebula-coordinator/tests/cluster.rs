//! Three real coordinators on localhost, with agents and clients that speak
//! the protocol and do no real work.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use nebula_coordinator::Place;
use nebula_proto::wire::{JobState, PluginChange, Request, Response};
use nebula_proto::{BuildId, BuilderInfo, BuilderRef, JobId, LaneKind, Outcome, PluginEntry};

/// A small cluster: one cell and no root.
async fn cluster(snapshot_every: u64) -> Group {
    Group::start(keys(), 3, Place::Alone, "test", snapshot_every).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_build_finishes_after_its_leader_is_killed() {
    let mut group = cluster(1_024).await;
    let build = submission("failover", "work", 24);
    let agents = [
        agent(&group, "a", 2, 300, &build.inputs),
        agent(&group, "b", 2, 300, &build.inputs),
    ];
    let leader = group.leader().await;
    let client = Arc::new(group.client());
    submit(&client, &build).await;
    let (some, mut told) = tokio::sync::mpsc::unbounded_channel();
    let follower = {
        let (client, build) = (client.clone(), build.clone());
        tokio::spawn(async move {
            follow(&client, &build, |n| {
                if n == 5 {
                    let _ = some.send(());
                }
            })
            .await
        })
    };
    told.recv().await.unwrap();
    group.stop(leader).await;
    let outcomes = follower.await.unwrap();
    assert_eq!(outcomes.len(), 24);
    assert!(outcomes.values().all(Outcome::is_success), "{outcomes:?}");
    assert_ne!(group.leader().await, leader);
    // Jobs that were running went on, and were not started a second time.
    let runs: u32 = agents
        .iter()
        .map(|a| a.seen.lock().unwrap().runs.values().sum::<u32>())
        .sum();
    assert!(runs <= 26, "{runs} runs of 24 jobs");
    // The same build again is the same build.
    submit(&client, &build).await;
    let response = client
        .call(&Request::Status(build.build), PATIENCE)
        .await
        .unwrap();
    let Response::Status(status) = response else {
        panic!("{response:?}")
    };
    assert!(status.finished());
    group.end().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn followers_redirect_and_without_quorum_nothing_is_taken() {
    let mut group = cluster(1_024).await;
    let leader = group.leader().await;
    let follower = *group.peers.keys().find(|&&id| id != leader).unwrap();
    // The follower learns who leads with the first heartbeat.
    let until = Instant::now() + PATIENCE;
    loop {
        match group.ask(follower, &Request::Cluster).await {
            Response::NotLeader(Some(addr)) => {
                assert_eq!(addr, group.peers[&leader]);
                break;
            }
            Response::NotLeader(None) if Instant::now() < until => {}
            other => panic!("{other:?}"),
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    #[expect(
        clippy::needless_collect,
        reason = "stopping a node removes it from the map"
    )]
    for id in group.peers.keys().copied().collect::<Vec<_>>() {
        if id != leader {
            group.stop(id).await;
        }
    }
    let until = Instant::now() + PATIENCE;
    while group.nodes[&leader].is_leader() {
        assert!(Instant::now() < until);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let build = submission("nobody", "work", 1);
    assert_eq!(
        group.ask(leader, &Request::Submit(build)).await,
        Response::NotLeader(None)
    );
    group.end().await;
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn removing_an_unsafe_plugin_cancels_and_fails_its_builds() {
    let group = cluster(1_024).await;
    let build = submission("unsafe", "plug.work", 6);
    let worker = agent(&group, "a", 2, 60_000, &build.inputs);
    let (client, admin) = (group.client(), group.admin());
    let put = Request::ChangePlugins(PluginChange::Put(plugin()));
    assert_eq!(
        admin.call(&put, PATIENCE).await.unwrap(),
        Response::Changed { set: 1 }
    );
    submit(&client, &build).await;
    let until = Instant::now() + PATIENCE;
    while worker.seen.lock().unwrap().running.is_empty() {
        assert!(Instant::now() < until);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let remove = Request::ChangePlugins(PluginChange::Remove {
        id: "plug".into(),
        r#unsafe: Some("it eats disks".into()),
    });
    assert_eq!(
        admin.call(&remove, PATIENCE).await.unwrap(),
        Response::Changed { set: 2 }
    );
    let outcomes = follow(&client, &build, |_| {}).await;
    assert_eq!(outcomes.len(), 6);
    assert!(outcomes
        .values()
        .all(|o| matches!(o, Outcome::Failed(why) if why.contains("it eats disks"))));
    while worker.seen.lock().unwrap().cancelled.len() < 2 {
        assert!(Instant::now() < until);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let again = submission("again", "plug.work", 1);
    let refused = client
        .call(&Request::Submit(again), PATIENCE)
        .await
        .unwrap();
    assert!(
        matches!(&refused, Response::Refused(a) if !a.mismatches.is_empty()),
        "{refused:?}"
    );
    group.end().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_was_agreed_on_survives_a_restart() {
    // Snapshots every few entries, so that the log is purged and both the
    // restart and the returning follower go through a snapshot.
    let mut group = cluster(8).await;
    let first = submission("kept", "work", 3);
    let agents = [agent(&group, "a", 4, 10, &first.inputs)];
    let (client, admin) = (group.client(), group.admin());
    submit(&client, &first).await;
    assert_eq!(follow(&client, &first, |_| {}).await.len(), 3);

    // One follower misses enough entries to need the snapshot.
    let leader = group.leader().await;
    let behind = *group.peers.keys().find(|&&id| id != leader).unwrap();
    group.stop(behind).await;
    let put = Request::ChangePlugins(PluginChange::Put(plugin()));
    admin.call(&put, PATIENCE).await.unwrap();
    for _ in 0..12 {
        let mut same = first.clone();
        same.build = BuildId::new();
        submit(&client, &same).await;
        let outcomes = follow(&client, &same, |_| {}).await;
        assert!(
            outcomes.values().all(|o| *o == Outcome::Cached),
            "{outcomes:?}"
        );
    }
    assert!(group.nodes[&leader].snapshot_index().is_some());
    group.restart(behind).await;
    let until = Instant::now() + PATIENCE;
    while group.nodes[&behind].snapshot_index().is_none() {
        assert!(Instant::now() < until, "no snapshot reached the follower");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    drop(agents);
    for id in [1, 2, 3] {
        group.stop(id).await;
    }
    for id in [1, 2, 3] {
        group.restart(id).await;
    }
    let client = group.client();
    let response = client
        .call(&Request::Status(first.build), PATIENCE)
        .await
        .unwrap();
    let Response::Status(status) = response else {
        panic!("{response:?}")
    };
    assert!(status.jobs.iter().all(|j| matches!(
        j,
        JobState::Done {
            outcome: Outcome::Succeeded,
            output: Some(_)
        }
    )));
    // The outcomes are told again, though the events were only in memory.
    assert_eq!(follow(&client, &first, |_| {}).await.len(), 3);
    let response = client.call(&Request::Plugins, PATIENCE).await.unwrap();
    assert!(
        matches!(&response, Response::Plugins(set) if set.number == 1 && set.plugins.len() == 1),
        "{response:?}"
    );
    group.end().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn blobs_on_one_machine_are_ordered_copied() {
    let group = cluster(1_024).await;
    let build = submission("copies", "work", 1);
    let blob = build.inputs[0];
    let holder = agent(&group, "holder", 1, 60_000, &build.inputs);
    let others: Vec<Agent> = (0..3)
        .map(|i| agent(&group, &format!("other{i}"), 0, 0, &[]))
        .collect();
    let client = group.client();
    submit(&client, &build).await;
    let until = Instant::now() + PATIENCE;
    loop {
        let request = Request::Locate(vec![blob]);
        let response = client.call(&request, PATIENCE).await.unwrap();
        let Response::Located(located) = response else {
            panic!("{response:?}")
        };
        if located[0].holders.len() == 3 {
            assert_eq!(located[0].belongs.len(), 3);
            break;
        }
        assert!(Instant::now() < until, "{located:?}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    tokio::time::sleep(Duration::from_secs(1)).await;
    let copies: usize = others
        .iter()
        .map(|a| a.seen.lock().unwrap().copies.len())
        .sum();
    assert_eq!(copies, 2);
    assert!(holder.seen.lock().unwrap().copies.is_empty());
    let response = client.call(&Request::Cluster, PATIENCE).await.unwrap();
    let Response::Cluster(status) = response else {
        panic!("{response:?}")
    };
    assert_eq!(status.cell.as_deref(), Some("test"));
    assert_eq!(status.agents.len(), 4);
    assert!(status.coordinators.iter().all(|c| c.alive));
    group.end().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lost_outputs_are_made_again_by_another_machine() {
    let group = cluster(1_024).await;
    let build = submission("lost", "work", 3);
    let first = agent(&group, "first", 1, 700, &build.inputs);
    first.seen.lock().unwrap().no_copies = true;
    let client = Arc::new(group.client());
    submit(&client, &build).await;
    let follower = {
        let (client, build) = (client.clone(), build.clone());
        tokio::spawn(async move { follow(&client, &build, |_| {}).await })
    };
    // Kill the only machine while it runs the last job, which takes the
    // outputs of the first two with it.
    let until = Instant::now() + PATIENCE;
    let last = (build.build, JobId(2));
    while !first.seen.lock().unwrap().runs.contains_key(&last) {
        assert!(Instant::now() < until);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    drop(first);
    let second = agent(&group, "second", 1, 50, &build.inputs);
    // A copy here is only pretended, even from a dead machine.
    second.seen.lock().unwrap().no_copies = true;
    let outcomes = follower.await.unwrap();
    assert_eq!(outcomes.len(), 3);
    assert!(outcomes.values().all(Outcome::is_success), "{outcomes:?}");
    assert_eq!(second.seen.lock().unwrap().runs.len(), 3);
    group.end().await;
}
