//! The scheduler alone, with agents that are only their reports.

use nebula_proto::wire::{Gpu, PluginChange, RefusedPlugin, Submission};
use nebula_proto::{Graph, JobSpec, PluginFile};

use super::*;
use crate::state::Command;

const TERM: u64 = 1;

fn config() -> SchedConfig {
    SchedConfig {
        lost_after_ms: 1_000,
        grace_ms: 500,
        memory_floor: 1_000,
        blob_wait_ms: 5_000,
        refused_wait_ms: 2_000,
    }
}

fn builder() -> BuilderRef {
    BuilderRef {
        id: "k".into(),
        version: 1,
    }
}

fn agent(name: &str, cpu_lanes: u32) -> AgentInfo {
    AgentInfo {
        name: name.into(),
        blob_addr: format!("{name}:1"),
        os: "linux".into(),
        arch: "x86_64".into(),
        cpu_lanes,
        gpus: Vec::new(),
        memory_bytes: 1 << 30,
        toolchains: Vec::new(),
        host_version: None,
        ready_set: 0,
        refused: Vec::new(),
        builtin: vec![builder()],
        running: Vec::new(),
        blobs: Vec::new(),
    }
}

fn beat(name: &str, running: Vec<Running>) -> Heartbeat {
    Heartbeat {
        name: name.into(),
        free_memory_bytes: 1 << 30,
        paused: false,
        ready_set: 0,
        sync_error: None,
        running,
        added_blobs: Vec::new(),
        dropped_blobs: Vec::new(),
        events: Vec::new(),
        held_sets: Vec::new(),
        refused: Vec::new(),
        load: Default::default(),
    }
}

fn input(i: usize) -> BlobId {
    BlobId::of(&(i as u64).to_le_bytes())
}

/// A build of `jobs`, each the needs and expected time of a job.
fn submit(state: &mut State, term: u64, jobs: &[(&[u32], u64)]) -> BuildId {
    let mut graph = Graph::new();
    for (needs, ms) in jobs {
        let mut job = JobSpec::new("j", "k", LaneKind::Cpu).expected_ms(*ms);
        job.version = 1;
        job.needs = needs.iter().map(|&n| JobId(n)).collect();
        graph.add(job).unwrap();
    }
    let build = BuildId::new();
    let submission = Submission {
        build,
        label: "b".into(),
        inputs: (0..jobs.len()).map(input).collect(),
        graph,
        requirements: Vec::new(),
        policy: Default::default(),
    };
    let set = state.current;
    state.apply(
        term,
        Command::Submit {
            submission: Box::new(submission),
            set,
        },
    );
    build
}

/// A scheduler past its grace with `agents`, the first holding every input.
fn scheduler(state: &State, agents: Vec<AgentInfo>) -> Scheduler {
    let mut sched = Scheduler::new(TERM, 0, config());
    for (i, mut info) in agents.into_iter().enumerate() {
        if i == 0 {
            info.blobs = (0..16).map(input).collect();
        }
        sched.register(0, info, state);
    }
    sched
}

fn finish(state: &mut State, sched: &mut Scheduler, started: &Started, output: &[u8]) {
    let running = Running {
        build: started.build,
        job: started.job,
        term: TERM,
        lane: started.lane,
        index: started.index,
    };
    let result = JobResult {
        name: started.machine.clone(),
        running,
        outcome: Outcome::Succeeded,
        output: Some(BlobId::of(output)),
    };
    let report = sched.result(0, &result, state).unwrap();
    state.apply(TERM, Command::Finish(vec![report]));
}

#[test]
fn the_longest_chain_goes_first_and_needs_are_waited_for() {
    let mut state = State::default();
    submit(&mut state, TERM, &[(&[], 10), (&[], 10), (&[1], 100)]);
    let mut sched = scheduler(&state, vec![agent("a", 1)]);
    let tick = sched.tick(0, &state);
    assert_eq!(tick.started.len(), 1);
    assert_eq!(tick.started[0].job, JobId(1));
    let orders = sched.orders("a", 0, &state);
    assert_eq!(orders.start.len(), 1);
    assert_eq!(orders.start[0].sources[0].1, ["a:1"]);
    // Sent, so not again at once, and the lane is taken.
    assert!(!sched.has_news("a", 1, &state));
    assert!(sched.tick(1, &state).started.is_empty());
    finish(&mut state, &mut sched, &tick.started[0], b"1");
    let next = sched.tick(2, &state);
    assert_eq!(next.started[0].job, JobId(2));
}

#[test]
fn a_job_goes_where_its_blobs_are() {
    let mut state = State::default();
    submit(&mut state, TERM, &[(&[], 1)]);
    let mut sched = Scheduler::new(TERM, 0, config());
    sched.register(0, agent("a", 1), &state);
    let mut holder = agent("b", 1);
    holder.blobs = vec![input(0)];
    sched.register(0, holder, &state);
    assert_eq!(sched.tick(0, &state).started[0].machine, "b");
}

#[test]
fn a_paused_or_full_machine_gets_nothing() {
    let mut state = State::default();
    submit(&mut state, TERM, &[(&[], 1)]);
    let mut sched = scheduler(&state, vec![agent("a", 1)]);
    let mut paused = beat("a", Vec::new());
    paused.paused = true;
    assert!(sched.heartbeat(1, &paused, &state));
    assert!(sched.tick(1, &state).started.is_empty());
    let mut full = beat("a", Vec::new());
    full.free_memory_bytes = 999;
    sched.heartbeat(2, &full, &state);
    assert!(sched.tick(2, &state).started.is_empty());
    sched.heartbeat(3, &beat("a", Vec::new()), &state);
    assert_eq!(sched.tick(3, &state).started.len(), 1);
    assert!(!sched.heartbeat(3, &beat("unknown", Vec::new()), &state));
}

#[test]
fn a_lost_machine_has_its_job_moved_and_after_three_it_fails() {
    let mut state = State::default();
    let build = submit(&mut state, TERM, &[(&[], 1)]);
    let mut sched = scheduler(&state, vec![agent("keeper", 0)]);
    let mut now = 0;
    for lost in 1..=3 {
        // The keeper of the blobs stays.
        sched.heartbeat(now, &beat("keeper", Vec::new()), &state);
        sched.register(now, agent(&format!("w{lost}"), 1), &state);
        assert_eq!(sched.tick(now, &state).started.len(), 1);
        now += 600;
        sched.heartbeat(now, &beat("keeper", Vec::new()), &state);
        now += 600;
        let tick = sched.tick(now, &state);
        assert_eq!(sched.runner(build, JobId(0)), None);
        assert!(tick.started.is_empty());
        if lost < 3 {
            assert!(tick.finish.is_empty());
        } else {
            assert!(matches!(tick.finish[0].outcome, Outcome::Failed(_)));
        }
    }
}

#[test]
fn a_lost_machine_is_listed_as_not_alive_for_a_while() {
    let state = State::default();
    let mut sched = scheduler(&state, vec![agent("stays", 1), agent("goes", 1)]);
    let listed = |sched: &Scheduler| {
        let status = sched.agent_status();
        status
            .into_iter()
            .map(|a| (a.name, a.alive))
            .collect::<Vec<_>>()
    };
    let at = |sched: &mut Scheduler, now| {
        sched.heartbeat(now, &beat("stays", Vec::new()), &state);
        sched.tick(now, &state);
    };
    at(&mut sched, 2_000);
    let both = |goes| vec![("goes".to_string(), goes), ("stays".to_string(), true)];
    assert_eq!(listed(&sched), both(false));
    sched.register(2_100, agent("goes", 1), &state);
    assert_eq!(listed(&sched), both(true));
    at(&mut sched, 4_000);
    at(&mut sched, 4_000 + 10 * 60_000 + 1);
    assert_eq!(listed(&sched), [("stays".to_string(), true)]);
}

#[test]
fn a_new_leader_keeps_what_runs_and_waits_before_the_rest() {
    let mut state = State::default();
    let build = submit(&mut state, 1, &[(&[], 1), (&[], 1)]);
    let mut sched = Scheduler::new(2, 0, config());
    let mut info = agent("a", 2);
    info.blobs = vec![input(0), input(1)];
    info.running = vec![Running {
        build,
        job: JobId(0),
        term: 1,
        lane: LaneKind::Cpu,
        index: 0,
    }];
    sched.register(0, info, &state);
    assert_eq!(sched.runner(build, JobId(0)), Some("a"));
    assert!(sched.tick(1, &state).started.is_empty());
    sched.heartbeat(
        600,
        &beat(
            "a",
            vec![Running {
                build,
                job: JobId(0),
                term: 1,
                lane: LaneKind::Cpu,
                index: 0,
            }],
        ),
        &state,
    );
    let tick = sched.tick(600, &state);
    assert_eq!(tick.started.len(), 1);
    assert_eq!((tick.started[0].job, tick.started[0].index), (JobId(1), 1));
}

#[test]
fn a_result_already_there_is_not_made_again() {
    let mut state = State::default();
    submit(&mut state, TERM, &[(&[], 1)]);
    let mut sched = scheduler(&state, vec![agent("a", 1)]);
    let tick = sched.tick(0, &state);
    finish(&mut state, &mut sched, &tick.started[0], b"out");
    let again = submit(&mut state, TERM, &[(&[], 1)]);
    let tick = sched.tick(1, &state);
    assert!(tick.started.is_empty());
    assert_eq!(tick.finish[0].build, again);
    assert_eq!(tick.finish[0].outcome, Outcome::Cached);
}

#[test]
fn a_check_names_what_is_missing() {
    let mut state = State::default();
    let entry = PluginEntry {
        id: "bake".into(),
        version: "2.1".into(),
        host_version: "h1".into(),
        builders: vec![BuilderInfo {
            builder: BuilderRef {
                id: "bake.light".into(),
                version: 3,
            },
            plugin: "bake".into(),
            lane: LaneKind::Gpu,
        }],
        files: vec![PluginFile {
            platform: "linux-x86_64".into(),
            name: "bake.so".into(),
            blob: input(9),
            size: 1,
            signature: Some(Vec::new()),
        }],
    };
    state.apply(
        TERM,
        Command::ChangePlugins(Box::new(PluginChange::Put(entry))),
    );
    let mut gpu = agent("g", 1);
    gpu.host_version = Some("h1".into());
    gpu.gpus = vec![Gpu {
        name: "card".into(),
        video_memory_bytes: 8 << 30,
    }];
    let sched = scheduler(&state, vec![gpu, agent("c", 4)]);
    let need = |id: &str, version, requirements| Need {
        builder: Some(BuilderRef {
            id: id.into(),
            version,
        }),
        lane: None,
        requirements,
    };
    let any = Requirements::default;
    let verdict = |need| sched.check(&state, &[need]).verdict;
    assert!(matches!(
        verdict(need("bake.light", 3, any())),
        Verdict::Slowly(_)
    ));
    let missing = |need: Need| match verdict(need) {
        Verdict::WillNot(why) => why.join("; "),
        other => panic!("{other:?}"),
    };
    assert!(missing(need("bake.light", 4, any())).contains("plugin bake 2.1"));
    assert!(missing(need("other", 1, any())).contains("other"));
    let mac = Requirements {
        os: Some("macos".into()),
        ..any()
    };
    assert!(missing(need("k", 1, mac)).contains("os macos"));
    let video = Requirements {
        video_memory_bytes: 16 << 30,
        ..any()
    };
    assert!(missing(need("bake.light", 3, video)).contains("video memory"));
    let card = |name: &str| Requirements {
        gpu: Some(name.into()),
        ..any()
    };
    assert!(matches!(
        verdict(need("bake.light", 3, card("card"))),
        Verdict::Slowly(_)
    ));
    assert!(missing(need("bake.light", 3, card("other"))).contains("a GPU named other"));
}

#[test]
fn a_blob_on_too_few_machines_is_copied_once() {
    let mut state = State::default();
    submit(&mut state, TERM, &[(&[], 1)]);
    let agents = (0..5).map(|i| agent(&format!("a{i}"), 0)).collect();
    let mut sched = scheduler(&state, agents);
    sched.tick(500, &state);
    let copies = |sched: &mut Scheduler| -> usize {
        (0..5)
            .map(|i| {
                let orders = sched.orders(&format!("a{i}"), 500, &state);
                orders.copy.iter().filter(|c| c.0 == input(0)).count()
            })
            .sum()
    };
    assert_eq!(copies(&mut sched), 2);
    sched.tick(1_000, &state);
    assert_eq!(copies(&mut sched), 0);
    let location = &sched.locate(&[input(0)])[0];
    assert_eq!(location.holders, ["a0:1"]);
    assert_eq!(location.belongs.len(), 3);
}

#[test]
fn ten_thousand_agents_stay_fast() {
    let mut state = State::default();
    let jobs: Vec<(&[u32], u64)> = vec![(&[], 1); 40_000];
    let build = submit(&mut state, TERM, &jobs);
    let mut sched = Scheduler::new(TERM, 0, config());
    for i in 0..10_000 {
        let mut info = agent(&format!("agent-{i}"), 4);
        info.blobs = (i * 4..i * 4 + 4).map(input).collect();
        sched.register(0, info, &state);
    }
    let started = std::time::Instant::now();
    let tick = sched.tick(0, &state);
    assert_eq!(tick.started.len(), 40_000);
    // Every job found the machine that holds its input.
    assert!(tick
        .started
        .iter()
        .all(|s| { s.machine == format!("agent-{}", s.job.0 / 4) && s.build == build }));
    let mut sent = 0;
    for i in 0..10_000 {
        let name = format!("agent-{i}");
        assert!(sched.heartbeat(1, &beat(&name, Vec::new()), &state));
        sent += sched.orders(&name, 1, &state).start.len();
    }
    assert_eq!(sent, 40_000);
    assert!(sched.tick(2, &state).started.is_empty());
    // Generous, for a build without optimisation on a busy machine.
    assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
}

#[test]
fn a_machine_the_job_was_taken_from_cannot_fail_it() {
    let mut state = State::default();
    let build = submit(&mut state, TERM, &[(&[], 1)]);
    let mut sched = scheduler(&state, vec![agent("keeper", 0), agent("w", 1)]);
    let tick = sched.tick(0, &state);
    let started = &tick.started[0];
    sched.heartbeat(600, &beat("keeper", Vec::new()), &state);
    sched.heartbeat(1_200, &beat("keeper", Vec::new()), &state);
    sched.tick(1_200, &state);
    let mut result = JobResult {
        name: "w".into(),
        running: Running {
            build,
            job: started.job,
            term: TERM,
            lane: started.lane,
            index: started.index,
        },
        outcome: Outcome::Failed("stopped".into()),
        output: None,
    };
    assert_eq!(sched.result(1_200, &result, &state), None);
    // A success is the same whoever made it.
    result.outcome = Outcome::Succeeded;
    assert!(sched.result(1_200, &result, &state).is_some());
}

/// A chain of three with its first two done by `w1`, which then dies.
fn lose_the_maker() -> (State, Scheduler, BuildId, u64) {
    let mut state = State::default();
    let build = submit(&mut state, TERM, &[(&[], 1), (&[0], 1), (&[1], 1)]);
    let mut sched = scheduler(&state, vec![agent("keeper", 0), agent("w1", 1)]);
    for output in [b"0", b"1"] {
        let tick = sched.tick(0, &state);
        finish(&mut state, &mut sched, &tick.started[0], output);
    }
    assert_eq!(sched.tick(0, &state).started[0].job, JobId(2));
    let mut now = 0;
    while now < 1_800 {
        now += 300;
        sched.heartbeat(now, &beat("keeper", Vec::new()), &state);
        let tick = sched.tick(now, &state);
        if !tick.reopen.is_empty() {
            state.apply(TERM, Command::Reopen(tick.reopen));
        }
    }
    (state, sched, build, now)
}

#[test]
fn lost_outputs_are_made_again_from_the_start_of_the_chain() {
    let (mut state, mut sched, build, now) = lose_the_maker();
    assert_eq!(state.builds[&build].done, 0);
    sched.register(now, agent("w2", 1), &state);
    for (job, output) in [(0, b"0"), (1, b"1"), (2, b"2")] {
        let tick = sched.tick(now, &state);
        assert_eq!(tick.started.len(), 1);
        assert_eq!(tick.started[0].job, JobId(job));
        finish(&mut state, &mut sched, &tick.started[0], output);
    }
    assert!(state.builds[&build].finished.is_some());
}

#[test]
fn only_a_lost_input_of_a_client_fails_the_job() {
    let (mut state, mut sched, build, mut now) = lose_the_maker();
    let mut empty = beat("keeper", Vec::new());
    empty.dropped_blobs = vec![input(0)];
    sched.heartbeat(now, &empty, &state);
    sched.register(now, agent("w2", 1), &state);
    let mut failed = Vec::new();
    for _ in 0..30 {
        now += 300;
        for name in ["keeper", "w2"] {
            sched.heartbeat(now, &beat(name, Vec::new()), &state);
        }
        failed.extend(sched.tick(now, &state).finish);
    }
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].job, JobId(0));
    state.apply(TERM, Command::Finish(failed));
    assert_eq!(state.builds[&build].failed, 3);
}

#[test]
fn a_failure_from_reading_a_dead_machine_is_not_believed() {
    let mut state = State::default();
    let build = submit(&mut state, TERM, &[(&[], 1), (&[0], 1)]);
    let mut sched = scheduler(&state, vec![agent("keeper", 0), agent("maker", 1)]);
    let tick = sched.tick(0, &state);
    finish(&mut state, &mut sched, &tick.started[0], b"0");
    let mut reader = agent("reader", 1);
    reader.blobs = vec![input(1)];
    sched.register(0, reader, &state);
    let mut paused = beat("maker", Vec::new());
    paused.paused = true;
    sched.heartbeat(0, &paused, &state);
    let tick = sched.tick(0, &state);
    let started = &tick.started[0];
    assert_eq!(started.machine, "reader");
    let result = JobResult {
        name: "reader".into(),
        running: Running {
            build,
            job: started.job,
            term: TERM,
            lane: started.lane,
            index: started.index,
        },
        outcome: Outcome::Failed("cannot fetch".into()),
        output: None,
    };
    assert_eq!(sched.result(0, &result, &state), None);
    // The maker is never heard again.
    for now in [600, 1_200] {
        for name in ["keeper", "reader"] {
            sched.heartbeat(now, &beat(name, Vec::new()), &state);
        }
        assert!(sched.tick(now, &state).finish.is_empty());
    }
    assert_eq!(sched.runner(build, JobId(1)), None);
}

#[test]
fn a_refused_plugin_stops_only_its_own_builders() {
    let mut state = State::default();
    let plugin = |id: &str, builder: &str| PluginEntry {
        id: id.into(),
        version: "1".into(),
        host_version: "h".into(),
        builders: vec![BuilderInfo {
            builder: BuilderRef {
                id: builder.into(),
                version: 1,
            },
            plugin: id.into(),
            lane: LaneKind::Cpu,
        }],
        files: Vec::new(),
    };
    for (id, builder) in [("good", "g"), ("bad", "k")] {
        let put = PluginChange::Put(plugin(id, builder));
        state.apply(TERM, Command::ChangePlugins(Box::new(put)));
    }
    let bare = |name: &str| {
        let mut info = agent(name, 1);
        info.builtin.clear();
        info.host_version = Some("h".into());
        info.ready_set = 2;
        info.refused = vec![RefusedPlugin {
            set: 2,
            id: "bad".into(),
            version: "1".into(),
            reason: "not signed".into(),
            retrying: false,
        }];
        info
    };
    // `submit` makes jobs of builder "k".
    let build = submit(&mut state, TERM, &[(&[], 1)]);
    let mut sched = scheduler(&state, vec![bare("a"), bare("b")]);
    let need = |id: &str| Need {
        builder: Some(BuilderRef {
            id: id.into(),
            version: 1,
        }),
        lane: None,
        requirements: Requirements::default(),
    };
    assert!(matches!(
        sched.check(&state, &[need("g")]).verdict,
        Verdict::Slowly(_)
    ));
    let Verdict::WillNot(why) = sched.check(&state, &[need("k")]).verdict else {
        panic!("a refused builder will not run")
    };
    assert!(why[0].contains("plugin bad 1") && why[0].contains("not signed"));
    // The wait starts once the leader's grace is over.
    for now in [0, 500, 1_400, 2_300] {
        sched.heartbeat(now, &refusing_beat("a"), &state);
        sched.heartbeat(now, &refusing_beat("b"), &state);
        let tick = sched.tick(now, &state);
        assert!(tick.started.is_empty() && tick.finish.is_empty());
    }
    sched.heartbeat(2_500, &refusing_beat("a"), &state);
    let tick = sched.tick(2_500, &state);
    assert!(matches!(
        &tick.finish[0].outcome,
        Outcome::Failed(why) if why.contains("bad 1") && why.contains("not signed")
    ));
    assert_eq!(tick.finish[0].build, build);

    // One that joins in time and takes the plugin runs the job.
    let build = submit(&mut state, TERM, &[(&[], 2)]);
    sched.tick(2_500, &state);
    let mut other = bare("c");
    other.refused.clear();
    sched.register(2_600, other, &state);
    let tick = sched.tick(2_600, &state);
    assert_eq!(tick.started[0].machine, "c");
    assert_eq!(tick.started[0].build, build);
}

#[test]
fn a_job_waits_for_a_plugin_that_is_still_being_fetched() {
    let mut state = State::default();
    let put = PluginChange::Put(PluginEntry {
        id: "bad".into(),
        version: "1".into(),
        host_version: "h".into(),
        builders: vec![BuilderInfo {
            builder: builder(),
            plugin: "bad".into(),
            lane: LaneKind::Cpu,
        }],
        files: Vec::new(),
    });
    state.apply(TERM, Command::ChangePlugins(Box::new(put)));
    let mut beat = refusing_beat("a");
    beat.ready_set = state.current;
    beat.refused[0].set = state.current;
    beat.refused[0].retrying = true;
    let build = submit(&mut state, TERM, &[(&[], 1)]);
    let mut info = agent("a", 1);
    info.builtin.clear();
    info.host_version = Some("h".into());
    let mut sched = scheduler(&state, vec![info]);
    for now in (0..10_000).step_by(500) {
        sched.heartbeat(now, &beat, &state);
        let tick = sched.tick(now, &state);
        assert!(tick.started.is_empty() && tick.finish.is_empty(), "{now}");
    }
    beat.refused.clear();
    sched.heartbeat(10_000, &beat, &state);
    assert_eq!(sched.tick(10_000, &state).started[0].build, build);
}

fn refusing_beat(name: &str) -> Heartbeat {
    let mut beat = beat(name, Vec::new());
    beat.ready_set = 2;
    beat.refused = vec![RefusedPlugin {
        set: 2,
        id: "bad".into(),
        version: "1".into(),
        reason: "not signed".into(),
        retrying: false,
    }];
    beat
}
