//! The cluster as the tests see it: its machines, its plugin set and its
//! builds, and the checks that say whether a build ended correctly.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use nebula_client::proto::wire::{ClusterStatus, JobState, Submission};
use nebula_client::proto::{
    BuildId, BuilderInfo, BuilderRef, EventKind, Graph, JobSpec, LaneKind, Outcome, PluginEntry,
    PluginFile, Settings,
};
use nebula_client::{sign, Client, Keys};

use crate::docker::Docker;
use crate::Result;

/// How long anything is waited for before it counts as stuck.
pub const STUCK: Duration = Duration::from_secs(120);

pub fn ensure(condition: bool, what: impl FnOnce() -> String) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(what().into())
    }
}

/// What a job is to do, and so how it must end.
#[derive(Clone)]
pub struct Job {
    pub builder: &'static str,
    pub version: u32,
    pub input: Vec<u8>,
    pub needs: Vec<usize>,
}

impl Job {
    pub fn new(builder: &'static str, input: impl Into<Vec<u8>>, needs: &[usize]) -> Self {
        Self {
            builder,
            version: 1,
            input: input.into(),
            needs: needs.to_vec(),
        }
    }

    /// A job that takes `ms` milliseconds. Every one has other bytes, so that
    /// none is answered from the cache of results.
    pub fn sleep(builder: &'static str, ms: u64) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let mut input = ms.to_string().into_bytes();
        // The number of the job in blanks, which the builder ignores.
        input.extend((0..64 - n.leading_zeros()).map(
            |bit| {
                if n >> bit & 1 == 1 {
                    b'\t'
                } else {
                    b' '
                }
            },
        ));
        Self::new(builder, input, &[])
    }
}

/// How a job must end.
enum Expected {
    Output(Vec<u8>),
    Failed(String),
    Skipped,
}

/// What the pretend builders make of `jobs`.
fn expected(jobs: &[Job]) -> Vec<Expected> {
    let mut all: Vec<Expected> = Vec::new();
    for job in jobs {
        let needed: Option<Vec<&[u8]>> = job
            .needs
            .iter()
            .map(|&n| match &all[n] {
                Expected::Output(bytes) => Some(bytes.as_slice()),
                _ => None,
            })
            .collect();
        let next = match needed {
            None => Expected::Skipped,
            Some(_) if job.builder == "test.fail" => {
                Expected::Failed(String::from_utf8_lossy(&job.input).into_owned())
            }
            Some(needed) => {
                let mut out = job.input.clone();
                if job.builder == "test.echo" {
                    needed.iter().for_each(|bytes| out.extend_from_slice(bytes));
                }
                Expected::Output(out)
            }
        };
        all.push(next);
    }
    all
}

#[derive(Clone)]
pub struct Build {
    pub id: BuildId,
    pub name: String,
    pub jobs: Vec<Job>,
}

impl Build {
    pub fn new(name: &str, jobs: Vec<Job>) -> Self {
        Self {
            id: BuildId::new(),
            name: name.into(),
            jobs,
        }
    }

    /// Six jobs side by side, three that join them in pairs, one for the
    /// graphics card and one that joins everything.
    pub fn standard(name: &str, ms: u64) -> Self {
        let mut jobs: Vec<Job> = (0..6)
            .map(|i| Job::sleep("test.sleep", ms + i * ms / 8))
            .collect();
        for i in 0..3 {
            let label = format!("{name} join {i} ");
            jobs.push(Job::new("test.echo", label, &[2 * i, 2 * i + 1]));
        }
        jobs.push(Job::sleep("test.gpu", ms));
        jobs.push(Job::new("test.echo", format!("{name} all "), &[6, 7, 8, 9]));
        Self::new(name, jobs)
    }
}

pub struct Cluster {
    pub docker: Docker,
    pub client: Client,
    pub addrs: Vec<String>,
    pub keys: Keys,
    pub signing: sign::Private,
    pub coordinators: Vec<String>,
    pub agents: Vec<String>,
}

/// The service of an address like "coordinator-1:7440".
pub fn service(addr: &str) -> String {
    addr.split(':').next().unwrap_or(addr).to_owned()
}

impl Cluster {
    pub async fn client(&self, patience: Duration) -> Result<Client> {
        Ok(Client::connect_with(self.addrs.clone(), &self.keys, patience).await?)
    }

    pub async fn status(&self) -> Result<ClusterStatus> {
        Ok(self.client.cluster().await?)
    }

    /// The service name of the leader.
    pub async fn leader(&self) -> Result<String> {
        let status = self.status().await?;
        Ok(service(&status.leader.ok_or("there is no leader")?))
    }

    pub async fn follower(&self) -> Result<String> {
        let leader = self.leader().await?;
        self.coordinators
            .iter()
            .find(|c| **c != leader)
            .cloned()
            .ok_or_else(|| "there is no follower".into())
    }

    /// Wait for a leader other than `old`.
    pub async fn new_leader(&self, old: &str) -> Result<String> {
        let start = Instant::now();
        loop {
            if let Ok(leader) = self.leader().await {
                if leader != old {
                    println!("      {leader} leads after {:.1?}", start.elapsed());
                    return Ok(leader);
                }
            }
            ensure(start.elapsed() < STUCK, || {
                format!("no leader replaced {old}")
            })?;
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Wait until every coordinator answers, every agent is connected with the
    /// current plugin set, and nothing is being built.
    pub async fn healthy(&self) -> Result<()> {
        for service in self.coordinators.iter().chain(&self.agents) {
            self.docker.restore(service).await?;
        }
        let start = Instant::now();
        loop {
            let why = match self.status().await {
                Ok(status) => {
                    let open: Vec<_> = status
                        .builds
                        .iter()
                        .filter(|b| b.done < b.jobs)
                        .map(|b| b.build)
                        .collect();
                    // Left by a test that failed.
                    for &build in &open {
                        let _ = self.client.cancel(build).await;
                    }
                    let ready = status
                        .agents
                        .iter()
                        .filter(|a| {
                            a.alive && a.ready_set == status.set && !a.paused && a.running == 0
                        })
                        .count();
                    let alive = status.coordinators.iter().filter(|c| c.alive).count();
                    if alive == self.coordinators.len()
                        && ready == self.agents.len()
                        && open.is_empty()
                    {
                        return Ok(());
                    }
                    format!(
                        "{alive} coordinators answer, {ready} agents are ready for set {}, {} builds are open",
                        status.set,
                        open.len()
                    )
                }
                Err(error) => error.to_string(),
            };
            ensure(start.elapsed() < STUCK, || {
                format!("the cluster did not become healthy: {why}")
            })?;
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    /// A plugin of pretend builders, its file uploaded and unsigned.
    pub async fn plugin(
        &self,
        id: &str,
        version: &str,
        builders: &[(&str, u32)],
    ) -> Result<PluginEntry> {
        let listed: Vec<String> = builders
            .iter()
            .map(|(builder, v)| format!(r#"{{"id":"{builder}","version":{v}}}"#))
            .collect();
        let manifest = format!(
            r#"{{"plugin":"{id} {version}","builders":[{}]}}"#,
            listed.join(",")
        );
        let size = manifest.len() as u64;
        let blob = self.client.upload(manifest.into_bytes()).await?;
        Ok(PluginEntry {
            id: id.into(),
            version: version.into(),
            host_version: "testhost-1".into(),
            builders: builders
                .iter()
                .map(|&(builder, v)| BuilderInfo {
                    builder: BuilderRef {
                        id: builder.into(),
                        version: v,
                    },
                    plugin: id.into(),
                    lane: if builder == "test.gpu" {
                        LaneKind::Gpu
                    } else {
                        LaneKind::Cpu
                    },
                })
                .collect(),
            files: vec![PluginFile {
                platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
                name: format!("{id}.json"),
                blob,
                size,
                signature: None,
            }],
        })
    }

    /// Put `entry` into the cluster's set as it is, signed or not. The number
    /// of the new set.
    pub async fn put(&self, entry: PluginEntry) -> Result<u64> {
        use nebula_client::proto::wire::{PluginChange, Request, Response, Role};
        let admin = self.keys.admin.clone().ok_or("no administrator key")?;
        let cluster = nebula_net::Cluster::new(self.addrs.clone(), Role::Admin, admin);
        let change = Request::ChangePlugins(PluginChange::Put(entry));
        match cluster.call(&change, Duration::from_secs(30)).await? {
            Response::Changed { set } => Ok(set),
            other => Err(format!("the plugin change was answered with {other:?}").into()),
        }
    }

    pub async fn put_signed(&self, mut entry: PluginEntry) -> Result<u64> {
        self.signing.sign(&mut entry);
        self.put(entry).await
    }

    /// Require signed plugins and hold exactly the signed plugin every test
    /// uses. A set can only be made once agents are there to keep its files.
    pub async fn reset_plugins(&self) -> Result<()> {
        self.client
            .set_settings(Settings {
                require_signed_plugins: true,
            })
            .await?;
        let set = self.client.plugins().await?;
        for plugin in set.plugins.iter().filter(|p| p.id != "core") {
            self.client.remove_plugin(plugin.id.as_str(), None).await?;
        }
        if !set.plugins.iter().any(|p| p.id == "core") {
            let core = self
                .plugin(
                    "core",
                    "1",
                    &[
                        ("test.echo", 1),
                        ("test.sleep", 1),
                        ("test.gpu", 1),
                        ("test.fail", 1),
                    ],
                )
                .await?;
            self.put_signed(core).await?;
        }
        Ok(())
    }

    async fn submission(&self, build: &Build) -> Result<Submission> {
        let mut graph = Graph::new();
        let mut inputs = Vec::new();
        let mut ids = Vec::new();
        for (i, job) in build.jobs.iter().enumerate() {
            inputs.push(self.client.upload(job.input.clone()).await?);
            let lane = if job.builder == "test.gpu" {
                LaneKind::Gpu
            } else {
                LaneKind::Cpu
            };
            let mut spec = JobSpec::new(format!("{} {i}", build.name), job.builder, lane);
            spec.version = job.version;
            spec.needs = job.needs.iter().map(|&n| ids[n]).collect();
            ids.push(graph.add(spec)?);
        }
        Ok(Submission {
            build: build.id,
            label: build.name.clone(),
            graph,
            inputs,
            requirements: Vec::new(),
            policy: Default::default(),
        })
    }

    /// Send `build`; the number of the set it was accepted under. Uploads are
    /// tried again, since the machine taking one may have just been killed.
    pub async fn submit(&self, build: &Build) -> Result<u64> {
        let start = Instant::now();
        loop {
            let sent = match self.submission(build).await {
                Ok(submission) => self.client.submit(&submission).await.map_err(Into::into),
                Err(error) => Err(error),
            };
            match sent {
                Ok(set) => return Ok(set),
                Err(error) if start.elapsed() > STUCK => return Err(error),
                Err(error) => {
                    println!("      submitting {} again: {error}", build.name);
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            }
        }
    }

    /// Send `build` once, for an answer that may be a refusal.
    pub async fn submit_once(&self, build: &Build) -> Result<u64> {
        let submission = self.submission(build).await?;
        Ok(self.client.submit(&submission).await?)
    }

    /// How many jobs are done, and how many run.
    pub async fn progress(&self, build: &Build) -> Result<(usize, usize)> {
        let status = self.client.status(build.id).await?;
        let count = |f: fn(&JobState) -> bool| status.jobs.iter().filter(|j| f(j)).count();
        Ok((
            count(|j| matches!(j, JobState::Done { .. })),
            count(|j| matches!(j, JobState::Running { .. })),
        ))
    }

    /// Wait until `build` is partway: at least `done` jobs done, some running,
    /// and not all done. A fault made now hits work under way.
    pub async fn partway(&self, build: &Build, done: usize) -> Result<()> {
        let start = Instant::now();
        loop {
            let (finished, running) = self.progress(build).await?;
            ensure(finished < build.jobs.len(), || {
                format!("{} finished before it could be disturbed", build.name)
            })?;
            if finished >= done && running > 0 {
                return Ok(());
            }
            ensure(start.elapsed() < STUCK, || {
                format!(
                    "{} did not get going: {finished} done, {running} running",
                    build.name
                )
            })?;
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// The agents running jobs of `build`.
    pub async fn workers(&self, build: &Build) -> Result<BTreeMap<String, usize>> {
        let mut workers = BTreeMap::new();
        for job in self.client.status(build.id).await?.jobs {
            if let JobState::Running { machine } = job {
                *workers.entry(machine).or_default() += 1;
            }
        }
        Ok(workers)
    }

    /// Follow `build` to its end: what the follower was told of each job.
    pub async fn follow(&self, build: BuildId) -> Result<Followed> {
        let start = Instant::now();
        let mut follow = self.client.follow(build);
        let mut followed = Followed::default();
        let mut last = 0;
        loop {
            let next = tokio::time::timeout(Duration::from_secs(5), follow.next()).await;
            match next {
                Ok(Ok(Some(event))) => {
                    ensure(event.seq > last, || {
                        format!("event {} came after event {last}", event.seq)
                    })?;
                    last = event.seq;
                    match event.kind {
                        EventKind::Finished(outcome) => {
                            followed.ends.entry(event.job.0).or_default().push(outcome);
                        }
                        EventKind::Started { .. } => {
                            *followed.starts.entry(event.job.0).or_default() += 1;
                        }
                        EventKind::Log(line) => followed.logs.push(line),
                        EventKind::Step(_) => {}
                    }
                }
                Ok(Ok(None)) => return Ok(followed),
                // A follower carries on after an error, and after waiting.
                Ok(Err(error)) => {
                    println!("      following again: {error}");
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
                Err(_) => {}
            }
            if start.elapsed() > STUCK {
                let state = self.client.status(build).await?;
                return Err(format!(
                    "the build did not finish in {STUCK:?}; jobs: {:?}",
                    state.jobs
                )
                .into());
            }
        }
    }

    /// Check that `build` ends, with each job told exactly once and as it
    /// must, in events, in the status and in the bytes of its output.
    pub async fn finishes(&self, build: &Build) -> Result<Followed> {
        let followed = self.follow(build.id).await?;
        self.check(build, &followed).await?;
        Ok(followed)
    }

    pub async fn check(&self, build: &Build, followed: &Followed) -> Result<()> {
        let status = self.client.status(build.id).await?;
        let name = &build.name;
        ensure(status.jobs.len() == build.jobs.len(), || {
            format!("{name} has {} jobs", status.jobs.len())
        })?;
        for (i, (state, expected)) in status.jobs.iter().zip(expected(&build.jobs)).enumerate() {
            let JobState::Done { outcome, output } = state else {
                return Err(format!("{name} job {i} is {state:?} after the build ended").into());
            };
            let told = followed
                .ends
                .get(&(i as u32))
                .map_or(&[][..], Vec::as_slice);
            ensure(told == std::slice::from_ref(outcome), || {
                format!("{name} job {i} ended {outcome:?} but the follower was told {told:?}")
            })?;
            match (expected, outcome, output) {
                (Expected::Output(bytes), outcome, Some(blob)) if outcome.is_success() => {
                    let got = self.client.download(*blob).await?;
                    ensure(got == bytes, || {
                        format!("{name} job {i} has the wrong output")
                    })?;
                }
                (Expected::Failed(why), Outcome::Failed(got), None) if *got == why => {}
                (Expected::Skipped, Outcome::Skipped, None) => {}
                (_, outcome, _) => {
                    return Err(format!("{name} job {i} ended wrongly: {outcome:?}").into())
                }
            }
        }
        Ok(())
    }

    /// Check a build that was cancelled: every job ended at once, those done
    /// before with their output and the others as cancelled, each told to the
    /// follower exactly once, and nothing changes afterwards.
    pub async fn check_cancelled(&self, build: &Build, then: &[JobState]) -> Result<()> {
        let followed = self.follow(build.id).await?;
        let name = &build.name;
        let mut cancelled = 0;
        for (i, (state, expected)) in then.iter().zip(expected(&build.jobs)).enumerate() {
            let JobState::Done { outcome, output } = state else {
                return Err(format!("{name} job {i} is {state:?} after the cancel").into());
            };
            let told = followed
                .ends
                .get(&(i as u32))
                .map_or(&[][..], Vec::as_slice);
            ensure(told == std::slice::from_ref(outcome), || {
                format!("{name} job {i} ended {outcome:?} but the follower was told {told:?}")
            })?;
            match (expected, output) {
                (Expected::Output(bytes), Some(blob)) if outcome.is_success() => {
                    let got = self.client.download(*blob).await?;
                    ensure(got == bytes, || {
                        format!("{name} job {i} has the wrong output")
                    })?;
                }
                _ => {
                    ensure(*outcome == Outcome::Failed("cancelled".into()), || {
                        format!("{name} job {i} ended wrongly: {outcome:?}")
                    })?;
                    cancelled += 1;
                }
            }
        }
        ensure(cancelled > 0 && then.len() == build.jobs.len(), || {
            format!("the cancel of {name} came after it had finished")
        })?;
        // Longer than a job that went on would take to report.
        tokio::time::sleep(Duration::from_secs(3)).await;
        ensure(self.client.status(build.id).await?.jobs == then, || {
            format!("{name} changed after it was cancelled")
        })
    }

    /// The agents that are connected, by name, with the plugins of the
    /// current set they refused, as "id version: why".
    pub async fn refusals(&self) -> Result<HashMap<String, Vec<String>>> {
        let status = self.status().await?;
        let set = status.set;
        Ok(status
            .agents
            .into_iter()
            .filter(|a| a.alive)
            .map(|a| {
                let refused = a
                    .refused
                    .iter()
                    .filter(|r| r.set == set)
                    .map(|r| format!("{} {}: {}", r.id, r.version, r.reason))
                    .collect();
                (a.name, refused)
            })
            .collect())
    }
}

#[derive(Default)]
pub struct Followed {
    pub ends: HashMap<u32, Vec<Outcome>>,
    /// How often each job was given to an agent, as far as events tell.
    pub starts: HashMap<u32, u32>,
    pub logs: Vec<String>,
}
