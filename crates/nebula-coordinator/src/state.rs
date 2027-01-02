//! What the coordinators agree on: the state the Raft log is applied to.
//!
//! Applying is deterministic (ordered maps, no clock, limits that are
//! constants), so every coordinator holds the same state after the same log.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use nebula_proto::wire::{PluginChange, Policy, Requirements, Submission};
use nebula_proto::{
    BlobId, BuildId, BuilderRef, Graph, JobId, Outcome, PluginEntry, SetInfo, Settings,
};
use serde::{Deserialize, Serialize};

/// The most jobs one build may have.
pub const MAX_BUILD_JOBS: usize = 100_000;
/// The largest encoded submission, which also bounds one log entry.
pub const MAX_SUBMISSION_BYTES: usize = 8 << 20;
/// The most jobs of unfinished builds held at once.
pub const MAX_OPEN_JOBS: usize = 200_000;
/// The most bytes of unfinished submissions held at once, which with the other
/// limits bounds the snapshot.
pub const MAX_OPEN_BYTES: usize = 32 << 20;
/// The most finished builds remembered.
pub const MAX_FINISHED_BUILDS: usize = 128;
/// The most jobs the remembered finished builds have between them; the newest
/// one is kept whatever its size.
const MAX_FINISHED_JOBS: usize = 500_000;
/// The longest job title that is told, and kept once a build is finished.
const MAX_TITLE_BYTES: usize = 128;
/// The most finished job results remembered for the cache.
pub const MAX_RESULTS: usize = 50_000;
/// The longest failure message kept.
const MAX_MESSAGE_BYTES: usize = 512;
/// How often a job runs again because its output was lost, before it fails.
const MAX_REBUILDS: u32 = 3;
/// The most builds whose cell the root remembers, oldest forgotten first. A
/// cell that still holds a forgotten one tells the root again.
pub const MAX_OWNED: usize = 100_000;
/// The most removals of unsafe plugins kept for cells that have not heard.
const MAX_REMOVALS: usize = 64;

/// A change to the state, as it is written in the log.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Command {
    /// Accept a build under the plugin set `set`, which the leader checked it
    /// against.
    Submit {
        submission: Box<Submission>,
        set: u64,
    },
    /// Results of jobs. Results for jobs that are done already are ignored.
    Finish(Vec<Report>),
    /// No machine holds these outputs any more: run their jobs again.
    Reopen(Vec<Lost>),
    Cancel(BuildId),
    ChangePlugins(Box<PluginChange>),
    SetSettings(Settings),

    // The root only.
    /// A cell exists, and is up, with these coordinators.
    CellUp {
        cell: String,
        coordinators: Vec<String>,
    },
    CellDown(String),
    /// Give `build` to `cell`, unless a cell that is up has it.
    Own {
        build: BuildId,
        cell: String,
    },
    /// `cell` did not take the build after all.
    Release {
        build: BuildId,
        cell: String,
    },

    // A cell of a larger cluster only.
    /// Take the root's plugin set and settings, and what it removed as unsafe.
    Adopt {
        set: Box<SetInfo>,
        removals: Vec<Removal>,
    },
    /// Forget a build: another cell has it now, or a loan is over.
    Drop(BuildId),
    /// Run jobs of another cell's build. The jobs need no others; what each
    /// reads besides its input is in `needed`.
    Lend {
        submission: Box<Submission>,
        needed: Vec<Vec<BlobId>>,
        set: u64,
    },
    /// Jobs of a build of this cell are run by `loan.cell`.
    Borrow {
        id: BuildId,
        loan: Loan,
    },
    /// The jobs of the loan `.0` are this cell's to schedule again.
    Return(BuildId),
}

/// Jobs of one build that another cell runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Loan {
    pub build: BuildId,
    pub cell: String,
    pub jobs: Vec<JobId>,
}

/// A plugin removed as unsafe, numbered in the order of removal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Removal {
    pub number: u64,
    pub id: String,
    pub reason: String,
}

/// What the root knows of a cell.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Cell {
    pub coordinators: Vec<String>,
    pub down: bool,
}

/// How one job ended.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub build: BuildId,
    pub job: JobId,
    pub outcome: Outcome,
    pub output: Option<BlobId>,
}

/// The output of a done job that no machine holds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lost {
    pub build: BuildId,
    pub job: JobId,
    pub output: BlobId,
}

/// What applying a command did.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Applied {
    #[default]
    Done,
    Accepted {
        set: u64,
    },
    /// The plugin set changed since the leader checked the build: check again.
    Stale,
    Changed {
        set: u64,
    },
    /// The cell that has the build.
    Owner(String),
    Error(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Done {
    pub outcome: Outcome,
    pub output: Option<BlobId>,
}

/// What is needed to run a build, dropped once it is finished.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Work {
    pub graph: Graph,
    pub inputs: Vec<BlobId>,
    pub requirements: Vec<Requirements>,
    pub policy: Policy,
    /// For jobs lent by another cell, what each reads besides its input;
    /// empty for a build of this cell, whose graph says it.
    pub outside: Vec<Vec<BlobId>>,
    /// Encoded size of the submission.
    pub bytes: usize,
}

impl Work {
    pub fn builder(&self, job: usize) -> BuilderRef {
        let spec = &self.graph.jobs()[job];
        BuilderRef {
            id: spec.kind.clone(),
            version: spec.version,
        }
    }
}

fn title(full: &str) -> String {
    let mut title = full.to_string();
    truncate(&mut title, MAX_TITLE_BYTES);
    title
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Build {
    pub label: String,
    /// The plugin set it was accepted under.
    pub set: u64,
    /// The term of the leader that accepted it.
    pub term: u64,
    /// It holds jobs lent by another cell, which is where the build is.
    pub lent: bool,
    /// Its place in the order of acceptance.
    pub order: u64,
    /// Its place in the order of finishing.
    pub finished: Option<u64>,
    pub jobs: Vec<Option<Done>>,
    pub work: Option<Work>,
    /// The jobs' titles, kept once `work` is dropped.
    titles: Vec<String>,
    /// How many of `jobs` are done, and of those how many did not succeed.
    pub done: u32,
    pub failed: u32,
    /// How often each job was run again because its output was lost.
    pub rebuilds: BTreeMap<u32, u32>,
}

impl Build {
    /// The title of one job, cut as [`Build::titles`] cuts it.
    pub fn title_of(&self, job: usize) -> String {
        match &self.work {
            Some(work) => work
                .graph
                .jobs()
                .get(job)
                .map(|spec| title(&spec.title))
                .unwrap_or_default(),
            None => self.titles.get(job).cloned().unwrap_or_default(),
        }
    }

    /// The title of each job, cut to [`MAX_TITLE_BYTES`].
    pub fn titles(&self) -> Vec<String> {
        match &self.work {
            Some(work) => work.graph.jobs().iter().map(|j| title(&j.title)).collect(),
            None => self.titles.clone(),
        }
    }

    fn end(&mut self, job: usize, outcome: Outcome, output: Option<BlobId>) {
        self.done += 1;
        self.failed += u32::from(!outcome.is_success());
        self.jobs[job] = Some(Done { outcome, output });
    }

    /// The outputs of the jobs `job` needs, in their order. `None` while one
    /// of them is not done, as when it runs again to remake its output.
    pub fn needed(&self, job: usize) -> Option<Vec<BlobId>> {
        let work = self.work.as_ref()?;
        if let Some(outside) = work.outside.get(job) {
            return Some(outside.clone());
        }
        let mut outputs = Vec::new();
        for need in &work.graph.jobs()[job].needs {
            outputs.extend(self.jobs[need.0 as usize].as_ref()?.output);
        }
        Some(outputs)
    }
}

/// A remembered result of a job.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cached {
    pub builder: BuilderRef,
    pub output: BlobId,
}

/// The name of the work a job does: two jobs with the same key give the same
/// output.
pub fn result_key(builder: &BuilderRef, input: BlobId, needed: &[BlobId]) -> BlobId {
    let mut bytes = Vec::with_capacity(builder.id.len() + 8 + 32 * (needed.len() + 1));
    bytes.extend_from_slice(&(builder.id.len() as u64).to_le_bytes());
    bytes.extend_from_slice(builder.id.as_bytes());
    bytes.extend_from_slice(&builder.version.to_le_bytes());
    bytes.extend_from_slice(&input.0);
    for blob in needed {
        bytes.extend_from_slice(&blob.0);
    }
    BlobId::of(&bytes)
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct State {
    /// The current plugin set and the older ones unfinished builds need. Set 0
    /// is the empty one a new cluster starts with.
    sets: BTreeMap<u64, Vec<PluginEntry>>,
    pub current: u64,
    pub settings: Settings,
    pub builds: BTreeMap<BuildId, Build>,
    pub results: BTreeMap<BlobId, Cached>,
    /// The keys of `results`, oldest first.
    result_order: VecDeque<BlobId>,
    /// Counts acceptances and finishes.
    clock: u64,
    /// The cells of a large cluster, in the root.
    pub cells: BTreeMap<String, Cell>,
    /// The cell of each build, in the root.
    pub owners: BTreeMap<BuildId, String>,
    /// The keys of `owners`, oldest first.
    owner_order: VecDeque<BuildId>,
    /// What other cells run for builds of this one, by the loan's id.
    pub loans: BTreeMap<BuildId, Loan>,
    pub removals: Vec<Removal>,
    /// The number of the last removal made or taken.
    pub removed: u64,
}

impl State {
    /// The plugins of a retained set.
    pub fn plugins(&self, set: u64) -> &[PluginEntry] {
        self.sets.get(&set).map_or(&[], Vec::as_slice)
    }

    /// The numbers of the retained sets, the current one included.
    pub fn retained_sets(&self) -> BTreeSet<u64> {
        let mut sets: BTreeSet<u64> = self.sets.keys().copied().collect();
        sets.insert(self.current);
        sets
    }

    pub fn set_info(&self, set: u64) -> SetInfo {
        SetInfo {
            number: set,
            plugins: self.plugins(set).to_vec(),
            settings: self.settings.clone(),
        }
    }

    pub fn open_builds(&self) -> impl Iterator<Item = (&BuildId, &Build)> {
        self.builds.iter().filter(|(_, b)| b.finished.is_none())
    }

    /// Apply a command that the leader of `term` wrote.
    pub fn apply(&mut self, term: u64, command: Command) -> Applied {
        let applied = match command {
            Command::Submit { submission, set } => self.submit(term, *submission, set, None),
            Command::Finish(reports) => {
                for report in reports {
                    self.finish(report);
                }
                Applied::Done
            }
            Command::Reopen(lost) => {
                for lost in lost {
                    self.reopen(lost);
                }
                Applied::Done
            }
            Command::Cancel(build) => {
                if !self.builds.contains_key(&build) {
                    return Applied::Error("unknown build".into());
                }
                self.fail_rest(build, "cancelled");
                Applied::Done
            }
            Command::ChangePlugins(change) => self.change_plugins(*change),
            Command::SetSettings(settings) => {
                if settings != self.settings {
                    // A new number, so that agents sync and learn of it.
                    let plugins = self.plugins(self.current).to_vec();
                    self.settings = settings;
                    self.add_set(plugins);
                }
                Applied::Done
            }
            Command::CellUp { cell, coordinators } => {
                let down = false;
                self.cells.insert(cell, Cell { coordinators, down });
                Applied::Done
            }
            Command::CellDown(cell) => {
                if let Some(cell) = self.cells.get_mut(&cell) {
                    cell.down = true;
                }
                Applied::Done
            }
            Command::Own { build, cell } => Applied::Owner(self.own(build, cell)),
            Command::Release { build, cell } => {
                if self.owners.get(&build) == Some(&cell) {
                    self.owners.remove(&build);
                    self.owner_order.retain(|b| *b != build);
                }
                Applied::Done
            }
            Command::Adopt { set, removals } => {
                self.adopt(*set, removals);
                Applied::Done
            }
            Command::Drop(build) => {
                if self.builds.remove(&build).is_some() {
                    self.prune_sets();
                }
                Applied::Done
            }
            Command::Lend {
                submission,
                needed,
                set,
            } => self.submit(term, *submission, set, Some(needed)),
            Command::Borrow { id, loan } => {
                self.loans.insert(id, loan);
                Applied::Done
            }
            Command::Return(loan) => {
                self.loans.remove(&loan);
                Applied::Done
            }
        };
        self.prune_loans();
        applied
    }

    /// The cell that has `build`, which is `cell` if none that is up did.
    fn own(&mut self, build: BuildId, cell: String) -> String {
        if let Some(owner) = self.owners.get(&build) {
            if self.cells.get(owner).is_some_and(|c| !c.down) {
                return owner.clone();
            }
        }
        if self.owners.insert(build, cell.clone()).is_none() {
            self.owner_order.push_back(build);
        }
        while self.owners.len() > MAX_OWNED {
            let Some(oldest) = self.owner_order.pop_front() else {
                break;
            };
            self.owners.remove(&oldest);
        }
        cell
    }

    fn adopt(&mut self, set: SetInfo, removals: Vec<Removal>) {
        for removal in removals {
            if removal.number > self.removed {
                self.purge_unsafe(&removal.id, &removal.reason);
                self.removed = removal.number;
            }
        }
        self.settings = set.settings;
        self.current = set.number;
        self.sets.insert(set.number, set.plugins);
        self.prune_sets();
    }

    /// Forget the loans that have nothing left to do.
    fn prune_loans(&mut self) {
        let builds = &self.builds;
        self.loans.retain(|_, loan| {
            builds.get(&loan.build).is_some_and(|b| {
                b.finished.is_none()
                    && loan
                        .jobs
                        .iter()
                        .any(|j| matches!(b.jobs.get(j.0 as usize), Some(None)))
            })
        });
    }

    fn submit(
        &mut self,
        term: u64,
        submission: Submission,
        set: u64,
        outside: Option<Vec<Vec<BlobId>>>,
    ) -> Applied {
        if let Some(build) = self.builds.get(&submission.build) {
            return Applied::Accepted { set: build.set };
        }
        if set != self.current {
            return Applied::Stale;
        }
        let bytes = encoded_size(&submission);
        let (jobs, held) = self
            .open_builds()
            .filter_map(|(_, b)| Some((b.jobs.len(), b.work.as_ref()?.bytes)))
            .fold((0, 0), |(j, h), (jobs, bytes)| (j + jobs, h + bytes));
        if jobs + submission.graph.len() > MAX_OPEN_JOBS || held + bytes > MAX_OPEN_BYTES {
            return Applied::Error("the cluster holds as many unfinished jobs as it can".into());
        }
        self.clock += 1;
        let id = submission.build;
        self.builds.insert(
            id,
            Build {
                label: submission.label,
                set,
                term,
                lent: outside.is_some(),
                order: self.clock,
                finished: None,
                jobs: vec![None; submission.graph.len()],
                work: Some(Work {
                    graph: submission.graph,
                    inputs: submission.inputs,
                    requirements: submission.requirements,
                    policy: submission.policy,
                    outside: outside.unwrap_or_default(),
                    bytes,
                }),
                titles: Vec::new(),
                done: 0,
                failed: 0,
                rebuilds: BTreeMap::new(),
            },
        );
        self.settle(id);
        Applied::Accepted { set }
    }

    fn reopen(&mut self, lost: Lost) {
        let Some(build) = self.builds.get_mut(&lost.build) else {
            return;
        };
        let job = lost.job.0 as usize;
        let same = build
            .jobs
            .get(job)
            .and_then(Option::as_ref)
            .is_some_and(|done| done.output == Some(lost.output));
        if build.finished.is_some() || !same {
            return;
        }
        // Only a job that succeeded has an output, so `failed` stays.
        build.jobs[job] = None;
        build.done -= 1;
        let times = build.rebuilds.entry(lost.job.0).or_default();
        *times += 1;
        let times = *times;
        if times > MAX_REBUILDS {
            self.finish(Report {
                build: lost.build,
                job: lost.job,
                outcome: Outcome::Failed(format!("its output was lost {times} times")),
                output: None,
            });
        }
    }

    fn finish(&mut self, report: Report) {
        let Some(build) = self.builds.get_mut(&report.build) else {
            return;
        };
        let job = report.job.0 as usize;
        if !matches!(build.jobs.get(job), Some(None)) {
            return;
        }
        let mut outcome = report.outcome;
        if let Outcome::Failed(message) = &mut outcome {
            truncate(message, MAX_MESSAGE_BYTES);
        }
        let success = outcome.is_success();
        let output = report.output.filter(|_| success);
        build.end(job, outcome, output);
        let mut cached = None;
        if let (Some(output), Some(work), Some(needed)) = (output, &build.work, build.needed(job)) {
            let builder = work.builder(job);
            let key = result_key(&builder, work.inputs[job], &needed);
            cached = Some((key, Cached { builder, output }));
        }
        if !success {
            // Needs point backwards, so one pass skips the whole chain.
            let skipped = build.work.as_ref().map_or_else(Vec::new, |work| {
                let mut lost = vec![false; build.jobs.len()];
                lost[job] = true;
                let mut skipped = Vec::new();
                for (i, spec) in work.graph.jobs().iter().enumerate().skip(job + 1) {
                    if build.jobs[i].is_none() && spec.needs.iter().any(|n| lost[n.0 as usize]) {
                        lost[i] = true;
                        skipped.push(i);
                    }
                }
                skipped
            });
            for i in skipped {
                build.end(i, Outcome::Skipped, None);
            }
        }
        if let Some((key, cached)) = cached {
            if self.results.insert(key, cached).is_none() {
                self.result_order.push_back(key);
            }
            while self.results.len() > MAX_RESULTS {
                let Some(oldest) = self.result_order.pop_front() else {
                    break;
                };
                self.results.remove(&oldest);
            }
        }
        self.settle(report.build);
    }

    /// End every job of `build` that is not done as failed with `reason`.
    fn fail_rest(&mut self, id: BuildId, reason: &str) {
        let Some(build) = self.builds.get_mut(&id) else {
            return;
        };
        let mut reason = reason.to_string();
        truncate(&mut reason, MAX_MESSAGE_BYTES);
        for job in 0..build.jobs.len() {
            if build.jobs[job].is_none() {
                build.end(job, Outcome::Failed(reason.clone()), None);
            }
        }
        self.settle(id);
    }

    /// If every job of `id` is done, drop what was only needed to run it and
    /// forget builds and sets that are now too old.
    fn settle(&mut self, id: BuildId) {
        let Some(build) = self.builds.get_mut(&id) else {
            return;
        };
        if build.finished.is_some() || (build.done as usize) < build.jobs.len() {
            return;
        }
        self.clock += 1;
        build.finished = Some(self.clock);
        build.titles = build.titles();
        build.work = None;
        let newest_first: BTreeMap<std::cmp::Reverse<u64>, (BuildId, usize)> = self
            .builds
            .iter()
            .filter_map(|(id, b)| Some((std::cmp::Reverse(b.finished?), (*id, b.jobs.len()))))
            .collect();
        let mut jobs = 0;
        for (i, (id, count)) in newest_first.values().enumerate() {
            jobs += count;
            if i >= MAX_FINISHED_BUILDS || (i > 0 && jobs > MAX_FINISHED_JOBS) {
                self.builds.remove(id);
            }
        }
        self.prune_sets();
    }

    fn prune_sets(&mut self) {
        let mut needed: BTreeSet<u64> = self.open_builds().map(|(_, b)| b.set).collect();
        needed.insert(self.current);
        self.sets.retain(|set, _| needed.contains(set));
    }

    fn add_set(&mut self, plugins: Vec<PluginEntry>) {
        self.current += 1;
        self.sets.insert(self.current, plugins);
        self.prune_sets();
    }

    fn change_plugins(&mut self, change: PluginChange) -> Applied {
        let mut plugins = self.plugins(self.current).to_vec();
        match change {
            PluginChange::Put(entry) => {
                if !plugins.contains(&entry) {
                    // The signing key is not held here, so the agents check
                    // what a signature says; a file without one none of them
                    // would take.
                    let unsigned = entry.files.iter().find(|f| f.signature.is_none());
                    if let Some(file) = unsigned.filter(|_| self.settings.require_signed_plugins) {
                        return Applied::Error(format!(
                            "plugin {} {}: {} is not signed, and signed plugins are required",
                            entry.id, entry.version, file.name
                        ));
                    }
                    plugins.retain(|p| p.id != entry.id);
                    plugins.push(entry);
                    plugins.sort_by(|a, b| a.id.cmp(&b.id));
                    self.add_set(plugins);
                }
            }
            PluginChange::Remove { id, r#unsafe } => {
                let present = plugins.iter().any(|p| p.id == id);
                plugins.retain(|p| p.id != id);
                if let Some(reason) = r#unsafe {
                    self.purge_unsafe(&id, &reason);
                    self.removed += 1;
                    let number = self.removed;
                    let id = id.clone();
                    self.removals.push(Removal { number, id, reason });
                    if self.removals.len() > MAX_REMOVALS {
                        self.removals.remove(0);
                    }
                }
                if present {
                    self.add_set(plugins);
                }
            }
        }
        Applied::Changed { set: self.current }
    }

    /// Fail the builds that use the builders of plugin `id`, forget their
    /// results and take the plugin out of every retained set.
    fn purge_unsafe(&mut self, id: &str, reason: &str) {
        let of_plugin = |plugins: &[PluginEntry]| -> BTreeSet<BuilderRef> {
            plugins
                .iter()
                .filter(|p| p.id == id)
                .flat_map(|p| p.builders.iter().map(|b| b.builder.clone()))
                .collect()
        };
        let mut all = BTreeSet::new();
        for plugins in self.sets.values() {
            all.extend(of_plugin(plugins));
        }
        let failing: Vec<BuildId> = self
            .open_builds()
            .filter(|(_, build)| {
                let builders = of_plugin(self.plugins(build.set));
                build.work.as_ref().is_some_and(|work| {
                    (0..build.jobs.len()).any(|j| builders.contains(&work.builder(j)))
                })
            })
            .map(|(id, _)| *id)
            .collect();
        for plugins in self.sets.values_mut() {
            plugins.retain(|p| p.id != id);
        }
        let reason = format!("plugin {id} was removed as unsafe: {reason}");
        for build in failing {
            self.fail_rest(build, &reason);
        }
        self.results.retain(|_, c| !all.contains(&c.builder));
        let results = &self.results;
        self.result_order.retain(|key| results.contains_key(key));
    }
}

/// How many bytes `value` takes when encoded.
pub fn encoded_size(value: &impl Serialize) -> usize {
    crate::codec::encode(value).len()
}

/// Cut `text` to at most `max` bytes, at a character boundary.
pub fn truncate(text: &mut String, max: usize) {
    if text.len() > max {
        let mut end = max;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
    }
}

#[cfg(test)]
mod tests {
    use nebula_proto::{BuilderInfo, JobSpec, LaneKind};

    use super::*;

    fn submission(jobs: &[&[u32]]) -> Submission {
        let mut graph = Graph::new();
        for needs in jobs {
            let mut job = JobSpec::new("j", "k", LaneKind::Cpu);
            job.version = 1;
            job.needs = needs.iter().map(|&n| JobId(n)).collect();
            graph.add(job).unwrap();
        }
        Submission {
            build: BuildId::new(),
            label: "b".into(),
            inputs: (0..jobs.len()).map(|i| BlobId::of(&[i as u8])).collect(),
            graph,
            requirements: Vec::new(),
            policy: Default::default(),
        }
    }

    fn accept(state: &mut State, submission: Submission) -> BuildId {
        let id = submission.build;
        let set = state.current;
        let command = Command::Submit {
            submission: Box::new(submission),
            set,
        };
        assert_eq!(state.apply(1, command), Applied::Accepted { set });
        id
    }

    #[test]
    fn a_failure_skips_the_chain_and_results_are_idempotent() {
        let mut state = State::default();
        let id = accept(&mut state, submission(&[&[], &[0], &[1], &[]]));
        let report = |job, outcome| {
            Command::Finish(vec![Report {
                build: id,
                job: JobId(job),
                outcome,
                output: None,
            }])
        };
        state.apply(1, report(0, Outcome::Failed("no".into())));
        state.apply(1, report(0, Outcome::Succeeded));
        let build = &state.builds[&id];
        assert_eq!((build.done, build.failed), (3, 3));
        assert_eq!(build.jobs[2].as_ref().unwrap().outcome, Outcome::Skipped);
        state.apply(1, report(3, Outcome::Succeeded));
        assert!(state.builds[&id].finished.is_some());
        assert!(state.builds[&id].work.is_none());
    }

    #[test]
    fn an_unsigned_file_is_taken_only_when_signing_is_off() {
        let mut state = State::default();
        let put = Command::ChangePlugins(Box::new(PluginChange::Put(PluginEntry {
            id: "p".into(),
            version: "1".into(),
            host_version: "h".into(),
            builders: Vec::new(),
            files: vec![nebula_proto::PluginFile {
                platform: "linux-x86_64".into(),
                name: "p.so".into(),
                blob: BlobId::of(b"p"),
                size: 1,
                signature: None,
            }],
        })));
        assert!(matches!(state.apply(1, put.clone()), Applied::Error(_)));
        assert_eq!(state.current, 0);
        let off = Settings {
            require_signed_plugins: false,
        };
        state.apply(1, Command::SetSettings(off));
        assert_eq!(state.apply(1, put), Applied::Changed { set: 2 });
    }

    #[test]
    fn unsafe_removal_fails_builds_and_forgets_results() {
        let mut state = State::default();
        let entry = PluginEntry {
            id: "p".into(),
            version: "1".into(),
            host_version: "h".into(),
            builders: vec![BuilderInfo {
                builder: BuilderRef {
                    id: "k".into(),
                    version: 1,
                },
                plugin: "p".into(),
                lane: LaneKind::Cpu,
            }],
            files: Vec::new(),
        };
        let put = Command::ChangePlugins(Box::new(PluginChange::Put(entry)));
        assert_eq!(state.apply(1, put.clone()), Applied::Changed { set: 1 });
        assert_eq!(state.apply(1, put), Applied::Changed { set: 1 });
        let id = accept(&mut state, submission(&[&[], &[]]));
        state.apply(
            1,
            Command::Finish(vec![Report {
                build: id,
                job: JobId(0),
                outcome: Outcome::Succeeded,
                output: Some(BlobId::of(b"out")),
            }]),
        );
        assert_eq!(state.results.len(), 1);
        let remove = Command::ChangePlugins(Box::new(PluginChange::Remove {
            id: "p".into(),
            r#unsafe: Some("bad".into()),
        }));
        assert_eq!(state.apply(1, remove), Applied::Changed { set: 2 });
        assert!(state.results.is_empty());
        assert_eq!(state.builds[&id].failed, 1);
        assert_eq!(state.retained_sets(), BTreeSet::from([2]));
    }
}
