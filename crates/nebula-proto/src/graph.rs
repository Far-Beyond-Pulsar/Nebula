use serde::{Deserialize, Serialize};

use crate::{JobId, JobSpec};

/// Why a graph cannot be built.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum GraphError {
    /// A job names a job that is not before it. Since a job can only wait for
    /// one added earlier, a graph has no cycles.
    #[error("job {job:?} waits for {needs:?}, which was not added before it")]
    UnknownNeed { job: JobId, needs: JobId },
    #[error("a build holds at most {} jobs", u32::MAX)]
    TooManyJobs,
}

/// The jobs of one build, in the order they were added.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Graph {
    jobs: Vec<JobSpec>,
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `job`. What it needs must already be in the graph.
    pub fn add(&mut self, job: JobSpec) -> Result<JobId, GraphError> {
        let id = JobId(u32::try_from(self.jobs.len()).map_err(|_| GraphError::TooManyJobs)?);
        if let Some(&needs) = job.needs.iter().find(|needs| needs.0 >= id.0) {
            return Err(GraphError::UnknownNeed { job: id, needs });
        }
        self.jobs.push(job);
        Ok(id)
    }

    pub fn jobs(&self) -> &[JobSpec] {
        &self.jobs
    }

    pub fn len(&self) -> usize {
        self.jobs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// For each job, the expected time from its start to the end of the
    /// longest chain that waits for it, in milliseconds. A job with an unknown
    /// time counts as 1, so depth still orders jobs on a first build.
    pub fn remaining_chain_ms(&self) -> Vec<u64> {
        let mut after = vec![0u64; self.jobs.len()];
        let mut chain = vec![0u64; self.jobs.len()];
        // Needs point backwards, so one pass from the end sees every waiter
        // before the job it waits for.
        for (i, job) in self.jobs.iter().enumerate().rev() {
            chain[i] = job.expected_ms.max(1).saturating_add(after[i]);
            for need in &job.needs {
                let n = need.0 as usize;
                after[n] = after[n].max(chain[i]);
            }
        }
        chain
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LaneKind;

    fn job(ms: u64) -> JobSpec {
        JobSpec::new("j", "k", LaneKind::Cpu).expected_ms(ms)
    }

    #[test]
    fn a_job_cannot_wait_for_a_later_one() {
        let mut g = Graph::new();
        let err = g.add(job(1).after(JobId(0))).unwrap_err();
        assert_eq!(
            err,
            GraphError::UnknownNeed {
                job: JobId(0),
                needs: JobId(0)
            }
        );
        assert!(g.is_empty());
    }

    #[test]
    fn the_chain_is_the_longest_path_to_the_end() {
        let mut g = Graph::new();
        let a = g.add(job(10)).unwrap();
        let b = g.add(job(5).after(a)).unwrap();
        let _c = g.add(job(100).after(a)).unwrap();
        let _d = g.add(job(1).after(b)).unwrap();
        let _alone = g.add(job(0)).unwrap();
        assert_eq!(g.remaining_chain_ms(), vec![110, 6, 100, 1, 1]);
    }
}
