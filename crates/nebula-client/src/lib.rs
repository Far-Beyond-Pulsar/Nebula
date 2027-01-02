//! A client of a Nebula cluster.
//!
//! [`Client`] is the asynchronous API, and [`blocking::Client`] is the same for
//! code that is not asynchronous. A client is given the address of every
//! coordinator and finds the leader by itself. Every request is safe to repeat,
//! so a change of leader in the middle of anything is not an error.
//!
//! A build is sent in two parts: its inputs go to the agents with
//! [`Client::upload`], and then [`Client::submit`] sends the graph that names
//! them. [`Client::follow`] tells what happens to it.

mod admin;
mod blobs;
pub mod blocking;
mod follow;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

pub use nebula_net::{sign, Key, Keys};
pub use nebula_proto as proto;

use nebula_net::Cluster;
use nebula_proto::wire::{
    BuildStatus, CheckAnswer, ClusterStatus, CompileNote, LaneRun, Request, Requirements, Response,
    Role, Submission, Verdict,
};
use nebula_proto::{BlobId, BuildId, BuilderRef, SetInfo};

pub use admin::{NewFile, NewPlugin};
pub use follow::Follow;

/// How long a request waits for a leader, unless
/// [`Client::with_patience`] says otherwise.
pub const PATIENCE: Duration = Duration::from_secs(30);

/// Why a request to the cluster failed.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// No coordinator or agent could be talked to in the time allowed.
    #[error("{0}")]
    Net(#[from] nebula_net::Error),
    /// The cluster will not run the build.
    #[error("the cluster will not run this build: {}", reasons(.0))]
    Refused(CheckAnswer),
    /// The key used may not ask this.
    #[error("the cluster denied the request")]
    Denied,
    /// The cluster answered with an error of its own.
    #[error("the cluster answered: {0}")]
    Cluster(String),
    #[error("unexpected answer to {0}")]
    Unexpected(&'static str),
    /// Blobs are kept by agents, so nothing can be uploaded without one.
    #[error("no agent has joined the cluster yet, so there is nowhere to keep blobs")]
    NoAgents,
    #[error("blob {blob}: {reason}")]
    Blob { blob: BlobId, reason: String },
    #[error("{}: {source}", .path.display())]
    File {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("no {0} key was given")]
    MissingKey(&'static str),
    #[error("cannot start a runtime: {0}")]
    Runtime(std::io::Error),
}

/// The reasons of a refusal, on one line.
fn reasons(answer: &CheckAnswer) -> String {
    let mut reasons: Vec<String> = match &answer.verdict {
        Verdict::WillNot(reasons) => reasons.clone(),
        Verdict::WillRun | Verdict::Slowly(_) => Vec::new(),
    };
    for mismatch in &answer.mismatches {
        let mismatch = mismatch.to_string();
        if !reasons.contains(&mismatch) {
            reasons.push(mismatch);
        }
    }
    reasons.join("; ")
}

/// A connection to a cluster.
pub struct Client {
    /// Requests and blobs with the submit key, if it was given.
    submit: Option<Cluster>,
    /// Changes to the cluster, if the administrator key was given.
    admin: Option<Cluster>,
    /// The connections that move blobs to and from agents.
    peers: Arc<nebula_net::Peers>,
    patience: Duration,
}

impl Client {
    /// Connect with the submit key to the cluster whose coordinators listen at
    /// `coordinators`. Fails if none of them leads or answers in
    /// [`PATIENCE`].
    pub async fn connect(coordinators: Vec<String>, submit_key: Key) -> Result<Self, Error> {
        let keys = Keys {
            submit: Some(submit_key),
            ..Keys::default()
        };
        Self::connect_with(coordinators, &keys, PATIENCE).await
    }

    /// Connect with the submit key, the administrator key or both, waiting at
    /// most `patience` for each request. An administrator that uploads plugin
    /// files needs both, unless the agents hold the administrator key.
    pub async fn connect_with(
        coordinators: Vec<String>,
        keys: &Keys,
        patience: Duration,
    ) -> Result<Self, Error> {
        let cluster = |role: Role| {
            keys.of(role)
                .map(|key| Cluster::new(coordinators.clone(), role, key.clone()))
        };
        let (blob_role, blob_key) = match (&keys.submit, &keys.admin) {
            (Some(key), _) => (Role::Client, key.clone()),
            (None, Some(key)) => (Role::Admin, key.clone()),
            (None, None) => return Err(Error::MissingKey("submit or administrator")),
        };
        let client = Self {
            submit: cluster(Role::Client),
            admin: cluster(Role::Admin),
            peers: Arc::new(nebula_net::Peers::new(blob_role, blob_key)),
            patience,
        };
        client.cluster().await?;
        Ok(client)
    }

    /// Wait at most `patience` for each request from now on.
    pub fn with_patience(mut self, patience: Duration) -> Self {
        self.patience = patience;
        self
    }

    async fn call(&self, cluster: &Cluster, request: &Request) -> Result<Response, Error> {
        match cluster.call(request, self.patience).await? {
            Response::Denied => Err(Error::Denied),
            Response::Error(message) => Err(Error::Cluster(message)),
            response => Ok(response),
        }
    }

    /// Ask with whichever key the client has, the submit key first.
    async fn ask(&self, request: &Request) -> Result<Response, Error> {
        let cluster = self
            .submit
            .as_ref()
            .or(self.admin.as_ref())
            .ok_or(Error::MissingKey("submit"))?;
        self.call(cluster, request).await
    }

    /// Send a build. Sending the same build again starts nothing new, and a
    /// change of leader meanwhile is retried. Every input must have been
    /// uploaded. Returns the number of the plugin set it was accepted under.
    pub async fn submit(&self, submission: &Submission) -> Result<u64, Error> {
        match self.ask(&Request::Submit(submission.clone())).await? {
            Response::Accepted { set } => Ok(set),
            Response::Refused(answer) => Err(Error::Refused(answer)),
            _ => Err(Error::Unexpected("Submit")),
        }
    }

    /// The events of a build from its first.
    pub fn follow(&self, build: BuildId) -> Follow<'_> {
        self.follow_after(build, 0)
    }

    /// The events of a build numbered after `after`, as a [`Follow::cursor`]
    /// told it.
    pub fn follow_after(&self, build: BuildId, after: u64) -> Follow<'_> {
        Follow::new(self, build, after)
    }

    pub async fn status(&self, build: BuildId) -> Result<BuildStatus, Error> {
        match self.ask(&Request::Status(build)).await? {
            Response::Status(status) => Ok(*status),
            _ => Err(Error::Unexpected("Status")),
        }
    }

    pub async fn cancel(&self, build: BuildId) -> Result<(), Error> {
        match self.ask(&Request::Cancel(build)).await? {
            Response::Ok => Ok(()),
            _ => Err(Error::Unexpected("Cancel")),
        }
    }

    /// The current plugin set and the cluster's settings.
    pub async fn plugins(&self) -> Result<SetInfo, Error> {
        match self.ask(&Request::Plugins).await? {
            Response::Plugins(set) => Ok(*set),
            _ => Err(Error::Unexpected("Plugins")),
        }
    }

    /// Whether the cluster would run a build that needs these builders and,
    /// for each job, these requirements.
    pub async fn check_build(
        &self,
        builders: Vec<BuilderRef>,
        requirements: Vec<Requirements>,
    ) -> Result<CheckAnswer, Error> {
        let request = Request::CheckBuild {
            builders,
            requirements,
        };
        match self.ask(&request).await? {
            Response::Checked(answer) => Ok(answer),
            _ => Err(Error::Unexpected("CheckBuild")),
        }
    }

    /// The coordinators, agents and builds of the cluster.
    /// What ran on the lanes, from revision `after` on (0 for all that is
    /// kept), and the revision to ask after next.
    pub async fn history(&self, after: u64) -> Result<(Vec<LaneRun>, u64), Error> {
        match self.ask(&Request::History { after }).await? {
            Response::History { runs, next } => Ok((runs, next)),
            _ => Err(Error::Unexpected("History")),
        }
    }

    /// Tell viewers of a compile that ran on no agent.
    pub async fn note(&self, note: CompileNote) -> Result<(), Error> {
        match self.ask(&Request::Note(Box::new(note))).await? {
            Response::Ok => Ok(()),
            _ => Err(Error::Unexpected("Note")),
        }
    }

    /// The notes after `after` (0 for all that are kept), and what to pass
    /// next time.
    pub async fn notes(&self, after: u64) -> Result<(Vec<CompileNote>, u64), Error> {
        match self.ask(&Request::Notes { after }).await? {
            Response::Notes { notes, next } => Ok((notes, next)),
            _ => Err(Error::Unexpected("Notes")),
        }
    }

    pub async fn cluster(&self) -> Result<ClusterStatus, Error> {
        match self.ask(&Request::Cluster).await? {
            Response::Cluster(status) => Ok(*status),
            _ => Err(Error::Unexpected("Cluster")),
        }
    }
}
