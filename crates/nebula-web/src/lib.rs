//! The cluster dashboard as a web page. The `nebula-web` program serves it, and
//! a coordinator serves it itself with `--web`.
//!
//! It reads the cluster with the submit key, which is never sent to a browser,
//! and changes nothing.

mod collect;
mod http;
mod report;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use nebula_client::{Client, Key, Keys};
use tokio::net::TcpListener;
use tokio::sync::OnceCell;
use tokio::task::JoinSet;

pub use http::Access;

/// How long a request to the cluster waits for a leader.
const PATIENCE: Duration = Duration::from_secs(3);
/// How long between tries while no cluster answers yet.
const AGAIN: Duration = Duration::from_secs(2);

/// What a dashboard needs.
pub struct Dashboard {
    /// Every coordinator's address.
    pub coordinators: Vec<String>,
    /// The key that reads the cluster.
    pub submit: Key,
    /// The report `nebula-rustc` writes, if it is on this machine.
    pub report: Option<PathBuf>,
    pub access: Access,
}

/// A client of the cluster, once one of `coordinators` answers.
async fn connect(coordinators: &[String], keys: &Keys, state: &collect::Shared) -> Arc<Client> {
    loop {
        match Client::connect_with(coordinators.to_vec(), keys, PATIENCE).await {
            Ok(client) => return Arc::new(client),
            Err(error) => collect::lock(state).unreachable(error.to_string()),
        }
        tokio::time::sleep(AGAIN).await;
    }
}

impl Dashboard {
    /// Serve the page on `listener` until this future is dropped.
    pub async fn serve(self, listener: TcpListener) {
        let state = collect::Shared::default();
        let keys = Keys {
            submit: Some(self.submit),
            ..Keys::default()
        };
        let client = Arc::new(OnceCell::new());
        let mut tasks = JoinSet::new();
        {
            let (coordinators, keys) = (self.coordinators.clone(), keys.clone());
            let (state, client) = (state.clone(), client.clone());
            tasks.spawn(async move {
                let cluster = connect(&coordinators, &keys, &state).await;
                let _ = client.set(cluster.clone());
                collect::collect(cluster, state).await;
            });
        }
        {
            // Of its own, so that a cluster that does not keep notes does not
            // disturb the rest.
            let (coordinators, state) = (self.coordinators, state.clone());
            tasks.spawn(async move {
                let cluster = connect(&coordinators, &keys, &state).await;
                collect::notes(cluster, state).await;
            });
        }
        if let Some(path) = self.report {
            tasks.spawn(report::tail(path, state.clone()));
        }
        let site = http::Site {
            state,
            client,
            epoch: collect::now_ns(),
            access: self.access,
        };
        site.serve(listener).await;
    }
}
