//! Sending one compile to the cluster as a build of one job.

use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nebula_client::{Client, Keys};
use nebula_proto::wire::{CompileNote, JobState, Requirements, Submission, Verdict};
use nebula_proto::{BlobId, BuildId, EventKind, Graph, JobSpec, LaneKind, Outcome};
use tokio::task::JoinSet;
use tokio::time::{timeout, timeout_at, Instant};

use crate::config::Config;
use crate::gather::Gathered;
use crate::manifest::{builder_ref, decode, encode, Answer, BUILDER_VERSION};

/// How long to wait for a coordinator before compiling here instead. Long
/// enough for the group to choose a new leader, which takes a busy machine some
/// seconds. A cluster that is down altogether is told apart by [`reachable`].
const PATIENCE: std::time::Duration = std::time::Duration::from_secs(20);
/// How many files are uploaded at once.
const UPLOADS: usize = 16;

type Error = Box<dyn std::error::Error + Send + Sync>;

/// How long one coordinator gets to take a connection.
const CONNECT: std::time::Duration = std::time::Duration::from_millis(300);
/// A cluster that took a connection this recently is busy, not gone: a compile
/// waits for it this long before doing the work here.
const BUSY: std::time::Duration = std::time::Duration::from_secs(60);
const RECENT: std::time::Duration = std::time::Duration::from_secs(600);

/// Whether any coordinator takes a connection. Asked before anything is done
/// for the cluster, so that one that is down costs a compile next to nothing,
/// unless it was there a moment ago.
pub fn reachable(config: &Config) -> bool {
    let name = BlobId::of(config.coordinators.join(",").as_bytes());
    let seen = std::env::temp_dir().join(format!("nebula-seen-{name}"));
    reachable_since(&config.coordinators, &seen, BUSY)
}

/// `seen` is touched on each success, and its age says whether to wait.
fn reachable_since(coordinators: &[String], seen: &Path, busy: std::time::Duration) -> bool {
    let recent = std::fs::metadata(seen)
        .and_then(|m| m.modified())
        .is_ok_and(|at| at.elapsed().is_ok_and(|age| age < RECENT));
    let started = std::time::Instant::now();
    loop {
        let connect = if recent { CONNECT * 5 } else { CONNECT };
        let up = coordinators.iter().any(|addr| {
            addr.to_socket_addrs().is_ok_and(|mut found| {
                found.any(|socket| TcpStream::connect_timeout(&socket, connect).is_ok())
            })
        });
        if up {
            let _ = std::fs::write(seen, []);
            return true;
        }
        if !recent || started.elapsed() >= busy {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
}

async fn upload_missing(
    client: &Arc<Client>,
    blobs: impl Iterator<Item = (BlobId, PathBuf)>,
) -> Result<(), Error> {
    let blobs: Vec<_> = blobs.collect();
    let missing: std::collections::HashSet<BlobId> = client
        .missing(blobs.iter().map(|(blob, _)| *blob).collect())
        .await?
        .into_iter()
        .collect();
    let mut uploads = JoinSet::new();
    for (blob, path) in blobs {
        if !missing.contains(&blob) {
            continue;
        }
        if uploads.len() >= UPLOADS {
            if let Some(done) = uploads.join_next().await {
                done??;
            }
        }
        let client = client.clone();
        uploads.spawn(async move {
            let sent = client.upload_missing_file(&path).await?;
            if sent != blob {
                return Err::<(), Error>(format!("{} changed", path.display()).into());
            }
            Ok(())
        });
    }
    while let Some(done) = uploads.join_next().await {
        done??;
    }
    Ok(())
}

/// Wait for the job of `build` to end, giving up if no agent takes it in time
/// or it then takes too long.
async fn wait(client: &Client, config: &Config, build: BuildId) -> Result<Option<usize>, Error> {
    let mut machine = None;
    let mut events = client.follow(build);
    let mut deadline = Instant::now() + config.queue;
    let mut started = false;
    while let Some(event) = timeout_at(deadline, events.next()).await.map_err(|_| {
        if started {
            "the job took too long"
        } else {
            "no agent took the job"
        }
    })?? {
        if let EventKind::Started { machine: on, .. } = event.kind {
            machine = Some(on.0 as usize);
            if !started {
                started = true;
                deadline = Instant::now() + config.run;
            }
        }
    }
    Ok(machine)
}

/// An answer and the machine that gave it.
type Compiled = (Answer, Option<String>);

async fn send(
    config: &Config,
    title: &str,
    gathered: &Gathered,
    build: BuildId,
) -> Result<Compiled, Error> {
    let key = config.submit_key.clone().ok_or("no NEBULA_SUBMIT_KEY")?;
    let keys = Keys {
        submit: Some(key),
        ..Keys::default()
    };
    let client = Arc::new(
        timeout(
            PATIENCE,
            Client::connect_with(config.coordinators.clone(), &keys, PATIENCE),
        )
        .await
        .map_err(|_| "no coordinator answered")??,
    );
    let manifest = &gathered.manifest;
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    let requirements = Requirements {
        os: Some(os.into()),
        arch: Some(arch.into()),
        toolchain: Some(manifest.toolchain.clone()),
        ..Requirements::default()
    };
    // Ask before uploading anything.
    let check = client
        .check_build(vec![builder_ref()], vec![requirements.clone()])
        .await?;
    if let Verdict::WillNot(reasons) = check.verdict {
        return Err(format!("the cluster will not run it: {}", reasons.join("; ")).into());
    }
    let blobs = gathered.blobs.iter().map(|(b, p)| (*b, p.clone()));
    upload_missing(&client, blobs).await?;
    let input = client.upload(encode(manifest)?).await?;

    let mut graph = Graph::new();
    let mut job = JobSpec::new(title, builder_ref().id, LaneKind::Cpu);
    job.version = BUILDER_VERSION;
    let job = graph.add(job)?;
    client
        .submit(&Submission {
            build,
            label: title.to_owned(),
            graph,
            inputs: vec![input],
            requirements: vec![requirements],
            policy: config.policy.clone(),
        })
        .await?;
    let ran_on = match wait(&client, config, build).await {
        Ok(ran_on) => ran_on,
        Err(error) => {
            let _ = client.cancel(build).await;
            return Err(error);
        }
    };
    let status = client.status(build).await?;
    let output = match status.jobs.get(job.0 as usize) {
        Some(JobState::Done {
            output: Some(output),
            outcome,
        }) if outcome.is_success() => *output,
        Some(JobState::Done {
            outcome: Outcome::Failed(why),
            ..
        }) => return Err(format!("the job failed: {why}").into()),
        other => return Err(format!("the job did not succeed: {other:?}").into()),
    };
    let machine = ran_on.and_then(|m| status.machines.get(m).cloned());
    Ok((decode(&client.download(output).await?)?, machine))
}

/// Send `note` to the leader, giving up soon: a viewer missing a line matters
/// less than a compile waiting for it.
pub fn note(config: &Config, note: CompileNote) {
    let Some(key) = config.submit_key.clone() else {
        return;
    };
    let keys = Keys {
        submit: Some(key),
        ..Keys::default()
    };
    let soon = std::time::Duration::from_secs(1);
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return;
    };
    // The timer is made inside the runtime, which it needs to exist.
    let _ = runtime.block_on(async {
        timeout(soon, async {
            let client = Client::connect_with(config.coordinators.clone(), &keys, soon).await?;
            client.note(note).await
        })
        .await
    });
}

/// Run `gathered` on the cluster, as the build `build`.
pub fn compile(
    config: &Config,
    title: &str,
    gathered: &Gathered,
    build: BuildId,
) -> Result<Compiled, Error> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(send(config, title, gathered, build))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A note about a compile kept here must never stop the compile.
    #[test]
    fn a_note_to_a_cluster_that_is_not_there_is_given_up_quietly() {
        let mut config = Config::from_env();
        // A port nothing listens on.
        config.coordinators = vec!["127.0.0.1:1".into()];
        config.submit_key = Some("ab".repeat(32).parse().expect("a key"));
        note(&config, CompileNote::default());
    }

    #[test]
    fn only_a_cluster_seen_a_moment_ago_is_waited_for() {
        let dir = std::env::temp_dir().join(format!("nebula-seen-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let seen = dir.join("seen");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let cluster = [addr.to_string()];
        drop(listener);

        // Never seen: given up on at once.
        let wait = std::time::Duration::from_secs(5);
        let started = std::time::Instant::now();
        assert!(!reachable_since(&cluster, &seen, wait));
        assert!(started.elapsed() < wait);

        // Seen a moment ago: waited for until it is back.
        std::fs::write(&seen, []).unwrap();
        let back = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(1));
            std::net::TcpListener::bind(addr).unwrap()
        });
        assert!(reachable_since(&cluster, &seen, wait));
        drop(back.join().unwrap());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
