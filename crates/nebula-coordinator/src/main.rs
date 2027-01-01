use std::collections::BTreeMap;
use std::path::PathBuf;

use clap::Parser;
use nebula_coordinator::sched::SchedConfig;
use nebula_coordinator::{Config, Coordinator, Place};
use nebula_net::Keys;
use tokio::net::TcpListener;

/// Holds a Nebula cluster's builds and schedules them. Keys are read from
/// NEBULA_CLUSTER_KEY (required), NEBULA_SUBMIT_KEY and NEBULA_ADMIN_KEY.
#[derive(Parser)]
struct Args {
    /// This coordinator's id, one of those in --peers.
    #[arg(long, env = "NEBULA_ID")]
    id: u64,
    /// The address to listen on.
    #[arg(long, env = "NEBULA_LISTEN", default_value = "0.0.0.0:7440")]
    listen: String,
    /// The address others reach this coordinator at, instead of its entry in
    /// --peers.
    #[arg(long, env = "NEBULA_ADVERTISE")]
    advertise: Option<String>,
    /// Every coordinator, as id=address, separated by commas.
    #[arg(long, env = "NEBULA_PEERS", value_delimiter = ',', value_parser = peer, required = true)]
    peers: Vec<(u64, String)>,
    #[arg(long, env = "NEBULA_DATA_DIR")]
    data_dir: PathBuf,
    /// The name of the cell this cluster is, if it is one of several.
    #[arg(long, env = "NEBULA_CELL")]
    cell: Option<String>,
    /// The root coordinators of a large cluster, separated by commas. This
    /// group is then the cell named by --cell.
    #[arg(long, env = "NEBULA_ROOT", value_delimiter = ',', requires = "cell")]
    root: Vec<String>,
    /// Run the root group of a large cluster, which records the cells and which
    /// has each build, and schedules nothing.
    #[arg(long, env = "NEBULA_ROOT_GROUP", conflicts_with_all = ["root", "cell"])]
    root_group: bool,
    /// How often a cell reports to the root.
    #[arg(long, env = "NEBULA_REPORT_MS", default_value_t = 500)]
    report_ms: u64,
    /// The root declares a cell down when it has been silent this long.
    #[arg(long, env = "NEBULA_CELL_DOWN_AFTER_MS", default_value_t = 15_000)]
    cell_down_after_ms: u64,
    #[arg(long, env = "NEBULA_HEARTBEAT_MS", default_value_t = 200)]
    heartbeat_ms: u64,
    #[arg(long, env = "NEBULA_ELECTION_MIN_MS", default_value_t = 1000)]
    election_min_ms: u64,
    #[arg(long, env = "NEBULA_ELECTION_MAX_MS", default_value_t = 2000)]
    election_max_ms: u64,
    /// Log entries between snapshots.
    #[arg(long, env = "NEBULA_SNAPSHOT_EVERY", default_value_t = 1024)]
    snapshot_every: u64,
    /// An agent silent for this long is lost.
    #[arg(long, env = "NEBULA_LOST_AFTER_MS", default_value_t = 5000)]
    lost_after_ms: u64,
    /// How long a new leader waits before rescheduling unreported jobs.
    #[arg(long, env = "NEBULA_GRACE_MS", default_value_t = 3000)]
    grace_ms: u64,
    /// A machine with less free memory gets no new job.
    #[arg(long, env = "NEBULA_MEMORY_FLOOR_MIB", default_value_t = 1024)]
    memory_floor_mib: u64,
    /// A job whose inputs no agent holds fails after this long.
    #[arg(long, env = "NEBULA_BLOB_WAIT_MS", default_value_t = 60_000)]
    blob_wait_ms: u64,
    /// A job whose plugin every capable agent refuses fails after this long.
    #[arg(long, env = "NEBULA_REFUSED_WAIT_MS", default_value_t = 30_000)]
    refused_wait_ms: u64,
}

fn peer(text: &str) -> Result<(u64, String), String> {
    let (id, addr) = text.split_once('=').ok_or("expected id=address")?;
    let id = id.parse().map_err(|_| "the id is a number")?;
    Ok((id, addr.to_string()))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| "info,openraft=warn".into());
    tracing_subscriber::fmt().with_env_filter(filter).init();
    let args = Args::parse();
    let mut peers: BTreeMap<u64, String> = args.peers.into_iter().collect();
    if let Some(advertise) = args.advertise {
        peers.insert(args.id, advertise);
    }
    let keys = Keys::from_env()?;
    let mut config = Config::new(args.id, peers, args.data_dir, keys);
    config.cell = args.cell;
    config.place = match args.root {
        _ if args.root_group => Place::Root,
        root if root.is_empty() => Place::Alone,
        root => Place::Cell(root),
    };
    config.report_ms = args.report_ms;
    config.down_after_ms = args.cell_down_after_ms;
    config.heartbeat_ms = args.heartbeat_ms;
    config.election_min_ms = args.election_min_ms;
    config.election_max_ms = args.election_max_ms;
    config.snapshot_every = args.snapshot_every;
    config.sched = SchedConfig {
        lost_after_ms: args.lost_after_ms,
        grace_ms: args.grace_ms,
        memory_floor: args.memory_floor_mib << 20,
        blob_wait_ms: args.blob_wait_ms,
        refused_wait_ms: args.refused_wait_ms,
    };
    let listener = TcpListener::bind(&args.listen).await?;
    let coordinator = Coordinator::start(config, listener).await?;
    let failed = tokio::select! {
        signal = tokio::signal::ctrl_c() => {
            signal?;
            false
        }
        () = coordinator.failed() => true,
    };
    coordinator.shutdown().await;
    if failed {
        return Err("raft stopped; see the log".into());
    }
    Ok(())
}
