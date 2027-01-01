//! `nebula-agent`: runs Nebula jobs on this machine while it is running.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use nebula_agent::{Builtin, BuiltinJob, Config};
use nebula_net::sign::Public;
use nebula_net::Keys;
use nebula_proto::wire::Gpu;
use nebula_proto::{BuilderRef, LaneKind};
use tracing_subscriber::EnvFilter;

/// The keys come from NEBULA_CLUSTER_KEY (needed), and NEBULA_SUBMIT_KEY and
/// NEBULA_ADMIN_KEY, with which clients may upload to this agent.
#[derive(Parser)]
#[command(version, about = "Runs Nebula jobs on this machine.")]
struct Args {
    /// A coordinator's address; give every one.
    #[arg(
        long = "coordinator",
        env = "NEBULA_COORDINATORS",
        value_delimiter = ',',
        required = true
    )]
    coordinators: Vec<String>,
    /// This agent's name, unique in the cluster. The host name by default.
    #[arg(long, env = "NEBULA_NAME")]
    name: Option<String>,
    /// Where blobs, plugin sets and jobs are kept.
    #[arg(long, env = "NEBULA_DATA_DIR")]
    data_dir: PathBuf,
    #[arg(long, default_value_t = 10 * 1024)]
    blob_limit_mib: u64,
    #[arg(long, default_value_t = 4 * 1024)]
    set_limit_mib: u64,
    /// Where blob requests are answered.
    #[arg(long, default_value = "0.0.0.0:7450")]
    blob_listen: String,
    /// Where others reach the blob listener.
    #[arg(long, env = "NEBULA_ADVERTISE")]
    advertise: Option<String>,
    /// Jobs run at once on the processor; one per thread by default.
    #[arg(long)]
    cpu_lanes: Option<u32>,
    /// A graphics card as "name:video memory in MiB"; repeat for each.
    #[arg(long = "gpu", value_parser = gpu)]
    gpus: Vec<Gpu>,
    /// The builder host program.
    #[arg(long, env = "NEBULA_HOST")]
    host: Option<PathBuf>,
    /// The public key plugin files are signed with, in hexadecimal.
    #[arg(long, env = "NEBULA_PLUGIN_PUBLIC_KEY")]
    plugin_public_key: Option<Public>,
    /// Refuse unsigned plugins whatever the cluster says.
    #[arg(long)]
    require_signed: bool,
    /// Take no new work while this file exists.
    #[arg(long)]
    pause_file: Option<PathBuf>,
    /// Take no new work while less memory than this is free.
    #[arg(long, default_value_t = 256)]
    min_free_mib: u64,
    #[arg(long, default_value_t = 10_000)]
    max_log_lines: u32,
    /// How long running jobs get to finish when asked to stop.
    #[arg(long, default_value_t = 8)]
    drain_seconds: u64,
}

fn gpu(text: &str) -> Result<Gpu, String> {
    let (name, mib) = text.rsplit_once(':').ok_or("expected name:vram_mib")?;
    let mib: u64 = mib
        .parse()
        .map_err(|_| "the video memory is a number of MiB")?;
    Ok(Gpu {
        name: name.into(),
        video_memory_bytes: mib << 20,
    })
}

/// `rust.compile`, as `nebula-rustc` sends it.
struct RustCompile;

impl Builtin for RustCompile {
    fn builder(&self) -> BuilderRef {
        nebula_rustc::builder_ref()
    }

    fn lane(&self) -> LaneKind {
        LaneKind::Cpu
    }

    fn run(&self, job: BuiltinJob<'_>) -> Result<(), String> {
        nebula_rustc::run_compile(job.input, job.fetch, job.output, job.cancelled, job.log)
    }
}

/// The builders this program runs without a plugin. Add each one here.
fn builtins(toolchains: &[String]) -> Vec<Arc<dyn Builtin>> {
    let mut builtins: Vec<Arc<dyn Builtin>> = Vec::new();
    if !toolchains.is_empty() {
        builtins.push(Arc::new(RustCompile));
    }
    builtins
}

/// Completes when the program is asked to stop.
async fn stop_asked() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        if let Ok(mut terminate) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = terminate.recv() => {}
                _ = tokio::signal::ctrl_c() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

fn main() -> ExitCode {
    let args = Args::parse();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();
    let keys = match Keys::from_env() {
        Ok(keys) => keys,
        Err(error) => {
            eprintln!("nebula-agent: {error}");
            return ExitCode::FAILURE;
        }
    };
    // Nothing a job runs may read the keys. No other thread has started yet.
    for key in [
        "NEBULA_CLUSTER_KEY",
        "NEBULA_SUBMIT_KEY",
        "NEBULA_ADMIN_KEY",
    ] {
        std::env::remove_var(key);
    }
    let name = args.name.unwrap_or_else(|| {
        sysinfo::System::host_name().unwrap_or_else(|| format!("agent-{}", std::process::id()))
    });
    let mut config = Config::new(name, args.coordinators, keys, args.data_dir);
    config.blob_limit = args.blob_limit_mib.saturating_mul(1 << 20);
    config.set_limit = args.set_limit_mib.saturating_mul(1 << 20);
    config.blob_listen = args.blob_listen;
    config.advertise = args.advertise;
    config.cpu_lanes = args
        .cpu_lanes
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get() as u32));
    config.gpus = args.gpus;
    config.host = args.host;
    config.public_key = args.plugin_public_key;
    config.require_signed = args.require_signed;
    config.pause_file = args.pause_file;
    config.min_free_memory = args.min_free_mib.saturating_mul(1 << 20);
    config.max_log_lines = args.max_log_lines;
    config.drain = Duration::from_secs(args.drain_seconds);
    config.builtins = builtins(&nebula_agent::toolchains());
    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("nebula-agent: {error}");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(async { nebula_agent::run(config, stop_asked()).await }) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("nebula-agent: {error}");
            ExitCode::FAILURE
        }
    }
}
