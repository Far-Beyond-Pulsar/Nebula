//! The `nebula` command: make keys, manage plugins, send builds and look at a
//! cluster. It exits with 0 on success, 1 when a build failed or would not
//! run, and 2 when the command itself could not be carried out.

mod files;
mod show;

use std::error::Error;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use nebula_client::proto::wire::{CheckAnswer, JobState, Requirements, Submission, Verdict};
use nebula_client::proto::{BuildId, BuilderRef, Graph, JobSpec, Settings};
use nebula_client::{sign, Client, Key, Keys, PATIENCE};

use crate::files::{BuildFile, PluginManifest};

type Failure = Box<dyn Error + Send + Sync>;

#[derive(Parser)]
#[command(name = "nebula", version, about = "Use a Nebula build cluster.")]
struct Cli {
    /// The addresses of the coordinators, separated by commas.
    #[arg(
        long,
        global = true,
        env = "NEBULA_COORDINATORS",
        value_delimiter = ','
    )]
    coordinators: Vec<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print new keys as lines for the environment.
    Keygen,
    /// Show the coordinators, agents and builds of the cluster.
    Status,
    /// Look at or change the plugin set.
    #[command(subcommand)]
    Plugins(Plugins),
    /// Ask whether the cluster would run a build, without sending it.
    Check(Check),
    /// Send a build described by a JSON file.
    Submit {
        file: PathBuf,
        /// Print what happens until the build is finished.
        #[arg(long)]
        follow: bool,
    },
    /// Print what happens in a build until it is finished.
    Follow { build: uuid::Uuid },
    /// Cancel a build.
    Cancel { build: uuid::Uuid },
    /// Save a blob to a file.
    Fetch {
        blob: nebula_client::proto::BlobId,
        #[arg(short, long)]
        output: PathBuf,
    },
}

#[derive(Subcommand)]
enum Plugins {
    /// List the plugins of the current set.
    List,
    /// Add a plugin, or replace the one with its id.
    Add {
        /// The JSON manifest that names the plugin's builders and files.
        manifest: PathBuf,
        /// A file with the signing secret, as `keygen` prints it.
        #[arg(long)]
        sign_key_file: Option<PathBuf>,
    },
    /// Take a plugin out of the set.
    Remove {
        id: String,
        /// Name a version that is unsafe: its jobs are cancelled, its results
        /// forgotten and its builds failed.
        #[arg(long)]
        unsafe_version: Option<String>,
    },
    /// Say whether agents take only signed plugin files.
    RequireSigned { value: Switch },
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Switch {
    On,
    Off,
}

#[derive(Args)]
#[group(required = true, multiple = true)]
struct Check {
    /// A build file, as `submit` takes.
    file: Option<PathBuf>,
    /// A builder to ask about, as `id@version`.
    #[arg(long = "builder", value_parser = builder_ref)]
    builders: Vec<BuilderRef>,
}

fn builder_ref(text: &str) -> Result<BuilderRef, String> {
    text.rsplit_once('@')
        .and_then(|(id, version)| {
            Some(BuilderRef {
                id: id.into(),
                version: version.parse().ok()?,
            })
        })
        .ok_or_else(|| "a builder is written as id@version".into())
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();
    match run(cli).await {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(2)
        }
    }
}

async fn connect(coordinators: Vec<String>) -> Result<Client, Failure> {
    if coordinators.is_empty() {
        return Err("give the coordinators with --coordinators or NEBULA_COORDINATORS".into());
    }
    let keys = Keys::from_env()?;
    Ok(Client::connect_with(coordinators, &keys, PATIENCE).await?)
}

fn keygen() -> String {
    let [cluster, submit, admin, signing] = std::array::from_fn(|_| Key::generate());
    let public = sign::Private::new(&signing).public();
    format!(
        "NEBULA_CLUSTER_KEY={}\nNEBULA_SUBMIT_KEY={}\nNEBULA_ADMIN_KEY={}\n\
         NEBULA_PLUGIN_SIGN_SECRET={}\nNEBULA_PLUGIN_PUBLIC_KEY={}",
        cluster.to_hex(),
        submit.to_hex(),
        admin.to_hex(),
        signing.to_hex(),
        public.to_hex()
    )
}

/// Whether what was asked for succeeded.
async fn run(cli: Cli) -> Result<bool, Failure> {
    let coordinators = cli.coordinators;
    match cli.command {
        Command::Keygen => println!("{}", keygen()),
        Command::Status => {
            let status = connect(coordinators).await?.cluster().await?;
            print!("{}", show::cluster(&status));
        }
        Command::Plugins(command) => plugins(&connect(coordinators).await?, command).await?,
        Command::Check(check) => return run_check(coordinators, check).await,
        Command::Submit { file, follow } => return submit(coordinators, file, follow).await,
        Command::Follow { build } => {
            let client = connect(coordinators).await?;
            return show::follow(&client, BuildId(build), &[]).await;
        }
        Command::Cancel { build } => {
            connect(coordinators).await?.cancel(BuildId(build)).await?;
            println!("cancelled {build}");
        }
        Command::Fetch { blob, output } => {
            connect(coordinators)
                .await?
                .download_file(blob, &output)
                .await?;
            println!("wrote {}", output.display());
        }
    }
    Ok(true)
}

async fn plugins(client: &Client, command: Plugins) -> Result<(), Failure> {
    match command {
        Plugins::List => print!("{}", show::plugins(&client.plugins().await?)),
        Plugins::Add {
            manifest,
            sign_key_file,
        } => {
            let plugin = PluginManifest::read(&manifest)?;
            let signing = sign_key_file
                .as_deref()
                .map(files::signing_key)
                .transpose()?;
            let set = client.put_plugin(&plugin, signing.as_ref()).await?;
            println!("added {} {}: plugin set {set}", plugin.id, plugin.version);
        }
        Plugins::Remove { id, unsafe_version } => {
            let set = client.remove_plugin(id.as_str(), unsafe_version).await?;
            println!("removed {id}: plugin set {set}");
        }
        Plugins::RequireSigned { value } => {
            let require_signed_plugins = matches!(value, Switch::On);
            client
                .set_settings(Settings {
                    require_signed_plugins,
                })
                .await?;
            println!(
                "signed plugins are {}",
                if require_signed_plugins {
                    "required"
                } else {
                    "not required"
                }
            );
        }
    }
    Ok(())
}

async fn run_check(coordinators: Vec<String>, check: Check) -> Result<bool, Failure> {
    let mut builders = check.builders;
    let mut requirements: Vec<Requirements> = Vec::new();
    if let Some(file) = &check.file {
        for job in BuildFile::read(file)?.jobs {
            builders.push(BuilderRef {
                id: job.builder,
                version: job.version,
            });
            requirements.push(job.requirements.into());
        }
    }
    let client = connect(coordinators).await?;
    let answer = client.check_build(builders, requirements).await?;
    print!("{}", show::check(&answer));
    Ok(!matches!(
        answer,
        CheckAnswer {
            verdict: Verdict::WillNot(_),
            ..
        }
    ))
}

async fn submit(coordinators: Vec<String>, path: PathBuf, follow: bool) -> Result<bool, Failure> {
    let file = BuildFile::read(&path)?;
    let needs = file.needs()?;
    let client = connect(coordinators).await?;
    let mut graph = Graph::new();
    let mut inputs = Vec::new();
    let mut requirements = Vec::new();
    let mut names = Vec::new();
    for (job, needs) in file.jobs.into_iter().zip(needs) {
        inputs.push(client.upload(job.input_bytes(&path)?).await?);
        let mut spec = JobSpec::new(&job.name, &job.builder, job.lane.into());
        spec.version = job.version;
        spec.needs = needs;
        spec.expected_ms = job.expected_ms;
        graph.add(spec)?;
        requirements.push(job.requirements.into());
        names.push(job.name);
    }
    let build = file.build.map_or_else(BuildId::new, BuildId);
    let submission = Submission {
        build,
        label: file.label,
        graph,
        inputs,
        requirements,
        policy: Default::default(),
    };
    let set = client.submit(&submission).await?;
    println!("build {build}");
    println!("accepted under plugin set {set}");
    if follow {
        return show::follow(&client, build, &names).await;
    }
    Ok(true)
}

/// Whether every job of a finished build succeeded.
fn succeeded(jobs: &[JobState]) -> bool {
    jobs.iter()
        .all(|job| matches!(job, JobState::Done { outcome, .. } if outcome.is_success()))
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    #[test]
    fn the_command_line_is_well_formed() {
        Cli::command().debug_assert();
    }

    #[test]
    fn keygen_prints_a_signing_pair_that_belongs_together() {
        let lines = keygen();
        let value = |name: &str| {
            lines
                .lines()
                .find_map(|line| line.strip_prefix(name)?.strip_prefix('='))
                .unwrap()
                .to_owned()
        };
        let secret: Key = value("NEBULA_PLUGIN_SIGN_SECRET").parse().unwrap();
        assert_eq!(
            sign::Private::new(&secret).public().to_hex(),
            value("NEBULA_PLUGIN_PUBLIC_KEY")
        );
    }
}
