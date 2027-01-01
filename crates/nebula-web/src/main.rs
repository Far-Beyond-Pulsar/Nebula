//! `nebula-web`: the cluster dashboard as a page in a browser on this machine.
//!
//! It reads the cluster with the submit key and serves only 127.0.0.1. The key
//! is read from the environment or from an environment file, and is never sent
//! to the browser or printed.

mod collect;
mod http;
mod report;

use std::net::Ipv4Addr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use nebula_client::{Client, Key, Keys};
use tokio::net::TcpListener;

/// How long a request waits for a leader.
const PATIENCE: Duration = Duration::from_secs(3);

#[derive(Parser)]
#[command(name = "nebula-web", version)]
struct Cli {
    /// The addresses of the coordinators, separated by commas.
    #[arg(
        long,
        env = "NEBULA_COORDINATORS",
        value_delimiter = ',',
        default_value = "127.0.0.1:7440,127.0.0.1:7441,127.0.0.1:7442"
    )]
    coordinators: Vec<String>,
    /// A file with a `NEBULA_SUBMIT_KEY=...` line, such as `cluster.env`.
    /// Without it the variable is read from the environment.
    #[arg(long)]
    env_file: Option<PathBuf>,
    /// The file `nebula-rustc` writes its report to (`NEBULA_RUSTC_REPORT`), to
    /// show the compiles that stayed on this machine.
    #[arg(long)]
    report: Option<PathBuf>,
    /// The port on 127.0.0.1.
    #[arg(long, default_value_t = 7480)]
    port: u16,
}

/// The value of `name` in the text of an environment file.
fn from_env_file(text: &str, name: &str) -> Option<String> {
    text.lines()
        .filter_map(|line| line.trim().split_once('='))
        .find(|(key, _)| key.trim() == name)
        .map(|(_, value)| value.trim().trim_matches(['"', '\'']).to_owned())
}

async fn run(cli: Cli) -> Result<(), String> {
    let name = "NEBULA_SUBMIT_KEY";
    let key = match &cli.env_file {
        Some(path) => {
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            from_env_file(&text, name).ok_or_else(|| format!("no {name} in {}", path.display()))?
        }
        None => std::env::var(name).map_err(|_| format!("set {name} or give --env-file"))?,
    };
    let key: Key = key.parse().map_err(|e| format!("{name}: {e}"))?;
    let keys = Keys {
        submit: Some(key),
        ..Keys::default()
    };
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, cli.port))
        .await
        .map_err(|e| format!("cannot listen on 127.0.0.1:{}: {e}", cli.port))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let client = Client::connect_with(cli.coordinators, &keys, PATIENCE)
        .await
        .map_err(|e| format!("no contact with the cluster: {e}"))?;

    let state = collect::Shared::default();
    let client = Arc::new(client);
    tokio::spawn(collect::collect(client.clone(), state.clone()));
    if let Some(path) = cli.report {
        tokio::spawn(report::tail(path, state.clone()));
    }
    println!("The cluster dashboard is at http://127.0.0.1:{port}/ (Ctrl+C stops it).");
    let site = http::Site {
        state,
        port,
        epoch: collect::now_ns(),
    };
    site.serve(client, listener).await;
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    match run(Cli::parse()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("nebula-web: {why}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_is_read_from_an_environment_file() {
        let text = "NEBULA_CLUSTER_KEY=aa\r\nNEBULA_SUBMIT_KEY=\"bb\"\r\n";
        assert_eq!(
            from_env_file(text, "NEBULA_SUBMIT_KEY").as_deref(),
            Some("bb")
        );
        assert_eq!(from_env_file(text, "NEBULA_ADMIN_KEY"), None);
    }

    #[test]
    fn the_report_gives_complete_lines_and_only_its_fields() {
        let path = std::env::temp_dir().join(format!("nebula-web-{}", std::process::id()));
        std::fs::write(&path, "{\"crate\":\"a\",\"secret\":1}\n{\"crate\":").unwrap();
        let (lines, next) = report::read(&path, 0);
        assert_eq!(lines, [serde_json::json!({"crate": "a"})]);
        std::fs::write(&path, "{\"crate\":\"b\"}\n").unwrap();
        let (lines, _) = report::read(&path, next + 100);
        assert_eq!(lines, [serde_json::json!({"crate": "b"})]);
        std::fs::remove_file(path).unwrap();
    }
}
