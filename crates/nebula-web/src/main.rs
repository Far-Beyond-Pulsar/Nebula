//! `nebula-web`: the cluster dashboard as a page in a browser.
//!
//! It reads the cluster with the submit key and serves 127.0.0.1 unless told
//! otherwise. The key is read from the environment or from an environment file,
//! and is never sent to the browser or printed.

use std::net::{IpAddr, Ipv4Addr};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use nebula_client::Key;
use nebula_web::{Access, Dashboard};
use tokio::net::TcpListener;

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
    /// A file with a `NEBULA_SUBMIT_KEY=...` line, such as `cluster.env`, and
    /// perhaps a `NEBULA_VIEW_KEY=...` one. Without it the variables are read
    /// from the environment.
    #[arg(long)]
    env_file: Option<PathBuf>,
    /// The file `nebula-rustc` writes its report to (`NEBULA_RUSTC_REPORT`), to
    /// show the compiles that stayed on this machine.
    #[arg(long)]
    report: Option<PathBuf>,
    /// The address to listen on. Other machines need the view key.
    #[arg(long, default_value_t = IpAddr::V4(Ipv4Addr::LOCALHOST))]
    bind: IpAddr,
    /// The port.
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
    let text = match &cli.env_file {
        Some(path) => {
            Some(std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?)
        }
        None => None,
    };
    let value = |name: &str| match &text {
        Some(text) => from_env_file(text, name),
        None => std::env::var(name).ok(),
    };
    let name = "NEBULA_SUBMIT_KEY";
    let submit: Key = value(name)
        .ok_or_else(|| match &cli.env_file {
            Some(path) => format!("no {name} in {}", path.display()),
            None => format!("set {name} or give --env-file"),
        })?
        .parse()
        .map_err(|e| format!("{name}: {e}"))?;
    let access = Access {
        view_key: value("NEBULA_VIEW_KEY").filter(|key| !key.is_empty()),
        published_locally: false,
    };
    let listener = TcpListener::bind((cli.bind, cli.port))
        .await
        .map_err(|e| format!("cannot listen on {}:{}: {e}", cli.bind, cli.port))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    println!("The cluster dashboard is at http://127.0.0.1:{port}/ (Ctrl+C stops it).");
    let dashboard = Dashboard {
        coordinators: cli.coordinators,
        submit,
        report: cli.report,
        access,
    };
    dashboard.serve(listener).await;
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
}
