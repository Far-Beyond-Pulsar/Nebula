//! The cluster test. It runs in a container of the compose project in
//! `deploy/cluster`, beside the coordinators and agents it kills.
//!
//! `NEBULA_TEST_ONLY` runs the scenarios whose names hold one of the words in
//! it, `NEBULA_TEST_SEED` chooses what the random killer does, and
//! `NEBULA_TEST_BUILDS` how many builds run under it.

mod cache;
mod cells;
mod cluster;
mod docker;
mod rustc;
mod scenarios;

use std::process::ExitCode;
use std::time::{Duration, Instant};

use nebula_client::{sign, Client, Key, Keys};

use crate::cluster::Cluster;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;

fn list(name: &str) -> Result<Vec<String>> {
    Ok(std::env::var(name)
        .map_err(|_| format!("{name} is not set"))?
        .split(',')
        .map(str::to_owned)
        .collect())
}

/// The key the test signs plugins with.
fn signing() -> Result<sign::Private> {
    let secret: Key = std::env::var("NEBULA_PLUGIN_SIGN_SECRET")?.parse()?;
    Ok(sign::Private::new(&secret))
}

async fn open() -> Result<Cluster> {
    let keys = Keys::from_env()?;
    let addrs = list("NEBULA_COORDINATORS")?;
    let docker = docker::Docker::open().await?;
    let client = Client::connect_with(addrs.clone(), &keys, Duration::from_secs(60)).await?;
    Ok(Cluster {
        docker,
        coordinators: addrs.iter().map(|a| cluster::service(a)).collect(),
        agents: list("NEBULA_TEST_AGENTS")?,
        client,
        addrs,
        keys,
        signing: signing()?,
    })
}

/// Wait for every agent, then give the cluster its plugin.
async fn prepare(cluster: &Cluster) -> Result<()> {
    let start = Instant::now();
    while cluster.status().await?.agents.len() < cluster.agents.len() {
        cluster::ensure(start.elapsed() < cluster::STUCK, || {
            "the agents did not all join".into()
        })?;
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    cluster.reset_plugins().await?;
    cluster.healthy().await
}

async fn run() -> Result<bool> {
    let cluster = open().await?;
    prepare(&cluster).await?;
    let only: Vec<String> = std::env::var("NEBULA_TEST_ONLY")
        .unwrap_or_default()
        .split(',')
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect();
    let mut results = Vec::new();
    for (name, what) in scenarios::NAMES {
        if !only.is_empty() && !only.iter().any(|w| name.contains(w.as_str())) {
            continue;
        }
        // Only with compose.cache.yaml is there a cache to test.
        if name == "cache" && std::env::var_os("NEBULA_TEST_CACHE_IP").is_none() {
            continue;
        }
        // And only with compose.cells.yaml a large cluster.
        if name == "cells" && std::env::var_os("NEBULA_TEST_CELLS_ROOT").is_none() {
            continue;
        }
        println!("\n=== {name}: {what}");
        let start = Instant::now();
        let mut result = cluster.healthy().await;
        if result.is_ok() {
            result = cluster.reset_plugins().await;
        }
        if result.is_ok() {
            result = cluster.healthy().await;
        }
        if result.is_ok() {
            result = scenarios::run(name, &cluster).await;
        }
        let took = start.elapsed();
        match &result {
            Ok(()) => println!("PASS {name} ({took:.1?})"),
            Err(error) => {
                println!("FAIL {name} ({took:.1?}): {error}");
                for service in cluster.coordinators.iter().chain(&cluster.agents) {
                    println!("--- last lines of {service}");
                    println!("{}", cluster.docker.logs(service, 15).await?);
                }
            }
        }
        results.push((name, result, took));
    }
    println!("\n=== Results");
    for (name, result, took) in &results {
        match result {
            Ok(()) => println!("PASS {name:24} {took:>8.1?}"),
            Err(error) => println!("FAIL {name:24} {took:>8.1?}  {error}"),
        }
    }
    let failed = results.iter().filter(|r| r.1.is_err()).count();
    println!(
        "{} passed, {failed} failed of {} scenarios",
        results.len() - failed,
        results.len()
    );
    Ok(failed == 0 && !results.is_empty())
}

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            println!("FAIL the cluster test could not run: {error}");
            ExitCode::from(2)
        }
    }
}
