//! The shared cache: sccache behind `nebula-rustc`, storing in the Garnet
//! cluster of `deploy/cache`, whose watcher promotes a replica when a primary
//! dies.

use std::path::Path;
use std::time::{Duration, Instant};

use tokio::process::Command;

use crate::cluster::{ensure, Cluster, STUCK};
use crate::rustc::{project, LIBRARIES};
use crate::Result;

struct Cache {
    ip: String,
    password: String,
}

impl Cache {
    fn sccache(&self, args: &[&str]) -> Command {
        let mut command = Command::new("sccache");
        let nodes: Vec<String> = (7000..7003)
            .map(|port| format!("redis://{}:{port}", self.ip))
            .collect();
        command
            .args(args)
            .env("SCCACHE_REDIS_CLUSTER_ENDPOINTS", nodes.join(","))
            .env("SCCACHE_REDIS_PASSWORD", &self.password);
        command
    }

    /// Build the project from nothing, compiling here through sccache. The
    /// number of compiles it answered from the cache, and did not.
    async fn build(&self, root: &Path) -> Result<(u64, u64)> {
        let _ = std::fs::remove_dir_all(root.join("target"));
        // The server holds its connections and counts, so each round has one
        // of its own.
        let _ = self.sccache(&["--stop-server"]).output().await?;
        let started = self.sccache(&["--start-server"]).output().await?;
        ensure(started.status.success(), || {
            format!(
                "sccache did not start: {}",
                String::from_utf8_lossy(&started.stderr)
            )
        })?;
        let mut cargo = Command::new("cargo");
        cargo
            .args(["build", "--release", "--offline", "-q", "-j", "4"])
            .current_dir(root)
            .env("CARGO_TARGET_DIR", root.join("target"))
            .env("CARGO_INCREMENTAL", "0")
            .env("RUSTC_WRAPPER", "/usr/local/bin/nebula-rustc")
            .env("NEBULA_RUSTC_CACHE", "sccache")
            // Every crate stays here, where the cache is.
            .env("NEBULA_RUSTC_MIN_SOURCE_KB", "1000000")
            .kill_on_drop(true);
        let status = tokio::time::timeout(STUCK, cargo.status()).await??;
        ensure(status.success(), || {
            format!("cargo build ended with {status}")
        })?;
        let out = self.sccache(&["--show-stats"]).output().await?;
        let text = String::from_utf8_lossy(&out.stdout);
        let count = |name: &str| {
            text.lines()
                .find_map(|line| line.strip_prefix(name)?.trim().parse::<u64>().ok())
                .ok_or_else(|| format!("sccache does not say \"{name}\":\n{text}"))
        };
        Ok((count("Cache hits ")?, count("Cache misses ")?))
    }

    /// What `INFO REPLICATION` says of the node on `port`.
    async fn role(&self, port: u16) -> Result<String> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect((self.ip.as_str(), port)).await?;
        let mut request = String::new();
        for words in [&["AUTH", &self.password][..], &["INFO", "REPLICATION"]] {
            request.push_str(&format!("*{}\r\n", words.len()));
            for word in words {
                request.push_str(&format!("${}\r\n{word}\r\n", word.len()));
            }
        }
        stream.write_all(request.as_bytes()).await?;
        let mut reply = Vec::new();
        let read = async {
            let mut part = [0; 4096];
            // Both answers: the second says the role.
            while !reply.windows(5).any(|w| w == b"role:") {
                let n = stream.read(&mut part).await?;
                if n == 0 {
                    break;
                }
                reply.extend_from_slice(&part[..n]);
            }
            std::io::Result::Ok(())
        };
        tokio::time::timeout(Duration::from_secs(5), read).await??;
        Ok(String::from_utf8_lossy(&reply).into_owned())
    }

    async fn wait_role(&self, port: u16, role: &str) -> Result<()> {
        let start = Instant::now();
        loop {
            let said = self.role(port).await;
            if said.as_ref().is_ok_and(|s| s.contains(role)) {
                println!(
                    "      node on {port} says {role} after {:.1?}",
                    start.elapsed()
                );
                return Ok(());
            }
            ensure(start.elapsed() < STUCK, || {
                format!("the node on {port} never said {role}: {said:?}")
            })?;
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
}

pub async fn run(c: &Cluster) -> Result<()> {
    let cache = Cache {
        ip: std::env::var("NEBULA_TEST_CACHE_IP")?,
        password: std::env::var("NEBULA_TEST_CACHE_PASSWORD")?,
    };
    let root = Path::new("/tmp/nebula-cached");
    let _ = std::fs::remove_dir_all(root);
    project(root)?;
    // A cache that is new: the entries of an earlier run would be hits.
    let crates = LIBRARIES + 1;
    let (hits, misses) = cache.build(root).await?;
    println!("      cold: {hits} hits, {misses} misses");
    ensure(misses >= crates, || "the cache was not cold".into())?;
    let (hits, misses) = cache.build(root).await?;
    println!("      warm: {hits} hits, {misses} misses");
    ensure(hits >= crates && misses == 0, || {
        "the warm build was not answered from the cache".into()
    })?;

    c.docker.kill("cache-node-1").await?;
    // Node 4 replicates node 1 and takes its place.
    cache.wait_role(7004, "role:master").await?;
    let (hits, misses) = cache.build(root).await?;
    println!("      after the failover: {hits} hits, {misses} misses");
    ensure(hits >= crates && misses == 0, || {
        "entries were lost with the primary".into()
    })?;

    c.docker.start("cache-node-1").await?;
    cache.wait_role(7001, "role:slave").await?;
    let _ = cache.sccache(&["--stop-server"]).output().await?;
    Ok(())
}
