//! The shared cache: sccache behind `nebula-rustc`, storing in the Garnet
//! cluster of `deploy/cache` through `nebula-cache-proxy`, with the watcher
//! that promotes a replica when a primary dies. One sccache server runs
//! throughout, and nothing is restarted by hand.

use std::path::Path;
use std::time::{Duration, Instant};

use tokio::process::Command;

use crate::cluster::{ensure, Cluster, STUCK};
use crate::rustc::{project, LIBRARIES};
use crate::Result;

/// Where the proxy of this machine listens.
const PROXY: &str = "127.0.0.1:6390";
/// The longest a build may take, whatever state the cache is in. A cold build
/// of the project takes most of a minute where this was run.
const BOUNDED: Duration = Duration::from_secs(180);
/// How many builds after a change the cache has to be answering again.
const ATTEMPTS: u32 = 3;

struct Cache {
    ip: String,
    password: String,
}

impl Cache {
    /// A command that knows of the proxy and the cluster behind it.
    fn command(&self, program: &str) -> Command {
        let mut command = Command::new(program);
        let nodes: Vec<String> = (7000..7003)
            .map(|port| format!("{}:{port}", self.ip))
            .collect();
        command
            .env("NEBULA_CACHE_NODES", nodes.join(","))
            .env("NEBULA_CACHE_PASSWORD", &self.password)
            .env("NEBULA_CACHE_PROXY", PROXY)
            .env("SCCACHE_REDIS_ENDPOINT", format!("tcp://{PROXY}"))
            .env("SCCACHE_REDIS_PASSWORD", &self.password)
            .env("SCCACHE_IDLE_TIMEOUT", "0")
            .env("NEBULA_RUSTC_CACHE", "sccache")
            .kill_on_drop(true);
        command
    }

    /// Start the proxy, as the first compile of a build would.
    async fn start_proxy(&self) -> Result<()> {
        let status = self
            .command("/usr/local/bin/nebula-rustc")
            .args(["rustc", "-vV"])
            .stdout(std::process::Stdio::null())
            .status()
            .await?;
        ensure(status.success(), || {
            format!("nebula-rustc ended with {status}")
        })
    }

    /// Build the project from nothing, compiling here through sccache. The
    /// number of compiles it answered from the cache, and did not.
    async fn build(&self, root: &Path) -> Result<(u64, u64)> {
        let _ = std::fs::remove_dir_all(root.join("target"));
        let zeroed = self.command("sccache").arg("--zero-stats").output().await?;
        ensure(zeroed.status.success(), || {
            format!(
                "sccache does not answer: {}",
                String::from_utf8_lossy(&zeroed.stderr)
            )
        })?;
        let mut cargo = self.command("cargo");
        cargo
            .args(["build", "--release", "--offline", "-q", "-j", "4"])
            .current_dir(root)
            .env("CARGO_TARGET_DIR", root.join("target"))
            .env("CARGO_INCREMENTAL", "0")
            .env("RUSTC_WRAPPER", "/usr/local/bin/nebula-rustc")
            // Every crate stays here, where the cache is.
            .env("NEBULA_RUSTC_MIN_SOURCE_KB", "1000000");
        let started = Instant::now();
        let status = tokio::time::timeout(BOUNDED, cargo.status())
            .await
            .map_err(|_| format!("cargo build was not done after {BOUNDED:?}"))??;
        ensure(status.success(), || {
            format!("cargo build ended with {status}")
        })?;
        println!("      built in {:.1?}", started.elapsed());
        let out = self.command("sccache").arg("--show-stats").output().await?;
        let text = String::from_utf8_lossy(&out.stdout);
        let count = |name: &str| {
            text.lines()
                .find_map(|line| line.strip_prefix(name)?.trim().parse::<u64>().ok())
                .ok_or_else(|| format!("sccache does not say \"{name}\":\n{text}"))
        };
        Ok((count("Cache hits ")?, count("Cache misses ")?))
    }

    /// Build until the cache answers every compile, which has to happen
    /// within [`ATTEMPTS`] builds. A cache that lost its entries needs one to
    /// fill it again.
    async fn recovers(&self, root: &Path, crates: u64, after: &str) -> Result<()> {
        for _ in 0..ATTEMPTS {
            let (hits, misses) = self.build(root).await?;
            println!("      {after}: {hits} hits, {misses} misses");
            if hits >= crates && misses == 0 {
                return Ok(());
            }
        }
        Err(format!("the cache did not recover {after}").into())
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
    cache.start_proxy().await?;
    let (hits, misses) = cache.build(root).await?;
    println!("      cold: {hits} hits, {misses} misses");
    ensure(misses >= crates, || "the cache was not cold".into())?;
    let (hits, misses) = cache.build(root).await?;
    println!("      warm: {hits} hits, {misses} misses");
    ensure(hits >= crates && misses == 0, || {
        "the warm build was not answered from the cache".into()
    })?;

    // A primary dies while a build is running, and the build goes on.
    let (during, killed) = tokio::join!(cache.build(root), async {
        tokio::time::sleep(Duration::from_millis(200)).await;
        c.docker.kill("cache-node-1").await
    });
    killed?;
    let (hits, misses) = during?;
    println!("      as the primary dies: {hits} hits, {misses} misses");
    // Node 4 replicates node 1 and takes its place.
    cache.wait_role(7004, "role:master").await?;
    cache.recovers(root, crates, "after the failover").await?;

    c.docker.start("cache-node-1").await?;
    cache.wait_role(7001, "role:slave").await?;

    // With no node at all, compiles run without a cache.
    let nodes: Vec<String> = (0..6).map(|n| format!("cache-node-{n}")).collect();
    for node in &nodes {
        c.docker.kill(node).await?;
    }
    for _ in 0..2 {
        let (hits, misses) = cache.build(root).await?;
        println!("      with no cache: {hits} hits, {misses} misses");
        ensure(hits == 0, || "a dead cache answered".into())?;
    }
    for node in &nodes {
        c.docker.start(node).await?;
    }
    for port in 7000..7003 {
        cache.wait_role(port, "role:").await?;
    }
    cache.recovers(root, crates, "with the cache back").await
}
