//! What the wrapper is told, all through the environment, since cargo gives a
//! wrapper no arguments of its own.

use std::path::PathBuf;
use std::time::Duration;

use nebula_net::Key;
use nebula_proto::wire::Policy;

#[derive(Clone, Debug)]
pub struct Config {
    /// `NEBULA_COORDINATORS`: addresses, separated by commas. Without it
    /// everything is compiled here.
    pub coordinators: Vec<String>,
    /// `NEBULA_SUBMIT_KEY`.
    pub submit_key: Option<Key>,
    /// `NEBULA_RUSTC_MIN_SOURCE_KB`: a crate with less Rust than this is
    /// compiled here.
    pub min_source_bytes: u64,
    /// `NEBULA_RUSTC_MAX_INPUT_MB`: a compile that reads more than this is not
    /// sent.
    pub max_input_bytes: u64,
    /// `NEBULA_RUSTC_QUEUE_MS`: how long to wait for an agent to take the job.
    pub queue: Duration,
    /// `NEBULA_RUSTC_TIMEOUT_MS`: how long the job may then take.
    pub run: Duration,
    /// `NEBULA_RUSTC_CACHE`: a program that compiles here are run through,
    /// as `sccache rustc ...`.
    pub cache: Option<PathBuf>,
    /// `NEBULA_CACHE_PROXY`: where the cache proxy of this machine listens.
    /// Set when `NEBULA_CACHE_NODES` names the cluster of the shared cache, and
    /// then a proxy is started if none listens.
    pub proxy: Option<String>,
    /// `NEBULA_RUSTC_LOG`: the file that says why each compile ran where it
    /// did.
    pub log: Option<PathBuf>,
    /// `NEBULA_RUSTC_REPORT`: a file that gets one JSON line for each compile,
    /// for the editor: where it ran and why.
    pub report: Option<PathBuf>,
    /// `NEBULA_RUSTC_LINK=0` compiles programs, build scripts and proc macros
    /// here.
    pub link: bool,
    /// `NEBULA_RUSTC_TRIES`: how many times a compile is tried on the cluster.
    pub tries: u32,
    /// `NEBULA_RUSTC_REQUIRE=1`: a compile the cluster does not do fails,
    /// instead of running here.
    pub require: bool,
    /// `NEBULA_MACHINES` and `NEBULA_EXCLUDE_MACHINES` (names, separated by
    /// commas), `NEBULA_PRIORITY`, and `NEBULA_CACHE=0` to use no kept result.
    pub policy: Policy,
}

impl Config {
    pub fn from_env() -> Self {
        Self::read(|name| std::env::var(name).ok())
    }

    fn read(var: impl Fn(&str) -> Option<String>) -> Self {
        let number = |name: &str, default: u64| {
            var(name)
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(default)
        };
        let names = |name: &str| -> Vec<String> {
            var(name)
                .unwrap_or_default()
                .split(',')
                .map(str::trim)
                .filter(|a| !a.is_empty())
                .map(str::to_owned)
                .collect()
        };
        Self {
            coordinators: var("NEBULA_COORDINATORS")
                .unwrap_or_default()
                .split(',')
                .map(str::trim)
                .filter(|a| !a.is_empty())
                .map(str::to_owned)
                .collect(),
            submit_key: var("NEBULA_SUBMIT_KEY").and_then(|k| k.parse().ok()),
            min_source_bytes: number("NEBULA_RUSTC_MIN_SOURCE_KB", 0) * 1024,
            max_input_bytes: number("NEBULA_RUSTC_MAX_INPUT_MB", 16_384) << 20,
            queue: Duration::from_millis(number("NEBULA_RUSTC_QUEUE_MS", 600_000)),
            run: Duration::from_millis(number("NEBULA_RUSTC_TIMEOUT_MS", 3_600_000)),
            cache: var("NEBULA_RUSTC_CACHE")
                .filter(|c| !c.is_empty())
                .map(PathBuf::from),
            proxy: var("NEBULA_CACHE_NODES")
                .filter(|n| !n.is_empty())
                .map(|_| var("NEBULA_CACHE_PROXY").unwrap_or_else(|| "127.0.0.1:6390".into())),
            log: var("NEBULA_RUSTC_LOG").map(PathBuf::from),
            report: var("NEBULA_RUSTC_REPORT").map(PathBuf::from),
            link: var("NEBULA_RUSTC_LINK").is_none_or(|v| v.trim() != "0"),
            tries: number("NEBULA_RUSTC_TRIES", 3).clamp(1, 20) as u32,
            require: var("NEBULA_RUSTC_REQUIRE").is_some_and(|v| v.trim() == "1"),
            policy: Policy {
                only: names("NEBULA_MACHINES"),
                never: names("NEBULA_EXCLUDE_MACHINES"),
                priority: var("NEBULA_PRIORITY")
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(0),
                fresh: var("NEBULA_CACHE").is_some_and(|v| v.trim() == "0"),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_come_from_variables() {
        let c = Config::read(|name| match name {
            "NEBULA_COORDINATORS" => Some("a:1, b:2,".into()),
            "NEBULA_RUSTC_MIN_SOURCE_KB" => Some("1".into()),
            _ => None,
        });
        assert_eq!(c.coordinators, ["a:1", "b:2"]);
        assert_eq!(c.min_source_bytes, 1024);
        assert_eq!(c.queue, Duration::from_secs(600));
        assert!(c.submit_key.is_none() && c.log.is_none() && c.cache.is_none());
        assert_eq!(c.proxy, None);
        let c = Config::read(|name| (name == "NEBULA_CACHE_NODES").then(|| "a:1".into()));
        assert_eq!(c.proxy.as_deref(), Some("127.0.0.1:6390"));
    }
}
