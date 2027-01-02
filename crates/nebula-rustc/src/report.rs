//! One JSON line for each compile, so that the editor can show every crate of a
//! build with where it ran and why: `crate`, `package`, `version`, `place`
//! ("cluster" or "pc"), `machine`, `code`, `why`, `exit` (what cargo got),
//! `start_ms`, `end_ms`.

use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

use nebula_proto::wire::CompileNote;
use nebula_proto::BuildId;

use crate::config::Config;
use crate::remote;

/// The report is started again when it passes this size.
const MAX_REPORT: u64 = 16 << 20;

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

pub fn cluster(config: &Config, name: &str, start_ms: u64, machine: Option<&str>) {
    write(config, name, start_ms, "cluster", machine, "", "", 0);
}

/// A compile that ended in an error without being done on this machine.
pub fn failed(config: &Config, name: &str, start_ms: u64, code: &str, why: &str, exit: i32) {
    write(config, name, start_ms, "cluster", None, code, why, exit);
}

pub fn local(config: &Config, name: &str, start_ms: u64, code: &str, why: &str, exit: i32) {
    write(config, name, start_ms, "pc", None, code, why, exit);
}

/// A compile the cluster did after some of its tries had failed: the cluster is
/// told which builds those were, so that a viewer does not show them as
/// compiles that never succeeded. Only a note: the report gets its usual line
/// for the compile, and an editor reads a code there as a failure.
pub fn retried(config: &Config, name: &str, start_ms: u64, failed: &[(BuildId, String)]) {
    tell(
        config,
        CompileNote {
            name: name.into(),
            place: "cluster".into(),
            code: "retried".into(),
            why: tries(failed),
            exit: Some(0),
            start_ms,
            end_ms: now_ms(),
            ..CompileNote::default()
        },
    );
}

/// Why the first try failed, then the builds of all that did, on a line of
/// their own. The cluster cuts a note at 2000 bytes, so the reason is cut
/// first.
fn tries(failed: &[(BuildId, String)]) -> String {
    let why = failed.first().map_or("", |(_, why)| why);
    let mut end = why.len().min(1000);
    while !why.is_char_boundary(end) {
        end -= 1;
    }
    let why = &why[..end];
    let builds: Vec<String> = failed.iter().map(|(build, _)| build.to_string()).collect();
    format!("{why}\nFailed builds: {}", builds.join(" "))
}

/// Tell the cluster of a compile: what no agent's lane history says. The
/// machine and the crate's package are filled in here.
fn tell(config: &Config, note: CompileNote) {
    if config.coordinators.is_empty() {
        return;
    }
    let cargo = |name: &str| std::env::var(name).unwrap_or_default();
    remote::note(
        config,
        CompileNote {
            host: cargo(if cfg!(windows) {
                "COMPUTERNAME"
            } else {
                "HOSTNAME"
            }),
            package: cargo("CARGO_PKG_NAME"),
            version: cargo("CARGO_PKG_VERSION"),
            ..note
        },
    );
}

fn write(
    config: &Config,
    name: &str,
    start_ms: u64,
    place: &str,
    machine: Option<&str>,
    code: &str,
    why: &str,
    exit: i32,
) {
    let end_ms = now_ms();
    // What an agent did is in the cluster's lane history; the rest is told.
    if !code.is_empty() && code != "no-cluster" {
        tell(
            config,
            CompileNote {
                name: name.into(),
                place: place.into(),
                code: code.into(),
                why: why.into(),
                exit: Some(exit),
                start_ms,
                end_ms,
                ..CompileNote::default()
            },
        );
    }
    let Some(path) = &config.report else { return };
    let line = serde_json::json!({
        "crate": name,
        "package": std::env::var("CARGO_PKG_NAME").ok(),
        "version": std::env::var("CARGO_PKG_VERSION").ok(),
        "place": place,
        "machine": machine,
        "code": code,
        "why": why,
        "exit": exit,
        "start_ms": start_ms,
        "end_ms": end_ms,
    });
    let full = std::fs::metadata(path).is_ok_and(|m| m.len() > MAX_REPORT);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(!full)
        .truncate(full)
        .open(path);
    if let Ok(mut file) = file {
        // One write, so that compiles running at once do not mix their lines.
        let _ = file.write_all(format!("{line}\n").as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_retried_compile_names_the_builds_that_failed() {
        let (a, b) = (BuildId::new(), BuildId::new());
        let long = "é".repeat(5000);
        let said = tries(&[(a, long), (b, "the job failed: gone".into())]);
        let (why, builds) = said.split_once("\nFailed builds: ").unwrap();
        assert_eq!(why.len(), 1000);
        assert_eq!(builds, format!("{a} {b}"));
        assert!(said.len() < 2000);
    }
}
