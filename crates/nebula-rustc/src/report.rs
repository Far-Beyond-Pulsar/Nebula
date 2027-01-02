//! One JSON line for each compile, so that the editor can show every crate of a
//! build with where it ran and why: `crate`, `package`, `version`, `place`
//! ("cluster" or "pc"), `machine`, `code`, `why`, `exit` (what cargo got),
//! and for what the cluster did `cached` and `changed` (how the inputs differ
//! from the last time),
//! `start_ms`, `end_ms`.

use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

use nebula_proto::wire::CompileNote;

use crate::config::Config;
use crate::inputs;
use crate::manifest::Manifest;
use crate::remote;

/// The report is started again when it passes this size.
const MAX_REPORT: u64 = 16 << 20;

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// `unit` tells this compile from the crate's others, and `machine` is `None`
/// for a result the cluster had kept.
pub fn cluster(
    config: &Config,
    name: &str,
    start_ms: u64,
    machine: Option<&str>,
    unit: &str,
    manifest: &Manifest,
) {
    let changed = config
        .report
        .as_deref()
        .map(|report| inputs::changed(report, unit, manifest));
    let cache = changed.map(|changed| (machine.is_none(), changed));
    write(config, name, start_ms, "cluster", machine, "", "", 0, cache);
}

/// A compile that ended in an error without being done on this machine.
pub fn failed(config: &Config, name: &str, start_ms: u64, code: &str, why: &str, exit: i32) {
    write(
        config, name, start_ms, "cluster", None, code, why, exit, None,
    );
}

pub fn local(config: &Config, name: &str, start_ms: u64, code: &str, why: &str, exit: i32) {
    write(config, name, start_ms, "pc", None, code, why, exit, None);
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
    cache: Option<(bool, String)>,
) {
    let cargo = |name: &str| std::env::var(name).unwrap_or_default();
    let end_ms = now_ms();
    // What an agent did is in the cluster's lane history; the rest is told.
    if !code.is_empty() && code != "no-cluster" && !config.coordinators.is_empty() {
        let host = cargo(if cfg!(windows) {
            "COMPUTERNAME"
        } else {
            "HOSTNAME"
        });
        remote::note(
            config,
            CompileNote {
                host,
                package: cargo("CARGO_PKG_NAME"),
                version: cargo("CARGO_PKG_VERSION"),
                name: name.into(),
                place: place.into(),
                code: code.into(),
                why: why.into(),
                exit: Some(exit),
                start_ms,
                end_ms,
            },
        );
    }
    let Some(path) = &config.report else { return };
    let mut line = serde_json::json!({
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
    if let Some((cached, changed)) = cache {
        line["cached"] = cached.into();
        line["changed"] = changed.into();
    }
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
