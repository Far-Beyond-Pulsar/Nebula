//! What the command prints.

use std::fmt::Write;

use nebula_client::proto::wire::{CheckAnswer, ClusterStatus, JobState, Verdict};
use nebula_client::proto::{BuildId, EventKind, Outcome, SetInfo};
use nebula_client::Client;

use crate::{succeeded, Failure};

/// Rows under headings, in columns as wide as their widest cell.
fn table<const N: usize>(headings: [&str; N], rows: &[[String; N]]) -> String {
    let mut widths = headings.map(str::len);
    for row in rows {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = (*width).max(cell.chars().count());
        }
    }
    let mut out = String::new();
    let mut line = |cells: [&str; N]| {
        let mut text = String::new();
        for (cell, width) in cells.iter().zip(widths) {
            let _ = write!(text, "{cell:width$}  ");
        }
        out.push_str(text.trim_end());
        out.push('\n');
    };
    line(headings);
    for row in rows {
        line(row.each_ref().map(String::as_str));
    }
    out
}

fn gibibytes(bytes: u64) -> String {
    format!("{:.1}G", bytes as f64 / f64::from(1u32 << 30))
}

pub fn cluster(status: &ClusterStatus) -> String {
    let mut out = String::new();
    if let Some(cell) = &status.cell {
        let _ = writeln!(out, "cell: {cell}");
    }
    let _ = writeln!(
        out,
        "leader: {} (term {})\nplugin set: {} (signed plugins {})\nwaiting jobs: {}",
        status.leader.as_deref().unwrap_or("none"),
        status.term,
        status.set,
        if status.settings.require_signed_plugins {
            "required"
        } else {
            "not required"
        },
        status.waiting_jobs,
    );
    if !status.cells.is_empty() {
        let cells: Vec<_> = status
            .cells
            .iter()
            .map(|c| {
                [
                    c.name.clone(),
                    c.leader.clone(),
                    if c.alive { "up" } else { "down" }.into(),
                    c.agents.to_string(),
                    c.lanes.to_string(),
                    c.running.to_string(),
                    c.waiting.to_string(),
                    c.builds.to_string(),
                    c.set.to_string(),
                ]
            })
            .collect();
        out.push('\n');
        out.push_str(&table(
            [
                "CELL", "LEADER", "STATE", "AGENTS", "LANES", "RUNNING", "WAITING", "BUILDS", "SET",
            ],
            &cells,
        ));
    }
    let coordinators: Vec<_> = status
        .coordinators
        .iter()
        .map(|c| {
            [
                c.id.to_string(),
                c.addr.clone(),
                if c.alive { "alive" } else { "dead" }.into(),
            ]
        })
        .collect();
    out.push('\n');
    out.push_str(&table(["COORDINATOR", "ADDRESS", "STATE"], &coordinators));
    let agents: Vec<_> = status
        .agents
        .iter()
        .map(|a| {
            let state = match &a.sync_error {
                _ if !a.alive => "dead".into(),
                Some(error) => format!("sync failed: {error}"),
                None if a.paused => "paused".into(),
                None => "alive".into(),
            };
            [
                a.name.clone(),
                format!("{}-{}", a.os, a.arch),
                a.cpu_lanes.to_string(),
                a.gpus.len().to_string(),
                gibibytes(a.memory_bytes),
                gibibytes(a.free_memory_bytes),
                a.running.to_string(),
                a.ready_set.to_string(),
                state,
            ]
        })
        .collect();
    out.push('\n');
    out.push_str(&table(
        [
            "AGENT", "PLATFORM", "CPU", "GPU", "MEMORY", "FREE", "RUNNING", "SET", "STATE",
        ],
        &agents,
    ));
    let refused: Vec<_> = status
        .agents
        .iter()
        .flat_map(|a| {
            a.refused.iter().map(|r| {
                [
                    a.name.clone(),
                    format!("{} {}", r.id, r.version),
                    r.set.to_string(),
                    r.reason.clone(),
                ]
            })
        })
        .collect();
    if !refused.is_empty() {
        out.push('\n');
        out.push_str(&table(["AGENT", "REFUSED PLUGIN", "SET", "WHY"], &refused));
    }
    let builds: Vec<_> = status
        .builds
        .iter()
        .map(|b| {
            [
                b.build.to_string(),
                b.label.clone(),
                b.set.to_string(),
                format!("{}/{}", b.done, b.jobs),
                b.failed.to_string(),
            ]
        })
        .collect();
    out.push('\n');
    out.push_str(&table(["BUILD", "LABEL", "SET", "DONE", "FAILED"], &builds));
    out
}

pub fn plugins(set: &SetInfo) -> String {
    let rows: Vec<_> = set
        .plugins
        .iter()
        .map(|plugin| {
            let builders: Vec<_> = plugin
                .builders
                .iter()
                .map(|info| format!("{}@{}", info.builder.id, info.builder.version))
                .collect();
            let mut platforms: Vec<_> = plugin.files.iter().map(|f| f.platform.as_str()).collect();
            platforms.sort_unstable();
            platforms.dedup();
            let signed = plugin.files.iter().all(|file| file.signature.is_some());
            [
                plugin.id.clone(),
                plugin.version.clone(),
                plugin.host_version.clone(),
                if signed { "yes" } else { "no" }.into(),
                platforms.join(","),
                builders.join(","),
            ]
        })
        .collect();
    format!(
        "plugin set: {} (signed plugins {})\n{}",
        set.number,
        if set.settings.require_signed_plugins {
            "required"
        } else {
            "not required"
        },
        table(
            [
                "PLUGIN",
                "VERSION",
                "HOST",
                "SIGNED",
                "PLATFORMS",
                "BUILDERS"
            ],
            &rows
        )
    )
}

pub fn check(answer: &CheckAnswer) -> String {
    let (verdict, reasons) = match &answer.verdict {
        Verdict::WillRun => ("will run", &[][..]),
        Verdict::Slowly(reasons) => ("will run slowly", &reasons[..]),
        Verdict::WillNot(reasons) => ("will not run", &reasons[..]),
    };
    let mut out = format!("{verdict} (plugin set {})\n", answer.set);
    for reason in reasons {
        let _ = writeln!(out, "  {reason}");
    }
    for mismatch in &answer.mismatches {
        let _ = writeln!(out, "  {mismatch}");
    }
    out
}

fn outcome(outcome: &Outcome) -> String {
    match outcome {
        Outcome::Succeeded => "succeeded".into(),
        Outcome::Cached => "cached".into(),
        Outcome::Failed(why) => format!("failed: {why}"),
        Outcome::Skipped => "skipped".into(),
    }
}

/// Print a build's events until it is finished, then each job's output. Jobs
/// are called by `names`, by their titles when there are none, and by number
/// past their end. Returns whether every job succeeded.
pub async fn follow(client: &Client, build: BuildId, names: &[String]) -> Result<bool, Failure> {
    let titles;
    let names = if names.is_empty() {
        titles = client.status(build).await?.titles;
        &titles
    } else {
        names
    };
    let name = |job: usize| names.get(job).cloned().unwrap_or_else(|| job.to_string());
    let mut machines: Vec<String> = Vec::new();
    let mut events = client.follow(build);
    while let Some(event) = events.next().await? {
        let what = match event.kind {
            EventKind::Started {
                machine,
                lane,
                index,
            } => {
                let machine = machine.0 as usize;
                if machine >= machines.len() {
                    machines = client.status(build).await?.machines;
                }
                let machine = machines
                    .get(machine)
                    .cloned()
                    .unwrap_or_else(|| format!("machine {machine}"));
                format!("started on {machine} {} {index}", lane.label())
            }
            EventKind::Step(step) => step.name().into(),
            EventKind::Log(line) => format!("log {line}"),
            EventKind::Finished(ended) => outcome(&ended),
        };
        println!("job {}: {what}", name(event.job.0 as usize));
    }
    let status = client.status(build).await?;
    for (job, state) in status.jobs.iter().enumerate() {
        if let JobState::Done {
            output: Some(blob), ..
        } = state
        {
            println!("job {}: output {blob}", name(job));
        }
    }
    let success = succeeded(&status.jobs);
    println!(
        "build {build}: {}",
        if success { "succeeded" } else { "failed" }
    );
    Ok(success)
}
