//! A Rust project compiled with `cargo` and `nebula-rustc` while agents die.
//! This container and the agents run the same image, so the same compiler.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use nebula_client::proto::BuildId;

use crate::cluster::{ensure, Cluster, STUCK};
use crate::Result;

pub const LIBRARIES: u64 = 8;
const FUNCTIONS: u64 = 600;

/// What function `f` of library `l` adds.
fn constant(l: u64, f: u64) -> u64 {
    l * 1000 + f
}

/// Libraries that do not use each other, one that uses them all, and a program
/// that prints a sum of everything.
pub fn project(root: &Path) -> Result<u64> {
    let write = |path: &str, text: String| -> Result<()> {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().ok_or("no folder")?)?;
        Ok(std::fs::write(path, text)?)
    };
    let manifest = |name: &str, deps: &[String]| {
        let mut text = format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n"
        );
        for dep in deps {
            let _ = writeln!(text, "{dep} = {{ path = \"../{dep}\" }}");
        }
        text
    };
    let mut sum = 0;
    let mut names = Vec::new();
    for l in 0..LIBRARIES {
        let name = format!("part{l}");
        let mut code = String::new();
        for f in 0..FUNCTIONS {
            let c = constant(l, f);
            let _ = write!(
                code,
                "#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]\n\
                 pub struct S{f} {{ pub a: u64, pub b: String, pub c: Vec<u32> }}\n\
                 pub fn f{f}(x: u64) -> u64 {{\n\
                 \x20   let s = S{f} {{ a: x.wrapping_add({c}), b: format!(\"{{x}}\"), c: (0..4).map(|i| i * 2).collect() }};\n\
                 \x20   let t = s.clone();\n\
                 \x20   if s == t {{ t.a }} else {{ 0 }}\n\
                 }}\n"
            );
            sum += c;
        }
        code.push_str("pub fn all(x: u64) -> u64 {\n    let mut sum = 0u64;\n");
        for f in 0..FUNCTIONS {
            let _ = writeln!(code, "    sum = sum.wrapping_add(f{f}(x));");
        }
        code.push_str("    sum\n}\n");
        write(&format!("{name}/Cargo.toml"), manifest(&name, &[]))?;
        write(&format!("{name}/src/lib.rs"), code)?;
        names.push(name);
    }
    let parts: Vec<String> = names.iter().map(|n| format!("{n}::all(x)")).collect();
    write("whole/Cargo.toml", manifest("whole", &names))?;
    write(
        "whole/src/lib.rs",
        format!(
            "pub fn all(x: u64) -> u64 {{\n    {}\n}}\n",
            parts.join(" + ")
        ),
    )?;
    write("app/Cargo.toml", manifest("app", &["whole".into()]))?;
    write(
        "app/src/main.rs",
        "fn main() {\n    println!(\"{}\", whole::all(0));\n}\n".into(),
    )?;
    let members: Vec<String> = names
        .iter()
        .map(String::as_str)
        .chain(["whole", "app"])
        .map(|n| format!("\"{n}\""))
        .collect();
    write(
        "Cargo.toml",
        format!(
            "[workspace]\nresolver = \"2\"\nmembers = [{}]\n",
            members.join(", ")
        ),
    )?;
    Ok(sum)
}

/// Kill an agent that is compiling, `kills` times, restarting each one later.
async fn kill_compilers(c: &Cluster, kills: usize) -> Result<usize> {
    let mut done = 0;
    let mut dead: Option<String> = None;
    let start = Instant::now();
    while done < kills && start.elapsed() < STUCK {
        let status = c.status().await?;
        let busy = status.agents.iter().find(|a| a.running > 0);
        if let Some(agent) = busy {
            let name = agent.name.clone();
            if let Some(old) = dead.take() {
                c.docker.restore(&old).await?;
            }
            c.docker.kill(&name).await?;
            dead = Some(name);
            done += 1;
            // Until the cluster has noticed and given the jobs out again.
            tokio::time::sleep(Duration::from_secs(7)).await;
        } else {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    if let Some(old) = dead {
        c.docker.restore(&old).await?;
    }
    Ok(done)
}

pub async fn run(c: &Cluster) -> Result<()> {
    let root = PathBuf::from("/tmp/nebula-project");
    let _ = std::fs::remove_dir_all(&root);
    let sum = project(&root)?;
    let log = root.join("nebula.log");
    let before: BTreeSet<BuildId> = c.status().await?.builds.iter().map(|b| b.build).collect();

    let mut cargo = tokio::process::Command::new("cargo");
    cargo
        .args(["build", "--release", "--offline", "-j", "4"])
        .current_dir(&root)
        .env("RUSTC_WRAPPER", "/usr/local/bin/nebula-rustc")
        .env("NEBULA_RUSTC_MIN_SOURCE_KB", "0")
        .env("NEBULA_RUSTC_QUEUE_MS", "60000")
        .env("NEBULA_RUSTC_LOG", &log)
        .env("CARGO_TARGET_DIR", root.join("target"))
        .kill_on_drop(true);
    let mut child = cargo.spawn()?;
    let building =
        async { Ok::<_, crate::Error>(tokio::time::timeout(2 * STUCK, child.wait()).await??) };
    let (status, killed) = tokio::join!(building, kill_compilers(c, 2));
    let status = status?;
    let killed = killed?;
    ensure(status.success(), || {
        format!("cargo build ended with {status}")
    })?;
    ensure(killed > 0, || "no agent was seen compiling".into())?;

    let out = tokio::process::Command::new(root.join("target/release/app"))
        .output()
        .await?;
    let printed = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    ensure(printed == sum.to_string(), || {
        format!("the program printed {printed:?}, not {sum}")
    })?;

    let text = std::fs::read_to_string(&log)?;
    println!("{}", text.trim_end());
    let remote = text.matches("compiled on the cluster").count() as u64;
    ensure(remote == LIBRARIES + 1, || {
        format!(
            "{remote} of {} libraries were compiled on the cluster",
            LIBRARIES + 1
        )
    })?;

    let mut starts: HashMap<BuildId, u32> = HashMap::new();
    for build in c.status().await?.builds {
        if !before.contains(&build.build) {
            let followed = c.follow(build.build).await?;
            starts.insert(build.build, followed.starts.values().sum());
        }
    }
    let again = starts.values().filter(|&&n| n > 1).count();
    println!("      {killed} agents killed; {again} compiles started more than once");
    ensure(again > 0, || "no compile was moved to another agent".into())
}
