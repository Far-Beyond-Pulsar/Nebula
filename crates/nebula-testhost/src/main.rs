//! A builder host with pretend builders, for testing a cluster without the
//! engine. It speaks [`nebula_proto::host`] on its standard input and output.
//!
//! It offers exactly what the plugin files in `--plugin-dir` list, so that a
//! cluster has to sync them before anything runs. A plugin file is JSON:
//!
//! ```json
//! { "builders": [ { "id": "test.echo", "version": 1 } ] }
//! ```
//!
//! Its name does not matter, and files that are not such a list are left
//! alone. What a builder does follows from its id:
//!
//! - `test.echo`: the output is the input followed by the needed outputs.
//! - `test.sleep`: the input is a number of milliseconds to sleep, logging as
//!   it goes. The output is the input.
//! - `test.burn`: keeps one processor busy for that many milliseconds. The
//!   output is the input.
//! - `test.gpu`: like `test.sleep`, on a GPU lane, logging the card's number.
//! - `test.fail`: fails, with the input as the message.
//! - `test.crash`: writes the input to standard error and aborts.
//!
//! The host's version is `--host-version`, or `NEBULA_TESTHOST_VERSION` (the
//! agent passes only `--plugin-dir`), or "testhost-1".

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use nebula_proto::host::{read_frame, write_frame, HostReply, HostRequest};
use nebula_proto::{BuilderInfo, BuilderRef, LaneKind};
use serde::Deserialize;

#[derive(Deserialize)]
struct Manifest {
    builders: Vec<Listed>,
}

#[derive(Deserialize)]
struct Listed {
    id: String,
    version: u32,
}

/// The lane of each builder this program can pretend to be.
fn lane(id: &str) -> Option<LaneKind> {
    match id {
        "test.echo" | "test.sleep" | "test.burn" | "test.fail" | "test.crash" => {
            Some(LaneKind::Cpu)
        }
        "test.gpu" => Some(LaneKind::Gpu),
        _ => None,
    }
}

/// The builders listed by the plugin files in `dir`.
fn offered(dir: &Path) -> io::Result<Vec<BuilderInfo>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<io::Result<_>>()?;
    files.sort();
    let mut builders = Vec::new();
    for file in files {
        let text = std::fs::read(&file)?;
        let Ok(manifest) = serde_json::from_slice::<Manifest>(&text) else {
            eprintln!("testhost: {} is not a plugin file", file.display());
            continue;
        };
        let plugin = file
            .file_stem()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        for Listed { id, version } in manifest.builders {
            match lane(&id) {
                Some(lane) => builders.push(BuilderInfo {
                    builder: BuilderRef { id, version },
                    plugin: plugin.clone(),
                    lane,
                }),
                None => eprintln!("testhost: there is no builder {id}"),
            }
        }
    }
    Ok(builders)
}

fn reply(to: &mut impl Write, reply: &HostReply) -> io::Result<()> {
    let body = bincode::serde::encode_to_vec(reply, bincode::config::standard())
        .map_err(io::Error::other)?;
    write_frame(to, &body)
}

fn log(to: &mut impl Write, line: String) -> io::Result<()> {
    reply(to, &HostReply::Log(line))
}

fn milliseconds(input: &[u8]) -> Result<u64, String> {
    String::from_utf8_lossy(input)
        .trim()
        .parse()
        .map_err(|_| "the input is not a number of milliseconds".into())
}

/// Sleep in four parts, saying how far it is.
fn sleep(to: &mut impl Write, ms: u64) -> io::Result<()> {
    for part in 1..=4 {
        std::thread::sleep(Duration::from_millis(ms / 4 + u64::from(part <= ms % 4)));
        log(to, format!("slept {}%", part * 25))?;
    }
    Ok(())
}

fn burn(ms: u64) {
    let end = Instant::now() + Duration::from_millis(ms);
    let mut x = 1u64;
    while Instant::now() < end {
        for _ in 0..10_000 {
            x = std::hint::black_box(x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1));
        }
    }
}

/// One job; the inner error is the job's failure.
fn run(
    to: &mut impl Write,
    builder: &BuilderRef,
    input: &Path,
    needed: &[PathBuf],
    gpu: Option<u32>,
) -> io::Result<Result<Vec<u8>, String>> {
    let mut data = std::fs::read(input)?;
    // Lets a test see which process runs the job.
    log(
        to,
        format!("{} in process {}", builder.id, std::process::id()),
    )?;
    match builder.id.as_str() {
        "test.echo" => {
            for path in needed {
                data.extend(std::fs::read(path)?);
            }
        }
        "test.sleep" | "test.gpu" | "test.burn" => {
            let ms = match milliseconds(&data) {
                Ok(ms) => ms,
                Err(error) => return Ok(Err(error)),
            };
            if builder.id == "test.gpu" {
                let Some(gpu) = gpu else {
                    return Ok(Err("a GPU job without a graphics card".into()));
                };
                log(to, format!("using gpu {gpu}"))?;
            }
            if builder.id == "test.burn" {
                burn(ms);
            } else {
                sleep(to, ms)?;
            }
        }
        "test.fail" => return Ok(Err(String::from_utf8_lossy(&data).into_owned())),
        "test.crash" => {
            eprintln!("{}", String::from_utf8_lossy(&data));
            std::process::abort();
        }
        other => return Ok(Err(format!("there is no builder {other}"))),
    }
    Ok(Ok(data))
}

fn serve(plugin_dir: &Path, host_version: &str) -> io::Result<()> {
    let builders = offered(plugin_dir)?;
    let mut from = io::stdin().lock();
    let mut to = io::stdout().lock();
    while let Some(frame) = read_frame(&mut from)? {
        let (request, _): (HostRequest, _) =
            bincode::serde::decode_from_slice(&frame, bincode::config::standard())
                .map_err(io::Error::other)?;
        match request {
            HostRequest::Describe => reply(
                &mut to,
                &HostReply::Builders {
                    host_version: host_version.into(),
                    builders: builders.clone(),
                },
            )?,
            HostRequest::Run {
                builder,
                input,
                needed,
                output,
                gpu,
            } => {
                let result = if builders.iter().any(|info| info.builder == builder) {
                    run(&mut to, &builder, &input, &needed, gpu)?
                } else {
                    Err(format!("no plugin offers {}", builder.id))
                };
                let answer = match result {
                    Ok(data) => {
                        std::fs::write(output, data)?;
                        HostReply::Done
                    }
                    Err(error) => HostReply::Failed(error),
                };
                reply(&mut to, &answer)?;
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let mut plugin_dir = None;
    let mut host_version =
        std::env::var("NEBULA_TESTHOST_VERSION").unwrap_or_else(|_| "testhost-1".into());
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match (arg.to_str(), args.next()) {
            (Some("--plugin-dir"), Some(value)) => plugin_dir = Some(PathBuf::from(value)),
            (Some("--host-version"), Some(value)) => {
                host_version = value.to_string_lossy().into_owned();
            }
            _ => {
                plugin_dir = None;
                break;
            }
        }
    }
    let Some(plugin_dir) = plugin_dir else {
        eprintln!("usage: nebula-testhost --plugin-dir <dir> [--host-version <version>]");
        return ExitCode::FAILURE;
    };
    match serve(&plugin_dir, &host_version) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("testhost: {error}");
            ExitCode::FAILURE
        }
    }
}
