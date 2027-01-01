//! One call of the wrapper: compile here, or send it away.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{self, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

use crate::args::Invocation;
use crate::config::Config;
use crate::decide::{big_enough, decide};
use crate::gather::{absolute, gather};
use crate::manifest::{Answer, Manifest};
use crate::{log, remote};

/// Which compiler to run, and with what, as cargo tells a wrapper.
#[derive(Debug, PartialEq, Eq)]
pub struct Call {
    pub rustc: PathBuf,
    pub args: Vec<OsString>,
}

impl Call {
    /// Read the wrapper's own arguments, without its name: cargo puts the
    /// compiler first. `None` if there are none.
    pub fn read(mut args: Vec<OsString>) -> Option<Self> {
        let rustc = (!args.is_empty()).then(|| args.remove(0))?.into();
        Some(Self { rustc, args })
    }
}

/// The command that compiles here: the compiler, through the cache if one is
/// set.
fn local_command(cache: Option<&Path>, call: &Call) -> Command {
    let mut command = Command::new(cache.unwrap_or(&call.rustc));
    if cache.is_some() {
        command.arg(&call.rustc);
    }
    command.args(&call.args);
    command
}

/// Whether something listens at `addr`.
fn listening(addr: &str) -> bool {
    addr.to_socket_addrs().is_ok_and(|mut found| {
        found.any(|socket| TcpStream::connect_timeout(&socket, Duration::from_millis(200)).is_ok())
    })
}

/// Make sure the cache proxy is there, starting one if it is not.
fn proxy_up(addr: &str) -> bool {
    listening(addr) || start_proxy(addr)
}

/// On Windows a program started from here would keep the pipes cargo reads
/// open, and cargo would wait for it for ever, so the proxy has to be run by
/// itself there.
#[cfg(not(unix))]
fn start_proxy(_addr: &str) -> bool {
    false
}

/// Start the proxy that is beside this program. Many compiles may do this at
/// once: one proxy gets the port and the others leave.
#[cfg(unix)]
fn start_proxy(addr: &str) -> bool {
    use std::process::Stdio;

    let name = format!("nebula-cache-proxy{}", std::env::consts::EXE_SUFFIX);
    let Some(program) = std::env::current_exe()
        .ok()
        .map(|exe| exe.with_file_name(name))
    else {
        return false;
    };
    let mut command = Command::new(program);
    // It outlives this compile, so it must hold nothing of cargo's: not the
    // pipes cargo reads, and not the folder.
    command
        .env("NEBULA_CACHE_PROXY", addr)
        .current_dir(std::env::temp_dir())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // A Ctrl-C meant for the build does not stop it.
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    let Ok(mut child) = command.spawn() else {
        return false;
    };
    for _ in 0..200 {
        std::thread::sleep(Duration::from_millis(10));
        if listening(addr) {
            return true;
        }
        // It left because it was told too little, not for another's sake.
        if child
            .try_wait()
            .is_ok_and(|s| s.is_some_and(|s| !s.success()))
        {
            break;
        }
    }
    false
}

/// Compile here, as if there were no wrapper. Returns only if the compiler
/// could not be started or, where a process cannot be replaced, when it ends.
fn run_here(config: &Config, call: &Call) -> i32 {
    if let (Some(cache), Some(addr)) = (config.cache.as_deref(), config.proxy.as_deref()) {
        return run_cached(config, call, cache, addr);
    }
    let mut command = local_command(config.cache.as_deref(), call);
    #[cfg(unix)]
    let failed = {
        // The compiler takes this process's place, job server and signals.
        std::os::unix::process::CommandExt::exec(&mut command)
    };
    #[cfg(not(unix))]
    let failed = match command.status() {
        Ok(status) => return status.code().unwrap_or(1),
        Err(error) => error,
    };
    let program = command.get_program().to_string_lossy();
    eprintln!("nebula-rustc: cannot run {program}: {failed}");
    1
}

/// How often a compile looks whether its proxy is still there.
const PROXY_LOOK: Duration = Duration::from_millis(500);

/// Compile through the cache behind the proxy. sccache cannot start without
/// the server it was told of, and its compiles stall while it is gone, so this
/// stays beside the compile and starts the proxy again if it dies. With no
/// proxy the compile runs without the cache.
fn run_cached(config: &Config, call: &Call, cache: &Path, addr: &str) -> i32 {
    let usable = proxy_up(addr);
    if !usable {
        log::line(config.log.as_deref(), "no cache proxy: compiling uncached");
    }
    let mut command = local_command(usable.then_some(cache), call);
    let (done, finished) = mpsc::channel::<()>();
    let status = std::thread::scope(|scope| {
        if usable {
            scope.spawn(move || {
                while finished.recv_timeout(PROXY_LOOK) == Err(RecvTimeoutError::Timeout) {
                    proxy_up(addr);
                }
            });
        }
        let status = command.status();
        drop(done);
        status
    });
    match status {
        Ok(status) => status.code().unwrap_or(1),
        Err(error) => {
            let program = command.get_program().to_string_lossy();
            eprintln!("nebula-rustc: cannot run {program}: {error}");
            1
        }
    }
}

/// Write the outputs where the compiler would have, and nowhere else.
fn write_outputs(manifest: &Manifest, answer: &Answer) -> io::Result<()> {
    for file in &answer.files {
        let path = Path::new(&file.path);
        let asked = path.parent() == Some(Path::new(&manifest.out_dir))
            || manifest.emit_paths.contains(&file.path);
        let (Some(parent), Some(name), true) = (path.parent(), path.file_name(), asked) else {
            return Err(io::Error::other(format!("{} was not asked for", file.path)));
        };
        // Whole or not at all: a reader never sees half a file.
        let mut partial = name.to_os_string();
        partial.push(format!(".nebula-{}", std::process::id()));
        let partial = parent.join(partial);
        std::fs::create_dir_all(parent)?;
        std::fs::write(&partial, &file.bytes)?;
        std::fs::rename(&partial, path)?;
    }
    Ok(())
}

fn send(
    config: &Config,
    call: &Call,
) -> Result<(Manifest, Answer), Box<dyn std::error::Error + Send + Sync>> {
    if call.rustc.file_stem().is_some_and(|s| s != "rustc") {
        return Err("only rustc is sent".into());
    }
    let args: Vec<String> = call
        .args
        .iter()
        .map(|a| {
            a.to_str()
                .map(str::to_owned)
                .ok_or("an argument is not UTF-8")
        })
        .collect::<Result<_, _>>()?;
    let i = Invocation::parse(&args).map_err(|a| format!("unknown argument {a}"))?;
    decide(&i).map_err(|why| why.to_string())?;

    let cwd = std::env::current_dir()?;
    let env: BTreeMap<String, String> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .collect();
    // The crate's folder, and what its build script wrote.
    let mut dirs: Vec<PathBuf> = ["CARGO_MANIFEST_DIR", "OUT_DIR"]
        .iter()
        .filter_map(|name| env.get(*name))
        .map(PathBuf::from)
        .collect();
    if dirs.is_empty() {
        let input = i.input.as_deref().map(|p| absolute(&cwd, p));
        dirs.extend(
            input
                .as_deref()
                .and_then(Path::parent)
                .map(Path::to_path_buf),
        );
    }
    let dirs: Vec<&Path> = dirs.iter().map(PathBuf::as_path).collect();
    big_enough(&dirs, config.min_source_bytes).map_err(|why| why.to_string())?;

    if !remote::reachable(config) {
        return Err("no coordinator takes a connection".into());
    }
    let gathered = gather(&call.rustc, &i, &cwd, &env, config.max_input_bytes)?;
    let manifest = gathered.manifest.clone();
    let title = format!("rustc {}", i.crate_name.as_deref().unwrap_or("crate"));
    let answer = remote::compile(config, &title, gathered)?;
    Ok((manifest, answer))
}

/// The line of a failed compile's messages that best says what failed.
fn first_error(stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr);
    let line = text
        .lines()
        .find(|line| line.contains("error"))
        .or_else(|| text.lines().next())
        .unwrap_or("it said nothing");
    line.chars().take(400).collect()
}

/// Do what cargo asked and return the exit code.
pub fn run(config: &Config, call: &Call) -> i32 {
    if config.coordinators.is_empty() {
        return run_here(config, call);
    }
    let log = config.log.as_deref();
    let name = call
        .args
        .iter()
        .skip_while(|a| *a != "--crate-name")
        .nth(1)
        .map_or_else(|| "?".into(), |a| a.to_string_lossy().into_owned());
    let why = match send(config, call) {
        // A failure may be this cluster's and not the code's (a missing
        // system library, say), and this machine's compiler has the last word.
        Ok((_, answer)) if answer.code != 0 => {
            format!(
                "the remote compile exited with {}: {}",
                answer.code,
                first_error(&answer.stderr)
            )
        }
        Ok((manifest, answer)) => match write_outputs(&manifest, &answer) {
            Ok(()) => {
                log::line(log, &format!("{name}: compiled on the cluster"));
                // The outputs are in place before cargo reads that they are.
                let _ = io::stdout().write_all(&answer.stdout);
                let _ = io::stderr().write_all(&answer.stderr);
                return 0;
            }
            Err(error) => error.to_string(),
        },
        Err(error) => error.to_string(),
    };
    log::line(log, &format!("{name}: compiling here: {why}"));
    run_here(config, call)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(line: &str) -> Vec<OsString> {
        line.split_whitespace().map(OsString::from).collect()
    }

    #[test]
    fn the_compiler_is_first_and_a_cache_goes_before_it() {
        let call = Call::read(words("/t/bin/rustc -vV")).unwrap();
        assert_eq!(call.rustc, Path::new("/t/bin/rustc"));
        assert_eq!(call.args, words("-vV"));
        assert_eq!(Call::read(Vec::new()), None);
        let line = |command: &Command| {
            std::iter::once(command.get_program())
                .chain(command.get_args())
                .map(OsString::from)
                .collect::<Vec<_>>()
        };
        assert_eq!(line(&local_command(None, &call)), words("/t/bin/rustc -vV"));
        assert_eq!(
            line(&local_command(Some(Path::new("sccache")), &call)),
            words("sccache /t/bin/rustc -vV")
        );
    }

    #[test]
    fn outputs_go_only_where_the_compiler_would_write() {
        let dir = crate::temp::TempDir::new(&std::env::temp_dir()).unwrap();
        let out = dir.path().join("out");
        let manifest = Manifest {
            toolchain: String::new(),
            commit_hash: String::new(),
            cwd: String::new(),
            args: Vec::new(),
            env: Vec::new(),
            files: Vec::new(),
            dirs: Vec::new(),
            out_dir: out.to_str().unwrap().into(),
            emit_paths: Vec::new(),
        };
        let mut answer = Answer {
            code: 0,
            stdout: Vec::new(),
            stderr: Vec::new(),
            files: vec![crate::manifest::OutputFile {
                path: out.join("a").to_str().unwrap().into(),
                bytes: vec![1],
            }],
        };
        write_outputs(&manifest, &answer).unwrap();
        assert_eq!(std::fs::read(out.join("a")).unwrap(), [1]);
        answer.files[0].path = dir.path().join("elsewhere").to_str().unwrap().into();
        assert!(write_outputs(&manifest, &answer).is_err());
    }
}
