//! One call of the wrapper: compile here, or send it away.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{self, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

use nebula_proto::BuildId;

use crate::args::Invocation;
use crate::config::Config;
use crate::decide::{big_enough, decide, Local};
use crate::gather::{absolute, gather};
use crate::manifest::{Answer, Manifest};
use crate::{log, remote, report};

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

/// A program compiled elsewhere must still be runnable: a build script is.
#[cfg(unix)]
fn runnable(path: &Path, bytes: &[u8]) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let program = [&b"\x7fELF"[..], &[0xcf, 0xfa, 0xed, 0xfe]]
        .iter()
        .any(|magic| bytes.starts_with(magic));
    if program {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn runnable(_: &Path, _: &[u8]) -> io::Result<()> {
    Ok(())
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
        runnable(&partial, &file.bytes)?;
        std::fs::rename(&partial, path)?;
    }
    Ok(())
}

/// Why a compile was not done by the cluster: a short word the editor can group
/// by, and the whole reason.
struct Here {
    code: &'static str,
    why: String,
    /// What the compiler on an agent said, if one ran and failed.
    said: Option<Box<Answer>>,
}

fn here(code: &'static str) -> impl Fn(String) -> Here {
    move |why| Here {
        code,
        why,
        said: None,
    }
}

/// The arguments, with those that a file holds (`@file`, which cargo uses when
/// a command line is too long) in its place.
fn arguments(call: &Call) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for arg in &call.args {
        let arg = arg.to_str().ok_or("an argument is not UTF-8")?;
        match arg.strip_prefix('@') {
            Some(file) => {
                let held = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
                out.extend(held.lines().map(str::to_owned));
            }
            None => out.push(arg.to_owned()),
        }
    }
    Ok(out)
}

/// A compile the cluster did.
struct Done {
    manifest: Manifest,
    answer: Answer,
    machine: Option<String>,
    /// The tries that failed before one compiled it: each build, and why.
    failed: Vec<(BuildId, String)>,
}

fn send(config: &Config, call: &Call) -> Result<Done, Here> {
    if call.rustc.file_stem().is_some_and(|s| s != "rustc") {
        return Err(here("not-rustc")("only rustc is sent".into()));
    }
    let args = arguments(call).map_err(here("arguments"))?;
    let mut i =
        Invocation::parse(&args).map_err(|a| here("arguments")(format!("unknown argument {a}")))?;
    decide(&i).map_err(|why| match why {
        Local::Query | Local::NoSource => here("query")(why.to_string()),
        _ => here("this-machine")(why.to_string()),
    })?;
    if i.links() && !config.link {
        return Err(here("this-machine")(
            "linking is kept here (NEBULA_RUSTC_LINK=0)".into(),
        ));
    }
    i.without_incremental();

    let failed = |code| move |e: io::Error| here(code)(e.to_string());
    let cwd = std::env::current_dir().map_err(failed("io"))?;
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
    big_enough(&dirs, config.min_source_bytes).map_err(|why| here("small")(why.to_string()))?;

    if !remote::reachable(config) {
        return Err(here("no-cluster")(
            "no coordinator takes a connection".into(),
        ));
    }
    let gathered =
        gather(&call.rustc, &i, &cwd, &env, config.max_input_bytes).map_err(failed("inputs"))?;
    let title = format!("rustc {}", i.crate_name.as_deref().unwrap_or("crate"));
    // A failure may be one agent's, or a moment without a leader: try again
    // before this machine does the work.
    let mut last = here("cluster")("not tried".into());
    let mut failed = Vec::new();
    for attempt in 1..=config.tries {
        let build = BuildId::new();
        match remote::compile(config, &title, &gathered, build) {
            Ok((answer, machine)) if answer.code == 0 => {
                return Ok(Done {
                    manifest: gathered.manifest.clone(),
                    answer,
                    machine,
                    failed,
                });
            }
            Ok((answer, machine)) => {
                let wrong = is_the_codes_error(&answer.stderr);
                let code = if wrong {
                    "compile-error"
                } else {
                    "failed-there"
                };
                last = here(code)(format!(
                    "the remote compile exited with {} on {}: {}",
                    answer.code,
                    machine.as_deref().unwrap_or("an agent"),
                    first_error(&answer.stderr)
                ));
                last.said = Some(Box::new(answer));
                // Another machine would say the same.
                if wrong {
                    break;
                }
            }
            Err(error) => last = here("cluster")(error.to_string()),
        }
        failed.push((build, last.why.clone()));
        if attempt < config.tries {
            log::line(
                config.log.as_deref(),
                &format!("trying again: {}", last.why),
            );
        }
    }
    Err(last)
}

/// Errors that a machine can cause by not having what the caller's has.
const MAY_BE_THE_MACHINE: &[&str] = &[
    "E0460", "E0461", "E0462", "E0463", "E0464", "E0465", "E0514", "E0519", "E0523", "E0554",
    "E0583", "E0786",
];

/// Whether a failed compile is plainly a mistake in the code, which every
/// machine would report: each error has a number of the compiler's and a place
/// in a file. Anything else (a linker, a missing file, a macro that stopped) may
/// be the agent's doing, and this machine's compiler has the last word on it.
fn is_the_codes_error(stderr: &[u8]) -> bool {
    let mut found = false;
    for line in String::from_utf8_lossy(stderr).lines() {
        let Ok(said) = serde_json::from_str::<serde_json::Value>(line) else {
            // Cargo asks for messages as JSON: anything else is not rustc's
            // account of the code.
            return false;
        };
        if said["level"] != "error" {
            continue;
        }
        let message = said["message"].as_str().unwrap_or_default();
        if message.starts_with("aborting due to") {
            continue;
        }
        let numbered = said["code"]["code"]
            .as_str()
            .is_some_and(|code| !MAY_BE_THE_MACHINE.contains(&code));
        if !numbered || said["spans"].as_array().is_none_or(Vec::is_empty) {
            return false;
        }
        found = true;
    }
    found
}

/// Whether a compile that `NEBULA_RUSTC_REQUIRE` holds to the cluster failed
/// to get it done there. What a setting keeps on this machine on purpose does
/// not count.
fn not_delivered(code: &str) -> bool {
    matches!(code, "no-cluster" | "cluster" | "failed-there")
}

/// Give cargo all that a compiler elsewhere said, and its exit code.
fn pass_on(answer: &Answer) -> i32 {
    let _ = io::stdout().write_all(&answer.stdout);
    let _ = io::stderr().write_all(&answer.stderr);
    answer.code
}

/// Whether the call is a build script's own: it writes into the script's
/// folder, where cargo never puts a crate.
fn is_probe(call: &Call, out_dir: Option<std::ffi::OsString>) -> bool {
    let Some(out_dir) = out_dir else {
        return false;
    };
    let mut args = call.args.iter();
    while let Some(arg) = args.next() {
        let value = match arg.to_str() {
            Some("--out-dir" | "-o") => args.next().map(PathBuf::from),
            Some(a) => a.strip_prefix("--out-dir=").map(PathBuf::from),
            None => None,
        };
        if value.is_some_and(|dir| dir.starts_with(&out_dir)) {
            return true;
        }
    }
    false
}

/// What the compiler's messages in JSON say of its errors, as it would print
/// them.
fn rendered_errors(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        let Ok(said) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let message = said["message"].as_str().unwrap_or_default();
        if said["level"] != "error" || message.starts_with("aborting due to") {
            continue;
        }
        out.push_str(said["rendered"].as_str().unwrap_or(message));
    }
    // Without the colours cargo may have asked for.
    let mut plain = String::new();
    let mut chars = out.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            chars.find(char::is_ascii_alphabetic);
        } else {
            plain.push(c);
        }
    }
    plain.trim().chars().take(1500).collect()
}

/// What of a failed compile's messages best says what failed.
fn first_error(stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr);
    // A linker's own errors say what is wrong; rustc's line only that it ran.
    // They are inside a message, where JSON has made each line end an escape.
    let linker: Vec<&str> = text
        .split('\n')
        .flat_map(|line| line.split("\\n"))
        .filter(|line| line.contains("error LNK") || line.contains("undefined reference"))
        .take(5)
        .collect();
    if !linker.is_empty() {
        return linker.join(" | ").chars().take(2000).collect();
    }
    let rendered = rendered_errors(&text);
    if !rendered.is_empty() {
        return rendered;
    }
    let line = text
        .lines()
        .find(|line| line.contains("error"))
        .or_else(|| text.lines().next())
        .unwrap_or("it said nothing");
    line.chars().take(400).collect()
}

/// [`run_here`], coming back when the compiler ends.
fn run_and_wait(config: &Config, call: &Call) -> i32 {
    if config.cache.is_some() && config.proxy.is_some() {
        return run_here(config, call);
    }
    let mut command = local_command(config.cache.as_deref(), call);
    match command.status() {
        Ok(status) => status.code().unwrap_or(1),
        Err(error) => {
            let program = command.get_program().to_string_lossy();
            eprintln!("nebula-rustc: cannot run {program}: {error}");
            1
        }
    }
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
    let started = report::now_ms();
    // A build script trying what the compiler can do. It is meant to fail on
    // some machines, and its answer is about this one: it runs here, once.
    if is_probe(call, std::env::var_os("OUT_DIR")) {
        log::line(log, &format!("{name}: a build script's probe, run here"));
        let code = run_and_wait(config, call);
        let why = "a build script's test of the compiler; failing is an answer";
        report::local(config, &name, started, "probe", why, code);
        return code;
    }
    let why = match send(config, call) {
        Ok(done) => {
            // Without this a viewer shows the builds that failed as compiles
            // that never succeeded.
            if !done.failed.is_empty() {
                report::retried(config, &name, started, &done.failed);
            }
            match write_outputs(&done.manifest, &done.answer) {
                Ok(()) => {
                    log::line(log, &format!("{name}: compiled on the cluster"));
                    report::cluster(config, &name, started, done.machine.as_deref());
                    // The outputs are in place before cargo reads that they are.
                    let _ = io::stdout().write_all(&done.answer.stdout);
                    let _ = io::stderr().write_all(&done.answer.stderr);
                    return 0;
                }
                Err(error) => here("io")(error.to_string()),
            }
        }
        Err(why) => why,
    };
    if why.code == "compile-error" {
        if let Some(said) = &why.said {
            log::line(log, &format!("{name}: failed on the cluster: {}", why.why));
            report::failed(config, &name, started, why.code, &why.why, said.code);
            return pass_on(said);
        }
    }
    if config.require && not_delivered(why.code) {
        log::line(log, &format!("{name}: not compiled: {}", why.why));
        let code = why.said.as_deref().map_or(1, |said| said.code);
        report::failed(config, &name, started, why.code, &why.why, code);
        if let Some(said) = &why.said {
            pass_on(said);
        }
        eprintln!(
            "error: nebula-rustc: the cluster did not compile {name}, and this build may not \
             compile it here (NEBULA_RUSTC_REQUIRE=1): {}",
            why.why
        );
        return code;
    }
    log::line(log, &format!("{name}: compiling here: {}", why.why));
    // A question about the compiler is no compile of a crate.
    if why.code == "query" || (config.report.is_none() && why.code == "no-cluster") {
        return run_here(config, call);
    }
    // Stay beside the compile, to say how long it took.
    let code = run_and_wait(config, call);
    report::local(config, &name, started, why.code, &why.why, code);
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_build_scripts_probe_and_its_error_are_told() {
        let call = |args: &[&str]| Call {
            rustc: "rustc".into(),
            args: args.iter().map(Into::into).collect(),
        };
        let out = || Some("/t/build/x-1/out".into());
        for args in [
            ["--out-dir", "/t/build/x-1/out"],
            ["--out-dir", "/t/build/x-1/out/probe"],
            ["-o", "/t/build/x-1/out/p"],
        ] {
            assert!(is_probe(&call(&args), out()), "{args:?}");
            assert!(!is_probe(&call(&args), None));
        }
        assert!(!is_probe(&call(&["--out-dir", "/t/deps"]), out()));

        let said = "{\"level\":\"error\",\"message\":\"bad\",\"rendered\":\"\\u001b[1merror\\u001b[0m: bad\\n --> a.rs\\n\"}\n";
        assert_eq!(first_error(said.as_bytes()), "error: bad\n --> a.rs");
    }

    #[test]
    fn a_mistake_in_the_code_is_told_from_a_machines() {
        let error = |code: &str, spans: &str| {
            format!(
                "{{\"level\":\"error\",\"message\":\"m\",\"code\":{code},\"spans\":{spans}}}\n\
                 {{\"level\":\"error\",\"message\":\"aborting due to 1 previous error\",\
                 \"code\":null,\"spans\":[]}}\n"
            )
        };
        let typed = error(r#"{"code":"E0308"}"#, "[{}]");
        assert!(is_the_codes_error(typed.as_bytes()));
        for other in [
            error(r#"{"code":"E0463"}"#, "[{}]"),
            error("null", "[{}]"),
            error(r#"{"code":"E0308"}"#, "[]"),
            "error: linking with `link.exe` failed\n".into(),
            String::new(),
        ] {
            assert!(!is_the_codes_error(other.as_bytes()), "{other}");
        }
    }

    #[test]
    fn the_linkers_own_lines_are_kept() {
        let said = br#"{"level":"error","message":"linking failed","rendered":"error: linking failed\n  = note: a.obj : error LNK2019: unresolved external symbol x\r\n b.dll : fatal error LNK1120: 1 unresolved externals\n"}"#;
        let kept = first_error(said);
        assert!(
            kept.contains("LNK2019") && kept.contains("LNK1120"),
            "{kept}"
        );
    }

    #[test]
    fn only_the_cluster_failing_counts_against_requiring_it() {
        for code in ["no-cluster", "cluster", "failed-there"] {
            assert!(not_delivered(code), "{code}");
        }
        for code in ["this-machine", "small", "query", "compile-error", "inputs"] {
            assert!(!not_delivered(code), "{code}");
        }
    }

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
            linker: None,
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
