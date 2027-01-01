//! Running a compile that another machine asked for.
//!
//! The files are written under a work root, each at its own absolute path
//! inside it ("/home/u/p/src/lib.rs" at "<root>/home/u/p/src/lib.rs"), and
//! every path in the command line and the environment is moved the same way.
//! `--remap-path-prefix` takes the root off again, so messages, debug info and
//! `file!()` read as they would on the machine that asked. A value a crate
//! bakes in some other way, such as `env!("CARGO_MANIFEST_DIR")` kept as a
//! string, would still name the root; such an output is found and refused, and
//! the machine that asked compiles it itself.

use std::collections::BTreeSet;
use std::fs::File;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use nebula_proto::BlobId;

use crate::args::render;
use crate::manifest::{decode, encode, Answer, Manifest, OutputFile};
use crate::temp::TempDir;
use crate::toolchain::{resolve, Toolchain};

/// Where `path`, absolute on the machine that asked, is kept under `root`.
fn under(root: &Path, path: &str) -> io::Result<PathBuf> {
    let mut out = root.to_path_buf();
    let mut depth = 0u32;
    for part in Path::new(path).components() {
        match part {
            Component::Prefix(prefix) => {
                out.push(prefix.as_os_str().to_string_lossy().replace(':', ""));
            }
            Component::RootDir | Component::CurDir => {}
            Component::Normal(name) => {
                out.push(name);
                depth += 1;
            }
            Component::ParentDir => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| io::Error::other(format!("{path} leaves the work root")))?;
                out.push("..");
            }
        }
    }
    Ok(out)
}

fn utf8(path: &Path) -> io::Result<&str> {
    path.to_str()
        .ok_or_else(|| io::Error::other(format!("{path:?} is not UTF-8")))
}

/// A path argument as the compiler here must see it. A relative one already
/// means the right thing from the moved working folder.
fn moved(root: &Path, path: &str) -> io::Result<String> {
    if Path::new(path).is_absolute() {
        Ok(utf8(&under(root, path)?)?.to_owned())
    } else {
        Ok(path.to_owned())
    }
}

fn contains(bytes: &[u8], needle: &[u8]) -> bool {
    bytes.windows(needle.len()).any(|w| w == needle)
}

/// `path` without the `\\?\` that Windows puts before a canonical path, which
/// a compiler cannot take as its working folder.
fn plain(path: PathBuf) -> PathBuf {
    match path.to_str().and_then(|p| p.strip_prefix(r"\\?\")) {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => PathBuf::from(rest),
        _ => path,
    }
}

/// The drive letters of the paths a Windows machine sent; none from elsewhere.
fn drives(manifest: &Manifest) -> BTreeSet<char> {
    manifest
        .files
        .iter()
        .map(|file| &file.path)
        .chain(&manifest.dirs)
        .filter_map(|path| {
            let mut chars = path.chars();
            let letter = chars.next().filter(char::is_ascii_alphabetic)?;
            (chars.next() == Some(':')).then_some(letter)
        })
        .collect()
}

/// What turns a path under `root` back into the one the other machine has:
/// each drive folder into its drive, and the root into nothing. Both are also
/// matched as JSON writes them, as in the compiler's messages.
fn rewrites(root: &str, drives: &BTreeSet<char>) -> Vec<(String, String)> {
    let mut plain: Vec<(String, String)> = drives
        .iter()
        .map(|d| (format!("{root}\\{d}"), format!("{d}:")))
        .collect();
    plain.push((root.to_owned(), String::new()));
    let escaped: Vec<_> = plain
        .iter()
        .filter(|(from, _)| from.contains('\\'))
        .map(|(from, to)| (from.replace('\\', r"\\"), to.clone()))
        .collect();
    plain.extend(escaped);
    plain
}

/// Apply the first of `rewrites` that matches, everywhere in `bytes`.
fn without_root(bytes: &[u8], rewrites: &[(String, String)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let found = rewrites
            .iter()
            .find(|(from, _)| bytes[i..].starts_with(from.as_bytes()));
        if let Some((from, to)) = found {
            out.extend_from_slice(to.as_bytes());
            i += from.len();
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    out
}

/// Run a compiler, killing it if `cancelled` becomes true. Returns its exit
/// code and what it wrote, which goes through files in `scratch` so that
/// nothing has to be read while waiting.
fn watched(
    command: &mut Command,
    scratch: &Path,
    cancelled: &AtomicBool,
) -> io::Result<(i32, Vec<u8>, Vec<u8>)> {
    let (out, err) = (scratch.join("stdout"), scratch.join("stderr"));
    let mut child = command
        .stdin(Stdio::null())
        .stdout(File::create(&out)?)
        .stderr(File::create(&err)?)
        .spawn()?;
    loop {
        if let Some(status) = child.try_wait()? {
            let code = status.code().unwrap_or(1);
            return Ok((code, std::fs::read(out)?, std::fs::read(err)?));
        }
        if cancelled.load(Ordering::Relaxed) {
            child.kill()?;
            child.wait()?;
            return Err(io::Error::other("the job was cancelled"));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Run the compile described by the [`Manifest`] in `input` and write the
/// [`Answer`] to `output`, with the `rustc` on the path.
///
/// `fetch_blob` gives the path of a local file with a blob's bytes, `log` takes
/// a line of the job's log, and the compiler is killed if `cancelled` becomes
/// true. A compile that fails is still an answer; the error is for a compile
/// that could not be run or whose output must not be used.
pub fn run_compile(
    input: &Path,
    fetch_blob: &dyn Fn(BlobId) -> Result<PathBuf, String>,
    output: &Path,
    cancelled: &AtomicBool,
    log: &dyn Fn(&str),
) -> Result<(), String> {
    compile(input, fetch_blob, output, cancelled, log).map_err(|e| e.to_string())
}

fn compile(
    input: &Path,
    fetch_blob: &dyn Fn(BlobId) -> Result<PathBuf, String>,
    output: &Path,
    cancelled: &AtomicBool,
    log: &dyn Fn(&str),
) -> io::Result<()> {
    let manifest: Manifest = decode(&std::fs::read(input)?)?;
    let parent = output.parent().filter(|p| !p.as_os_str().is_empty());
    let temp = TempDir::new(parent.unwrap_or(Path::new(".")))?;
    // The compiler names files by their real paths.
    let root = plain(temp.path().canonicalize()?).join("root");
    let rustc = resolve(Path::new("rustc"), temp.path())?;
    let here = Toolchain::of(&rustc)?;
    if here.commit_hash != manifest.commit_hash {
        return Err(io::Error::other(format!(
            "this machine has {} ({}), not {} ({})",
            here.name, here.commit_hash, manifest.toolchain, manifest.commit_hash
        )));
    }

    for dir in &manifest.dirs {
        std::fs::create_dir_all(under(&root, dir)?)?;
    }
    let mut given = BTreeSet::new();
    for file in &manifest.files {
        let to = under(&root, &file.path)?;
        if let Some(parent) = to.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::copy(fetch_blob(file.blob).map_err(io::Error::other)?, &to)?;
        given.insert(to);
    }
    log(&format!("{} input files", manifest.files.len()));

    let mut failure = None;
    let args = render(&manifest.args, |path| {
        moved(&root, path).unwrap_or_else(|error| {
            failure = Some(error);
            String::new()
        })
    });
    if let Some(error) = failure {
        return Err(error);
    }
    let root_text = utf8(&root)?.to_owned();
    let drives = drives(&manifest);
    let rewrites = rewrites(&root_text, &drives);
    let mut command = Command::new(&rustc);
    // Ours are given first: where two apply, rustc takes the last, so a drive
    // wins over the root and the caller's own remappings win over both.
    command.arg(format!("--remap-path-prefix={root_text}=/"));
    for drive in &drives {
        command.arg(format!(
            "--remap-path-prefix={root_text}\\{drive}={drive}:\\"
        ));
    }
    command.args(args).current_dir(under(&root, &manifest.cwd)?);
    for (name, _) in std::env::vars_os() {
        if name
            .to_str()
            .is_some_and(|n| n.starts_with("CARGO_") || n == "OUT_DIR")
        {
            command.env_remove(name);
        }
    }
    for (name, value) in &manifest.env {
        match value {
            Some(value) => {
                // A value that names something sent here is moved with it.
                let path = under(&root, value).ok();
                match path.filter(|p| Path::new(value).is_absolute() && p.exists()) {
                    Some(path) => command.env(name, path),
                    None => command.env(name, value),
                }
            }
            None => command.env_remove(name),
        };
    }
    let (code, stdout, stderr) = watched(&mut command, temp.path(), cancelled)?;

    let mut files = Vec::new();
    if code == 0 {
        let mut written = BTreeSet::new();
        for entry in std::fs::read_dir(under(&root, &manifest.out_dir)?)? {
            let path = entry?.path();
            if path.is_file() && !given.contains(&path) {
                written.insert((path, manifest.out_dir.as_str()));
            }
        }
        let mut wanted = Vec::new();
        for (path, dir) in written {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| io::Error::other("an output has no name"))?;
            wanted.push((utf8(&Path::new(dir).join(name))?.to_owned(), path));
        }
        for path in &manifest.emit_paths {
            let here = under(&root, path)?;
            if here.is_file() && Path::new(path).parent() != Some(Path::new(&manifest.out_dir)) {
                wanted.push((path.clone(), here));
            }
        }
        for (path, here) in wanted {
            let mut bytes = std::fs::read(here)?;
            if path.ends_with(".d") {
                bytes = without_root(&bytes, &rewrites);
            } else if contains(&bytes, root_text.as_bytes()) {
                return Err(io::Error::other(format!(
                    "{path} holds a path of this machine's work root"
                )));
            }
            files.push(OutputFile { path, bytes });
        }
    }
    let answer = Answer {
        code,
        stdout: without_root(&stdout, &rewrites),
        stderr: without_root(&stderr, &rewrites),
        files,
    };
    log(&format!("rustc exited with {}", answer.code));
    std::fs::write(output, encode(&answer)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_stay_inside_the_root() {
        let root = Path::new("/r");
        assert_eq!(under(root, "/a/b").unwrap(), Path::new("/r/a/b"));
        assert_eq!(under(root, "/a/../b").unwrap(), Path::new("/r/a/../b"));
        assert!(under(root, "/../etc").is_err());
        assert!(under(root, "/a/../../etc").is_err());
    }

    #[test]
    fn the_root_is_taken_off() {
        let unix = rewrites("/w/root", &BTreeSet::new());
        let text = without_root(b"/w/root/home/a: /w/root/home/b", &unix);
        assert_eq!(text, b"/home/a: /home/b");
    }

    #[test]
    fn a_windows_path_gets_its_drive_back() {
        let windows = rewrites(r"D:\w\root", &BTreeSet::from(['C']));
        let text = without_root(br"D:\w\root\C\p\a.rs: x", &windows);
        assert_eq!(text, br"C:\p\a.rs: x");
        let json = without_root(br#""D:\\w\\root\\C\\p\\a.rs""#, &windows);
        assert_eq!(json, br#""C:\\p\\a.rs""#);
        assert_eq!(plain(r"\\?\C:\w".into()), PathBuf::from(r"C:\w"));
    }
}
