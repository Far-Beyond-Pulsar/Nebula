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
use std::path::{Component, Path, PathBuf, Prefix};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use nebula_proto::BlobId;

use crate::args::{render, Arg};
use crate::gather::{linker, plain};
use crate::manifest::{decode, encode, Answer, InputFile, Manifest, OutputFile};
use crate::temp::TempDir;
use crate::toolchain::{resolve, Toolchain};

/// Where `path`, absolute on the machine that asked, is kept under `root`.
fn under(root: &Path, path: &str) -> io::Result<PathBuf> {
    let mut out = root.to_path_buf();
    let mut depth = 0u32;
    for part in Path::new(path).components() {
        match part {
            // Only the drive or share: pushing `\\?\D`, as a verbatim prefix
            // would read, starts a new path and leaves the work root.
            Component::Prefix(prefix) => match prefix.kind() {
                Prefix::Disk(drive) | Prefix::VerbatimDisk(drive) => {
                    out.push(char::from(drive).to_string());
                }
                Prefix::UNC(server, share) | Prefix::VerbatimUNC(server, share) => {
                    out.push(server);
                    out.push(share);
                }
                Prefix::Verbatim(name) | Prefix::DeviceNS(name) => out.push(name),
            },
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

/// The drive a Windows path under the root was on: [`under`] keeps `C:\a` as
/// `C\a`, so `\C\` after the root, or `\\C\\` in JSON, reads back as `C:`. Returns
/// the drive and how many bytes it took.
fn drive(rest: &[u8]) -> Option<(u8, usize)> {
    let slashes = rest.iter().take_while(|&&b| b == b'\\').count();
    match (slashes, rest.get(slashes), rest.get(slashes + 1)) {
        (1 | 2, Some(&letter), Some(b'\\')) if letter.is_ascii_alphabetic() => {
            Some((letter, slashes + 1))
        }
        _ => None,
    }
}

/// Whether this machine has `path` itself, with every file that was sent from
/// under it unchanged.
fn same_here(path: &str, files: &[InputFile]) -> bool {
    let path = Path::new(path);
    path.exists()
        && files
            .iter()
            .filter(|file| Path::new(&file.path).starts_with(path))
            .all(|file| std::fs::read(&file.path).is_ok_and(|b| BlobId::of(&b) == file.blob))
}

/// Write the caller's path over every path under the work root that an output
/// kept (a crate's `env!("OUT_DIR")`, say), without moving a byte: a longer or
/// shorter string would break the file around it. The room the root took is
/// filled with separators, which a path may repeat: `/w/root/home/a` becomes
/// `////////home/a`, and `D:\w\root\C\a` becomes `C:\\\\\\\\\a`.
fn respell(bytes: &mut [u8], root: &str) {
    let root = root.as_bytes();
    let windows = root.contains(&b'\\');
    let mut i = 0;
    while i + root.len() <= bytes.len() {
        if !bytes[i..].starts_with(root) {
            i += 1;
            continue;
        }
        let rest = &bytes[i + root.len()..];
        if !windows {
            if rest.first() == Some(&b'/') {
                bytes[i..i + root.len()].fill(b'/');
            }
        } else if let Some((letter, 2)) = drive(rest) {
            // The root, `\C\`: as many bytes as `C:\` and the root's again.
            let end = i + root.len() + 3;
            bytes[i..end].fill(b'\\');
            bytes[i] = letter;
            bytes[i + 1] = b':';
        }
        i += root.len();
    }
}

/// Put a blob where the compiler will look for it. A compiled library, which
/// is most of the bytes and which nothing writes to, is linked instead of
/// copied: a linked build reads gigabytes of them for every compile. Anything
/// else is copied, so that a crate's macro cannot write into the store, and so
/// is anything named like what this compile writes (`own`).
///
/// What is already at `to` is removed, never written into: it may be a link to
/// the blob itself (one file can be named by two paths, as `a/b` and
/// `a/c/../b`), and writing there would empty the blob.
fn place(blob: &Path, to: &Path, own: Option<&str>) -> io::Result<()> {
    const COMPILED: &[&str] = &[
        "rlib", "rmeta", "lib", "a", "o", "obj", "dll", "so", "dylib",
    ];
    match std::fs::remove_file(to) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
        _ => {}
    }
    let compiled = to
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| COMPILED.contains(&e));
    let written = own.is_some_and(|own| {
        to.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains(own))
    });
    // A link fails across drives, and past a file's limit of links.
    if compiled && !written && std::fs::hard_link(blob, to).is_ok() {
        return Ok(());
    }
    std::fs::copy(blob, to).map(drop)
}

/// What the names of this compile's outputs hold: cargo's `extra-filename`.
fn own_suffix(args: &[Arg]) -> Option<&str> {
    args.iter().find_map(|arg| match arg {
        Arg::Text(text) => text
            .strip_prefix("-C")
            .unwrap_or(text)
            .strip_prefix("extra-filename="),
        _ => None,
    })
}

/// Run the compiler below everything else on the machine, the agent that has to
/// keep telling the cluster it is there included.
fn yield_to_others(command: &mut Command) {
    #[cfg(windows)]
    {
        const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x4000;
        std::os::windows::process::CommandExt::creation_flags(command, BELOW_NORMAL_PRIORITY_CLASS);
    }
    #[cfg(not(windows))]
    let _ = command;
}

/// Say what was being done with which file: "the system cannot find the path"
/// alone names neither.
fn at<T>(what: &str, path: &Path, done: io::Result<T>) -> io::Result<T> {
    done.map_err(|e| io::Error::new(e.kind(), format!("{what} {}: {e}", path.display())))
}

/// Take the root off every path written in `bytes`, also where JSON has doubled
/// its backslashes.
fn without_root(bytes: &[u8], root: &str) -> Vec<u8> {
    let escaped = root.replace('\\', r"\\");
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let found = [escaped.as_str(), root]
            .into_iter()
            .find(|root| bytes[i..].starts_with(root.as_bytes()));
        if let Some(root) = found {
            i += root.len();
            if let Some((letter, taken)) = drive(&bytes[i..]) {
                out.extend([letter, b':']);
                i += taken;
            }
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
    let manifest: Manifest = decode(&at("reading", input, std::fs::read(input))?)?;
    let parent = output.parent().filter(|p| !p.as_os_str().is_empty());
    let work = parent.unwrap_or(Path::new("."));
    let temp = at("making a work folder in", work, TempDir::new(work))?;
    // The compiler names files by their real paths.
    let real = at("resolving", temp.path(), temp.path().canonicalize())?;
    let root = plain(real).join("root");
    let rustc = at(
        "finding rustc from",
        temp.path(),
        resolve(Path::new("rustc"), temp.path()),
    )?;
    let here = Toolchain::of(&rustc)?;
    if here.commit_hash != manifest.commit_hash {
        return Err(io::Error::other(format!(
            "this machine has {} ({}), not {} ({})",
            here.name, here.commit_hash, manifest.toolchain, manifest.commit_hash
        )));
    }

    if let Some(wanted) = &manifest.linker {
        let found = linker();
        if *wanted != found {
            return Err(io::Error::other(format!(
                "this machine links with {found}, not {wanted}"
            )));
        }
    }
    for dir in &manifest.dirs {
        let dir = under(&root, dir)?;
        at("creating", &dir, std::fs::create_dir_all(&dir))?;
    }
    let own = own_suffix(&manifest.args);
    let mut given = BTreeSet::new();
    for file in &manifest.files {
        let to = under(&root, &file.path)?;
        if let Some(parent) = to.parent() {
            at("creating", parent, std::fs::create_dir_all(parent))?;
        }
        let blob = fetch_blob(file.blob).map_err(io::Error::other)?;
        at("writing", &to, place(&blob, &to, own))?;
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
    let mut command = Command::new(&rustc);
    // Ours is given first: where two apply, rustc takes the last, so the
    // caller's own remappings win.
    let mut all = vec![format!("--remap-path-prefix={root_text}=/")];
    all.extend(args);
    at(
        "writing the arguments in",
        temp.path(),
        crate::args::give(&mut command, all, temp.path()),
    )?;
    // A program names its debug file by its whole path otherwise.
    if cfg!(target_env = "msvc") && manifest.linker.is_some() {
        command.arg("-Clink-arg=/PDBALTPATH:%_PDB%");
    }
    yield_to_others(&mut command);
    let cwd = under(&root, &manifest.cwd)?;
    command.current_dir(&cwd);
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
                // A value that names something sent here is moved with it,
                // unless this machine has the same at the same place: then the
                // path a crate keeps (`env!("CARGO_MANIFEST_DIR")`) is the one
                // a compile on the caller's machine would have kept.
                let path = under(&root, value)
                    .ok()
                    .filter(|p| Path::new(value).is_absolute() && p.exists());
                match path.filter(|_| !same_here(value, &manifest.files)) {
                    Some(path) => command.env(name, path),
                    None => command.env(name, value),
                }
            }
            None => command.env_remove(name),
        };
    }
    let (code, stdout, stderr) = at(
        "running rustc in",
        &cwd,
        watched(&mut command, temp.path(), cancelled),
    )?;

    let mut files = Vec::new();
    if code == 0 {
        let mut written = BTreeSet::new();
        let out_dir = under(&root, &manifest.out_dir)?;
        for entry in at("listing", &out_dir, std::fs::read_dir(&out_dir))? {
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
            // The export table of a library: nothing reads it after the link,
            // and it names the folder it was made in.
            if path.ends_with(".exp") {
                continue;
            }
            let mut bytes = at("reading", &here, std::fs::read(&here))?;
            if path.ends_with(".d") {
                bytes = without_root(&bytes, &root_text);
            } else if !path.ends_with(".pdb") {
                respell(&mut bytes, &root_text);
                if contains(&bytes, root_text.as_bytes()) {
                    return Err(io::Error::other(format!(
                        "{path} holds a path of this machine's work root"
                    )));
                }
            }
            files.push(OutputFile { path, bytes });
        }
    }
    let answer = Answer {
        code,
        stdout: without_root(&stdout, &root_text),
        stderr: without_root(&stderr, &root_text),
        files,
    };
    log(&format!("rustc exited with {}", answer.code));
    at("writing", output, std::fs::write(output, encode(&answer)?))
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
        let text = without_root(b"/w/root/home/a: /w/root/home/b", "/w/root");
        assert_eq!(text, b"/home/a: /home/b");
    }

    #[cfg(windows)]
    #[test]
    fn a_verbatim_path_stays_under_the_root() {
        let root = Path::new(r"D:\w\root");
        let kept = under(root, r"\\?\C:\t\deps\liba.rmeta").unwrap();
        assert_eq!(kept, Path::new(r"D:\w\root\C\t\deps\liba.rmeta"));
        assert_eq!(under(root, r"C:\a").unwrap(), Path::new(r"D:\w\root\C\a"));
    }

    #[test]
    fn a_folder_is_the_same_only_with_the_same_files() {
        let dir = TempDir::new(&std::env::temp_dir()).unwrap();
        let file = dir.path().join("a.wgsl");
        std::fs::write(&file, b"one").unwrap();
        let sent = [InputFile {
            path: file.to_str().unwrap().into(),
            blob: BlobId::of(b"one"),
            size: 3,
        }];
        let folder = dir.path().to_str().unwrap();
        assert!(same_here(folder, &sent));
        std::fs::write(&file, b"two").unwrap();
        assert!(!same_here(folder, &sent));
        assert!(!same_here("/no/such/folder", &sent));
    }

    #[test]
    fn a_kept_path_is_written_back_in_place() {
        let mut unix = b"x /w/root/home/a y".to_vec();
        respell(&mut unix, "/w/root");
        assert_eq!(unix, b"x ////////home/a y");
        let mut windows = br"x D:\w\root\C\a y".to_vec();
        respell(&mut windows, r"D:\w\root");
        assert_eq!(windows, br"x C:\\\\\\\\\\a y");
    }

    #[test]
    fn placing_a_blob_never_writes_into_what_is_there() {
        let dir = TempDir::new(&std::env::temp_dir()).unwrap();
        let (blob, other) = (dir.path().join("blob"), dir.path().join("other"));
        std::fs::write(&blob, b"library").unwrap();
        std::fs::write(&other, b"changed").unwrap();
        let job = dir.path().join("job");
        std::fs::create_dir_all(job.join("ws")).unwrap();
        // One file named by two paths, then another blob over it.
        let (to, again) = (job.join("a.rlib"), job.join("ws/../a.rlib"));
        place(&blob, &to, None).unwrap();
        place(&blob, &again, None).unwrap();
        assert_eq!(std::fs::read(&to).unwrap(), b"library");
        place(&other, &to, None).unwrap();
        assert_eq!(std::fs::read(&to).unwrap(), b"changed");
        assert_eq!(std::fs::read(&blob).unwrap(), b"library");
        assert_eq!(std::fs::read(&other).unwrap(), b"changed");
        // What the compile writes itself is its own copy.
        let own = job.join("libb-7f.rlib");
        place(&blob, &own, Some("-7f")).unwrap();
        std::fs::write(&own, b"rebuilt").unwrap();
        assert_eq!(std::fs::read(&blob).unwrap(), b"library");
    }

    #[test]
    fn a_windows_drive_comes_back() {
        let root = r"D:\w\root";
        let text = without_root(br"D:\w\root\C\a\b.rs", root);
        assert_eq!(text, br"C:\a\b.rs");
        let json = without_root(br#""D:\\w\\root\\C\\a.rmeta""#, root);
        assert_eq!(json, br#""C:\\a.rmeta""#);
    }
}
