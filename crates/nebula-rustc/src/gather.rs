//! Finding everything a compile reads.
//!
//! The compiler itself says what it read, in a first pass that stops after
//! dep-info. `-Zbinary-dep-depinfo` (allowed on a stable compiler by
//! `RUSTC_BOOTSTRAP`, as cargo's own tests do) adds the compiled crates it
//! loaded, direct or not. To that are added the whole crate folder and the
//! whole `OUT_DIR`, for what a procedural macro reads without saying so.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use nebula_proto::BlobId;

use crate::args::{render, Arg, Invocation};
use crate::manifest::{InputFile, Manifest};
use crate::temp::TempDir;
use crate::toolchain::Toolchain;

/// Folders whose contents no compile reads.
pub(crate) fn skipped_dir(path: &Path) -> bool {
    path.file_name().is_some_and(|name| name == ".git")
        // Cargo marks its target folders with this file.
        || path.join("CACHEDIR.TAG").is_file()
}

/// `path` without the `\\?\` that Windows puts before a canonical path: rustc
/// lists the crates it loaded that way, and a compiler cannot take one as its
/// working folder.
pub(crate) fn plain(path: PathBuf) -> PathBuf {
    match path.to_str().and_then(|p| p.strip_prefix(r"\\?\")) {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => PathBuf::from(rest),
        _ => path,
    }
}

/// `path` as an absolute path, read from `cwd`.
pub fn absolute(cwd: &Path, path: &str) -> PathBuf {
    let joined = plain(cwd.join(path));
    // Dropping "." keeps one file under one name.
    joined
        .components()
        .filter(|c| *c != Component::CurDir)
        .collect()
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct DepInfo {
    pub files: Vec<String>,
    /// The names of the environment variables the crate read.
    pub env: Vec<String>,
}

/// Read a dep-info file. Its first rule lists every file; spaces in a name are
/// escaped with a backslash.
pub fn parse_dep_info(text: &str) -> DepInfo {
    let mut out = DepInfo::default();
    let mut first = true;
    for line in text.lines() {
        if let Some(env) = line.strip_prefix("# env-dep:") {
            let name = env.split_once('=').map_or(env, |(name, _)| name);
            out.env.push(name.to_owned());
        } else if first {
            let Some((_, list)) = line.split_once(": ") else {
                continue;
            };
            first = false;
            let mut name = String::new();
            let mut chars = list.chars().peekable();
            while let Some(c) = chars.next() {
                match c {
                    '\\' if chars.peek() == Some(&' ') => name.extend(chars.next()),
                    ' ' => out
                        .files
                        .extend((!name.is_empty()).then(|| std::mem::take(&mut name))),
                    c => name.push(c),
                }
            }
            out.files.extend((!name.is_empty()).then_some(name));
        }
    }
    out
}

/// Run the compiler as far as dep-info.
fn dep_info(
    rustc: &Path,
    i: &Invocation,
    cwd: &Path,
    env: &BTreeMap<String, String>,
) -> io::Result<DepInfo> {
    let temp = TempDir::new(&std::env::temp_dir())?;
    let file = temp.path().join("dep-info.d");
    // Leave out what says where output goes and how messages look.
    let mut args = Vec::new();
    let mut rest = i.args.iter();
    while let Some(arg) = rest.next() {
        match arg {
            Arg::Text(flag)
                if matches!(
                    flag.as_str(),
                    "--emit" | "--out-dir" | "--json" | "--error-format"
                ) =>
            {
                rest.next();
            }
            arg => args.push(arg.clone()),
        }
    }
    let out = Command::new(rustc)
        .args(render(&args, str::to_owned))
        .arg(format!("--emit=dep-info={}", file.display()))
        .arg("-Zbinary-dep-depinfo")
        .envs(env)
        .env("RUSTC_BOOTSTRAP", "1")
        .current_dir(cwd)
        .output()?;
    if !out.status.success() {
        return Err(io::Error::other(format!(
            "the dep-info pass failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(parse_dep_info(&std::fs::read_to_string(file)?))
}

fn walk(dir: &Path, skip: &Path, into: &mut BTreeSet<PathBuf>, limit: usize) -> io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path == skip {
            continue;
        }
        // A link is followed, and its target's bytes are sent under its name.
        if path.is_dir() {
            if !path.is_symlink() && !skipped_dir(&path) {
                walk(&path, skip, into, limit)?;
            }
        } else if path.is_file() {
            into.insert(path);
        }
        if into.len() > limit {
            return Err(io::Error::other("too many files in the crate folder"));
        }
    }
    Ok(())
}

/// The most files one compile sends.
const MAX_FILES: usize = 20_000;

/// Whether a variable that the crate did not read is sent anyway.
fn usually_sent(name: &str) -> bool {
    const SECRET: &[&str] = &["TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "KEY"];
    if name == "OUT_DIR" || name == "RUSTC_BOOTSTRAP" {
        return true;
    }
    // CARGO_MAKEFLAGS names this machine's job server.
    name.starts_with("CARGO_")
        && name != "CARGO_MAKEFLAGS"
        && !name.starts_with("CARGO_REGISTR")
        && !SECRET.iter().any(|s| name.contains(s))
}

/// A manifest and where to read the bytes of each of its blobs.
pub struct Gathered {
    pub manifest: Manifest,
    pub blobs: BTreeMap<BlobId, PathBuf>,
}

/// Everything `i` reads, run from `cwd` with the environment `env`.
pub fn gather(
    rustc: &Path,
    i: &Invocation,
    cwd: &Path,
    env: &BTreeMap<String, String>,
    max_bytes: u64,
) -> io::Result<Gathered> {
    let toolchain = Toolchain::of(rustc)?;
    let read = dep_info(rustc, i, cwd, env)?;
    let sysroot = Command::new(rustc)
        .arg("--print=sysroot")
        .current_dir(cwd)
        .output()?;
    let sysroot = PathBuf::from(String::from_utf8_lossy(&sysroot.stdout).trim());

    let mut paths = BTreeSet::new();
    let mut dirs = BTreeSet::new();
    for file in read.files.iter().chain(&i.externs).chain(&i.input) {
        let path = absolute(cwd, file);
        // The agent has its own copy of the standard library.
        if !path.starts_with(&sysroot) {
            paths.insert(path);
        }
    }
    let out_dir = i
        .out_dir
        .as_deref()
        .map(|d| absolute(cwd, d))
        .ok_or_else(|| io::Error::other("no --out-dir"))?;
    for name in ["CARGO_MANIFEST_DIR", "OUT_DIR"] {
        let Some(dir) = env.get(name) else { continue };
        let dir = absolute(cwd, dir);
        if dir.is_dir() {
            walk(&dir, &out_dir, &mut paths, MAX_FILES)?;
            dirs.insert(dir);
        }
    }
    for arg in &i.args {
        if let Arg::Path { before, path } = arg {
            if before.starts_with("dependency=") {
                dirs.insert(absolute(cwd, path));
            }
        }
    }
    dirs.insert(cwd.to_path_buf());
    dirs.insert(out_dir.clone());

    let text = |path: &Path| {
        path.to_str()
            .map(str::to_owned)
            .ok_or_else(|| io::Error::other(format!("{path:?} is not UTF-8")))
    };
    let mut files = Vec::new();
    let mut blobs = BTreeMap::new();
    let mut total = 0;
    for path in paths {
        let bytes = std::fs::read(&path)?;
        total += bytes.len() as u64;
        if total > max_bytes {
            return Err(io::Error::other("the inputs are over the size limit"));
        }
        let blob = BlobId::of(&bytes);
        files.push(InputFile {
            path: text(&path)?,
            blob,
            size: bytes.len() as u64,
        });
        blobs.insert(blob, path);
    }

    let mut names: BTreeSet<&str> = env
        .keys()
        .map(String::as_str)
        .filter(|n| usually_sent(n))
        .collect();
    names.extend(read.env.iter().map(String::as_str));
    let env = names
        .into_iter()
        .map(|name| (name.to_owned(), env.get(name).cloned()))
        .collect();

    let emit_paths = i
        .emit
        .iter()
        .filter_map(|(_, path)| path.as_deref())
        .map(|p| text(&absolute(cwd, p)))
        .collect::<io::Result<_>>()?;

    Ok(Gathered {
        manifest: Manifest {
            toolchain: toolchain.name,
            commit_hash: toolchain.commit_hash,
            cwd: text(cwd)?,
            args: i.args.clone(),
            env,
            files,
            dirs: dirs.iter().map(|d| text(d)).collect::<io::Result<_>>()?,
            out_dir: text(&out_dir)?,
            emit_paths,
        },
        blobs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dep_info_lists_files_and_variables() {
        let read = parse_dep_info(
            "/o/x.d: src/lib.rs /a\\ b/c.rs /deps/libd.rmeta\n\nsrc/lib.rs:\n\n\
             # env-dep:OUT_DIR=/o\n# env-dep:UNSET\n",
        );
        assert_eq!(read.files, ["src/lib.rs", "/a b/c.rs", "/deps/libd.rmeta"]);
        assert_eq!(read.env, ["OUT_DIR", "UNSET"]);
    }

    #[test]
    fn a_verbatim_windows_path_is_made_plain() {
        assert_eq!(plain(r"\\?\C:\w\a".into()), PathBuf::from(r"C:\w\a"));
        for kept in [r"C:\w", r"\\?\UNC\host\share", "/w"] {
            assert_eq!(plain(kept.into()), PathBuf::from(kept));
        }
    }

    #[test]
    fn secrets_are_not_sent_unasked() {
        assert!(usually_sent("CARGO_PKG_NAME"));
        assert!(usually_sent("OUT_DIR"));
        for name in [
            "CARGO_REGISTRY_TOKEN",
            "CARGO_MAKEFLAGS",
            "HOME",
            "NEBULA_SUBMIT_KEY",
        ] {
            assert!(!usually_sent(name), "{name}");
        }
    }
}
