//! Asking a compiler who it is.

use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Toolchain {
    /// "rustc 1.99.1", as agents list it.
    pub name: String,
    pub commit_hash: String,
}

impl Toolchain {
    /// Read the output of `rustc -vV`.
    pub fn parse(text: &str) -> Option<Self> {
        let field = |name: &str| text.lines().find_map(|line| line.strip_prefix(name));
        Some(Self {
            name: format!("rustc {}", field("release: ")?),
            commit_hash: field("commit-hash: ")?.to_owned(),
        })
    }

    pub fn of(rustc: &Path) -> io::Result<Self> {
        Self::parse(&ask(Command::new(rustc).arg("-vV"))?)
            .ok_or_else(|| io::Error::other("unexpected answer to rustc -vV"))
    }
}

fn ask(command: &mut Command) -> io::Result<String> {
    let out = command.output()?;
    if !out.status.success() {
        return Err(io::Error::other(
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ));
    }
    String::from_utf8(out.stdout).map_err(io::Error::other)
}

/// The compiler itself behind `rustc`, which may be a proxy that picks one by
/// the folder it is run from. `neutral` is a folder with no opinion on that.
pub fn resolve(rustc: &Path, neutral: &Path) -> io::Result<PathBuf> {
    let sysroot = ask(Command::new(rustc)
        .arg("--print=sysroot")
        .current_dir(neutral))?;
    let real = Path::new(sysroot.trim())
        .join("bin")
        .join(if cfg!(windows) { "rustc.exe" } else { "rustc" });
    Ok(if real.is_file() {
        real
    } else {
        rustc.to_path_buf()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_release_and_commit_are_read() {
        let t = Toolchain::parse(
            "rustc 1.99.1 (abc 2026-01-01)\nbinary: rustc\ncommit-hash: abc123\n\
             host: x\nrelease: 1.99.1\n",
        )
        .unwrap();
        assert_eq!(t.name, "rustc 1.99.1");
        assert_eq!(t.commit_hash, "abc123");
        assert_eq!(Toolchain::parse("gcc 14"), None);
    }
}
