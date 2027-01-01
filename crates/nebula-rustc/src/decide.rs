//! Which compiles are worth sending to the cluster.

use std::fmt;
use std::path::Path;

use crate::args::Invocation;

/// Why a compile runs on this machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Local {
    Query,
    NoSource,
    BuildScript,
    /// A crate type that needs a linker, or a proc macro.
    NeedsLinker(String),
    Incremental,
    NativeLibraries,
    /// Something only this machine has or can do.
    ThisMachine(String),
    TooSmall(u64),
}

impl fmt::Display for Local {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Local::Query => f.write_str("a query, not a compile"),
            Local::NoSource => f.write_str("no source file"),
            Local::BuildScript => f.write_str("a build script"),
            Local::NeedsLinker(kind) => write!(f, "crate type \"{kind}\""),
            Local::Incremental => f.write_str("incremental"),
            Local::NativeLibraries => f.write_str("links native libraries"),
            Local::ThisMachine(what) => write!(f, "{what} stays on this machine"),
            Local::TooSmall(bytes) => write!(f, "only {bytes} bytes of source"),
        }
    }
}

/// `-C` options that read or write files, or that mean this processor.
const LOCAL_CODEGEN: &[&str] = &[
    "profile-generate",
    "profile-use",
    "profile-sample-use",
    "save-temps",
];

/// Decide from the command line alone. The size of the crate is judged after,
/// by [`big_enough`].
pub fn decide(i: &Invocation) -> Result<(), Local> {
    if i.query {
        return Err(Local::Query);
    }
    let input = match i.input.as_deref() {
        Some("-") | None => return Err(Local::NoSource),
        Some(input) => input,
    };
    if input.ends_with("build.rs")
        || i.crate_name
            .as_deref()
            .is_some_and(|name| name.starts_with("build_script_"))
    {
        return Err(Local::BuildScript);
    }
    if i.test {
        return Err(Local::NeedsLinker("test".into()));
    }
    // Without a crate type rustc makes a program.
    if i.crate_types.is_empty() {
        return Err(Local::NeedsLinker("bin".into()));
    }
    if let Some(kind) = i.crate_types.iter().find(|k| *k != "lib" && *k != "rlib") {
        return Err(Local::NeedsLinker(kind.clone()));
    }
    if i.codegen_option("incremental").is_some() {
        return Err(Local::Incremental);
    }
    if i.links_native {
        return Err(Local::NativeLibraries);
    }
    let local = |what: &str| Err(Local::ThisMachine(what.into()));
    if i.unusual {
        return local("-Z, --sysroot or an argument file");
    }
    if i.codegen_option("target-cpu") == Some("native") {
        return local("target-cpu=native");
    }
    if let Some(option) = LOCAL_CODEGEN.iter().find(|o| i.codegen_option(o).is_some()) {
        return local(option);
    }
    if i.target.as_deref().is_some_and(|t| t.ends_with(".json")) {
        return local("a target file");
    }
    if i.output.is_some() || i.out_dir.is_none() {
        return local("output outside --out-dir");
    }
    if let Some((kind, _)) = i
        .emit
        .iter()
        .find(|(kind, _)| !matches!(kind.as_str(), "dep-info" | "metadata" | "link"))
    {
        return local(&format!("--emit={kind}"));
    }
    Ok(())
}

/// Refuse a crate with fewer than `min` bytes of Rust source under `dirs`.
/// Counting stops as soon as there are enough.
pub fn big_enough(dirs: &[&Path], min: u64) -> Result<(), Local> {
    let mut total = 0;
    let mut stack: Vec<_> = dirs.iter().map(|d| d.to_path_buf()).collect();
    while let Some(dir) = stack.pop() {
        if total >= min {
            return Ok(());
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                if !crate::gather::skipped_dir(&path) {
                    stack.push(path);
                }
            } else if path.extension().is_some_and(|e| e == "rs") {
                total += entry.metadata().map_or(0, |m| m.len());
            }
        }
    }
    if total >= min {
        Ok(())
    } else {
        Err(Local::TooSmall(total))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::words;

    const LIB: &str = "--crate-name a src/lib.rs --crate-type lib --emit=dep-info,metadata,link \
                       --out-dir /o";

    fn of(line: &str) -> Result<(), Local> {
        decide(&Invocation::parse(&words(line)).unwrap())
    }

    #[test]
    fn a_library_is_sent() {
        assert_eq!(of(LIB), Ok(()));
        assert_eq!(
            of(&format!(
                "{LIB} -C opt-level=3 --target x86_64-unknown-linux-gnu"
            )),
            Ok(())
        );
    }

    #[test]
    fn what_cannot_or_should_not_leave_stays() {
        let with = |extra: &str| of(&format!("{LIB} {extra}")).unwrap_err();
        assert_eq!(of("-vV"), Err(Local::Query));
        assert_eq!(with("--print=cfg"), Local::Query);
        assert_eq!(of("--crate-type lib --out-dir /o"), Err(Local::NoSource));
        assert_eq!(
            of("--crate-name build_script_build build.rs --crate-type bin --out-dir /o"),
            Err(Local::BuildScript)
        );
        assert_eq!(
            with("--crate-type proc-macro"),
            Local::NeedsLinker("proc-macro".into())
        );
        assert_eq!(with("--test"), Local::NeedsLinker("test".into()));
        for kind in ["bin", "dylib", "cdylib", "staticlib"] {
            assert_eq!(
                with(&format!("--crate-type {kind}")),
                Local::NeedsLinker(kind.into())
            );
        }
        assert_eq!(
            of("src/main.rs --out-dir /o"),
            Err(Local::NeedsLinker("bin".into()))
        );
        assert_eq!(with("-C incremental=/i"), Local::Incremental);
        assert_eq!(with("-l static=z"), Local::NativeLibraries);
        for extra in [
            "-C target-cpu=native",
            "-Cprofile-use=/p",
            "-Z unstable-options",
            "--sysroot /s",
            "--emit=asm",
            "--target my.json",
            "-o /o/x",
        ] {
            assert!(matches!(with(extra), Local::ThisMachine(_)), "{extra}");
        }
    }

    #[test]
    fn small_crates_stay() {
        let dir = crate::temp::TempDir::new(&std::env::temp_dir()).unwrap();
        std::fs::write(dir.path().join("lib.rs"), [b' '; 100]).unwrap();
        std::fs::write(dir.path().join("data.bin"), [0; 1000]).unwrap();
        assert_eq!(big_enough(&[dir.path()], 100), Ok(()));
        assert_eq!(big_enough(&[dir.path()], 101), Err(Local::TooSmall(100)));
    }
}
