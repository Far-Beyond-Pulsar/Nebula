//! Which compiles are worth sending to the cluster.

use std::fmt;
use std::path::Path;

use crate::args::Invocation;

/// Why a compile runs on this machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Local {
    Query,
    NoSource,
    /// Something only this machine has or can do.
    ThisMachine(String),
    TooSmall(u64),
}

impl fmt::Display for Local {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Local::Query => f.write_str("a query, not a compile"),
            Local::NoSource => f.write_str("no source file"),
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
    if matches!(i.input.as_deref(), Some("-") | None) {
        return Err(Local::NoSource);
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
    fn programs_build_scripts_and_macros_are_sent_too() {
        for extra in [
            "--crate-type proc-macro",
            "--crate-type bin",
            "--crate-type cdylib",
            "--test",
            "-C incremental=/i",
            "-l static=z",
        ] {
            assert_eq!(of(&format!("{LIB} {extra}")), Ok(()), "{extra}");
        }
        assert_eq!(
            of("--crate-name build_script_build build.rs --crate-type bin --out-dir /o"),
            Ok(())
        );
    }

    #[test]
    fn what_only_this_machine_can_do_stays() {
        let with = |extra: &str| of(&format!("{LIB} {extra}")).unwrap_err();
        assert_eq!(of("-vV"), Err(Local::Query));
        assert_eq!(with("--print=cfg"), Local::Query);
        assert_eq!(of("--crate-type lib --out-dir /o"), Err(Local::NoSource));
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
