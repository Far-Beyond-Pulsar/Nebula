//! Reading a rustc command line.
//!
//! The arguments are kept as a list of [`Arg`]s that says which parts are
//! paths, so that an agent can move them under its work root without reading
//! them a second time. An argument this module does not know makes
//! [`Invocation::parse`] fail, and the compile then runs locally.

use serde::{Deserialize, Serialize};

/// One argument, split where a path starts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Arg {
    Text(String),
    /// `before` and `path` written as one argument ("dependency=" and a
    /// folder).
    Path {
        before: String,
        path: String,
    },
    /// The value of `--remap-path-prefix`.
    Remap {
        from: String,
        to: String,
    },
}

/// What the wrapper needs to know of one compile.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Invocation {
    pub args: Vec<Arg>,
    pub input: Option<String>,
    pub crate_name: Option<String>,
    pub crate_types: Vec<String>,
    /// Each kind of `--emit`, with its path if one was given.
    pub emit: Vec<(String, Option<String>)>,
    pub out_dir: Option<String>,
    pub output: Option<String>,
    pub externs: Vec<String>,
    /// The `-C` options, as "name" or "name=value".
    pub codegen: Vec<String>,
    pub target: Option<String>,
    /// `--print`, `-V` or `--version`: a question, not a compile.
    pub query: bool,
    pub test: bool,
    /// `-l` was given.
    pub links_native: bool,
    /// The folders given with `-L` that are not for dependencies.
    pub search_dirs: Vec<String>,
    /// `-Z`, `--sysroot` or an `@` file was given.
    pub unusual: bool,
}

/// Flags that take a value which holds no path.
const VALUED: &[&str] = &[
    "--edition",
    "--cfg",
    "--check-cfg",
    "--cap-lints",
    "--error-format",
    "--json",
    "--color",
    "--diagnostic-width",
    "--remap-path-scope",
    "--allow",
    "--warn",
    "--deny",
    "--forbid",
    "--force-warn",
    "-A",
    "-W",
    "-D",
    "-F",
];

impl Invocation {
    /// Read `args`, which do not include the compiler itself. The error names
    /// the argument that is not understood.
    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut out = Invocation::default();
        let mut rest = args.iter();
        while let Some(arg) = rest.next() {
            if arg.starts_with('@') {
                out.unusual = true;
                out.text(arg);
                continue;
            }
            if !arg.starts_with('-') || arg == "-" {
                if out.input.is_some() {
                    return Err(arg.clone());
                }
                out.input = Some(arg.clone());
                out.args.push(Arg::Path {
                    before: String::new(),
                    path: arg.clone(),
                });
                continue;
            }
            match arg.as_str() {
                "--test" => out.test = true,
                "-V" | "-vV" | "--version" | "--help" | "-h" => out.query = true,
                "-g" | "-O" | "-v" | "--verbose" => {}
                _ => {
                    out.valued(arg, &mut rest)?;
                    continue;
                }
            }
            out.text(arg);
        }
        Ok(out)
    }

    fn text(&mut self, text: &str) {
        self.args.push(Arg::Text(text.to_owned()));
    }

    /// An argument with a value, written as one word or two.
    fn valued<'a>(
        &mut self,
        arg: &str,
        rest: &mut impl Iterator<Item = &'a String>,
    ) -> Result<(), String> {
        let (flag, attached) = if arg.starts_with("--") {
            match arg.split_once('=') {
                Some((flag, value)) => (flag, Some(value.to_owned())),
                None => (arg, None),
            }
        } else {
            match arg.split_at_checked(2) {
                Some((flag, value)) if !value.is_empty() => (flag, Some(value.to_owned())),
                _ => (arg, None),
            }
        };
        let value = match attached {
            Some(value) => value,
            None => rest.next().cloned().ok_or_else(|| arg.to_owned())?,
        };
        self.text(flag);
        match flag {
            "--crate-name" => self.crate_name = Some(value.clone()),
            "--crate-type" => self.crate_types.extend(value.split(',').map(str::to_owned)),
            "--emit" => return self.take_emit(&value),
            "--out-dir" => {
                self.out_dir = Some(value.clone());
                self.path("", &value);
                return Ok(());
            }
            "-o" => {
                self.output = Some(value.clone());
                self.path("", &value);
                return Ok(());
            }
            "--extern" => {
                match value.split_once('=') {
                    Some((name, path)) => {
                        self.externs.push(path.to_owned());
                        self.path(&format!("{name}="), path);
                    }
                    None => self.text(&value),
                }
                return Ok(());
            }
            "-L" => {
                match value.split_once('=') {
                    Some((kind, path)) => {
                        if kind != "dependency" {
                            self.search_dirs.push(path.to_owned());
                        }
                        self.path(&format!("{kind}="), path);
                    }
                    None => {
                        self.search_dirs.push(value.clone());
                        self.path("", &value);
                    }
                }
                return Ok(());
            }
            "--remap-path-prefix" => {
                let (from, to) = value.rsplit_once('=').ok_or_else(|| arg.to_owned())?;
                self.args.push(Arg::Remap {
                    from: from.to_owned(),
                    to: to.to_owned(),
                });
                return Ok(());
            }
            "-l" => self.links_native = true,
            "-C" | "--codegen" => self.codegen.push(value.clone()),
            "--target" => self.target = Some(value.clone()),
            "--print" => self.query = true,
            "-Z" | "--sysroot" => self.unusual = true,
            flag if VALUED.contains(&flag) => {}
            _ => return Err(arg.to_owned()),
        }
        self.text(&value);
        Ok(())
    }

    fn path(&mut self, before: &str, path: &str) {
        self.args.push(Arg::Path {
            before: before.to_owned(),
            path: path.to_owned(),
        });
    }

    /// `--emit` is written as one argument for each kind, so that each path
    /// can be moved on its own.
    fn take_emit(&mut self, value: &str) -> Result<(), String> {
        // The "--emit" already pushed is the first kind's.
        self.args.pop();
        for item in value.split(',') {
            self.text("--emit");
            match item.split_once('=') {
                Some((kind, path)) => {
                    self.emit.push((kind.to_owned(), Some(path.to_owned())));
                    self.path(&format!("{kind}="), path);
                }
                None => {
                    self.emit.push((item.to_owned(), None));
                    self.text(item);
                }
            }
        }
        Ok(())
    }

    /// Whether the compile runs a linker.
    pub fn links(&self) -> bool {
        self.test
            || self.crate_types.is_empty()
            || self
                .crate_types
                .iter()
                .any(|k| !matches!(k.as_str(), "lib" | "rlib" | "staticlib"))
    }

    /// Leave out incremental compiling, which needs what the last build left on
    /// this machine.
    pub fn without_incremental(&mut self) {
        let incremental = |text: &str| text.starts_with("incremental=");
        let mut kept: Vec<Arg> = Vec::with_capacity(self.args.len());
        for arg in std::mem::take(&mut self.args) {
            match &arg {
                Arg::Text(value) if incremental(value) => {
                    if matches!(kept.last(), Some(Arg::Text(flag)) if flag == "-C" || flag == "--codegen")
                    {
                        kept.pop();
                        continue;
                    }
                }
                _ => {}
            }
            kept.push(arg);
        }
        self.args = kept;
        self.codegen.retain(|option| !incremental(option));
    }

    /// The value of the `-C` option `name`, if it was given.
    pub fn codegen_option(&self, name: &str) -> Option<&str> {
        self.codegen.iter().rev().find_map(|option| {
            let (key, value) = option.split_once('=').unwrap_or((option, ""));
            (key.replace('_', "-") == name).then_some(value)
        })
    }
}

/// `args` as strings, with every path passed through `path`.
pub fn render(args: &[Arg], mut path: impl FnMut(&str) -> String) -> Vec<String> {
    args.iter()
        .map(|arg| match arg {
            Arg::Text(text) => text.clone(),
            Arg::Path { before, path: p } => format!("{before}{}", path(p)),
            Arg::Remap { from, to } => format!("{}={to}", path(from)),
        })
        .collect()
}

/// Windows takes no command line of more than 32,767 characters.
const LONGEST_COMMAND_LINE: usize = 30_000;

/// Give `command`, which runs rustc, the arguments `args`: through a file in
/// `scratch` (`@file`, a line for each) when the line would be too long.
pub fn give(
    command: &mut std::process::Command,
    args: Vec<String>,
    scratch: &std::path::Path,
) -> std::io::Result<()> {
    let length: usize = args.iter().map(|a| a.len() + 3).sum();
    if length < LONGEST_COMMAND_LINE || args.iter().any(|a| a.contains(['\n', '\r'])) {
        command.args(args);
        return Ok(());
    }
    let file = scratch.join("arguments");
    std::fs::write(&file, args.join("\n"))?;
    let mut arg = std::ffi::OsString::from("@");
    arg.push(file);
    command.arg(arg);
    Ok(())
}

#[cfg(test)]
pub(crate) fn words(line: &str) -> Vec<String> {
    line.split_whitespace().map(str::to_owned).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cargo_command_line_is_read() {
        let i = Invocation::parse(&words(
            "--crate-name top --edition=2021 top/src/lib.rs --error-format=json \
             --json=artifacts --crate-type lib --emit=dep-info,metadata,link \
             -C embed-bitcode=no -Cdebuginfo=2 --cfg feature=\"a\" -C metadata=1 \
             -C extra-filename=-f8 --out-dir /t/out -L dependency=/t/deps \
             --extern mid=/t/deps/libmid.rmeta --cap-lints allow",
        ))
        .unwrap();
        assert_eq!(i.crate_name.as_deref(), Some("top"));
        assert_eq!(i.input.as_deref(), Some("top/src/lib.rs"));
        assert_eq!(i.crate_types, ["lib"]);
        assert_eq!(i.out_dir.as_deref(), Some("/t/out"));
        assert_eq!(i.externs, ["/t/deps/libmid.rmeta"]);
        assert_eq!(i.codegen_option("debuginfo"), Some("2"));
        assert_eq!(i.codegen_option("extra-filename"), Some("-f8"));
        assert_eq!(
            i.emit.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(),
            ["dep-info", "metadata", "link"]
        );
        assert!(!i.query && !i.test && !i.unusual && !i.links_native);
    }

    #[test]
    fn paths_are_found_in_every_place_they_are_written() {
        let i = Invocation::parse(&words(
            "src/lib.rs --out-dir=/o --emit=dep-info=/d/x.d,link -L/l -L native=/n \
             --extern proc_macro --remap-path-prefix /a=b",
        ))
        .unwrap();
        let moved = render(&i.args, |p| format!("/root{p}"));
        assert_eq!(
            moved,
            words(
                "/rootsrc/lib.rs --out-dir /root/o --emit dep-info=/root/d/x.d --emit link \
                 -L /root/l -L native=/root/n --extern proc_macro --remap-path-prefix /root/a=b"
            )
        );
    }

    #[test]
    fn incremental_is_left_out() {
        let mut i = Invocation::parse(&words(
            "a.rs -C incremental=/i -Cincremental=/j -C opt-level=3",
        ))
        .unwrap();
        i.without_incremental();
        assert_eq!(render(&i.args, str::to_owned), words("a.rs -C opt-level=3"));
    }

    #[test]
    fn queries_and_unknown_arguments_are_told_apart() {
        for line in ["-vV", "--print=cfg", "--print sysroot", "-V"] {
            assert!(Invocation::parse(&words(line)).unwrap().query, "{line}");
        }
        assert!(Invocation::parse(&words("--what-is-this x")).is_err());
        assert!(Invocation::parse(&words("a.rs b.rs")).is_err());
        assert!(Invocation::parse(&words("--crate-name")).is_err());
        assert!(Invocation::parse(&words("@args")).unwrap().unusual);
    }
}

#[cfg(test)]
mod give_tests {
    #[test]
    fn a_long_command_line_goes_through_a_file() {
        let dir = std::env::temp_dir().join(format!("nebula-args-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let given = |args: Vec<String>| {
            let mut command = std::process::Command::new("rustc");
            super::give(&mut command, args, &dir).unwrap();
            command.get_args().map(|a| a.to_owned()).collect::<Vec<_>>()
        };
        assert_eq!(given(vec!["a".into(), "b".into()]).len(), 2);
        let long: Vec<String> = (0..2_000).map(|n| format!("--cfg=feature_{n}")).collect();
        let passed = given(long.clone());
        assert_eq!(passed.len(), 1);
        assert!(passed[0].to_str().unwrap().starts_with('@'));
        let written = std::fs::read_to_string(dir.join("arguments")).unwrap();
        assert_eq!(written.lines().collect::<Vec<_>>(), long);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
