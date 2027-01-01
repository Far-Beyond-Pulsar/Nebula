//! A compile gathered here and run from a work root, with the original files
//! gone, gives outputs that a local build can link.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;

use nebula_proto::BlobId;
use nebula_rustc::args::Invocation;
use nebula_rustc::gather::{gather, Gathered};
use nebula_rustc::manifest::{decode, encode, Answer};
use nebula_rustc::run_compile;

struct Project {
    /// Removed with everything in it at the end of the test.
    root: PathBuf,
}

impl Project {
    fn new(name: &str) -> Self {
        let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .canonicalize()
            .unwrap()
            .join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        Self { root }
    }

    fn write(&self, path: &str, text: &str) -> PathBuf {
        let path = self.root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        path
    }

    fn path(&self, path: &str) -> String {
        self.root.join(path).to_str().unwrap().to_owned()
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn rustc() -> PathBuf {
    std::env::var_os("RUSTC").map_or_else(|| "rustc".into(), PathBuf::from)
}

fn words(line: String) -> Vec<String> {
    line.split_whitespace().map(str::to_owned).collect()
}

fn compile(cwd: &Path, args: &[String]) {
    let status = Command::new(rustc())
        .args(args)
        .current_dir(cwd)
        .status()
        .unwrap();
    assert!(status.success(), "rustc {args:?}");
}

/// Move the blobs into a store, as an agent holds them, and run the compile.
fn run_elsewhere(project: &Project, gathered: &Gathered) -> Result<Answer, String> {
    let store = project.root.join("agent/store");
    std::fs::create_dir_all(&store).unwrap();
    for (blob, path) in &gathered.blobs {
        std::fs::copy(path, store.join(blob.to_string())).unwrap();
    }
    let input = project.root.join("agent/input");
    std::fs::write(&input, encode(&gathered.manifest).unwrap()).unwrap();
    let output = project.root.join("agent/output");
    let originals: Vec<(&PathBuf, Vec<u8>)> = gathered
        .blobs
        .values()
        .map(|path| (path, std::fs::read(path).unwrap()))
        .collect();
    // Nothing of the project may be read from where it was.
    let moves = [("ws", "hidden"), ("deps", "hidden-deps")];
    for (from, to) in moves {
        std::fs::rename(project.root.join(from), project.root.join(to)).unwrap();
    }
    let fetch = |blob: BlobId| Ok(store.join(blob.to_string()));
    let ran = run_compile(&input, &fetch, &output, &AtomicBool::new(false), &|line| {
        println!("{line}")
    });
    for (from, to) in moves {
        std::fs::rename(project.root.join(to), project.root.join(from)).unwrap();
    }
    // Neither the agent's store nor the caller's files were written to.
    for (path, bytes) in originals {
        assert_eq!(std::fs::read(path).unwrap(), bytes, "{}", path.display());
    }
    for blob in gathered.blobs.keys() {
        let held = std::fs::read(store.join(blob.to_string())).unwrap();
        assert_eq!(BlobId::of(&held), *blob, "a blob in the store changed");
    }
    ran?;
    Ok(decode(&std::fs::read(output).unwrap()).unwrap())
}

/// A library `dep`, a procedural macro `mac` and a library `top` that uses
/// both, plus a module, an included file and an `OUT_DIR` file.
fn project(name: &str, extra: &str) -> (Project, Vec<String>, BTreeMap<String, String>) {
    let p = Project::new(name);
    p.write("ws/dep/src/lib.rs", "pub fn two() -> u32 { 2 }\n");
    p.write(
        "ws/mac/src/lib.rs",
        "extern crate proc_macro;\n#[proc_macro]\n\
         pub fn three(_: proc_macro::TokenStream) -> proc_macro::TokenStream \
         { \"3\".parse().unwrap() }\n",
    );
    p.write(
        "ws/top/src/lib.rs",
        &format!(
            "mod inner;\npub const TEXT: &str = include_str!(\"../text.txt\");\n\
             include!(concat!(env!(\"OUT_DIR\"), \"/made.rs\"));\n\
             pub fn sum() -> u32 {{ dep::two() + mac::three!() + inner::four() + MADE }}\n\
             pub fn here() -> &'static str {{ file!() }}\n{extra}\n"
        ),
    );
    p.write("ws/top/src/inner.rs", "pub fn four() -> u32 { 4 }\n");
    p.write("ws/top/text.txt", "included");
    p.write("ws/top/Cargo.toml", "[package]\nname = \"top\"\n");
    p.write("ws/out/made.rs", "pub const MADE: u32 = 5;\n");
    let ws = p.root.join("ws");
    let deps = p.path("deps");
    std::fs::create_dir_all(&deps).unwrap();
    compile(
        &ws,
        &words(format!(
            "--crate-name dep dep/src/lib.rs --edition=2021 --crate-type lib \
             --emit=metadata,link -C metadata=d1 -C extra-filename=-d1 --out-dir {deps}"
        )),
    );
    compile(
        &ws,
        &words(format!(
            "--crate-name mac mac/src/lib.rs --edition=2021 --crate-type proc-macro \
             --emit=link --extern proc_macro --out-dir {deps}"
        )),
    );
    let macro_file = format!(
        "{}mac{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let args = words(format!(
        "--crate-name top --edition=2021 top/src/lib.rs --error-format=json \
         --json=diagnostic-rendered-ansi,artifacts --crate-type lib \
         --emit=dep-info,metadata,link -C embed-bitcode=no -C debuginfo=2 \
         -C metadata=t1 -C extra-filename=-t1 --out-dir {deps} -L dependency={deps} \
         --extern dep={deps}/libdep-d1.rmeta --extern mac={deps}/{macro_file}"
    ));
    let env = BTreeMap::from([
        ("CARGO_MANIFEST_DIR".to_owned(), p.path("ws/top")),
        ("CARGO_PKG_NAME".to_owned(), "top".to_owned()),
        ("OUT_DIR".to_owned(), p.path("ws/out")),
    ]);
    (p, args, env)
}

fn gathered(p: &Project, args: &[String], env: &BTreeMap<String, String>) -> Gathered {
    let i = Invocation::parse(args).unwrap();
    gather(&rustc(), &i, &p.root.join("ws"), env, 1 << 30).unwrap()
}

const OUTPUTS: [&str; 3] = ["libtop-t1.rlib", "libtop-t1.rmeta", "top-t1.d"];

#[test]
fn a_compile_run_elsewhere_can_be_linked() {
    let (p, args, env) = project("link", "");
    let ws = p.root.join("ws");
    let deps = p.root.join("deps");

    let mut command = Command::new(rustc());
    let local = command
        .args(&args)
        .envs(&env)
        .current_dir(&ws)
        .output()
        .unwrap();
    assert!(
        local.status.success(),
        "{}",
        String::from_utf8_lossy(&local.stderr)
    );
    let locally: Vec<Vec<u8>> = OUTPUTS
        .iter()
        .map(|name| {
            let bytes = std::fs::read(deps.join(name)).unwrap();
            std::fs::remove_file(deps.join(name)).unwrap();
            bytes
        })
        .collect();

    let gathered = gathered(&p, &args, &env);
    let sent: Vec<&str> = gathered
        .manifest
        .files
        .iter()
        .map(|f| f.path.as_str())
        .collect();
    for file in [
        "ws/top/src/inner.rs",
        "ws/top/text.txt",
        "ws/out/made.rs",
        "deps/libdep-d1.rmeta",
    ] {
        assert!(
            sent.contains(&p.path(file).as_str()),
            "{file} is not in {sent:?}"
        );
    }

    let answer = run_elsewhere(&p, &gathered).unwrap();
    let stderr = String::from_utf8(answer.stderr.clone()).unwrap();
    assert_eq!(answer.code, 0, "{stderr}");
    // Cargo reads where each artifact is from these lines.
    for name in OUTPUTS {
        assert!(
            stderr.contains(&format!("\"{}/{name}\"", p.path("deps"))),
            "{stderr}"
        );
    }
    let mut names: Vec<&str> = answer
        .files
        .iter()
        .map(|f| Path::new(&f.path).file_name().unwrap().to_str().unwrap())
        .collect();
    names.sort_unstable();
    assert_eq!(names, OUTPUTS);
    for file in &answer.files {
        assert_eq!(Path::new(&file.path).parent(), Some(deps.as_path()));
        std::fs::write(&file.path, &file.bytes).unwrap();
    }
    for (name, local) in OUTPUTS.iter().zip(&locally) {
        let remote = std::fs::read(deps.join(name)).unwrap();
        println!(
            "{name}: {} bytes here, {} elsewhere, identical: {}",
            local.len(),
            remote.len(),
            *local == remote
        );
    }
    let dep_info = std::fs::read(deps.join("top-t1.d")).unwrap();
    assert_eq!(
        String::from_utf8_lossy(&dep_info),
        String::from_utf8_lossy(&locally[2])
    );

    let main = p.write(
        "ws/main.rs",
        "fn main() { print!(\"{} {} {}\", top::sum(), top::TEXT, top::here()) }\n",
    );
    let program = p.root.join("program");
    compile(
        &ws,
        &words(format!(
            "{} --edition=2021 --extern top={deps}/libtop-t1.rlib -L dependency={deps} -o {}",
            main.display(),
            program.display(),
            deps = deps.display(),
        )),
    );
    let said = Command::new(program).output().unwrap().stdout;
    assert_eq!(String::from_utf8_lossy(&said), "14 included top/src/lib.rs");
}

#[test]
fn a_path_a_crate_keeps_is_the_callers() {
    let (p, args, env) = project(
        "baked",
        "pub const HOME: &str = env!(\"CARGO_MANIFEST_DIR\");",
    );
    // The agent has none of the files where the caller has them.
    let answer = run_elsewhere(&p, &gathered(&p, &args, &env)).unwrap();
    assert_eq!(answer.code, 0);
    for file in &answer.files {
        std::fs::write(&file.path, &file.bytes).unwrap();
    }
    let main = p.write("ws/main.rs", "fn main() { print!(\"{}\", top::HOME) }\n");
    let program = p.root.join("program");
    let deps = p.path("deps");
    compile(
        &p.root.join("ws"),
        &words(format!(
            "{} --edition=2021 --extern top={deps}/libtop-t1.rlib -L dependency={deps} -o {}",
            main.display(),
            program.display(),
        )),
    );
    let said = Command::new(program).output().unwrap().stdout;
    let said = PathBuf::from(String::from_utf8(said).unwrap());
    // Repeated separators name the same folder.
    assert_eq!(said.canonicalize().unwrap(), p.root.join("ws/top"));
}

#[test]
fn a_library_named_by_two_paths_and_a_rebuild_change_no_original() {
    let (p, mut args, env) = project("twice", "");
    // As cargo writes some paths: through a folder and back.
    for arg in &mut args {
        if arg.starts_with("dep=") {
            *arg = format!("dep={}/../deps/libdep-d1.rmeta", p.path("ws"));
        }
    }
    let gathered = gathered(&p, &args, &env);
    for _ in 0..3 {
        // The second and third are rebuilds over what the first wrote.
        let answer = run_elsewhere(&p, &gathered).unwrap();
        assert_eq!(
            answer.code,
            0,
            "{}",
            String::from_utf8_lossy(&answer.stderr)
        );
        for file in &answer.files {
            std::fs::write(&file.path, &file.bytes).unwrap();
        }
    }
}

#[test]
fn a_compile_error_is_an_answer() {
    let (p, args, env) = project("error", "");
    let mut gathered = gathered(&p, &args, &env);
    // The source the agent gets is not the source that was looked at.
    let broken = p.write("broken.rs", "pub fn broken( {}\n");
    let bytes = std::fs::read(&broken).unwrap();
    let main = p.path("ws/top/src/lib.rs");
    let file = gathered
        .manifest
        .files
        .iter_mut()
        .find(|f| f.path == main)
        .unwrap();
    file.blob = BlobId::of(&bytes);
    gathered.blobs.insert(file.blob, broken);
    let answer = run_elsewhere(&p, &gathered).unwrap();
    assert_ne!(answer.code, 0);
    assert!(answer.files.is_empty());
    let stderr = String::from_utf8_lossy(&answer.stderr);
    assert!(
        stderr.contains("\"file_name\":\"top/src/lib.rs\""),
        "{stderr}"
    );
}
