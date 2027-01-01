//! The wrapper cargo calls as `RUSTC_WRAPPER`.

use nebula_rustc::config::Config;
use nebula_rustc::wrapper::{run, Call};

fn main() {
    let Some(call) = Call::read(std::env::args_os().skip(1).collect()) else {
        eprintln!("nebula-rustc is a compiler wrapper: set RUSTC_WRAPPER to it for cargo");
        std::process::exit(2);
    };
    std::process::exit(run(&Config::from_env(), &call));
}
