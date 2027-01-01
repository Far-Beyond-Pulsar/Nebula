//! The proxy between this machine's sccache and the cluster of the shared
//! cache; see [`nebula_rustc::proxy`]. `nebula-rustc` starts it, and it can
//! also be run by itself.
//!
//! It is told, through the environment, `NEBULA_CACHE_PROXY` (the address it
//! listens at), `NEBULA_CACHE_NODES`, `NEBULA_CACHE_PASSWORD`,
//! `NEBULA_CACHE_READ_MS` and `NEBULA_CACHE_WRITE_MS`.

use std::net::TcpListener;

use nebula_rustc::proxy::{serve, Settings};

fn main() {
    let var = |name: &str| std::env::var(name).ok();
    let settings = match Settings::from_env(var) {
        Ok(settings) => settings,
        Err(error) => {
            eprintln!("nebula-cache-proxy: {error}");
            std::process::exit(2);
        }
    };
    let addr = var("NEBULA_CACHE_PROXY").unwrap_or_else(|| "127.0.0.1:6390".into());
    match TcpListener::bind(&addr) {
        Ok(listener) => {
            println!("nebula-cache-proxy: listening at {addr}");
            serve(listener, settings);
        }
        // Another compile started one first, which is what was wanted.
        Err(error) if error.kind() == std::io::ErrorKind::AddrInUse => {}
        Err(error) => {
            eprintln!("nebula-cache-proxy: cannot listen at {addr}: {error}");
            std::process::exit(1);
        }
    }
}
