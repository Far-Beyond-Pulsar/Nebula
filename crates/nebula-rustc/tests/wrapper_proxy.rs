//! The wrapper keeping a cache proxy beside the compiles it runs through one.
//! Finding the proxy to stop it again needs `/proc`.
#![cfg(target_os = "linux")]

use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::time::{Duration, Instant};

fn free_address() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().to_string()
}

fn listening(addr: &str) -> bool {
    TcpStream::connect(addr).is_ok()
}

/// Stop every proxy that was told to listen at `addr`.
fn stop_proxy(addr: &str) {
    let wanted = format!("NEBULA_CACHE_PROXY={addr}");
    for entry in std::fs::read_dir("/proc").unwrap().flatten() {
        let path = entry.path();
        let of_proxy = std::fs::read(path.join("cmdline"))
            .is_ok_and(|c| String::from_utf8_lossy(&c).contains("nebula-cache-proxy"));
        let here = of_proxy
            && std::fs::read(path.join("environ"))
                .is_ok_and(|e| e.split(|b| *b == 0).any(|v| v == wanted.as_bytes()));
        if here {
            let pid = entry.file_name();
            Command::new("kill").arg(pid).status().unwrap();
        }
    }
}

fn wait_for(what: impl Fn() -> bool) -> bool {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) {
        if what() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}

/// The wrapper, told of the compiler `script`, with `echo` for a cache.
fn wrapper(proxy: &str, script: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_nebula-rustc"));
    command
        .args([script])
        .env_remove("NEBULA_COORDINATORS")
        .env("NEBULA_RUSTC_CACHE", "/bin/echo")
        .env("NEBULA_CACHE_NODES", "127.0.0.1:1")
        .env("NEBULA_CACHE_PASSWORD", "secret")
        .env("NEBULA_CACHE_PROXY", proxy);
    command
}

#[test]
fn a_proxy_is_started_and_started_again() {
    let addr = free_address();
    // The "cache" is a program that waits as long as it is told, so that the
    // compile is still running when the proxy dies.
    let mut command = wrapper(&addr, "3");
    command.env("NEBULA_RUSTC_CACHE", "/bin/sleep");
    let mut child = command.arg("0").spawn().unwrap();
    assert!(wait_for(|| listening(&addr)), "no proxy was started");
    stop_proxy(&addr);
    assert!(wait_for(|| listening(&addr)), "it was not started again");
    assert!(child.try_wait().unwrap().is_none());
    assert!(child.wait().unwrap().success());
    stop_proxy(&addr);
}

#[test]
fn without_a_proxy_the_compile_runs_without_the_cache() {
    let addr = free_address();
    // No password, so the proxy cannot start.
    let output = wrapper(&addr, "/bin/echo")
        .arg("compiled")
        .env_remove("NEBULA_CACHE_PASSWORD")
        .output()
        .unwrap();
    assert!(output.status.success());
    // Through the cache, which is `echo` too, the compiler's name would show.
    assert_eq!(output.stdout, b"compiled\n");
}
