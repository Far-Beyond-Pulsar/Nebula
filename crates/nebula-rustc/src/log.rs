//! The debug log. The wrapper writes nothing to its own output, which cargo
//! reads as the compiler's.

use std::io::Write;
use std::path::Path;

/// The log is started again when it passes this size.
const MAX_LOG: u64 = 16 << 20;

pub fn line(log: Option<&Path>, text: &str) {
    let Some(log) = log else { return };
    let full = std::fs::metadata(log).is_ok_and(|m| m.len() > MAX_LOG);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(!full)
        .truncate(full)
        .open(log);
    if let Ok(mut file) = file {
        // One write, so that compiles running at once do not mix their lines.
        let _ = file.write_all(format!("[{}] {text}\n", std::process::id()).as_bytes());
    }
}
