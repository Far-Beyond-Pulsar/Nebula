//! `nebula-rustc` can write a JSON line for each compile, with where it ran
//! (`NEBULA_RUSTC_REPORT`). The cluster never hears of a compile that stayed on
//! the machine that asked, so this file is the only way to show those.

use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::time::Duration;

use crate::collect::{lock, Shared};

/// The most bytes read in one pass.
const PASS: u64 = 1 << 20;
const FIELDS: [&str; 9] = [
    "crate", "package", "version", "place", "machine", "code", "why", "start_ms", "end_ms",
];

/// The complete lines of `path` after `offset`, and the offset to read from
/// next. A file that became shorter was started again.
pub fn read(path: &PathBuf, offset: u64) -> (Vec<serde_json::Value>, u64) {
    let Ok(mut file) = std::fs::File::open(path) else {
        return (Vec::new(), offset);
    };
    let length = file.metadata().map_or(0, |m| m.len());
    let offset = if length < offset { 0 } else { offset };
    let mut bytes = Vec::new();
    if file.seek(SeekFrom::Start(offset)).is_err()
        || file.take(PASS).read_to_end(&mut bytes).is_err()
    {
        return (Vec::new(), offset);
    }
    let end = match bytes.iter().rposition(|&b| b == b'\n') {
        Some(last) => last + 1,
        // A line longer than a pass is not one of the report's: pass over it.
        None if bytes.len() as u64 == PASS => return (Vec::new(), offset + PASS),
        None => return (Vec::new(), offset),
    };
    let lines = bytes[..end]
        .split(|&b| b == b'\n')
        .filter_map(|line| serde_json::from_slice::<serde_json::Value>(line).ok())
        .filter_map(|line| {
            let object = line.as_object()?;
            Some(serde_json::Value::Object(
                FIELDS
                    .iter()
                    .filter_map(|&f| Some((f.to_owned(), object.get(f)?.clone())))
                    .collect(),
            ))
        })
        .collect();
    (lines, offset + end as u64)
}

/// Take in the lines of the report as they are written.
pub async fn tail(path: PathBuf, state: Shared) {
    let mut offset = 0;
    loop {
        let (lines, next) = read(&path, offset);
        offset = next;
        if !lines.is_empty() {
            let mut state = lock(&state);
            for line in lines {
                state.compile(line);
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}
