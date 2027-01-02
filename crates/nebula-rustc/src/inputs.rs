//! What each compile read the last time, kept beside the report, so that a
//! compile the cache did not answer can say what changed.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::manifest::Manifest;

/// The folder is emptied when it holds more compiles than this.
const MAX_KEPT: usize = 20_000;
/// How many changed files or variables are named.
const NAMED: usize = 3;

/// Keep what `manifest` reads under `unit`, and say how it differs from what
/// was kept before. `report` is the report file; the folder is beside it.
pub fn changed(report: &Path, unit: &str, manifest: &Manifest) -> String {
    let mut folder = report.as_os_str().to_owned();
    folder.push(".inputs");
    let folder = PathBuf::from(folder);
    let unit: String = unit
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let file = folder.join(format!("{unit}.json"));
    let new = fingerprint(manifest);
    let old = std::fs::read(&file)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
    if old.is_none() && std::fs::read_dir(&folder).is_ok_and(|held| held.count() >= MAX_KEPT) {
        let _ = std::fs::remove_dir_all(&folder);
    }
    if std::fs::create_dir_all(&folder).is_ok() {
        let _ = std::fs::write(&file, new.to_string());
    }
    match old {
        None => "not built here before".into(),
        Some(old) => difference(&old, &new),
    }
}

/// The manifest, with its lists of named things as maps.
fn fingerprint(manifest: &Manifest) -> Value {
    let mut value = serde_json::to_value(manifest).unwrap_or_default();
    value["files"] = manifest
        .files
        .iter()
        .map(|f| (f.path.clone(), Value::from(f.blob.to_string())))
        .collect::<Map<_, _>>()
        .into();
    value["env"] = manifest
        .env
        .iter()
        .map(|(name, value)| (name.clone(), Value::from(value.clone())))
        .collect::<Map<_, _>>()
        .into();
    value
}

fn difference(old: &Value, new: &Value) -> String {
    let (Some(old), Some(new)) = (old.as_object(), new.as_object()) else {
        return "what was kept cannot be read".into();
    };
    let mut parts = Vec::new();
    for (key, value) in new {
        let before = old.get(key);
        if before == Some(value) {
            continue;
        }
        match (
            key.as_str(),
            before.and_then(Value::as_object),
            value.as_object(),
        ) {
            ("files" | "env", Some(before), Some(now)) => {
                let names: Vec<&String> = now
                    .keys()
                    .chain(before.keys().filter(|k| !now.contains_key(*k)))
                    .filter(|k| before.get(*k) != now.get(*k))
                    .collect();
                let shown: Vec<&str> = names.iter().take(NAMED).map(|n| n.as_str()).collect();
                let more = names.len() - shown.len();
                let more = if more > 0 {
                    format!(" and {more} more")
                } else {
                    String::new()
                };
                parts.push(format!("{key}: {}{more}", shown.join(", ")));
            }
            _ => parts.push(key.clone()),
        }
    }
    if parts.is_empty() {
        "same inputs as last time".into()
    } else {
        format!("changed: {}", parts.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn what_differs_is_named() {
        let old = json!({"args": ["a"], "env": {"A": "1", "B": "2"}, "files": {"x": "1"}});
        assert_eq!(difference(&old, &old), "same inputs as last time");
        let new = json!({"args": ["b"], "env": {"A": "1"}, "files": {"x": "2", "y": "1"}});
        assert_eq!(difference(&old, &new), "changed: args; env: B; files: x, y");
    }
}
