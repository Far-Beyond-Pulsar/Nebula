//! The JSON files the command reads. Paths in them are relative to the folder
//! the file is in.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use nebula_client::proto::wire::Requirements;
use nebula_client::proto::{BuilderInfo, BuilderRef, JobId, LaneKind};
use nebula_client::{sign, Key, NewFile, NewPlugin};
use serde::de::DeserializeOwned;
use serde::Deserialize;

use crate::Failure;

fn json<T: DeserializeOwned>(path: &Path) -> Result<T, Failure> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?)
}

fn beside(file: &Path, path: &Path) -> PathBuf {
    file.parent().unwrap_or(Path::new("")).join(path)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lane {
    #[default]
    Cpu,
    Gpu,
}

impl From<Lane> for LaneKind {
    fn from(lane: Lane) -> Self {
        match lane {
            Lane::Cpu => LaneKind::Cpu,
            Lane::Gpu => LaneKind::Gpu,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Needs {
    os: Option<String>,
    arch: Option<String>,
    toolchain: Option<String>,
    memory_bytes: u64,
    video_memory_bytes: u64,
    gpu: Option<String>,
}

impl From<Needs> for Requirements {
    fn from(needs: Needs) -> Self {
        Requirements {
            os: needs.os,
            arch: needs.arch,
            toolchain: needs.toolchain,
            memory_bytes: needs.memory_bytes,
            video_memory_bytes: needs.video_memory_bytes,
            gpu: needs.gpu,
        }
    }
}

/// One job of a build file.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    /// Names the job in `needs` and in what is printed.
    pub name: String,
    pub builder: String,
    pub version: u32,
    #[serde(default)]
    pub lane: Lane,
    /// The input as text. A job has this or `input_file`, or an empty input.
    input: Option<String>,
    input_file: Option<PathBuf>,
    /// The names of jobs listed before this one.
    #[serde(default)]
    needs: Vec<String>,
    #[serde(default)]
    pub requirements: Needs,
    #[serde(default)]
    pub expected_ms: u64,
}

impl Job {
    /// The bytes of the input, for the build file at `file`.
    pub fn input_bytes(&self, file: &Path) -> Result<Vec<u8>, Failure> {
        match (&self.input, &self.input_file) {
            (Some(_), Some(_)) => {
                Err(format!("job {} has both input and input_file", self.name).into())
            }
            (Some(text), None) => Ok(text.clone().into_bytes()),
            (None, Some(path)) => {
                let path = beside(file, path);
                Ok(std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?)
            }
            (None, None) => Ok(Vec::new()),
        }
    }
}

/// A build as `submit` and `check` read it.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildFile {
    #[serde(default)]
    pub label: String,
    /// The build's id; a new one when left out.
    pub build: Option<uuid::Uuid>,
    pub jobs: Vec<Job>,
}

impl BuildFile {
    pub fn read(path: &Path) -> Result<Self, Failure> {
        json(path)
    }

    /// For each job, the ids of those it needs.
    pub fn needs(&self) -> Result<Vec<Vec<JobId>>, Failure> {
        let mut ids: BTreeMap<&str, JobId> = BTreeMap::new();
        let mut all = Vec::new();
        for (job, id) in self.jobs.iter().zip((0..).map(JobId)) {
            let needs = job
                .needs
                .iter()
                .map(|name| {
                    ids.get(name.as_str()).copied().ok_or_else(|| {
                        format!(
                            "job {} needs {name}, which is not listed before it",
                            job.name
                        )
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            all.push(needs);
            if ids.insert(&job.name, id).is_some() {
                return Err(format!("two jobs are named {}", job.name).into());
            }
        }
        Ok(all)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Builder {
    id: String,
    version: u32,
    #[serde(default)]
    lane: Lane,
}

/// A file of a manifest: a path alone, or a path with the name it gets.
#[derive(Deserialize)]
#[serde(untagged)]
enum File {
    Path(PathBuf),
    Named { path: PathBuf, name: String },
}

/// A plugin as `plugins add` reads it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginManifest {
    id: String,
    version: String,
    host_version: String,
    builders: Vec<Builder>,
    /// The files of each platform ("linux-x86_64").
    files: BTreeMap<String, Vec<File>>,
}

impl PluginManifest {
    pub fn read(path: &Path) -> Result<NewPlugin, Failure> {
        json::<Self>(path)?.plugin(path)
    }

    fn plugin(self, manifest: &Path) -> Result<NewPlugin, Failure> {
        let mut files = Vec::new();
        for (platform, listed) in self.files {
            for file in listed {
                let (path, name) = match file {
                    File::Path(path) => {
                        let name = path
                            .file_name()
                            .and_then(|name| name.to_str())
                            .ok_or_else(|| format!("{} names no file", path.display()))?
                            .to_owned();
                        (path, name)
                    }
                    File::Named { path, name } => (path, name),
                };
                files.push(NewFile {
                    platform: platform.clone(),
                    name,
                    path: beside(manifest, &path),
                });
            }
        }
        let builders = self
            .builders
            .into_iter()
            .map(|builder| BuilderInfo {
                builder: BuilderRef {
                    id: builder.id,
                    version: builder.version,
                },
                plugin: self.id.clone(),
                lane: builder.lane.into(),
            })
            .collect();
        Ok(NewPlugin {
            id: self.id,
            version: self.version,
            host_version: self.host_version,
            builders,
            files,
        })
    }
}

/// The signing key in the file at `path`: the secret alone, or among the lines
/// that `keygen` prints.
pub fn signing_key(path: &Path) -> Result<sign::Private, Failure> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let secret = text
        .lines()
        .find_map(|line| line.trim().strip_prefix("NEBULA_PLUGIN_SIGN_SECRET="))
        .unwrap_or(&text);
    let key: Key = secret
        .parse()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(sign::Private::new(&key))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_build_file_names_what_its_jobs_need() {
        let file: BuildFile = serde_json::from_str(
            r#"{"label": "demo", "jobs": [
                {"name": "a", "builder": "demo.upper", "version": 1, "input": "hi"},
                {"name": "b", "builder": "demo.join", "version": 2, "lane": "gpu",
                 "needs": ["a"], "requirements": {"os": "linux"}}
            ]}"#,
        )
        .unwrap();
        assert_eq!(file.needs().unwrap(), [vec![], vec![JobId(0)]]);
        assert_eq!(file.jobs[1].lane, Lane::Gpu);
        assert_eq!(
            file.jobs[0].input_bytes(Path::new("b.json")).unwrap(),
            b"hi"
        );
    }

    #[test]
    fn a_job_cannot_need_one_listed_after_it() {
        let file: BuildFile = serde_json::from_str(
            r#"{"jobs": [{"name": "a", "builder": "x", "version": 1, "needs": ["a"]}]}"#,
        )
        .unwrap();
        assert!(file.needs().is_err());
    }

    #[test]
    fn a_manifest_places_files_beside_itself() {
        let manifest: PluginManifest = serde_json::from_str(
            r#"{"id": "demo", "version": "1.0.0", "host_version": "h",
                "builders": [{"id": "demo.upper", "version": 1}],
                "files": {"linux-x86_64": ["out/libdemo.so", {"path": "a", "name": "b"}]}}"#,
        )
        .unwrap();
        let plugin = manifest.plugin(Path::new("/m/demo.json")).unwrap();
        assert_eq!(plugin.files[0].name, "libdemo.so");
        assert_eq!(plugin.files[0].path, Path::new("/m/out/libdemo.so"));
        assert_eq!(plugin.files[1].name, "b");
        assert_eq!(plugin.builders[0].plugin, "demo");
    }
}
