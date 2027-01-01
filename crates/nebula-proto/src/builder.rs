use serde::{Deserialize, Serialize};

use crate::LaneKind;

/// One version of one kind of work.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BuilderRef {
    /// The builder's id ("bake.lightmap").
    pub id: String,
    /// Changed whenever the same input may give a different output. A job runs
    /// only on a builder of exactly this version.
    pub version: u32,
}

/// A builder somewhere can run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuilderInfo {
    pub builder: BuilderRef,
    /// The plugin that registered it, or the engine.
    pub plugin: String,
    pub lane: LaneKind,
}

/// The builders a cluster (or one machine) offers.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginSet {
    /// Which set this is. The leaders number each change, and a build keeps
    /// the set it was accepted under; 0 is a machine's own builders.
    pub number: u64,
    pub builders: Vec<BuilderInfo>,
}

/// Why a [`PluginSet`] cannot run a build.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
pub enum Mismatch {
    #[error("no builder \"{}\"", .0.id)]
    Missing(BuilderRef),
    #[error("builder \"{}\" is version {offered} there, not {}", .needed.id, .needed.version)]
    Version { needed: BuilderRef, offered: u32 },
}

impl PluginSet {
    /// What of `needed` this set cannot run, once for each builder. Empty when
    /// the build will work.
    pub fn check<'a>(&self, needed: impl IntoIterator<Item = &'a BuilderRef>) -> Vec<Mismatch> {
        let mut seen = Vec::new();
        let mut mismatches = Vec::new();
        for needed in needed {
            if seen.contains(&needed) {
                continue;
            }
            seen.push(needed);
            let mut offered = None;
            for info in &self.builders {
                if info.builder.id == needed.id {
                    offered = Some(info.builder.version);
                    if offered == Some(needed.version) {
                        break;
                    }
                }
            }
            match offered {
                Some(version) if version == needed.version => {}
                Some(offered) => mismatches.push(Mismatch::Version {
                    needed: needed.clone(),
                    offered,
                }),
                None => mismatches.push(Mismatch::Missing(needed.clone())),
            }
        }
        mismatches
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn builder(id: &str, version: u32) -> BuilderRef {
        BuilderRef {
            id: id.into(),
            version,
        }
    }

    #[test]
    fn a_build_needs_every_builder_at_its_exact_version() {
        let set = PluginSet {
            number: 3,
            builders: vec![BuilderInfo {
                builder: builder("a", 2),
                plugin: "p".into(),
                lane: LaneKind::Cpu,
            }],
        };
        let needed = [
            builder("a", 2),
            builder("a", 1),
            builder("b", 1),
            builder("b", 1),
        ];
        assert_eq!(
            set.check(&needed),
            [
                Mismatch::Version {
                    needed: builder("a", 1),
                    offered: 2
                },
                Mismatch::Missing(builder("b", 1)),
            ]
        );
    }
}
