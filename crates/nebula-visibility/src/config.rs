use nebula_core::traits::BakeInput;
use serde::{Deserialize, Serialize};

/// Configuration for Potentially Visible Set (PVS) baking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PvsConfig {
    /// Voxel cell side length in world units.
    ///
    /// Smaller cells give finer-grained visibility data at the cost of more
    /// GPU memory and longer bake times.  A value of 2–4 m works well for
    /// typical game levels.
    pub cell_size: f32,

    /// Segments tried between two cells before they count as hidden from each
    /// other.
    ///
    /// Two cells that see each other cost one or two; two that do not cost all
    /// of them. More find narrower gaps.
    pub ray_budget: u32,

    /// Whether to apply conservative dilation after initial ray casting.
    ///
    /// Conservative dilation inflates the visible set by one cell in each
    /// axis, at both ends of a pair: two cells stay hidden from each other only
    /// when all the pairs around them were found hidden too. Without it, a gap
    /// that the segments of one pair missed can hide what is behind it.
    pub conservative: bool,

    /// Cells farther apart than this (world units) are not looked at, and
    /// count as visible.
    pub max_ray_distance: f32,
}

impl Default for PvsConfig {
    fn default() -> Self {
        Self {
            cell_size: 3.0,
            ray_budget: 256,
            conservative: true,
            max_ray_distance: 500.0,
        }
    }
}

impl PvsConfig {
    /// Coarse fast-preview preset (large cells, few rays).
    pub fn fast() -> Self {
        Self {
            cell_size: 8.0,
            ray_budget: 32,
            conservative: true,
            ..Default::default()
        }
    }

    /// High-precision production preset.
    pub fn ultra() -> Self {
        Self {
            cell_size: 1.5,
            ray_budget: 2048,
            conservative: true,
            ..Default::default()
        }
    }
}

impl BakeInput for PvsConfig {}
