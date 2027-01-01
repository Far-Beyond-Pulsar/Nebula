use crate::{config::PvsConfig, output::PvsOutput};
use async_trait::async_trait;
use bytemuck::{Pod, Zeroable};
use nebula_core::{
    context::BakeContext, error::NebulaError, progress::ProgressReporter, scene::SceneGeometry,
    traits::BakePass,
};
use std::ops::Range;
use wgpu::util::DeviceExt;

/// Potentially Visible Set baker: which cells of a grid over the scene may see
/// each other.
///
/// A renderer skips what the set calls hidden, so a wrong "hidden" is a missing
/// object, and a wrong "visible" only costs a draw. The bake therefore starts
/// from "visible", and calls two cells hidden from each other only when it
/// looked and found every way between them blocked.
///
/// ## Algorithm
///
/// 1. **Grid**: the scene's bounds, in cells of side `config.cell_size`. Each
///    cell lists the opaque triangles that touch it.
/// 2. **Segments** (GPU): for each pair of cells, segments between random points
///    of the one and of the other, until one is open or `config.ray_budget`
///    were blocked. Only what lies between the two cells blocks: the content of
///    a cell never hides that cell. A segment walks the grid, so it tests the
///    triangles near it only.
/// 3. **Dilation** (`config.conservative`): a cell sees what its six neighbours
///    see, and the neighbours of what it sees. A pair stays hidden only when
///    all the pairs around it are, 49 times the segments of one pair.
pub struct PvsBaker;

/// The grid a scene is baked on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PvsGrid {
    pub world_min: [f32; 3],
    pub world_max: [f32; 3],
    pub dims: [u32; 3],
}

impl PvsGrid {
    pub fn cell_count(&self) -> u32 {
        self.dims.iter().product()
    }

    /// The cells cut into at most `batches` runs of about equal work, in order
    /// and covering all of them. A cell looks at the cells from itself on, so
    /// the early ones cost more.
    pub fn batches(&self, batches: u32) -> Vec<Range<u32>> {
        let cells = self.cell_count();
        let pairs = u64::from(cells) * (u64::from(cells) + 1) / 2;
        let batches = u64::from(batches.clamp(1, cells.max(1)));
        let mut out = Vec::new();
        let (mut first, mut done) = (0u32, 0u64);
        for cell in 0..cells {
            done += u64::from(cells - cell);
            if done * batches >= pairs * (out.len() as u64 + 1) {
                out.push(first..cell + 1);
                first = cell + 1;
            }
        }
        out
    }
}

impl PvsBaker {
    /// The grid `config` lays over `scene`.
    pub fn grid(scene: &SceneGeometry, config: &PvsConfig) -> PvsGrid {
        let (world_min, world_max, dims) = compute_grid(scene, config);
        PvsGrid {
            world_min,
            world_max,
            dims,
        }
    }

    /// The part of the set the cells `rows` find: for each of them, a row with
    /// the bits of the targets from itself on. The rows of all cells, in order,
    /// are what [`Self::finish`] takes. A segment's random points depend on its
    /// pair of cells only, so the rows are the same however they are batched.
    pub fn rows(
        scene: &SceneGeometry,
        config: &PvsConfig,
        ctx: &BakeContext,
        grid: &PvsGrid,
        rows: Range<u32>,
        reporter: &dyn ProgressReporter,
    ) -> Result<Vec<u64>, NebulaError> {
        reporter.step("pvs", 1, "sorting occluders into cells");
        let occluders = Occluders::new(scene, grid.world_min, config.cell_size, grid.dims);

        reporter.step(
            "pvs",
            2,
            &format!("running PVS on cells {rows:?} of {}", grid.cell_count()),
        );
        run_pvs_gpu(config, ctx, grid.dims, grid.cell_count(), rows, &occluders)
    }

    /// The set made of the [`Self::rows`] of all of `grid`'s cells: mirrored
    /// and, if `config` says so, dilated. It needs no GPU.
    pub fn finish(grid: &PvsGrid, config: &PvsConfig, half: Vec<u64>) -> PvsOutput {
        let cell_count = grid.cell_count();
        let mut bits = half;
        // The GPU looked at each pair once.
        for (word, mirrored) in transposed(&bits, cell_count).iter().enumerate() {
            bits[word] |= mirrored;
        }
        if config.conservative {
            // Over the sources, then (the set turned round) over the targets.
            for _ in 0..2 {
                bits = transposed(&dilated(&bits, grid.dims), cell_count);
            }
        }
        PvsOutput {
            world_min: grid.world_min,
            world_max: grid.world_max,
            grid_dims: grid.dims,
            cell_size: config.cell_size,
            cell_count,
            words_per_cell: cell_count.div_ceil(64),
            bits,
            config_json: serde_json::to_string(config).unwrap_or_default(),
        }
    }
}

#[async_trait(?Send)]
impl BakePass for PvsBaker {
    type Input = PvsConfig;
    type Output = PvsOutput;

    fn name(&self) -> &'static str {
        "pvs"
    }

    async fn execute(
        &self,
        scene: &SceneGeometry,
        config: &PvsConfig,
        ctx: &BakeContext,
        reporter: &dyn ProgressReporter,
    ) -> Result<PvsOutput, NebulaError> {
        reporter.begin("pvs", 4);

        reporter.step("pvs", 0, "computing scene AABB and grid");
        let grid = Self::grid(scene, config);
        let half = Self::rows(scene, config, ctx, &grid, 0..grid.cell_count(), reporter)?;

        reporter.step("pvs", 3, "post-processing");
        let out = Self::finish(&grid, config, half);
        reporter.finish("pvs", true, "done");
        Ok(out)
    }
}

// ── Grid helper ───────────────────────────────────────────────────────────────

fn compute_grid(scene: &SceneGeometry, config: &PvsConfig) -> ([f32; 3], [f32; 3], [u32; 3]) {
    let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
    for mesh in &scene.meshes {
        for &p in &mesh.positions {
            let wp = mesh.world_transform.0.transform_point3(glam::Vec3::from(p));
            let wp = wp.to_array();
            for i in 0..3 {
                mn[i] = mn[i].min(wp[i]);
                mx[i] = mx[i].max(wp[i]);
            }
        }
    }
    // Expand by one cell in each direction
    let s = config.cell_size;
    let mn = mn.map(|v| v - s);
    let mx = mx.map(|v| v + s);
    let dims: [u32; 3] = core::array::from_fn(|i| ((mx[i] - mn[i]) / s).ceil().max(1.0) as u32);
    (mn, mx, dims)
}

// ── Occluders ─────────────────────────────────────────────────────────────────

/// A triangle in grid space: a corner and its two edges (`pvs.wgsl`).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Triangle {
    p: [f32; 4],
    e1: [f32; 4],
    e2: [f32; 4],
}

/// The scene's opaque triangles in grid space, listed by the cells they touch.
struct Occluders {
    triangles: Vec<Triangle>,
    /// Where each cell's part of `items` starts; one more than the cells.
    starts: Vec<u32>,
    items: Vec<u32>,
}

impl Occluders {
    fn new(scene: &SceneGeometry, world_min: [f32; 3], cell_size: f32, dims: [u32; 3]) -> Self {
        let min = glam::Vec3::from(world_min);
        let mut triangles = Vec::new();
        let mut touched = Vec::new();
        let cells = dims.iter().product::<u32>() as usize;
        let mut starts = vec![0u32; cells + 1];
        for mesh in &scene.meshes {
            for (face, corners) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
                // A material that lets light through lets sight through too.
                let blocks = mesh
                    .material_ids
                    .get(face)
                    .and_then(|&id| scene.materials.get(id as usize))
                    .is_none_or(|material| material.casts_shadows);
                if !blocks {
                    continue;
                }
                let [a, b, c] = core::array::from_fn(|i| {
                    let p = glam::Vec3::from(mesh.positions[corners[i] as usize]);
                    (mesh.world_transform.0.transform_point3(p) - min) / cell_size
                });
                // The cells its bounds touch: more than it does itself, which
                // only costs a test. Widened, so rounding leaves none out.
                let cell = |v: f32, n: u32| (v.max(0.0) as u32).min(n - 1);
                let (lo, hi) = (a.min(b).min(c) - 1e-3, a.max(b).max(c) + 1e-3);
                let lo: [u32; 3] = core::array::from_fn(|i| cell(lo[i], dims[i]));
                let hi: [u32; 3] = core::array::from_fn(|i| cell(hi[i], dims[i]));
                for z in lo[2]..=hi[2] {
                    for y in lo[1]..=hi[1] {
                        for x in lo[0]..=hi[0] {
                            let index = x + dims[0] * (y + dims[1] * z);
                            starts[index as usize + 1] += 1;
                            touched.push((index, triangles.len() as u32));
                        }
                    }
                }
                triangles.push(Triangle {
                    p: a.extend(0.0).to_array(),
                    e1: (b - a).extend(0.0).to_array(),
                    e2: (c - a).extend(0.0).to_array(),
                });
            }
        }
        for cell in 0..cells {
            starts[cell + 1] += starts[cell];
        }
        let mut next = starts.clone();
        let mut items = vec![0u32; touched.len()];
        for (cell, triangle) in touched {
            let slot = &mut next[cell as usize];
            items[*slot as usize] = triangle;
            *slot += 1;
        }
        Self {
            triangles,
            starts,
            items,
        }
    }
}

// ── GPU PVS kernel ────────────────────────────────────────────────────────────

/// `Params` of `pvs.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PvsParams {
    grid_dims: [u32; 3],
    cell_count: u32,
    first_row: u32,
    row_count: u32,
    words_per_row: u32,
    first_pair: u32,
    segments: u32,
    max_distance: f32,
    seed: u32,
    _pad: u32,
}

/// The invocations of a workgroup.
const WORKGROUP: u32 = 64;
/// Segments one submission may try at most: a fraction of a second on a slow
/// GPU, well under the time after which a driver takes it for hung.
const SEGMENTS_PER_SUBMISSION: u32 = 1 << 23;
/// The most result rows held on the GPU at a time, in bytes.
const ROWS_BYTES: u64 = 64 << 20;

/// The rows `sources` of the set, with the bits of the targets from each source
/// on: each pair looked at once.
fn run_pvs_gpu(
    config: &PvsConfig,
    ctx: &BakeContext,
    grid_dims: [u32; 3],
    cell_count: u32,
    sources: Range<u32>,
    occluders: &Occluders,
) -> Result<Vec<u64>, NebulaError> {
    let device = &ctx.device;
    let words_per_row = cell_count.div_ceil(64) * 2;
    let row_bytes = u64::from(words_per_row) * 4;
    let limits = device.limits();
    let batch_bytes = ROWS_BYTES
        .min(limits.max_storage_buffer_binding_size)
        .min(limits.max_buffer_size);
    let rows = u32::try_from(batch_bytes / row_bytes)
        .unwrap_or(u32::MAX)
        .clamp(1, cell_count);
    let rows = rows.min(sources.end - sources.start).max(1);

    // A storage binding is never empty.
    let storage = |label, bytes: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: if bytes.is_empty() { &[0; 48] } else { bytes },
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let triangles = storage(
        "nebula_pvs_triangles",
        bytemuck::cast_slice(&occluders.triangles),
    );
    let starts = storage(
        "nebula_pvs_cell_starts",
        bytemuck::cast_slice(&occluders.starts),
    );
    let items = storage(
        "nebula_pvs_cell_items",
        bytemuck::cast_slice(&occluders.items),
    );
    let params = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("nebula_pvs_params"),
        size: size_of::<PvsParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let batch_size = u64::from(rows) * row_bytes;
    let bits = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("nebula_pvs_bits"),
        size: batch_size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("nebula_pvs_staging"),
        size: batch_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("nebula_pvs_bgl"),
        entries: &[
            bgl_buffer(0, wgpu::BufferBindingType::Uniform),
            bgl_buffer(1, wgpu::BufferBindingType::Storage { read_only: true }),
            bgl_buffer(2, wgpu::BufferBindingType::Storage { read_only: true }),
            bgl_buffer(3, wgpu::BufferBindingType::Storage { read_only: true }),
            bgl_buffer(4, wgpu::BufferBindingType::Storage { read_only: false }),
        ],
    });
    let buffers = [&params, &triangles, &starts, &items, &bits];
    let entries: [wgpu::BindGroupEntry<'_>; 5] = core::array::from_fn(|i| wgpu::BindGroupEntry {
        binding: i as u32,
        resource: buffers[i].as_entire_binding(),
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("nebula_pvs_bg"),
        layout: &layout,
        entries: &entries,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("nebula_pvs_cs"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/pvs.wgsl").into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("nebula_pvs_pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let workgroups = (SEGMENTS_PER_SUBMISSION / config.ray_budget.max(1) / WORKGROUP)
        .clamp(1, limits.max_compute_workgroups_per_dimension);
    let count = (sources.end - sources.start) as usize;
    let mut out = Vec::with_capacity(count * (words_per_row / 2) as usize);
    for first_row in sources.clone().step_by(rows as usize) {
        let row_count = rows.min(sources.end - first_row);
        let pairs = row_count * cell_count;
        for first_pair in (0..pairs).step_by((workgroups * WORKGROUP) as usize) {
            ctx.queue.write_buffer(
                &params,
                0,
                bytemuck::bytes_of(&PvsParams {
                    grid_dims,
                    cell_count,
                    first_row,
                    row_count,
                    words_per_row,
                    first_pair,
                    segments: config.ray_budget,
                    max_distance: config.max_ray_distance / config.cell_size,
                    seed: 0xFEED_FACE,
                    _pad: 0,
                }),
            );
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nebula_pvs_enc"),
            });
            if first_pair == 0 {
                encoder.clear_buffer(&bits, 0, None);
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                let left = (pairs - first_pair).div_ceil(WORKGROUP);
                pass.dispatch_workgroups(left.min(workgroups), 1, 1);
            }
            ctx.queue.submit([encoder.finish()]);
            // One at a time: the device's other work gets its turn between.
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        out.extend(read_rows(
            ctx,
            &bits,
            &staging,
            u64::from(row_count) * row_bytes,
        )?);
    }
    Ok(out)
}

/// The first `bytes` of `bits`, through `staging`.
fn read_rows(
    ctx: &BakeContext,
    bits: &wgpu::Buffer,
    staging: &wgpu::Buffer,
    bytes: u64,
) -> Result<Vec<u64>, NebulaError> {
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(bits, 0, staging, 0, bytes);
    ctx.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging
        .slice(..bytes)
        .map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).ok();
        });
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .ok()
        .and_then(|r| r.ok())
        .ok_or(NebulaError::ReadbackTimeout { ms: 30000 })?;
    let raw = staging
        .slice(..bytes)
        .get_mapped_range()
        .expect("Nebula visibility readback buffer should be mapped");
    let rows = bytemuck::cast_slice::<u8, u64>(&raw).to_vec();
    drop(raw);
    staging.unmap();
    Ok(rows)
}

fn bgl_buffer(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

// ── The bit matrix ────────────────────────────────────────────────────────────

/// The square matrix `bits` of `cells` rows with rows and columns swapped.
fn transposed(bits: &[u64], cells: u32) -> Vec<u64> {
    let (cells, words) = (cells as usize, cells.div_ceil(64) as usize);
    let mut out = vec![0u64; bits.len()];
    for row in 0..cells {
        for word in 0..words {
            let mut left = bits[row * words + word];
            while left != 0 {
                let column = word * 64 + left.trailing_zeros() as usize;
                out[column * words + row / 64] |= 1 << (row % 64);
                left &= left - 1;
            }
        }
    }
    out
}

/// `bits` with the rows of each cell's six neighbours added to its own.
fn dilated(bits: &[u64], dims: [u32; 3]) -> Vec<u64> {
    let [gx, gy, gz] = dims.map(|d| d as usize);
    let words = (gx * gy * gz).div_ceil(64);
    let mut out = bits.to_vec();
    let cell = |x: usize, y: usize, z: usize| z * gy * gx + y * gx + x;
    for z in 0..gz {
        for y in 0..gy {
            for x in 0..gx {
                let to = cell(x, y, z) * words;
                for (nx, ny, nz) in [
                    (x.wrapping_sub(1), y, z),
                    (x + 1, y, z),
                    (x, y.wrapping_sub(1), z),
                    (x, y + 1, z),
                    (x, y, z.wrapping_sub(1)),
                    (x, y, z + 1),
                ] {
                    if nx < gx && ny < gy && nz < gz {
                        let from = cell(nx, ny, nz) * words;
                        for w in 0..words {
                            out[to + w] |= bits[from + w];
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_transposed_matrix_has_rows_and_columns_swapped() {
        let cells = 70;
        let words = 2;
        let mut bits = vec![0u64; cells * words];
        let pairs = [(0, 69), (3, 3), (65, 2), (69, 64)];
        for (row, column) in pairs {
            bits[row * words + column / 64] |= 1 << (column % 64);
        }
        let turned = transposed(&bits, cells as u32);
        for (row, column) in pairs {
            assert_eq!(turned[column * words + row / 64] >> (row % 64) & 1, 1);
        }
        assert_eq!(turned.iter().map(|w| w.count_ones()).sum::<u32>(), 4);
        assert_eq!(transposed(&turned, cells as u32), bits);
    }

    #[test]
    fn a_dilated_set_adds_what_the_neighbours_see() {
        // Three cells in a row; only the first sees anything (cell 2).
        let bits = dilated(&[0b100, 0, 0], [3, 1, 1]);
        assert_eq!(bits, [0b100, 0b100, 0]);
    }
}
