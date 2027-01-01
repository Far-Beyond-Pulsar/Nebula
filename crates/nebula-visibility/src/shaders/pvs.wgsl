// Which grid cells may see each other. One invocation is one pair of cells: it
// tries segments from a point in one to a point in the other until one is open.
// All positions are in grid space (a cell is a unit cube).

struct Params {
    grid_dims:     vec3<u32>,
    cell_count:    u32,
    /// The first source cell of the rows `pvs_bits` holds, and how many.
    first_row:     u32,
    row_count:     u32,
    /// u32 words of a row.
    words_per_row: u32,
    /// The first pair of this dispatch, counted over the rows.
    first_pair:    u32,
    /// Segments tried before two cells count as hidden from each other.
    segments:      u32,
    /// Cells farther apart than this (grid units) are never called hidden.
    max_distance:  f32,
    seed:          u32,
    _pad:          u32,
}

/// An opaque triangle: a corner and its two edges.
struct Triangle { p: vec4<f32>, e1: vec4<f32>, e2: vec4<f32> }

@group(0) @binding(0) var<uniform>             params:     Params;
@group(0) @binding(1) var<storage, read>       triangles:  array<Triangle>;
/// Where each cell's triangles start in `cell_items` (one more than the cells).
@group(0) @binding(2) var<storage, read>       cell_start: array<u32>;
@group(0) @binding(3) var<storage, read>       cell_items: array<u32>;
@group(0) @binding(4) var<storage, read_write> pvs_bits:   array<atomic<u32>>;

/// How far inside the space between two cells a hit must be to count: a surface
/// on a cell's own side, or within rounding of it, hides nothing of that cell.
const MARGIN: f32 = 1e-3;
const FAR: f32 = 1e30;

var<private> rng: u32;
fn pcg() -> u32 {
    rng = rng * 747796405u + 2891336453u;
    let w = ((rng >> ((rng >> 28u) + 4u)) ^ rng) * 277803737u;
    return (w >> 22u) ^ w;
}
fn rf() -> f32 { return f32(pcg() >> 8u) * (1.0 / 16777216.0); }
fn point_in(cell: vec3<i32>) -> vec3<f32> {
    let x = rf();
    let y = rf();
    let z = rf();
    return vec3<f32>(cell) + vec3<f32>(x, y, z);
}

fn cell_of(flat_idx: u32) -> vec3<i32> {
    let g = params.grid_dims;
    return vec3<i32>(vec3<u32>(
        flat_idx % g.x, (flat_idx / g.x) % g.y, flat_idx / (g.x * g.y)));
}

fn hit(id: u32, o: vec3<f32>, d: vec3<f32>, lo: f32, hi: f32) -> bool {
    let tri = triangles[id];
    let h = cross(d, tri.e2.xyz);
    let det = dot(tri.e1.xyz, h);
    if abs(det) < 1e-12 { return false; }
    let inv = 1.0 / det;
    let s = o - tri.p.xyz;
    let u = inv * dot(s, h);
    if u < 0.0 || u > 1.0 { return false; }
    let q = cross(s, tri.e1.xyz);
    let v = inv * dot(d, q);
    if v < 0.0 || u + v > 1.0 { return false; }
    let t = inv * dot(tri.e2.xyz, q);
    return t > lo && t < hi;
}

/// Whether nothing opaque is on the segment from `a` (in cell `from_cell`) to `b`
/// (in cell `to_cell`), between leaving the one cell and entering the other.
/// What is inside the two cells does not count: the camera may be anywhere in
/// one, and what is looked for is the content of the other.
fn segment_open(a: vec3<f32>, b: vec3<f32>, from_cell: vec3<i32>, to_cell: vec3<i32>) -> bool {
    let d = b - a;
    let moves = abs(d) > vec3<f32>(1e-9);
    let inv = select(vec3<f32>(FAR), 1.0 / select(vec3<f32>(1.0), d, moves), moves);
    let ahead = vec3<f32>(d > vec3<f32>(0.0));
    let leave = select(vec3<f32>(FAR), (vec3<f32>(from_cell) + ahead - a) * inv, moves);
    let enter = select(vec3<f32>(-FAR), (vec3<f32>(to_cell) + 1.0 - ahead - a) * inv, moves);
    let margin = MARGIN / length(d);
    let lo = min(leave.x, min(leave.y, leave.z)) + margin;
    let hi = max(enter.x, max(enter.y, enter.z)) - margin;
    if lo >= hi { return true; }

    // Through the cells the segment crosses, one side at a time.
    let step_to = vec3<i32>(sign(d));
    let across = abs(inv);
    var next = leave;
    var cell = from_cell;
    let steps = params.grid_dims.x + params.grid_dims.y + params.grid_dims.z;
    for (var i = 0u; i < steps; i++) {
        if next.x <= next.y && next.x <= next.z {
            cell.x += step_to.x;
            next.x += across.x;
        } else if next.y <= next.z {
            cell.y += step_to.y;
            next.y += across.y;
        } else {
            cell.z += step_to.z;
            next.z += across.z;
        }
        if all(cell == to_cell) { return true; }
        if any(cell < vec3<i32>(0)) || any(cell >= vec3<i32>(params.grid_dims)) { return true; }
        let c = vec3<u32>(cell);
        let index = c.x + params.grid_dims.x * (c.y + params.grid_dims.y * c.z);
        for (var k = cell_start[index]; k < cell_start[index + 1u]; k++) {
            if hit(cell_items[k], a, d, lo, hi) { return false; }
        }
    }
    return true;
}

fn may_see(from_index: u32, to_index: u32) -> bool {
    let from_cell = cell_of(from_index);
    let to_cell = cell_of(to_index);
    let between = max(abs(to_cell - from_cell) - vec3<i32>(1), vec3<i32>(0));
    // Nothing is between neighbours; what is too far was not looked at.
    if all(between == vec3<i32>(0)) { return true; }
    if length(vec3<f32>(between)) > params.max_distance { return true; }
    rng = (from_index * params.cell_count + to_index) ^ params.seed;
    for (var i = 0u; i < params.segments; i++) {
        let a = point_in(from_cell);
        let b = point_in(to_cell);
        if segment_open(a, b, from_cell, to_cell) { return true; }
    }
    return params.segments == 0u;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair = params.first_pair + gid.x;
    if pair >= params.row_count * params.cell_count { return; }
    let row = pair / params.cell_count;
    let from_index = params.first_row + row;
    let to_index = pair % params.cell_count;
    // Seeing goes both ways: the other half is this one mirrored.
    if to_index < from_index { return; }
    if may_see(from_index, to_index) {
        atomicOr(&pvs_bits[row * params.words_per_row + to_index / 32u], 1u << (to_index % 32u));
    }
}
