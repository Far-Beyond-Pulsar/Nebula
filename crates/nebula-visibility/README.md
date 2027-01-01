# nebula-visibility

**Potentially-visible set (PVS) baking** via GPU occlusion testing.

---

## What is a PVS?

A **Potentially Visible Set** is a pre-computed lookup table that answers the question: *"From cell A, which other cells in the scene could possibly be visible?"*

The scene is divided into a regular 3-D grid of cubic cells. For each pair of cells the baker determines whether a line of sight exists between them (considering all scene geometry). The result is stored as a **bit matrix**: cell A's row has one bit per cell — `1` if potentially visible, `0` if definitely occluded.

At runtime, when the camera is in cell A, the renderer reads A's row of bits and skips drawing any object whose cell has a `0` bit. Objects behind walls, below floors, or in completely separate rooms are **never submitted to the GPU** — not rendered, not even culled by the GPU; they don't exist for that frame.

This is one of the oldest and most effective broad-phase culling techniques in game development, and it is almost entirely free at runtime.

---

## How the bake works in practice

### Step 1 — Grid construction

The baker computes the scene's world-space AABB from all mesh positions (transformed by their world matrices), expands it by one cell in each direction to avoid edge cases, then divides it into a 3-D grid of cells with side length `config.cell_size`.

A 100 m × 50 m × 30 m level with 3 m cells produces a `35 × 18 × 11` grid ≈ 6 930 cells. The bit matrix for this is `6 930 × 6 930` bits ≈ 6 MB — a small, fast-loading asset.

### Step 2 — Segments between cells (GPU)

What the set calls hidden is not drawn, so a wrong "hidden" is a missing object. The bake starts from "visible" and calls two cells hidden from each other only when it looked and found every way blocked.

For each pair of cells, a compute shader tries segments from a random point in the one to a random point in the other:

1. The first open segment settles the pair: they may see each other. Most pairs that do take one or two.
2. When all `config.ray_budget` segments are blocked, the pair is hidden.
3. Only opaque triangles strictly between the two cells block. A cell's own content never hides it, so an object cannot hide itself, and a wall through the camera's cell hides nothing. Materials with `casts_shadows: false` (glass, cut-out leaves, things that move) do not block.
4. Neighbouring cells, and cells farther apart than `config.max_ray_distance`, count as visible without a test.

Each cell lists the triangles that touch it, and a segment walks the grid, so it tests the triangles near it and not the whole scene. Seeing goes both ways, so each pair is looked at once. The work is split into submissions short enough for a slow GPU.

### Step 3 — Conservative dilation (optional)

A CPU pass then expands the set by one cell along each axis at both ends: a cell also sees what its six neighbours see, and the neighbours of what it sees. A pair stays hidden only when all the pairs around it were found hidden, which is 49 times the segments of one pair.

A cell is one place, whatever is inside it. A floor thinner than a cell shares its cell with the space under it, and cells may see each other through that space or through the inside of a slab. The set then draws more than needed, never less; smaller cells hide more.

The segments are samples, so a gap much narrower than a cell can still be missed; a larger `ray_budget` finds narrower ones. Drawing something that cannot be seen only costs time; leaving out something that can be seen is a visible error.

### Step 4 — Bit packing

The binary visibility matrix is stored as a flat `Vec<u64>` with `cell_count × words_per_cell` words, where `words_per_cell = ⌈cell_count / 64⌉`. Each bit corresponds to one cell-pair. Row-major ordering means the entire row for cell A is a contiguous run of `words_per_cell` words — a cache-friendly layout for the runtime bit-test inner loop.

---

## Configuration

```rust
let config = PvsConfig {
    cell_size:            3.0,   // World units per cell (smaller = finer, more memory)
    ray_budget:           256,   // Segments tried before two cells count as hidden
    conservative:         true,  // Apply conservative dilation pass
    max_ray_distance:     500.0, // World units; cells farther apart count as visible
};
```

**Presets:**

| Preset | Cell size | Segments | Use case |
|---|---|---|---|
| `fast()` | 8 m | 32 | Quick preview; large open levels |
| `default()` | 3 m | 256 | Standard indoor levels |
| `ultra()` | 1.5 m | 2048 | Fine-grained indoor + outdoor scenes |

---

## How baking improves performance

PVS culling is uniquely effective because it operates **before the GPU sees any geometry at all**. The typical rendering pipeline is:

1. CPU frustum cull — reject objects outside the view frustum.
2. GPU occlusion cull — reject objects hidden behind other objects.
3. Draw calls for surviving objects.

Step 2 (GPU occlusion culling) is itself expensive and introduces latency. PVS replaces most of step 2 with a bit lookup — one `u64` read and a shift-and-mask — at essentially zero cost.

In a dense indoor level (corridors, rooms, multiple floors), PVS typically culls **70–95% of the scene** before any GPU work begins. Draw call counts drop by the same proportion, GPU memory bandwidth drops, and frame times improve dramatically — all with zero change to visual output.

---

## Output

```rust
pub struct PvsOutput {
    pub world_min:      [f32; 3],
    pub world_max:      [f32; 3],
    pub grid_dims:      [u32; 3],   // Cells per axis (X, Y, Z)
    pub cell_size:      f32,
    pub cell_count:     u32,
    pub words_per_cell: u32,        // u64 words per row in the bit matrix
    pub bits:           Vec<u64>,   // Flat bit matrix, row-major
    pub config_json:    String,
}
```

To query at runtime: `bits[cell_a * words_per_cell + cell_b / 64] >> (cell_b % 64) & 1`.

---

## License

MIT OR Apache-2.0
