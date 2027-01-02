# Nebula

**Nebula** is a modular, GPU-accelerated data-baking framework for the Helio engine.  
It handles every kind of pre-computed static data — lightmaps, ambient occlusion, reflection/irradiance probes, spatial audio, potentially-visible sets, and navigation meshes — in a single, coherent, composable system.

---

## Design philosophy

Nebula is deliberately designed after the serde model:

| serde concept          | Nebula concept           |
|------------------------|--------------------------|
| `Serialize`            | `BakeInput`              |
| `Deserializer`         | `BakePass`               |
| `Serializer`           | `BakeSerializer`         |
| format crate (json, …) | baker crate (light, ao, …) |

Each baker crate is **independently useable**. You pull in only what you need. The `nebula` façade re-exports everything.

---

## Crate family

| Crate | Purpose |
|---|---|
| `nebula-proto` | What a build is made of: jobs, the graph they form, lanes and the events a build reports |
| `nebula-core` | Core traits (`BakePass`, `BakeInput`, `BakeOutput`), the GPU `BakeContext`, scene types, progress reporting, serializer traits |
| `nebula-gpu` | Thin wgpu helpers: typed buffers, textures, compute pipeline templates, GPU→CPU readback |
| `nebula-serialize` | Two serialization backends: a compact binary `.nebula` chunked format (with optional zstd compression) and a JSON metadata format |
| `nebula-light` | GPU path-traced **lightmap baking** — direct illumination, multi-bounce GI, area-light support |
| `nebula-ao` | GPU hemisphere-sampled **ambient occlusion** baking |
| `nebula-probe` | **Reflection & irradiance probe** baking — cubemap capture, specular pre-filter, diffuse convolution |
| `nebula-audio` | GPU-accelerated **geometric acoustics** — room impulse responses (RIR), reverb-zone parameters, sound occlusion precompute |
| `nebula-visibility` | **Potentially-visible set (PVS)** baking via GPU visibility testing |
| `nebula-nav` | **Navigation mesh** construction and pathfinding pre-computation |
| `nebula` | Façade: re-exports everything, provides `BakeContext::new()` shortcut |

---

## Quick start

```toml
[dependencies]
nebula = { path = "../Nebula/crates/nebula" }
```

```rust
use nebula::{BakeContext, SceneGeometry};
use nebula::light::{LightmapBaker, LightmapConfig};
use nebula::serialize::binary::NebulaBinarySerializer;

let ctx = BakeContext::new().await?;

let baker  = LightmapBaker::default();
let config = LightmapConfig { resolution: 1024, bounce_count: 3, ..Default::default() };
let output = baker.execute(&scene, &config, &ctx, &nebula::NullReporter).await?;

let ser = NebulaBinarySerializer::default();
let mut file = std::fs::File::create("scene.lightmap.nebula")?;
ser.serialize(&output, &mut file)?;
```

---

## Build clusters and cells

The `nebula-coordinator`, `nebula-agent` and `nebula` programs make a cluster
that runs build jobs: three or five coordinators that agree through Raft, and an
agent on every machine that does work. `deploy/cluster/` holds its test.

A coordinator started with `--web 127.0.0.1:7480` also serves the cluster as a
page in a browser, with its builds, lanes and log. See
[`crates/nebula-web`](crates/nebula-web/README.md).

A small cluster is one such group. A very large one is divided into cells, each
a group with its own agents, plus a root group that records the cells and which
cell has each build:

```sh
# The root, on three machines.
nebula-coordinator --root-group --id 1 --peers 1=r1:7440,2=r2:7440,3=r3:7440 --data-dir root
# A cell. Its agents are given its coordinators, as in a small cluster.
nebula-coordinator --cell east --root r1:7440,r2:7440,r3:7440 \
    --id 1 --peers 1=e1:7440,2=e2:7440,3=e3:7440 --data-dir east
```

- All groups use the same keys, and the agents of every cell must be able to
  reach each other, since blobs are fetched across cells by address.
- Clients and `nebula-rustc` may be given the root's addresses, a cell's, or
  both. The root places a new build on the least loaded cell that can run it,
  and any coordinator sends a request on to the cell that has the build.
- The plugin set and settings are the root's. A change sent to a cell goes to
  the root, which answers once every cell that is up has taken it (or after five
  seconds). A cell that cannot reach the root keeps the set it has until it can.
  A group that had its own plugin set loses it when it becomes a cell, so add
  the plugins after.
- A cell with more than two waiting jobs for each lane lends some to another
  cell. The build stays where it was.
- A cell that is silent for `--cell-down-after-ms` (15 seconds) is declared
  down. Its builds are reported as unavailable; sending one again, with the same
  build id, places it on another cell. Other cells are not affected. Without a
  quorum of the root, cells finish what they have and no new build is placed.

---

## GPU requirements

Nebula uses the same wgpu fork as the Helio renderer. The baking context can either create its own headless wgpu device (for offline tools) **or** share the renderer's existing `(Device, Queue)` pair (for in-editor baking with no device duplication).

```rust
// Share the renderer's device:
let ctx = BakeContext::from_wgpu(device.clone(), queue.clone(), adapter_info);
```

---

## File format

Nebula uses a chunked binary format (`.nebula`) broadly inspired by RIFF/IFF:

```
[MAGIC: "NEBULA\0\0"] [version: u32]
[CHUNK_TYPE: u32] [chunk_len: u64] [data: bytes]
[CHUNK_TYPE: u32] [chunk_len: u64] [data: bytes]
...
[CHUNK_TYPE: END] [chunk_len: 0]
```

Each chunk is independently zstd-compressed (optional, always indicated by a flags field). This allows streaming partial reads and future extensibility without breaking older readers.

---

## License

MIT OR Apache-2.0
