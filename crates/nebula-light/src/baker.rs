use crate::{
    config::LightmapConfig,
    output::{AtlasRegion, LightmapOutput},
};
use async_trait::async_trait;
use nebula_core::{
    context::BakeContext, error::NebulaError, progress::ProgressReporter, scene::SceneGeometry,
    traits::BakePass,
};
use nebula_gpu::texture::{BakeTexture, TextureFormat2D};
use std::ops::Range;

/// GPU path-traced lightmap baker.
///
/// Construct with `LightmapBaker::default()`, then call [`BakePass::execute`].
#[derive(Default)]
pub struct LightmapBaker;

/// A band of the atlas's rows, baked.
///
/// A texel reads the scene and its own place in the atlas only, so the bands of
/// one atlas, baked on the same kind of GPU and put together in row order, are
/// the atlas [`BakePass::execute`] makes, byte for byte. Different GPUs may
/// round differently, which can show where bands meet.
pub struct LightmapRows {
    /// The side of the whole atlas.
    pub resolution: u32,
    /// `width × rows` RGBA texels, as [`LightmapOutput::texels`].
    pub texels: Vec<u8>,
    /// Every mesh's region of the whole atlas.
    pub atlas_regions: Vec<AtlasRegion>,
}

impl LightmapBaker {
    /// The side of the atlas `config` bakes.
    pub fn resolution(config: &LightmapConfig) -> u32 {
        config.resolution.clamp(64, nebula_gpu::MAX_TEXTURE_DIM)
    }

    /// Bake the rows `rows` of the atlas, which lie within its resolution and
    /// are not empty.
    pub fn bake_rows(
        scene: &SceneGeometry,
        config: &LightmapConfig,
        ctx: &BakeContext,
        rows: Range<u32>,
        reporter: &dyn ProgressReporter,
    ) -> Result<LightmapRows, NebulaError> {
        let res = Self::resolution(config);
        assert!(
            !rows.is_empty() && rows.end <= res,
            "rows {rows:?} of an atlas of {res}"
        );

        // ── Step 1: upload scene geometry to GPU ──────────────────────────
        // Each lightmapped mesh's region comes first: the bake writes a
        // mesh's texels into its region, so its lightmap UVs are remapped
        // there before any texel is found.
        reporter.step("lightmap", 0, "uploading scene geometry");
        let regions = build_atlas_regions(scene);
        let (vertex_buf, index_buf, mesh_info_buf) = upload_scene_geometry(scene, &regions, ctx)?;

        // ── Step 2: upload lights ─────────────────────────────────────────
        reporter.step("lightmap", 1, "uploading light data");
        let light_buf = upload_lights(scene, ctx)?;

        // ── Step 3: dispatch bake compute passes ──────────────────────────
        let height = rows.end - rows.start;
        reporter.step(
            "lightmap",
            2,
            &format!(
                "baking {res}×{height} of {res}×{res} ({}spp, {} bounces)",
                config.samples_per_texel, config.bounce_count
            ),
        );
        let format = if config.hdr_output {
            TextureFormat2D::RGBA32F
        } else {
            TextureFormat2D::RGBA16F
        };
        let lightmap = BakeTexture::new(
            &ctx.device,
            "nebula_lightmap",
            res,
            height,
            format,
            1,
            wgpu::TextureUsages::empty(),
        );
        dispatch_lightmap_passes(
            scene,
            config,
            ctx,
            &lightmap,
            rows.start,
            &vertex_buf,
            &index_buf,
            &mesh_info_buf,
            &light_buf,
        )?;

        // ── Step 4: readback ──────────────────────────────────────────────
        reporter.step("lightmap", 3, "reading back texels");
        Ok(LightmapRows {
            resolution: res,
            texels: lightmap.read_back(&ctx.device, &ctx.queue),
            atlas_regions: regions.into_iter().flatten().collect(),
        })
    }
}

#[async_trait(?Send)]
impl BakePass for LightmapBaker {
    type Input = LightmapConfig;
    type Output = LightmapOutput;

    fn name(&self) -> &'static str {
        "lightmap"
    }

    async fn execute(
        &self,
        scene: &SceneGeometry,
        config: &LightmapConfig,
        ctx: &BakeContext,
        reporter: &dyn ProgressReporter,
    ) -> Result<LightmapOutput, NebulaError> {
        reporter.begin("lightmap", 4);
        let res = Self::resolution(config);
        let baked = Self::bake_rows(scene, config, ctx, 0..res, reporter)?;
        let config_json = serde_json::to_string(config).unwrap_or_else(|_| "{}".to_owned());

        reporter.finish(
            "lightmap",
            true,
            &format!("{} texels written", baked.texels.len()),
        );

        Ok(LightmapOutput {
            width: res,
            height: res,
            channels: 4,
            is_f32: config.hdr_output,
            texels: baked.texels,
            atlas_regions: baked.atlas_regions,
            config_json,
        })
    }
}

// ── Internal helpers ─────────────────────────────────────────────────────────

fn upload_scene_geometry(
    scene: &SceneGeometry,
    regions: &[Option<AtlasRegion>],
    ctx: &BakeContext,
) -> Result<(wgpu::Buffer, wgpu::Buffer, wgpu::Buffer), NebulaError> {
    use bytemuck::{Pod, Zeroable};
    use wgpu::util::DeviceExt;

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct GpuVertex {
        pos: [f32; 3],
        _pad0: f32,
        normal: [f32; 3],
        _pad1: f32,
        uv: [f32; 2],
        lm_uv: [f32; 2],
    }

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct GpuMeshInfo {
        index_offset: u32,
        index_count: u32,
        vertex_offset: u32,
        material_id: u32,
        transform: [[f32; 4]; 4],
    }

    let mut vertices: Vec<GpuVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut mesh_info: Vec<GpuMeshInfo> = Vec::new();

    for (mesh_idx, mesh) in scene.meshes.iter().enumerate() {
        let vert_base = vertices.len() as u32;
        let idx_base = indices.len() as u32;

        // A lightmapped mesh's lightmap UVs in its atlas region; any other
        // mesh's are negative, so no texel lands on it (it still occludes
        // and reflects light).
        let region = regions[mesh_idx].as_ref();
        let atlas_uv = |i: usize| match (region, mesh.lightmap_uvs.as_ref()) {
            (Some(region), Some(uvs)) => {
                let uv = uvs.get(i).copied().unwrap_or([0.0; 2]);
                [
                    region.uv_offset[0] + uv[0].clamp(0.0, 1.0) * region.uv_scale[0],
                    region.uv_offset[1] + uv[1].clamp(0.0, 1.0) * region.uv_scale[1],
                ]
            }
            _ => [-1.0, -1.0],
        };

        for i in 0..mesh.positions.len() {
            vertices.push(GpuVertex {
                pos: mesh.positions[i],
                _pad0: 0.0,
                normal: mesh.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                _pad1: 0.0,
                uv: mesh.uvs.get(i).copied().unwrap_or([0.0; 2]),
                lm_uv: atlas_uv(i),
            });
        }
        indices.extend(mesh.indices.iter().map(|&i| i + vert_base));

        let mat = mesh.world_transform.0.to_cols_array_2d();
        mesh_info.push(GpuMeshInfo {
            index_offset: idx_base,
            index_count: mesh.indices.len() as u32,
            vertex_offset: vert_base,
            material_id: mesh.material_ids.first().copied().unwrap_or(0),
            transform: mat,
        });
    }

    let vbuf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nebula_lm_vbuf"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let ibuf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nebula_lm_ibuf"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let mbuf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nebula_lm_mbuf"),
            contents: bytemuck::cast_slice(&mesh_info),
            usage: wgpu::BufferUsages::STORAGE,
        });
    Ok((vbuf, ibuf, mbuf))
}

fn upload_lights(scene: &SceneGeometry, ctx: &BakeContext) -> Result<wgpu::Buffer, NebulaError> {
    use bytemuck::{Pod, Zeroable};
    use nebula_core::scene::LightSourceKind;
    use wgpu::util::DeviceExt;

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct GpuLight {
        pos_range: [f32; 4],
        dir_outer: [f32; 4],
        color_intensity: [f32; 4],
        kind: u32,
        inner_angle: f32,
        _pad: [u32; 2],
    }

    let gpu_lights: Vec<GpuLight> = scene
        .lights
        .iter()
        .filter(|l| l.bake_enabled)
        .map(|l| match &l.kind {
            LightSourceKind::Directional { direction } => GpuLight {
                pos_range: [0.0; 4],
                dir_outer: [direction[0], direction[1], direction[2], 0.0],
                color_intensity: [l.color[0], l.color[1], l.color[2], l.intensity],
                kind: 0,
                inner_angle: 0.0,
                _pad: [0; 2],
            },
            LightSourceKind::Point { position, range } => GpuLight {
                pos_range: [position[0], position[1], position[2], *range],
                dir_outer: [0.0; 4],
                color_intensity: [l.color[0], l.color[1], l.color[2], l.intensity],
                kind: 1,
                inner_angle: 0.0,
                _pad: [0; 2],
            },
            LightSourceKind::Spot {
                position,
                direction,
                range,
                inner_angle,
                outer_angle,
            } => GpuLight {
                pos_range: [position[0], position[1], position[2], *range],
                dir_outer: [direction[0], direction[1], direction[2], outer_angle.cos()],
                color_intensity: [l.color[0], l.color[1], l.color[2], l.intensity],
                kind: 2,
                inner_angle: inner_angle.cos(),
                _pad: [0; 2],
            },
            LightSourceKind::Area {
                center,
                right,
                half_w,
                half_h,
                ..
            } => GpuLight {
                pos_range: [center[0], center[1], center[2], half_w * half_h],
                dir_outer: [right[0], right[1], right[2], 0.0],
                color_intensity: [l.color[0], l.color[1], l.color[2], l.intensity],
                kind: 3,
                inner_angle: 0.0,
                _pad: [0; 2],
            },
            _ => GpuLight {
                pos_range: [0.0; 4],
                dir_outer: [0.0; 4],
                color_intensity: [0.0; 4],
                kind: 0,
                inner_angle: 0.0,
                _pad: [0; 2],
            },
        })
        .collect();

    let data: &[u8] = if gpu_lights.is_empty() {
        &[0u8; size_of::<GpuLight>()] // a storage binding is never empty
    } else {
        bytemuck::cast_slice(&gpu_lights)
    };

    Ok(ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nebula_lm_lights"),
            contents: data,
            usage: wgpu::BufferUsages::STORAGE,
        }))
}

fn dispatch_lightmap_passes(
    scene: &SceneGeometry,
    config: &LightmapConfig,
    ctx: &BakeContext,
    lightmap: &nebula_gpu::texture::BakeTexture,
    first_row: u32,
    vbuf: &wgpu::Buffer,
    ibuf: &wgpu::Buffer,
    mbuf: &wgpu::Buffer,
    light_buf: &wgpu::Buffer,
) -> Result<(), NebulaError> {
    use bytemuck::{Pod, Zeroable};
    use nebula_gpu::WORKGROUP_SIZE;

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct LmParams {
        resolution: u32,
        samples_per_texel: u32,
        bounce_count: u32,
        num_lights: u32,
        num_meshes: u32,
        num_indices: u32,
        max_ray_dist: f32,
        frame_seed: u32,
        direct: u32,
        first_row: u32,
        rows: u32,
        _pad: u32,
    }

    let total_indices: usize = scene.meshes.iter().map(|m| m.indices.len()).sum();
    let params = LmParams {
        resolution: lightmap.width,
        samples_per_texel: config.samples_per_texel,
        bounce_count: config.bounce_count,
        num_lights: scene.lights.iter().filter(|l| l.bake_enabled).count() as u32,
        num_meshes: scene.meshes.len() as u32,
        num_indices: total_indices as u32,
        max_ray_dist: config.max_ray_distance,
        frame_seed: 0x12345678,
        direct: u32::from(config.direct),
        first_row,
        rows: lightmap.height,
        _pad: 0,
    };

    use wgpu::util::DeviceExt;
    let params_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nebula_lm_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

    let bind_group_layout = ctx
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nebula_lm_bgl"),
            entries: &[
                // 0: params uniform
                bgl_entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    wgpu::ShaderStages::COMPUTE,
                ),
                // 1: vertices
                bgl_entry(1, storage_ro(), wgpu::ShaderStages::COMPUTE),
                // 2: indices
                bgl_entry(2, storage_ro(), wgpu::ShaderStages::COMPUTE),
                // 3: mesh info
                bgl_entry(3, storage_ro(), wgpu::ShaderStages::COMPUTE),
                // 4: lights
                bgl_entry(4, storage_ro(), wgpu::ShaderStages::COMPUTE),
                // 5: output lightmap (write)
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: lightmap.format,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("nebula_lm_bg"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: vbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: ibuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: mbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: light_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&lightmap.view),
            },
        ],
    });

    let shader = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nebula_lightmap_cs"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/lightmap.wgsl").into()),
        });

    let pipeline_layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nebula_lm_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("nebula_lightmap_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nebula_lm_enc"),
        });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("nebula_lightmap_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let wg = WORKGROUP_SIZE;
        pass.dispatch_workgroups(lightmap.width.div_ceil(wg), lightmap.height.div_ceil(wg), 1);
    }
    ctx.queue.submit(std::iter::once(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    Ok(())
}

/// Each mesh's atlas region, by mesh index: the meshes that carry lightmap
/// UVs share the atlas in an equal-area grid (`ceil(sqrt(n))` columns); a
/// mesh without lightmap UVs has none.
fn build_atlas_regions(scene: &SceneGeometry) -> Vec<Option<AtlasRegion>> {
    let n = scene
        .meshes
        .iter()
        .filter(|mesh| mesh.lightmap_uvs.is_some())
        .count();
    if n == 0 {
        return vec![None; scene.meshes.len()];
    }
    let cols = (n as f64).sqrt().ceil() as u32;
    let rows = (n as u32).div_ceil(cols);
    let cell_w = 1.0 / cols as f32;
    let cell_h = 1.0 / rows as f32;

    let mut next = 0u32;
    scene
        .meshes
        .iter()
        .map(|mesh| {
            mesh.lightmap_uvs.as_ref()?;
            let (col, row) = (next % cols, next / cols);
            next += 1;
            Some(AtlasRegion {
                mesh_id: mesh.id,
                uv_offset: [col as f32 * cell_w, row as f32 * cell_h],
                uv_scale: [cell_w, cell_h],
            })
        })
        .collect()
}

// ── Tiny helpers ──────────────────────────────────────────────────────────────

fn bgl_entry(
    idx: u32,
    ty: wgpu::BindingType,
    vis: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: idx,
        visibility: vis,
        ty,
        count: None,
    }
}

fn storage_ro() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}
