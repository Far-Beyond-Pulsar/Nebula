//! What a bake calls hidden really is: rooms, walls, doorways and glass, baked
//! on the GPU and checked against segments traced here. Skipped without a GPU.

use glam::Vec3;
use nebula_core::{
    context::BakeContext,
    progress::NullReporter,
    scene::{BakeMesh, MaterialDesc, SceneGeometry},
    traits::BakePass,
};
use nebula_visibility::{PvsBaker, PvsConfig, PvsOutput};
use std::sync::Arc;

fn context() -> Option<BakeContext> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).ok()?;
    let limits = device.limits();
    Some(BakeContext::from_wgpu(
        Arc::new(device),
        Arc::new(queue),
        "test".to_owned(),
        0,
        limits,
    ))
}

fn solid(scene: &mut SceneGeometry, min: [f32; 3], max: [f32; 3]) {
    of_material(scene, min, max, 0);
}

/// A closed box from `min` to `max` of material `material`.
fn of_material(scene: &mut SceneGeometry, min: [f32; 3], max: [f32; 3], material: u32) {
    let corner = |i: usize| core::array::from_fn(|k| if i >> k & 1 == 0 { min[k] } else { max[k] });
    let mut indices = Vec::new();
    for quad in [
        [0, 1, 3, 2],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 2, 6, 4],
        [1, 3, 7, 5],
    ] {
        indices.extend([quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]);
    }
    scene.add_mesh(BakeMesh {
        positions: (0..8).map(corner).collect(),
        material_ids: vec![material; indices.len() / 3],
        indices,
        ..Default::default()
    });
}

/// Floor, ceiling and outer walls of a hall 24 x 6 x 12.
fn hall() -> SceneGeometry {
    let mut scene = SceneGeometry::new();
    solid(&mut scene, [0.0, -0.5, 0.0], [24.0, 0.0, 12.0]);
    solid(&mut scene, [0.0, 6.0, 0.0], [24.0, 6.5, 12.0]);
    solid(&mut scene, [-0.5, -0.5, 0.0], [0.0, 6.5, 12.0]);
    solid(&mut scene, [24.0, -0.5, 0.0], [24.5, 6.5, 12.0]);
    solid(&mut scene, [-0.5, -0.5, -0.5], [24.5, 6.5, 0.0]);
    solid(&mut scene, [-0.5, -0.5, 12.0], [24.5, 6.5, 12.5]);
    scene
}

fn bake(ctx: &BakeContext, scene: &SceneGeometry, config: PvsConfig) -> PvsOutput {
    pollster::block_on(PvsBaker.execute(scene, &config, ctx, &NullReporter)).expect("bakes")
}

fn config() -> PvsConfig {
    PvsConfig {
        cell_size: 2.0,
        ..PvsConfig::default()
    }
}

fn sees(pvs: &PvsOutput, from: [f32; 3], to: [f32; 3]) -> bool {
    let cell = |p| pvs.cell_at(p).expect("in the grid");
    let (there, back) = (
        pvs.is_visible(cell(from), cell(to)),
        pvs.is_visible(cell(to), cell(from)),
    );
    assert_eq!(there, back, "seeing goes both ways");
    there
}

#[test]
fn an_empty_scene_bakes_to_a_set_that_hides_nothing() {
    let Some(ctx) = context() else { return };
    let pvs = bake(&ctx, &SceneGeometry::new(), config());
    for from in 0..pvs.cell_count as usize {
        assert!((0..pvs.cell_count as usize).all(|to| pvs.is_visible(from, to)));
    }
}

#[test]
fn everything_in_an_open_hall_sees_everything_in_it() {
    let Some(ctx) = context() else { return };
    let mut scene = hall();
    // Furniture hides neither itself nor the hall.
    solid(&mut scene, [19.0, 0.0, 5.0], [21.0, 1.5, 7.0]);
    solid(&mut scene, [8.0, 0.0, 3.0], [9.0, 1.0, 9.0]);
    let pvs = bake(&ctx, &scene, config());
    let points: Vec<[f32; 3]> = (0..12)
        .map(|i| i as f32 * 2.0 + 0.9)
        .flat_map(|x| [1.0, 3.0, 5.0].map(|y| (x, y)))
        .flat_map(|(x, y)| [1.0, 3.0, 5.0, 7.0, 9.0, 11.0].map(|z| [x, y, z]))
        .collect();
    for &from in &points {
        for &to in &points {
            assert!(sees(&pvs, from, to), "{from:?} and {to:?} are in one room");
        }
    }
}

#[test]
fn a_closed_wall_hides_the_rooms_behind_it_from_each_other() {
    let Some(ctx) = context() else { return };
    let mut scene = hall();
    // Through the floor and the ceiling: a line inside a slab meets nothing.
    solid(&mut scene, [11.8, -0.5, -0.5], [12.2, 6.5, 12.5]);
    let pvs = bake(&ctx, &scene, config());
    // Two cells and more from the wall, so that the dilation leaves them.
    assert!(!sees(&pvs, [3.0, 3.0, 6.0], [21.0, 3.0, 6.0]));
    assert!(!sees(&pvs, [3.0, 3.0, 2.0], [22.0, 5.0, 10.0]));
    assert!(sees(&pvs, [1.0, 1.0, 1.0], [8.0, 5.0, 11.0]));
    assert!(sees(&pvs, [15.0, 1.0, 1.0], [23.0, 5.0, 11.0]));
}

#[test]
fn glass_hides_nothing() {
    let Some(ctx) = context() else { return };
    let mut scene = hall();
    scene.materials = vec![
        MaterialDesc::default(),
        MaterialDesc {
            casts_shadows: false,
            ..Default::default()
        },
    ];
    of_material(&mut scene, [11.8, -0.2, -0.2], [12.2, 6.2, 12.2], 1);
    let pvs = bake(&ctx, &scene, config());
    assert!(sees(&pvs, [3.0, 3.0, 6.0], [21.0, 3.0, 6.0]));
}

#[test]
fn cells_too_far_to_be_looked_at_are_not_hidden() {
    let Some(ctx) = context() else { return };
    let mut scene = hall();
    solid(&mut scene, [11.8, -0.2, -0.2], [12.2, 6.2, 12.2]);
    let near = PvsConfig {
        max_ray_distance: 10.0,
        ..config()
    };
    let pvs = bake(&ctx, &scene, near);
    assert!(sees(&pvs, [1.0, 3.0, 6.0], [23.0, 3.0, 6.0]));
}

/// A doorway and a high window: no pair is hidden that a segment traced here
/// gets through.
#[test]
fn no_pair_with_an_open_line_between_is_hidden() {
    let Some(ctx) = context() else { return };
    let mut scene = hall();
    // The wall around a doorway (z 5 to 6.2, up to 2.2) and a window.
    solid(&mut scene, [11.8, -0.5, -0.5], [12.2, 6.5, 5.0]);
    solid(&mut scene, [11.8, 2.2, 5.0], [12.2, 6.5, 6.2]);
    solid(&mut scene, [11.8, -0.5, 6.2], [12.2, 4.0, 12.5]);
    solid(&mut scene, [11.8, 5.0, 6.2], [12.2, 6.5, 12.5]);
    solid(&mut scene, [17.0, 0.0, 2.0], [18.0, 3.0, 9.0]);
    // Cells of a metre: narrower than the doorway, so the set hides something.
    let pvs = bake(
        &ctx,
        &scene,
        PvsConfig {
            cell_size: 1.0,
            ray_budget: 64,
            ..config()
        },
    );
    let triangles: Vec<[Vec3; 3]> = scene
        .meshes
        .iter()
        .flat_map(|mesh| {
            mesh.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| core::array::from_fn(|i| Vec3::from(mesh.positions[t[i] as usize])))
        })
        .collect();
    let blocked = |a: Vec3, b: Vec3| {
        triangles.iter().any(|&[p, q, r]| {
            let (d, e1, e2) = (b - a, q - p, r - p);
            let h = d.cross(e2);
            let det = e1.dot(h);
            let s = a - p;
            let c = s.cross(e1);
            let (u, v, t) = (s.dot(h) / det, d.dot(c) / det, e2.dot(c) / det);
            det.abs() > 1e-9 && u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0 && t < 1.0
        })
    };
    let mut state = 1u32;
    let mut random = move || {
        state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737) as f32 / u32::MAX as f32
    };
    let (mut open, mut hidden) = (0, 0);
    for _ in 0..200_000 {
        let mut point = || Vec3::new(random(), random(), random()) * Vec3::new(24.0, 6.0, 12.0);
        let (a, b) = (point(), point());
        let seen = sees(&pvs, a.to_array(), b.to_array());
        hidden += usize::from(!seen);
        if !blocked(a, b) {
            open += 1;
            assert!(seen, "{a} sees {b}, and the set hides it");
        }
    }
    println!("{open} of 200000 segments are open, {hidden} are between hidden cells");
    assert!(
        open > 20_000,
        "{open} open segments: too few to say anything"
    );
    assert!(hidden > 10_000, "{hidden} hidden: the set is of no use");
}
