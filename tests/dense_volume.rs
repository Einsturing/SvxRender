use std::collections::HashMap;

use svxrender::{DenseVoxelVolume, Dimensions, MaterialDef, SvxModel, Voxel};

fn sample_model() -> SvxModel {
    let mut materials = HashMap::new();
    materials.insert(
        "mat_red".to_string(),
        MaterialDef {
            albedo: Some([1.0, 0.0, 0.0]),
            specular: None,
            roughness: None,
            metallic: None,
            emissive: None,
            ior: None,
        },
    );
    materials.insert(
        "mat_green".to_string(),
        MaterialDef {
            albedo: Some([0.0, 1.0, 0.0]),
            specular: None,
            roughness: None,
            metallic: None,
            emissive: None,
            ior: None,
        },
    );

    SvxModel {
        format: "svx".to_string(),
        version: "3.0".to_string(),
        dimensions: Dimensions {
            width: 2,
            height: 1,
            depth: 1,
            voxel_size: 1.0,
            min_bound: Some([10.0, 20.0, 30.0]),
            max_bound: Some([13.0, 22.0, 32.0]),
        },
        voxels: vec![
            Voxel {
                pos: [0, 0, 0],
                mat: Some("mat_red".to_string()),
                color: None,
                sdf: Some(-0.4),
            },
            Voxel {
                pos: [2, 1, 1],
                mat: Some("mat_green".to_string()),
                color: None,
                sdf: Some(-0.2),
            },
            Voxel {
                pos: [1, 0, 1],
                mat: None,
                color: Some([0.0, 0.0, 1.0]),
                sdf: None,
            },
        ],
        materials,
        meta: None,
        statistics: None,
    }
}

#[test]
fn dense_volume_builds_inclusive_grid_and_bounds() {
    let volume = DenseVoxelVolume::from_model(&sample_model()).expect("dense volume should build");
    assert_eq!(volume.size, [3, 2, 2]);
    assert_eq!(volume.min_bound, [10.0, 20.0, 30.0]);
    assert_eq!(volume.max_bound, [13.0, 22.0, 32.0]);
}

#[test]
fn dense_volume_sets_occupancy_and_prefers_voxel_color() {
    let volume = DenseVoxelVolume::from_model(&sample_model()).expect("dense volume should build");

    // index(0,0,0)
    let idx0 = 0_usize;
    assert_eq!(volume.occupancy[idx0], 255);
    assert_eq!(&volume.colors[idx0 * 4..idx0 * 4 + 4], &[255, 0, 0, 255]);

    // index(1,0,1) = x + y*sx + z*sx*sy = 1 + 0*3 + 1*3*2 = 7
    let idx1 = 7_usize;
    assert_eq!(volume.occupancy[idx1], 255);
    assert_eq!(&volume.colors[idx1 * 4..idx1 * 4 + 4], &[0, 0, 255, 255]);

    // index(2,1,1) = 2 + 1*3 + 1*3*2 = 11
    let idx2 = 11_usize;
    assert_eq!(volume.occupancy[idx2], 255);
    assert_eq!(&volume.colors[idx2 * 4..idx2 * 4 + 4], &[0, 255, 0, 255]);
    assert!(!volume.has_sdf, "partial sdf should not enable sdf path");
}

#[test]
fn dense_volume_enables_sdf_only_when_all_voxels_have_sdf() {
    let mut model = sample_model();
    for voxel in &mut model.voxels {
        voxel.sdf = Some(-0.25);
    }

    let volume = DenseVoxelVolume::from_model(&model).expect("dense volume should build");
    assert!(volume.has_sdf);
    assert_eq!(volume.voxel_world_size, 1.0);

    let idx0 = 0_usize;
    let idx1 = 7_usize;
    let idx2 = 11_usize;
    assert!(volume.sdf[idx0] < 0.0);
    assert!(volume.sdf[idx1] < 0.0);
    assert!(volume.sdf[idx2] < 0.0);
}

#[test]
fn dense_volume_builds_macro_occupancy_grid() {
    let model = SvxModel {
        format: "svx".to_string(),
        version: "3.0".to_string(),
        dimensions: Dimensions {
            width: 5,
            height: 5,
            depth: 5,
            voxel_size: 1.0,
            min_bound: None,
            max_bound: None,
        },
        voxels: vec![Voxel {
            pos: [0, 0, 0],
            mat: None,
            color: Some([1.0, 1.0, 1.0]),
            sdf: None,
        }],
        materials: HashMap::new(),
        meta: None,
        statistics: None,
    };

    let volume = DenseVoxelVolume::from_model(&model).expect("dense volume should build");
    let macro_grid = volume
        .build_macro_occupancy(2)
        .expect("macro occupancy should build");

    assert_eq!(macro_grid.brick_size, [2, 2, 2]);
    assert_eq!(macro_grid.size, [3, 3, 3]);
    assert_eq!(macro_grid.occupied_brick_count, 1);
    assert_eq!(macro_grid.occupancy[0], 255);
    assert_eq!(
        macro_grid.occupancy.iter().filter(|&&v| v > 0).count(),
        1,
        "only one brick should be occupied"
    );
}

#[test]
fn dense_volume_downsample_lod_reduces_resolution_and_keeps_coverage() {
    let volume = DenseVoxelVolume::from_model(&sample_model()).expect("dense volume should build");
    let lod = volume
        .downsample_lod(2)
        .expect("downsampled lod should be generated");

    assert_eq!(lod.size, [2, 1, 1]);
    assert_eq!(lod.min_bound, volume.min_bound);
    assert_eq!(lod.max_bound, volume.max_bound);
    assert_eq!(lod.occupied_voxel_count(), 2);
    assert_eq!(lod.voxel_world_size, 2.0);
}

#[test]
fn dense_volume_downsample_lod_averages_voxel_colors() {
    let volume = DenseVoxelVolume::from_model(&sample_model()).expect("dense volume should build");
    let lod = volume
        .downsample_lod(2)
        .expect("downsampled lod should be generated");

    let idx_a = 0usize;
    let idx_b = 1usize;
    assert_eq!(lod.occupancy[idx_a], 255);
    assert_eq!(lod.occupancy[idx_b], 255);

    let color_a = &lod.colors[idx_a * 4..idx_a * 4 + 4];
    let color_b = &lod.colors[idx_b * 4..idx_b * 4 + 4];
    assert_eq!(color_a, &[127, 0, 127, 255], "red + blue should average");
    assert_eq!(color_b, &[0, 255, 0, 255], "green voxel should remain");
}
