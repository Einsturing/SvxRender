use std::collections::HashMap;

use svxrender::volume::{OccupancyGrid, SignedDistanceField};
use svxrender::{Dimensions, MaterialDef, SvxError, SvxModel, Voxel};

fn make_model(dims: [u32; 3], positions: &[[u32; 3]]) -> SvxModel {
    let mut materials = HashMap::new();
    materials.insert(
        "mat_0".to_string(),
        MaterialDef {
            albedo: Some([0.5, 0.2, 0.1]),
            specular: None,
            roughness: Some(0.5),
            metallic: Some(0.0),
            emissive: None,
            ior: None,
        },
    );

    let voxels = positions
        .iter()
        .map(|&pos| Voxel {
            pos,
            mat: Some("mat_0".to_string()),
            color: Some([0.5, 0.2, 0.1]),
            sdf: None,
        })
        .collect();

    SvxModel {
        format: "svx".to_string(),
        version: "3.0".to_string(),
        dimensions: Dimensions {
            width: dims[0],
            height: dims[1],
            depth: dims[2],
            voxel_size: 1.0,
            min_bound: None,
            max_bound: None,
        },
        voxels,
        materials,
        meta: None,
        statistics: None,
    }
}

#[test]
fn sdf_volume_empty_scene_is_positive_or_infinite() {
    let model = make_model([2, 2, 2], &[]);
    let grid = OccupancyGrid::from_model(&model).expect("grid construction should succeed");

    assert_eq!(grid.size(), [3, 3, 3]);
    assert!(!grid.sample([0, 0, 0]));
    assert!(!grid.sample([2, 2, 2]));

    let sdf = SignedDistanceField::from_grid(&grid).expect("sdf construction should succeed");
    let center = sdf.sample([1, 1, 1]);
    assert!(center.is_sign_positive());
    assert!(center.is_infinite());
}

#[test]
fn sdf_volume_single_voxel_signs_match_inside_outside() {
    let model = make_model([2, 2, 2], &[[1, 1, 1]]);
    let grid = OccupancyGrid::from_model(&model).expect("grid construction should succeed");
    let sdf = SignedDistanceField::from_grid(&grid).expect("sdf construction should succeed");

    assert!(grid.sample([1, 1, 1]));
    assert!(
        sdf.sample([1, 1, 1]) < 0.0,
        "occupied voxel must be negative"
    );
    assert!(sdf.sample([0, 1, 1]) > 0.0, "empty voxel must be positive");
    assert!(sdf.sample([2, 1, 1]) > 0.0, "empty voxel must be positive");
}

#[test]
fn sdf_volume_inclusive_boundary_coordinates_are_supported() {
    let model = make_model([2, 2, 2], &[[2, 2, 2]]);
    let grid = OccupancyGrid::from_model(&model).expect("grid construction should succeed");
    let sdf = SignedDistanceField::from_grid(&grid).expect("sdf construction should succeed");

    assert!(grid.sample([2, 2, 2]));
    assert_eq!(grid.coord_to_uvw([2, 2, 2]), [1.0, 1.0, 1.0]);
    assert_eq!(grid.uvw_to_coord([1.0, 1.0, 1.0]), [2, 2, 2]);
    assert!(sdf.sample([2, 2, 2]) < 0.0);
}

#[test]
fn sdf_volume_uvw_sampling_and_distance_growth_are_consistent() {
    let model = make_model([3, 3, 3], &[[1, 1, 1]]);
    let grid = OccupancyGrid::from_model(&model).expect("grid construction should succeed");
    let sdf = SignedDistanceField::from_grid(&grid).expect("sdf construction should succeed");

    let near = sdf.sample([1, 1, 2]);
    let far = sdf.sample([1, 1, 3]);

    assert!(near > 0.0);
    assert!(far > near);

    assert_eq!(grid.uvw_to_coord([0.0, 0.0, 0.0]), [0, 0, 0]);
    assert_eq!(grid.uvw_to_coord([1.0, 1.0, 1.0]), [3, 3, 3]);

    assert_eq!(sdf.sample_uvw([0.0, 0.0, 0.0]), sdf.sample([0, 0, 0]));
    assert_eq!(sdf.sample_uvw([1.0, 1.0, 1.0]), sdf.sample([3, 3, 3]));
}

#[test]
fn sdf_volume_reports_overflow_instead_of_panicking() {
    let model = make_model([u32::MAX, u32::MAX, u32::MAX], &[]);
    let err = OccupancyGrid::from_model(&model)
        .expect_err("overflowing volume dimensions must return an error");
    assert_eq!(err, SvxError::VolumeAllocationOverflow);
}
