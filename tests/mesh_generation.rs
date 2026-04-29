use std::collections::HashMap;

use svxrender::{
    generate_visible_face_mesh, Dimensions, MaterialDef, MeshBuffers, MeshVertex, SvxModel, Voxel,
};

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
fn mesh_generation_empty_scene_has_zero_buffers() {
    let model = make_model([4, 4, 4], &[]);
    let mesh = generate_visible_face_mesh(&model);
    assert_eq!(mesh.vertices.len(), 0);
    assert_eq!(mesh.indices.len(), 0);
}

#[test]
fn mesh_generation_single_voxel_counts_are_correct() {
    let model = make_model([4, 4, 4], &[[1, 1, 1]]);
    let mesh = generate_visible_face_mesh(&model);
    let _typed: &MeshBuffers = &mesh;
    assert_eq!(mesh.vertices.len(), 24);
    assert_eq!(mesh.indices.len(), 36);
    assert!(mesh
        .indices
        .iter()
        .all(|&i| (i as usize) < mesh.vertices.len()));
    assert!(mesh
        .vertices
        .iter()
        .all(|v: &MeshVertex| v.color == [0.5, 0.2, 0.1] && v.material_index == 0));
}

#[test]
fn mesh_generation_adjacent_voxels_cull_internal_face() {
    let model = make_model([4, 4, 4], &[[1, 1, 1], [2, 1, 1]]);
    let mesh = generate_visible_face_mesh(&model);
    assert_eq!(mesh.vertices.len(), 40);
    assert_eq!(mesh.indices.len(), 60);
}

#[test]
fn mesh_generation_boundary_voxel_vertex_range_is_valid() {
    let model = make_model([3, 3, 3], &[[2, 2, 2]]);
    let mesh = generate_visible_face_mesh(&model);
    assert_eq!(mesh.vertices.len(), 24);
    assert!(mesh.vertices.iter().all(|v| {
        v.position[0] >= 2.0
            && v.position[0] <= 3.0
            && v.position[1] >= 2.0
            && v.position[1] <= 3.0
            && v.position[2] >= 2.0
            && v.position[2] <= 3.0
    }));
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[test]
fn mesh_generation_triangle_winding_matches_normals() {
    let model = make_model([2, 2, 2], &[[0, 0, 0]]);
    let mesh = generate_visible_face_mesh(&model);
    assert_eq!(mesh.indices.len() % 3, 0);

    for tri in mesh.indices.chunks_exact(3) {
        let v0 = mesh.vertices[tri[0] as usize];
        let v1 = mesh.vertices[tri[1] as usize];
        let v2 = mesh.vertices[tri[2] as usize];

        let e1 = sub(v1.position, v0.position);
        let e2 = sub(v2.position, v0.position);
        let n = cross(e1, e2);
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!(len > 0.0);
        let face_n = [n[0] / len, n[1] / len, n[2] / len];
        assert!(dot(face_n, v0.normal) > 0.99);
    }
}
