use crate::svx::{MaterialDef, SvxModel, Voxel};

use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub material_index: u32,
}

#[derive(Debug, Clone, Default)]
pub struct MeshBuffers {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
struct FaceDef {
    normal: [f32; 3],
    neighbor: [i32; 3],
    corners: [[f32; 3]; 4],
}

const FACE_DEFS: [FaceDef; 6] = [
    FaceDef {
        normal: [1.0, 0.0, 0.0],
        neighbor: [1, 0, 0],
        corners: [
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
        ],
    },
    FaceDef {
        normal: [-1.0, 0.0, 0.0],
        neighbor: [-1, 0, 0],
        corners: [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
    },
    FaceDef {
        normal: [0.0, 1.0, 0.0],
        neighbor: [0, 1, 0],
        corners: [
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
    },
    FaceDef {
        normal: [0.0, -1.0, 0.0],
        neighbor: [0, -1, 0],
        corners: [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
    },
    FaceDef {
        normal: [0.0, 0.0, 1.0],
        neighbor: [0, 0, 1],
        corners: [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
    },
    FaceDef {
        normal: [0.0, 0.0, -1.0],
        neighbor: [0, 0, -1],
        corners: [
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
    },
];

pub fn generate_visible_face_mesh(model: &SvxModel) -> MeshBuffers {
    if model.voxels.is_empty() {
        return MeshBuffers::default();
    }

    let occupied: HashSet<(u32, u32, u32)> = model
        .voxels
        .iter()
        .map(|v| (v.pos[0], v.pos[1], v.pos[2]))
        .collect();
    let material_indices = build_material_indices(&model.materials);

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for voxel in &model.voxels {
        let x = voxel.pos[0] as i32;
        let y = voxel.pos[1] as i32;
        let z = voxel.pos[2] as i32;

        let color = voxel_color(voxel, &model.materials);
        let material_index = voxel
            .mat
            .as_deref()
            .and_then(|m| material_indices.get(m).copied())
            .unwrap_or(0);

        for face in FACE_DEFS {
            let nx = x + face.neighbor[0];
            let ny = y + face.neighbor[1];
            let nz = z + face.neighbor[2];

            let hidden = nx >= 0
                && ny >= 0
                && nz >= 0
                && occupied.contains(&(nx as u32, ny as u32, nz as u32));
            if hidden {
                continue;
            }

            let base = vertices.len() as u32;
            for corner in face.corners {
                vertices.push(MeshVertex {
                    position: [
                        x as f32 + corner[0],
                        y as f32 + corner[1],
                        z as f32 + corner[2],
                    ],
                    normal: face.normal,
                    color,
                    material_index,
                });
            }

            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    MeshBuffers { vertices, indices }
}

fn build_material_indices(materials: &HashMap<String, MaterialDef>) -> HashMap<String, u32> {
    let mut names: Vec<&String> = materials.keys().collect();
    names.sort();
    names
        .into_iter()
        .enumerate()
        .map(|(i, name)| (name.clone(), i as u32))
        .collect()
}

fn voxel_color(voxel: &Voxel, materials: &HashMap<String, MaterialDef>) -> [f32; 3] {
    if let Some(color) = voxel.color {
        return color;
    }

    if let Some(mat_name) = voxel.mat.as_ref() {
        if let Some(material) = materials.get(mat_name) {
            if let Some(albedo) = material.albedo {
                return albedo;
            }
        }
    }

    [1.0, 1.0, 1.0]
}
