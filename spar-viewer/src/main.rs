use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::sync::Arc;

use flate2::read::GzDecoder;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use serde::Deserialize;
use wgpu::util::DeviceExt;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

#[derive(Clone, Copy, PartialEq)]
#[derive(Debug)]
enum RenderMode {
    Splat,
    ExposedFaces,
}

#[derive(Clone, Copy, PartialEq)]
enum SplatFilter {
    All,
    FaceOnly,
    EdgeCornerOnly,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    pos: [f32; 3],
    col: [f32; 3],
    normal: [f32; 3],
    sdf: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuadVertex {
    offset: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    mvp: [[f32; 4]; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    point_size: f32,
    use_normals: u32,
    use_lighting: u32,
    _pad: f32,
}

struct SceneData {
    instances: Vec<Instance>,
    center: Vec3,
    radius: f32,
    voxel_size: f32, // 0.0 if unknown (e.g. PLY)
}

fn parse_ply(path: &Path) -> SceneData {
    let file = File::open(path).expect("open ply");
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut vertex_count = 0usize;
    let mut header_len = 0usize;
    let mut has_x = false;
    let mut has_y = false;
    let mut has_z = false;
    let mut binary_little_endian = false;

    loop {
        line.clear();
        let n = reader.read_line(&mut line).expect("read header");
        header_len += n;
        let l = line.trim();
        if l == "ply" {
            continue;
        }
        if l.starts_with("format binary_little_endian") {
            binary_little_endian = true;
        }
        if l.starts_with("element vertex ") {
            vertex_count = l.split_whitespace().nth(2).unwrap().parse().unwrap();
        }
        if l.starts_with("property float x") || l.starts_with("property float32 x") {
            has_x = true;
        }
        if l.starts_with("property float y") || l.starts_with("property float32 y") {
            has_y = true;
        }
        if l.starts_with("property float z") || l.starts_with("property float32 z") {
            has_z = true;
        }
        if l == "end_header" {
            break;
        }
    }

    if !binary_little_endian {
        panic!("Only binary_little_endian PLY supported");
    }
    if !(has_x && has_y && has_z) {
        panic!("PLY must have x/y/z");
    }

    let mut raw = Vec::new();
    reader.read_to_end(&mut raw).expect("read body");
    let stride = raw.len() / vertex_count;

    let file2 = File::open(path).expect("open ply");
    let mut r2 = BufReader::new(file2);
    let mut buf = vec![0u8; header_len];
    r2.read_exact(&mut buf).unwrap();

    let header_str = String::from_utf8_lossy(&buf);
    let mut offset = 0usize;
    let mut x_off = None;
    let mut y_off = None;
    let mut z_off = None;
    let mut r_off = None;
    let mut g_off = None;
    let mut b_off = None;
    let mut in_vertex = false;
    for l in header_str.lines() {
        if l.starts_with("element vertex ") {
            in_vertex = true;
            continue;
        }
        if l.starts_with("element ") && in_vertex {
            in_vertex = false;
            continue;
        }
        if in_vertex && l.starts_with("property ") {
            let parts: Vec<&str> = l.split_whitespace().collect();
            let prop_type = parts[1];
            let name = parts[2];
            let size = match prop_type {
                "float" | "float32" => 4,
                "uchar" | "uint8" => 1,
                _ => 4,
            };
            match name {
                "x" => x_off = Some(offset),
                "y" => y_off = Some(offset),
                "z" => z_off = Some(offset),
                "red" => r_off = Some(offset),
                "green" => g_off = Some(offset),
                "blue" => b_off = Some(offset),
                _ => {}
            }
            offset += size;
        }
    }

    let mut instances = Vec::with_capacity(vertex_count);
    let mut min = Vec3::splat(f32::MAX);
    let mut max = Vec3::splat(f32::MIN);

    for i in 0..vertex_count {
        let base = i * stride;
        let x = read_f32_le(&raw, base + x_off.unwrap());
        let y = read_f32_le(&raw, base + y_off.unwrap());
        let z = read_f32_le(&raw, base + z_off.unwrap());
        let r = r_off.map(|o| raw[base + o] as f32 / 255.0).unwrap_or(1.0);
        let g = g_off.map(|o| raw[base + o] as f32 / 255.0).unwrap_or(1.0);
        let b = b_off.map(|o| raw[base + o] as f32 / 255.0).unwrap_or(1.0);
        instances.push(Instance { pos: [x, y, z], col: [r, g, b], normal: [0.0, 0.0, 1.0], sdf: 0.0 });
        min = min.min(Vec3::new(x, y, z));
        max = max.max(Vec3::new(x, y, z));
    }

    let center = (min + max) * 0.5;
    let radius = (max - min).length() * 0.5;
    SceneData { instances, center, radius, voxel_size: 0.0 }
}

fn read_f32_le(buf: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([buf[offset], buf[offset + 1], buf[offset + 2], buf[offset + 3]])
}

#[derive(Deserialize, Debug)]
struct Svx3Dimensions {
    voxel_size: f32,
    min_bound: Vec<f32>,
    #[allow(dead_code)]
    max_bound: Vec<f32>,
}

#[derive(Deserialize, Debug)]
struct Svx3Material {
    albedo: Vec<f32>,
}

#[derive(Deserialize, Debug)]
struct Svx3Voxel {
    pos: Vec<i32>,
    mat: String,
    #[allow(dead_code)]
    #[serde(default)]
    sdf: Option<f32>,
    #[allow(dead_code)]
    #[serde(default)]
    normal: Option<Vec<f32>>,
    #[allow(dead_code)]
    #[serde(default)]
    color: Option<Vec<f32>>,
}

#[derive(Deserialize, Debug)]
struct Svx3Root {
    format: String,
    dimensions: Svx3Dimensions,
    materials: HashMap<String, Svx3Material>,
    voxels: Vec<Svx3Voxel>,
}

fn is_face_voxel(pos: (i32, i32, i32), occupancy: &HashSet<(i32, i32, i32)>) -> bool {
    let neighbor_dirs = [
        (1i32, 0i32, 0i32), (-1, 0, 0),
        (0, 1, 0), (0, -1, 0),
        (0, 0, 1), (0, 0, -1),
    ];
    let empty_dirs: Vec<_> = neighbor_dirs.iter()
        .filter(|d| !occupancy.contains(&(pos.0 + d.0, pos.1 + d.1, pos.2 + d.2)))
        .copied()
        .collect();

    if empty_dirs.is_empty() {
        return true; // Internal voxel (surface_layers=0)
    }
    if empty_dirs.len() == 1 {
        return true; // Solid surface face
    }
    if empty_dirs.len() == 2 {
        // Thin-shell face if the two empties are opposite directions
        let d0 = empty_dirs[0];
        let d1 = empty_dirs[1];
        return d0.0 == -d1.0 && d0.1 == -d1.1 && d0.2 == -d1.2;
    }
    // 3+ empties: edge or corner
    false
}

fn parse_svx3(path: &Path, render_mode: RenderMode, splat_filter: SplatFilter, double_sided: bool) -> SceneData {
    let file = File::open(path).expect("open svx3");
    let root: Svx3Root = serde_json::from_reader(file).expect("parse svx3 json");
    assert_eq!(root.format, "svx", "unsupported format");

    let vsize = root.dimensions.voxel_size;
    let min_bound = Vec3::new(
        root.dimensions.min_bound.get(0).copied().unwrap_or(0.0),
        root.dimensions.min_bound.get(1).copied().unwrap_or(0.0),
        root.dimensions.min_bound.get(2).copied().unwrap_or(0.0),
    );

    let occupancy: HashSet<(i32, i32, i32)> = root.voxels.iter()
        .map(|v| (v.pos[0], v.pos[1], v.pos[2]))
        .collect();

    let mut instances = Vec::new();
    let mut min = Vec3::splat(f32::MAX);
    let mut max = Vec3::splat(f32::MIN);

    let face_dirs = [
        ([1.0f32, 0.0, 0.0], (1i32, 0i32, 0i32)),
        ([-1.0, 0.0, 0.0], (-1, 0, 0)),
        ([0.0, 1.0, 0.0], (0, 1, 0)),
        ([0.0, -1.0, 0.0], (0, -1, 0)),
        ([0.0, 0.0, 1.0], (0, 0, 1)),
        ([0.0, 0.0, -1.0], (0, 0, -1)),
    ];

    for v in &root.voxels {
        let pos = (v.pos[0], v.pos[1], v.pos[2]);
        let world_center = min_bound + Vec3::new(
            pos.0 as f32 + 0.5,
            pos.1 as f32 + 0.5,
            pos.2 as f32 + 0.5,
        ) * vsize;

        let col = v.color.as_ref().and_then(|c| {
            if c.len() >= 3 {
                Some([c[0], c[1], c[2]])
            } else {
                None
            }
        }).or_else(|| {
            root.materials.get(&v.mat).map(|m| {
                [
                    m.albedo.get(0).copied().unwrap_or(1.0),
                    m.albedo.get(1).copied().unwrap_or(1.0),
                    m.albedo.get(2).copied().unwrap_or(1.0),
                ]
            })
        }).unwrap_or([1.0; 3]);

        if render_mode == RenderMode::ExposedFaces {
            let refined_normal = v.normal.as_ref().map(|n| {
                Vec3::new(*n.get(0).unwrap_or(&0.0), *n.get(1).unwrap_or(&0.0), *n.get(2).unwrap_or(&1.0))
            }).unwrap_or(Vec3::new(0.0, 0.0, 1.0));
            for (normal, dir) in &face_dirs {
                let neighbor = (pos.0 + dir.0, pos.1 + dir.1, pos.2 + dir.2);
                if !occupancy.contains(&neighbor) {
                    let face_n = Vec3::from(*normal);
                    if !double_sided && face_n.dot(refined_normal) <= 0.0 {
                        // If the opposite side is also empty, this is a thin-shell voxel
                        // and both faces should be rendered.
                        let opposite = (pos.0 - dir.0, pos.1 - dir.1, pos.2 - dir.2);
                        if occupancy.contains(&opposite) {
                            continue; // solid: inner face, cull it
                        }
                    }
                    let face_center = world_center + face_n * 0.5 * vsize;
                    instances.push(Instance {
                        pos: face_center.into(),
                        col,
                        normal: *normal,
                        sdf: 0.0,
                    });
                    min = min.min(face_center);
                    max = max.max(face_center);
                }
            }
        } else {
            let is_face = is_face_voxel(pos, &occupancy);
            let include = match splat_filter {
                SplatFilter::All => true,
                SplatFilter::FaceOnly => is_face,
                SplatFilter::EdgeCornerOnly => !is_face,
            };
            if !include { continue; }

            let normal = v.normal.as_ref().map(|n| {
                [*n.get(0).unwrap_or(&0.0), *n.get(1).unwrap_or(&0.0), *n.get(2).unwrap_or(&1.0)]
            }).unwrap_or([0.0, 0.0, 1.0]);
            let sdf = v.sdf.unwrap_or(0.0);
            // Face-only splats: offset to voxel boundary so the surface aligns with
            // the actual voxelized geometry (matches exposed-face mode position).
            let instance_pos = if splat_filter == SplatFilter::FaceOnly {
                world_center + Vec3::from(normal) * 0.5 * vsize
            } else {
                world_center
            };
            instances.push(Instance { pos: instance_pos.into(), col, normal, sdf });
            min = min.min(instance_pos);
            max = max.max(instance_pos);
        }
    }

    // Fallback: if all voxels were filtered out, compute bounds from original voxel centers
    if instances.is_empty() {
        for v in &root.voxels {
            let world = min_bound + Vec3::new(
                v.pos[0] as f32 + 0.5,
                v.pos[1] as f32 + 0.5,
                v.pos[2] as f32 + 0.5,
            ) * vsize;
            min = min.min(world);
            max = max.max(world);
        }
        // Push a single dummy instance so buffer is non-empty
        instances.push(Instance {
            pos: ((min + max) * 0.5).into(),
            col: [1.0, 1.0, 1.0],
            normal: [0.0, 0.0, 1.0],
            sdf: 0.0,
        });
    }

    let center = (min + max) * 0.5;
    let radius = (max - min).length() * 0.5;
    SceneData { instances, center, radius, voxel_size: root.dimensions.voxel_size }
}

// ---- SVX3U (ultra-compact) format ----

#[derive(Deserialize, Debug)]
struct Svx3uPaletteEntry {
    a: Vec<f32>,
}

#[derive(Deserialize, Debug)]
struct Svx3uData {
    positions: String,
    materials: String,
}

#[derive(Deserialize, Debug)]
struct Svx3uRoot {
    format: String,
    #[allow(dead_code)]
    dimensions: Svx3uDimensions,
    #[allow(dead_code)]
    bounds: Svx3uBounds,
    n_voxels: usize,
    palette: HashMap<String, Svx3uPaletteEntry>,
    data: Svx3uData,
}

#[derive(Deserialize, Debug)]
struct Svx3uDimensions {
    #[allow(dead_code)]
    width: u32,
    #[allow(dead_code)]
    height: u32,
    #[allow(dead_code)]
    depth: u32,
    voxel_size: f32,
}

#[derive(Deserialize, Debug)]
struct Svx3uBounds {
    #[allow(dead_code)]
    min: Vec<f32>,
    #[allow(dead_code)]
    max: Vec<f32>,
}

fn decode_delta_rle(data: &[u8], out: &mut Vec<[i32; 3]>) {
    if data.is_empty() {
        return;
    }
    let mut offset = 0;
    let mut prev = [0i32; 3];
    let mut first = true;
    while offset + 13 <= data.len() {
        let cnt = data[offset] as usize;
        offset += 1;
        let dx = i32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]);
        offset += 4;
        let dy = i32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]);
        offset += 4;
        let dz = i32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]);
        offset += 4;
        if first {
            for _ in 0..cnt {
                prev = [dx, dy, dz];
                out.push(prev);
            }
            first = false;
        } else {
            for _ in 0..cnt {
                prev = [prev[0] + dx, prev[1] + dy, prev[2] + dz];
                out.push(prev);
            }
        }
    }
}

fn decode_materials_rle(data: &[u8], out: &mut Vec<u8>) {
    let mut offset = 0;
    while offset + 2 <= data.len() {
        let v = data[offset];
        let c = data[offset + 1] as usize;
        offset += 2;
        for _ in 0..c {
            out.push(v);
        }
    }
}

fn parse_svx3u(path: &Path, render_mode: RenderMode, splat_filter: SplatFilter, double_sided: bool) -> SceneData {
    let file = File::open(path).expect("open svx3u");
    let root: Svx3uRoot = serde_json::from_reader(file).expect("parse svx3u json");
    assert_eq!(root.format, "svx3u", "unsupported format");

    let vsize = root.dimensions.voxel_size;
    let min_bound = Vec3::new(
        root.bounds.min.get(0).copied().unwrap_or(0.0),
        root.bounds.min.get(1).copied().unwrap_or(0.0),
        root.bounds.min.get(2).copied().unwrap_or(0.0),
    );
    let max_bound = Vec3::new(
        root.bounds.max.get(0).copied().unwrap_or(0.0),
        root.bounds.max.get(1).copied().unwrap_or(0.0),
        root.bounds.max.get(2).copied().unwrap_or(0.0),
    );
    let bounds_center = (min_bound + max_bound) * 0.5;

    let pos_bytes = base64::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        &root.data.positions,
    ).expect("decode positions base64");
    let mut positions: Vec<[i32; 3]> = Vec::with_capacity(root.n_voxels);
    decode_delta_rle(&pos_bytes, &mut positions);

    let mat_bytes = base64::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        &root.data.materials,
    ).expect("decode materials base64");
    let mut mat_indices: Vec<u8> = Vec::with_capacity(root.n_voxels);
    decode_materials_rle(&mat_bytes, &mut mat_indices);

    let n = positions.len().min(mat_indices.len());

    let occupancy: HashSet<(i32, i32, i32)> = positions.iter().take(n)
        .map(|p| (p[0], p[1], p[2]))
        .collect();

    let mut instances = Vec::new();
    let mut min = Vec3::splat(f32::MAX);
    let mut max = Vec3::splat(f32::MIN);

    let face_dirs = [
        ([1.0f32, 0.0, 0.0], (1i32, 0i32, 0i32)),
        ([-1.0, 0.0, 0.0], (-1, 0, 0)),
        ([0.0, 1.0, 0.0], (0, 1, 0)),
        ([0.0, -1.0, 0.0], (0, -1, 0)),
        ([0.0, 0.0, 1.0], (0, 0, 1)),
        ([0.0, 0.0, -1.0], (0, 0, -1)),
    ];

    for i in 0..n {
        let p = positions[i];
        let pos = (p[0], p[1], p[2]);
        let world_center = min_bound + Vec3::new(
            p[0] as f32 + 0.5,
            p[1] as f32 + 0.5,
            p[2] as f32 + 0.5,
        ) * vsize;
        let idx = mat_indices[i].to_string();
        let col = root.palette.get(&idx).map(|m| {
            [
                m.a.get(0).copied().unwrap_or(1.0),
                m.a.get(1).copied().unwrap_or(1.0),
                m.a.get(2).copied().unwrap_or(1.0),
            ]
        }).unwrap_or([1.0; 3]);

        if render_mode == RenderMode::ExposedFaces {
            for (normal, dir) in &face_dirs {
                let neighbor = (pos.0 + dir.0, pos.1 + dir.1, pos.2 + dir.2);
                if !occupancy.contains(&neighbor) {
                    let face_n = Vec3::from(*normal);
                    if !double_sided {
                        // Without normals, skip inner faces by assuming outward-facing only.
                        // Center-to-bound heuristic: face pointing toward model center is inner.
                        let to_center = bounds_center - world_center;
                        if face_n.dot(to_center) > 0.0 {
                            continue;
                        }
                    }
                    let face_center = world_center + face_n * 0.5 * vsize;
                    instances.push(Instance {
                        pos: face_center.into(),
                        col,
                        normal: *normal,
                        sdf: 0.0,
                    });
                    min = min.min(face_center);
                    max = max.max(face_center);
                }
            }
        } else {
            let is_face = is_face_voxel(pos, &occupancy);
            let include = match splat_filter {
                SplatFilter::All => true,
                SplatFilter::FaceOnly => is_face,
                SplatFilter::EdgeCornerOnly => !is_face,
            };
            if !include { continue; }

            instances.push(Instance { pos: world_center.into(), col, normal: [0.0, 0.0, 1.0], sdf: 0.0 });
            min = min.min(world_center);
            max = max.max(world_center);
        }
    }

    if instances.is_empty() {
        for i in 0..n {
            let p = positions[i];
            let world = min_bound + Vec3::new(p[0] as f32 + 0.5, p[1] as f32 + 0.5, p[2] as f32 + 0.5) * vsize;
            min = min.min(world);
            max = max.max(world);
        }
        instances.push(Instance {
            pos: ((min + max) * 0.5).into(),
            col: [1.0, 1.0, 1.0],
            normal: [0.0, 0.0, 1.0],
            sdf: 0.0,
        });
    }

    let center = (min + max) * 0.5;
    let radius = (max - min).length() * 0.5;
    SceneData { instances, center, radius, voxel_size: vsize }
}

// ---- SVXLOD format ----

#[derive(Deserialize, Debug)]
struct SvxLodLevel {
    #[allow(dead_code)]
    lod: u32,
    voxel_size: f32,
    #[allow(dead_code)]
    dimensions: Svx3uDimensions,
    n_voxels: usize,
    positions: String,
    materials: String,
    #[allow(dead_code)]
    sdf: Option<String>,
    normals: Option<String>,
    colors: Option<String>,
}

#[derive(Deserialize, Debug)]
struct SvxLodRoot {
    format: String,
    bounds: Svx3uBounds,
    palette: HashMap<String, Svx3uPaletteEntry>,
    levels: Vec<SvxLodLevel>,
}

fn parse_svxlod(path: &Path, render_mode: RenderMode, splat_filter: SplatFilter, double_sided: bool) -> SceneData {
    let file = File::open(path).expect("open svxlod");
    let root: SvxLodRoot = serde_json::from_reader(file).expect("parse svxlod json");
    assert_eq!(root.format, "svxlod", "unsupported format");

    let level = root.levels.first().expect("no LOD levels");
    let vsize = level.voxel_size;
    let min_bound = Vec3::new(
        root.bounds.min.get(0).copied().unwrap_or(0.0),
        root.bounds.min.get(1).copied().unwrap_or(0.0),
        root.bounds.min.get(2).copied().unwrap_or(0.0),
    );
    let max_bound = Vec3::new(
        root.bounds.max.get(0).copied().unwrap_or(0.0),
        root.bounds.max.get(1).copied().unwrap_or(0.0),
        root.bounds.max.get(2).copied().unwrap_or(0.0),
    );
    let _bounds_center = (min_bound + max_bound) * 0.5;

    let pos_b64 = base64::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        &level.positions,
    ).expect("decode positions base64");
    let mut pos_reader = GzDecoder::new(&pos_b64[..]);
    let mut pos_bytes = Vec::new();
    pos_reader.read_to_end(&mut pos_bytes).expect("decompress positions");
    let mut positions: Vec<[i32; 3]> = Vec::with_capacity(level.n_voxels);
    decode_delta_rle(&pos_bytes, &mut positions);

    let mat_b64 = base64::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        &level.materials,
    ).expect("decode materials base64");
    let mut mat_reader = GzDecoder::new(&mat_b64[..]);
    let mut mat_bytes = Vec::new();
    mat_reader.read_to_end(&mut mat_bytes).expect("decompress materials");
    let mut mat_indices: Vec<u8> = Vec::with_capacity(level.n_voxels);
    decode_materials_rle(&mat_bytes, &mut mat_indices);

    let n = positions.len().min(mat_indices.len());

    // Decode per-voxel normals, SDF, and colors if present.
    let mut svx_normals: Vec<[f32; 3]> = Vec::new();
    let mut svx_sdfs: Vec<f32> = Vec::new();
    let mut svx_colors: Vec<[f32; 3]> = Vec::new();
    if let Some(ref normals_b64) = level.normals {
        let norm_b64 = base64::Engine::decode(
            &base64::engine::general_purpose::STANDARD,
            normals_b64,
        ).expect("decode normals base64");
        let mut norm_reader = GzDecoder::new(&norm_b64[..]);
        let mut norm_bytes = Vec::new();
        norm_reader.read_to_end(&mut norm_bytes).expect("decompress normals");
        // Each normal is 3 floats (12 bytes)
        for chunk in norm_bytes.chunks_exact(12) {
            let nx = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let ny = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let nz = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            svx_normals.push([nx, ny, nz]);
        }
    }
    if let Some(ref sdf_b64) = level.sdf {
        let sdf_b64 = base64::Engine::decode(
            &base64::engine::general_purpose::STANDARD,
            sdf_b64,
        ).expect("decode sdf base64");
        let mut sdf_reader = GzDecoder::new(&sdf_b64[..]);
        let mut sdf_bytes = Vec::new();
        sdf_reader.read_to_end(&mut sdf_bytes).expect("decompress sdf");
        for chunk in sdf_bytes.chunks_exact(4) {
            let s = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            svx_sdfs.push(s);
        }
    }
    if let Some(ref colors_b64) = level.colors {
        let col_b64 = base64::Engine::decode(
            &base64::engine::general_purpose::STANDARD,
            colors_b64,
        ).expect("decode colors base64");
        let mut col_reader = GzDecoder::new(&col_b64[..]);
        let mut col_bytes = Vec::new();
        col_reader.read_to_end(&mut col_bytes).expect("decompress colors");
        for chunk in col_bytes.chunks_exact(12) {
            let cr = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let cg = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let cb = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            svx_colors.push([cr, cg, cb]);
        }
    }

    let occupancy: HashSet<(i32, i32, i32)> = positions.iter().take(n)
        .map(|p| (p[0], p[1], p[2]))
        .collect();

    let mut instances = Vec::new();
    let mut min = Vec3::splat(f32::MAX);
    let mut max = Vec3::splat(f32::MIN);

    let face_dirs = [
        ([1.0f32, 0.0, 0.0], (1i32, 0i32, 0i32)),
        ([-1.0, 0.0, 0.0], (-1, 0, 0)),
        ([0.0, 1.0, 0.0], (0, 1, 0)),
        ([0.0, -1.0, 0.0], (0, -1, 0)),
        ([0.0, 0.0, 1.0], (0, 0, 1)),
        ([0.0, 0.0, -1.0], (0, 0, -1)),
    ];

    for i in 0..n {
        let p = positions[i];
        let pos = (p[0], p[1], p[2]);
        let world_center = min_bound + Vec3::new(
            p[0] as f32 + 0.5,
            p[1] as f32 + 0.5,
            p[2] as f32 + 0.5,
        ) * vsize;

        let idx = mat_indices[i].to_string();
        let col = if i < svx_colors.len() {
            svx_colors[i]
        } else {
            root.palette.get(&idx).map(|m| {
                [
                    m.a.get(0).copied().unwrap_or(1.0),
                    m.a.get(1).copied().unwrap_or(1.0),
                    m.a.get(2).copied().unwrap_or(1.0),
                ]
            }).unwrap_or([1.0; 3])
        };

        if render_mode == RenderMode::ExposedFaces {
            let refined_normal = if i < svx_normals.len() {
                Vec3::from(svx_normals[i])
            } else {
                Vec3::new(0.0, 0.0, 1.0)
            };
            for (normal, dir) in &face_dirs {
                let neighbor = (pos.0 + dir.0, pos.1 + dir.1, pos.2 + dir.2);
                if !occupancy.contains(&neighbor) {
                    let face_n = Vec3::from(*normal);
                    if !double_sided && face_n.dot(refined_normal) <= 0.0 {
                        // Thin-shell check: if opposite side is also empty, keep the face
                        let opposite = (pos.0 - dir.0, pos.1 - dir.1, pos.2 - dir.2);
                        if occupancy.contains(&opposite) {
                            continue;
                        }
                    }
                    let face_center = world_center + face_n * 0.5 * vsize;
                    instances.push(Instance {
                        pos: face_center.into(),
                        col,
                        normal: *normal,
                        sdf: 0.0,
                    });
                    min = min.min(face_center);
                    max = max.max(face_center);
                }
            }
        } else {
            let is_face = is_face_voxel(pos, &occupancy);
            let include = match splat_filter {
                SplatFilter::All => true,
                SplatFilter::FaceOnly => is_face,
                SplatFilter::EdgeCornerOnly => !is_face,
            };
            if !include { continue; }

            let normal = if i < svx_normals.len() {
                svx_normals[i]
            } else {
                [0.0, 0.0, 1.0]
            };
            let sdf = if i < svx_sdfs.len() {
                svx_sdfs[i]
            } else {
                0.0
            };
            instances.push(Instance { pos: world_center.into(), col, normal, sdf });
            min = min.min(world_center);
            max = max.max(world_center);
        }
    }

    if instances.is_empty() {
        for i in 0..n {
            let p = positions[i];
            let world = min_bound + Vec3::new(p[0] as f32 + 0.5, p[1] as f32 + 0.5, p[2] as f32 + 0.5) * vsize;
            min = min.min(world);
            max = max.max(world);
        }
        instances.push(Instance {
            pos: ((min + max) * 0.5).into(),
            col: [1.0, 1.0, 1.0],
            normal: [0.0, 0.0, 1.0],
            sdf: 0.0,
        });
    }

    let center = (min + max) * 0.5;
    let radius = (max - min).length() * 0.5;
    SceneData { instances, center, radius, voxel_size: level.voxel_size }
}

struct Camera {
    center: Vec3,
    distance: f32,
    azimuth: f32,
    altitude: f32,
}

impl Camera {
    fn view_proj(&self, aspect: f32) -> Mat4 {
        // Z-up coordinate system (SVX3 convention)
        // Default view: red (+X) right, green (+Y) into screen, blue (+Z) up
        let eye = self.center
            + Vec3::new(
                self.distance * self.altitude.cos() * self.azimuth.sin(),
                -self.distance * self.altitude.cos() * self.azimuth.cos(),
                self.distance * self.altitude.sin(),
            );
        let view = Mat4::look_at_rh(eye, self.center, Vec3::Z);
        let proj = Mat4::perspective_rh_gl(45f32.to_radians(), aspect, 0.01, 1000.0);
        proj * view
    }

    fn right_and_up(&self) -> (Vec3, Vec3) {
        let eye = self.center
            + Vec3::new(
                self.distance * self.altitude.cos() * self.azimuth.sin(),
                -self.distance * self.altitude.cos() * self.azimuth.cos(),
                self.distance * self.altitude.sin(),
            );
        let view = Mat4::look_at_rh(eye, self.center, Vec3::Z);
        (
            Vec3::new(view.x_axis.x, view.x_axis.y, view.x_axis.z),
            Vec3::new(view.y_axis.x, view.y_axis.y, view.y_axis.z),
        )
    }
}

struct App {
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    config: Option<wgpu::SurfaceConfiguration>,
    render_pipeline: Option<wgpu::RenderPipeline>,
    instance_buffer: Option<wgpu::Buffer>,
    quad_buffer: Option<wgpu::Buffer>,
    index_buffer: Option<wgpu::Buffer>,
    uniform_buffer: Option<wgpu::Buffer>,
    bind_group: Option<wgpu::BindGroup>,
    depth_texture: Option<wgpu::Texture>,
    depth_view: Option<wgpu::TextureView>,
    camera: Camera,
    mouse_down: bool,
    last_mouse: (f32, f32),
    n_instances: u32,
    instances: Vec<Instance>,
    point_size: f32,
    use_normals: bool,
    use_lighting: bool,
    render_mode: RenderMode,
    double_sided: bool,
}

const QUAD_VERTS: [QuadVertex; 4] = [
    QuadVertex { offset: [-1.0, -1.0] },
    QuadVertex { offset: [ 1.0, -1.0] },
    QuadVertex { offset: [ 1.0,  1.0] },
    QuadVertex { offset: [-1.0,  1.0] },
];

const QUAD_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

impl App {
    fn new(data: SceneData, use_normals: bool, use_lighting: bool, render_mode: RenderMode, double_sided: bool) -> Self {
        let dist = data.radius * 2.5_f32.max(0.1);
        // When voxel_size is known, base splat size on it to avoid excessive overlap.
        // Diameter = voxel_size * 1.6 gives slight overlap without blur.
        // Square splat: half-edge = voxel_size/2, full edge = voxel_size.
        // Adjacent voxel faces align edge-to-edge forming a continuous plane.
        let point_size = if data.voxel_size > 0.0 {
            data.voxel_size * 0.5
        } else {
            data.radius * 0.015
        };
        Self {
            window: None,
            surface: None,
            device: None,
            queue: None,
            config: None,
            render_pipeline: None,
            instance_buffer: None,
            quad_buffer: None,
            index_buffer: None,
            uniform_buffer: None,
            bind_group: None,
            depth_texture: None,
            depth_view: None,
            camera: Camera {
                center: data.center,
                distance: dist,
                azimuth: 0.0,
                altitude: 0.3,
            },
            mouse_down: false,
            last_mouse: (0.0, 0.0),
            n_instances: data.instances.len() as u32,
            instances: data.instances,
            point_size,
            use_normals,
            use_lighting,
            render_mode,
            double_sided,
        }
    }

    fn init_wgpu(&mut self, event_loop: &ActiveEventLoop) {
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title("Spar Viewer"))
                .unwrap(),
        );
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let surface = instance.create_surface(window.clone()).unwrap();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("request adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                label: None,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("request device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats.iter().copied().find(|f| f.is_srgb()).unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width,
            height: size.height,
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uniforms"),
            contents: bytemuck::cast_slice(&[Uniforms {
                mvp: Mat4::IDENTITY.to_cols_array_2d(),
                cam_right: [1.0, 0.0, 0.0, 0.0],
                cam_up: [0.0, 1.0, 0.0, 0.0],
                point_size: self.point_size,
                use_normals: if self.use_normals { 1 } else { 0 },
                use_lighting: if self.use_lighting { 1 } else { 0 },
                _pad: 0.0,
            }]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bind_group_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bind_group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("render_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<QuadVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x2,
                        }],
                    },
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Instance>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[
                            wgpu::VertexAttribute {
                                offset: 0,
                                shader_location: 1,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 12,
                                shader_location: 2,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 24,
                                shader_location: 3,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 36,
                                shader_location: 4,
                                format: wgpu::VertexFormat::Float32,
                            },
                        ],
                    },
                ],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: if self.render_mode == RenderMode::ExposedFaces {
                    Some(wgpu::Face::Back)
                } else {
                    None
                },
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let width = config.width;
        let height = config.height;
        self.window = Some(window);
        self.surface = Some(surface);
        self.device = Some(device);
        self.queue = Some(queue);
        self.config = Some(config);
        self.render_pipeline = Some(render_pipeline);
        self.uniform_buffer = Some(uniform_buffer);
        self.bind_group = Some(bind_group);
        self.create_depth_texture(width, height);
    }

    fn create_depth_texture(&mut self, width: u32, height: u32) {
        let device = self.device.as_ref().unwrap();
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.depth_texture = Some(texture);
        self.depth_view = Some(view);
    }

    fn upload_buffers(&mut self) {
        let device = self.device.as_ref().unwrap();
        self.instance_buffer = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("instances"),
            contents: bytemuck::cast_slice(&self.instances),
            usage: wgpu::BufferUsages::VERTEX,
        }));
        self.quad_buffer = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad"),
            contents: bytemuck::cast_slice(&QUAD_VERTS),
            usage: wgpu::BufferUsages::VERTEX,
        }));
        self.index_buffer = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("indices"),
            contents: bytemuck::cast_slice(&QUAD_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        }));
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        let config = self.config.as_mut().unwrap();
        config.width = size.width;
        config.height = size.height;
        self.surface.as_ref().unwrap().configure(self.device.as_ref().unwrap(), config);
        self.create_depth_texture(size.width, size.height);
    }

    fn update_uniforms(&self) {
        let size = self.window.as_ref().unwrap().inner_size();
        let aspect = size.width as f32 / size.height.max(1) as f32;
        let mvp = self.camera.view_proj(aspect);
        let (right, up) = self.camera.right_and_up();
        let queue = self.queue.as_ref().unwrap();
        queue.write_buffer(
            self.uniform_buffer.as_ref().unwrap(),
            0,
            bytemuck::cast_slice(&[Uniforms {
                mvp: mvp.to_cols_array_2d(),
                cam_right: [right.x, right.y, right.z, 0.0],
                cam_up: [up.x, up.y, up.z, 0.0],
                point_size: self.point_size,
                use_normals: if self.use_normals { 1 } else { 0 },
                use_lighting: if self.use_lighting { 1 } else { 0 },
                _pad: 0.0,
            }]),
        );
    }

    fn draw(&mut self) {
        let surface = self.surface.as_ref().unwrap();
        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();
        let output = surface.get_current_texture().unwrap();
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("encoder") });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.12, g: 0.12, b: 0.14, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self.depth_view.as_ref().unwrap(),
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(self.render_pipeline.as_ref().unwrap());
            rpass.set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
            rpass.set_vertex_buffer(0, self.quad_buffer.as_ref().unwrap().slice(..));
            rpass.set_vertex_buffer(1, self.instance_buffer.as_ref().unwrap().slice(..));
            rpass.set_index_buffer(self.index_buffer.as_ref().unwrap().slice(..), wgpu::IndexFormat::Uint16);
            rpass.draw_indexed(0..6, 0, 0..self.n_instances);
        }
        queue.submit(std::iter::once(encoder.finish()));
        output.present();
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            self.init_wgpu(event_loop);
            self.upload_buffers();
            self.update_uniforms();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                self.resize(size);
            }
            WindowEvent::MouseInput { button: MouseButton::Left, state, .. } => {
                self.mouse_down = state == ElementState::Pressed;
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (x, y) = (position.x as f32, position.y as f32);
                if self.mouse_down {
                    let dx = x - self.last_mouse.0;
                    let dy = y - self.last_mouse.1;
                    self.camera.azimuth -= dx * 0.005;
                    self.camera.altitude += dy * 0.005;
                    self.camera.altitude = self.camera.altitude.clamp(-1.4, 1.4);
                    self.update_uniforms();
                }
                self.last_mouse = (x, y);
            }
            WindowEvent::MouseWheel { delta: MouseScrollDelta::LineDelta(_, y), .. } => {
                self.camera.distance *= 0.9_f32.powf(y);
                self.camera.distance = self.camera.distance.max(0.01);
                self.update_uniforms();
            }
            WindowEvent::MouseWheel { delta: MouseScrollDelta::PixelDelta(pos), .. } => {
                let y = pos.y as f32;
                self.camera.distance *= 0.99_f32.powf(y);
                self.camera.distance = self.camera.distance.max(0.01);
                self.update_uniforms();
            }
            WindowEvent::RedrawRequested => {
                self.draw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

const SHADER: &str = r#"
struct Uniforms {
    mvp: mat4x4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    point_size: f32,
    use_normals: u32,
    use_lighting: u32,
};
@binding(0) @group(0) var<uniform> uniforms: Uniforms;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) quad_coord: vec2<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) sdf: f32,
};

@vertex
fn vs_main(
    @location(0) offset: vec2<f32>,
    @location(1) pos: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) normal: vec3<f32>,
    @location(4) sdf: f32,
) -> VertexOutput {
    var out: VertexOutput;

    if (uniforms.use_normals != 0u) {
        // Surface-aligned splat: disk lies in the plane perpendicular to the voxel normal.
        let n = normalize(normal);
        let up = vec3<f32>(0.0, 0.0, 1.0);
        let ref_vec = select(up, vec3<f32>(1.0, 0.0, 0.0), abs(dot(n, up)) > 0.99);
        let tangent = normalize(cross(ref_vec, n));
        let bitangent = cross(n, tangent);
        let world_pos = pos + (tangent * offset.x + bitangent * offset.y) * uniforms.point_size;
        out.clip_position = uniforms.mvp * vec4<f32>(world_pos, 1.0);
    } else {
        // True billboard: quad always faces camera using world-space camera axes.
        let cam_right = uniforms.cam_right.xyz;
        let cam_up = uniforms.cam_up.xyz;
        let world_pos = pos + (cam_right * offset.x + cam_up * offset.y) * uniforms.point_size;
        out.clip_position = uniforms.mvp * vec4<f32>(world_pos, 1.0);
    }

    out.color = color;
    out.quad_coord = offset;
    out.normal = normal;
    out.sdf = sdf;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let ax = abs(in.quad_coord.x);
    let ay = abs(in.quad_coord.y);

    // Hard square boundary — no alpha fade on edges so adjacent squares
    // on the same plane form a continuous flat surface without gaps.
    if (ax > 1.0 || ay > 1.0) {
        discard;
    }

    // Tiny rounded corners (radius 0.04) just to break harsh pixel aliasing.
    // Small enough that four adjacent squares still fully cover the junction.
    let corner = length(max(vec2<f32>(ax, ay) - vec2<f32>(0.96, 0.96), vec2<f32>(0.0, 0.0)));
    if (corner > 0.04) {
        discard;
    }

    var color = in.color;
    if (uniforms.use_lighting != 0u) {
        let n = normalize(in.normal);
        let light_dir = normalize(vec3<f32>(0.5, 0.8, 0.3));
        let diffuse = max(dot(n, light_dir), 0.0);
        let ambient = 0.35;
        color = color * (ambient + diffuse * 0.65);
    }
    return vec4<f32>(color, 1.0);
}
"#;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut path = None;
    let mut use_normals = false;
    let mut use_lighting = false;
    let mut render_mode = RenderMode::Splat;
    let mut splat_filter = SplatFilter::All;
    let mut double_sided = false;

    let mut i = 1;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--surface" {
            use_normals = true;
        } else if arg == "--lit" {
            use_lighting = true;
        } else if arg == "--mode" && i + 1 < args.len() {
            i += 1;
            match args[i].as_str() {
                "splat" => render_mode = RenderMode::Splat,
                "faces" => render_mode = RenderMode::ExposedFaces,
                _ => eprintln!("Unknown mode: {}. Use 'splat' or 'faces'.", args[i]),
            }
        } else if arg == "--splat-filter" && i + 1 < args.len() {
            i += 1;
            match args[i].as_str() {
                "all" => splat_filter = SplatFilter::All,
                "face-only" => splat_filter = SplatFilter::FaceOnly,
                "edge-corner-only" => splat_filter = SplatFilter::EdgeCornerOnly,
                _ => eprintln!("Unknown filter: {}. Use 'all', 'face-only', or 'edge-corner-only'.", args[i]),
            }
        } else if arg == "--double-sided" {
            double_sided = true;
        } else if !arg.starts_with("-") {
            path = Some(arg.clone());
        }
        i += 1;
    }

    if render_mode == RenderMode::ExposedFaces {
        use_normals = true;
    }

    let path = path.expect("Usage: spar-viewer [--surface] [--lit] [--mode splat|faces] [--splat-filter all|face-only|edge-corner-only] [--double-sided] <file.ply|file.svx3|file.svx3u|file.svxlod>");
    let ext = Path::new(&path)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase());

    let data = match ext.as_deref() {
        Some("ply") => parse_ply(Path::new(&path)),
        Some("svx3") => parse_svx3(Path::new(&path), render_mode, splat_filter, double_sided),
        Some("svx3u") => parse_svx3u(Path::new(&path), render_mode, splat_filter, double_sided),
        Some("svxlod") => parse_svxlod(Path::new(&path), render_mode, splat_filter, double_sided),
        _ => panic!("Unsupported file format. Use .ply or .svx3 or .svx3u or .svxlod"),
    };

    println!("Loaded {} instances, radius={:.3}", data.instances.len(), data.radius);

    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(data, use_normals, use_lighting, render_mode, double_sided);
    event_loop.run_app(&mut app).expect("run_app");
}
