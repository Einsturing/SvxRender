use flate2::{write::GzEncoder, Compression};
use std::io::Write;

use svxrender::parse_svx_str;

fn gzip_base64(bytes: &[u8]) -> String {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(bytes)
        .expect("gzip writer should accept bytes");
    let compressed = encoder.finish().expect("gzip writer should finish");
    base64::Engine::encode(&base64::engine::general_purpose::STANDARD, compressed)
}

fn encode_positions_delta_rle(positions: &[[u32; 3]]) -> Vec<u8> {
    let mut out = Vec::new();
    if positions.is_empty() {
        return out;
    }

    let mut prev = [0_i32; 3];
    for (idx, pos) in positions.iter().enumerate() {
        out.push(1_u8);

        let current = [pos[0] as i32, pos[1] as i32, pos[2] as i32];
        let delta = if idx == 0 {
            current
        } else {
            [
                current[0] - prev[0],
                current[1] - prev[1],
                current[2] - prev[2],
            ]
        };
        for axis in delta {
            out.extend_from_slice(&axis.to_le_bytes());
        }
        prev = current;
    }
    out
}

fn encode_materials_rle(materials: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if materials.is_empty() {
        return out;
    }

    let mut run_value = materials[0];
    let mut run_len = 1_u8;
    for &value in &materials[1..] {
        if value == run_value && run_len < u8::MAX {
            run_len += 1;
            continue;
        }
        out.push(run_value);
        out.push(run_len);
        run_value = value;
        run_len = 1;
    }

    out.push(run_value);
    out.push(run_len);
    out
}

#[test]
fn svx3_material_parses_vox_matl_core_fields() {
    let json = r#"{
  "format": "svx",
  "version": "3.0",
  "dimensions": { "width": 2, "height": 2, "depth": 2, "voxel_size": 0.01 },
  "materials": {
    "mat_0": {
      "albedo": [0.2, 0.4, 0.6],
      "specular": 0.35,
      "roughness": 0.7,
      "metallic": 0.05,
      "emissive": [0.1, 0.0, 0.0],
      "ior": 1.45
    }
  },
  "voxels": [{ "pos": [1, 1, 1], "mat": "mat_0" }]
}"#;

    let model = parse_svx_str(json).expect("svx3 parser should accept MATL core fields");
    let mat = model.materials.get("mat_0").expect("mat_0 should exist");
    assert_eq!(mat.albedo, Some([0.2, 0.4, 0.6]));
    assert_eq!(mat.specular, Some(0.35));
    assert_eq!(mat.roughness, Some(0.7));
    assert_eq!(mat.metallic, Some(0.05));
    assert_eq!(mat.emissive, Some([0.1, 0.0, 0.0]));
    assert_eq!(mat.ior, Some(1.45));
}

#[test]
fn svxlod_palette_and_material_index_color_parity_is_exact() {
    let positions = [[1_u32, 1, 1], [2, 1, 1], [3, 1, 1], [4, 1, 1]];
    let material_indices = [0_u8, 0, 1, 1];
    let lod_positions = gzip_base64(&encode_positions_delta_rle(&positions));
    let lod_materials = gzip_base64(&encode_materials_rle(&material_indices));

    let json = format!(
        r#"{{
  "format": "svxlod",
  "version": "1.0",
  "bounds": {{"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]}},
  "max_lod": 4,
  "n_materials": 2,
  "palette": {{
    "0": {{"a": [1.0, 0.0, 0.0], "s": 0.2, "r": 0.6, "m": 0.0, "e": [0.0, 0.0, 0.0], "i": 1.1}},
    "1": {{"a": [0.0, 1.0, 0.0], "s": 0.8, "r": 0.3, "m": 0.5, "e": [0.0, 0.1, 0.0], "i": 1.5}}
  }},
  "statistics": {{"total_voxels": 4, "n_levels": 1}},
  "levels": [
    {{
      "lod": 4,
      "voxel_size": 0.1,
      "dimensions": {{"width": 6, "height": 3, "depth": 3}},
      "n_voxels": 4,
      "positions": "{lod_positions}",
      "materials": "{lod_materials}"
    }}
  ]
}}"#
    );

    let model = parse_svx_str(&json).expect("svxlod parser should decode level");
    let mut exact_matches = 0usize;
    for voxel in &model.voxels {
        let mat_name = voxel.mat.as_deref().expect("voxel material should exist");
        let mat = model
            .materials
            .get(mat_name)
            .expect("voxel material must resolve in palette");
        if voxel.color == mat.albedo {
            exact_matches += 1;
        }
    }

    let ratio = exact_matches as f32 / model.voxels.len() as f32;
    assert!(
        ratio >= 0.999,
        "expected color/material parity near 100%, got {:.3}",
        ratio
    );
    assert_eq!(
        model.materials.get("mat_0").and_then(|m| m.specular),
        Some(0.2)
    );
    assert_eq!(model.materials.get("mat_1").and_then(|m| m.ior), Some(1.5));
}
