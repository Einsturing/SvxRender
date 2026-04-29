use std::path::PathBuf;

use flate2::{write::GzEncoder, Compression};
use std::io::Write;
use svxrender::{load_svx_from_path, parse_svx_str, Dimensions, SvxError};

fn minimal_valid_svx_json() -> &'static str {
    r#"{
  "format": "svx",
  "version": "3.0",
  "dimensions": {
    "width": 4,
    "height": 5,
    "depth": 6,
    "voxel_size": 1.0
  },
  "materials": {
    "mat_0": {
      "albedo": [0.5, 0.2, 0.1],
      "roughness": 0.5,
      "metallic": 0.0
    }
  },
  "voxels": [
    { "pos": [1, 2, 3], "mat": "mat_0", "color": [0.5, 0.2, 0.1] },
    { "pos": [2, 2, 3], "mat": "mat_0", "color": [0.5, 0.2, 0.1] }
  ]
}"#
}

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

fn encode_colors_f32(colors: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(colors.len() * 12);
    for color in colors {
        out.extend_from_slice(&color[0].to_le_bytes());
        out.extend_from_slice(&color[1].to_le_bytes());
        out.extend_from_slice(&color[2].to_le_bytes());
    }
    out
}

fn encode_scalars_f32(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

#[test]
fn svx_parser_parses_header_dimensions_and_voxels() {
    let model =
        parse_svx_str(minimal_valid_svx_json()).expect("svx_parser should parse minimal JSON");

    assert_eq!(model.format, "svx");
    assert_eq!(model.version, "3.0");
    assert_eq!(model.dimensions.width, 4);
    assert_eq!(model.dimensions.height, 5);
    assert_eq!(model.dimensions.depth, 6);
    assert_eq!(model.voxels.len(), 2);
    assert_eq!(model.voxels[0].pos, [1, 2, 3]);
    assert_eq!(model.voxels[0].mat.as_deref(), Some("mat_0"));
    assert_eq!(model.voxels[0].color, Some([0.5, 0.2, 0.1]));
    assert_eq!(model.voxels[0].sdf, None);
}

#[test]
fn svx_parser_parses_optional_voxel_sdf() {
    let json = r#"{
  "format": "svx",
  "version": "3.0",
  "dimensions": { "width": 2, "height": 2, "depth": 2 },
  "voxels": [ { "pos": [1, 1, 1], "sdf": -0.25 } ]
}"#;
    let model = parse_svx_str(json).expect("svx_parser should parse optional voxel sdf");
    assert_eq!(model.voxels.len(), 1);
    assert_eq!(model.voxels[0].sdf, Some(-0.25));
}

#[test]
fn svx_parser_rejects_out_of_bounds_voxel() {
    let json = r#"{
  "format": "svx",
  "version": "3.0",
  "dimensions": { "width": 2, "height": 2, "depth": 2 },
  "voxels": [ { "pos": [9, 0, 0] } ]
}"#;
    let err = parse_svx_str(json).expect_err("svx_parser should reject out-of-bounds voxel");
    assert_eq!(err, SvxError::OutOfBoundsVoxel);
}

#[test]
fn svx_parser_accepts_inclusive_dimension_coordinates() {
    let json = r#"{
  "format": "svx",
  "version": "3.0",
  "dimensions": { "width": 2, "height": 2, "depth": 2 },
  "voxels": [ { "pos": [2, 0, 0] } ]
}"#;
    let model = parse_svx_str(json).expect("coordinate equal to dimension should be accepted");
    assert_eq!(model.voxels.len(), 1);
}

#[test]
fn svx_parser_rejects_dimension_plus_one_coordinates() {
    let json = r#"{
  "format": "svx",
  "version": "3.0",
  "dimensions": { "width": 2, "height": 2, "depth": 2 },
  "voxels": [ { "pos": [3, 2, 2] } ]
}"#;
    let err = parse_svx_str(json).expect_err("coordinate equal to dimension + 1 must be rejected");
    assert_eq!(err, SvxError::OutOfBoundsVoxel);
}

#[test]
fn dimensions_default_bounds_use_inclusive_voxel_extent() {
    let dims = Dimensions {
        width: 4,
        height: 5,
        depth: 6,
        voxel_size: 0.5,
        min_bound: Some([1.0, 2.0, 3.0]),
        max_bound: None,
    };

    let (min_bound, max_bound) = dims.resolve_volume_bounds();
    assert_eq!(min_bound, [1.0, 2.0, 3.0]);
    assert_eq!(max_bound, [3.5, 5.0, 6.5]);
}

#[test]
fn dimensions_invalid_max_bound_falls_back_to_inclusive_default() {
    let dims = Dimensions {
        width: 2,
        height: 2,
        depth: 2,
        voxel_size: 1.0,
        min_bound: Some([10.0, 20.0, 30.0]),
        max_bound: Some([9.0, 21.0, 31.0]),
    };

    let (_, max_bound) = dims.resolve_volume_bounds();
    assert_eq!(max_bound, [13.0, 23.0, 33.0]);
}

#[test]
fn svx_parser_accepts_svx_and_svx3_extensions() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("tmp-tests");
    std::fs::create_dir_all(&base).expect("create tmp dir");

    let svx_path = base.join("mini.svx");
    let svx3_path = base.join("mini.svx3");

    std::fs::write(&svx_path, minimal_valid_svx_json()).expect("write svx file");
    std::fs::write(&svx3_path, minimal_valid_svx_json()).expect("write svx3 file");

    let model_a = load_svx_from_path(&svx_path).expect("svx extension should be accepted");
    let model_b = load_svx_from_path(&svx3_path).expect("svx3 extension should be accepted");

    assert_eq!(model_a.voxels.len(), 2);
    assert_eq!(model_b.voxels.len(), 2);
}

#[test]
fn svx_parser_parses_svxlod_and_extracts_highest_lod() {
    let positions = [[1_u32, 1, 1], [2, 1, 1], [3, 1, 1]];
    let material_indices = [0_u8, 0, 0];

    let lod7_positions = gzip_base64(&encode_positions_delta_rle(&positions));
    let lod7_materials = gzip_base64(&encode_materials_rle(&material_indices));
    let lod6_positions = gzip_base64(&encode_positions_delta_rle(&[[0_u32, 0, 0]]));
    let lod6_materials = gzip_base64(&encode_materials_rle(&[0_u8]));

    let json = format!(
        r#"{{
  "format": "svxlod",
  "version": "1.0",
  "meta": {{"name": "tiny_lod", "source": "unit_test"}},
  "bounds": {{"min": [0.0, 0.0, 0.0], "max": [0.4, 0.4, 0.4]}},
  "max_lod": 7,
  "n_materials": 1,
  "palette": {{
    "0": {{"a": [0.2, 0.4, 0.6], "r": 0.3, "m": 0.1}}
  }},
  "statistics": {{"total_voxels": 3, "n_levels": 2}},
  "levels": [
    {{
      "lod": 6,
      "voxel_size": 0.2,
      "dimensions": {{"width": 1, "height": 1, "depth": 1}},
      "n_voxels": 1,
      "positions": "{lod6_positions}",
      "materials": "{lod6_materials}"
    }},
    {{
      "lod": 7,
      "voxel_size": 0.1,
      "dimensions": {{"width": 4, "height": 4, "depth": 4}},
      "n_voxels": 3,
      "positions": "{lod7_positions}",
      "materials": "{lod7_materials}"
    }}
  ]
}}"#
    );

    let model = parse_svx_str(&json).expect("svxlod should parse into SvxModel");
    assert_eq!(model.format, "svx");
    assert_eq!(model.version, "3.0");
    assert_eq!(model.dimensions.width, 4);
    assert_eq!(model.dimensions.height, 4);
    assert_eq!(model.dimensions.depth, 4);
    assert_eq!(model.dimensions.voxel_size, 0.1);
    assert_eq!(model.voxels.len(), 3);
    assert_eq!(model.voxels[0].pos, [1, 1, 1]);
    assert_eq!(model.voxels[2].pos, [3, 1, 1]);
    assert_eq!(model.voxels[0].mat.as_deref(), Some("mat_0"));
    assert_eq!(
        model
            .materials
            .get("mat_0")
            .expect("mat_0 should exist")
            .albedo,
        Some([0.2, 0.4, 0.6])
    );
    assert_eq!(model.dimensions.min_bound, Some([0.0, 0.0, 0.0]));
    assert_eq!(model.dimensions.max_bound, Some([0.4, 0.4, 0.4]));
}

#[test]
fn svx_parser_svxlod_prefers_per_voxel_colors_over_palette() {
    let positions = [[1_u32, 1, 1], [2, 1, 1], [3, 1, 1]];
    let material_indices = [0_u8, 0, 0];
    let colors = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    let lod_positions = gzip_base64(&encode_positions_delta_rle(&positions));
    let lod_materials = gzip_base64(&encode_materials_rle(&material_indices));
    let lod_colors = gzip_base64(&encode_colors_f32(&colors));

    let json = format!(
        r#"{{
  "format": "svxlod",
  "version": "1.0",
  "bounds": {{"min": [0.0, 0.0, 0.0], "max": [0.4, 0.4, 0.4]}},
  "max_lod": 7,
  "n_materials": 1,
  "palette": {{
    "0": {{"a": [0.3, 0.3, 0.3], "r": 0.3, "m": 0.1}}
  }},
  "statistics": {{"total_voxels": 3, "n_levels": 1}},
  "levels": [
    {{
      "lod": 7,
      "voxel_size": 0.1,
      "dimensions": {{"width": 4, "height": 4, "depth": 4}},
      "n_voxels": 3,
      "positions": "{lod_positions}",
      "materials": "{lod_materials}",
      "colors": "{lod_colors}"
    }}
  ]
}}"#
    );

    let model = parse_svx_str(&json).expect("svxlod should parse with colors");
    assert_eq!(model.voxels.len(), 3);
    assert_eq!(model.voxels[0].color, Some([1.0, 0.0, 0.0]));
    assert_eq!(model.voxels[1].color, Some([0.0, 1.0, 0.0]));
    assert_eq!(model.voxels[2].color, Some([0.0, 0.0, 1.0]));
}

#[test]
fn svx_parser_svxlod_parses_per_voxel_sdf() {
    let positions = [[1_u32, 1, 1], [2, 1, 1], [3, 1, 1]];
    let material_indices = [0_u8, 0, 0];
    let sdf = [-0.35_f32, -0.25, -0.10];

    let lod_positions = gzip_base64(&encode_positions_delta_rle(&positions));
    let lod_materials = gzip_base64(&encode_materials_rle(&material_indices));
    let lod_sdf = gzip_base64(&encode_scalars_f32(&sdf));

    let json = format!(
        r#"{{
  "format": "svxlod",
  "version": "1.0",
  "bounds": {{"min": [0.0, 0.0, 0.0], "max": [0.4, 0.4, 0.4]}},
  "max_lod": 7,
  "n_materials": 1,
  "palette": {{
    "0": {{"a": [0.3, 0.3, 0.3], "r": 0.3, "m": 0.1}}
  }},
  "statistics": {{"total_voxels": 3, "n_levels": 1}},
  "levels": [
    {{
      "lod": 7,
      "voxel_size": 0.1,
      "dimensions": {{"width": 4, "height": 4, "depth": 4}},
      "n_voxels": 3,
      "positions": "{lod_positions}",
      "materials": "{lod_materials}",
      "sdf": "{lod_sdf}"
    }}
  ]
}}"#
    );

    let model = parse_svx_str(&json).expect("svxlod should parse with per-voxel sdf");
    assert_eq!(model.voxels.len(), 3);
    assert_eq!(model.voxels[0].sdf, Some(-0.35));
    assert_eq!(model.voxels[1].sdf, Some(-0.25));
    assert_eq!(model.voxels[2].sdf, Some(-0.10));
}

#[test]
fn svx_parser_accepts_svxlod_extension() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("tmp-tests");
    std::fs::create_dir_all(&base).expect("create tmp dir");

    let svxlod_path = base.join("mini.svxlod");
    let json = r#"{
  "format": "svxlod",
  "version": "1.0",
  "bounds": { "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0] },
  "max_lod": 0,
  "n_materials": 1,
  "palette": { "0": { "a": [0.5, 0.5, 0.5], "r": 0.5, "m": 0.0 } },
  "statistics": { "total_voxels": 1, "n_levels": 1 },
  "levels": [
    {
      "lod": 0,
      "voxel_size": 1.0,
      "dimensions": { "width": 1, "height": 1, "depth": 1 },
      "n_voxels": 1,
      "positions": "H4sIAAAAAAAA/2NkQAKMjEgcAE+Nwg4aAAAA",
      "materials": "H4sIAAAAAAAA/2NgAgDTc9evAgAAAA=="
    }
  ]
}"#;
    std::fs::write(&svxlod_path, json).expect("write svxlod file");

    let model = load_svx_from_path(&svxlod_path).expect("svxlod extension should be accepted");
    assert_eq!(model.voxels.len(), 1);
}

#[test]
fn basketball_sample_parses_dimensions_and_voxel_count() {
    let basketball_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("assets")
        .join("models")
        .join("basketball.svx3");
    if !basketball_path.exists() {
        eprintln!(
            "skip basketball.svx3 integration check: missing file {}",
            basketball_path.display()
        );
        return;
    }
    let raw_json = std::fs::read_to_string(&basketball_path)
        .expect("basketball.svx3 should be readable as JSON text");
    let raw_value: serde_json::Value =
        serde_json::from_str(&raw_json).expect("basketball.svx3 should be valid JSON");

    let model =
        load_svx_from_path(&basketball_path).expect("basketball.svx3 should parse successfully");

    assert_eq!(model.format.to_ascii_lowercase(), "svx");
    assert_eq!(model.version, "3.0");
    assert_eq!(
        model.dimensions.width,
        raw_value["dimensions"]["width"].as_u64().unwrap() as u32
    );
    assert_eq!(
        model.dimensions.height,
        raw_value["dimensions"]["height"].as_u64().unwrap() as u32
    );
    assert_eq!(
        model.dimensions.depth,
        raw_value["dimensions"]["depth"].as_u64().unwrap() as u32
    );
    assert_eq!(
        model.voxels.len(),
        raw_value["voxels"].as_array().unwrap().len()
    );
    assert_eq!(
        model.materials.len(),
        raw_value["materials"]
            .as_object()
            .map(|m| m.len())
            .unwrap_or(0)
    );
    assert!(!model.voxels.is_empty());
}

#[test]
fn basketball_svxlod_sample_parses_dimensions_and_voxel_count() {
    let basketball_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("assets")
        .join("models")
        .join("basketball.svxlod");
    let raw_json = std::fs::read_to_string(&basketball_path)
        .expect("basketball.svxlod should be readable as JSON text");
    let raw_value: serde_json::Value =
        serde_json::from_str(&raw_json).expect("basketball.svxlod should be valid JSON");

    let model =
        load_svx_from_path(&basketball_path).expect("basketball.svxlod should parse successfully");

    let levels = raw_value["levels"]
        .as_array()
        .expect("levels must be an array");
    let top_level = levels
        .iter()
        .max_by_key(|level| level["lod"].as_u64().unwrap_or(0))
        .expect("at least one level should exist");

    assert_eq!(model.format, "svx");
    assert_eq!(model.version, "3.0");
    assert_eq!(
        model.dimensions.width,
        top_level["dimensions"]["width"].as_u64().unwrap() as u32
    );
    assert_eq!(
        model.dimensions.height,
        top_level["dimensions"]["height"].as_u64().unwrap() as u32
    );
    assert_eq!(
        model.dimensions.depth,
        top_level["dimensions"]["depth"].as_u64().unwrap() as u32
    );
    assert_eq!(
        model.voxels.len(),
        top_level["n_voxels"].as_u64().unwrap() as usize
    );
    assert!(!model.materials.is_empty());
}

#[test]
fn axis_reference_svxlod_exposes_per_voxel_colors() {
    let axis_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("assets")
        .join("models")
        .join("axis_reference.svxlod");

    let model =
        load_svx_from_path(&axis_path).expect("axis_reference.svxlod should parse successfully");

    let mut has_red = false;
    let mut has_green = false;
    let mut has_blue = false;

    for voxel in &model.voxels {
        if let Some(color) = voxel.color {
            if color[0] > 0.9 && color[1] < 0.1 && color[2] < 0.1 {
                has_red = true;
            }
            if color[1] > 0.9 && color[0] < 0.1 && color[2] < 0.1 {
                has_green = true;
            }
            if color[2] > 0.9 && color[0] < 0.1 && color[1] < 0.1 {
                has_blue = true;
            }
        }

        if has_red && has_green && has_blue {
            break;
        }
    }

    assert!(has_red, "expected red voxels from per-voxel color channel");
    assert!(
        has_green,
        "expected green voxels from per-voxel color channel"
    );
    assert!(
        has_blue,
        "expected blue voxels from per-voxel color channel"
    );
}
