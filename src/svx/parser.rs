use std::{collections::HashMap, io::Read, path::Path};

use base64::Engine;
use flate2::read::GzDecoder;
use serde::Deserialize;
use serde_json::Value;

use super::types::{Dimensions, MaterialDef, Meta, Statistics, SvxError, SvxModel, Voxel};

#[derive(Debug, Deserialize)]
struct RawSvx {
    format: Option<String>,
    version: Option<String>,
    meta: Option<RawMeta>,
    dimensions: Option<RawDimensions>,
    statistics: Option<RawStatistics>,
    #[serde(default)]
    materials: HashMap<String, RawMaterialDef>,
    voxels: Option<Vec<RawVoxel>>,
}

#[derive(Debug, Deserialize)]
struct RawMeta {
    name: Option<String>,
    source: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawDimensions {
    width: Option<u32>,
    height: Option<u32>,
    depth: Option<u32>,
    voxel_size: Option<f32>,
    min_bound: Option<[f32; 3]>,
    max_bound: Option<[f32; 3]>,
}

#[derive(Debug, Deserialize)]
struct RawStatistics {
    total_voxels: Option<u32>,
    visible_voxels: Option<u32>,
    material_count: Option<u32>,
    center: Option<[f32; 3]>,
}

#[derive(Debug, Deserialize)]
struct RawMaterialDef {
    #[serde(alias = "a")]
    albedo: Option<[f32; 3]>,
    #[serde(alias = "spec", alias = "s")]
    specular: Option<f32>,
    #[serde(alias = "r")]
    roughness: Option<f32>,
    #[serde(alias = "m")]
    metallic: Option<f32>,
    #[serde(alias = "e")]
    emissive: Option<[f32; 3]>,
    #[serde(alias = "i")]
    ior: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawVoxel {
    pos: Option<[u32; 3]>,
    mat: Option<String>,
    color: Option<[f32; 3]>,
    sdf: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawSvxLod {
    format: Option<String>,
    version: Option<String>,
    meta: Option<RawMeta>,
    bounds: Option<RawBounds>,
    statistics: Option<RawLodStatistics>,
    #[serde(default)]
    palette: HashMap<String, RawPaletteMaterial>,
    levels: Option<Vec<RawLodLevel>>,
}

#[derive(Debug, Deserialize)]
struct RawBounds {
    min: Option<[f32; 3]>,
    max: Option<[f32; 3]>,
}

#[derive(Debug, Deserialize)]
struct RawLodStatistics {
    total_voxels: Option<u32>,
    n_levels: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct RawPaletteMaterial {
    #[serde(rename = "a")]
    albedo: Option<[f32; 3]>,
    #[serde(rename = "s")]
    specular: Option<f32>,
    #[serde(rename = "r")]
    roughness: Option<f32>,
    #[serde(rename = "m")]
    metallic: Option<f32>,
    #[serde(rename = "e")]
    emissive: Option<[f32; 3]>,
    #[serde(rename = "i")]
    ior: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawLodLevel {
    lod: Option<u32>,
    voxel_size: Option<f32>,
    dimensions: Option<RawLevelDimensions>,
    n_voxels: Option<u32>,
    positions: Option<String>,
    materials: Option<String>,
    colors: Option<String>,
    sdf: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawLevelDimensions {
    width: Option<u32>,
    height: Option<u32>,
    depth: Option<u32>,
}

fn require_u32(v: Option<u32>, field: &'static str) -> Result<u32, SvxError> {
    v.ok_or(SvxError::MissingRequiredField(field))
}

pub fn parse_svx_str(input: &str) -> Result<SvxModel, SvxError> {
    let raw_json: Value = serde_json::from_str(input).map_err(|_| SvxError::InvalidJson)?;
    let format = raw_json
        .get("format")
        .and_then(Value::as_str)
        .ok_or(SvxError::MissingRequiredField("format"))?;

    if format.eq_ignore_ascii_case("svx") {
        let raw: RawSvx = serde_json::from_value(raw_json).map_err(|_| SvxError::InvalidJson)?;
        return parse_raw_svx(raw);
    }

    if format.eq_ignore_ascii_case("svxlod") {
        let raw: RawSvxLod = serde_json::from_value(raw_json).map_err(|_| SvxError::InvalidJson)?;
        return parse_raw_svxlod(raw);
    }

    Err(SvxError::InvalidFieldType("format"))
}

fn parse_raw_svx(raw: RawSvx) -> Result<SvxModel, SvxError> {
    let format = raw.format.ok_or(SvxError::MissingRequiredField("format"))?;
    if !format.eq_ignore_ascii_case("svx") {
        return Err(SvxError::InvalidFieldType("format"));
    }

    let version = raw
        .version
        .ok_or(SvxError::MissingRequiredField("version"))?;
    if version != "3.0" {
        return Err(SvxError::UnsupportedVersion);
    }

    let raw_dims = raw
        .dimensions
        .ok_or(SvxError::MissingRequiredField("dimensions"))?;
    let width = require_u32(raw_dims.width, "dimensions.width")?;
    let height = require_u32(raw_dims.height, "dimensions.height")?;
    let depth = require_u32(raw_dims.depth, "dimensions.depth")?;
    if width == 0 || height == 0 || depth == 0 {
        return Err(SvxError::InvalidFieldType("dimensions"));
    }

    let dimensions = Dimensions {
        width,
        height,
        depth,
        voxel_size: raw_dims.voxel_size.unwrap_or(1.0),
        min_bound: raw_dims.min_bound,
        max_bound: raw_dims.max_bound,
    };

    let raw_voxels = raw.voxels.ok_or(SvxError::MissingRequiredField("voxels"))?;
    let mut voxels = Vec::with_capacity(raw_voxels.len());
    for raw_voxel in raw_voxels {
        let pos = raw_voxel
            .pos
            .ok_or(SvxError::MissingRequiredField("voxels.pos"))?;
        // Some SVX/SVX3 exporters encode dimensions as max index (inclusive),
        // so coordinates equal to the dimension value are treated as valid.
        if pos[0] > dimensions.width || pos[1] > dimensions.height || pos[2] > dimensions.depth {
            return Err(SvxError::OutOfBoundsVoxel);
        }

        voxels.push(Voxel {
            pos,
            mat: raw_voxel.mat,
            color: raw_voxel.color,
            sdf: raw_voxel.sdf,
        });
    }

    let materials = raw
        .materials
        .into_iter()
        .map(|(name, raw_mat)| {
            (
                name,
                MaterialDef {
                    albedo: raw_mat.albedo,
                    specular: raw_mat.specular,
                    roughness: raw_mat.roughness,
                    metallic: raw_mat.metallic,
                    emissive: raw_mat.emissive,
                    ior: raw_mat.ior,
                },
            )
        })
        .collect();

    let meta = raw.meta.map(|m| Meta {
        name: m.name,
        source: m.source,
    });

    let statistics = raw.statistics.map(|s| Statistics {
        total_voxels: s.total_voxels,
        visible_voxels: s.visible_voxels,
        material_count: s.material_count,
        center: s.center,
    });

    Ok(SvxModel {
        format: format.to_ascii_lowercase(),
        version,
        dimensions,
        voxels,
        materials,
        meta,
        statistics,
    })
}

fn parse_raw_svxlod(raw: RawSvxLod) -> Result<SvxModel, SvxError> {
    let format = raw.format.ok_or(SvxError::MissingRequiredField("format"))?;
    if !format.eq_ignore_ascii_case("svxlod") {
        return Err(SvxError::InvalidFieldType("format"));
    }

    let version = raw
        .version
        .ok_or(SvxError::MissingRequiredField("version"))?;
    if version != "1.0" {
        return Err(SvxError::UnsupportedVersion);
    }

    let bounds = raw.bounds.ok_or(SvxError::MissingRequiredField("bounds"))?;
    let min_bound = bounds
        .min
        .ok_or(SvxError::MissingRequiredField("bounds.min"))?;
    let max_bound = bounds
        .max
        .ok_or(SvxError::MissingRequiredField("bounds.max"))?;

    let levels = raw.levels.ok_or(SvxError::MissingRequiredField("levels"))?;
    let top_level = levels
        .into_iter()
        .max_by_key(|level| level.lod.unwrap_or(0))
        .ok_or(SvxError::InvalidFieldType("levels"))?;

    let level_dims = top_level
        .dimensions
        .ok_or(SvxError::MissingRequiredField("levels.dimensions"))?;
    let width = require_u32(level_dims.width, "levels.dimensions.width")?;
    let height = require_u32(level_dims.height, "levels.dimensions.height")?;
    let depth = require_u32(level_dims.depth, "levels.dimensions.depth")?;
    if width == 0 || height == 0 || depth == 0 {
        return Err(SvxError::InvalidFieldType("levels.dimensions"));
    }

    let voxel_size = top_level.voxel_size.unwrap_or(1.0);
    let n_voxels_u32 = require_u32(top_level.n_voxels, "levels.n_voxels")?;
    let n_voxels = usize::try_from(n_voxels_u32).map_err(|_| SvxError::VolumeAllocationOverflow)?;

    let encoded_positions = top_level
        .positions
        .ok_or(SvxError::MissingRequiredField("levels.positions"))?;
    let encoded_materials = top_level
        .materials
        .ok_or(SvxError::MissingRequiredField("levels.materials"))?;

    let decoded_positions = decode_gzip_base64(&encoded_positions, "levels.positions")?;
    let decoded_materials = decode_gzip_base64(&encoded_materials, "levels.materials")?;
    let decoded_colors = top_level
        .colors
        .as_deref()
        .map(|colors| decode_gzip_base64(colors, "levels.colors"))
        .transpose()?;
    let decoded_sdf = top_level
        .sdf
        .as_deref()
        .map(|sdf| decode_gzip_base64(sdf, "levels.sdf"))
        .transpose()?;

    let positions =
        decode_positions_delta_rle(&decoded_positions, n_voxels, [width, height, depth])?;
    let material_indices = decode_materials_rle(&decoded_materials, n_voxels)?;
    let per_voxel_colors = decoded_colors
        .as_deref()
        .map(decode_color_triplets)
        .transpose()?;
    let per_voxel_sdf = decoded_sdf
        .as_deref()
        .map(|bytes| decode_f32_scalars(bytes, "levels.sdf"))
        .transpose()?;
    if per_voxel_sdf
        .as_ref()
        .is_some_and(|values| values.len() < n_voxels)
    {
        return Err(SvxError::InvalidFieldType("levels.sdf"));
    }

    let mut materials = HashMap::new();
    for (index_str, palette_material) in raw.palette {
        let mat_name = palette_index_to_name(&index_str);
        materials.insert(
            mat_name,
            MaterialDef {
                albedo: palette_material.albedo,
                specular: palette_material.specular,
                roughness: palette_material.roughness,
                metallic: palette_material.metallic,
                emissive: palette_material.emissive,
                ior: palette_material.ior,
            },
        );
    }

    let mut voxels = Vec::with_capacity(n_voxels);
    for (i, (pos, material_index)) in positions
        .into_iter()
        .zip(material_indices.into_iter())
        .enumerate()
    {
        let mat_name = format!("mat_{material_index}");
        let color = per_voxel_colors
            .as_ref()
            .and_then(|colors| colors.get(i).copied())
            .or_else(|| materials.get(&mat_name).and_then(|m| m.albedo));
        if !materials.contains_key(&mat_name) {
            materials.insert(
                mat_name.clone(),
                MaterialDef {
                    albedo: None,
                    specular: None,
                    roughness: None,
                    metallic: None,
                    emissive: None,
                    ior: None,
                },
            );
        }

        voxels.push(Voxel {
            pos,
            mat: Some(mat_name),
            color,
            sdf: per_voxel_sdf.as_ref().and_then(|sdf| sdf.get(i).copied()),
        });
    }

    let dimensions = Dimensions {
        width,
        height,
        depth,
        voxel_size,
        min_bound: Some(min_bound),
        max_bound: Some(max_bound),
    };

    let meta = raw.meta.map(|m| Meta {
        name: m.name,
        source: m.source,
    });

    let statistics = raw.statistics.map(|s| Statistics {
        total_voxels: s.total_voxels.or(Some(n_voxels_u32)),
        visible_voxels: None,
        material_count: u32::try_from(materials.len()).ok(),
        center: None,
    });

    Ok(SvxModel {
        format: "svx".to_string(),
        version: "3.0".to_string(),
        dimensions,
        voxels,
        materials,
        meta,
        statistics,
    })
}

fn palette_index_to_name(index: &str) -> String {
    match index.parse::<u32>() {
        Ok(parsed) => format!("mat_{parsed}"),
        Err(_) => format!("mat_{index}"),
    }
}

fn decode_gzip_base64(input: &str, field: &'static str) -> Result<Vec<u8>, SvxError> {
    let compressed = base64::engine::general_purpose::STANDARD
        .decode(input)
        .map_err(|_| SvxError::InvalidFieldType(field))?;
    let mut decoder = GzDecoder::new(compressed.as_slice());
    let mut bytes = Vec::new();
    decoder
        .read_to_end(&mut bytes)
        .map_err(|_| SvxError::InvalidFieldType(field))?;
    Ok(bytes)
}

fn decode_positions_delta_rle(
    bytes: &[u8],
    expected_voxels: usize,
    dimensions: [u32; 3],
) -> Result<Vec<[u32; 3]>, SvxError> {
    const RECORD_SIZE: usize = 13;
    if bytes.len() % RECORD_SIZE != 0 {
        return Err(SvxError::InvalidFieldType("levels.positions"));
    }

    let mut out = Vec::with_capacity(expected_voxels);
    let mut cursor = 0;
    let mut prev: Option<[i64; 3]> = None;

    while cursor < bytes.len() {
        let count = bytes[cursor] as usize;
        cursor += 1;
        if count == 0 {
            return Err(SvxError::InvalidFieldType("levels.positions"));
        }

        let dx = i32::from_le_bytes(
            bytes[cursor..cursor + 4]
                .try_into()
                .map_err(|_| SvxError::InvalidFieldType("levels.positions"))?,
        );
        cursor += 4;
        let dy = i32::from_le_bytes(
            bytes[cursor..cursor + 4]
                .try_into()
                .map_err(|_| SvxError::InvalidFieldType("levels.positions"))?,
        );
        cursor += 4;
        let dz = i32::from_le_bytes(
            bytes[cursor..cursor + 4]
                .try_into()
                .map_err(|_| SvxError::InvalidFieldType("levels.positions"))?,
        );
        cursor += 4;

        let delta = [i64::from(dx), i64::from(dy), i64::from(dz)];

        if prev.is_none() {
            let absolute = delta;
            for _ in 0..count {
                out.push(to_voxel_coord(absolute, dimensions)?);
            }
            prev = Some(absolute);
        } else {
            for _ in 0..count {
                let previous = prev.ok_or(SvxError::InvalidFieldType("levels.positions"))?;
                let next = [
                    previous[0] + delta[0],
                    previous[1] + delta[1],
                    previous[2] + delta[2],
                ];
                out.push(to_voxel_coord(next, dimensions)?);
                prev = Some(next);
            }
        }
    }

    if out.len() < expected_voxels {
        return Err(SvxError::InvalidFieldType("levels.positions"));
    }
    out.truncate(expected_voxels);
    Ok(out)
}

fn to_voxel_coord(coord: [i64; 3], dimensions: [u32; 3]) -> Result<[u32; 3], SvxError> {
    let mut out = [0_u32; 3];
    for axis in 0..3 {
        if coord[axis] < 0 {
            return Err(SvxError::OutOfBoundsVoxel);
        }
        let value = u32::try_from(coord[axis]).map_err(|_| SvxError::OutOfBoundsVoxel)?;
        if value > dimensions[axis] {
            return Err(SvxError::OutOfBoundsVoxel);
        }
        out[axis] = value;
    }
    Ok(out)
}

fn decode_materials_rle(bytes: &[u8], expected_voxels: usize) -> Result<Vec<u8>, SvxError> {
    if bytes.len() % 2 != 0 {
        return Err(SvxError::InvalidFieldType("levels.materials"));
    }

    let mut out = Vec::with_capacity(expected_voxels);
    let mut cursor = 0;
    while cursor < bytes.len() {
        let material_index = bytes[cursor];
        let count = bytes[cursor + 1] as usize;
        cursor += 2;

        if count == 0 {
            return Err(SvxError::InvalidFieldType("levels.materials"));
        }

        for _ in 0..count {
            out.push(material_index);
        }
    }

    if out.len() < expected_voxels {
        return Err(SvxError::InvalidFieldType("levels.materials"));
    }
    out.truncate(expected_voxels);
    Ok(out)
}

fn decode_color_triplets(bytes: &[u8]) -> Result<Vec<[f32; 3]>, SvxError> {
    if bytes.len() % 12 != 0 {
        return Err(SvxError::InvalidFieldType("levels.colors"));
    }

    let mut colors = Vec::with_capacity(bytes.len() / 12);
    for chunk in bytes.chunks_exact(12) {
        colors.push([
            f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
        ]);
    }
    Ok(colors)
}

fn decode_f32_scalars(bytes: &[u8], field: &'static str) -> Result<Vec<f32>, SvxError> {
    if bytes.len() % 4 != 0 {
        return Err(SvxError::InvalidFieldType(field));
    }

    let mut values = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        values.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(values)
}

pub fn load_svx_from_path(path: &Path) -> Result<SvxModel, SvxError> {
    match path.extension().and_then(|x| x.to_str()) {
        Some(ext)
            if ext.eq_ignore_ascii_case("svx")
                || ext.eq_ignore_ascii_case("svx3")
                || ext.eq_ignore_ascii_case("svxlod") =>
        {
            let content = std::fs::read_to_string(path).map_err(|_| SvxError::IoError)?;
            parse_svx_str(&content)
        }
        _ => Err(SvxError::UnsupportedExtension),
    }
}
