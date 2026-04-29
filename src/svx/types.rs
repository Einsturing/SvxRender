use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct SvxModel {
    pub format: String,
    pub version: String,
    pub dimensions: Dimensions,
    pub voxels: Vec<Voxel>,
    pub materials: HashMap<String, MaterialDef>,
    pub meta: Option<Meta>,
    pub statistics: Option<Statistics>,
}

#[derive(Debug, Clone)]
pub struct Dimensions {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub voxel_size: f32,
    pub min_bound: Option<[f32; 3]>,
    pub max_bound: Option<[f32; 3]>,
}

impl Dimensions {
    pub fn resolve_volume_bounds(&self) -> ([f32; 3], [f32; 3]) {
        let voxel_size = self.voxel_size.max(1e-4);
        let min_bound = self.min_bound.unwrap_or([0.0, 0.0, 0.0]);
        let default_max = [
            min_bound[0] + (self.width as f32 + 1.0) * voxel_size,
            min_bound[1] + (self.height as f32 + 1.0) * voxel_size,
            min_bound[2] + (self.depth as f32 + 1.0) * voxel_size,
        ];

        let mut max_bound = self.max_bound.unwrap_or(default_max);
        if max_bound[0] <= min_bound[0]
            || max_bound[1] <= min_bound[1]
            || max_bound[2] <= min_bound[2]
        {
            max_bound = default_max;
        }

        (min_bound, max_bound)
    }

    pub(crate) fn inclusive_grid_size(&self) -> Result<[usize; 3], SvxError> {
        Ok([
            inclusive_axis_len(self.width)?,
            inclusive_axis_len(self.height)?,
            inclusive_axis_len(self.depth)?,
        ])
    }
}

#[derive(Debug, Clone)]
pub struct Voxel {
    pub pos: [u32; 3],
    pub mat: Option<String>,
    pub color: Option<[f32; 3]>,
    pub sdf: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct MaterialDef {
    pub albedo: Option<[f32; 3]>,
    pub specular: Option<f32>,
    pub roughness: Option<f32>,
    pub metallic: Option<f32>,
    pub emissive: Option<[f32; 3]>,
    pub ior: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct Meta {
    pub name: Option<String>,
    pub source: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Statistics {
    pub total_voxels: Option<u32>,
    pub visible_voxels: Option<u32>,
    pub material_count: Option<u32>,
    pub center: Option<[f32; 3]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SvxError {
    UnsupportedExtension,
    IoError,
    InvalidJson,
    MissingRequiredField(&'static str),
    InvalidFieldType(&'static str),
    OutOfBoundsVoxel,
    VolumeAllocationOverflow,
    UnsupportedVersion,
    NotImplemented,
}

fn inclusive_axis_len(dimension: u32) -> Result<usize, SvxError> {
    let dim = usize::try_from(dimension).map_err(|_| SvxError::VolumeAllocationOverflow)?;
    dim.checked_add(1).ok_or(SvxError::VolumeAllocationOverflow)
}
