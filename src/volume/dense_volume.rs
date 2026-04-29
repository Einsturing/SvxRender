use crate::svx::{MaterialDef, SvxError, SvxModel, Voxel};

#[derive(Debug, Clone)]
pub struct DenseVoxelVolume {
    pub size: [u32; 3],
    pub min_bound: [f32; 3],
    pub max_bound: [f32; 3],
    pub occupancy: Vec<u8>,
    pub colors: Vec<u8>,
    pub sdf: Vec<f32>,
    pub has_sdf: bool,
    pub voxel_world_size: f32,
}

#[derive(Debug, Clone)]
pub struct MacroOccupancyGrid {
    pub brick_size: [u32; 3],
    pub size: [u32; 3],
    pub occupancy: Vec<u8>,
    pub occupied_brick_count: usize,
}

impl DenseVoxelVolume {
    pub fn from_model(model: &SvxModel) -> Result<Self, SvxError> {
        let sx = model
            .dimensions
            .width
            .checked_add(1)
            .ok_or(SvxError::VolumeAllocationOverflow)?;
        let sy = model
            .dimensions
            .height
            .checked_add(1)
            .ok_or(SvxError::VolumeAllocationOverflow)?;
        let sz = model
            .dimensions
            .depth
            .checked_add(1)
            .ok_or(SvxError::VolumeAllocationOverflow)?;
        let size = [sx, sy, sz];

        let total_u64 = u64::from(sx) * u64::from(sy) * u64::from(sz);
        let total = usize::try_from(total_u64).map_err(|_| SvxError::VolumeAllocationOverflow)?;
        let colors_len = total
            .checked_mul(4)
            .ok_or(SvxError::VolumeAllocationOverflow)?;

        let mut occupancy = vec![0_u8; total];
        let mut colors = vec![0_u8; colors_len];
        let mut sdf = vec![1.0e6_f32; total];
        let mut sdf_count = 0usize;
        for voxel in &model.voxels {
            if voxel.pos[0] >= sx || voxel.pos[1] >= sy || voxel.pos[2] >= sz {
                return Err(SvxError::OutOfBoundsVoxel);
            }

            let index = flatten_index(size, voxel.pos)?;
            occupancy[index] = 255;
            let rgba = voxel_rgba(voxel, model);
            let base = index
                .checked_mul(4)
                .ok_or(SvxError::VolumeAllocationOverflow)?;
            colors[base] = rgba[0];
            colors[base + 1] = rgba[1];
            colors[base + 2] = rgba[2];
            colors[base + 3] = rgba[3];
            if let Some(raw_sdf) = voxel.sdf {
                sdf[index] = raw_sdf * model.dimensions.voxel_size.max(1e-6);
                sdf_count = sdf_count.saturating_add(1);
            }
        }

        let (min_bound, max_bound) = model.dimensions.resolve_volume_bounds();
        let has_sdf = !model.voxels.is_empty() && sdf_count == model.voxels.len();
        Ok(Self {
            size,
            min_bound,
            max_bound,
            occupancy,
            colors,
            sdf,
            has_sdf,
            voxel_world_size: model.dimensions.voxel_size.max(1e-6),
        })
    }

    pub fn occupied_voxel_count(&self) -> usize {
        self.occupancy.iter().filter(|&&v| v > 0).count()
    }

    pub fn estimate_memory_bytes(&self) -> u64 {
        u64::try_from(self.occupancy.len()).unwrap_or(u64::MAX)
            + u64::try_from(self.colors.len()).unwrap_or(u64::MAX)
            + (u64::try_from(self.sdf.len()).unwrap_or(u64::MAX) * 4)
    }

    pub fn build_macro_occupancy(&self, brick_edge: u32) -> Result<MacroOccupancyGrid, SvxError> {
        let edge = brick_edge.max(1);
        let brick_size = [edge, edge, edge];
        let macro_size = [
            ceil_div_u32(self.size[0], edge),
            ceil_div_u32(self.size[1], edge),
            ceil_div_u32(self.size[2], edge),
        ];
        let macro_total_u64 =
            u64::from(macro_size[0]) * u64::from(macro_size[1]) * u64::from(macro_size[2]);
        let macro_total =
            usize::try_from(macro_total_u64).map_err(|_| SvxError::VolumeAllocationOverflow)?;

        let mut occupancy = vec![0_u8; macro_total];
        let mut occupied_brick_count = 0usize;

        for mz in 0..macro_size[2] {
            let z0 = mz * edge;
            let z1 = (z0 + edge).min(self.size[2]);
            for my in 0..macro_size[1] {
                let y0 = my * edge;
                let y1 = (y0 + edge).min(self.size[1]);
                for mx in 0..macro_size[0] {
                    let x0 = mx * edge;
                    let x1 = (x0 + edge).min(self.size[0]);

                    let mut occupied = false;
                    'scan: for z in z0..z1 {
                        for y in y0..y1 {
                            for x in x0..x1 {
                                let source_index = flatten_index(self.size, [x, y, z])?;
                                if self.occupancy[source_index] > 0 {
                                    occupied = true;
                                    break 'scan;
                                }
                            }
                        }
                    }

                    if occupied {
                        let macro_index = flatten_index(macro_size, [mx, my, mz])?;
                        occupancy[macro_index] = 255;
                        occupied_brick_count = occupied_brick_count.saturating_add(1);
                    }
                }
            }
        }

        Ok(MacroOccupancyGrid {
            brick_size,
            size: macro_size,
            occupancy,
            occupied_brick_count,
        })
    }

    pub fn downsample_lod(&self, factor: u32) -> Result<Self, SvxError> {
        let factor = factor.max(1);
        if factor == 1 {
            return Ok(self.clone());
        }

        let lod_size = [
            ceil_div_u32(self.size[0], factor),
            ceil_div_u32(self.size[1], factor),
            ceil_div_u32(self.size[2], factor),
        ];
        let lod_total_u64 =
            u64::from(lod_size[0]) * u64::from(lod_size[1]) * u64::from(lod_size[2]);
        let lod_total =
            usize::try_from(lod_total_u64).map_err(|_| SvxError::VolumeAllocationOverflow)?;
        let lod_color_len = lod_total
            .checked_mul(4)
            .ok_or(SvxError::VolumeAllocationOverflow)?;

        let mut occupancy = vec![0_u8; lod_total];
        let mut colors = vec![0_u8; lod_color_len];
        let mut sdf = vec![1.0e6_f32; lod_total];
        let mut color_acc = vec![[0_u32; 4]; lod_total];
        let mut color_count = vec![0_u32; lod_total];

        for z in 0..self.size[2] {
            for y in 0..self.size[1] {
                for x in 0..self.size[0] {
                    let src_index = flatten_index(self.size, [x, y, z])?;
                    if self.occupancy[src_index] == 0 {
                        continue;
                    }

                    let lx = x / factor;
                    let ly = y / factor;
                    let lz = z / factor;
                    let lod_index = flatten_index(lod_size, [lx, ly, lz])?;
                    occupancy[lod_index] = 255;

                    let src_base = src_index
                        .checked_mul(4)
                        .ok_or(SvxError::VolumeAllocationOverflow)?;
                    color_acc[lod_index][0] =
                        color_acc[lod_index][0].saturating_add(u32::from(self.colors[src_base]));
                    color_acc[lod_index][1] = color_acc[lod_index][1]
                        .saturating_add(u32::from(self.colors[src_base + 1]));
                    color_acc[lod_index][2] = color_acc[lod_index][2]
                        .saturating_add(u32::from(self.colors[src_base + 2]));
                    color_acc[lod_index][3] = color_acc[lod_index][3]
                        .saturating_add(u32::from(self.colors[src_base + 3]));
                    color_count[lod_index] = color_count[lod_index].saturating_add(1);

                    if self.has_sdf {
                        let candidate = self.sdf[src_index];
                        if candidate.abs() < sdf[lod_index].abs() {
                            sdf[lod_index] = candidate;
                        }
                    }
                }
            }
        }

        for (index, &count) in color_count.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let base = index
                .checked_mul(4)
                .ok_or(SvxError::VolumeAllocationOverflow)?;
            colors[base] = (color_acc[index][0] / count) as u8;
            colors[base + 1] = (color_acc[index][1] / count) as u8;
            colors[base + 2] = (color_acc[index][2] / count) as u8;
            colors[base + 3] = (color_acc[index][3] / count) as u8;
        }

        Ok(Self {
            size: lod_size,
            min_bound: self.min_bound,
            max_bound: self.max_bound,
            occupancy,
            colors,
            sdf,
            has_sdf: self.has_sdf,
            voxel_world_size: self.voxel_world_size * factor as f32,
        })
    }
}

fn flatten_index(size: [u32; 3], pos: [u32; 3]) -> Result<usize, SvxError> {
    let sx = u64::from(size[0]);
    let sy = u64::from(size[1]);
    let x = u64::from(pos[0]);
    let y = u64::from(pos[1]);
    let z = u64::from(pos[2]);
    let index = x + y * sx + z * sx * sy;
    usize::try_from(index).map_err(|_| SvxError::VolumeAllocationOverflow)
}

fn voxel_rgba(voxel: &Voxel, model: &SvxModel) -> [u8; 4] {
    let color = voxel
        .color
        .or_else(|| {
            voxel
                .mat
                .as_deref()
                .and_then(|name| model.materials.get(name))
                .and_then(material_albedo)
        })
        .unwrap_or([1.0, 1.0, 1.0]);
    [to_u8(color[0]), to_u8(color[1]), to_u8(color[2]), 255]
}

fn material_albedo(material: &MaterialDef) -> Option<[f32; 3]> {
    material.albedo
}

fn to_u8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn ceil_div_u32(value: u32, divisor: u32) -> u32 {
    if divisor == 0 {
        return value;
    }
    value.div_ceil(divisor)
}
