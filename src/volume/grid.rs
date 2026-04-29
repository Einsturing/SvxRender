use crate::svx::{SvxError, SvxModel};

#[derive(Debug, Clone)]
pub struct OccupancyGrid {
    size: [usize; 3],
    voxels: Vec<bool>,
}

impl OccupancyGrid {
    pub fn from_model(model: &SvxModel) -> Result<Self, SvxError> {
        let size = model.dimensions.inclusive_grid_size()?;
        let total = checked_voxel_count(size)?;

        let mut voxels = Vec::new();
        voxels
            .try_reserve(total)
            .map_err(|_| SvxError::VolumeAllocationOverflow)?;
        voxels.resize(total, false);
        for voxel in &model.voxels {
            let coord = [
                voxel.pos[0] as usize,
                voxel.pos[1] as usize,
                voxel.pos[2] as usize,
            ];
            if let Some(index) = Self::flatten_index(size, coord) {
                voxels[index] = true;
            }
        }

        Ok(Self { size, voxels })
    }

    pub fn size(&self) -> [usize; 3] {
        self.size
    }

    pub fn sample(&self, coord: [usize; 3]) -> bool {
        self.index(coord).is_some_and(|i| self.voxels[i])
    }

    pub fn sample_uvw(&self, uvw: [f32; 3]) -> bool {
        self.sample(self.uvw_to_coord(uvw))
    }

    pub fn uvw_to_coord(&self, uvw: [f32; 3]) -> [usize; 3] {
        [
            uvw_axis_to_coord(uvw[0], self.size[0]),
            uvw_axis_to_coord(uvw[1], self.size[1]),
            uvw_axis_to_coord(uvw[2], self.size[2]),
        ]
    }

    pub fn coord_to_uvw(&self, coord: [usize; 3]) -> [f32; 3] {
        [
            coord_axis_to_uvw(coord[0], self.size[0]),
            coord_axis_to_uvw(coord[1], self.size[1]),
            coord_axis_to_uvw(coord[2], self.size[2]),
        ]
    }

    pub(crate) fn index(&self, coord: [usize; 3]) -> Option<usize> {
        Self::flatten_index(self.size, coord)
    }

    pub(crate) fn coords_for_index(&self, index: usize) -> [usize; 3] {
        let sx = self.size[0];
        let sy = self.size[1];
        let x = index % sx;
        let y = (index / sx) % sy;
        let z = index / (sx * sy);
        [x, y, z]
    }

    fn flatten_index(size: [usize; 3], coord: [usize; 3]) -> Option<usize> {
        if coord[0] >= size[0] || coord[1] >= size[1] || coord[2] >= size[2] {
            return None;
        }
        let layer = size[0].checked_mul(size[1])?;
        let yz = coord[1].checked_mul(size[0])?;
        let z = coord[2].checked_mul(layer)?;
        coord[0].checked_add(yz)?.checked_add(z)
    }
}

fn checked_voxel_count(size: [usize; 3]) -> Result<usize, SvxError> {
    size[0]
        .checked_mul(size[1])
        .and_then(|v| v.checked_mul(size[2]))
        .ok_or(SvxError::VolumeAllocationOverflow)
}

pub(crate) fn uvw_axis_to_coord(value: f32, axis_size: usize) -> usize {
    if axis_size <= 1 {
        return 0;
    }

    let max_index = axis_size - 1;
    let scaled = value.clamp(0.0, 1.0) * max_index as f32;
    scaled.round() as usize
}

pub(crate) fn coord_axis_to_uvw(coord: usize, axis_size: usize) -> f32 {
    if axis_size <= 1 {
        return 0.0;
    }

    let clamped = coord.min(axis_size - 1);
    clamped as f32 / (axis_size - 1) as f32
}
