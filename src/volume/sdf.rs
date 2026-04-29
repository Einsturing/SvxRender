use crate::svx::SvxError;

use super::grid::{coord_axis_to_uvw, uvw_axis_to_coord, OccupancyGrid};

#[derive(Debug, Clone)]
pub struct SignedDistanceField {
    size: [usize; 3],
    values: Vec<f32>,
}

impl SignedDistanceField {
    pub fn from_grid(grid: &OccupancyGrid) -> Result<Self, SvxError> {
        let size = grid.size();
        let total = checked_voxel_count(size)?;
        let mut occupied = Vec::new();
        let mut empty = Vec::new();

        occupied
            .try_reserve(total)
            .map_err(|_| SvxError::VolumeAllocationOverflow)?;
        empty
            .try_reserve(total)
            .map_err(|_| SvxError::VolumeAllocationOverflow)?;

        for idx in 0..total {
            let coord = grid.coords_for_index(idx);
            let p = [coord[0] as f32, coord[1] as f32, coord[2] as f32];
            if grid.sample(coord) {
                occupied.push(p);
            } else {
                empty.push(p);
            }
        }

        let mut values = Vec::new();
        values
            .try_reserve(total)
            .map_err(|_| SvxError::VolumeAllocationOverflow)?;
        values.resize(total, 0.0);
        for idx in 0..values.len() {
            let coord = grid.coords_for_index(idx);
            let p = [coord[0] as f32, coord[1] as f32, coord[2] as f32];

            values[idx] = if grid.sample(coord) {
                if empty.is_empty() {
                    -0.5
                } else {
                    -nearest_distance(p, &empty)
                }
            } else if occupied.is_empty() {
                f32::INFINITY
            } else {
                nearest_distance(p, &occupied)
            };
        }

        Ok(Self { size, values })
    }

    pub fn size(&self) -> [usize; 3] {
        self.size
    }

    pub fn sample(&self, coord: [usize; 3]) -> f32 {
        self.index(coord).map_or(f32::INFINITY, |i| self.values[i])
    }

    pub fn sample_uvw(&self, uvw: [f32; 3]) -> f32 {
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

    fn index(&self, coord: [usize; 3]) -> Option<usize> {
        if coord[0] >= self.size[0] || coord[1] >= self.size[1] || coord[2] >= self.size[2] {
            return None;
        }

        Some(coord[0] + coord[1] * self.size[0] + coord[2] * self.size[0] * self.size[1])
    }
}

fn checked_voxel_count(size: [usize; 3]) -> Result<usize, SvxError> {
    size[0]
        .checked_mul(size[1])
        .and_then(|v| v.checked_mul(size[2]))
        .ok_or(SvxError::VolumeAllocationOverflow)
}

fn nearest_distance(from: [f32; 3], points: &[[f32; 3]]) -> f32 {
    let mut min_distance = f32::INFINITY;
    for p in points {
        let dx = from[0] - p[0];
        let dy = from[1] - p[1];
        let dz = from[2] - p[2];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
        min_distance = min_distance.min(distance);
    }
    min_distance
}
