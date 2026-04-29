use std::{
    borrow::Cow,
    fs,
    path::PathBuf,
    sync::{mpsc, Arc},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{anyhow, Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use log::info;
use wgpu::util::DeviceExt;
use winit::{dpi::PhysicalSize, window::Window};

use crate::{camera::OrbitCamera, svx::SvxModel, volume::DenseVoxelVolume};

const RT_OVERLAY_WIDTH: u32 = 512;
const RT_OVERLAY_HEIGHT: u32 = 128;
const RT_OVERLAY_FONT_SCALE: u32 = 2;
const MV_YAW_OFFSET_DEGREES: f32 = 90.0;
const MV_ZOOM_DISTANCE_FACTOR: f32 = 120.0;

const RT_COMPUTE_WGSL: &str = r#"
struct RtUniform {
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    volume_min: vec4<f32>,
    volume_max: vec4<f32>,
    resolution: vec4<u32>,
    grid_size: vec4<u32>,
    options: vec4<f32>, // x=max_dda_steps, y=dda_eps, z=lod_step, w=use_lighting
    sdf_options: vec4<f32>, // x=has_sdf, y=max_sdf_steps, z=hit_epsilon, w=min_step
    extra: vec4<f32>, // x=normal_eps, y=voxel_world_size, z=shadow_strength, w=ao_strength
    quality: vec4<f32>, // x=shadow_steps, y=ao_samples, z=ao_radius, w=shadow_step_world
    taa: vec4<f32>, // x=enabled, y=static_weight, z=motion_weight, w=clamp_range
    taa_state: vec4<f32>, // x=history_valid, y=camera_moving
    macro_grid: vec4<u32>, // x/y/z=macro grid size, w=brick edge
    perf: vec4<f32>, // x=use_macro_accel, y=active_lod, z=occ_normal_blend, w=reserved
    ground_plane: vec4<f32>, // x=ground_y, y=enabled, z=shadow_strength, w=dark_shadow
    ground_color: vec4<f32>, // xyz=color, w=ambient
    post_process: vec4<f32>, // x=exposure_ev, y=tone_mode(0=reinhard,1=aces), z=gamma, w=reserved
    lighting: vec4<f32>, // x=ambient_min, y=ambient_max, z=diffuse_scale, w=specular_scale
    shadow_opts: vec4<f32>, // x=sample_count, y=softness, z=temporal_jitter_enabled, w=reserved
    temporal_opts: vec4<f32>, // x=reject_low, y=reject_high, z=neighbor_clamp_mix, w=reserved
};

@group(0) @binding(0)
var out_tex: texture_storage_2d<rgba8unorm, write>;

@group(0) @binding(1)
var<uniform> uniform_data: RtUniform;

@group(0) @binding(2)
var occ_tex: texture_3d<f32>;

@group(0) @binding(3)
var color_tex: texture_3d<f32>;

@group(0) @binding(4)
var sdf_tex: texture_3d<f32>;

@group(0) @binding(5)
var material_tex: texture_3d<f32>;

@group(0) @binding(6)
var history_tex: texture_2d<f32>;

@group(0) @binding(7)
var history_sampler: sampler;

@group(0) @binding(8)
var macro_occ_tex: texture_3d<f32>;

@group(0) @binding(9)
var overlay_tex: texture_2d<f32>;

struct HitResult {
    hit: bool,
    color: vec3<f32>,
    normal: vec3<f32>,
    world_pos: vec3<f32>,
    cell: vec3<i32>,
    material: vec4<f32>, // x=roughness, y=metallic, z=f0, w=emissive_strength
};

fn hash12(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

fn safe_rcp(v: f32) -> f32 {
    if (abs(v) < 1e-6) {
        return 1e20;
    }
    return 1.0 / v;
}

fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let inv_rd = vec3<f32>(safe_rcp(rd.x), safe_rcp(rd.y), safe_rcp(rd.z));
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let t_smaller = min(t0, t1);
    let t_bigger = max(t0, t1);
    let t_enter = max(max(t_smaller.x, t_smaller.y), t_smaller.z);
    let t_exit = min(min(t_bigger.x, t_bigger.y), t_bigger.z);
    return vec2<f32>(t_enter, t_exit);
}

fn axis_step_sign(v: f32) -> i32 {
    if (v >= 0.0) {
        return 1;
    }
    return -1;
}

fn initial_tmax(cell_f: f32, p: f32, rd: f32, step_i: i32) -> f32 {
    if (abs(rd) < 1e-6) {
        return 1e30;
    }
    if (step_i > 0) {
        return (cell_f + 1.0 - p) / rd;
    }
    return (cell_f - p) / rd;
}

fn sample_occ_cell(cell: vec3<i32>, grid_size: vec3<u32>) -> f32 {
    if (
        cell.x < 0 || cell.y < 0 || cell.z < 0
        || cell.x >= i32(grid_size.x)
        || cell.y >= i32(grid_size.y)
        || cell.z >= i32(grid_size.z)
    ) {
        return 0.0;
    }
    return textureLoad(occ_tex, cell, 0).r;
}

fn sample_macro_cell(cell: vec3<i32>, macro_size: vec3<u32>) -> f32 {
    if (
        cell.x < 0 || cell.y < 0 || cell.z < 0
        || cell.x >= i32(macro_size.x)
        || cell.y >= i32(macro_size.y)
        || cell.z >= i32(macro_size.z)
    ) {
        return 0.0;
    }
    return textureLoad(macro_occ_tex, cell, 0).r;
}

fn macro_exit_t(p_grid: vec3<f32>, rd_grid: vec3<f32>, macro_cell: vec3<i32>, brick_edge: i32) -> f32 {
    let macro_min = macro_cell * brick_edge;
    let macro_max = macro_min + vec3<i32>(brick_edge, brick_edge, brick_edge);

    let bx = select(f32(macro_min.x), f32(macro_max.x), rd_grid.x >= 0.0);
    let by = select(f32(macro_min.y), f32(macro_max.y), rd_grid.y >= 0.0);
    let bz = select(f32(macro_min.z), f32(macro_max.z), rd_grid.z >= 0.0);

    let tx = select(1e30, (bx - p_grid.x) * safe_rcp(rd_grid.x), abs(rd_grid.x) > 1e-6);
    let ty = select(1e30, (by - p_grid.y) * safe_rcp(rd_grid.y), abs(rd_grid.y) > 1e-6);
    let tz = select(1e30, (bz - p_grid.z) * safe_rcp(rd_grid.z), abs(rd_grid.z) > 1e-6);

    let eps = 1e-5;
    var t = 1e30;
    if (tx > eps) {
        t = min(t, tx);
    }
    if (ty > eps) {
        t = min(t, ty);
    }
    if (tz > eps) {
        t = min(t, tz);
    }
    return t;
}

fn world_to_cell(p: vec3<f32>, grid_size: vec3<u32>) -> vec3<i32> {
    let bmin = uniform_data.volume_min.xyz;
    let bmax = uniform_data.volume_max.xyz;
    let span = max(bmax - bmin, vec3<f32>(1e-6, 1e-6, 1e-6));
    let uv = clamp((p - bmin) / span, vec3<f32>(0.0), vec3<f32>(1.0));

    let size_f = vec3<f32>(grid_size);
    let max_cell = vec3<i32>(grid_size) - vec3<i32>(1, 1, 1);
    let cell = vec3<i32>(floor(uv * size_f));
    return clamp(cell, vec3<i32>(0, 0, 0), max_cell);
}

fn cell_center_world(cell: vec3<i32>, grid_size: vec3<u32>) -> vec3<f32> {
    let bmin = uniform_data.volume_min.xyz;
    let bmax = uniform_data.volume_max.xyz;
    let span = max(bmax - bmin, vec3<f32>(1e-6, 1e-6, 1e-6));
    let size_f = vec3<f32>(grid_size);
    return bmin + ((vec3<f32>(cell) + vec3<f32>(0.5, 0.5, 0.5)) / size_f) * span;
}

fn sample_sdf_world(p: vec3<f32>, grid_size: vec3<u32>) -> f32 {
    let bmin = uniform_data.volume_min.xyz;
    let bmax = uniform_data.volume_max.xyz;
    let span = max(bmax - bmin, vec3<f32>(1e-6, 1e-6, 1e-6));
    let uv = (p - bmin) / span;

    if (any(uv < vec3<f32>(0.0, 0.0, 0.0)) || any(uv > vec3<f32>(1.0, 1.0, 1.0))) {
        return 1e6;
    }

    let max_idx = vec3<i32>(grid_size) - vec3<i32>(1, 1, 1);
    if (all(max_idx <= vec3<i32>(0, 0, 0))) {
        return textureLoad(sdf_tex, vec3<i32>(0, 0, 0), 0).r;
    }

    let coord_f = uv * vec3<f32>(max(vec3<u32>(grid_size) - vec3<u32>(1u, 1u, 1u), vec3<u32>(1u, 1u, 1u)));
    let base = clamp(vec3<i32>(floor(coord_f)), vec3<i32>(0, 0, 0), max_idx);
    let next = min(base + vec3<i32>(1, 1, 1), max_idx);
    let frac = clamp(coord_f - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));

    let c000 = textureLoad(sdf_tex, vec3<i32>(base.x, base.y, base.z), 0).r;
    let c100 = textureLoad(sdf_tex, vec3<i32>(next.x, base.y, base.z), 0).r;
    let c010 = textureLoad(sdf_tex, vec3<i32>(base.x, next.y, base.z), 0).r;
    let c110 = textureLoad(sdf_tex, vec3<i32>(next.x, next.y, base.z), 0).r;
    let c001 = textureLoad(sdf_tex, vec3<i32>(base.x, base.y, next.z), 0).r;
    let c101 = textureLoad(sdf_tex, vec3<i32>(next.x, base.y, next.z), 0).r;
    let c011 = textureLoad(sdf_tex, vec3<i32>(base.x, next.y, next.z), 0).r;
    let c111 = textureLoad(sdf_tex, vec3<i32>(next.x, next.y, next.z), 0).r;

    let c00 = mix(c000, c100, frac.x);
    let c10 = mix(c010, c110, frac.x);
    let c01 = mix(c001, c101, frac.x);
    let c11 = mix(c011, c111, frac.x);
    let c0 = mix(c00, c10, frac.y);
    let c1 = mix(c01, c11, frac.y);
    return mix(c0, c1, frac.z);
}

fn occupancy_gradient_normal(cell: vec3<i32>, fallback: vec3<f32>, grid_size: vec3<u32>) -> vec3<f32> {
    let gx = sample_occ_cell(cell - vec3<i32>(1, 0, 0), grid_size) - sample_occ_cell(cell + vec3<i32>(1, 0, 0), grid_size);
    let gy = sample_occ_cell(cell - vec3<i32>(0, 1, 0), grid_size) - sample_occ_cell(cell + vec3<i32>(0, 1, 0), grid_size);
    let gz = sample_occ_cell(cell - vec3<i32>(0, 0, 1), grid_size) - sample_occ_cell(cell + vec3<i32>(0, 0, 1), grid_size);

    var n = vec3<f32>(gx, gy, gz);
    if (dot(n, n) < 1e-6) {
        return normalize(fallback);
    }
    n = normalize(n);
    if (dot(n, fallback) < 0.0) {
        n = -n;
    }
    return n;
}

fn sdf_gradient_raw(p: vec3<f32>, e: f32, grid_size: vec3<u32>) -> vec3<f32> {
    let dx = sample_sdf_world(p + vec3<f32>(e, 0.0, 0.0), grid_size) - sample_sdf_world(p - vec3<f32>(e, 0.0, 0.0), grid_size);
    let dy = sample_sdf_world(p + vec3<f32>(0.0, e, 0.0), grid_size) - sample_sdf_world(p - vec3<f32>(0.0, e, 0.0), grid_size);
    let dz = sample_sdf_world(p + vec3<f32>(0.0, 0.0, e), grid_size) - sample_sdf_world(p - vec3<f32>(0.0, 0.0, e), grid_size);
    return vec3<f32>(dx, dy, dz);
}

fn sdf_gradient_prefiltered(p: vec3<f32>, e: f32, prefilter_radius: f32, grid_size: vec3<u32>) -> vec3<f32> {
    // 7-point prefilter for more stable normals on high-frequency SDF regions.
    let g0 = sdf_gradient_raw(p, e, grid_size) * 2.0;
    let gx_p = sdf_gradient_raw(p + vec3<f32>(prefilter_radius, 0.0, 0.0), e, grid_size);
    let gx_n = sdf_gradient_raw(p - vec3<f32>(prefilter_radius, 0.0, 0.0), e, grid_size);
    let gy_p = sdf_gradient_raw(p + vec3<f32>(0.0, prefilter_radius, 0.0), e, grid_size);
    let gy_n = sdf_gradient_raw(p - vec3<f32>(0.0, prefilter_radius, 0.0), e, grid_size);
    let gz_p = sdf_gradient_raw(p + vec3<f32>(0.0, 0.0, prefilter_radius), e, grid_size);
    let gz_n = sdf_gradient_raw(p - vec3<f32>(0.0, 0.0, prefilter_radius), e, grid_size);
    return (g0 + gx_p + gx_n + gy_p + gy_n + gz_p + gz_n) * (1.0 / 8.0);
}

fn sdf_gradient_normal(p: vec3<f32>, fallback: vec3<f32>, grid_size: vec3<u32>) -> vec3<f32> {
    let sdf_at_p = sample_sdf_world(p, grid_size);
    let voxel_e = max(uniform_data.extra.y, 1e-4);
    let e_fine = clamp(
        abs(sdf_at_p) * 0.75 + voxel_e * 0.12,
        voxel_e * 0.05,
        voxel_e * 0.75,
    );
    let e_coarse = clamp(e_fine * 2.2, voxel_e * 0.1, voxel_e * 1.3);
    let prefilter_radius = clamp(e_fine * 0.65, voxel_e * 0.03, voxel_e * 0.45);

    let g_fine = sdf_gradient_prefiltered(p, e_fine, prefilter_radius, grid_size);
    let g_coarse = sdf_gradient_prefiltered(p, e_coarse, prefilter_radius * 1.2, grid_size);
    var g = mix(g_fine, g_coarse, 0.32);

    if (dot(g, g) < 1e-10) {
        return normalize(fallback);
    }

    var n = normalize(g);
    let fallback_n = normalize(fallback);
    if (dot(n, fallback_n) < 0.0) {
        n = -n;
    }

    // Normal stabilization: when fine/coarse gradients diverge, bias back toward fallback.
    let n_fine = normalize(g_fine);
    let n_coarse = normalize(g_coarse);
    let agreement = abs(dot(n_fine, n_coarse));
    let grad_strength = length(g);
    let strong_grad = smoothstep(voxel_e * 0.05, voxel_e * 0.35, grad_strength);
    let instability = clamp((1.0 - agreement) * 0.85 + (1.0 - strong_grad) * 0.45, 0.0, 1.0);
    let stable_mix = instability * 0.5;
    return normalize(mix(n, fallback_n, stable_mix));
}

fn sphere_trace(ro: vec3<f32>, rd: vec3<f32>, t_enter: f32, t_exit: f32, grid_size: vec3<u32>) -> HitResult {
    var t = max(t_enter, 0.0) + uniform_data.options.y;
    let max_steps = u32(max(uniform_data.sdf_options.y, 1.0));
    let hit_epsilon = max(uniform_data.sdf_options.z, 1e-4);
    let min_step = max(uniform_data.sdf_options.w, 1e-4);
    let base_refine_steps = u32(clamp(uniform_data.perf.w, 0.0, 8.0));
    let camera_moving = uniform_data.taa_state.y > 0.5;
    var refine_steps = base_refine_steps;
    if (camera_moving) {
        refine_steps = max(base_refine_steps / 2u, 1u);
    } else {
        refine_steps = min(base_refine_steps + 2u, 8u);
    }

    var prev_t = t;
    var prev_d = sample_sdf_world(ro + rd * prev_t, grid_size);

    for (var i = 0u; i < max_steps; i = i + 1u) {
        if (t > t_exit) {
            break;
        }

        let p = ro + rd * t;
        let d = sample_sdf_world(p, grid_size);

        if (!(d == d) || abs(d) > 1e8) {
            break;
        }

        if (abs(d) <= hit_epsilon) {
            var t_hit = t;
            if (refine_steps > 0u) {
                var lo_t = prev_t;
                var lo_d = prev_d;
                var hi_t = t;
                var hi_d = d;

                for (var r = 0u; r < refine_steps; r = r + 1u) {
                    let mid_t = 0.5 * (lo_t + hi_t);
                    let mid_p = ro + rd * mid_t;
                    let mid_d = sample_sdf_world(mid_p, grid_size);

                    if (abs(mid_d) < hit_epsilon * 0.35) {
                        t_hit = mid_t;
                        break;
                    }

                    let lo_sign = sign(lo_d);
                    let mid_sign = sign(mid_d);
                    if (lo_sign != mid_sign) {
                        hi_t = mid_t;
                        hi_d = mid_d;
                    } else {
                        lo_t = mid_t;
                        lo_d = mid_d;
                    }

                    t_hit = select(lo_t, hi_t, abs(hi_d) < abs(lo_d));
                }
            }

            let refined_p = ro + rd * t_hit;
            let cell = world_to_cell(refined_p, grid_size);
            if (sample_occ_cell(cell, grid_size) > 0.5) {
                let fallback = occupancy_gradient_normal(cell, -rd, grid_size);
                return HitResult(
                    true,
                    textureLoad(color_tex, cell, 0).rgb,
                    sdf_gradient_normal(refined_p, fallback, grid_size),
                    refined_p,
                    cell,
                    textureLoad(material_tex, cell, 0).rgba,
                );
            }
            break;
        }

        prev_t = t;
        prev_d = d;
        t = t + max(abs(d), min_step);
    }

    return HitResult(
        false,
        vec3<f32>(0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0),
        vec3<i32>(0, 0, 0),
        vec4<f32>(0.55, 0.0, 0.04, 0.0),
    );
}

fn dda_trace(ro: vec3<f32>, rd: vec3<f32>, t_enter: f32, grid_size: vec3<u32>) -> HitResult {
    let bmin = uniform_data.volume_min.xyz;
    let bmax = uniform_data.volume_max.xyz;
    let span = max(bmax - bmin, vec3<f32>(1e-6, 1e-6, 1e-6));
    let size_f = vec3<f32>(vec3<u32>(grid_size));

    let eps = uniform_data.options.y;
    let ray_start = ro + rd * (max(t_enter, 0.0) + eps);
    let p_grid = (ray_start - bmin) / span * size_f;
    let rd_grid = rd / span * size_f;

    let step_vec = vec3<i32>(
        axis_step_sign(rd_grid.x),
        axis_step_sign(rd_grid.y),
        axis_step_sign(rd_grid.z),
    );
    let lod_step = max(u32(uniform_data.options.z), 1u);
    let step_delta = vec3<i32>(step_vec) * i32(lod_step);

    var cell = vec3<i32>(floor(p_grid));
    let max_cell = vec3<i32>(vec3<u32>(grid_size)) - vec3<i32>(1, 1, 1);
    cell = clamp(cell, vec3<i32>(0, 0, 0), max_cell);

    let cell_f = vec3<f32>(cell);
    var t_max = vec3<f32>(
        initial_tmax(cell_f.x, p_grid.x, rd_grid.x, step_vec.x),
        initial_tmax(cell_f.y, p_grid.y, rd_grid.y, step_vec.y),
        initial_tmax(cell_f.z, p_grid.z, rd_grid.z, step_vec.z),
    );
    let t_delta = vec3<f32>(
        abs(safe_rcp(rd_grid.x)) * f32(lod_step),
        abs(safe_rcp(rd_grid.y)) * f32(lod_step),
        abs(safe_rcp(rd_grid.z)) * f32(lod_step),
    );

    let max_steps = u32(max(uniform_data.options.x, 1.0));
    var steps = 0u;
    var last_axis = -1;
    var t_current = 0.0;
    let use_macro_accel = uniform_data.perf.x > 0.5 && uniform_data.macro_grid.w > 1u;
    let brick_edge = i32(max(uniform_data.macro_grid.w, 1u));
    let macro_size = uniform_data.macro_grid.xyz;

    loop {
        if (steps >= max_steps) {
            break;
        }
        steps = steps + 1u;

        if (any(cell < vec3<i32>(0, 0, 0)) || any(cell > max_cell)) {
            break;
        }

        if (sample_occ_cell(cell, grid_size) > 0.5) {
            var base_normal = vec3<f32>(0.0, 0.0, 0.0);
            if (last_axis == 0) {
                base_normal.x = -f32(step_vec.x);
            } else if (last_axis == 1) {
                base_normal.y = -f32(step_vec.y);
            } else if (last_axis == 2) {
                base_normal.z = -f32(step_vec.z);
            } else {
                base_normal = -normalize(rd);
            }

            let face_normal = normalize(base_normal);
            let gradient_normal = occupancy_gradient_normal(cell, face_normal, grid_size);
            let normal_blend = clamp(uniform_data.perf.z, 0.0, 1.0);
            let normal = normalize(mix(face_normal, gradient_normal, normal_blend));
            let world_pos = ray_start + rd * t_current;
            return HitResult(
                true,
                textureLoad(color_tex, cell, 0).rgb,
                normal,
                world_pos,
                cell,
                textureLoad(material_tex, cell, 0).rgba,
            );
        }

        if (use_macro_accel) {
            let macro_cell = cell / vec3<i32>(brick_edge, brick_edge, brick_edge);
            if (sample_macro_cell(macro_cell, macro_size) < 0.5) {
                let p_now = p_grid + rd_grid * t_current;
                let skip_t = macro_exit_t(p_now, rd_grid, macro_cell, brick_edge);
                if (skip_t < 1e29) {
                    t_current = t_current + max(skip_t + 1e-4, 1e-4);
                    let p_after = p_grid + rd_grid * t_current;
                    cell = vec3<i32>(floor(p_after));

                    if (any(cell < vec3<i32>(0, 0, 0)) || any(cell > max_cell)) {
                        break;
                    }

                    let cell_f_after = vec3<f32>(cell);
                    t_max = vec3<f32>(
                        t_current + initial_tmax(cell_f_after.x, p_after.x, rd_grid.x, step_vec.x),
                        t_current + initial_tmax(cell_f_after.y, p_after.y, rd_grid.y, step_vec.y),
                        t_current + initial_tmax(cell_f_after.z, p_after.z, rd_grid.z, step_vec.z),
                    );
                    continue;
                }
            }
        }

        if (t_max.x <= t_max.y && t_max.x <= t_max.z) {
            cell.x = cell.x + step_delta.x;
            t_current = t_max.x;
            t_max.x = t_max.x + t_delta.x;
            last_axis = 0;
        } else if (t_max.y <= t_max.z) {
            cell.y = cell.y + step_delta.y;
            t_current = t_max.y;
            t_max.y = t_max.y + t_delta.y;
            last_axis = 1;
        } else {
            cell.z = cell.z + step_delta.z;
            t_current = t_max.z;
            t_max.z = t_max.z + t_delta.z;
            last_axis = 2;
        }
    }

    return HitResult(
        false,
        vec3<f32>(0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0),
        vec3<i32>(0, 0, 0),
        vec4<f32>(0.55, 0.0, 0.04, 0.0),
    );
}

fn tangent_basis(normal: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(normal.y) > 0.9);
    let tangent = normalize(cross(up, normal));
    let bitangent = normalize(cross(normal, tangent));
    return mat3x3<f32>(tangent, bitangent, normal);
}

fn get_ao_direction(index: u32) -> vec3<f32> {
    if (index == 0u) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    if (index == 1u) {
        return vec3<f32>(0.65, 0.15, 0.75);
    }
    if (index == 2u) {
        return vec3<f32>(-0.65, 0.15, 0.75);
    }
    if (index == 3u) {
        return vec3<f32>(0.15, 0.65, 0.75);
    }
    if (index == 4u) {
        return vec3<f32>(-0.15, -0.65, 0.75);
    }
    if (index == 5u) {
        return vec3<f32>(0.7, -0.6, 0.35);
    }
    if (index == 6u) {
        return vec3<f32>(-0.7, 0.6, 0.35);
    }
    return vec3<f32>(0.0, 0.85, 0.45);
}

fn ambient_occlusion(hit: HitResult, grid_size: vec3<u32>) -> f32 {
    let sample_count = u32(clamp(uniform_data.quality.y, 1.0, 8.0));
    let radius = max(uniform_data.quality.z, uniform_data.extra.y * 0.5);
    let basis = tangent_basis(hit.normal);
    let origin = hit.world_pos + hit.normal * max(uniform_data.options.y * 4.0, uniform_data.extra.y * 0.15);
    var occlusion = 0.0;

    for (var i = 0u; i < 8u; i = i + 1u) {
        if (i >= sample_count) {
            break;
        }
        let dir = normalize(basis * get_ao_direction(i));
        let sample_pos = origin + dir * radius;

        if (uniform_data.sdf_options.x > 0.5) {
            let d = sample_sdf_world(sample_pos, grid_size);
            if (d < radius) {
                occlusion = occlusion + clamp(1.0 - max(d, 0.0) / radius, 0.0, 1.0);
            }
        } else {
            let cell = world_to_cell(sample_pos, grid_size);
            occlusion = occlusion + step(0.5, sample_occ_cell(cell, grid_size));
        }
    }

    let ao = 1.0 - clamp(occlusion / f32(sample_count), 0.0, 1.0);
    let ao_strength = clamp(uniform_data.extra.w, 0.0, 1.0);
    return mix(1.0, ao, ao_strength);
}

fn shadow_visibility(hit: HitResult, light_dir: vec3<f32>, grid_size: vec3<u32>, seed: f32) -> f32 {
    return shadow_visibility_point(hit.world_pos, hit.normal, light_dir, grid_size, seed);
}

fn shadow_visibility_point(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    light_dir: vec3<f32>,
    grid_size: vec3<u32>,
    seed: f32,
) -> f32 {
    let sample_count = u32(clamp(uniform_data.shadow_opts.x, 1.0, 16.0));
    let softness = max(uniform_data.shadow_opts.y, 0.0);
    if (sample_count <= 1u || softness <= 1e-5) {
        let hard = hard_shadow_visibility_point(world_pos, normal, light_dir, grid_size);
        let contact = contact_shadow_visibility_point(world_pos, normal, light_dir, grid_size);
        return min(hard, mix(1.0, contact, 0.7));
    }

    let jitter_enabled = uniform_data.shadow_opts.z > 0.5;
    let basis = tangent_basis(light_dir);
    var visibility_sum = 0.0;
    let golden = 2.39996323;
    for (var i = 0u; i < 16u; i = i + 1u) {
        if (i >= sample_count) {
            break;
        }
        var base_seed = fract(seed + f32(i) * 0.75487766);
        if (jitter_enabled) {
            base_seed = fract(base_seed + uniform_data.taa_state.z * 0.017);
        }
        let theta = 6.2831853 * fract(base_seed + golden * f32(i));
        let ring_t = sqrt((f32(i) + 0.5) / f32(sample_count));
        let cone_scale = mix(0.38, 1.0, ring_t * ring_t);
        let radius = ring_t * softness * cone_scale;
        let offset = basis[0] * (cos(theta) * radius) + basis[1] * (sin(theta) * radius);
        let sample_light_dir = normalize(light_dir + offset);
        visibility_sum = visibility_sum
            + hard_shadow_visibility_point(world_pos, normal, sample_light_dir, grid_size);
    }
    let soft = visibility_sum / f32(sample_count);
    let contact = contact_shadow_visibility_point(world_pos, normal, light_dir, grid_size);
    return min(soft, mix(1.0, contact, 0.7));
}

fn hard_shadow_visibility_point(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    light_dir: vec3<f32>,
    grid_size: vec3<u32>,
) -> f32 {
    let bias = max(uniform_data.options.y * 6.0, uniform_data.extra.y * 0.2);
    let origin = world_pos + normal * bias;
    let bounds = intersect_aabb(origin, light_dir, uniform_data.volume_min.xyz, uniform_data.volume_max.xyz);
    var t = max(bounds.x, 0.0);
    let t_exit = bounds.y;
    if (t_exit <= t) {
        return 1.0;
    }

    let max_steps = u32(max(uniform_data.quality.x, 1.0));
    if (uniform_data.sdf_options.x > 0.5) {
        for (var i = 0u; i < max_steps; i = i + 1u) {
            if (t > t_exit) {
                break;
            }
            let p = origin + light_dir * t;
            let d = sample_sdf_world(p, grid_size);
            if (!(d == d) || abs(d) > 1e8) {
                break;
            }
            if (d < uniform_data.sdf_options.z * 1.75) {
                return 0.35;
            }
            t = t + max(d, uniform_data.sdf_options.w);
        }
        return 1.0;
    }

    let step_len = max(uniform_data.quality.w, uniform_data.extra.y * 0.5);
    for (var i = 0u; i < max_steps; i = i + 1u) {
        if (t > t_exit) {
            break;
        }
        let p = origin + light_dir * t;
        let cell = world_to_cell(p, grid_size);
        if (sample_occ_cell(cell, grid_size) > 0.5) {
            return 0.55;
        }
        t = t + step_len;
    }
    return 1.0;
}

fn contact_shadow_visibility_point(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    light_dir: vec3<f32>,
    grid_size: vec3<u32>,
) -> f32 {
    let bias = max(uniform_data.options.y * 5.0, uniform_data.extra.y * 0.12);
    let origin = world_pos + normal * bias;
    let max_dist = max(uniform_data.extra.y * 8.0, uniform_data.quality.w * 10.0);
    let min_step = max(uniform_data.sdf_options.w * 0.5, uniform_data.extra.y * 0.08);
    var t = min_step;
    var visibility = 1.0;

    if (uniform_data.sdf_options.x > 0.5) {
        for (var i = 0u; i < 12u; i = i + 1u) {
            if (t >= max_dist) {
                break;
            }
            let p = origin + light_dir * t;
            let d = sample_sdf_world(p, grid_size);
            if (!(d == d) || abs(d) > 1e8) {
                break;
            }
            if (d < uniform_data.sdf_options.z * 1.2) {
                return 0.0;
            }
            let penumbra = clamp(3.2 * d / max(t, 1e-4), 0.0, 1.0);
            visibility = min(visibility, penumbra);
            t = t + clamp(d, min_step, uniform_data.extra.y * 1.4);
        }
        return clamp(visibility, 0.0, 1.0);
    }

    let step_len = max(uniform_data.quality.w * 0.5, uniform_data.extra.y * 0.35);
    for (var i = 0u; i < 12u; i = i + 1u) {
        if (t >= max_dist) {
            break;
        }
        let p = origin + light_dir * t;
        let cell = world_to_cell(p, grid_size);
        if (sample_occ_cell(cell, grid_size) > 0.5) {
            return 0.0;
        }
        t = t + step_len;
    }
    return 1.0;
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(max(1.0 - cos_theta, 0.0), 5.0);
}

fn distribution_ggx(ndh: f32, roughness: f32) -> f32 {
    let a = max(roughness * roughness, 1e-4);
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * denom * denom, 1e-5);
}

fn geometry_schlick_ggx(ndv: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return ndv / max(ndv * (1.0 - k) + k, 1e-5);
}

fn geometry_smith(ndv: f32, ndl: f32, roughness: f32) -> f32 {
    let ggx_v = geometry_schlick_ggx(ndv, roughness);
    let ggx_l = geometry_schlick_ggx(ndl, roughness);
    return ggx_v * ggx_l;
}

fn tone_reinhard(color: vec3<f32>) -> vec3<f32> {
    return color / (vec3<f32>(1.0, 1.0, 1.0) + color);
}

fn tone_aces(color: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    let mapped = (color * (a * color + vec3<f32>(b, b, b)))
        / (color * (c * color + vec3<f32>(d, d, d)) + vec3<f32>(e, e, e));
    return clamp(mapped, vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 1.0));
}

fn apply_post_process(color: vec3<f32>) -> vec3<f32> {
    let exposure_ev = uniform_data.post_process.x;
    let gamma = max(uniform_data.post_process.z, 1.0);
    let exposed = max(color * exp2(exposure_ev), vec3<f32>(0.0, 0.0, 0.0));
    let tone_mapped = select(
        tone_reinhard(exposed),
        tone_aces(exposed),
        uniform_data.post_process.y > 0.5,
    );
    return pow(tone_mapped, vec3<f32>(1.0 / gamma, 1.0 / gamma, 1.0 / gamma));
}

fn taa_accumulate(current_color: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    if (uniform_data.taa.x < 0.5 || uniform_data.taa_state.x < 0.5) {
        return current_color;
    }

    let prev_clip = uniform_data.prev_view_proj * vec4<f32>(world_pos, 1.0);
    if (abs(prev_clip.w) < 1e-6) {
        return current_color;
    }

    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = prev_ndc * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);
    if (any(prev_uv < vec2<f32>(0.0, 0.0)) || any(prev_uv > vec2<f32>(1.0, 1.0))) {
        return current_color;
    }

    let history_color = textureSampleLevel(history_tex, history_sampler, prev_uv, 0.0).rgb;
    let texel = vec2<f32>(
        1.0 / max(f32(uniform_data.resolution.x), 1.0),
        1.0 / max(f32(uniform_data.resolution.y), 1.0),
    );
    var hist_min = vec3<f32>(1e6, 1e6, 1e6);
    var hist_max = vec3<f32>(-1e6, -1e6, -1e6);
    var hist_mean = vec3<f32>(0.0, 0.0, 0.0);
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let uv = clamp(
                prev_uv + vec2<f32>(f32(ox), f32(oy)) * texel,
                vec2<f32>(0.0, 0.0),
                vec2<f32>(1.0, 1.0),
            );
            let h = textureSampleLevel(history_tex, history_sampler, uv, 0.0).rgb;
            hist_min = min(hist_min, h);
            hist_max = max(hist_max, h);
            hist_mean = hist_mean + h;
        }
    }
    hist_mean = hist_mean / 9.0;

    let clamp_range = max(uniform_data.taa.w, 0.01);
    let history_local = clamp(history_color, hist_min, hist_max);
    let neighbor_mix = clamp(uniform_data.temporal_opts.z, 0.0, 1.0);
    let history_stable = mix(history_color, history_local, neighbor_mix);
    let history_mean_clamped = clamp(
        history_stable,
        hist_mean - vec3<f32>(clamp_range),
        hist_mean + vec3<f32>(clamp_range),
    );
    let clamped_history = clamp(
        history_mean_clamped,
        current_color - vec3<f32>(clamp_range),
        current_color + vec3<f32>(clamp_range),
    );

    let luma_current = dot(current_color, vec3<f32>(0.2126, 0.7152, 0.0722));
    let luma_hist = dot(clamped_history, vec3<f32>(0.2126, 0.7152, 0.0722));
    let luma_diff = abs(luma_hist - luma_current);
    let chroma_diff = length(clamped_history - current_color);
    let reject_low = min(uniform_data.temporal_opts.x, uniform_data.temporal_opts.y);
    let reject_high = max(uniform_data.temporal_opts.x + 1e-5, uniform_data.temporal_opts.y);
    let reject = smoothstep(reject_low, reject_high, max(luma_diff, chroma_diff * 0.5));

    let blend = select(uniform_data.taa.y, uniform_data.taa.z, uniform_data.taa_state.y > 0.5);
    let w = clamp(blend * (1.0 - reject), 0.0, 0.98);
    return mix(current_color, clamped_history, w);
}

fn overlay_blend(base: vec3<f32>, pixel: vec2<u32>) -> vec3<f32> {
    if (uniform_data.post_process.w < 0.5) {
        return base;
    }
    let overlay_w = 512u;
    let overlay_h = 128u;
    if (pixel.x >= overlay_w || pixel.y >= overlay_h) {
        return base;
    }
    let sample = textureLoad(overlay_tex, vec2<i32>(i32(pixel.x), i32(pixel.y)), 0);
    let a = clamp(sample.a, 0.0, 1.0);
    return mix(base, sample.rgb, a);
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = uniform_data.resolution.x;
    let height = uniform_data.resolution.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let size = vec2<f32>(max(f32(width), 1.0), max(f32(height), 1.0));
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5, 0.5)) / size;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let pixel_seed = hash12(vec2<f32>(f32(gid.x), f32(gid.y)));

    let near_clip = vec4<f32>(ndc, 0.0, 1.0);
    let far_clip = vec4<f32>(ndc, 1.0, 1.0);
    let near_world_h = uniform_data.inv_view_proj * near_clip;
    let far_world_h = uniform_data.inv_view_proj * far_clip;
    let near_world = near_world_h.xyz / max(abs(near_world_h.w), 1e-6);
    let far_world = far_world_h.xyz / max(abs(far_world_h.w), 1e-6);

    let ro = uniform_data.camera_pos.xyz;
    let rd = normalize(far_world - near_world);
    let light_dir = normalize(vec3<f32>(0.48, 0.82, 0.32));

    let bounds = intersect_aabb(ro, rd, uniform_data.volume_min.xyz, uniform_data.volume_max.xyz);
    let t_enter = bounds.x;
    let t_exit = bounds.y;

    // Keep background in the same tonal family as the ground so rays that miss the ground
    // do not create a hard "two-tone" split across the frame.
    let bg_diffuse = max(light_dir.y, 0.0) * 0.98;
    let bg_ambient = uniform_data.ground_color.w * 0.55;
    var out_color = uniform_data.ground_color.xyz * (bg_ambient + bg_diffuse);
    var out_world_pos = vec3<f32>(0.0, 0.0, 0.0);
    var has_surface = false;
    var hit_distance = 1e30;
    if (t_exit >= max(t_enter, 0.0)) {
        var hit = HitResult(
            false,
            vec3<f32>(0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0),
            vec3<i32>(0, 0, 0),
            vec4<f32>(0.55, 0.0, 0.04, 0.0),
        );
        if (uniform_data.sdf_options.x > 0.5) {
            hit = sphere_trace(ro, rd, t_enter, t_exit, uniform_data.grid_size.xyz);
        }
        if (!hit.hit) {
            hit = dda_trace(ro, rd, t_enter, uniform_data.grid_size.xyz);
        }

        if (hit.hit) {
            let view_dir = normalize(ro - hit.world_pos);
            let shadow_raw = shadow_visibility(hit, light_dir, uniform_data.grid_size.xyz, pixel_seed);
            let shadow_strength = clamp(uniform_data.extra.z, 0.0, 1.0);
            let shadow = mix(1.0, shadow_raw, shadow_strength);
            var ao = ambient_occlusion(hit, uniform_data.grid_size.xyz);
            if (uniform_data.sdf_options.x <= 0.5) {
                // Occupancy-only scenes are prone to blocky AO; keep it subtle by default.
                ao = mix(1.0, ao, 0.35);
            }
            let roughness = clamp(hit.material.x, 0.04, 1.0);
            let metallic = clamp(hit.material.y, 0.0, 1.0);
            let f0_scalar = clamp(hit.material.z, 0.0, 1.0);
            let emissive_strength = clamp(hit.material.w * 4.0, 0.0, 4.0);
            let albedo = max(hit.color, vec3<f32>(0.0));

            let ndv = max(dot(hit.normal, view_dir), 1e-4);
            let ndl = max(dot(hit.normal, light_dir), 0.0);
            let half_dir = normalize(light_dir + view_dir);
            let ndh = max(dot(hit.normal, half_dir), 0.0);
            let vdh = max(dot(view_dir, half_dir), 0.0);
            let f0_base = mix(vec3<f32>(f0_scalar), albedo, metallic);

            let F = fresnel_schlick(vdh, f0_base);
            let D = distribution_ggx(ndh, roughness);
            let G = geometry_smith(ndv, ndl, roughness);
            let numerator = D * G * F;
            let denominator = max(4.0 * ndv * ndl, 1e-4);
            let specular = numerator / denominator;

            let k_s = F;
            let k_d = (vec3<f32>(1.0) - k_s) * (1.0 - metallic);
            let diffuse_brdf = (k_d * albedo) * (1.0 / 3.14159265);

            let light_color = vec3<f32>(1.0, 0.97, 0.92);
            let direct = (diffuse_brdf + specular * uniform_data.lighting.w)
                * light_color
                * ndl
                * shadow
                * uniform_data.lighting.z
                * 1.12;

            let sky_t = clamp(hit.normal.y * 0.5 + 0.5, 0.0, 1.0);
            let sky_color = mix(vec3<f32>(0.21, 0.22, 0.25), vec3<f32>(0.54, 0.56, 0.60), pow(sky_t, 1.05));
            let ambient_strength = mix(uniform_data.lighting.x, uniform_data.lighting.y, ao) * 0.72;
            let ambient = diffuse_brdf * sky_color * ambient_strength;

            let ground_up = clamp(dot(hit.normal, vec3<f32>(0.0, 1.0, 0.0)), 0.0, 1.0);
            let ground_bounce = diffuse_brdf
                * uniform_data.ground_color.xyz
                * uniform_data.ground_color.w
                * ground_up
                * 0.42;

            let emissive = albedo * emissive_strength;
            let lit = direct + ambient + ground_bounce + emissive;
            let shaded = mix(hit.color, lit, clamp(uniform_data.options.w, 0.0, 1.0));
            out_color = shaded;
            out_world_pos = hit.world_pos;
            has_surface = true;
            hit_distance = length(hit.world_pos - ro);
        }
    }

    if (uniform_data.ground_plane.y > 0.5 && abs(rd.y) > 1e-6) {
        let ground_y = uniform_data.ground_plane.x;
        let scene_center = (uniform_data.volume_min.xyz + uniform_data.volume_max.xyz) * 0.5;
        let scene_extent = max(
            max(
                uniform_data.volume_max.x - uniform_data.volume_min.x,
                uniform_data.volume_max.y - uniform_data.volume_min.y,
            ),
            uniform_data.volume_max.z - uniform_data.volume_min.z,
        );
        let ground_radius = max(scene_extent * 0.78, uniform_data.extra.y * 4.0);
        let ground_fade_start = ground_radius * 0.55;
        // One-sided ground: visible from above, transparent from below.
        if (ro.y >= ground_y - 1e-5) {
            let t_ground = (ground_y - ro.y) / rd.y;
            if (t_ground > 0.0) {
                if (!has_surface || t_ground < hit_distance) {
                    let ground_pos = ro + rd * t_ground;
                    let ground_delta_xz = ground_pos.xz - scene_center.xz;
                    let ground_dist = length(ground_delta_xz);
                    if (ground_dist <= ground_radius) {
                    let ground_normal = vec3<f32>(0.0, 1.0, 0.0);
                    let diffuse = max(dot(ground_normal, light_dir), 0.0);
                let shadow_raw = shadow_visibility_point(
                    ground_pos,
                    ground_normal,
                    light_dir,
                    uniform_data.grid_size.xyz,
                    pixel_seed,
                );
                let floor_shadow = max(pow(clamp(shadow_raw, 0.0, 1.0), 1.45), uniform_data.ground_plane.w * 0.75);
                let shadow = mix(1.0, floor_shadow, clamp(uniform_data.ground_plane.z, 0.0, 1.0));
                let ambient = uniform_data.ground_color.w * 0.55;
                let ground_lit = uniform_data.ground_color.xyz * (ambient + diffuse * 0.98 * shadow);
                let edge_fade = smoothstep(ground_fade_start, ground_radius, ground_dist);
                out_color = mix(ground_lit, out_color, edge_fade);
                if (edge_fade < 0.999) {
                    out_world_pos = ground_pos;
                    has_surface = true;
                }
                    }
                }
            }
        }
    }

    if (has_surface) {
        out_color = taa_accumulate(apply_post_process(out_color), out_world_pos);
    } else {
        out_color = apply_post_process(out_color);
    }
    out_color = overlay_blend(out_color, gid.xy);

    textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(out_color, 1.0));
}
"#;

const FULLSCREEN_WGSL: &str = r#"
@group(0) @binding(0)
var rt_color_tex: texture_2d<f32>;

@group(0) @binding(1)
var rt_color_sampler: sampler;

struct VsOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VsOut {
    var out: VsOut;
    if (vertex_index == 0u) {
        out.clip_position = vec4<f32>(-1.0, -3.0, 0.0, 1.0);
        out.uv = vec2<f32>(0.0, 2.0);
    } else if (vertex_index == 1u) {
        out.clip_position = vec4<f32>(-1.0, 1.0, 0.0, 1.0);
        out.uv = vec2<f32>(0.0, 0.0);
    } else {
        out.clip_position = vec4<f32>(3.0, 1.0, 0.0, 1.0);
        out.uv = vec2<f32>(2.0, 0.0);
    }
    return out;
}

@fragment
fn fs_main(inf: VsOut) -> @location(0) vec4<f32> {
    return textureSample(rt_color_tex, rt_color_sampler, inf.uv);
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct RtUniform {
    inv_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    volume_min: [f32; 4],
    volume_max: [f32; 4],
    resolution: [u32; 4],
    grid_size: [u32; 4],
    options: [f32; 4],
    sdf_options: [f32; 4],
    extra: [f32; 4],
    quality: [f32; 4],
    taa: [f32; 4],
    taa_state: [f32; 4],
    macro_grid: [u32; 4],
    perf: [f32; 4],
    ground_plane: [f32; 4],
    ground_color: [f32; 4],
    post_process: [f32; 4],
    lighting: [f32; 4],
    shadow_opts: [f32; 4],
    temporal_opts: [f32; 4],
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: PhysicalSize<u32>,
    render_scale: f32,
    render_size: [u32; 2],
    taa_frame_index: u32,
    frame_counter: u32,
    fps_last_instant: Instant,

    compute_pipeline: wgpu::ComputePipeline,
    compute_layout: wgpu::BindGroupLayout,
    compute_bind_group: wgpu::BindGroup,

    fullscreen_pipeline: wgpu::RenderPipeline,
    fullscreen_layout: wgpu::BindGroupLayout,
    fullscreen_bind_group: wgpu::BindGroup,
    fullscreen_sampler: wgpu::Sampler,

    uniform_buffer: wgpu::Buffer,
    uniform_static: UniformStaticData,
    last_uniform: RtUniform,
    output_texture: wgpu::Texture,
    output_view: wgpu::TextureView,
    volume_occupancy_texture: wgpu::Texture,
    volume_occupancy_view: wgpu::TextureView,
    volume_color_texture: wgpu::Texture,
    volume_color_view: wgpu::TextureView,
    volume_sdf_texture: wgpu::Texture,
    volume_sdf_view: wgpu::TextureView,
    volume_material_texture: wgpu::Texture,
    volume_material_view: wgpu::TextureView,
    volume_macro_texture: wgpu::Texture,
    volume_macro_view: wgpu::TextureView,
    overlay_texture: wgpu::Texture,
    overlay_view: wgpu::TextureView,
    overlay_last_text: String,
    overlay_enabled: bool,
    history_texture: wgpu::Texture,
    history_view: wgpu::TextureView,
    history_sampler: wgpu::Sampler,
    history_valid: bool,
    taa_enabled: bool,
    taa_use_jitter: bool,
    taa_jitter_pixels: f32,
    taa_static_weight: f32,
    taa_motion_weight: f32,
    taa_clamp_range: f32,
    prev_view_proj: Mat4,
    current_view_proj: Mat4,
    last_camera_eye: Option<[f32; 3]>,
    scene_center: [f32; 3],
    scene_extent: f32,
    base_scene_center: [f32; 3],
    base_scene_extent: f32,
    base_voxel_world_size: f32,
    camera_distance: f32,
    smoothed_fps: f32,
    frame_last_instant: Instant,
    brick_edge: u32,
    use_macro_accel: bool,
    sdf_allowed: bool,
    active_lod_level: u32,
    max_lod_level: u32,
    fixed_lod_level: Option<u32>,
    dynamic_lod_enabled: bool,
    lod_cache: Vec<Option<DenseVoxelVolume>>,
    lod_receiver: Option<mpsc::Receiver<LodBuildResult>>,
    base_material_params: Vec<u8>,
    base_occupancy: Vec<u8>,
    base_grid_size: [u32; 3],
}

#[derive(Debug, Clone, Copy)]
struct UniformStaticData {
    volume_min: [f32; 3],
    volume_max: [f32; 3],
    grid_size: [u32; 3],
    max_steps: f32,
    epsilon: f32,
    lod_step: f32,
    use_lighting: f32,
    has_sdf: f32,
    sdf_max_steps: f32,
    sdf_hit_epsilon: f32,
    sdf_min_step: f32,
    sdf_normal_epsilon: f32,
    voxel_world_size: f32,
    shadow_strength: f32,
    ao_strength: f32,
    shadow_steps: f32,
    ao_samples: f32,
    ao_radius: f32,
    shadow_step_world: f32,
    taa_static_weight: f32,
    taa_motion_weight: f32,
    taa_clamp_range: f32,
    macro_size: [u32; 3],
    occ_normal_blend: f32,
    ground_plane: [f32; 4],
    ground_color: [f32; 4],
    post_process: [f32; 4],
    lighting: [f32; 4],
    sdf_refine_steps: f32,
    shadow_opts: [f32; 4],
    temporal_opts: [f32; 4],
}

struct LodBuildResult {
    level: u32,
    volume: DenseVoxelVolume,
}

impl Renderer {
    pub async fn new(window: Arc<Window>, model: &SvxModel) -> Result<Self> {
        let dense = DenseVoxelVolume::from_model(model)
            .map_err(|e| anyhow::anyhow!("dense volume conversion failed: {:?}", e))?;
        let brick_edge = read_env_u32("SVX_RT_BRICK_EDGE", 8).clamp(2, 32);
        let use_macro_accel = !read_env_bool("SVX_RT_DISABLE_MACRO_ACCEL", false);
        let max_lod_level = read_env_u32("SVX_RT_MAX_LOD", 2).clamp(0, 4);
        let dynamic_lod_enabled = read_env_bool("SVX_RT_ENABLE_DYNAMIC_LOD", false);
        let fixed_lod_level = std::env::var("SVX_RT_FIXED_LOD")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .map(|level| level.min(max_lod_level));

        let size = window.inner_size();

        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window)
            .context("failed to create wgpu surface")?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .context("failed to find suitable GPU adapter")?;

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("svxrender-rt-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                },
                None,
            )
            .await
            .context("failed to create wgpu device")?;

        let capabilities = surface.get_capabilities(&adapter);
        let surface_format = capabilities
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(capabilities.formats[0]);
        let present_mode = capabilities
            .present_modes
            .iter()
            .copied()
            .find(|&m| m == wgpu::PresentMode::Fifo)
            .unwrap_or(capabilities.present_modes[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: capabilities.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let render_scale = read_env_f32("SVX_RT_SCALE", 1.0).clamp(0.5, 1.0);
        let render_size = scaled_resolution(config.width, config.height, render_scale);
        let (output_texture, output_view) =
            create_output_target(&device, render_size[0], render_size[1]);
        let (history_texture, history_view) =
            create_history_target(&device, render_size[0], render_size[1]);
        let (overlay_texture, overlay_view) = create_overlay_target(&device);
        let fullscreen_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rt-fullscreen-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let history_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rt-history-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let volume_occupancy_texture = create_volume_texture(
            &device,
            dense.size,
            wgpu::TextureFormat::R8Unorm,
            Some("rt-volume-occupancy"),
        );
        let volume_color_texture = create_volume_texture(
            &device,
            dense.size,
            wgpu::TextureFormat::Rgba8Unorm,
            Some("rt-volume-color"),
        );
        let volume_sdf_texture = create_volume_texture(
            &device,
            dense.size,
            wgpu::TextureFormat::R32Float,
            Some("rt-volume-sdf"),
        );
        let volume_material_texture = create_volume_texture(
            &device,
            dense.size,
            wgpu::TextureFormat::Rgba8Unorm,
            Some("rt-volume-material"),
        );
        let macro_grid = dense
            .build_macro_occupancy(brick_edge)
            .map_err(|e| anyhow::anyhow!("macro occupancy conversion failed: {:?}", e))?;
        let base_material_params =
            build_material_param_volume(model, &dense).context("build material volume failed")?;
        let volume_macro_texture = create_volume_texture(
            &device,
            macro_grid.size,
            wgpu::TextureFormat::R8Unorm,
            Some("rt-volume-macro-occupancy"),
        );
        let volume_occupancy_view =
            volume_occupancy_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let volume_color_view =
            volume_color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let volume_sdf_view =
            volume_sdf_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let volume_material_view =
            volume_material_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let volume_macro_view =
            volume_macro_texture.create_view(&wgpu::TextureViewDescriptor::default());

        upload_volume_data(
            &queue,
            &volume_occupancy_texture,
            &volume_color_texture,
            &volume_sdf_texture,
            &volume_material_texture,
            &volume_macro_texture,
            &dense,
            &base_material_params,
            &macro_grid,
        );

        let mut lod_cache = vec![
            None;
            usize::try_from(max_lod_level)
                .unwrap_or(0)
                .saturating_add(1)
        ];
        lod_cache[0] = Some(dense.clone());
        let lod_receiver = if max_lod_level > 0 {
            let (lod_sender, lod_receiver) = mpsc::channel::<LodBuildResult>();
            let dense_for_thread = dense.clone();
            std::thread::Builder::new()
                .name("svx-rt-lod-builder".to_string())
                .spawn(move || {
                    for level in 1..=max_lod_level {
                        let factor = 1_u32 << level.min(8);
                        let Ok(volume) = dense_for_thread.downsample_lod(factor) else {
                            break;
                        };
                        if lod_sender.send(LodBuildResult { level, volume }).is_err() {
                            break;
                        }
                    }
                })
                .ok();
            Some(lod_receiver)
        } else {
            None
        };

        let force_disable_sdf = read_env_bool("SVX_RT_DISABLE_SDF", false);
        let sdf_enabled = dense.has_sdf && !force_disable_sdf;
        let taa_enabled = !read_env_bool("SVX_RT_DISABLE_TAA", false);
        let taa_use_jitter = read_env_bool("SVX_RT_TAA_JITTER", false);
        let taa_jitter_pixels = read_env_f32("SVX_RT_TAA_JITTER_PX", 0.35).clamp(0.0, 1.25);
        let taa_static_weight = read_env_f32("SVX_RT_TAA_STATIC_WEIGHT", 0.75).clamp(0.0, 0.95);
        let taa_motion_weight = read_env_f32("SVX_RT_TAA_MOTION_WEIGHT", 0.20).clamp(0.0, 0.7);
        let taa_clamp_range = read_env_f32("SVX_RT_TAA_CLAMP", 0.08).clamp(0.01, 0.5);
        let occ_normal_blend = read_env_f32(
            "SVX_RT_OCC_NORMAL_BLEND",
            if sdf_enabled { 0.15 } else { 0.0 },
        )
        .clamp(0.0, 1.0);
        let sdf_refine_steps = read_env_f32("SVX_RT_SDF_REFINE_STEPS", 3.0).clamp(0.0, 6.0);
        let exposure_ev = read_env_f32("SVX_RT_EXPOSURE_EV", -0.3).clamp(-4.0, 4.0);
        let tone_mode = read_env_u32("SVX_RT_TONE_MODE", 1).min(1) as f32;
        let gamma = read_env_f32("SVX_RT_GAMMA", 2.2).clamp(1.0, 3.0);

        let shadow_steps = read_env_u32("SVX_RT_SHADOW_STEPS", 24).clamp(8, 64) as f32;
        let ao_samples = read_env_u32("SVX_RT_AO_SAMPLES", 6).clamp(2, 8) as f32;
        let ao_radius = read_env_f32(
            "SVX_RT_AO_RADIUS",
            (dense.voxel_world_size * 2.4).max(0.004),
        )
        .max(dense.voxel_world_size * 0.75);
        let shadow_strength_default = if sdf_enabled { 0.9 } else { 0.7 };
        let ao_strength_default = if sdf_enabled { 0.8 } else { 0.35 };
        let shadow_strength =
            read_env_f32("SVX_RT_SHADOW_STRENGTH", shadow_strength_default).clamp(0.0, 1.0);
        let ao_strength = read_env_f32("SVX_RT_AO_STRENGTH", ao_strength_default).clamp(0.0, 1.0);
        let ground_y = read_env_f32("SVX_RT_GROUND_Y", dense.min_bound[1]);
        let ground_enabled = !read_env_bool("SVX_RT_DISABLE_GROUND", false);
        let ground_shadow_strength =
            read_env_f32("SVX_RT_GROUND_SHADOW_STRENGTH", 1.0).clamp(0.0, 1.0);
        let ground_min_shadow = read_env_f32("SVX_RT_GROUND_MIN_SHADOW", 0.08).clamp(0.0, 1.0);
        let ground_color = [
            read_env_f32("SVX_RT_GROUND_COLOR_R", 0.25).clamp(0.0, 1.0),
            read_env_f32("SVX_RT_GROUND_COLOR_G", 0.26).clamp(0.0, 1.0),
            read_env_f32("SVX_RT_GROUND_COLOR_B", 0.29).clamp(0.0, 1.0),
            read_env_f32("SVX_RT_GROUND_AMBIENT", 0.20).clamp(0.0, 1.0),
        ];
        let lighting = [
            read_env_f32("SVX_RT_AMBIENT_MIN", 0.07).clamp(0.0, 1.0),
            read_env_f32("SVX_RT_AMBIENT_MAX", 0.30).clamp(0.0, 1.0),
            read_env_f32("SVX_RT_DIFFUSE_SCALE", 1.20).clamp(0.0, 2.0),
            read_env_f32("SVX_RT_SPECULAR_SCALE", 0.34).clamp(0.0, 1.0),
        ];
        let shadow_opts = [
            read_env_f32("SVX_RT_SHADOW_SAMPLES", 6.0).clamp(1.0, 16.0),
            read_env_f32("SVX_RT_SHADOW_SOFTNESS", 0.040).clamp(0.0, 0.45),
            if !read_env_bool("SVX_RT_DISABLE_SHADOW_TEMPORAL_JITTER", false) {
                1.0
            } else {
                0.0
            },
            0.0,
        ];
        let temporal_opts = [
            read_env_f32("SVX_RT_TEMPORAL_REJECT_LOW", 0.03).clamp(0.0, 1.0),
            read_env_f32("SVX_RT_TEMPORAL_REJECT_HIGH", 0.16).clamp(0.0, 1.0),
            read_env_f32("SVX_RT_TEMPORAL_NEIGHBOR_CLAMP", 0.8).clamp(0.0, 1.0),
            0.0,
        ];
        let overlay_enabled = true;

        info!(
            "rt settings: sdf={} taa={} jitter={} render_scale={:.2} shadow_steps={} ao_samples={} ao_radius={:.5} shadow_strength={:.2} ao_strength={:.2} sdf_refine_steps={:.1} exposure_ev={:.2} tone_mode={} gamma={:.2} ground={} macro={} brick_edge={} max_lod={} dynamic_lod={} fixed_lod={:?}",
            sdf_enabled,
            taa_enabled,
            taa_use_jitter,
            render_scale,
            shadow_steps as u32,
            ao_samples as u32,
            ao_radius,
            shadow_strength,
            ao_strength,
            sdf_refine_steps,
            exposure_ev,
            tone_mode as u32,
            gamma,
            ground_enabled,
            use_macro_accel,
            brick_edge,
            max_lod_level,
            dynamic_lod_enabled,
            fixed_lod_level
        );

        let uniform_static = UniformStaticData {
            volume_min: dense.min_bound,
            volume_max: dense.max_bound,
            grid_size: dense.size,
            max_steps: 2048.0,
            epsilon: 1e-4,
            lod_step: 1.0,
            use_lighting: 1.0,
            has_sdf: if sdf_enabled { 1.0 } else { 0.0 },
            sdf_max_steps: 192.0,
            sdf_hit_epsilon: (dense.voxel_world_size * 0.32).max(1e-4),
            sdf_min_step: (dense.voxel_world_size * 0.16).max(1e-4),
            sdf_normal_epsilon: dense.voxel_world_size.max(1e-4),
            voxel_world_size: dense.voxel_world_size,
            shadow_strength,
            ao_strength,
            shadow_steps,
            ao_samples,
            ao_radius,
            shadow_step_world: (dense.voxel_world_size * 0.75).max(0.001),
            taa_static_weight,
            taa_motion_weight,
            taa_clamp_range,
            macro_size: macro_grid.size,
            occ_normal_blend,
            ground_plane: [
                ground_y,
                if ground_enabled { 1.0 } else { 0.0 },
                ground_shadow_strength,
                ground_min_shadow,
            ],
            ground_color,
            post_process: [
                exposure_ev,
                tone_mode,
                gamma,
                if overlay_enabled { 1.0 } else { 0.0 },
            ],
            lighting,
            sdf_refine_steps,
            shadow_opts,
            temporal_opts,
        };

        let uniform = RtUniform {
            inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            prev_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 0.0, 2.0, 0.0],
            volume_min: [
                uniform_static.volume_min[0],
                uniform_static.volume_min[1],
                uniform_static.volume_min[2],
                0.0,
            ],
            volume_max: [
                uniform_static.volume_max[0],
                uniform_static.volume_max[1],
                uniform_static.volume_max[2],
                0.0,
            ],
            resolution: [render_size[0], render_size[1], 0, 0],
            grid_size: [
                uniform_static.grid_size[0],
                uniform_static.grid_size[1],
                uniform_static.grid_size[2],
                0,
            ],
            options: [
                uniform_static.max_steps,
                uniform_static.epsilon,
                uniform_static.lod_step,
                uniform_static.use_lighting,
            ],
            sdf_options: [
                uniform_static.has_sdf,
                uniform_static.sdf_max_steps,
                uniform_static.sdf_hit_epsilon,
                uniform_static.sdf_min_step,
            ],
            extra: [
                uniform_static.sdf_normal_epsilon,
                uniform_static.voxel_world_size,
                uniform_static.shadow_strength,
                uniform_static.ao_strength,
            ],
            quality: [
                uniform_static.shadow_steps,
                uniform_static.ao_samples,
                uniform_static.ao_radius,
                uniform_static.shadow_step_world,
            ],
            taa: [
                if taa_enabled { 1.0 } else { 0.0 },
                uniform_static.taa_static_weight,
                uniform_static.taa_motion_weight,
                uniform_static.taa_clamp_range,
            ],
            taa_state: [0.0, 0.0, 0.0, 0.0],
            macro_grid: [
                uniform_static.macro_size[0],
                uniform_static.macro_size[1],
                uniform_static.macro_size[2],
                brick_edge,
            ],
            perf: [
                if use_macro_accel { 1.0 } else { 0.0 },
                0.0,
                uniform_static.occ_normal_blend,
                uniform_static.sdf_refine_steps,
            ],
            ground_plane: uniform_static.ground_plane,
            ground_color: uniform_static.ground_color,
            post_process: uniform_static.post_process,
            lighting: uniform_static.lighting,
            shadow_opts: uniform_static.shadow_opts,
            temporal_opts: uniform_static.temporal_opts,
        };
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt-uniform-buffer"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-compute-bind-group-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let fullscreen_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-fullscreen-bind-group-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let compute_bind_group = create_compute_bind_group(
            &device,
            &compute_layout,
            &output_view,
            &uniform_buffer,
            &volume_occupancy_view,
            &volume_color_view,
            &volume_sdf_view,
            &volume_material_view,
            &history_view,
            &history_sampler,
            &volume_macro_view,
            &overlay_view,
        );
        let fullscreen_bind_group = create_fullscreen_bind_group(
            &device,
            &fullscreen_layout,
            &output_view,
            &fullscreen_sampler,
        );

        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt-compute-shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(RT_COMPUTE_WGSL)),
        });
        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rt-compute-pipeline-layout"),
                bind_group_layouts: &[&compute_layout],
                push_constant_ranges: &[],
            });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rt-compute-pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: "cs_main",
        });

        let fullscreen_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt-fullscreen-shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(FULLSCREEN_WGSL)),
        });
        let fullscreen_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rt-fullscreen-pipeline-layout"),
                bind_group_layouts: &[&fullscreen_layout],
                push_constant_ranges: &[],
            });
        let fullscreen_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rt-fullscreen-pipeline"),
            layout: Some(&fullscreen_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &fullscreen_shader,
                entry_point: "vs_main",
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &fullscreen_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        });

        let scene_center = [
            (uniform_static.volume_min[0] + uniform_static.volume_max[0]) * 0.5,
            (uniform_static.volume_min[1] + uniform_static.volume_max[1]) * 0.5,
            (uniform_static.volume_min[2] + uniform_static.volume_max[2]) * 0.5,
        ];
        let scene_extent = (uniform_static.volume_max[0] - uniform_static.volume_min[0])
            .max(uniform_static.volume_max[1] - uniform_static.volume_min[1])
            .max(uniform_static.volume_max[2] - uniform_static.volume_min[2])
            .max(uniform_static.voxel_world_size);
        let base_voxel_world_size = dense.voxel_world_size.max(1e-6);
        let base_scene_center = [
            uniform_static.volume_min[0]
                + (dense.size[0].saturating_sub(1) as f32 * base_voxel_world_size) * 0.5,
            uniform_static.volume_min[1]
                + (dense.size[1].saturating_sub(1) as f32 * base_voxel_world_size) * 0.5,
            uniform_static.volume_min[2]
                + (dense.size[2].saturating_sub(1) as f32 * base_voxel_world_size) * 0.5,
        ];
        let base_scene_extent = ((dense.size[0].saturating_sub(1) as f32) * base_voxel_world_size)
            .max((dense.size[1].saturating_sub(1) as f32) * base_voxel_world_size)
            .max((dense.size[2].saturating_sub(1) as f32) * base_voxel_world_size)
            .max(base_voxel_world_size);

        Ok(Self {
            surface,
            device,
            queue,
            config,
            size,
            render_scale,
            render_size,
            taa_frame_index: 0,
            frame_counter: 0,
            fps_last_instant: Instant::now(),
            compute_pipeline,
            compute_layout,
            compute_bind_group,
            fullscreen_pipeline,
            fullscreen_layout,
            fullscreen_bind_group,
            fullscreen_sampler,
            uniform_buffer,
            uniform_static,
            last_uniform: uniform,
            output_texture,
            output_view,
            volume_occupancy_texture,
            volume_occupancy_view,
            volume_color_texture,
            volume_color_view,
            volume_sdf_texture,
            volume_sdf_view,
            volume_material_texture,
            volume_material_view,
            volume_macro_texture,
            volume_macro_view,
            overlay_texture,
            overlay_view,
            overlay_last_text: String::new(),
            overlay_enabled,
            history_texture,
            history_view,
            history_sampler,
            history_valid: false,
            taa_enabled,
            taa_use_jitter,
            taa_jitter_pixels,
            taa_static_weight,
            taa_motion_weight,
            taa_clamp_range,
            prev_view_proj: Mat4::IDENTITY,
            current_view_proj: Mat4::IDENTITY,
            last_camera_eye: None,
            scene_center,
            scene_extent,
            base_scene_center,
            base_scene_extent,
            base_voxel_world_size,
            camera_distance: scene_extent,
            smoothed_fps: 60.0,
            frame_last_instant: Instant::now(),
            brick_edge,
            use_macro_accel,
            sdf_allowed: sdf_enabled,
            active_lod_level: 0,
            max_lod_level,
            fixed_lod_level,
            dynamic_lod_enabled,
            lod_cache,
            lod_receiver,
            base_material_params,
            base_occupancy: dense.occupancy.clone(),
            base_grid_size: dense.size,
        })
    }

    pub fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }

        self.size = new_size;
        self.config.width = new_size.width;
        self.config.height = new_size.height;
        self.render_size =
            scaled_resolution(self.config.width, self.config.height, self.render_scale);
        self.surface.configure(&self.device, &self.config);

        let (output_texture, output_view) =
            create_output_target(&self.device, self.render_size[0], self.render_size[1]);
        let (history_texture, history_view) =
            create_history_target(&self.device, self.render_size[0], self.render_size[1]);
        self.output_texture = output_texture;
        self.output_view = output_view;
        self.history_texture = history_texture;
        self.history_view = history_view;
        self.history_valid = false;
        self.compute_bind_group = create_compute_bind_group(
            &self.device,
            &self.compute_layout,
            &self.output_view,
            &self.uniform_buffer,
            &self.volume_occupancy_view,
            &self.volume_color_view,
            &self.volume_sdf_view,
            &self.volume_material_view,
            &self.history_view,
            &self.history_sampler,
            &self.volume_macro_view,
            &self.overlay_view,
        );
        self.fullscreen_bind_group = create_fullscreen_bind_group(
            &self.device,
            &self.fullscreen_layout,
            &self.output_view,
            &self.fullscreen_sampler,
        );
    }

    pub fn update_camera(&mut self, camera: &OrbitCamera, _camera_near: f32, _camera_far: f32) {
        if self.config.width == 0 || self.config.height == 0 {
            return;
        }

        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let eye = camera.eye_position();
        self.update_camera_overlay(camera);
        let base_view_proj = camera.view_proj(aspect);
        let jitter = if self.taa_enabled && self.taa_use_jitter {
            halton23(self.taa_frame_index)
        } else {
            [0.0, 0.0]
        };
        let jitter_ndc_x =
            (jitter[0] * self.taa_jitter_pixels * 2.0) / self.render_size[0].max(1) as f32;
        let jitter_ndc_y =
            (-jitter[1] * self.taa_jitter_pixels * 2.0) / self.render_size[1].max(1) as f32;
        let jitter_matrix =
            Mat4::from_translation(glam::Vec3::new(jitter_ndc_x, jitter_ndc_y, 0.0));
        let view_proj = jitter_matrix * base_view_proj;
        let inverse = view_proj.inverse();

        let prev_view_proj = if self.history_valid {
            self.current_view_proj
        } else {
            view_proj
        };

        let camera_moving = self
            .last_camera_eye
            .map(|last| {
                let dx = eye.x - last[0];
                let dy = eye.y - last[1];
                let dz = eye.z - last[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
                    > (self.uniform_static.voxel_world_size * 0.02).max(1e-4)
            })
            .unwrap_or(false);
        let cdx = eye.x - self.scene_center[0];
        let cdy = eye.y - self.scene_center[1];
        let cdz = eye.z - self.scene_center[2];
        self.camera_distance = (cdx * cdx + cdy * cdy + cdz * cdz).sqrt();
        let mut post_process = self.uniform_static.post_process;
        post_process[3] = if self.overlay_enabled { 1.0 } else { 0.0 };

        let uniform = RtUniform {
            inv_view_proj: inverse.to_cols_array_2d(),
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            camera_pos: [eye.x, eye.y, eye.z, 0.0],
            volume_min: [
                self.uniform_static.volume_min[0],
                self.uniform_static.volume_min[1],
                self.uniform_static.volume_min[2],
                0.0,
            ],
            volume_max: [
                self.uniform_static.volume_max[0],
                self.uniform_static.volume_max[1],
                self.uniform_static.volume_max[2],
                0.0,
            ],
            resolution: [self.render_size[0], self.render_size[1], 0, 0],
            grid_size: [
                self.uniform_static.grid_size[0],
                self.uniform_static.grid_size[1],
                self.uniform_static.grid_size[2],
                0,
            ],
            options: [
                self.uniform_static.max_steps,
                self.uniform_static.epsilon,
                self.uniform_static.lod_step,
                self.uniform_static.use_lighting,
            ],
            sdf_options: [
                self.uniform_static.has_sdf,
                self.uniform_static.sdf_max_steps,
                self.uniform_static.sdf_hit_epsilon,
                self.uniform_static.sdf_min_step,
            ],
            extra: [
                self.uniform_static.sdf_normal_epsilon,
                self.uniform_static.voxel_world_size,
                self.uniform_static.shadow_strength,
                self.uniform_static.ao_strength,
            ],
            quality: [
                self.uniform_static.shadow_steps,
                self.uniform_static.ao_samples,
                self.uniform_static.ao_radius,
                self.uniform_static.shadow_step_world,
            ],
            taa: [
                if self.taa_enabled { 1.0 } else { 0.0 },
                self.taa_static_weight,
                self.taa_motion_weight,
                self.taa_clamp_range,
            ],
            taa_state: [
                if self.history_valid { 1.0 } else { 0.0 },
                if camera_moving { 1.0 } else { 0.0 },
                self.taa_frame_index as f32,
                0.0,
            ],
            macro_grid: [
                self.uniform_static.macro_size[0],
                self.uniform_static.macro_size[1],
                self.uniform_static.macro_size[2],
                self.brick_edge,
            ],
            perf: [
                if self.use_macro_accel { 1.0 } else { 0.0 },
                self.active_lod_level as f32,
                self.uniform_static.occ_normal_blend,
                self.uniform_static.sdf_refine_steps,
            ],
            ground_plane: self.uniform_static.ground_plane,
            ground_color: self.uniform_static.ground_color,
            post_process,
            lighting: self.uniform_static.lighting,
            shadow_opts: self.uniform_static.shadow_opts,
            temporal_opts: self.uniform_static.temporal_opts,
        };
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniform));
        self.last_uniform = uniform;
        self.prev_view_proj = prev_view_proj;
        self.current_view_proj = view_proj;
        self.last_camera_eye = Some([eye.x, eye.y, eye.z]);
    }

    pub fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        self.poll_lod_build_results();
        self.maybe_switch_lod();

        let frame_now = Instant::now();
        let frame_dt = (frame_now - self.frame_last_instant).as_secs_f32();
        self.frame_last_instant = frame_now;
        if frame_dt > 1e-5 {
            let inst_fps = 1.0 / frame_dt;
            self.smoothed_fps = self.smoothed_fps * 0.9 + inst_fps * 0.1;
        }

        let frame = self.surface.get_current_texture()?;
        let frame_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rt-command-encoder"),
            });

        self.dispatch_compute(&mut encoder);

        encoder.copy_texture_to_texture(
            wgpu::ImageCopyTexture {
                texture: &self.output_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyTexture {
                texture: &self.history_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.render_size[0],
                height: self.render_size[1],
                depth_or_array_layers: 1,
            },
        );

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rt-fullscreen-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.02,
                            g: 0.02,
                            b: 0.03,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.fullscreen_pipeline);
            pass.set_bind_group(0, &self.fullscreen_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit(Some(encoder.finish()));
        frame.present();
        self.history_valid = true;
        self.taa_frame_index = self.taa_frame_index.wrapping_add(1);

        self.frame_counter = self.frame_counter.saturating_add(1);
        let elapsed = self.fps_last_instant.elapsed();
        if elapsed.as_secs_f32() >= 1.0 {
            let fps = self.frame_counter as f32 / elapsed.as_secs_f32();
            info!(
                "rt fps: {:.1} (smooth {:.1}) lod={} grid={}x{}x{} macro={}x{}x{} mem={:.1}MB",
                fps,
                self.smoothed_fps,
                self.active_lod_level,
                self.uniform_static.grid_size[0],
                self.uniform_static.grid_size[1],
                self.uniform_static.grid_size[2],
                self.uniform_static.macro_size[0],
                self.uniform_static.macro_size[1],
                self.uniform_static.macro_size[2],
                self.active_volume_estimated_mb(),
            );
            self.frame_counter = 0;
            self.fps_last_instant = Instant::now();
        }
        Ok(())
    }

    pub fn export_screenshot(&mut self) -> Result<PathBuf> {
        let prev_overlay = self.overlay_enabled;
        self.overlay_enabled = false;
        self.last_uniform.post_process[3] = 0.0;
        self.queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&self.last_uniform),
        );
        let result = (|| -> Result<PathBuf> {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rt-screenshot-encoder"),
                });
            self.dispatch_compute(&mut encoder);

            let bytes_per_pixel = 4_u32;
            let unpadded_bytes_per_row = self.render_size[0].saturating_mul(bytes_per_pixel);
            let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(256).saturating_mul(256);
            let output_buffer_size =
                u64::from(padded_bytes_per_row).saturating_mul(u64::from(self.render_size[1]));

            let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rt-screenshot-readback"),
                size: output_buffer_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            encoder.copy_texture_to_buffer(
                wgpu::ImageCopyTexture {
                    texture: &self.output_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::ImageCopyBuffer {
                    buffer: &output_buffer,
                    layout: wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bytes_per_row),
                        rows_per_image: Some(self.render_size[1]),
                    },
                },
                wgpu::Extent3d {
                    width: self.render_size[0],
                    height: self.render_size[1],
                    depth_or_array_layers: 1,
                },
            );

            self.queue.submit(Some(encoder.finish()));

            let buffer_slice = output_buffer.slice(..);
            let (tx, rx) = mpsc::channel();
            buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv()
                .map_err(|_| anyhow!("failed to receive screenshot map_async result"))?
                .map_err(|err| anyhow!("failed to map screenshot buffer: {err:?}"))?;

            let mapped = buffer_slice.get_mapped_range();
            let mut rgba = vec![
                0_u8;
                usize::try_from(self.render_size[0]).unwrap_or(0)
                    * usize::try_from(self.render_size[1]).unwrap_or(0)
                    * 4
            ];
            let row_len = usize::try_from(unpadded_bytes_per_row).unwrap_or(0);
            let padded_row_len = usize::try_from(padded_bytes_per_row).unwrap_or(0);
            let height = usize::try_from(self.render_size[1]).unwrap_or(0);
            for y in 0..height {
                let src_start = y * padded_row_len;
                let src_end = src_start + row_len;
                let dst_start = y * row_len;
                let dst_end = dst_start + row_len;
                rgba[dst_start..dst_end].copy_from_slice(&mapped[src_start..src_end]);
            }
            drop(mapped);
            output_buffer.unmap();

            let output_dir = PathBuf::from("docs/visual-baseline/results");
            fs::create_dir_all(&output_dir).with_context(|| {
                format!(
                    "failed to create screenshot output directory {}",
                    output_dir.display()
                )
            })?;
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let path = output_dir.join(format!("rt-screenshot-{stamp}.png"));
            write_png_rgba8(&path, self.render_size[0], self.render_size[1], &rgba)?;
            Ok(path)
        })();

        self.overlay_enabled = prev_overlay;
        self.last_uniform.post_process[3] = if self.overlay_enabled { 1.0 } else { 0.0 };
        self.queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&self.last_uniform),
        );
        self.overlay_last_text.clear();

        result
    }

    fn dispatch_compute(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("rt-compute-pass"),
            timestamp_writes: None,
        });
        compute_pass.set_pipeline(&self.compute_pipeline);
        compute_pass.set_bind_group(0, &self.compute_bind_group, &[]);
        let gx = self.render_size[0].div_ceil(8);
        let gy = self.render_size[1].div_ceil(8);
        compute_pass.dispatch_workgroups(gx, gy, 1);
    }

    fn update_camera_overlay(&mut self, camera: &OrbitCamera) {
        let target = camera.target();
        let voxel_world = self.base_voxel_world_size.max(1e-6);
        let delta = target - glam::Vec3::from(self.base_scene_center);
        let forward = camera.forward_direction();
        let right = forward.cross(glam::Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let mv_x = delta.dot(right) / voxel_world;
        let mv_y = delta.dot(up) / voxel_world;
        let mv_z = delta.dot(forward) / voxel_world;
        let mv_zoom = orbit_distance_to_magicavoxel_zoom(camera.distance(), self.base_scene_extent);
        let mv_yaw = camera.yaw_degrees() + MV_YAW_OFFSET_DEGREES;
        let mv_pitch = camera.pitch_degrees();

        let text = format!(
            "X={:.3} Y={:.3} Z={:.3} ZOOM={:.2}\nPITCH={:.2} YAW={:.2} ROLL={:.2} FOV={:.2}\nRES={}X{}",
            mv_x,
            mv_y,
            mv_z,
            mv_zoom,
            mv_pitch,
            mv_yaw,
            0.0_f32,
            camera.fov_degrees(),
            self.config.width,
            self.config.height
        );
        if text == self.overlay_last_text {
            return;
        }

        let pixels = rasterize_overlay_text(&text, RT_OVERLAY_WIDTH, RT_OVERLAY_HEIGHT);
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.overlay_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(RT_OVERLAY_WIDTH * 4),
                rows_per_image: Some(RT_OVERLAY_HEIGHT),
            },
            wgpu::Extent3d {
                width: RT_OVERLAY_WIDTH,
                height: RT_OVERLAY_HEIGHT,
                depth_or_array_layers: 1,
            },
        );
        self.overlay_last_text = text;
    }

    fn poll_lod_build_results(&mut self) {
        let mut disconnected = false;
        if let Some(receiver) = self.lod_receiver.as_ref() {
            loop {
                match receiver.try_recv() {
                    Ok(result) => {
                        let index = result.level as usize;
                        if index < self.lod_cache.len() {
                            let occupied = result.volume.occupied_voxel_count();
                            let mb =
                                result.volume.estimate_memory_bytes() as f64 / (1024.0 * 1024.0);
                            info!(
                                "lod {} ready: grid={}x{}x{} occupied={} est_mem={:.2}MB",
                                result.level,
                                result.volume.size[0],
                                result.volume.size[1],
                                result.volume.size[2],
                                occupied,
                                mb
                            );
                            self.lod_cache[index] = Some(result.volume);
                        }
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected {
            self.lod_receiver = None;
        }
    }

    fn maybe_switch_lod(&mut self) {
        if self.max_lod_level == 0 {
            return;
        }

        let desired = if let Some(fixed) = self.fixed_lod_level {
            fixed.min(self.max_lod_level)
        } else if self.dynamic_lod_enabled {
            self.desired_lod_level()
        } else {
            0
        };

        if desired == self.active_lod_level {
            return;
        }

        let desired_index = desired as usize;
        let Some(volume) = self
            .lod_cache
            .get(desired_index)
            .and_then(|slot| slot.as_ref())
            .cloned()
        else {
            return;
        };

        if let Err(err) = self.apply_lod_volume(desired, &volume) {
            info!("failed to apply lod {desired}: {err:#}");
        }
    }

    fn desired_lod_level(&self) -> u32 {
        let extent = self
            .scene_extent
            .max(self.uniform_static.voxel_world_size.max(1e-4));
        let distance_ratio = self.camera_distance / extent;
        let mut desired = ((distance_ratio - 2.0) / 2.0).floor().max(0.0) as u32;

        if self.smoothed_fps < 30.0 {
            desired = desired.max(1);
        }
        if self.smoothed_fps < 24.0 {
            desired = desired.max(2);
        }
        if self.smoothed_fps < 18.0 {
            desired = desired.max(3);
        }

        desired.min(self.max_lod_level)
    }

    fn apply_lod_volume(&mut self, level: u32, volume: &DenseVoxelVolume) -> Result<()> {
        let macro_grid = volume
            .build_macro_occupancy(self.brick_edge)
            .map_err(|e| anyhow::anyhow!("build macro occupancy failed: {:?}", e))?;

        let occupancy_texture = create_volume_texture(
            &self.device,
            volume.size,
            wgpu::TextureFormat::R8Unorm,
            Some("rt-volume-occupancy"),
        );
        let color_texture = create_volume_texture(
            &self.device,
            volume.size,
            wgpu::TextureFormat::Rgba8Unorm,
            Some("rt-volume-color"),
        );
        let sdf_texture = create_volume_texture(
            &self.device,
            volume.size,
            wgpu::TextureFormat::R32Float,
            Some("rt-volume-sdf"),
        );
        let material_texture = create_volume_texture(
            &self.device,
            volume.size,
            wgpu::TextureFormat::Rgba8Unorm,
            Some("rt-volume-material"),
        );
        let macro_texture = create_volume_texture(
            &self.device,
            macro_grid.size,
            wgpu::TextureFormat::R8Unorm,
            Some("rt-volume-macro-occupancy"),
        );
        let material_params =
            material_params_for_lod(
                &self.base_material_params,
                &self.base_occupancy,
                self.base_grid_size,
                volume.size,
            )
            .context("build lod material params failed")?;

        upload_volume_data(
            &self.queue,
            &occupancy_texture,
            &color_texture,
            &sdf_texture,
            &material_texture,
            &macro_texture,
            volume,
            &material_params,
            &macro_grid,
        );

        let occupancy_view = occupancy_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sdf_view = sdf_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let material_view = material_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let macro_view = macro_texture.create_view(&wgpu::TextureViewDescriptor::default());

        self.volume_occupancy_texture = occupancy_texture;
        self.volume_occupancy_view = occupancy_view;
        self.volume_color_texture = color_texture;
        self.volume_color_view = color_view;
        self.volume_sdf_texture = sdf_texture;
        self.volume_sdf_view = sdf_view;
        self.volume_material_texture = material_texture;
        self.volume_material_view = material_view;
        self.volume_macro_texture = macro_texture;
        self.volume_macro_view = macro_view;

        self.uniform_static.grid_size = volume.size;
        self.uniform_static.voxel_world_size = volume.voxel_world_size.max(1e-6);
        self.uniform_static.has_sdf = if self.sdf_allowed && volume.has_sdf {
            1.0
        } else {
            0.0
        };
        self.uniform_static.sdf_hit_epsilon =
            (self.uniform_static.voxel_world_size * 0.32).max(1e-4);
        self.uniform_static.sdf_min_step = (self.uniform_static.voxel_world_size * 0.16).max(1e-4);
        self.uniform_static.sdf_normal_epsilon = self.uniform_static.voxel_world_size.max(1e-4);
        self.uniform_static.shadow_step_world =
            (self.uniform_static.voxel_world_size * 0.75).max(0.001);
        self.uniform_static.ao_radius = self
            .uniform_static
            .ao_radius
            .max(self.uniform_static.voxel_world_size * 0.75);
        self.uniform_static.macro_size = macro_grid.size;

        self.active_lod_level = level;
        self.last_uniform.grid_size = [
            self.uniform_static.grid_size[0],
            self.uniform_static.grid_size[1],
            self.uniform_static.grid_size[2],
            0,
        ];
        self.last_uniform.sdf_options[0] = self.uniform_static.has_sdf;
        self.last_uniform.sdf_options[2] = self.uniform_static.sdf_hit_epsilon;
        self.last_uniform.sdf_options[3] = self.uniform_static.sdf_min_step;
        self.last_uniform.extra[0] = self.uniform_static.sdf_normal_epsilon;
        self.last_uniform.extra[1] = self.uniform_static.voxel_world_size;
        self.last_uniform.quality[2] = self.uniform_static.ao_radius;
        self.last_uniform.quality[3] = self.uniform_static.shadow_step_world;
        self.last_uniform.macro_grid = [
            self.uniform_static.macro_size[0],
            self.uniform_static.macro_size[1],
            self.uniform_static.macro_size[2],
            self.brick_edge,
        ];
        self.last_uniform.perf[0] = if self.use_macro_accel { 1.0 } else { 0.0 };
        self.last_uniform.perf[1] = self.active_lod_level as f32;
        self.last_uniform.perf[2] = self.uniform_static.occ_normal_blend;
        self.last_uniform.perf[3] = self.uniform_static.sdf_refine_steps;
        self.queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&self.last_uniform),
        );

        self.compute_bind_group = create_compute_bind_group(
            &self.device,
            &self.compute_layout,
            &self.output_view,
            &self.uniform_buffer,
            &self.volume_occupancy_view,
            &self.volume_color_view,
            &self.volume_sdf_view,
            &self.volume_material_view,
            &self.history_view,
            &self.history_sampler,
            &self.volume_macro_view,
            &self.overlay_view,
        );
        self.history_valid = false;

        let occupied = volume.occupied_voxel_count();
        let ratio = occupied as f64
            / (u64::from(volume.size[0]) * u64::from(volume.size[1]) * u64::from(volume.size[2]))
                .max(1) as f64;
        info!(
            "switched to lod={} grid={}x{}x{} occupied_ratio={:.3} macro={}x{}x{} est_mem={:.2}MB",
            level,
            volume.size[0],
            volume.size[1],
            volume.size[2],
            ratio,
            macro_grid.size[0],
            macro_grid.size[1],
            macro_grid.size[2],
            volume.estimate_memory_bytes() as f64 / (1024.0 * 1024.0),
        );
        Ok(())
    }

    fn active_volume_estimated_mb(&self) -> f64 {
        let grid = self.uniform_static.grid_size;
        let voxels = u64::from(grid[0]) * u64::from(grid[1]) * u64::from(grid[2]);
        let bytes = voxels.saturating_mul(1 + 4 + 4);
        bytes as f64 / (1024.0 * 1024.0)
    }
}

fn rasterize_overlay_text(text: &str, width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut pixels = vec![0_u8; w * h * 4];

    for y in 0..h.min(96) {
        for x in 0..w.min(420) {
            let idx = (y * w + x) * 4;
            pixels[idx] = 10;
            pixels[idx + 1] = 12;
            pixels[idx + 2] = 16;
            pixels[idx + 3] = 170;
        }
    }

    let scale = RT_OVERLAY_FONT_SCALE as i32;
    let mut pen_y = 8_i32;
    for line in text.lines() {
        let mut pen_x = 8_i32;
        for ch in line.chars() {
            draw_glyph_5x7(
                &mut pixels,
                w,
                h,
                pen_x,
                pen_y,
                scale,
                ch.to_ascii_uppercase(),
                [240, 244, 255, 255],
            );
            pen_x += 6 * scale;
            if pen_x >= width as i32 - 8 {
                break;
            }
        }
        pen_y += 9 * scale;
        if pen_y >= height as i32 - 8 {
            break;
        }
    }
    pixels
}

fn draw_glyph_5x7(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    x0: i32,
    y0: i32,
    scale: i32,
    ch: char,
    color: [u8; 4],
) {
    let glyph = glyph_5x7(ch);
    for (row, mask) in glyph.iter().enumerate() {
        for col in 0..5_i32 {
            let bit = 1_u8 << (4 - col as u8);
            if (mask & bit) == 0 {
                continue;
            }
            for sy in 0..scale {
                for sx in 0..scale {
                    let px = x0 + col * scale + sx;
                    let py = y0 + row as i32 * scale + sy;
                    if px < 0 || py < 0 || px >= width as i32 || py >= height as i32 {
                        continue;
                    }
                    let idx = (py as usize * width + px as usize) * 4;
                    pixels[idx] = color[0];
                    pixels[idx + 1] = color[1];
                    pixels[idx + 2] = color[2];
                    pixels[idx + 3] = color[3];
                }
            }
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b11111,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b00001, 0b00001, 0b11110,
        ],
        '6' => [
            0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00110,
        ],
        '-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        '=' => [
            0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        ':' => [
            0b00000, 0b00110, 0b00110, 0b00000, 0b00110, 0b00110, 0b00000,
        ],
        ' ' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000,
        ],
        _ => [
            0b11111, 0b10001, 0b00110, 0b00100, 0b00110, 0b10001, 0b11111,
        ],
    }
}

fn create_output_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rt-output-texture"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_history_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rt-history-texture"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_overlay_target(device: &wgpu::Device) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rt-overlay-texture"),
        size: wgpu::Extent3d {
            width: RT_OVERLAY_WIDTH,
            height: RT_OVERLAY_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_volume_texture(
    device: &wgpu::Device,
    size: [u32; 3],
    format: wgpu::TextureFormat,
    label: Option<&str>,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label,
        size: wgpu::Extent3d {
            width: size[0].max(1),
            height: size[1].max(1),
            depth_or_array_layers: size[2].max(1),
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn upload_volume_data(
    queue: &wgpu::Queue,
    occupancy_texture: &wgpu::Texture,
    color_texture: &wgpu::Texture,
    sdf_texture: &wgpu::Texture,
    material_texture: &wgpu::Texture,
    macro_texture: &wgpu::Texture,
    dense: &DenseVoxelVolume,
    material_params: &[u8],
    macro_grid: &crate::volume::MacroOccupancyGrid,
) {
    let extent = wgpu::Extent3d {
        width: dense.size[0],
        height: dense.size[1],
        depth_or_array_layers: dense.size[2],
    };

    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: occupancy_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &dense.occupancy,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(dense.size[0]),
            rows_per_image: Some(dense.size[1]),
        },
        extent,
    );

    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: color_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &dense.colors,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(dense.size[0] * 4),
            rows_per_image: Some(dense.size[1]),
        },
        extent,
    );

    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: sdf_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&dense.sdf),
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(dense.size[0] * 4),
            rows_per_image: Some(dense.size[1]),
        },
        extent,
    );

    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: material_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        material_params,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(dense.size[0] * 4),
            rows_per_image: Some(dense.size[1]),
        },
        extent,
    );

    let macro_extent = wgpu::Extent3d {
        width: macro_grid.size[0],
        height: macro_grid.size[1],
        depth_or_array_layers: macro_grid.size[2],
    };
    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: macro_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &macro_grid.occupancy,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(macro_grid.size[0]),
            rows_per_image: Some(macro_grid.size[1]),
        },
        macro_extent,
    );
}

fn build_material_param_volume(model: &SvxModel, dense: &DenseVoxelVolume) -> Result<Vec<u8>> {
    let voxel_count = dense.occupancy.len();
    let mut out = vec![0_u8; voxel_count.saturating_mul(4)];

    for voxel in &model.voxels {
        if voxel.pos[0] >= dense.size[0] || voxel.pos[1] >= dense.size[1] || voxel.pos[2] >= dense.size[2] {
            continue;
        }
        let idx = flatten_index_u32(dense.size, voxel.pos)?;
        let params = voxel
            .mat
            .as_deref()
            .and_then(|name| model.materials.get(name))
            .map(material_to_params)
            .unwrap_or(MaterialParams {
                roughness: 0.55,
                metallic: 0.0,
                f0: 0.04,
                emissive_strength: 0.0,
            });
        write_material_params_rgba(&mut out, idx, params);
    }

    // Fill any occupied voxel that did not get explicit material with defaults.
    for (idx, &occ) in dense.occupancy.iter().enumerate() {
        if occ == 0 {
            continue;
        }
        let base = idx.saturating_mul(4);
        if out[base] == 0 && out[base + 1] == 0 && out[base + 2] == 0 && out[base + 3] == 0 {
            write_material_params_rgba(
                &mut out,
                idx,
                MaterialParams {
                    roughness: 0.58,
                    metallic: 0.0,
                    f0: 0.04,
                    emissive_strength: 0.0,
                },
            );
        }
    }

    Ok(out)
}

fn material_params_for_lod(
    base_params: &[u8],
    base_occupancy: &[u8],
    base_size: [u32; 3],
    target_size: [u32; 3],
) -> Result<Vec<u8>> {
    let base_voxels = usize::try_from(u64::from(base_size[0]) * u64::from(base_size[1]) * u64::from(base_size[2]))
        .map_err(|_| anyhow!("base material volume size overflow"))?;
    if base_params.len() != base_voxels.saturating_mul(4) || base_occupancy.len() != base_voxels {
        return Err(anyhow!("base material/occupancy buffer size mismatch"));
    }

    let target_voxels = usize::try_from(
        u64::from(target_size[0]) * u64::from(target_size[1]) * u64::from(target_size[2]),
    )
    .map_err(|_| anyhow!("target material volume size overflow"))?;
    let mut out = vec![0_u8; target_voxels.saturating_mul(4)];

    for tz in 0..target_size[2] {
        let z0 = (u64::from(tz) * u64::from(base_size[2]) / u64::from(target_size[2])) as u32;
        let z1 = (((u64::from(tz + 1) * u64::from(base_size[2])) / u64::from(target_size[2])) as u32)
            .max(z0.saturating_add(1))
            .min(base_size[2]);
        for ty in 0..target_size[1] {
            let y0 = (u64::from(ty) * u64::from(base_size[1]) / u64::from(target_size[1])) as u32;
            let y1 = (((u64::from(ty + 1) * u64::from(base_size[1])) / u64::from(target_size[1])) as u32)
                .max(y0.saturating_add(1))
                .min(base_size[1]);
            for tx in 0..target_size[0] {
                let x0 = (u64::from(tx) * u64::from(base_size[0]) / u64::from(target_size[0])) as u32;
                let x1 = (((u64::from(tx + 1) * u64::from(base_size[0])) / u64::from(target_size[0])) as u32)
                    .max(x0.saturating_add(1))
                    .min(base_size[0]);

                let mut sum = [0_u64; 4];
                let mut count = 0_u64;
                for z in z0..z1 {
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let src_idx = flatten_index_u32(base_size, [x, y, z])?;
                            if base_occupancy[src_idx] == 0 {
                                continue;
                            }
                            let base = src_idx.saturating_mul(4);
                            sum[0] += u64::from(base_params[base]);
                            sum[1] += u64::from(base_params[base + 1]);
                            sum[2] += u64::from(base_params[base + 2]);
                            sum[3] += u64::from(base_params[base + 3]);
                            count += 1;
                        }
                    }
                }

                let dst_idx = flatten_index_u32(target_size, [tx, ty, tz])?;
                let dst_base = dst_idx.saturating_mul(4);
                if count > 0 {
                    out[dst_base] = (sum[0] / count) as u8;
                    out[dst_base + 1] = (sum[1] / count) as u8;
                    out[dst_base + 2] = (sum[2] / count) as u8;
                    out[dst_base + 3] = (sum[3] / count) as u8;
                } else {
                    out[dst_base] = (0.58_f32 * 255.0) as u8;
                    out[dst_base + 1] = 0;
                    out[dst_base + 2] = (0.04_f32 * 255.0) as u8;
                    out[dst_base + 3] = 0;
                }
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct MaterialParams {
    roughness: f32,
    metallic: f32,
    f0: f32,
    emissive_strength: f32,
}

fn material_to_params(material: &crate::svx::MaterialDef) -> MaterialParams {
    let roughness = material.roughness.unwrap_or(0.55).clamp(0.04, 1.0);
    let metallic = material.metallic.unwrap_or(0.0).clamp(0.0, 1.0);
    let ior_f0 = material.ior.map(|ior| {
        let i = ior.clamp(1.0, 2.5);
        let r = (i - 1.0) / (i + 1.0);
        (r * r).clamp(0.0, 1.0)
    });
    let f0 = material
        .specular
        .or(ior_f0)
        .unwrap_or(0.04)
        .clamp(0.0, 1.0);
    let emissive_strength = material
        .emissive
        .map(|e| (e[0].max(e[1]).max(e[2])).clamp(0.0, 4.0))
        .unwrap_or(0.0);
    MaterialParams {
        roughness,
        metallic,
        f0,
        emissive_strength,
    }
}

fn write_material_params_rgba(buf: &mut [u8], voxel_index: usize, params: MaterialParams) {
    let base = voxel_index.saturating_mul(4);
    if base + 3 >= buf.len() {
        return;
    }
    buf[base] = (params.roughness.clamp(0.0, 1.0) * 255.0) as u8;
    buf[base + 1] = (params.metallic.clamp(0.0, 1.0) * 255.0) as u8;
    buf[base + 2] = (params.f0.clamp(0.0, 1.0) * 255.0) as u8;
    buf[base + 3] = ((params.emissive_strength / 4.0).clamp(0.0, 1.0) * 255.0) as u8;
}

fn flatten_index_u32(size: [u32; 3], pos: [u32; 3]) -> Result<usize> {
    let sx = u64::from(size[0]);
    let sy = u64::from(size[1]);
    let idx = u64::from(pos[0]) + u64::from(pos[1]) * sx + u64::from(pos[2]) * sx * sy;
    usize::try_from(idx).map_err(|_| anyhow!("voxel index overflow"))
}

fn create_compute_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    output_view: &wgpu::TextureView,
    uniform_buffer: &wgpu::Buffer,
    volume_occupancy_view: &wgpu::TextureView,
    volume_color_view: &wgpu::TextureView,
    volume_sdf_view: &wgpu::TextureView,
    volume_material_view: &wgpu::TextureView,
    history_view: &wgpu::TextureView,
    history_sampler: &wgpu::Sampler,
    volume_macro_view: &wgpu::TextureView,
    overlay_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rt-compute-bind-group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(output_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(volume_occupancy_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(volume_color_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(volume_sdf_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(volume_material_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(history_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::Sampler(history_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(volume_macro_view),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(overlay_view),
            },
        ],
    })
}

fn create_fullscreen_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    output_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rt-fullscreen-bind-group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(output_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn write_png_rgba8(path: &PathBuf, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    let expected_len = usize::try_from(width)
        .unwrap_or(0)
        .saturating_mul(usize::try_from(height).unwrap_or(0))
        .saturating_mul(4);
    if rgba.len() != expected_len {
        return Err(anyhow!(
            "invalid rgba buffer size: expected {}, got {}",
            expected_len,
            rgba.len()
        ));
    }

    let file = fs::File::create(path)
        .with_context(|| format!("failed to create screenshot file {}", path.display()))?;
    let writer = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder
        .write_header()
        .context("failed to write png header for screenshot")?;
    png_writer
        .write_image_data(rgba)
        .context("failed to write png image data for screenshot")?;
    Ok(())
}

fn scaled_resolution(width: u32, height: u32, scale: f32) -> [u32; 2] {
    let w = (width as f32 * scale).round() as u32;
    let h = (height as f32 * scale).round() as u32;
    [w.max(1), h.max(1)]
}

fn read_env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(value) => {
            let normalized = value.trim().to_ascii_lowercase();
            normalized == "1" || normalized == "true" || normalized == "yes" || normalized == "on"
        }
        Err(_) => default,
    }
}

fn read_env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<f32>().ok())
        .unwrap_or(default)
}

fn read_env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok())
        .unwrap_or(default)
}

fn orbit_distance_to_magicavoxel_zoom(distance: f32, scene_extent: f32) -> f32 {
    let extent = scene_extent.max(1e-6);
    (extent * MV_ZOOM_DISTANCE_FACTOR / distance.max(1e-6)).clamp(0.0, 9999.0)
}

fn halton23(index: u32) -> [f32; 2] {
    let i = index.wrapping_add(1);
    [halton(i, 2) - 0.5, halton(i, 3) - 0.5]
}

fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0_f32;
    let mut r = 0.0_f32;
    let b = base as f32;
    while index > 0 {
        f /= b;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}
