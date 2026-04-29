use std::{path::PathBuf, sync::Arc};

use anyhow::{anyhow, Context, Result};
use glam::Vec3;
use log::{error, info};
use winit::{dpi::PhysicalSize, event::WindowEvent, window::Window};

use crate::{
    camera::OrbitCamera,
    input::InputController,
    render::{RenderBackend, Renderer},
    svx::{load_svx_from_path, SvxModel},
};

pub struct App {
    renderer: Renderer,
    camera: OrbitCamera,
    camera_near: f32,
    camera_far: f32,
    input: InputController,
}

impl App {
    pub async fn new(
        window: Arc<Window>,
        model_path: PathBuf,
        backend: RenderBackend,
    ) -> Result<Self> {
        let model = load_svx_from_path(&model_path)
            .map_err(|e| anyhow!("failed to parse {:?}: {:?}", model_path, e))?;
        let (volume_min, volume_max) = volume_bounds(&model);
        let extent = volume_max - volume_min;
        let max_dim = extent.max_element().max(1.0);
        let scene_extent_for_mv = extent
            .max_element()
            .max(model.dimensions.voxel_size.max(1e-6));
        let target = (volume_min + volume_max) * 0.5;

        let mut camera = OrbitCamera::new(target, (max_dim * 2.2).max(2.0));
        let camera_near = 0.01;
        let camera_far = (max_dim * 8.0).max(100.0);
        camera.set_clip_planes(camera_near, camera_far);
        if matches!(backend, RenderBackend::Rt) {
            let mv_x = 0.0_f32;
            let mv_y = 0.0_f32;
            let mv_z = 4.0_f32;
            let mv_zoom = 27.42_f32;
            let mv_yaw = -25.0_f32;
            let mv_pitch = -15.0_f32;
            let internal_yaw = mv_yaw - 90.0;
            let orbit_distance = magicavoxel_zoom_to_orbit_distance(mv_zoom, scene_extent_for_mv);
            let offset_unit = model.dimensions.voxel_size.max(1e-6);
            let (sin_yaw, cos_yaw) = internal_yaw.to_radians().sin_cos();
            let (sin_pitch, cos_pitch) = mv_pitch.to_radians().sin_cos();
            let forward =
                Vec3::new(cos_pitch * cos_yaw, sin_pitch, cos_pitch * sin_yaw).normalize_or_zero();
            let right = forward.cross(Vec3::Y).normalize_or_zero();
            let up = right.cross(forward).normalize_or_zero();
            let mv_offset_world = (right * mv_x + up * mv_y + forward * mv_z) * offset_unit;

            camera.set_target(target + mv_offset_world);
            camera.set_distance(orbit_distance);
            camera.set_yaw_pitch_degrees(internal_yaw, mv_pitch);
            camera.set_fov_degrees(35.0);
            camera.commit_current_as_initial();
        }

        let mut renderer = Renderer::new(window, &model, backend)
            .await
            .context("failed to initialize renderer")?;
        renderer.update_camera(&camera, camera_near, camera_far);

        Ok(Self {
            renderer,
            camera,
            camera_near,
            camera_far,
            input: InputController::default(),
        })
    }

    pub fn handle_window_event(&mut self, event: &WindowEvent) -> bool {
        let outcome = self.input.process_window_event(event, &mut self.camera);
        if outcome.camera_changed {
            self.renderer
                .update_camera(&self.camera, self.camera_near, self.camera_far);
        }
        if outcome.screenshot_requested {
            self.renderer
                .update_camera(&self.camera, self.camera_near, self.camera_far);
            match self.renderer.export_screenshot() {
                Ok(path) => {
                    println!("[SvxRender] screenshot exported: {}", path.display());
                    info!("screenshot exported: {}", path.display());
                }
                Err(err) => {
                    eprintln!("[SvxRender] failed to export screenshot: {err:#}");
                    error!("failed to export screenshot: {err:#}");
                }
            }
        }
        outcome.exit_requested
    }

    pub fn resize(&mut self, new_size: PhysicalSize<u32>) {
        self.renderer.resize(new_size);
        self.renderer
            .update_camera(&self.camera, self.camera_near, self.camera_far);
    }

    pub fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        self.renderer
            .update_camera(&self.camera, self.camera_near, self.camera_far);
        self.renderer.render()
    }
}

fn volume_bounds(model: &SvxModel) -> (Vec3, Vec3) {
    let voxel_size = model.dimensions.voxel_size.max(1e-4);
    let min_bound = model.dimensions.min_bound.unwrap_or([0.0, 0.0, 0.0]);
    let min = Vec3::from(min_bound);
    let default_max = Vec3::new(
        min.x + model.dimensions.width as f32 * voxel_size,
        min.y + model.dimensions.height as f32 * voxel_size,
        min.z + model.dimensions.depth as f32 * voxel_size,
    );

    let mut max = model
        .dimensions
        .max_bound
        .map(Vec3::from)
        .unwrap_or(default_max);
    if max.x <= min.x || max.y <= min.y || max.z <= min.z {
        max = default_max;
    }

    (min, max)
}

fn magicavoxel_zoom_to_orbit_distance(zoom: f32, scene_extent: f32) -> f32 {
    let extent = scene_extent.max(1e-4);
    (extent * 120.0 / zoom.max(1.0)).clamp(extent * 0.2, extent * 20.0)
}
