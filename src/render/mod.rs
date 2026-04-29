mod pipeline;
mod rt_pipeline;

use std::{path::PathBuf, sync::Arc};

use anyhow::Result;
use winit::{dpi::PhysicalSize, window::Window};

use crate::{camera::OrbitCamera, svx::SvxModel};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderBackend {
    Rt,
    Raster,
}

impl RenderBackend {
    pub fn from_str(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "rt" | "compute" => Some(Self::Rt),
            "raster" | "mesh" => Some(Self::Raster),
            _ => None,
        }
    }
}

impl Default for RenderBackend {
    fn default() -> Self {
        Self::Rt
    }
}

pub struct Renderer {
    inner: RendererInner,
}

enum RendererInner {
    Rt(rt_pipeline::Renderer),
    Raster(pipeline::Renderer),
}

impl Renderer {
    pub async fn new(
        window: Arc<Window>,
        model: &SvxModel,
        backend: RenderBackend,
    ) -> Result<Self> {
        let inner = match backend {
            RenderBackend::Rt => {
                RendererInner::Rt(rt_pipeline::Renderer::new(window, model).await?)
            }
            RenderBackend::Raster => {
                RendererInner::Raster(pipeline::Renderer::new(window, model).await?)
            }
        };

        Ok(Self { inner })
    }

    pub fn resize(&mut self, new_size: PhysicalSize<u32>) {
        match &mut self.inner {
            RendererInner::Rt(renderer) => renderer.resize(new_size),
            RendererInner::Raster(renderer) => renderer.resize(new_size),
        }
    }

    pub fn update_camera(&mut self, camera: &OrbitCamera, camera_near: f32, camera_far: f32) {
        match &mut self.inner {
            RendererInner::Rt(renderer) => renderer.update_camera(camera, camera_near, camera_far),
            RendererInner::Raster(renderer) => {
                renderer.update_camera(camera, camera_near, camera_far)
            }
        }
    }

    pub fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        match &mut self.inner {
            RendererInner::Rt(renderer) => renderer.render(),
            RendererInner::Raster(renderer) => renderer.render(),
        }
    }

    pub fn export_screenshot(&mut self) -> Result<PathBuf> {
        match &mut self.inner {
            RendererInner::Rt(renderer) => renderer.export_screenshot(),
            RendererInner::Raster(_) => {
                anyhow::bail!("screenshot export is currently supported in rt backend only")
            }
        }
    }
}
