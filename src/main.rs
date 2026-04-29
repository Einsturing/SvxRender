mod app;
mod camera;
mod input;
mod mesh;
mod render;
mod svx;
mod volume;

use std::{path::PathBuf, sync::Arc};

use anyhow::{anyhow, Result};
use app::App;
use log::{error, warn};
use render::RenderBackend;
use winit::{
    dpi::PhysicalSize,
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoop},
    window::WindowBuilder,
};

fn main() -> Result<()> {
    env_logger::init();

    let (model_path, backend) = parse_cli_args()?;

    let event_loop = EventLoop::new()?;
    let window = Arc::new(
        WindowBuilder::new()
            .with_title("SvxRender - wgpu Preview")
            .with_resizable(true)
            .with_inner_size(PhysicalSize::new(960, 800))
            .build(&event_loop)?,
    );
    let mut app = pollster::block_on(App::new(window.clone(), model_path, backend))?;

    event_loop.run(move |event, event_loop_window_target| {
        event_loop_window_target.set_control_flow(ControlFlow::Poll);

        match event {
            Event::WindowEvent { event, window_id } if window_id == window.id() => match event {
                WindowEvent::CloseRequested => event_loop_window_target.exit(),
                WindowEvent::Resized(size) => app.resize(size),
                WindowEvent::RedrawRequested => {
                    if let Err(err) = app.render() {
                        match err {
                            wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated => {
                                app.resize(window.inner_size());
                            }
                            wgpu::SurfaceError::OutOfMemory => {
                                error!("surface out of memory, exiting");
                                event_loop_window_target.exit();
                            }
                            wgpu::SurfaceError::Timeout => {
                                warn!("surface timeout, skipping frame");
                            }
                        }
                    }
                }
                _ => {
                    if app.handle_window_event(&event) {
                        event_loop_window_target.exit();
                    }
                }
            },
            Event::AboutToWait => {
                window.request_redraw();
            }
            _ => {}
        }
    })?;

    Ok(())
}

fn parse_cli_args() -> Result<(PathBuf, RenderBackend)> {
    let mut model_path: Option<PathBuf> = None;
    let mut backend = RenderBackend::default();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--backend" => {
                let value = args
                    .next()
                    .ok_or_else(|| anyhow!("missing value for --backend (expected: rt|raster)"))?;
                backend = RenderBackend::from_str(&value).ok_or_else(|| {
                    anyhow!("unsupported backend '{value}' (expected: rt|raster)")
                })?;
            }
            "--rt" => backend = RenderBackend::Rt,
            "--raster" => backend = RenderBackend::Raster,
            _ if arg.starts_with('-') => {
                return Err(anyhow!("unsupported argument '{arg}'"));
            }
            _ => {
                model_path = Some(PathBuf::from(arg));
            }
        }
    }

    let model_path = model_path.unwrap_or_else(|| PathBuf::from("assets/models/basketball.svxlod"));
    Ok((model_path, backend))
}
