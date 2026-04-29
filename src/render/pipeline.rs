use std::{borrow::Cow, mem, sync::Arc};

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use log::info;
use wgpu::util::DeviceExt;
use winit::{dpi::PhysicalSize, window::Window};

use crate::{
    camera::OrbitCamera,
    mesh::{generate_visible_face_mesh, MeshVertex},
    svx::SvxModel,
};

const MESH_WGSL: &str = r#"
struct CameraUniform {
    view_proj: mat4x4<f32>,
    light_dir: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec3<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip_position = camera.view_proj * vec4<f32>(v.position, 1.0);
    out.normal = normalize(v.normal);
    out.color = v.color;
    return out;
}

@fragment
fn fs_main(inf: VertexOut) -> @location(0) vec4<f32> {
    let n = normalize(inf.normal);
    let l = normalize(camera.light_dir.xyz);
    let ndotl = max(dot(n, l), 0.0);

    let ambient = 0.22;
    let diffuse = 0.78 * ndotl;
    let lit = inf.color * (ambient + diffuse);
    let color = lit / (lit + vec3<f32>(1.0));

    return vec4<f32>(color, 1.0);
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    light_dir: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuVertex {
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: PhysicalSize<u32>,

    pipeline: wgpu::RenderPipeline,
    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,

    draw_chunks: Vec<DrawChunk>,

    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
}

struct DrawChunk {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

struct CpuChunk {
    vertices: Vec<GpuVertex>,
    indices: Vec<u32>,
}

impl Renderer {
    pub async fn new(window: Arc<Window>, model: &SvxModel) -> Result<Self> {
        let mesh = generate_visible_face_mesh(model);
        let voxel_size = model.dimensions.voxel_size.max(1e-4);
        let min_bound = model.dimensions.min_bound.unwrap_or([0.0, 0.0, 0.0]);
        let vertices: Vec<GpuVertex> = mesh
            .vertices
            .iter()
            .map(|v| mesh_vertex_to_gpu(v, voxel_size, min_bound))
            .collect();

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
                    label: Some("svxrender-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                },
                None,
            )
            .await
            .context("failed to create wgpu device")?;
        let max_buffer_size = device.limits().max_buffer_size;

        let capabilities = surface.get_capabilities(&adapter);
        let format = capabilities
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
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: capabilities.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera-bind-group-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let camera_uniform = CameraUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            light_dir: [0.45, 0.78, 0.43, 0.0],
        };
        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera-buffer"),
            contents: bytemuck::bytes_of(&camera_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera-bind-group"),
            layout: &camera_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mesh-shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(MESH_WGSL)),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh-pipeline-layout"),
            bind_group_layouts: &[&camera_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 24,
                            shader_location: 2,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                    ],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24Plus,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        });

        let cpu_chunks = split_mesh_into_cpu_chunks(&vertices, max_buffer_size)?;
        let mut draw_chunks = Vec::with_capacity(cpu_chunks.len());
        for (chunk_index, chunk) in cpu_chunks.into_iter().enumerate() {
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh-vertex-buffer"),
                contents: bytemuck::cast_slice(&chunk.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh-index-buffer"),
                contents: bytemuck::cast_slice(&chunk.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            draw_chunks.push(DrawChunk {
                vertex_buffer,
                index_buffer,
                index_count: chunk.indices.len() as u32,
            });

            if chunk_index == 0 {
                info!(
                    "raster chunking: max_buffer_size={} MB, first chunk vertices={}, indices={}",
                    (max_buffer_size as f64 / (1024.0 * 1024.0)).round() as u64,
                    chunk.vertices.len(),
                    chunk.indices.len()
                );
            }
        }
        info!(
            "raster mesh prepared: vertices={} indices={} chunks={}",
            vertices.len(),
            mesh.indices.len(),
            draw_chunks.len()
        );

        let (depth_texture, depth_view) = create_depth_target(&device, config.width, config.height);

        Ok(Self {
            surface,
            device,
            queue,
            config,
            size,
            pipeline,
            camera_buffer,
            camera_bind_group,
            draw_chunks,
            depth_texture,
            depth_view,
        })
    }

    pub fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        self.size = new_size;
        self.config.width = new_size.width;
        self.config.height = new_size.height;
        self.surface.configure(&self.device, &self.config);
        let (depth_texture, depth_view) =
            create_depth_target(&self.device, self.config.width, self.config.height);
        self.depth_texture = depth_texture;
        self.depth_view = depth_view;
    }

    pub fn update_camera(&self, camera: &OrbitCamera, _camera_near: f32, _camera_far: f32) {
        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let view_proj = camera.view_proj(aspect);
        let uniform = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            light_dir: [0.45, 0.78, 0.43, 0.0],
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&uniform));
    }

    pub fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        let frame = self.surface.get_current_texture()?;
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mesh-render-encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mesh-render-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.39,
                            g: 0.42,
                            b: 0.48,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            for chunk in &self.draw_chunks {
                pass.set_vertex_buffer(0, chunk.vertex_buffer.slice(..));
                pass.set_index_buffer(chunk.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                if chunk.index_count > 0 {
                    pass.draw_indexed(0..chunk.index_count, 0, 0..1);
                }
            }
        }

        self.queue.submit(Some(encoder.finish()));
        frame.present();
        Ok(())
    }
}

fn mesh_vertex_to_gpu(v: &MeshVertex, voxel_size: f32, min_bound: [f32; 3]) -> GpuVertex {
    GpuVertex {
        position: [
            min_bound[0] + v.position[0] * voxel_size,
            min_bound[1] + v.position[1] * voxel_size,
            min_bound[2] + v.position[2] * voxel_size,
        ],
        normal: v.normal,
        color: v.color,
    }
}

fn create_depth_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mesh-depth-texture"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth24Plus,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn split_mesh_into_cpu_chunks(
    vertices: &[GpuVertex],
    max_buffer_size: u64,
) -> Result<Vec<CpuChunk>> {
    if vertices.is_empty() {
        return Ok(vec![CpuChunk {
            vertices: Vec::new(),
            indices: Vec::new(),
        }]);
    }
    if vertices.len() % 4 != 0 {
        anyhow::bail!(
            "mesh vertex count {} is not divisible by 4, cannot chunk face list safely",
            vertices.len()
        );
    }

    let vertex_stride = mem::size_of::<GpuVertex>() as u64;
    let index_stride = mem::size_of::<u32>() as u64;
    let max_vertices_per_chunk = (max_buffer_size / vertex_stride) as usize;
    let max_indices_per_chunk = (max_buffer_size / index_stride) as usize;
    let faces_by_vertex_limit = max_vertices_per_chunk / 4;
    let faces_by_index_limit = max_indices_per_chunk / 6;
    let faces_per_chunk = faces_by_vertex_limit.min(faces_by_index_limit);
    if faces_per_chunk == 0 {
        anyhow::bail!(
            "device max_buffer_size={} is too small for raster face chunk",
            max_buffer_size
        );
    }

    let total_faces = vertices.len() / 4;
    let mut chunks = Vec::new();
    let mut face_cursor = 0usize;

    while face_cursor < total_faces {
        let face_count = (total_faces - face_cursor).min(faces_per_chunk);
        let vertex_start = face_cursor * 4;
        let vertex_end = vertex_start + face_count * 4;

        let chunk_vertices = vertices[vertex_start..vertex_end].to_vec();
        let mut chunk_indices = Vec::with_capacity(face_count * 6);
        for local_face in 0..face_count {
            let base = (local_face * 4) as u32;
            chunk_indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        chunks.push(CpuChunk {
            vertices: chunk_vertices,
            indices: chunk_indices,
        });
        face_cursor += face_count;
    }

    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::{split_mesh_into_cpu_chunks, GpuVertex};

    #[test]
    fn raster_chunking_splits_large_mesh_to_fit_buffer_limit() {
        let vertex = GpuVertex {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            color: [1.0, 1.0, 1.0],
        };
        let faces = 20usize;
        let vertices = vec![vertex; faces * 4];
        // 36-byte vertex stride -> 13 vertices max; face chunk must be <=3 faces.
        let chunks = split_mesh_into_cpu_chunks(&vertices, 13 * 36)
            .expect("chunking should succeed with tiny limit");
        assert!(chunks.len() >= 7);
        for chunk in chunks {
            assert!(chunk.vertices.len() <= 12);
            assert_eq!(chunk.indices.len(), (chunk.vertices.len() / 4) * 6);
        }
    }
}
