//! The splat renderer: draws a [`Scene`] into a float texture (linear light), which
//! [`SplatRenderer::composite`] then puts on the screen (or on an image, headless).

use wgpu::util::DeviceExt;

use crate::camera::View;
use crate::gaussians::Splat;

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view: [[f32; 4]; 4],
    focal: [f32; 2],
    viewport: [f32; 2],
    /// x/z and y/z limits of the photo's frame, and 1 to hide what's outside it.
    frame: [f32; 4],
}

/// How to draw, beyond the view.
#[derive(Clone, Copy, Debug)]
pub struct DrawOptions {
    /// Linear RGB.
    pub background: [f32; 3],
    /// Hide splats outside the photo's frame, as seen from where it was taken: the photo's
    /// width/(2·focal) and height/(2·focal).
    pub crop: Option<[f32; 2]>,
}

struct GpuScene {
    order: wgpu::Buffer,
    bind: wgpu::BindGroup,
    count: u32,
    splats: wgpu::Buffer,
}

struct Target {
    size: (u32, u32),
    view: wgpu::TextureView,
    composite_bind: wgpu::BindGroup,
}

pub struct SplatRenderer {
    splat_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    splat_layout: wgpu::BindGroupLayout,
    composite_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniforms: wgpu::Buffer,
    scene: Option<GpuScene>,
    target: Option<Target>,
}

impl SplatRenderer {
    /// `output_format`: what [`Self::composite`] draws into.
    pub fn new(device: &wgpu::Device, output_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("splat.wgsl"));
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let splat_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splats"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(1),
                storage(2),
            ],
        });
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline = |layout: &wgpu::BindGroupLayout, vs: &str, fs: &str, format, blend, topology| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState { topology, ..Default::default() },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let splat_pipeline = pipeline(
            &splat_layout,
            "vs_splat",
            "fs_splat",
            HDR,
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            wgpu::PrimitiveTopology::TriangleStrip,
        );
        let composite_fs = if output_format.is_srgb() { "fs_composite_linear" } else { "fs_composite_encode" };
        let composite_pipeline = pipeline(
            &composite_layout,
            "vs_composite",
            composite_fs,
            output_format,
            None,
            wgpu::PrimitiveTopology::TriangleList,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        SplatRenderer {
            splat_pipeline,
            composite_pipeline,
            splat_layout,
            composite_layout,
            sampler,
            uniforms,
            scene: None,
            target: None,
        }
    }

    /// Uploads a scene, with a first draw order.
    pub fn set_scene(&mut self, device: &wgpu::Device, splats: &[Splat], order: &[u32]) {
        let splat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splats"),
            contents: bytemuck::cast_slice(splats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let order_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("order"),
            contents: bytemuck::cast_slice(order),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splats"),
            layout: &self.splat_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: splat_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: order_buf.as_entire_binding() },
            ],
        });
        self.scene = Some(GpuScene { order: order_buf, bind, count: splats.len() as u32, splats: splat_buf });
    }

    /// Like [`Self::set_scene`], but writes into the current buffers when the size matches
    /// (as it does for every frame of a video).
    pub fn replace_scene(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, splats: &[Splat], order: &[u32]) {
        match &self.scene {
            Some(s) if s.count as usize == splats.len() => {
                queue.write_buffer(&s.splats, 0, bytemuck::cast_slice(splats));
                queue.write_buffer(&s.order, 0, bytemuck::cast_slice(order));
            }
            _ => {
                self.scene = None;
                self.set_scene(device, splats, order);
            }
        }
    }

    pub fn clear_scene(&mut self) {
        self.scene = None;
    }

    pub fn set_order(&self, queue: &wgpu::Queue, order: &[u32]) {
        if let Some(s) = &self.scene
            && order.len() == s.count as usize
        {
            queue.write_buffer(&s.order, 0, bytemuck::cast_slice(order));
        }
    }

    /// Draws the scene for `view` into the float target (sized to the view).
    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, view: &View, opts: &DrawOptions) {
        let background = opts.background;
        let size = (view.size.0.max(1), view.size.1.max(1));
        if self.target.as_ref().is_none_or(|t| t.size != size) {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("splat target"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let tv = tex.create_view(&Default::default());
            let composite_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("composite"),
                layout: &self.composite_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&tv) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            self.target = Some(Target { size, view: tv, composite_bind });
        }
        let u = Uniforms {
            view: view.view.to_cols_array_2d(),
            focal: [view.focal, view.focal],
            viewport: [size.0 as f32, size.1 as f32],
            frame: match opts.crop {
                Some([x, y]) => [x, y, 1.0, 0.0],
                None => [0.0, 0.0, 0.0, 0.0],
            },
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&u));
        let target = self.target.as_ref().unwrap();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("splats"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: background[0] as f64,
                        g: background[1] as f64,
                        b: background[2] as f64,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(s) = &self.scene {
            pass.set_pipeline(&self.splat_pipeline);
            pass.set_bind_group(0, &s.bind, &[]);
            pass.draw(0..4, 0..s.count);
        }
    }

    /// Draws the last [`Self::draw`] result over the pass's viewport.
    pub fn composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(t) = &self.target {
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &t.composite_bind, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

/// Device limits for big scenes: as large storage buffers as the adapter allows.
pub fn limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let a = adapter.limits();
    wgpu::Limits {
        max_storage_buffer_binding_size: a.max_storage_buffer_binding_size,
        max_buffer_size: a.max_buffer_size,
        max_texture_dimension_2d: a.max_texture_dimension_2d.min(16384),
        ..wgpu::Limits::default()
    }
}

/// Rendering without a window, into images: for exports and the `render` command.
pub struct Offscreen {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub renderer: SplatRenderer,
    pub adapter: String,
    size: (u32, u32),
    target: wgpu::Texture,
    target_view: wgpu::TextureView,
    buffer: wgpu::Buffer,
    row: u32,
}

impl Offscreen {
    pub fn new(size: (u32, u32)) -> anyhow::Result<Offscreen> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))?;
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("diorama offscreen"),
            required_limits: limits(&adapter),
            ..Default::default()
        }))?;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let renderer = SplatRenderer::new(&device, format);
        let (width, height) = size;
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target.create_view(&Default::default());
        let row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: row as u64 * height as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Ok(Offscreen {
            device,
            queue,
            renderer,
            adapter: format!("{} ({:?})", info.name, info.backend),
            size,
            target,
            target_view,
            buffer,
            row,
        })
    }

    /// Draws `view` (which should be at [`Self::size`]) and reads it back as RGBA rows.
    pub fn render(&mut self, view: &View, opts: &DrawOptions) -> anyhow::Result<Vec<u8>> {
        let (width, height) = self.size;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.renderer.draw(&self.device, &self.queue, &mut encoder, view, opts);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.renderer.composite(&mut pass);
        }
        encoder.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.row), rows_per_image: Some(height) },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        self.queue.submit([encoder.finish()]);
        self.buffer.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        let pixels = {
            let data = self.buffer.slice(..).get_mapped_range()?;
            (0..height as usize).flat_map(|y| data[y * self.row as usize..][..width as usize * 4].to_vec()).collect()
        };
        self.buffer.unmap();
        Ok(pixels)
    }
}
