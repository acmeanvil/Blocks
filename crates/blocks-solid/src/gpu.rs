//! `wgpu` 8-color matrix-free C3D8I GPU operator using Dekker-Knuth double-float (`vec2<f32>`)
//! for 48-bit mantissa accuracy on Apple Silicon Metal, Vulkan, and DX12.

use std::borrow::Cow;

use blocks_core::Result;
use blocks_gpu::{GpuBufferPlan, WgpuBackend};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const SOLID_WGSL: &str = include_str!("shaders/solid_ops.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SolidColorParams {
    color_offset: u32,
    color_count: u32,
    _pad0: u32,
    _pad1: u32,
}

#[inline]
fn f64_to_df(v: f64) -> [f32; 2] {
    let hi = v as f32;
    let lo = (v - hi as f64) as f32;
    [hi, lo]
}

#[inline]
fn df_to_f64(df: [f32; 2]) -> f64 {
    df[0] as f64 + df[1] as f64
}

pub struct SolidGpuOperator<'a> {
    gpu: &'a WgpuBackend,
    num_dofs: usize,
    color_ranges: [(u32, u32); 8],
    pipeline: wgpu::ComputePipeline,
    _k_buf: wgpu::Buffer,
    _nodes_buf: wgpu::Buffer,
    _scale_buf: wgpu::Buffer,
    u_buf: wgpu::Buffer,
    f_buf: wgpu::Buffer,
    color_bgs: Vec<wgpu::BindGroup>,
    _color_param_bufs: Vec<wgpu::Buffer>,
}

impl<'a> SolidGpuOperator<'a> {
    /// What the operator needs from the device for a level with these sizes.
    pub fn plan(
        num_dofs: usize,
        num_elements: usize,
        color_ranges: [(u32, u32); 8],
    ) -> GpuBufferPlan {
        let dof_bytes = num_dofs as u64 * 8;
        let nodes_bytes = num_elements as u64 * 32;
        let max_color = color_ranges.iter().map(|&(_, c)| c).max().unwrap_or(0) as u64;
        GpuBufferPlan {
            what: "structural GPU operator",
            largest_buffer_bytes: dof_bytes.max(nodes_bytes),
            total_bytes: 2 * dof_bytes + nodes_bytes + num_elements as u64 * 4 + 24 * 24 * 8,
            workgroups: max_color.div_ceil(64),
            storage_buffers: 5,
        }
    }

    /// Create the operator. The buffer sizes are checked against the device limits first and
    /// creation runs inside error scopes, so a model that does not fit returns
    /// `BlocksError::GpuUnavailable` (the caller falls back to the CPU) instead of panicking.
    pub fn new(
        gpu: &'a WgpuBackend,
        num_dofs: usize,
        k_ref_f64: &[f64; 24 * 24],
        colored_nodes: &[[u32; 8]],
        colored_scales: &[f32],
        color_ranges: [(u32, u32); 8],
    ) -> Result<Self> {
        gpu.check_plan(&Self::plan(num_dofs, colored_nodes.len(), color_ranges))?;
        gpu.guarded("structural GPU operator", || {
            Self::build(
                gpu,
                num_dofs,
                k_ref_f64,
                colored_nodes,
                colored_scales,
                color_ranges,
            )
        })
    }

    fn build(
        gpu: &'a WgpuBackend,
        num_dofs: usize,
        k_ref_f64: &[f64; 24 * 24],
        colored_nodes: &[[u32; 8]],
        colored_scales: &[f32],
        color_ranges: [(u32, u32); 8],
    ) -> Self {
        let device = gpu.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("solid_ops.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SOLID_WGSL)),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("solid_apply_color"),
            layout: None,
            module: &shader,
            entry_point: Some("solid_apply_color"),
            compilation_options: Default::default(),
            cache: None,
        });

        let k_df: Vec<[f32; 2]> = k_ref_f64.iter().map(|&v| f64_to_df(v)).collect();
        let k_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("solid_k_ref_df"),
            contents: bytemuck::cast_slice(&k_df),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let nodes_flat: &[u32] = bytemuck::cast_slice(colored_nodes);
        let nodes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("solid_elem_nodes"),
            contents: bytemuck::cast_slice(nodes_flat),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let scale_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("solid_elem_scale"),
            contents: bytemuck::cast_slice(colored_scales),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dof_bytes = (num_dofs * 2 * std::mem::size_of::<f32>()) as u64;
        let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("solid_u_in_df"),
            size: dof_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let f_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("solid_f_out_df"),
            size: dof_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let layout = pipeline.get_bind_group_layout(0);
        let mut color_bgs = Vec::with_capacity(8);
        let mut color_param_bufs = Vec::with_capacity(8);
        for &(offset, count) in &color_ranges {
            let p = SolidColorParams {
                color_offset: offset,
                color_count: count,
                _pad0: 0,
                _pad1: 0,
            };
            let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("solid_color_params"),
                contents: bytemuck::bytes_of(&p),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("solid_color_bg"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: k_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: nodes_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: scale_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: f_buf.as_entire_binding(),
                    },
                ],
            });
            color_param_bufs.push(p_buf);
            color_bgs.push(bg);
        }

        Self {
            gpu,
            num_dofs,
            color_ranges,
            pipeline,
            _k_buf: k_buf,
            _nodes_buf: nodes_buf,
            _scale_buf: scale_buf,
            u_buf,
            f_buf,
            color_bgs,
            _color_param_bufs: color_param_bufs,
        }
    }

    /// Evaluate `f = K * u` in double-float (`vec2<f32>`) across all 8 element colors on GPU!
    pub fn apply_f64(&self, u: &[f64], constrained: &[bool]) -> Result<Vec<f64>> {
        let u_df: Vec<[f32; 2]> = u.iter().map(|&v| f64_to_df(v)).collect();
        self.gpu
            .queue()
            .write_buffer(&self.u_buf, 0, bytemuck::cast_slice(&u_df));
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("solid_apply_enc"),
                });
        encoder.clear_buffer(&self.f_buf, 0, None);
        for (c, &(_, count)) in self.color_ranges.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("solid_color_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.color_bgs[c], &[]);
            pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
        }
        self.gpu.queue().submit(Some(encoder.finish()));

        let raw = self
            .gpu
            .readback_f32_buffer(&self.f_buf, self.num_dofs * 2)?;
        let mut out = Vec::with_capacity(self.num_dofs);
        for (i, chunk) in raw.as_chunks::<2>().0.iter().enumerate() {
            out.push(if constrained[i] {
                0.0
            } else {
                df_to_f64([chunk[0], chunk[1]])
            });
        }
        Ok(out)
    }
}
