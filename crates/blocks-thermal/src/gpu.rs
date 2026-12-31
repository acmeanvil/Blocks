//! `wgpu` GPU operator runner for `blocks-thermal` sharing `WgpuBackend`'s device & queue.

use std::borrow::Cow;

use blocks_core::Result;
use blocks_gpu::{GpuBufferPlan, WgpuBackend};
use blocks_grid::BrickGrid;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::operator::ThermalSystemData;

const THERMAL_WGSL: &str = include_str!("shaders/thermal_ops.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ThermalParams {
    num_bricks: u32,
    k_h: f32,
    omega: f32,
    _pad: u32,
}

/// Persistent GPU-side geometry/BC buffers for a `ThermalSystemData` instance so repeated
/// PCG-GMG operator sweeps avoid re-uploading static brick data.
pub struct ThermalGpuOperator<'a> {
    gpu: &'a WgpuBackend,
    num_bricks: u32,
    total_voxels: usize,
    pipeline: wgpu::ComputePipeline,
    _params_buf: wgpu::Buffer,
    _adj_buf: wgpu::Buffer,
    _vol_buf: wgpu::Buffer,
    _norm_buf: wgpu::Buffer,
    _dbc_buf: wgpu::Buffer,
    x_buf: wgpu::Buffer,
    y_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl<'a> ThermalGpuOperator<'a> {
    /// What the operator needs from the device for `grid`.
    pub fn plan(grid: &BrickGrid) -> GpuBufferPlan {
        let slots = grid.total_voxel_slots() as u64;
        let normals = slots * 16;
        let adjacency = grid.num_bricks() as u64 * 27 * 4;
        GpuBufferPlan {
            what: "thermal GPU operator",
            largest_buffer_bytes: normals.max(adjacency),
            total_bytes: normals + adjacency + 4 * slots * 4,
            workgroups: grid.num_bricks() as u64,
            storage_buffers: 6,
        }
    }

    /// Create the operator. The buffer sizes are checked against the device limits first and
    /// creation runs inside error scopes, so a grid that does not fit returns
    /// `BlocksError::GpuUnavailable` (the caller falls back to the CPU) instead of panicking.
    pub fn new(gpu: &'a WgpuBackend, grid: &BrickGrid, sys: &ThermalSystemData) -> Result<Self> {
        gpu.check_plan(&Self::plan(grid))?;
        gpu.guarded("thermal GPU operator", || Self::build(gpu, grid, sys))
    }

    fn build(gpu: &'a WgpuBackend, grid: &BrickGrid, sys: &ThermalSystemData) -> Self {
        let device = gpu.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("thermal_ops.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(THERMAL_WGSL)),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("thermal_apply_brick"),
            layout: None,
            module: &shader,
            entry_point: Some("thermal_apply_brick"),
            compilation_options: Default::default(),
            cache: None,
        });

        let num_bricks = grid.num_bricks() as u32;
        let total_voxels = grid.total_voxel_slots();
        let params = ThermalParams {
            num_bricks,
            k_h: sys.k_h,
            omega: 0.67,
            _pad: 0,
        };
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("thermal_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let adj_flat: &[u32] = bytemuck::cast_slice(&grid.brick_adj);
        let adj_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("thermal_adj"),
            contents: bytemuck::cast_slice(adj_flat),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vol_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("thermal_vol"),
            contents: bytemuck::cast_slice(&sys.active_vol),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let norm_vec4: Vec<[f32; 4]> = sys
            .abs_normal
            .iter()
            .map(|n| [n[0], n[1], n[2], 0.0])
            .collect();
        let norm_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("thermal_norm"),
            contents: bytemuck::cast_slice(&norm_vec4),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dbc_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("thermal_dbc"),
            contents: bytemuck::cast_slice(&sys.diag_bc),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let byte_len = (total_voxels * std::mem::size_of::<f32>()) as u64;
        let x_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("thermal_x"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let y_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("thermal_y"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("thermal_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: adj_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vol_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: norm_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: dbc_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: y_buf.as_entire_binding(),
                },
            ],
        });

        Self {
            gpu,
            num_bricks,
            total_voxels,
            pipeline,
            _params_buf: params_buf,
            _adj_buf: adj_buf,
            _vol_buf: vol_buf,
            _norm_buf: norm_buf,
            _dbc_buf: dbc_buf,
            x_buf,
            y_buf,
            bind_group,
        }
    }

    /// Evaluate `y = A * x` on GPU using the `10³` workgroup shared-memory halo shader.
    pub fn apply(&self, x: &[f32]) -> Result<Vec<f32>> {
        self.gpu
            .queue()
            .write_buffer(&self.x_buf, 0, bytemuck::cast_slice(x));
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("thermal_apply_enc"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("thermal_apply_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.num_bricks, 1, 1);
        }
        self.gpu.queue().submit(Some(encoder.finish()));
        self.gpu.readback_f32_buffer(&self.y_buf, self.total_voxels)
    }
}
