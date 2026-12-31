//! `wgpu` GPU runner for `blocks-fluid` (persistent ping-pong VRAM buffers — zero per-step host copies!).

use std::borrow::Cow;

use blocks_core::Result;
use blocks_gpu::{GpuBufferPlan, WgpuBackend};
use blocks_grid::BrickGrid;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::d3q19::Q;

const LBM_WGSL: &str = include_str!("shaders/lbm_d3q19.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LbmGpuParams {
    pub num_bricks: u32,
    pub total_voxels: u32,
    pub tau_plus: f32,
    pub smag_cs2: f32,
    pub force_x: f32,
    pub force_y: f32,
    pub force_z: f32,
    pub inlet_ux: f32,
    pub inlet_uy: f32,
    pub inlet_uz: f32,
    pub outlet_drho: f32,
    pub periodic_mask: u32,
    pub brick_nx: u32,
    pub brick_ny: u32,
    pub brick_nz: u32,
    /// Open-boundary faces: inlet face code in bits 0..8, outlet face code in bits 8..16
    /// (`DomainFace::code()`: 0 = x_min, 1 = x_max, 2 = y_min, 3 = y_max, 4 = z_min, 5 = z_max).
    pub open_faces: u32,
}

/// Pack the inlet and outlet face codes for `LbmGpuParams::open_faces`.
pub fn pack_open_faces(inlet: crate::model::DomainFace, outlet: crate::model::DomainFace) -> u32 {
    inlet.code() | (outlet.code() << 8)
}

/// Persistent VRAM ping-pong LBM simulator running 100% resident on GPU.
pub struct LbmGpuState<'a> {
    gpu: &'a WgpuBackend,
    num_bricks: u32,
    total_voxels: usize,
    pipeline: wgpu::ComputePipeline,
    _params_buf: wgpu::Buffer,
    _adj_buf: wgpu::Buffer,
    _node_type_buf: wgpu::Buffer,
    _wall_q_buf: wgpu::Buffer,
    f_a: wgpu::Buffer,
    f_b: wgpu::Buffer,
    macro_buf: wgpu::Buffer,
    bg_a_to_b: wgpu::BindGroup,
    bg_b_to_a: wgpu::BindGroup,
    flip: bool,
}

impl<'a> LbmGpuState<'a> {
    /// Buffer sizes this state needs, for `WgpuBackend::check_plan`.
    pub fn plan(grid: &BrickGrid) -> GpuBufferPlan {
        let slots = grid.total_voxel_slots() as u64;
        let populations = slots * Q as u64 * 4;
        let wall_q = slots * (Q as u64 - 1) * 4;
        let adjacency = grid.num_bricks() as u64 * 27 * 4;
        GpuBufferPlan {
            what: "LBM GPU state",
            largest_buffer_bytes: populations.max(wall_q).max(adjacency),
            total_bytes: 2 * populations + wall_q + adjacency + slots * 4 + slots * 16,
            workgroups: grid.num_bricks() as u64,
            storage_buffers: 6,
        }
    }

    /// Create the state. The buffer sizes are checked against the device limits first and
    /// creation runs inside error scopes, so a grid that does not fit returns
    /// `BlocksError::GpuUnavailable` (the caller falls back to the CPU) instead of panicking.
    pub fn new(
        gpu: &'a WgpuBackend,
        grid: &BrickGrid,
        adj_with_periodic: &[[u32; 27]],
        node_type: &[u32],
        wall_q: &[f32],
        initial_f: &[f32],
        params: LbmGpuParams,
    ) -> Result<Self> {
        gpu.check_plan(&Self::plan(grid))?;
        gpu.guarded("LBM GPU state", || {
            Self::build(
                gpu,
                grid,
                adj_with_periodic,
                node_type,
                wall_q,
                initial_f,
                params,
            )
        })
    }

    fn build(
        gpu: &'a WgpuBackend,
        grid: &BrickGrid,
        adj_with_periodic: &[[u32; 27]],
        node_type: &[u32],
        wall_q: &[f32],
        initial_f: &[f32],
        params: LbmGpuParams,
    ) -> Self {
        let device = gpu.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lbm_d3q19.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(LBM_WGSL)),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lbm_step_pull"),
            layout: None,
            module: &shader,
            entry_point: Some("lbm_step_pull"),
            compilation_options: Default::default(),
            cache: None,
        });

        let num_bricks = grid.num_bricks() as u32;
        let total_voxels = grid.total_voxel_slots();
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let adj_flat: &[u32] = bytemuck::cast_slice(adj_with_periodic);
        let adj_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm_adj"),
            contents: bytemuck::cast_slice(adj_flat),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let node_type_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm_node_type"),
            contents: bytemuck::cast_slice(node_type),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let wall_q_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm_wall_q"),
            contents: bytemuck::cast_slice(wall_q),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let f_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm_f_a"),
            contents: bytemuck::cast_slice(initial_f),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let f_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lbm_f_b"),
            contents: bytemuck::cast_slice(initial_f),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let macro_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lbm_macro"),
            size: (total_voxels * 4 * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let layout = pipeline.get_bind_group_layout(0);
        let bg_a_to_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lbm_bg_a_to_b"),
            layout: &layout,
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
                    resource: node_type_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wall_q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: f_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: f_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: macro_buf.as_entire_binding(),
                },
            ],
        });
        let bg_b_to_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lbm_bg_b_to_a"),
            layout: &layout,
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
                    resource: node_type_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wall_q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: f_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: f_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: macro_buf.as_entire_binding(),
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
            _node_type_buf: node_type_buf,
            _wall_q_buf: wall_q_buf,
            f_a,
            f_b,
            macro_buf,
            bg_a_to_b,
            bg_b_to_a,
            flip: false,
        }
    }

    /// Dispatch `steps` consecutive LBM iterations inside a single GPU command submission!
    pub fn step_batch(&mut self, steps: usize) -> Result<()> {
        self.gpu.ensure_healthy()?;
        if steps == 0 {
            return Ok(());
        }
        let mut encoder =
            self.gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("lbm_batch_enc"),
                });
        for _ in 0..steps {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lbm_step_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            let bg = if self.flip {
                &self.bg_b_to_a
            } else {
                &self.bg_a_to_b
            };
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(self.num_bricks, 1, 1);
            self.flip = !self.flip;
        }
        self.gpu.queue().submit(Some(encoder.finish()));
        Ok(())
    }

    /// Read back macroscopic `(ux, uy, uz, drho)` in lattice units.
    pub fn readback_macro(&self) -> Result<Vec<[f32; 4]>> {
        let raw = self
            .gpu
            .readback_f32_buffer(&self.macro_buf, self.total_voxels * 4)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect())
    }

    /// Read back current population buffer (for warm-start caching across CAD edits).
    pub fn readback_populations(&self) -> Result<Vec<f32>> {
        let active = if self.flip { &self.f_b } else { &self.f_a };
        self.gpu.readback_f32_buffer(active, self.total_voxels * Q)
    }
}
