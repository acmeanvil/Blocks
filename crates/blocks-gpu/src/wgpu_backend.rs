//! Native cross-platform `wgpu` compute backend (Metal / Vulkan / DX12).

use std::borrow::Cow;

use blocks_core::{BlocksError, Result};
use blocks_grid::{BRICK_VOL, BrickGrid};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::ComputeBackend;

const BRICK_OPS_WGSL: &str = include_str!("shaders/brick_ops.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LaplacianParams {
    num_bricks: u32,
    inv_h2: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VecParams {
    len: u32,
    alpha: f32,
    _pad0: u32,
    _pad1: u32,
}

pub struct WgpuBackend {
    label: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    lap_pipeline: wgpu::ComputePipeline,
    dot_pipeline: wgpu::ComputePipeline,
    axpy_pipeline: wgpu::ComputePipeline,
}

impl WgpuBackend {
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn readback_f32_buffer(&self, src: &wgpu::Buffer, count: usize) -> Result<Vec<f32>> {
        self.readback_f32(src, count)
    }

    async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| BlocksError::GpuUnavailable("no compatible wgpu adapter found".into()))?;

        let info = adapter.get_info();
        let label = format!("wgpu ({}, {:?})", info.name, info.backend);

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("blocks-gpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| BlocksError::GpuUnavailable(format!("request_device failed: {e}")))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("brick_ops.wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(BRICK_OPS_WGSL)),
        });

        let lap_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("laplacian_7pt_brick"),
            layout: None,
            module: &shader,
            entry_point: Some("laplacian_7pt_brick"),
            compilation_options: Default::default(),
            cache: None,
        });

        let dot_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dot_partial_brick"),
            layout: None,
            module: &shader,
            entry_point: Some("dot_partial_brick"),
            compilation_options: Default::default(),
            cache: None,
        });

        let axpy_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("axpy_kernel"),
            layout: None,
            module: &shader,
            entry_point: Some("axpy_kernel"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            label,
            device,
            queue,
            lap_pipeline,
            dot_pipeline,
            axpy_pipeline,
        })
    }

    fn readback_f32(&self, src: &wgpu::Buffer, count: usize) -> Result<Vec<f32>> {
        let byte_len = (count * std::mem::size_of::<f32>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback_encoder"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| BlocksError::SolverFailure(format!("gpu map recv failed: {e}")))?
            .map_err(|e| BlocksError::SolverFailure(format!("gpu map_async failed: {e}")))?;

        let data = slice.get_mapped_range();
        let floats: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(floats)
    }
}

impl ComputeBackend for WgpuBackend {
    fn name(&self) -> &str {
        &self.label
    }

    fn is_gpu(&self) -> bool {
        true
    }

    fn laplacian_7pt_brick(&self, grid: &BrickGrid, x: &[f32]) -> Result<Vec<f32>> {
        let total = grid.total_voxel_slots();
        if x.len() != total {
            return Err(BlocksError::InvalidParameter(format!(
                "input field len {} != grid voxel slots {}",
                x.len(),
                total
            )));
        }
        let num_bricks = grid.num_bricks() as u32;
        let params = LaplacianParams {
            num_bricks,
            inv_h2: 1.0 / (grid.voxel_size * grid.voxel_size),
            _pad0: 0,
            _pad1: 0,
        };

        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lap_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let adj_flat: &[u32] = bytemuck::cast_slice(&grid.brick_adj);
        let adj_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("brick_adj"),
                contents: bytemuck::cast_slice(adj_flat),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let vol_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vol_frac"),
                contents: bytemuck::cast_slice(&grid.vol_frac),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let x_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("x_in"),
                contents: bytemuck::cast_slice(x),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let y_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("y_out"),
            size: (total * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lap_bg"),
            layout: &self.lap_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: adj_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: vol_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: y_buf.as_entire_binding() },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lap_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lap_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.lap_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(num_bricks, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        self.readback_f32(&y_buf, total)
    }

    fn dot_f64_hybrid(&self, a: &[f32], b: &[f32]) -> Result<f64> {
        if a.len() != b.len() {
            return Err(BlocksError::InvalidParameter(format!(
                "dot_f64 len mismatch: {} != {}",
                a.len(),
                b.len()
            )));
        }
        if a.is_empty() {
            return Ok(0.0);
        }
        let n_groups = a.len().div_ceil(BRICK_VOL) as u32;
        let params = VecParams {
            len: a.len() as u32,
            alpha: 0.0,
            _pad0: 0,
            _pad1: 0,
        };

        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dot_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let a_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vec_a"),
                contents: bytemuck::cast_slice(a),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let b_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vec_b"),
                contents: bytemuck::cast_slice(b),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let partials_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dot_partials"),
            size: (n_groups as usize * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dot_bg"),
            layout: &self.dot_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: partials_buf.as_entire_binding() },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dot_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dot_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.dot_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(n_groups, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        // Read back tiny per-brick partial sums and accumulate in exact f64 on CPU!
        let partials = self.readback_f32(&partials_buf, n_groups as usize)?;
        let exact_sum: f64 = partials.iter().map(|&v| v as f64).sum();
        Ok(exact_sum)
    }

    fn axpy(&self, y: &mut [f32], x: &[f32], alpha: f32) -> Result<()> {
        if y.len() != x.len() {
            return Err(BlocksError::InvalidParameter(format!(
                "axpy len mismatch: {} != {}",
                y.len(),
                x.len()
            )));
        }
        if y.is_empty() {
            return Ok(());
        }
        let params = VecParams {
            len: y.len() as u32,
            alpha,
            _pad0: 0,
            _pad1: 0,
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("axpy_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let x_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("axpy_x"),
                contents: bytemuck::cast_slice(x),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let y_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("axpy_y"),
                contents: bytemuck::cast_slice(y),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("axpy_bg"),
            layout: &self.axpy_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: y_buf.as_entire_binding() },
            ],
        });

        let n_groups = y.len().div_ceil(64) as u32;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("axpy_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("axpy_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.axpy_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(n_groups, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        let out = self.readback_f32(&y_buf, y.len())?;
        y.copy_from_slice(&out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuBackend;
    use blocks_core::Aabb;
    use blocks_geometry::{FidgetSource, MeshSource, SphereSdf};
    use blocks_grid::{BRICK_DIM, DomainMode};
    use std::time::Instant;

    #[test]
    fn gpu_and_cpu_parity_on_brick_laplacian_dot_and_axpy() {
        let sphere = SphereSdf::new([0.0, 0.0, 0.0], 0.05);
        let grid = BrickGrid::build(&sphere, 0.0025, DomainMode::SolidOnly).unwrap();
        let n = grid.total_voxel_slots();

        // Smooth quadratic test field x(p) = px^2 + 2*py^2 - pz^2
        let mut x = vec![0.0f32; n];
        for b in 0..grid.num_bricks() {
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let p = grid.voxel_center(b, lx, ly, lz);
                        let i = b * BRICK_VOL + lx + 8 * (ly + 8 * lz);
                        x[i] = p[0] * p[0] + 2.0 * p[1] * p[1] - p[2] * p[2];
                    }
                }
            }
        }

        let cpu = CpuBackend::new();
        let y_cpu = cpu.laplacian_7pt_brick(&grid, &x).unwrap();
        let dot_cpu = cpu.dot_f64_hybrid(&x, &y_cpu).unwrap();

        let gpu = match WgpuBackend::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("Skipping GPU parity check (no GPU adapter): {e}");
                return;
            }
        };
        eprintln!("Testing GPU backend: {}", gpu.name());

        let y_gpu = gpu.laplacian_7pt_brick(&grid, &x).unwrap();
        let dot_gpu = gpu.dot_f64_hybrid(&x, &y_gpu).unwrap();

        let mut max_abs = 0.0f32;
        let mut max_ref = 1e-6f32;
        for (&a, &b) in y_cpu.iter().zip(y_gpu.iter()) {
            max_abs = max_abs.max((a - b).abs());
            max_ref = max_ref.max(a.abs());
        }
        let rel_err = max_abs / max_ref;
        assert!(
            rel_err < 1e-5,
            "GPU vs CPU Laplacian mismatch: max_abs={max_abs}, rel={rel_err}"
        );
        let dot_rel = (dot_cpu - dot_gpu).abs() / dot_cpu.abs().max(1e-12);
        assert!(
            dot_rel < 1e-5,
            "GPU vs CPU hybrid dot mismatch: cpu={dot_cpu}, gpu={dot_gpu}, rel={dot_rel}"
        );

        let mut y_axpy_cpu = y_cpu.clone();
        let mut y_axpy_gpu = y_gpu.clone();
        cpu.axpy(&mut y_axpy_cpu, &x, -0.25).unwrap();
        gpu.axpy(&mut y_axpy_gpu, &x, -0.25).unwrap();
        let axpy_max = y_axpy_cpu
            .iter()
            .zip(y_axpy_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(axpy_max / max_ref < 1e-5, "axpy mismatch {axpy_max}");
    }

    #[test]
    fn m0_benchmark_fidget_gyroid_and_dirty_brick_update() {
        let t0 = Instant::now();
        let gyroid = FidgetSource::gyroid_in_box([0.025, 0.025, 0.025], 0.025, 0.004);
        let mut grid = BrickGrid::build(&gyroid, 0.001, DomainMode::SolidOnly).unwrap();
        let build_ms = t0.elapsed().as_secs_f64() * 1e3;

        // Incremental update touching only a small 5mm sub-box inside the gyroid
        let t1 = Instant::now();
        let dirty = Aabb::new([0.0, 0.0, 0.0], [0.005, 0.005, 0.005]);
        let report = grid.update_dirty_bricks(&gyroid, dirty).unwrap();
        let update_ms = t1.elapsed().as_secs_f64() * 1e3;

        assert!(!report.rebuilt_topology);
        assert!(report.unchanged_bricks > report.dirty_brick_ids.len());
        eprintln!(
            "M0 Gyroid (50mm, h=1mm): bricks={}, solid_vox={}, cut_vox={}, build={:.1} ms, dirty_update={:.1} ms ({} dirty / {} unchanged)",
            grid.num_bricks(),
            grid.stats.interior_solid_voxels,
            grid.stats.cut_boundary_voxels,
            build_ms,
            update_ms,
            report.dirty_brick_ids.len(),
            report.unchanged_bricks,
        );

        // Also benchmark Sprint face-tagged box mesh + min wall thickness estimate
        let t2 = Instant::now();
        let mesh = MeshSource::unit_box_tagged([0.0, 0.0, 0.0], [0.08, 0.04, 0.006]);
        let mesh_grid = BrickGrid::build(&mesh, 0.0015, DomainMode::SolidOnly).unwrap();
        let wall_vox = mesh_grid.estimate_min_wall_voxels(&mesh).unwrap();
        let mesh_ms = t2.elapsed().as_secs_f64() * 1e3;
        // 6 mm wall / 1.5 mm voxel = 4.0 voxels thick!
        assert!(
            (wall_vox - 4.0).abs() < 0.75,
            "expected ~4.0 voxels wall thickness, got {wall_vox}"
        );
        eprintln!(
            "M0 Tagged Mesh (80x40x6mm, h=1.5mm): bricks={}, wall_vox={:.2}, build+wall={:.1} ms",
            mesh_grid.num_bricks(),
            wall_vox,
            mesh_ms
        );
    }
}
