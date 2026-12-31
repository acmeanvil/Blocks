//! Native cross-platform `wgpu` compute backend (Metal / Vulkan / DX12).

use std::borrow::Cow;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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

/// Longest a buffer readback may take before the job is failed instead of hanging.
pub const GPU_READBACK_TIMEOUT: Duration = Duration::from_secs(120);

/// What one GPU kernel needs from the device, checked against the adapter's limits before
/// any buffer is created.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuBufferPlan {
    /// Name of the kernel, for the message.
    pub what: &'static str,
    /// Size of the largest single storage buffer [bytes].
    pub largest_buffer_bytes: u64,
    /// Sum of all buffers the kernel keeps alive [bytes].
    pub total_bytes: u64,
    /// Largest workgroup count dispatched along one dimension.
    pub workgroups: u64,
    /// Storage buffers bound in the compute stage.
    pub storage_buffers: u32,
}

/// The relevant subset of the device limits (all the pre-checks need).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuLimits {
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub max_compute_workgroups_per_dimension: u64,
    pub max_storage_buffers_per_shader_stage: u32,
}

impl GpuLimits {
    /// `Err(reason)` when `plan` does not fit these limits.
    pub fn check(&self, plan: &GpuBufferPlan) -> std::result::Result<(), String> {
        let buffer_cap = self
            .max_buffer_size
            .min(self.max_storage_buffer_binding_size);
        if plan.largest_buffer_bytes > buffer_cap {
            return Err(format!(
                "{} needs a {} byte storage buffer; the GPU allows {} bytes",
                plan.what, plan.largest_buffer_bytes, buffer_cap
            ));
        }
        if plan.workgroups > self.max_compute_workgroups_per_dimension {
            return Err(format!(
                "{} dispatches {} workgroups; the GPU allows {} per dimension",
                plan.what, plan.workgroups, self.max_compute_workgroups_per_dimension
            ));
        }
        if plan.storage_buffers > self.max_storage_buffers_per_shader_stage {
            return Err(format!(
                "{} binds {} storage buffers; the GPU allows {} per shader stage",
                plan.what, plan.storage_buffers, self.max_storage_buffers_per_shader_stage
            ));
        }
        Ok(())
    }
}

/// `true` for an adapter that is really the CPU (llvmpipe, WARP, SwiftShader). Such an adapter
/// is never reported or used as a GPU.
pub fn is_software_adapter(device_type: wgpu::DeviceType) -> bool {
    matches!(device_type, wgpu::DeviceType::Cpu)
}

pub struct WgpuBackend {
    label: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    limits: GpuLimits,
    /// First device-lost or uncaptured device error. Once set the backend is unusable and
    /// every operation fails instead of panicking or hanging.
    fault: Arc<Mutex<Option<String>>>,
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

    /// Limits of the device as granted (the adapter's real limits, not the WebGPU defaults).
    pub fn limits(&self) -> GpuLimits {
        self.limits
    }

    /// `Err(GpuUnavailable)` when `plan` exceeds the device limits. Callers fall back to the
    /// CPU path (and say so) instead of letting buffer creation fail on the device.
    pub fn check_plan(&self, plan: &GpuBufferPlan) -> Result<()> {
        self.ensure_healthy()?;
        self.limits.check(plan).map_err(BlocksError::GpuUnavailable)
    }

    /// Mark the backend unusable from now on: every later operation returns `GpuUnavailable`
    /// with `message`. For callers that detect a device failure themselves; the first recorded
    /// fault is kept.
    pub fn record_fault(&self, message: &str) {
        if let Ok(mut slot) = self.fault.lock()
            && slot.is_none()
        {
            *slot = Some(message.to_string());
        }
    }

    /// `Err(GpuUnavailable)` once the device was lost or reported an uncaptured error.
    pub fn ensure_healthy(&self) -> Result<()> {
        match self.fault.lock() {
            Ok(slot) => match slot.as_ref() {
                None => Ok(()),
                Some(msg) => Err(BlocksError::GpuUnavailable(msg.clone())),
            },
            Err(_) => Err(BlocksError::GpuUnavailable(
                "GPU fault state is poisoned".into(),
            )),
        }
    }

    /// Run pipeline/buffer creation inside validation and out-of-memory error scopes. A device
    /// error becomes `GpuUnavailable` (so the caller can fall back to the CPU) instead of
    /// reaching wgpu's default handler, which panics.
    pub fn guarded<T>(&self, what: &str, create: impl FnOnce() -> T) -> Result<T> {
        self.ensure_healthy()?;
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let value = create();
        let validation = pollster::block_on(self.device.pop_error_scope());
        let oom = pollster::block_on(self.device.pop_error_scope());
        if let Some(e) = validation {
            return Err(BlocksError::GpuUnavailable(format!(
                "{what}: GPU validation error: {e}"
            )));
        }
        if let Some(e) = oom {
            return Err(BlocksError::GpuUnavailable(format!(
                "{what}: GPU out of memory: {e}"
            )));
        }
        self.ensure_healthy()?;
        Ok(value)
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
            .ok_or_else(|| {
                BlocksError::GpuUnavailable("no compatible wgpu adapter found".into())
            })?;

        let info = adapter.get_info();
        if is_software_adapter(info.device_type) {
            return Err(BlocksError::GpuUnavailable(format!(
                "the only wgpu adapter is a software rasteriser ('{}', {:?}); it is not used as a GPU",
                info.name, info.backend
            )));
        }
        let label = format!("wgpu ({}, {:?})", info.name, info.backend);

        // Ask for what the adapter really supports: the WebGPU defaults (256 MiB buffers,
        // 128 MiB storage bindings) are far below what a default fluid study needs.
        let adapter_limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("blocks-gpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: adapter_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| BlocksError::GpuUnavailable(format!("request_device failed: {e}")))?;
        let granted = device.limits();
        let limits = GpuLimits {
            max_buffer_size: granted.max_buffer_size,
            max_storage_buffer_binding_size: granted.max_storage_buffer_binding_size as u64,
            max_compute_workgroups_per_dimension: granted.max_compute_workgroups_per_dimension
                as u64,
            max_storage_buffers_per_shader_stage: granted.max_storage_buffers_per_shader_stage,
        };

        let fault: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let record = |slot: &Arc<Mutex<Option<String>>>, msg: String| {
            if let Ok(mut s) = slot.lock()
                && s.is_none()
            {
                *s = Some(msg);
            }
        };
        let lost = Arc::clone(&fault);
        device.set_device_lost_callback(move |reason, message| {
            // Dropping the device at shutdown also reports "lost"; that is not a fault.
            if !matches!(reason, wgpu::DeviceLostReason::Destroyed) {
                record(&lost, format!("GPU device lost ({reason:?}): {message}"));
            }
        });
        let uncaptured = Arc::clone(&fault);
        device.on_uncaptured_error(Box::new(move |e: wgpu::Error| {
            if let Ok(mut s) = uncaptured.lock()
                && s.is_none()
            {
                *s = Some(format!("uncaptured GPU error: {e}"));
            }
        }));

        device.push_error_scope(wgpu::ErrorFilter::Validation);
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

        if let Some(e) = device.pop_error_scope().await {
            return Err(BlocksError::GpuUnavailable(format!(
                "built-in compute pipelines failed to compile: {e}"
            )));
        }

        Ok(Self {
            label,
            device,
            queue,
            limits,
            fault,
            lap_pipeline,
            dot_pipeline,
            axpy_pipeline,
        })
    }

    fn readback_f32(&self, src: &wgpu::Buffer, count: usize) -> Result<Vec<f32>> {
        let fail =
            |what: String| BlocksError::SolverFailure(format!("GPU readback failed: {what}"));
        self.ensure_healthy().map_err(|e| fail(e.to_string()))?;
        let byte_len = (count * std::mem::size_of::<f32>()) as u64;
        if byte_len > self.limits.max_buffer_size {
            return Err(fail(format!(
                "a {byte_len} byte staging buffer exceeds the device limit of {} bytes",
                self.limits.max_buffer_size
            )));
        }
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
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
        let validation = pollster::block_on(self.device.pop_error_scope());
        let oom = pollster::block_on(self.device.pop_error_scope());
        if let Some(e) = validation.or(oom) {
            return Err(fail(e.to_string()));
        }

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        // Poll with a deadline instead of blocking forever on a hung or lost device.
        let started = Instant::now();
        let mapped = loop {
            self.device.poll(wgpu::Maintain::Poll);
            match rx.try_recv() {
                Ok(res) => break res,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    return Err(fail("the map callback was dropped".into()));
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
            self.ensure_healthy().map_err(|e| fail(e.to_string()))?;
            let waited = started.elapsed();
            if waited > GPU_READBACK_TIMEOUT {
                return Err(fail(format!(
                    "no result after {} s; the GPU is not responding",
                    GPU_READBACK_TIMEOUT.as_secs()
                )));
            }
            if waited > Duration::from_millis(2) {
                std::thread::sleep(Duration::from_micros(100));
            } else {
                std::thread::yield_now();
            }
        };
        mapped.map_err(|e| fail(format!("map_async: {e}")))?;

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
        self.ensure_healthy()?;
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
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: y_buf.as_entire_binding(),
                },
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
        self.ensure_healthy()?;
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
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: partials_buf.as_entire_binding(),
                },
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
        self.ensure_healthy()?;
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
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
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

    #[test]
    fn buffer_plans_are_checked_against_limits_and_software_adapters_are_not_gpus() {
        // The WebGPU default limits: the ones a default fluid study used to exceed.
        let defaults = GpuLimits {
            max_buffer_size: 256 << 20,
            max_storage_buffer_binding_size: 128 << 20,
            max_compute_workgroups_per_dimension: 65_535,
            max_storage_buffers_per_shader_stage: 8,
        };
        let fits = GpuBufferPlan {
            what: "lbm",
            largest_buffer_bytes: 100 << 20,
            total_bytes: 300 << 20,
            workgroups: 4_000,
            storage_buffers: 6,
        };
        assert!(defaults.check(&fits).is_ok());
        // 3 M voxel slots x 19 populations x 4 bytes = 228 MiB: over the 128 MiB binding limit.
        let too_big = GpuBufferPlan {
            largest_buffer_bytes: 3_000_000 * 19 * 4,
            ..fits
        };
        let msg = defaults.check(&too_big).unwrap_err();
        assert!(msg.contains("storage buffer"), "{msg}");
        let too_many_groups = GpuBufferPlan {
            workgroups: 70_000,
            ..fits
        };
        assert!(
            defaults
                .check(&too_many_groups)
                .unwrap_err()
                .contains("workgroups")
        );
        let too_many_buffers = GpuBufferPlan {
            storage_buffers: 9,
            ..fits
        };
        assert!(defaults.check(&too_many_buffers).is_err());

        assert!(is_software_adapter(wgpu::DeviceType::Cpu));
        for t in [
            wgpu::DeviceType::DiscreteGpu,
            wgpu::DeviceType::IntegratedGpu,
            wgpu::DeviceType::VirtualGpu,
            wgpu::DeviceType::Other,
        ] {
            assert!(!is_software_adapter(t));
        }
    }

    #[test]
    fn device_errors_are_captured_and_a_faulted_backend_refuses_work() {
        let gpu = match WgpuBackend::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("Skipping GPU robustness check (no GPU adapter): {e}");
                return;
            }
        };
        // The device was granted the adapter's limits, never less than the WebGPU defaults.
        assert!(gpu.limits().max_storage_buffer_binding_size >= 128 << 20);
        gpu.ensure_healthy().unwrap();

        // A plan beyond the limits is refused before anything is created.
        let plan = GpuBufferPlan {
            what: "test kernel",
            largest_buffer_bytes: u64::MAX,
            total_bytes: u64::MAX,
            workgroups: 1,
            storage_buffers: 1,
        };
        assert_eq!(gpu.check_plan(&plan).unwrap_err().code(), "gpu_unavailable");

        // A validation error inside `guarded` is an error value, not a panic.
        let r = gpu.guarded("broken shader", || {
            gpu.device()
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("broken"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Borrowed("this is not wgsl")),
                })
        });
        let e = r.expect_err("a broken shader must be reported");
        assert_eq!(e.code(), "gpu_unavailable");
        assert!(e.to_string().contains("broken shader"), "{e}");
        // The backend is still healthy and usable afterwards.
        gpu.ensure_healthy().unwrap();
        assert!((gpu.dot_f64_hybrid(&[1.0, 2.0], &[3.0, 4.0]).unwrap() - 11.0).abs() < 1e-6);

        // Once a fault is recorded (device lost), every operation fails cleanly.
        *gpu.fault.lock().unwrap() = Some("GPU device lost (Unknown): test".into());
        assert_eq!(gpu.ensure_healthy().unwrap_err().code(), "gpu_unavailable");
        assert!(gpu.dot_f64_hybrid(&[1.0], &[1.0]).is_err());
        assert!(gpu.guarded("anything", || ()).is_err());
        assert!(
            gpu.check_plan(&GpuBufferPlan {
                largest_buffer_bytes: 1,
                total_bytes: 1,
                ..plan
            })
            .is_err()
        );
    }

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
