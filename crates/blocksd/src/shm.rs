//! Pre-allocated file-backed `mmap` shared-memory ring buffer for zero-copy volumetric
//! field transfer between `blocksd` and local CAD/FEM clients (Clay, Sprint, Puzzle).

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use blocks_core::{BlocksError, Result};
use blocks_engine::FieldBuffer;
use memmap2::{MmapMut, MmapOptions};
use serde::{Deserialize, Serialize};

/// Compact descriptor sent over JSON-RPC/HTTP pointing into the `mmap` shared-memory ring.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShmFieldDescriptor {
    pub shm_id: String,
    pub path: PathBuf,
    pub offset: usize,
    pub byte_len: usize,
    pub field_name: String,
    pub unit: String,
    pub origin_m: [f32; 3],
    pub voxel_size_m: f32,
    pub dims: [u32; 3],
    pub components: usize,
}

/// Pre-allocated ring buffer backed by a single `mmap` file.
pub struct ShmPool {
    path: PathBuf,
    capacity: usize,
    write_cursor: usize,
    mmap: MmapMut,
    next_id: AtomicU64,
    descriptors: HashMap<String, ShmFieldDescriptor>,
}

impl ShmPool {
    /// Allocate a new file-backed shared-memory ring buffer of `capacity_bytes` (aligned to 64 B).
    pub fn create(path: impl AsRef<Path>, capacity_bytes: usize) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let cap = capacity_bytes.max(1024 * 1024);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)?;
        file.set_len(cap as u64)?;
        // SAFETY: We own the newly created backing file and map its exact truncated length.
        let mmap = unsafe { MmapOptions::new().len(cap).map_mut(&file)? };
        Ok(Self {
            path,
            capacity: cap,
            write_cursor: 0,
            mmap,
            next_id: AtomicU64::new(1),
            descriptors: HashMap::new(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Write a `FieldBuffer` into the ring buffer at a 64-byte aligned offset and return its descriptor.
    pub fn write_field(&mut self, field: &FieldBuffer) -> Result<ShmFieldDescriptor> {
        let bytes: &[u8] = bytemuck::cast_slice(&field.data);
        let byte_len = bytes.len();
        if byte_len > self.capacity {
            return Err(BlocksError::InvalidParameter(format!(
                "field '{}' ({} bytes) exceeds shm ring capacity ({} bytes)",
                field.field_name, byte_len, self.capacity
            )));
        }
        // Align cursor to 64 bytes for SIMD / GPU upload friendliness.
        let mut offset = (self.write_cursor + 63) & !63;
        if offset + byte_len > self.capacity {
            offset = 0;
        }
        self.mmap[offset..offset + byte_len].copy_from_slice(bytes);
        self.mmap.flush_async_range(offset, byte_len)?;
        self.write_cursor = offset + byte_len;

        let id = format!("shm_{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let desc = ShmFieldDescriptor {
            shm_id: id.clone(),
            path: self.path.clone(),
            offset,
            byte_len,
            field_name: field.field_name.clone(),
            unit: field.unit.clone(),
            origin_m: field.origin_m,
            voxel_size_m: field.voxel_size_m,
            dims: field.dims,
            components: field.components,
        };
        self.descriptors.insert(id, desc.clone());
        Ok(desc)
    }

    pub fn get_descriptor(&self, shm_id: &str) -> Option<&ShmFieldDescriptor> {
        self.descriptors.get(shm_id)
    }
}

impl Drop for ShmPool {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Client-side zero-copy `mmap` reader: maps `[offset .. offset + byte_len]` and returns the `f32` values.
pub fn read_field_f32(desc: &ShmFieldDescriptor) -> Result<Vec<f32>> {
    if !desc.byte_len.is_multiple_of(4) {
        return Err(BlocksError::InvalidParameter(
            "shm field byte_len is not a multiple of sizeof(f32)".into(),
        ));
    }
    let file = File::open(&desc.path)?;
    // SAFETY: Read-only mapping of the descriptor's exact byte range written by `blocksd`.
    let mmap = unsafe {
        MmapOptions::new()
            .offset(desc.offset as u64)
            .len(desc.byte_len)
            .map(&file)?
    };
    let slice: &[f32] = bytemuck::cast_slice(&mmap[..desc.byte_len]);
    Ok(slice.to_vec())
}
