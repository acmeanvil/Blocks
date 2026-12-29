//! Deterministic Rayon CPU fallback backend mirroring the exact WGSL `10³` halo brick algorithms.

use blocks_core::{BlocksError, Result};
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, EMPTY_BRICK};
use rayon::prelude::*;

use crate::ComputeBackend;

pub struct CpuBackend {
    label: String,
}

impl CpuBackend {
    pub fn new() -> Self {
        let threads = rayon::current_num_threads();
        Self {
            label: format!("cpu (Rayon, {threads} threads)"),
        }
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn tile_index(tx: usize, ty: usize, tz: usize) -> usize {
    tx + 10 * (ty + 10 * tz)
}

#[inline]
fn local_index(lx: usize, ly: usize, lz: usize) -> usize {
    lx + BRICK_DIM * (ly + BRICK_DIM * lz)
}

impl ComputeBackend for CpuBackend {
    fn name(&self) -> &str {
        &self.label
    }

    fn is_gpu(&self) -> bool {
        false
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

        let mut out = vec![0.0f32; total];
        let inv_h2 = 1.0 / (grid.voxel_size * grid.voxel_size);

        out.par_chunks_mut(BRICK_VOL)
            .enumerate()
            .for_each(|(bid, dst)| {
                let adj = &grid.brick_adj[bid];
                // Load 10³ padded tile (brick + 1-voxel halo from 27-neighbor adjacency table).
                let mut tile = [0.0f32; 1000];
                let mut tile_vol = [0.0f32; 1000];
                for tz in 0..10usize {
                    let (dz, lz) = match tz {
                        0 => (0usize, 7usize),
                        9 => (2usize, 0usize),
                        _ => (1usize, tz - 1),
                    };
                    for ty in 0..10usize {
                        let (dy, ly) = match ty {
                            0 => (0usize, 7usize),
                            9 => (2usize, 0usize),
                            _ => (1usize, ty - 1),
                        };
                        for tx in 0..10usize {
                            let (dx, lx) = match tx {
                                0 => (0usize, 7usize),
                                9 => (2usize, 0usize),
                                _ => (1usize, tx - 1),
                            };
                            let nb = adj[dz * 9 + dy * 3 + dx];
                            if nb != EMPTY_BRICK {
                                let src_i = nb as usize * BRICK_VOL + local_index(lx, ly, lz);
                                let ti = tile_index(tx, ty, tz);
                                tile[ti] = x[src_i];
                                tile_vol[ti] = grid.vol_frac[src_i];
                            }
                        }
                    }
                }

                // Evaluate volume-weighted 7-point Laplacian purely out of the 10³ tile.
                for lz in 0..BRICK_DIM {
                    let tz = lz + 1;
                    for ly in 0..BRICK_DIM {
                        let ty = ly + 1;
                        for lx in 0..BRICK_DIM {
                            let tx = lx + 1;
                            let ci = tile_index(tx, ty, tz);
                            let vc = tile_vol[ci];
                            if vc <= 0.0 {
                                dst[local_index(lx, ly, lz)] = 0.0;
                                continue;
                            }
                            let xc = tile[ci];
                            let neighbors = [
                                tile_index(tx - 1, ty, tz),
                                tile_index(tx + 1, ty, tz),
                                tile_index(tx, ty - 1, tz),
                                tile_index(tx, ty + 1, tz),
                                tile_index(tx, ty, tz - 1),
                                tile_index(tx, ty, tz + 1),
                            ];
                            let mut acc = 0.0f32;
                            for ni in neighbors {
                                let vn = tile_vol[ni];
                                if vn > 0.0 {
                                    // Harmonic-like face weight: 0.5 * (vc + vn)
                                    let w = 0.5 * (vc + vn);
                                    acc += w * (xc - tile[ni]);
                                }
                            }
                            dst[local_index(lx, ly, lz)] = acc * inv_h2;
                        }
                    }
                }
            });

        Ok(out)
    }

    fn dot_f64_hybrid(&self, a: &[f32], b: &[f32]) -> Result<f64> {
        if a.len() != b.len() {
            return Err(BlocksError::InvalidParameter(format!(
                "dot_f64 len mismatch: {} != {}",
                a.len(),
                b.len()
            )));
        }
        let sum: f64 = a
            .par_chunks(BRICK_VOL)
            .zip(b.par_chunks(BRICK_VOL))
            .map(|(ca, cb)| {
                let mut local = 0.0f64;
                for (&va, &vb) in ca.iter().zip(cb.iter()) {
                    local += (va as f64) * (vb as f64);
                }
                local
            })
            .sum();
        Ok(sum)
    }

    fn axpy(&self, y: &mut [f32], x: &[f32], alpha: f32) -> Result<()> {
        if y.len() != x.len() {
            return Err(BlocksError::InvalidParameter(format!(
                "axpy len mismatch: {} != {}",
                y.len(),
                x.len()
            )));
        }
        y.par_iter_mut().zip(x.par_iter()).for_each(|(yi, &xi)| {
            *yi += alpha * xi;
        });
        Ok(())
    }
}
