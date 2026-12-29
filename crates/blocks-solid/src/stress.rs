//! C3D8I incompatible-mode Cauchy stress recovery, staircase-suppressing SPR nodal smoothing,
//! and Top-K `EntityRef` / `FeatureRegion`-mapped hotspot extraction for Sprint & Puzzle.

use blocks_core::Hotspot;
use blocks_grid::{BrickGrid, unpack_region_id};
use rayon::prelude::*;

use crate::gmg::SolidGmgLevel;

#[derive(Clone, Copy, Debug)]
pub struct ElementStress {
    pub voxel_idx: usize,
    pub vol_frac: f32,
    pub center_m: [f32; 3],
    /// Cauchy stress tensor at element center `[sxx, syy, szz, sxy, syz, szx]` [Pa].
    pub cauchy_pa: [f32; 6],
    /// Center von Mises stress [Pa].
    pub von_mises_pa: f32,
    /// Maximum Gauss-point von Mises stress inside the element [Pa] (captures outer-fiber bending!).
    pub max_gauss_von_mises_pa: f32,
}

#[inline]
pub fn von_mises(s: [f64; 6]) -> f64 {
    let [sxx, syy, szz, sxy, syz, szx] = s;
    let d1 = sxx - syy;
    let d2 = syy - szz;
    let d3 = szz - sxx;
    (0.5 * (d1 * d1 + d2 * d2 + d3 * d3) + 3.0 * (sxy * sxy + syz * syz + szx * szx)).sqrt()
}

pub struct StressRecovery;

impl StressRecovery {
    /// Recover per-element C3D8I stresses (with bubble recovery), compute volume-weighted SPR
    /// nodal stresses to suppress staircase sliver spikes, and return `(stresses, peak_vm_pa, hotspots)`.
    pub(crate) fn recover(
        grid: &BrickGrid,
        fine: &SolidGmgLevel,
        elem_region_tags: &[u16],
        u: &[f32],
        top_k: usize,
    ) -> (Vec<ElementStress>, f64, Vec<Hotspot>) {
        let h = grid.voxel_size;
        let origin = grid.origin;
        let gp = 1.0 / 3.0f64.sqrt();

        // 1. Parallel per-element C3D8I stress recovery (Barlow center + 8 Gauss points)
        let stresses: Vec<ElementStress> = (0..fine.colored_nodes.len())
            .into_par_iter()
            .map(|e| {
                let nodes = fine.colored_nodes[e];
                let mut ue = [0.0f64; 24];
                for i in 0..8 {
                    let d = nodes[i] as usize * 3;
                    ue[i * 3] = u[d] as f64;
                    ue[i * 3 + 1] = u[d + 1] as f64;
                    ue[i * 3 + 2] = u[d + 2] as f64;
                }
                let sig_c = fine.elem_ref.stress_at(&ue, 0.0, 0.0, 0.0);
                let vm_c = von_mises(sig_c);

                let mut max_gp_vm = vm_c;
                for &sz in &[-gp, gp] {
                    for &sy in &[-gp, gp] {
                        for &sx in &[-gp, gp] {
                            let s_gp = fine.elem_ref.stress_at(&ue, sx, sy, sz);
                            max_gp_vm = max_gp_vm.max(von_mises(s_gp));
                        }
                    }
                }

                let ec = fine.colored_elem_coords[e];
                let center_m = [
                    origin[0] + (ec[0] as f32 + 0.5) * h,
                    origin[1] + (ec[1] as f32 + 0.5) * h,
                    origin[2] + (ec[2] as f32 + 0.5) * h,
                ];
                ElementStress {
                    voxel_idx: fine.colored_voxel_idx[e],
                    vol_frac: grid.vol_frac[fine.colored_voxel_idx[e]],
                    center_m,
                    cauchy_pa: [
                        sig_c[0] as f32,
                        sig_c[1] as f32,
                        sig_c[2] as f32,
                        sig_c[3] as f32,
                        sig_c[4] as f32,
                        sig_c[5] as f32,
                    ],
                    von_mises_pa: vm_c as f32,
                    max_gauss_von_mises_pa: max_gp_vm as f32,
                }
            })
            .collect();

        // 2. Superconvergent Patch Recovery (SPR) at Gauss points (`±1/sqrt(3)`) averaged to nodes:
        //    captures bending outer-fiber stress while filtering re-entrant voxel-corner spikes!
        let mut nodal_sig = vec![[0.0f64; 6]; fine.num_nodes];
        let mut nodal_w = vec![0.0f64; fine.num_nodes];
        for (e, es) in stresses.iter().enumerate() {
            let w = es.vol_frac.max(0.5) as f64;
            let nodes = fine.colored_nodes[e];
            let mut ue = [0.0f64; 24];
            for i in 0..8 {
                let d = nodes[i] as usize * 3;
                ue[i * 3] = u[d] as f64;
                ue[i * 3 + 1] = u[d + 1] as f64;
                ue[i * 3 + 2] = u[d + 2] as f64;
            }
            for i in 0..8 {
                let nid = nodes[i] as usize;
                let c = crate::element::NODE_COORDS[i];
                // Evaluate at the superconvergent 2x2x2 Gauss point closest to corner `i` (`±0.577`):
                let s_gp = fine
                    .elem_ref
                    .stress_at(&ue, gp * c[0], gp * c[1], gp * c[2]);
                let acc = &mut nodal_sig[nid];
                for comp in 0..6 {
                    acc[comp] += w * s_gp[comp];
                }
                nodal_w[nid] += w;
            }
        }

        // Compute smoothed nodal von Mises (skipping fully-clamped Dirichlet nodes where point-constraint
        // Poisson singularities occur)
        let mut nodal_vm = vec![0.0f64; fine.num_nodes];
        let mut peak_vm = 0.0f64;
        for nid in 0..fine.num_nodes {
            let all_fixed = fine.constrained[nid * 3]
                && fine.constrained[nid * 3 + 1]
                && fine.constrained[nid * 3 + 2];
            if nodal_w[nid] > 1e-12 {
                let inv = 1.0 / nodal_w[nid];
                let mut s = [0.0f64; 6];
                for comp in 0..6 {
                    s[comp] = nodal_sig[nid][comp] * inv;
                }
                let vm = von_mises(s);
                nodal_vm[nid] = vm;
                if !all_fixed {
                    peak_vm = peak_vm.max(vm);
                }
            }
        }

        // 3. Extract spatially separated Top-K hotspots mapped to nearest FeatureRegion / EntityRef!
        //    Use the element's mean SPR nodal stress (or Barlow center stress) so single-corner spikes
        //    on staircase edges don't distort peak reporting.
        let mut candidates: Vec<(usize, f64, [f32; 3], u16)> = Vec::with_capacity(stresses.len());
        for (e, es) in stresses.iter().enumerate() {
            let nodes = fine.colored_nodes[e];
            let mut sum_vm = 0.0f64;
            let mut free_cnt = 0usize;
            for &nid in &nodes {
                let n = nid as usize;
                let all_fixed = fine.constrained[n * 3]
                    && fine.constrained[n * 3 + 1]
                    && fine.constrained[n * 3 + 2];
                if !all_fixed {
                    sum_vm += nodal_vm[n];
                    free_cnt += 1;
                }
            }
            if free_cnt == 0 {
                continue;
            }
            let elem_spr_vm = (sum_vm / free_cnt as f64).max(es.von_mises_pa as f64);
            let rid = if elem_region_tags[e] != 0 {
                elem_region_tags[e]
            } else {
                unpack_region_id(grid.flags_region[es.voxel_idx])
            };
            candidates.push((e, elem_spr_vm, es.center_m, rid));
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

        let min_sep_sq = (4.0 * h) * (4.0 * h);
        let mut hotspots = Vec::with_capacity(top_k);
        for &(_, vm, pos, rid) in &candidates {
            if hotspots.len() >= top_k {
                break;
            }
            let too_close = hotspots.iter().any(|hs: &Hotspot| {
                let dx = hs.position_m[0] - pos[0];
                let dy = hs.position_m[1] - pos[1];
                let dz = hs.position_m[2] - pos[2];
                dx * dx + dy * dy + dz * dz < min_sep_sq
            });
            if too_close {
                continue;
            }
            let region = grid.regions.iter().find(|r| r.id == rid);
            hotspots.push(Hotspot {
                rank: hotspots.len() + 1,
                quantity: "von_mises_stress".into(),
                value_si: vm,
                position_m: pos,
                suggested_refine_radius_m: 3.0 * h,
                region_id: rid,
                region_name: region.map(|r| r.name.clone()),
                entity_ref: region.and_then(|r| r.entity_ref.clone()),
            });
        }

        (stresses, peak_vm, hotspots)
    }
}
