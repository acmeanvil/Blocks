//! Result fields of a solved study: which exist, their values on the voxel slots of the grid,
//! and their values at a probe point. Names, units, kinds and labels come from
//! `blocks_core::result_fields`; nothing here invents a unit.

use blocks_core::capabilities::{
    FIELD_DISPLACEMENT, FIELD_DISPLACEMENT_MAGNITUDE, FIELD_HEAT_FLUX_MAGNITUDE, FIELD_PRESSURE,
    FIELD_SAFETY_FACTOR, FIELD_SDF, FIELD_TEMPERATURE, FIELD_VELOCITY, FIELD_VELOCITY_MAGNITUDE,
    FIELD_VON_MISES, MODE_SHAPE_PREFIX,
};
use blocks_core::{
    BlocksError, Material, Physics, Result, ResultFieldKind, field_unit, mode_shape_index,
};
use blocks_fluid::FluidResult;
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, EMPTY_BRICK};
use blocks_solid::{ModalResult, NodalVoxelMap};
use rayon::prelude::*;

use crate::session::CachedSolveField;

/// Smallest solid fraction of a voxel whose temperature is an unknown of the thermal solve.
const THERMAL_ACTIVE_FRACTION: f32 = blocks_thermal::operator::V_MIN;
/// Below this stress [Pa] a safety factor is not reported (it would be unbounded).
pub(crate) const MIN_STRESS_FOR_SAFETY_FACTOR_PA: f64 = 1.0;

/// One field on the voxel slots of the study's grid.
pub(crate) struct SlotField {
    pub name: String,
    pub unit: String,
    pub kind: ResultFieldKind,
    pub label: String,
    /// `components` values per voxel slot, interleaved.
    pub data: Vec<f32>,
    /// Which slots hold a value of the field (the others hold `outside_value`).
    pub valid: Vec<bool>,
    /// What a dense export writes where the grid has no brick at all.
    pub outside_value: f32,
}

impl SlotField {
    pub fn components(&self) -> usize {
        self.kind.components()
    }

    /// Value at a slot, if the field has one there.
    pub fn value_at(&self, slot: usize) -> Option<crate::types::FieldValue> {
        if !self.valid.get(slot).copied().unwrap_or(false) {
            return None;
        }
        match self.kind {
            ResultFieldKind::Scalar => {
                let v = *self.data.get(slot)? as f64;
                v.is_finite().then_some(crate::types::FieldValue::Scalar(v))
            }
            ResultFieldKind::Vector => {
                let v = self.data.get(slot * 3..slot * 3 + 3)?;
                let v = [v[0] as f64, v[1] as f64, v[2] as f64];
                v.iter()
                    .all(|c| c.is_finite())
                    .then_some(crate::types::FieldValue::Vector(v))
            }
        }
    }

    /// Smallest and largest value over the valid slots (of the magnitude, for a vector).
    pub fn range(&self) -> (Option<f64>, Option<f64>) {
        let c = self.components();
        let (lo, hi) = (0..self.valid.len())
            .into_par_iter()
            .filter(|&i| self.valid[i])
            .filter_map(|i| {
                let v = if c == 1 {
                    self.data[i] as f64
                } else {
                    let s = &self.data[i * 3..i * 3 + 3];
                    ((s[0] as f64).powi(2) + (s[1] as f64).powi(2) + (s[2] as f64).powi(2)).sqrt()
                };
                v.is_finite().then_some((v, v))
            })
            .reduce(
                || (f64::INFINITY, f64::NEG_INFINITY),
                |a, b| (a.0.min(b.0), a.1.max(b.1)),
            );
        if lo <= hi {
            (Some(lo), Some(hi))
        } else {
            (None, None)
        }
    }
}

fn absent(name: &str, why: &str) -> BlocksError {
    BlocksError::InvalidParameter(format!("field '{name}' is not available: {why}"))
}

fn describe(physics: Physics, name: &str) -> Option<(ResultFieldKind, String)> {
    let template = mode_shape_index(name).map(|_| format!("{MODE_SHAPE_PREFIX}<n>"));
    let listed = template.as_deref().unwrap_or(name);
    blocks_core::result_fields(physics)
        .into_iter()
        .find(|f| f.name == listed)
        .map(|f| {
            let label = match mode_shape_index(name) {
                Some(n) => format!("{} {n}", f.label),
                None => f.label,
            };
            (f.kind, label)
        })
}

fn finish(
    physics: Physics,
    name: &str,
    data: Vec<f32>,
    valid: Vec<bool>,
    outside_value: f32,
) -> Result<SlotField> {
    let (kind, label) = if name == FIELD_SDF {
        (ResultFieldKind::Scalar, "Signed distance".to_string())
    } else {
        describe(physics, name).ok_or_else(|| absent(name, "unknown field name"))?
    };
    let unit = field_unit(name)
        .ok_or_else(|| absent(name, "no unit is registered for it"))?
        .to_string();
    Ok(SlotField {
        name: name.to_string(),
        unit,
        kind,
        label,
        data,
        valid,
        outside_value,
    })
}

fn flatten(v: &[[f32; 3]]) -> Vec<f32> {
    let mut out = Vec::with_capacity(v.len() * 3);
    for c in v {
        out.extend_from_slice(c);
    }
    out
}

fn magnitude(v: &[[f32; 3]]) -> Vec<f32> {
    v.par_iter()
        .map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt())
        .collect()
}

fn from_options_vec(v: Vec<Option<[f32; 3]>>) -> (Vec<[f32; 3]>, Vec<bool>) {
    let valid = v.iter().map(Option::is_some).collect();
    (
        v.into_iter().map(|o| o.unwrap_or([0.0; 3])).collect(),
        valid,
    )
}

/// Mode shape `index` (1-based) on the voxels, scaled so its largest nodal displacement is 1.
fn mode_shape(
    name: &str,
    modal: &ModalResult,
    map: &NodalVoxelMap,
    index: usize,
) -> Result<(Vec<[f32; 3]>, Vec<bool>)> {
    let shape = index
        .checked_sub(1)
        .and_then(|i| modal.mode_shapes.get(i))
        .ok_or_else(|| {
            absent(
                name,
                &format!("the study has {} computed mode(s)", modal.mode_shapes.len()),
            )
        })?;
    let peak = shape
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| ((c[0] as f64).powi(2) + (c[1] as f64).powi(2) + (c[2] as f64).powi(2)).sqrt())
        .fold(0.0f64, f64::max);
    if !(peak.is_finite() && peak > 0.0) {
        return Err(absent(name, "the mode shape is zero or not finite"));
    }
    let scaled: Vec<f32> = shape.iter().map(|&v| (v as f64 / peak) as f32).collect();
    Ok(from_options_vec(map.vector(&scaled)))
}

/// Slot one step along `axis` from `slot`, across brick borders.
fn neighbor_slot(grid: &BrickGrid, slot: usize, axis: usize, sign: i32) -> Option<usize> {
    let bid = slot / BRICK_VOL;
    let li = slot % BRICK_VOL;
    let mut l = [
        (li % BRICK_DIM) as i32,
        ((li / BRICK_DIM) % BRICK_DIM) as i32,
        (li / (BRICK_DIM * BRICK_DIM)) as i32,
    ];
    l[axis] += sign;
    let mut d = [1usize; 3];
    if l[axis] < 0 {
        d[axis] = 0;
        l[axis] = BRICK_DIM as i32 - 1;
    } else if l[axis] >= BRICK_DIM as i32 {
        d[axis] = 2;
        l[axis] = 0;
    }
    let nb = grid.brick_adj[bid][d[2] * 9 + d[1] * 3 + d[0]];
    (nb != EMPTY_BRICK).then(|| {
        nb as usize * BRICK_VOL
            + l[0] as usize
            + BRICK_DIM * (l[1] as usize + BRICK_DIM * l[2] as usize)
    })
}

/// `k |grad T|` [W/m^2] by differences of the voxel temperatures: central where both
/// neighbours along an axis are solid voxels, one-sided at the surface. A voxel has a value
/// when it is at least half solid and has a solid neighbour along some axis.
fn heat_flux_magnitude(grid: &BrickGrid, temp_k: &[f32], k_w_mk: f64) -> (Vec<f32>, Vec<bool>) {
    let h = grid.voxel_size as f64;
    let solid = |i: usize| grid.vol_frac[i] >= 0.5 && temp_k[i].is_finite();
    let out: Vec<(f32, bool)> = (0..grid.total_voxel_slots())
        .into_par_iter()
        .map(|i| {
            if !solid(i) {
                return (0.0, false);
            }
            let t = temp_k[i] as f64;
            let (mut g2, mut any) = (0.0f64, false);
            for axis in 0..3 {
                let lo = neighbor_slot(grid, i, axis, -1).filter(|&n| solid(n));
                let hi = neighbor_slot(grid, i, axis, 1).filter(|&n| solid(n));
                let g = match (lo, hi) {
                    (Some(a), Some(b)) => (temp_k[b] as f64 - temp_k[a] as f64) / (2.0 * h),
                    (Some(a), None) => (t - temp_k[a] as f64) / h,
                    (None, Some(b)) => (temp_k[b] as f64 - t) / h,
                    (None, None) => continue,
                };
                any = true;
                g2 += g * g;
            }
            ((k_w_mk * g2.sqrt()) as f32, any)
        })
        .collect();
    (
        out.iter().map(|o| o.0).collect(),
        out.iter().map(|o| o.1).collect(),
    )
}

fn fluid_field(physics: Physics, name: &str, res: &FluidResult) -> Option<Result<SlotField>> {
    let valid = || res.is_fluid.clone();
    Some(match name {
        FIELD_VELOCITY => finish(physics, name, flatten(&res.velocity_m_s), valid(), 0.0),
        FIELD_VELOCITY_MAGNITUDE => {
            finish(physics, name, magnitude(&res.velocity_m_s), valid(), 0.0)
        }
        FIELD_PRESSURE => finish(physics, name, res.pressure_pa.clone(), valid(), 0.0),
        _ => return None,
    })
}

/// The names of the fields that exist for this solved study, in capability order.
pub(crate) fn available_names(
    physics: Physics,
    field: &CachedSolveField,
    solid_material: Option<&Material>,
) -> Vec<String> {
    let mut names = Vec::new();
    for f in blocks_core::result_fields(physics) {
        if f.name.contains("<n>") {
            let modes = match field {
                CachedSolveField::Solid { modal, .. } => {
                    modal.as_ref().map_or(0, |m| m.mode_shapes.len())
                }
                CachedSolveField::Modal { modal, .. } => modal.mode_shapes.len(),
                _ => 0,
            };
            names.extend((1..=modes).map(|n| f.name.replace("<n>", &n.to_string())));
            continue;
        }
        let exists = match (field, f.name.as_str()) {
            (CachedSolveField::Modal { .. }, _) => false,
            (CachedSolveField::Solid { .. }, FIELD_SAFETY_FACTOR) => {
                solid_material.is_some_and(|m| m.yield_strength_pa.is_some())
            }
            (CachedSolveField::Thermal { .. }, FIELD_HEAT_FLUX_MAGNITUDE) => {
                solid_material.is_some_and(|m| m.thermal_conductivity_w_mk.is_some())
            }
            _ => true,
        };
        if exists {
            names.push(f.name);
        }
    }
    names
}

/// Values of the field `name` on the voxel slots of `grid`. A field the study does not have
/// is `InvalidParameter` with the reason (callers that list fields treat that as "absent").
pub(crate) fn slot_field(
    physics: Physics,
    grid: &BrickGrid,
    field: &CachedSolveField,
    solid_material: Option<&Material>,
    name: &str,
) -> Result<SlotField> {
    let slots = grid.total_voxel_slots();
    if name == FIELD_SDF {
        return finish(
            physics,
            name,
            grid.phi.clone(),
            vec![true; slots],
            10.0 * grid.voxel_size,
        );
    }
    let unknown = || absent(name, &format!("a {physics:?} study has no such field"));
    match field {
        CachedSolveField::Solid {
            result,
            modal,
            voxel_vm_pa,
            voxel_map,
            modal_map,
        } => {
            let has = || {
                (0..slots)
                    .map(|i| voxel_map.has_value(i))
                    .collect::<Vec<bool>>()
            };
            match name {
                FIELD_VON_MISES => finish(physics, name, voxel_vm_pa.clone(), has(), 0.0),
                FIELD_DISPLACEMENT | FIELD_DISPLACEMENT_MAGNITUDE => {
                    let (u, valid) =
                        from_options_vec(voxel_map.vector(&result.nodal_displacement_m));
                    let data = if name == FIELD_DISPLACEMENT {
                        flatten(&u)
                    } else {
                        magnitude(&u)
                    };
                    finish(physics, name, data, valid, 0.0)
                }
                FIELD_SAFETY_FACTOR => {
                    let yield_pa = solid_material
                        .and_then(|m| m.yield_strength_pa)
                        .ok_or_else(|| absent(name, "the solid material has no yield strength"))?;
                    let mut valid = has();
                    let data: Vec<f32> = voxel_vm_pa
                        .iter()
                        .zip(valid.iter_mut())
                        .map(|(&vm, ok)| {
                            if *ok && vm as f64 > MIN_STRESS_FOR_SAFETY_FACTOR_PA {
                                (yield_pa / vm as f64) as f32
                            } else {
                                // An unstressed voxel has no finite safety factor.
                                *ok = false;
                                0.0
                            }
                        })
                        .collect();
                    finish(physics, name, data, valid, 0.0)
                }
                _ => match (mode_shape_index(name), modal) {
                    (Some(n), Some(m)) => {
                        let map = modal_map.as_ref().unwrap_or(voxel_map);
                        let (u, valid) = mode_shape(name, m, map, n)?;
                        finish(physics, name, flatten(&u), valid, 0.0)
                    }
                    (Some(_), None) => Err(absent(
                        name,
                        "the study was solved without modal_modes, so it has no mode shapes",
                    )),
                    _ => Err(unknown()),
                },
            }
        }
        CachedSolveField::Modal { modal, modal_map } => match mode_shape_index(name) {
            Some(n) => {
                let (u, valid) = mode_shape(name, modal, modal_map, n)?;
                finish(physics, name, flatten(&u), valid, 0.0)
            }
            None if describe(physics, name).is_some() => Err(absent(
                name,
                "this was a modal-only solve (no load), which has mode shapes but no static result",
            )),
            None => Err(unknown()),
        },
        CachedSolveField::Thermal { result } => {
            let valid = || {
                grid.vol_frac
                    .iter()
                    .map(|&v| v >= THERMAL_ACTIVE_FRACTION)
                    .collect::<Vec<bool>>()
            };
            match name {
                FIELD_TEMPERATURE => {
                    finish(physics, name, result.temperature_k.clone(), valid(), 0.0)
                }
                FIELD_HEAT_FLUX_MAGNITUDE => {
                    let k = solid_material
                        .and_then(|m| m.thermal_conductivity_w_mk)
                        .ok_or_else(|| {
                            absent(name, "the solid material has no thermal conductivity")
                        })?;
                    let (data, valid) = heat_flux_magnitude(grid, &result.temperature_k, k);
                    finish(physics, name, data, valid, 0.0)
                }
                _ => Err(unknown()),
            }
        }
        CachedSolveField::Fluid { result } => {
            fluid_field(physics, name, result).unwrap_or_else(|| Err(unknown()))
        }
        CachedSolveField::Cht { result } => match name {
            FIELD_TEMPERATURE => {
                let valid = (0..slots)
                    .map(|i| result.fluid.is_fluid[i] || grid.vol_frac[i] > 0.0)
                    .collect();
                // 293.15 K outside the grid is the value this field has always been padded with.
                finish(physics, name, result.temperature_k.clone(), valid, 293.15)
            }
            _ => fluid_field(physics, name, &result.fluid).unwrap_or_else(|| Err(unknown())),
        },
    }
}

/// Scatter a slot field onto the dense `nx * ny * nz` box of the grid (x fastest), vector
/// components interleaved.
pub(crate) fn scatter(grid: &BrickGrid, f: &SlotField, dims: [usize; 3]) -> Vec<f32> {
    let c = f.components();
    let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
    let mut out = vec![f.outside_value; nx * ny * nz * c];
    for (b_id, &[bx, by, bz]) in grid.brick_coords.iter().enumerate() {
        let base = b_id * BRICK_VOL;
        let gx0 = bx as usize * BRICK_DIM;
        let gy0 = by as usize * BRICK_DIM;
        let gz0 = bz as usize * BRICK_DIM;
        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                let row = nx * (gy0 + ly + ny * (gz0 + lz));
                for lx in 0..BRICK_DIM {
                    let s = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                    let d = (gx0 + lx + row) * c;
                    if (s + 1) * c <= f.data.len() {
                        out[d..d + c].copy_from_slice(&f.data[s * c..(s + 1) * c]);
                    }
                }
            }
        }
    }
    out
}
