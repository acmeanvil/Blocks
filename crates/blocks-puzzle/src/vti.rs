//! Field writers for study bundles: VTK XML ImageData (`.vti`) on the dense voxel grid, and a
//! CSV with one row per non-empty voxel (SDF, volume fraction, region id and solver fields).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use blocks_core::Result;
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, EMPTY_BRICK, unpack_region_id};

/// Extra per-active-voxel field (aligned with `BrickGrid` SoA indexing: `active_bricks * 512 * components`)
/// to scatter onto the dense `.vti` bounding box.
#[derive(Clone, Debug)]
pub struct VtiField {
    pub name: String,
    pub role: String,
    pub unit: String,
    pub components: usize,
    pub values: Vec<f32>,
    pub default_value: f32,
}

/// Write a standard VTK XML `ImageData` (`.vti`) file containing `sdf_m`, `volume_fraction`,
/// `region_id`, and any additional solver fields.
pub fn write_vti_from_grid(path: &Path, grid: &BrickGrid, extra_fields: &[VtiField]) -> Result<()> {
    let nx = grid.brick_dims[0] as usize * BRICK_DIM;
    let ny = grid.brick_dims[1] as usize * BRICK_DIM;
    let nz = grid.brick_dims[2] as usize * BRICK_DIM;
    let total = nx * ny * nz;
    let h = grid.voxel_size;
    let [nbx, nby, _nbz] = [
        grid.brick_dims[0] as usize,
        grid.brick_dims[1] as usize,
        grid.brick_dims[2] as usize,
    ];

    let mut sdf = vec![10.0 * h; total];
    let mut vol = vec![0.0f32; total];
    let mut region = vec![0u16; total];
    let mut extras: Vec<Vec<f32>> = extra_fields
        .iter()
        .map(|f| vec![f.default_value; total * f.components])
        .collect();

    for (b_id, &[bx, by, bz]) in grid.brick_coords.iter().enumerate() {
        let base = b_id * BRICK_VOL;
        let gx0 = bx as usize * BRICK_DIM;
        let gy0 = by as usize * BRICK_DIM;
        let gz0 = bz as usize * BRICK_DIM;
        for lz in 0..BRICK_DIM {
            let gz = gz0 + lz;
            for ly in 0..BRICK_DIM {
                let gy = gy0 + ly;
                let row_dst = nx * (gy + ny * gz);
                for lx in 0..BRICK_DIM {
                    let gx = gx0 + lx;
                    let src = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                    let dst = gx + row_dst;
                    sdf[dst] = grid.phi[src];
                    vol[dst] = grid.vol_frac[src];
                    region[dst] = unpack_region_id(grid.flags_region[src]);
                    for (fi, ef) in extra_fields.iter().enumerate() {
                        let c = ef.components;
                        if (src + 1) * c <= ef.values.len() {
                            for k in 0..c {
                                extras[fi][dst * c + k] = ef.values[src * c + k];
                            }
                        }
                    }
                }
            }
        }
    }

    // Keep track of unused coarse_dir check just for safety
    let _ = (nbx, nby, EMPTY_BRICK);

    let mut xml = String::with_capacity(total * 16);
    let _ = writeln!(xml, r#"<?xml version="1.0"?>"#);
    let _ = writeln!(
        xml,
        r#"<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">"#
    );
    let _ = writeln!(
        xml,
        r#"  <ImageData WholeExtent="0 {} 0 {} 0 {}" Origin="{} {} {}" Spacing="{} {} {}">"#,
        nx, ny, nz, grid.origin[0], grid.origin[1], grid.origin[2], h, h, h
    );
    let _ = writeln!(xml, r#"    <Piece Extent="0 {} 0 {} 0 {}">"#, nx, ny, nz);
    let _ = writeln!(xml, r#"      <CellData Scalars="sdf_m">"#);

    write_f32_array(&mut xml, "sdf_m", 1, &sdf);
    write_f32_array(&mut xml, "volume_fraction", 1, &vol);
    write_u16_array(&mut xml, "region_id", &region);
    for (fi, ef) in extra_fields.iter().enumerate() {
        write_f32_array(&mut xml, &ef.name, ef.components, &extras[fi]);
    }

    let _ = writeln!(xml, r#"      </CellData>"#);
    let _ = writeln!(xml, r#"    </Piece>"#);
    let _ = writeln!(xml, r#"  </ImageData>"#);
    let _ = writeln!(xml, r#"</VTKFile>"#);

    fs::write(path, xml)?;
    Ok(())
}

/// Write `blocks_fields.csv`: a header row, then one row per voxel with `volume_fraction > 0`.
/// Columns are the voxel-centre coordinates in metres, `sdf_m`, `volume_fraction`, `region_id`
/// and every extra field (vector fields as `<name>_x`, `_y`, `_z`). Returns the column
/// descriptions (`name [unit]`) in file order.
///
/// A CSV has no place for per-column units, so the first line is a `#` comment listing them.
pub fn write_fields_csv(
    path: &Path,
    grid: &BrickGrid,
    extra_fields: &[VtiField],
) -> Result<Vec<String>> {
    let h = grid.voxel_size;
    let mut columns: Vec<(String, String)> = vec![
        ("x_m".into(), "m".into()),
        ("y_m".into(), "m".into()),
        ("z_m".into(), "m".into()),
        ("sdf_m".into(), "m".into()),
        ("volume_fraction".into(), "1".into()),
        ("region_id".into(), "1".into()),
    ];
    const AXES: [&str; 3] = ["x", "y", "z"];
    for f in extra_fields {
        if f.components == 1 {
            columns.push((f.name.clone(), f.unit.clone()));
        } else {
            for k in 0..f.components {
                let suffix = AXES
                    .get(k)
                    .map(|a| (*a).to_string())
                    .unwrap_or_else(|| k.to_string());
                columns.push((format!("{}_{suffix}", f.name), f.unit.clone()));
            }
        }
    }
    let described: Vec<String> = columns.iter().map(|(n, u)| format!("{n} [{u}]")).collect();

    let mut out = String::new();
    let _ = writeln!(out, "# units: {}", described.join(", "));
    let names: Vec<&str> = columns.iter().map(|(n, _)| n.as_str()).collect();
    let _ = writeln!(out, "{}", names.join(","));
    for (b_id, &[bx, by, bz]) in grid.brick_coords.iter().enumerate() {
        let base = b_id * BRICK_VOL;
        for lz in 0..BRICK_DIM {
            let z = grid.origin[2] + ((bz as usize * BRICK_DIM + lz) as f32 + 0.5) * h;
            for ly in 0..BRICK_DIM {
                let y = grid.origin[1] + ((by as usize * BRICK_DIM + ly) as f32 + 0.5) * h;
                for lx in 0..BRICK_DIM {
                    let src = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                    if grid.vol_frac[src] <= 0.0 {
                        continue;
                    }
                    let x = grid.origin[0] + ((bx as usize * BRICK_DIM + lx) as f32 + 0.5) * h;
                    let _ = write!(
                        out,
                        "{x:.6e},{y:.6e},{z:.6e},{:.5e},{:.5e},{}",
                        grid.phi[src],
                        grid.vol_frac[src],
                        unpack_region_id(grid.flags_region[src])
                    );
                    for f in extra_fields {
                        let c = f.components;
                        for k in 0..c {
                            let v = if (src + 1) * c <= f.values.len() {
                                f.values[src * c + k]
                            } else {
                                f.default_value
                            };
                            let _ = write!(out, ",{v:.5e}");
                        }
                    }
                    out.push('\n');
                }
            }
        }
    }
    fs::write(path, out)?;
    Ok(described)
}

fn write_f32_array(xml: &mut String, name: &str, components: usize, data: &[f32]) {
    let _ = writeln!(
        xml,
        r#"        <DataArray type="Float32" Name="{name}" NumberOfComponents="{components}" format="ascii">"#
    );
    for chunk in data.chunks(12) {
        xml.push_str("          ");
        for (i, v) in chunk.iter().enumerate() {
            if i > 0 {
                xml.push(' ');
            }
            let _ = write!(xml, "{v:.5e}");
        }
        xml.push('\n');
    }
    let _ = writeln!(xml, r#"        </DataArray>"#);
}

fn write_u16_array(xml: &mut String, name: &str, data: &[u16]) {
    let _ = writeln!(
        xml,
        r#"        <DataArray type="UInt16" Name="{name}" NumberOfComponents="1" format="ascii">"#
    );
    for chunk in data.chunks(16) {
        xml.push_str("          ");
        for (i, v) in chunk.iter().enumerate() {
            if i > 0 {
                xml.push(' ');
            }
            let _ = write!(xml, "{v}");
        }
        xml.push('\n');
    }
    let _ = writeln!(xml, r#"        </DataArray>"#);
}
