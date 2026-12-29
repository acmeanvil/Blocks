//! Compact VTK XML ImageData (`.vti`) writer for volumetric Blocks fields
//! (SDF, volume fraction, region IDs, stress, temperature, velocity, Gmsh sizing).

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
pub fn write_vti_from_grid(
    path: &Path,
    grid: &BrickGrid,
    extra_fields: &[VtiField],
) -> Result<()> {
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
        nx,
        ny,
        nz,
        grid.origin[0],
        grid.origin[1],
        grid.origin[2],
        h,
        h,
        h
    );
    let _ = writeln!(
        xml,
        r#"    <Piece Extent="0 {} 0 {} 0 {}">"#,
        nx, ny, nz
    );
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
