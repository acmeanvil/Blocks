//! `blocks-grid`: Shared `8³` brick-sparse voxel backbone for both Track A (GMG)
//! and Track B (LBM), with precomputed 27-neighbor brick adjacency, exact 25-FLOP
//! SDF cut-cell volume/area integration, 1:1 brick GMG hierarchy, and dirty-brick diffing.

pub mod brick;
pub mod cutcell;
pub mod gmg;

pub use brick::{
    BRICK_DIM, BRICK_VOL, BrickGrid, CELL_CUT_BOUNDARY, CELL_INTERIOR_FLUID, CELL_INTERIOR_SOLID,
    CELL_VOID, DirtyUpdateReport, DomainMode, EMPTY_BRICK, GridStats, pack_flags_region,
    unpack_cell_class, unpack_region_id,
};
pub use cutcell::cube_plane_vol_area;
pub use gmg::GmgBrickHierarchy;
