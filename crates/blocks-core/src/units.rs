//! SI unit strings used by every Blocks surface.
//!
//! These constants are the single source of the unit text: the feature table behind
//! `StudySpec::validate`, `capabilities()`, `interpreted_features`, comparison reports and field
//! buffers all use them, and other surfaces (daemon, MCP, CLI) echo what `capabilities()` lists.

pub const DIMENSIONLESS: &str = "1";
pub const METRE: &str = "m";
pub const SQUARE_METRE: &str = "m^2";
pub const KILOGRAM: &str = "kg";
pub const KILOGRAM_PER_CUBIC_METRE: &str = "kg/m^3";
pub const NEWTON: &str = "N";
pub const NEWTON_PER_CUBIC_METRE: &str = "N/m^3";
pub const PASCAL: &str = "Pa";
pub const PASCAL_SECOND: &str = "Pa*s";
pub const KELVIN: &str = "K";
pub const PER_KELVIN: &str = "1/K";
pub const WATT: &str = "W";
pub const WATT_PER_SQUARE_METRE: &str = "W/m^2";
pub const WATT_PER_CUBIC_METRE: &str = "W/m^3";
pub const WATT_PER_SQUARE_METRE_KELVIN: &str = "W/(m^2*K)";
pub const WATT_PER_METRE_KELVIN: &str = "W/(m*K)";
pub const JOULE_PER_KILOGRAM_KELVIN: &str = "J/(kg*K)";
pub const METRE_PER_SECOND: &str = "m/s";
pub const METRE_PER_SECOND_SQUARED: &str = "m/s^2";
pub const HERTZ: &str = "Hz";
pub const MILLISECOND: &str = "ms";
pub const PERCENT: &str = "%";
