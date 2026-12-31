//! `Sprint <-> Blocks` `EntityRef` semantic tag and indexed-mesh interop: the request and
//! response types of `blocksd`'s `POST /v1/sprint/verify` (manifest schema `0.2`).
//!
//! The translation is deliberately strict: anything Blocks cannot honour exactly is an error
//! that names the offending boundary condition or body. Nothing is defaulted, merged or
//! reinterpreted silently, and the interpretation actually solved is echoed back to Sprint.
//!
//! Schema `0.2` (API version 3) differs from `0.1` as follows:
//! - a boundary condition's kind is `kind` only (the `type` spelling is gone);
//! - pressure is `pressure_mpa` only (`pressure_pa` is gone);
//! - `units` is mandatory, and `units.length` must agree with `mesh.vertices_in_mm`;
//! - optional per-face `anchors` (centroid, area, normal) are echoed with each hotspot so the
//!   client can re-identify a face after its model was regenerated and face ids moved;
//! - `face_pick_ids` and the keys of `face_id_to_entity_ref` are 32-bit.

use std::collections::BTreeMap;

use blocks_core::{
    BlocksError, ConfidenceReport, Feature, FeatureRegion, FeatureType, Hotspot, Material, Physics,
    Result, SolverSettings, StudySpec,
};
use blocks_geometry::MeshSource;
use serde::{Deserialize, Serialize};

/// The Sprint tag-manifest schema version this build interprets.
pub const SPRINT_MANIFEST_SCHEMA_VERSION: &str = "0.2";

/// Sprint tag-manifest schema versions this build can interpret (exactly one).
pub const SUPPORTED_SPRINT_SCHEMA_VERSIONS: &[&str] = &[SPRINT_MANIFEST_SCHEMA_VERSION];

/// Units of the manifest. All three are mandatory. `force` must be `"N"` and `stress` `"MPa"`;
/// `length` is `"mm"` or `"m"` and governs the mesh vertices and the face anchors (the
/// boundary-condition fields carry their unit in their name and are unaffected).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SprintUnits {
    pub length: String,
    pub force: String,
    pub stress: String,
}

impl SprintUnits {
    /// The canonical Sprint unit block: mm / N / MPa.
    pub fn mm_n_mpa() -> Self {
        Self {
            length: "mm".into(),
            force: "N".into(),
            stress: "MPa".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SprintMaterialSpec {
    pub name: String,
    /// Young's modulus in MPa.
    #[serde(rename = "E_mpa")]
    pub e_mpa: f64,
    /// Poisson's ratio (dimensionless).
    pub nu: f64,
    /// Density in kg/m^3.
    pub rho_kg_m3: f64,
    /// Yield strength in MPa; without it no safety factor is reported.
    #[serde(default)]
    pub yield_mpa: Option<f64>,
}

/// One Sprint boundary condition. `kind` is optional at the serde level only so that a missing
/// kind can be reported with the boundary condition's id instead of a bare "missing field"
/// parse error; [`interpret_sprint_manifest`] rejects it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SprintBcSpec {
    pub id: String,
    /// One of the kinds listed by `GET /v1/capabilities` under `sprint_manifest.bc_kinds`.
    #[serde(default)]
    pub kind: Option<String>,
    /// Sprint `EntityRef`s of the target faces; each must be a value of
    /// `mesh.face_id_to_entity_ref`.
    #[serde(default)]
    pub targets: Vec<String>,
    /// Total force vector in N (kinds `force_load`, `force`, `bearing_load`).
    #[serde(default)]
    pub force_n: Option<[f64; 3]>,
    /// Pressure in MPa, positive pushing into the face (kind `pressure`).
    #[serde(default)]
    pub pressure_mpa: Option<f64>,
    /// Prescribed displacement vector in mm (kind `displacement`).
    #[serde(default)]
    pub displacement_mm: Option<[f64; 3]>,
}

/// Geometric signature of one face, in the manifest's length unit. Blocks does not interpret
/// it beyond checking that it is finite: it is returned unchanged with every hotspot on that
/// face, so the client can find the face again after its model was regenerated.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SprintFaceAnchor {
    /// Face centroid in `units.length`.
    pub centroid: [f64; 3],
    /// Face area in `units.length` squared.
    pub area: f64,
    /// Area-weighted mean outward normal (need not be unit length).
    pub normal: [f64; 3],
}

/// Sprint's `EntityRef`-anchored semantic tag manifest. `schema_version` is mandatory and must
/// be [`SPRINT_MANIFEST_SCHEMA_VERSION`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SprintTagManifest {
    pub schema_version: String,
    pub units: SprintUnits,
    /// Body id -> material. Exactly one distinct material is supported.
    #[serde(default)]
    pub materials: BTreeMap<String, SprintMaterialSpec>,
    #[serde(default)]
    pub boundary_conditions: Vec<SprintBcSpec>,
    /// Optional `EntityRef` -> face signature, echoed with hotspots.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchors: BTreeMap<String, SprintFaceAnchor>,
}

/// Face-tagged triangle stream sent from Sprint to Blocks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SprintMeshPayload {
    /// Vertex positions, in mm when `vertices_in_mm` is true and in m otherwise.
    pub vertices: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
    /// Per-triangle `face_pick_id` (`0` = untagged; any other value must be a key of
    /// `face_id_to_entity_ref`).
    pub face_pick_ids: Vec<u32>,
    /// Maps `face_pick_id` -> persistent Sprint `EntityRef` (e.g. `1 -> "b1:F09"`).
    #[serde(deserialize_with = "u32_keyed_map")]
    pub face_id_to_entity_ref: BTreeMap<u32, String>,
    /// Must agree with the manifest's `units.length` (`true` <-> `"mm"`, `false` <-> `"m"`).
    #[serde(default = "default_true")]
    pub vertices_in_mm: bool,
}

/// Deserialise a map whose keys are 32-bit integers.
///
/// JSON object keys are strings. serde_json converts them to integers when it deserialises a
/// map directly, but not when the value was first buffered, which is what happens to every
/// field of an internally tagged enum (the engine's `GeometrySourceSpec`). This reads the keys
/// as either integers or decimal strings, so the payload parses the same way on both routes.
/// A key that is not a plain decimal `u32`, or that appears twice, is an error.
fn u32_keyed_map<'de, D>(de: D) -> std::result::Result<BTreeMap<u32, String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{Error, MapAccess, Visitor};

    struct Key(u32);
    impl<'de> Deserialize<'de> for Key {
        fn deserialize<D: serde::Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
            struct KeyVisitor;
            impl Visitor<'_> for KeyVisitor {
                type Value = Key;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("a face pick id: a whole number from 0 to 4294967295")
                }
                fn visit_u64<E: Error>(self, v: u64) -> std::result::Result<Key, E> {
                    u32::try_from(v)
                        .map(Key)
                        .map_err(|_| E::custom(format!("face pick id {v} does not fit in 32 bits")))
                }
                fn visit_i64<E: Error>(self, v: i64) -> std::result::Result<Key, E> {
                    u32::try_from(v)
                        .map(Key)
                        .map_err(|_| E::custom(format!("face pick id {v} is not a 32-bit id")))
                }
                fn visit_str<E: Error>(self, v: &str) -> std::result::Result<Key, E> {
                    // Plain decimal digits only: no sign, no spaces, no leading zeros that
                    // would let two spellings name one id.
                    let plain = !v.is_empty()
                        && v.bytes().all(|b| b.is_ascii_digit())
                        && (v == "0" || !v.starts_with('0'));
                    plain
                        .then(|| v.parse::<u32>().ok())
                        .flatten()
                        .map(Key)
                        .ok_or_else(|| {
                            E::custom(format!(
                                "face_id_to_entity_ref key \"{v}\" is not a face pick id (a whole number from 0 to 4294967295)"
                            ))
                        })
                }
            }
            de.deserialize_any(KeyVisitor)
        }
    }

    struct MapVisitor;
    impl<'de> Visitor<'de> for MapVisitor {
        type Value = BTreeMap<u32, String>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a map from face pick id to EntityRef")
        }
        fn visit_map<A: MapAccess<'de>>(
            self,
            mut map: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some((Key(k), v)) = map.next_entry::<Key, String>()? {
                if out.insert(k, v).is_some() {
                    return Err(A::Error::custom(format!(
                        "face_id_to_entity_ref lists face pick id {k} more than once"
                    )));
                }
            }
            Ok(out)
        }
    }
    de.deserialize_map(MapVisitor)
}

fn default_true() -> bool {
    true
}

/// Most distinct tagged faces one mesh may carry (the voxel region tag is 16-bit).
pub const MAX_SPRINT_TAGGED_FACES: usize = u16::MAX as usize;

/// Compact hotspot summary mapped back to Sprint `EntityRef` face IDs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SprintHotspotSummary {
    pub rank: usize,
    /// Von Mises stress at the hotspot in MPa.
    pub stress_mpa: f64,
    /// Hotspot position in mm.
    pub position_mm: [f32; 3],
    pub entity_ref: Option<String>,
    pub region_name: Option<String>,
    /// The request's anchor for `entity_ref`, unchanged; `null` when none was sent.
    pub anchor: Option<SprintFaceAnchor>,
}

/// The single material Blocks actually solved with, and the Sprint bodies that declared it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SprintMaterialUsed {
    pub bodies: Vec<String>,
    pub name: String,
    /// Young's modulus in MPa.
    #[serde(rename = "E_mpa")]
    pub e_mpa: f64,
    pub nu: f64,
    /// Density in kg/m^3.
    pub rho_kg_m3: f64,
    /// Yield strength in MPa.
    pub yield_mpa: Option<f64>,
}

/// How Blocks interpreted one Sprint boundary condition (all values in SI).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct InterpretedBc {
    pub id: String,
    /// The kind exactly as Sprint sent it.
    pub sprint_kind: String,
    /// The Blocks feature it was solved as.
    #[cfg_attr(
        feature = "schema",
        schemars(schema_with = "crate::schema::feature_type")
    )]
    pub blocks_feature: FeatureType,
    pub targets: Vec<String>,
    /// SI values handed to the solver (`x`/`y`/`z` in N or m, `p` in Pa).
    pub values_si: BTreeMap<String, f64>,
    /// SI unit of each key of `values_si`.
    pub units_si: BTreeMap<String, String>,
    /// Present when the Blocks model of this kind is an approximation the caller should know about.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Result of translating a Sprint manifest: the study to solve plus the echo of what was understood.
#[derive(Clone, Debug, PartialEq)]
pub struct SprintInterpretation {
    pub spec: StudySpec,
    pub material_used: SprintMaterialUsed,
    pub boundary_conditions: Vec<InterpretedBc>,
}

/// Response of `POST /v1/sprint/verify`.
///
/// Result scalars are `null` when the solver did not produce them; they are never defaulted to
/// zero. A non-finite result is not representable here: the daemon returns a structured
/// solver-failure error instead.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SprintVerifyResponse {
    pub model_id: String,
    pub study_id: String,
    /// The `client_job_id` of the request, when one was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_job_id: Option<String>,
    /// Peak von Mises stress in MPa.
    pub max_stress_mpa: Option<f64>,
    /// Yield strength over peak von Mises stress (dimensionless).
    pub min_safety_factor: Option<f64>,
    /// Largest displacement magnitude in mm.
    pub max_disp_mm: Option<f64>,
    /// Wall-clock solve time in ms.
    pub solve_time_ms: Option<f64>,
    pub hotspots: Vec<SprintHotspotSummary>,
    /// Confidence report; `confidence.escalation` says whether a full-fidelity solve is advised.
    #[cfg_attr(
        feature = "schema",
        schemars(schema_with = "crate::schema::confidence_report")
    )]
    pub confidence: ConfidenceReport,
    /// The material actually used for the solve.
    pub material_used: SprintMaterialUsed,
    /// Every boundary condition as Blocks interpreted and applied it.
    pub interpreted_boundary_conditions: Vec<InterpretedBc>,
    /// Units of the scalar result fields of this response.
    pub units: SprintResultUnits,
    /// Human-readable notices about request fields that are accepted but no longer honoured.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deprecations: Vec<String>,
}

/// Units of the scalar results in a [`SprintVerifyResponse`] (fixed; echoed so a client never
/// has to assume them).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SprintResultUnits {
    pub stress: String,
    pub displacement: String,
    pub position: String,
    pub time: String,
}

impl Default for SprintResultUnits {
    fn default() -> Self {
        Self {
            stress: "MPa".into(),
            displacement: "mm".into(),
            position: "mm".into(),
            time: "ms".into(),
        }
    }
}

/// What Blocks does with one Sprint boundary-condition kind. This table is the single source
/// for [`interpret_sprint_manifest`] and for `sprint_manifest` in `GET /v1/capabilities`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SprintBcKind {
    pub kind: &'static str,
    pub blocks_feature: FeatureType,
    /// The one value field this kind requires, with its unit; `None` for kinds without values.
    pub value_field: Option<(&'static str, &'static str)>,
    pub note: &'static str,
}

const NOTE_BEARING: &str = "bearing_load is applied as a total force distributed uniformly over the target faces, not as a sinusoidal bearing pressure";

/// Every Sprint boundary-condition kind Blocks solves.
pub const SPRINT_BC_KINDS: &[SprintBcKind] = &[
    SprintBcKind {
        kind: "fixed_support",
        blocks_feature: FeatureType::Fixed,
        value_field: None,
        note: "",
    },
    SprintBcKind {
        kind: "fixed",
        blocks_feature: FeatureType::Fixed,
        value_field: None,
        note: "",
    },
    SprintBcKind {
        kind: "force_load",
        blocks_feature: FeatureType::Force,
        value_field: Some(("force_n", "N")),
        note: "",
    },
    SprintBcKind {
        kind: "force",
        blocks_feature: FeatureType::Force,
        value_field: Some(("force_n", "N")),
        note: "",
    },
    SprintBcKind {
        kind: "bearing_load",
        blocks_feature: FeatureType::Force,
        value_field: Some(("force_n", "N")),
        note: NOTE_BEARING,
    },
    SprintBcKind {
        kind: "pressure",
        blocks_feature: FeatureType::Pressure,
        value_field: Some(("pressure_mpa", "MPa")),
        note: "",
    },
    SprintBcKind {
        kind: "displacement",
        blocks_feature: FeatureType::Displacement,
        value_field: Some(("displacement_mm", "mm")),
        note: "all three components are constrained",
    },
];

/// Sprint kinds Blocks refuses by name, with the reason.
pub const SPRINT_REJECTED_BC_KINDS: &[(&str, &str)] = &[
    (
        "pinned_support",
        "Blocks cannot model a pin that leaves rotation free and will not substitute a fixed support",
    ),
    (
        "frictionless_support",
        "Blocks cannot model a normal-only constraint and will not leave the face unconstrained",
    ),
];

/// Length units a manifest may declare.
pub const SPRINT_LENGTH_UNITS: &[&str] = &["mm", "m"];

/// The `sprint_manifest` member of `GET /v1/capabilities`.
pub fn sprint_manifest_capabilities() -> serde_json::Value {
    let mut fields: Vec<&str> = Vec::new();
    for k in SPRINT_BC_KINDS {
        if let Some((f, _)) = k.value_field
            && !fields.contains(&f)
        {
            fields.push(f);
        }
    }
    serde_json::json!({
        "schema_version": SPRINT_MANIFEST_SCHEMA_VERSION,
        "bc_kinds": SPRINT_BC_KINDS.iter().map(|k| k.kind).collect::<Vec<_>>(),
        "bc_fields": fields,
        "bc_kind_details": SPRINT_BC_KINDS.iter().map(|k| serde_json::json!({
            "kind": k.kind,
            "blocks_feature": k.blocks_feature,
            "value_field": k.value_field.map(|(f, _)| f),
            "unit": k.value_field.map(|(_, u)| u),
            "note": k.note,
        })).collect::<Vec<_>>(),
        "rejected_bc_kinds": SPRINT_REJECTED_BC_KINDS.iter().map(|(k, why)| serde_json::json!({
            "kind": k, "reason": why,
        })).collect::<Vec<_>>(),
        "units": { "length": "mm", "force": "N", "stress": "MPa" },
        "length_units_accepted": SPRINT_LENGTH_UNITS,
        "material_fields": {
            "E_mpa": "MPa", "nu": "1", "rho_kg_m3": "kg/m^3", "yield_mpa": "MPa",
        },
        "materials_per_request": 1,
        "anchors": "optional map EntityRef -> { centroid, area, normal } in units.length; echoed unchanged with each hotspot",
        "max_tagged_faces": MAX_SPRINT_TAGGED_FACES,
        "result_units": SprintResultUnits::default(),
    })
}

/// Convert Sprint's indexed face-tagged triangle mesh into a SI `MeshSource` preserving `EntityRef`s.
///
/// Sprint's 32-bit pick ids are renumbered to compact 16-bit region tags (in ascending pick-id
/// order). More than [`MAX_SPRINT_TAGGED_FACES`] tagged faces, or a triangle whose non-zero
/// pick id has no `EntityRef`, is an error.
pub fn sprint_mesh_to_geometry(payload: &SprintMeshPayload) -> Result<MeshSource> {
    let scale = if payload.vertices_in_mm {
        1e-3f32
    } else {
        1.0f32
    };
    let vertices: Vec<[f32; 3]> = payload
        .vertices
        .iter()
        .map(|v| [v[0] * scale, v[1] * scale, v[2] * scale])
        .collect();

    if payload.face_id_to_entity_ref.len() > MAX_SPRINT_TAGGED_FACES {
        return Err(BlocksError::InvalidMesh(format!(
            "mesh tags {} faces; Blocks can address at most {MAX_SPRINT_TAGGED_FACES}",
            payload.face_id_to_entity_ref.len()
        )));
    }
    if payload.face_id_to_entity_ref.contains_key(&0) {
        return Err(BlocksError::InvalidMesh(
            "face_id_to_entity_ref maps pick id 0, which is reserved for untagged triangles".into(),
        ));
    }
    let mut compact: BTreeMap<u32, u16> = BTreeMap::new();
    let mut regions: Vec<FeatureRegion> = Vec::with_capacity(payload.face_id_to_entity_ref.len());
    for (n, (&pick, eref)) in payload.face_id_to_entity_ref.iter().enumerate() {
        let id = (n + 1) as u16;
        compact.insert(pick, id);
        regions.push(FeatureRegion {
            id,
            name: eref.clone(),
            entity_ref: Some(eref.clone()),
        });
    }
    let mut tags: Vec<u16> = Vec::with_capacity(payload.face_pick_ids.len());
    for (tri, &pick) in payload.face_pick_ids.iter().enumerate() {
        if pick == 0 {
            tags.push(0);
        } else if let Some(&id) = compact.get(&pick) {
            tags.push(id);
        } else {
            return Err(BlocksError::InvalidMesh(format!(
                "triangle {tri} has face_pick_id {pick}, which is not a key of face_id_to_entity_ref"
            )));
        }
    }

    MeshSource::from_indexed(&vertices, &payload.indices, Some(&tags), regions)
}

fn invalid(msg: String) -> BlocksError {
    BlocksError::InvalidParameter(msg)
}

fn finite3(bc_id: &str, field: &str, v: [f64; 3]) -> Result<[f64; 3]> {
    if v.iter().all(|c| c.is_finite()) {
        Ok(v)
    } else {
        Err(invalid(format!(
            "boundary condition '{bc_id}': {field} contains a non-finite component"
        )))
    }
}

/// Reject fields that are meaningless for a kind instead of silently ignoring them.
fn reject_extra_values(bc: &SprintBcSpec, kind: &str, allowed: Option<&str>) -> Result<()> {
    let present: [(&str, bool); 3] = [
        ("force_n", bc.force_n.is_some()),
        ("pressure_mpa", bc.pressure_mpa.is_some()),
        ("displacement_mm", bc.displacement_mm.is_some()),
    ];
    for (name, is_set) in present {
        if is_set && allowed != Some(name) {
            return Err(invalid(format!(
                "boundary condition '{}': field '{name}' is not valid for kind '{kind}'",
                bc.id
            )));
        }
    }
    Ok(())
}

fn validate_material(body: &str, m: &SprintMaterialSpec) -> Result<()> {
    let bad = |what: &str| {
        Err(invalid(format!(
            "material '{}' on body '{body}': {what}",
            m.name
        )))
    };
    if !(m.e_mpa.is_finite() && m.e_mpa > 0.0) {
        return bad("E_mpa must be finite and positive");
    }
    if !(m.nu.is_finite() && m.nu > -1.0 && m.nu < 0.5) {
        return bad("nu must be finite and in (-1, 0.5)");
    }
    if !(m.rho_kg_m3.is_finite() && m.rho_kg_m3 > 0.0) {
        return bad("rho_kg_m3 must be finite and positive");
    }
    if let Some(y) = m.yield_mpa
        && !(y.is_finite() && y > 0.0)
    {
        return bad("yield_mpa must be finite and positive when given");
    }
    Ok(())
}

/// Checks that need both halves of a verify request:
/// - `units.length` agrees with `mesh.vertices_in_mm` (`"mm"` <-> `true`, `"m"` <-> `false`);
/// - every boundary-condition target and every anchor key is an `EntityRef` the mesh carries;
/// - every anchor is finite with a non-negative area.
pub fn validate_sprint_request(
    manifest: &SprintTagManifest,
    mesh: &SprintMeshPayload,
) -> Result<()> {
    let length = manifest.units.length.as_str();
    let agrees = matches!((length, mesh.vertices_in_mm), ("mm", true) | ("m", false));
    if SPRINT_LENGTH_UNITS.contains(&length) && !agrees {
        return Err(invalid(format!(
            "manifest units.length is '{length}' but mesh.vertices_in_mm is {}; they must agree ('mm' with true, 'm' with false)",
            mesh.vertices_in_mm
        )));
    }
    let has_ref = |t: &str| mesh.face_id_to_entity_ref.values().any(|e| e == t);
    for bc in &manifest.boundary_conditions {
        for t in &bc.targets {
            if !has_ref(t) {
                return Err(invalid(format!(
                    "boundary condition '{}' targets '{t}', which is not an EntityRef in mesh.face_id_to_entity_ref",
                    bc.id
                )));
            }
        }
    }
    for (eref, a) in &manifest.anchors {
        if !has_ref(eref) {
            return Err(invalid(format!(
                "anchor '{eref}' is not an EntityRef in mesh.face_id_to_entity_ref"
            )));
        }
        let finite = a
            .centroid
            .iter()
            .chain(a.normal.iter())
            .all(|c| c.is_finite());
        if !finite || !a.area.is_finite() || a.area < 0.0 {
            return Err(invalid(format!(
                "anchor '{eref}' must have finite centroid and normal and a finite, non-negative area"
            )));
        }
    }
    Ok(())
}

/// Translate Sprint's tag manifest (N / MPa, lengths in mm) into a canonical SI `StudySpec`,
/// strictly.
///
/// Errors (all `InvalidParameter` or `UnsupportedFeature`, all naming the offender):
/// - a `schema_version` other than [`SPRINT_MANIFEST_SCHEMA_VERSION`], a force unit other than
///   N, a stress unit other than MPa, or a length unit other than mm / m;
/// - no material, an invalid material, or more than one distinct material (Blocks solves a
///   Sprint mesh as a single-material body);
/// - a boundary condition with no kind, no targets, missing or non-finite values, values that
///   do not belong to its kind, or a kind that is not in [`SPRINT_BC_KINDS`]. `pinned_support`
///   and `frictionless_support` are rejected: Blocks has no rotation-free pin or normal-only
///   constraint, and approximating them as fixed / unconstrained would change the answer.
pub fn interpret_sprint_manifest(
    name: impl Into<String>,
    manifest: &SprintTagManifest,
    settings: SolverSettings,
) -> Result<SprintInterpretation> {
    if manifest.schema_version != SPRINT_MANIFEST_SCHEMA_VERSION {
        return Err(invalid(format!(
            "unsupported Sprint manifest schema_version '{}' (this build supports only '{SPRINT_MANIFEST_SCHEMA_VERSION}')",
            manifest.schema_version
        )));
    }
    let u = &manifest.units;
    if !SPRINT_LENGTH_UNITS.contains(&u.length.as_str()) || u.force != "N" || u.stress != "MPa" {
        return Err(invalid(format!(
            "unsupported Sprint manifest units (length '{}', force '{}', stress '{}'); this build supports length mm or m, force N, stress MPa",
            u.length, u.force, u.stress
        )));
    }

    // --- Material: exactly one distinct material, never a default. ---
    let mut distinct: Vec<(&SprintMaterialSpec, Vec<String>)> = Vec::new();
    for (body, m) in &manifest.materials {
        validate_material(body, m)?;
        match distinct.iter_mut().find(|(seen, _)| *seen == m) {
            Some((_, bodies)) => bodies.push(body.clone()),
            None => distinct.push((m, vec![body.clone()])),
        }
    }
    let (mat, bodies) = match distinct.len() {
        0 => {
            return Err(invalid(
                "Sprint manifest declares no material; Blocks does not assume one (assign a material to the body in Sprint)".into(),
            ));
        }
        1 => distinct.remove(0),
        _ => {
            let detail: Vec<String> = distinct
                .iter()
                .map(|(m, bodies)| format!("'{}' on bodies [{}]", m.name, bodies.join(", ")))
                .collect();
            return Err(invalid(format!(
                "Sprint manifest declares {} distinct materials ({}); Blocks solves a Sprint mesh as one single-material body, so multi-material scenes are not supported",
                distinct.len(),
                detail.join("; ")
            )));
        }
    };
    let material_used = SprintMaterialUsed {
        bodies,
        name: mat.name.clone(),
        e_mpa: mat.e_mpa,
        nu: mat.nu,
        rho_kg_m3: mat.rho_kg_m3,
        yield_mpa: mat.yield_mpa,
    };
    let solid_material = Material::from_sprint_mpa(
        mat.name.clone(),
        mat.e_mpa,
        mat.nu,
        mat.rho_kg_m3,
        mat.yield_mpa,
    );

    // --- Boundary conditions. ---
    let mut seen_ids: Vec<&str> = Vec::new();
    let mut features = Vec::with_capacity(manifest.boundary_conditions.len());
    let mut interpreted = Vec::with_capacity(manifest.boundary_conditions.len());
    for bc in &manifest.boundary_conditions {
        if bc.id.trim().is_empty() {
            return Err(invalid("a boundary condition has an empty id".into()));
        }
        if seen_ids.contains(&bc.id.as_str()) {
            return Err(invalid(format!(
                "boundary condition id '{}' is used more than once",
                bc.id
            )));
        }
        seen_ids.push(&bc.id);
        let kind = match bc.kind.as_deref().map(str::trim) {
            Some(k) if !k.is_empty() => k,
            _ => {
                return Err(invalid(format!(
                    "boundary condition '{}' has no kind; Blocks does not assume one",
                    bc.id
                )));
            }
        };
        if bc.targets.is_empty() {
            return Err(invalid(format!(
                "boundary condition '{}' ({kind}) has no targets",
                bc.id
            )));
        }
        let Some(info) = SPRINT_BC_KINDS.iter().find(|k| k.kind == kind) else {
            let feature = match SPRINT_REJECTED_BC_KINDS.iter().find(|(k, _)| *k == kind) {
                Some((_, why)) => format!("{kind} (boundary condition '{}'): {why}", bc.id),
                None => {
                    let supported: Vec<&str> = SPRINT_BC_KINDS.iter().map(|k| k.kind).collect();
                    format!(
                        "{kind} (boundary condition '{}'): not a Sprint kind Blocks can honour (supported: {})",
                        bc.id,
                        supported.join(", ")
                    )
                }
            };
            return Err(BlocksError::UnsupportedFeature {
                physics: "solid_mechanics".into(),
                feature,
            });
        };
        let field = info.value_field.map(|(f, _)| f);
        reject_extra_values(bc, kind, field)?;
        let missing = |field: &str, why: &str| {
            invalid(format!(
                "boundary condition '{}' ({kind}) is missing {field}{why}",
                bc.id
            ))
        };

        let mut values = BTreeMap::new();
        let mut units = BTreeMap::new();
        let mut xyz = |v: [f64; 3], scale: f64, unit: &str| {
            for (k, c) in ["x", "y", "z"].iter().zip(v) {
                values.insert((*k).to_string(), c * scale);
                units.insert((*k).to_string(), unit.to_string());
            }
        };
        let mut note = (!info.note.is_empty()).then(|| info.note.to_string());
        match info.blocks_feature {
            FeatureType::Fixed => {}
            FeatureType::Force => {
                let f = bc.force_n.ok_or_else(|| missing("force_n", ""))?;
                xyz(finite3(&bc.id, "force_n", f)?, 1.0, "N");
                if bc.targets.len() > 1 {
                    let extra = format!(
                        "the total force is split equally across the {} targets",
                        bc.targets.len()
                    );
                    note = Some(match note {
                        Some(n) => format!("{n}; {extra}"),
                        None => extra,
                    });
                }
            }
            FeatureType::Pressure => {
                let p_mpa = bc.pressure_mpa.ok_or_else(|| missing("pressure_mpa", ""))?;
                if !p_mpa.is_finite() {
                    return Err(invalid(format!(
                        "boundary condition '{}' (pressure) has a non-finite pressure",
                        bc.id
                    )));
                }
                values.insert("p".to_string(), p_mpa * 1e6);
                units.insert("p".to_string(), "Pa".to_string());
            }
            FeatureType::Displacement => {
                let d = bc.displacement_mm.ok_or_else(|| {
                    missing(
                        "displacement_mm",
                        "; a displacement with no values would constrain nothing",
                    )
                })?;
                xyz(finite3(&bc.id, "displacement_mm", d)?, 1e-3, "m");
            }
            other => {
                // The table only lists the four features above; a new entry must add its arm.
                return Err(BlocksError::UnsupportedFeature {
                    physics: "solid_mechanics".into(),
                    feature: format!(
                        "{kind} (boundary condition '{}'): no Sprint translation for {other:?}",
                        bc.id
                    ),
                });
            }
        }

        features.push(Feature {
            id: bc.id.clone(),
            feature_type: info.blocks_feature,
            targets: bc.targets.clone(),
            values: values.clone(),
        });
        interpreted.push(InterpretedBc {
            id: bc.id.clone(),
            sprint_kind: kind.to_string(),
            blocks_feature: info.blocks_feature,
            targets: bc.targets.clone(),
            values_si: values,
            units_si: units,
            note,
        });
    }

    let spec = StudySpec {
        name: name.into(),
        physics: Physics::SolidMechanics,
        solid_material: Some(solid_material),
        fluid_material: None,
        features,
        settings,
    };
    spec.validate()?;
    Ok(SprintInterpretation {
        spec,
        material_used,
        boundary_conditions: interpreted,
    })
}

/// Convert Sprint's `EntityRef` tag manifest into a canonical SI `StudySpec`.
/// Strict: see [`interpret_sprint_manifest`], which also returns the interpretation echo.
pub fn sprint_manifest_to_study_spec(
    name: impl Into<String>,
    manifest: &SprintTagManifest,
    settings: SolverSettings,
) -> Result<StudySpec> {
    interpret_sprint_manifest(name, manifest, settings).map(|i| i.spec)
}

/// Convert SI hotspots into Sprint mm/MPa hotspot summaries, attaching the request's anchor of
/// the face each hotspot lies on (when the request carried one for that `EntityRef`).
pub fn hotspots_to_sprint(
    hotspots: &[Hotspot],
    anchors: &BTreeMap<String, SprintFaceAnchor>,
) -> Vec<SprintHotspotSummary> {
    hotspots
        .iter()
        .map(|h| SprintHotspotSummary {
            rank: h.rank,
            stress_mpa: h.value_si * 1e-6,
            position_mm: [
                h.position_m[0] * 1e3,
                h.position_m[1] * 1e3,
                h.position_m[2] * 1e3,
            ],
            entity_ref: h.entity_ref.clone(),
            region_name: h.region_name.clone(),
            anchor: h.entity_ref.as_ref().and_then(|e| anchors.get(e)).cloned(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::design_package::{load_design_package_mesh, validate_package};
    use crate::estimate::{EstimateScalars, ExportOptions, export_study_bundle};
    use blocks_core::{EstimatedUncertainty, GeometryResolutionReport};
    use blocks_geometry::GeometrySource;
    use blocks_grid::{BrickGrid, DomainMode};

    #[test]
    fn study_bundle_roundtrip_and_sprint_translation_preserve_all_bcs_and_hotspots() {
        let sprint_json = r#"{
          "schema_version": "0.2",
          "units": { "length": "mm", "force": "N", "stress": "MPa" },
          "materials": {
            "b1": { "name": "6061-T6 Aluminum", "E_mpa": 68900, "nu": 0.33, "rho_kg_m3": 2700, "yield_mpa": 276 }
          },
          "boundary_conditions": [
            { "id": "bc_fixed_base", "kind": "fixed_support", "targets": ["b1:F01"] },
            { "id": "bc_bore_load", "kind": "bearing_load", "targets": ["b1:F02"], "force_n": [0, 0, -500] }
          ]
        }"#;
        let manifest: SprintTagManifest = serde_json::from_str(sprint_json).unwrap();
        let study =
            sprint_manifest_to_study_spec("sprint_bracket", &manifest, SolverSettings::default())
                .unwrap();
        assert_eq!(study.features.len(), 2);
        assert_eq!(study.features[0].feature_type, FeatureType::Fixed);
        assert_eq!(study.features[1].feature_type, FeatureType::Force);
        assert_eq!(study.features[1].values.get("z"), Some(&-500.0));
        assert!(
            (study
                .solid_material
                .as_ref()
                .unwrap()
                .youngs_modulus_pa
                .unwrap()
                - 68.9e9)
                .abs()
                < 1.0
        );

        let box_mesh = MeshSource::unit_box_tagged([0.0, 0.0, 0.0], [0.04, 0.02, 0.01]);
        let grid = BrickGrid::build(&box_mesh, 0.005, DomainMode::SolidOnly).unwrap();

        let hotspots = vec![Hotspot {
            rank: 1,
            quantity: "von_mises_pa".into(),
            value_si: 185.0e6,
            position_m: [0.002, 0.01, 0.009],
            suggested_refine_radius_m: 0.008,
            region_id: 1,
            region_name: Some("x_min".into()),
            entity_ref: Some("b1:F01".into()),
        }];
        let confidence = ConfidenceReport::from_evidence(
            EstimatedUncertainty {
                primary_field_pct: Some(5.2),
                peak_gradient_pct: Some(12.0),
                method: "two_level_gmg".into(),
            },
            GeometryResolutionReport {
                voxel_size_m: 0.005,
                active_bricks: grid.stats.active_bricks,
                active_voxels: grid.stats.interior_solid_voxels + grid.stats.cut_boundary_voxels,
                cut_voxels: grid.stats.cut_boundary_voxels,
                min_wall_voxels: Some(2.0),
                underresolved_regions: vec![],
            },
            vec![],
            vec![],
        );

        let tmp = std::env::temp_dir().join("blocks_puzzle_adr0101_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let exported = export_study_bundle(
            &tmp,
            &grid,
            &study,
            EstimateScalars {
                max_displacement_m: Some(1.42e-3),
                peak_von_mises_pa: Some(185.0e6),
                min_safety_factor: Some(1.49),
                ..Default::default()
            },
            confidence,
            &hotspots,
            ExportOptions {
                design_name: "bracket_v1",
                part_name: "bracket",
                part_kind: crate::design_package::PartKind::Combined,
                source_geometry_path: None,
                parameters: vec![crate::design_package::DesignParameter {
                    name: "thickness".into(),
                    value: 10.0,
                    unit: "mm".into(),
                }],
                write_vti: true,
                extra_vti_fields: vec![],
            },
        )
        .unwrap();

        assert_eq!(exported.mesh_controls_count, 1);
        assert_eq!(exported.face_signatures_count, 6);
        assert!(exported.vti_file.as_ref().unwrap().exists());

        // A model without a source file gets a voxel proxy, labelled as one everywhere.
        assert_eq!(
            exported.geometry_kind,
            crate::estimate::BundleGeometryKind::VoxelProxy
        );
        let bundle: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&exported.bundle_json).unwrap()).unwrap();
        assert_eq!(bundle["bundle_kind"], "blocks_study_bundle");
        assert_eq!(bundle["geometry"]["kind"], "voxel_proxy");
        assert!(
            bundle["geometry"]["file"]
                .as_str()
                .unwrap()
                .ends_with(".voxel_proxy.stl")
        );
        assert!(
            bundle["purpose"]
                .as_str()
                .unwrap()
                .contains("not an import format")
        );
        assert!(exported.csv_file.as_ref().unwrap().exists());

        // Validate & reload the bundle's geometry through the design-package reader.
        let dm = validate_package(&tmp).unwrap();
        assert_eq!(dm.format, 1);
        assert_eq!(dm.parts.len(), 1);
        assert_eq!(
            dm.parts[0].geometry_kind,
            Some(crate::estimate::BundleGeometryKind::VoxelProxy)
        );
        let (_dm2, names, mesh) = load_design_package_mesh(&tmp).unwrap();
        assert_eq!(names.unwrap().faces.len(), 6);
        assert!(mesh.bounds().size()[0] > 0.03);

        // Suggested refinement regions carry explicit units.
        let est_json = std::fs::read_to_string(&exported.blocks_estimate_json).unwrap();
        let est_val: serde_json::Value = serde_json::from_str(&est_json).unwrap();
        let ctrl = &est_val["mesh_controls"][0];
        assert_eq!(ctrl["kind"], "ball");
        assert!(ctrl["centre"].is_array());
        assert_eq!(ctrl["radius"]["unit"], "m");
        assert_eq!(ctrl["size"]["unit"], "m");
        assert_eq!(
            est_val["study_spec"]["features"].as_array().unwrap().len(),
            2
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
    fn manifest_json(materials: &str, bcs: &str) -> String {
        format!(
            r#"{{ "schema_version": "0.2",
                 "units": {{ "length": "mm", "force": "N", "stress": "MPa" }},
                 "materials": {materials},
                 "boundary_conditions": {bcs} }}"#
        )
    }

    const AL: &str = r#"{ "b1": { "name": "6061-T6 Aluminum", "E_mpa": 68900, "nu": 0.33, "rho_kg_m3": 2700, "yield_mpa": 276 } }"#;
    const FIX: &str = r#"{ "id": "bc_fix", "kind": "fixed_support", "targets": ["b1:F01"] }"#;

    fn interpret(materials: &str, bcs: &str) -> Result<SprintInterpretation> {
        let m: SprintTagManifest = serde_json::from_str(&manifest_json(materials, bcs)).unwrap();
        interpret_sprint_manifest("t", &m, SolverSettings::default())
    }

    #[test]
    fn unknown_fields_are_rejected_at_every_level() {
        // top level
        let top = r#"{ "schema_version": "0.2", "units": { "length": "mm", "force": "N", "stress": "MPa" }, "load_case": "lc2" }"#;
        assert!(serde_json::from_str::<SprintTagManifest>(top).is_err());
        // units
        let units = r#"{ "schema_version": "0.2", "units": { "length": "mm", "force": "N", "stress": "MPa", "temperature": "C" } }"#;
        assert!(serde_json::from_str::<SprintTagManifest>(units).is_err());
        // material
        let mat = manifest_json(
            r#"{ "b1": { "name": "x", "E_mpa": 1.0, "nu": 0.3, "rho_kg_m3": 1.0, "category": "Custom" } }"#,
            "[]",
        );
        assert!(serde_json::from_str::<SprintTagManifest>(&mat).is_err());
        // boundary condition
        let bc = manifest_json(
            AL,
            r#"[{ "id": "a", "kind": "fixed_support", "targets": ["b1:F01"], "load_case": "lc1" }]"#,
        );
        let err = serde_json::from_str::<SprintTagManifest>(&bc)
            .unwrap_err()
            .to_string();
        assert!(err.contains("load_case"), "{err}");
        // mesh payload
        let mesh = r#"{ "vertices": [], "indices": [], "face_pick_ids": [], "face_id_to_entity_ref": {}, "normals": [] }"#;
        assert!(serde_json::from_str::<SprintMeshPayload>(mesh).is_err());
    }

    #[test]
    fn schema_version_is_mandatory_and_checked() {
        assert!(serde_json::from_str::<SprintTagManifest>(r#"{ "materials": {} }"#).is_err());
        let m: SprintTagManifest =
            serde_json::from_str(&manifest_json(AL, "[]").replace("\"0.2\"", "\"0.3\"")).unwrap();
        let err = interpret_sprint_manifest("t", &m, SolverSettings::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("schema_version '0.3'"), "{err}");
    }

    #[test]
    fn units_other_than_mm_n_mpa_are_rejected() {
        let m: SprintTagManifest = serde_json::from_str(
            &manifest_json(AL, "[]").replace(r#""length": "mm""#, r#""length": "in""#),
        )
        .unwrap();
        assert!(interpret_sprint_manifest("t", &m, SolverSettings::default()).is_err());
    }

    #[test]
    fn missing_material_is_an_error_not_6061() {
        let err = interpret("{}", &format!("[{FIX}]")).unwrap_err();
        assert_eq!(err.code(), "invalid_parameter");
        assert!(err.to_string().contains("no material"), "{err}");
    }

    #[test]
    fn two_distinct_materials_are_rejected_naming_the_bodies() {
        let mats = r#"{
            "b1": { "name": "6061-T6 Aluminum", "E_mpa": 68900, "nu": 0.33, "rho_kg_m3": 2700 },
            "b2": { "name": "4140 Alloy Steel", "E_mpa": 205000, "nu": 0.29, "rho_kg_m3": 7850 }
        }"#;
        let err = interpret(mats, &format!("[{FIX}]"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("b1") && err.contains("b2"), "{err}");
        assert!(
            err.contains("6061-T6 Aluminum") && err.contains("4140 Alloy Steel"),
            "{err}"
        );
    }

    #[test]
    fn identical_material_on_several_bodies_is_accepted_and_echoed() {
        let mats = r#"{
            "b1": { "name": "PLA", "E_mpa": 3500, "nu": 0.36, "rho_kg_m3": 1240, "yield_mpa": 50 },
            "b2": { "name": "PLA", "E_mpa": 3500, "nu": 0.36, "rho_kg_m3": 1240, "yield_mpa": 50 }
        }"#;
        let i = interpret(mats, &format!("[{FIX}]")).unwrap();
        assert_eq!(
            i.material_used.bodies,
            vec!["b1".to_string(), "b2".to_string()]
        );
        assert_eq!(i.material_used.name, "PLA");
        assert_eq!(
            i.spec.solid_material.unwrap().youngs_modulus_pa,
            Some(3.5e9)
        );
    }

    #[test]
    fn invalid_material_properties_are_rejected() {
        for bad in [
            r#"{ "b1": { "name": "x", "E_mpa": 0, "nu": 0.3, "rho_kg_m3": 1 } }"#,
            r#"{ "b1": { "name": "x", "E_mpa": 1, "nu": 0.5, "rho_kg_m3": 1 } }"#,
            r#"{ "b1": { "name": "x", "E_mpa": 1, "nu": 0.3, "rho_kg_m3": -1 } }"#,
            r#"{ "b1": { "name": "x", "E_mpa": 1, "nu": 0.3, "rho_kg_m3": 1, "yield_mpa": 0 } }"#,
        ] {
            let err = interpret(bad, &format!("[{FIX}]")).unwrap_err().to_string();
            assert!(err.contains("b1"), "{err}");
        }
    }

    #[test]
    fn pinned_and_frictionless_supports_are_rejected_naming_the_bc() {
        for kind in ["pinned_support", "frictionless_support"] {
            let bcs =
                format!(r#"[{{ "id": "bc_special", "kind": "{kind}", "targets": ["b1:F01"] }}]"#);
            let err = interpret(AL, &bcs).unwrap_err();
            assert_eq!(err.code(), "unsupported_feature");
            let msg = err.to_string();
            assert!(msg.contains("bc_special") && msg.contains(kind), "{msg}");
        }
    }

    #[test]
    fn unknown_bc_kind_is_rejected_naming_the_bc() {
        let bcs = r#"[{ "id": "bc_spring", "kind": "elastic_support", "targets": ["b1:F01"] }]"#;
        let err = interpret(AL, bcs).unwrap_err();
        assert_eq!(err.code(), "unsupported_feature");
        assert!(err.to_string().contains("bc_spring"), "{err}");
        assert!(err.to_string().contains("elastic_support"), "{err}");
    }

    #[test]
    fn bc_without_kind_is_rejected_not_defaulted_to_fixed() {
        let bcs = r#"[{ "id": "bc_nokind", "targets": ["b1:F01"] }]"#;
        let err = interpret(AL, bcs).unwrap_err().to_string();
        assert!(
            err.contains("bc_nokind") && err.contains("no kind"),
            "{err}"
        );
    }

    #[test]
    fn bc_with_missing_or_mismatched_values_is_rejected() {
        let cases = [
            (
                r#"[{ "id": "f", "kind": "force_load", "targets": ["b1:F02"] }]"#,
                "force_n",
            ),
            (
                r#"[{ "id": "p", "kind": "pressure", "targets": ["b1:F02"] }]"#,
                "pressure_mpa",
            ),
            (
                r#"[{ "id": "d", "kind": "displacement", "targets": ["b1:F02"] }]"#,
                "displacement_mm",
            ),
            (
                r#"[{ "id": "t", "kind": "fixed_support", "targets": [] }]"#,
                "no targets",
            ),
            (r#"[{ "id": "t2", "kind": "fixed_support" }]"#, "no targets"),
            (
                r#"[{ "id": "x", "kind": "fixed_support", "targets": ["b1:F01"], "force_n": [0, 0, 1] }]"#,
                "not valid for kind",
            ),
        ];
        for (bcs, needle) in cases {
            let err = interpret(AL, bcs).unwrap_err().to_string();
            assert!(err.contains(needle), "expected '{needle}' in: {err}");
        }
    }

    #[test]
    fn duplicate_bc_ids_are_rejected() {
        let err = interpret(AL, &format!("[{FIX}, {FIX}]"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("more than once"), "{err}");
    }

    #[test]
    fn interpretation_echoes_si_values_and_notes() {
        let bcs = r#"[
            { "id": "fix", "kind": "fixed_support", "targets": ["b1:F01"] },
            { "id": "load", "kind": "bearing_load", "targets": ["b1:F02"], "force_n": [0, 0, -500] },
            { "id": "press", "kind": "pressure", "targets": ["b1:F03"], "pressure_mpa": 2.5 },
            { "id": "disp", "kind": "displacement", "targets": ["b1:F04"], "displacement_mm": [0.5, 0, 0] }
        ]"#;
        let i = interpret(AL, bcs).unwrap();
        assert_eq!(i.boundary_conditions.len(), 4);
        assert_eq!(i.boundary_conditions[0].blocks_feature, FeatureType::Fixed);
        assert_eq!(i.boundary_conditions[1].sprint_kind, "bearing_load");
        assert_eq!(i.boundary_conditions[1].blocks_feature, FeatureType::Force);
        assert!(
            i.boundary_conditions[1]
                .note
                .as_ref()
                .unwrap()
                .contains("uniformly")
        );
        assert_eq!(i.boundary_conditions[2].values_si["p"], 2.5e6);
        assert_eq!(i.boundary_conditions[2].units_si["p"], "Pa");
        assert_eq!(i.boundary_conditions[1].units_si["z"], "N");
        assert_eq!(i.boundary_conditions[3].units_si["x"], "m");
        assert_eq!(i.boundary_conditions[3].values_si["x"], 0.5e-3);
        assert_eq!(i.material_used.e_mpa, 68900.0);
        assert_eq!(i.spec.features.len(), 4);
    }

    #[test]
    fn removed_aliases_are_parse_errors_not_silently_accepted() {
        // `type` (0.1 spelling of `kind`) and `pressure_pa` are unknown fields in 0.2.
        let with_type = manifest_json(
            AL,
            r#"[{ "id": "a", "type": "fixed_support", "targets": ["b1:F01"] }]"#,
        );
        let err = serde_json::from_str::<SprintTagManifest>(&with_type)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown field `type`"), "{err}");
        let with_pa = manifest_json(
            AL,
            r#"[{ "id": "p", "kind": "pressure", "targets": ["b1:F01"], "pressure_pa": 1000 }]"#,
        );
        let err = serde_json::from_str::<SprintTagManifest>(&with_pa)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown field `pressure_pa`"), "{err}");
    }

    #[test]
    fn schema_0_1_is_rejected_by_name() {
        let m: SprintTagManifest =
            serde_json::from_str(&manifest_json(AL, "[]").replace("\"0.2\"", "\"0.1\"")).unwrap();
        let err = interpret_sprint_manifest("t", &m, SolverSettings::default())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("schema_version '0.1'") && err.contains("'0.2'"),
            "{err}"
        );
    }

    #[test]
    fn units_block_is_mandatory() {
        let no_units = r#"{ "schema_version": "0.2", "materials": {} }"#;
        let err = serde_json::from_str::<SprintTagManifest>(no_units)
            .unwrap_err()
            .to_string();
        assert!(err.contains("units"), "{err}");
    }

    fn mesh(vertices_in_mm: bool) -> SprintMeshPayload {
        SprintMeshPayload {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            indices: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
            face_pick_ids: vec![70_000, 70_001, 0, 5],
            face_id_to_entity_ref: BTreeMap::from([
                (5, "b1:F05".to_string()),
                (70_000, "b1:F01".to_string()),
                (70_001, "b1:F02".to_string()),
            ]),
            vertices_in_mm,
        }
    }

    #[test]
    fn units_must_agree_with_vertices_in_mm() {
        let mm: SprintTagManifest = serde_json::from_str(&manifest_json(AL, "[]")).unwrap();
        validate_sprint_request(&mm, &mesh(true)).unwrap();
        let err = validate_sprint_request(&mm, &mesh(false)).unwrap_err();
        assert_eq!(err.code(), "invalid_parameter");
        assert!(err.to_string().contains("vertices_in_mm is false"), "{err}");

        let m: SprintTagManifest = serde_json::from_str(
            &manifest_json(AL, "[]").replace(r#""length": "mm""#, r#""length": "m""#),
        )
        .unwrap();
        validate_sprint_request(&m, &mesh(false)).unwrap();
        assert!(validate_sprint_request(&m, &mesh(true)).is_err());
        // Metres are an accepted manifest length unit as long as the mesh agrees.
        let with_bc: SprintTagManifest = serde_json::from_str(
            &manifest_json(AL, &format!("[{FIX}]"))
                .replace(r#""length": "mm""#, r#""length": "m""#),
        )
        .unwrap();
        interpret_sprint_manifest("t", &with_bc, SolverSettings::default()).unwrap();
    }

    #[test]
    fn wide_pick_ids_are_renumbered_and_keep_their_entity_refs() {
        let src = sprint_mesh_to_geometry(&mesh(true)).unwrap();
        use blocks_geometry::GeometrySource;
        let regions = src.feature_regions();
        let names: Vec<(u16, &str)> = regions.iter().map(|r| (r.id, r.name.as_str())).collect();
        // Compact ids follow ascending pick-id order: 5, 70000, 70001.
        assert_eq!(names, vec![(1, "b1:F05"), (2, "b1:F01"), (3, "b1:F02")]);
        assert_eq!(regions[1].entity_ref.as_deref(), Some("b1:F01"));
    }

    #[test]
    fn untagged_pick_ids_without_an_entity_ref_are_rejected() {
        let mut m = mesh(true);
        m.face_pick_ids[2] = 9;
        let Err(err) = sprint_mesh_to_geometry(&m) else {
            panic!("an unmapped pick id must be rejected");
        };
        assert_eq!(err.code(), "invalid_mesh");
        assert!(err.to_string().contains("face_pick_id 9"), "{err}");

        let mut zero = mesh(true);
        zero.face_id_to_entity_ref.insert(0, "b1:F00".into());
        assert!(sprint_mesh_to_geometry(&zero).is_err());
    }

    #[test]
    fn anchors_are_validated_and_echoed_with_hotspots() {
        let json = manifest_json(AL, &format!("[{FIX}]")).replacen(
            "{",
            r#"{ "anchors": { "b1:F01": { "centroid": [1.0, 2.0, 3.0], "area": 12.5, "normal": [0, 0, 1] } },"#,
            1,
        );
        let m: SprintTagManifest = serde_json::from_str(&json).unwrap();
        validate_sprint_request(&m, &mesh(true)).unwrap();

        let hs = |eref: Option<&str>| Hotspot {
            rank: 1,
            quantity: "von_mises_pa".into(),
            value_si: 2.0e6,
            position_m: [0.001, 0.002, 0.003],
            suggested_refine_radius_m: 0.001,
            region_id: 1,
            region_name: None,
            entity_ref: eref.map(Into::into),
        };
        let out = hotspots_to_sprint(
            &[hs(Some("b1:F01")), hs(Some("b1:F02")), hs(None)],
            &m.anchors,
        );
        assert_eq!(out[0].anchor, Some(m.anchors["b1:F01"].clone()));
        assert_eq!(out[0].stress_mpa, 2.0);
        assert_eq!(out[1].anchor, None);
        assert_eq!(out[2].anchor, None);
        let v = serde_json::to_value(&out[0]).unwrap();
        assert_eq!(v["anchor"]["area"], 12.5);

        // An anchor for a face the mesh does not carry, or a non-finite one, is refused.
        let unknown: SprintTagManifest = serde_json::from_str(
            &json.replace(r#""b1:F01": { "centroid""#, r#""b9:F99": { "centroid""#),
        )
        .unwrap();
        let err = validate_sprint_request(&unknown, &mesh(true))
            .unwrap_err()
            .to_string();
        assert!(err.contains("b9:F99"), "{err}");
        let mut bad = m.clone();
        bad.anchors.get_mut("b1:F01").unwrap().area = -1.0;
        assert!(validate_sprint_request(&bad, &mesh(true)).is_err());
        let extra = json.replace(r#""area": 12.5"#, r#""area": 12.5, "perimeter": 4"#);
        assert!(serde_json::from_str::<SprintTagManifest>(&extra).is_err());
    }

    #[test]
    fn bc_targets_must_exist_in_the_mesh() {
        let bcs = r#"[{ "id": "bc_fix", "kind": "fixed_support", "targets": ["b1:F77"] }]"#;
        let m: SprintTagManifest = serde_json::from_str(&manifest_json(AL, bcs)).unwrap();
        let err = validate_sprint_request(&m, &mesh(true))
            .unwrap_err()
            .to_string();
        assert!(err.contains("bc_fix") && err.contains("b1:F77"), "{err}");
    }

    #[test]
    fn capability_table_and_interpreter_cannot_drift() {
        let caps = sprint_manifest_capabilities();
        assert_eq!(caps["schema_version"], "0.2");
        let kinds: Vec<&str> = caps["bc_kinds"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k.as_str().unwrap())
            .collect();
        assert_eq!(kinds.len(), SPRINT_BC_KINDS.len());
        // Every advertised kind is accepted with exactly its advertised field ...
        for info in SPRINT_BC_KINDS {
            assert!(kinds.contains(&info.kind));
            let value = match info.value_field {
                None => String::new(),
                Some(("pressure_mpa", _)) => r#", "pressure_mpa": 1.5"#.to_string(),
                Some((f, _)) => format!(r#", "{f}": [0, 0, -1]"#),
            };
            let bcs = format!(
                r#"[{{ "id": "x", "kind": "{}", "targets": ["b1:F02"]{value} }}, {FIX}]"#,
                info.kind
            );
            let i = interpret(AL, &bcs).unwrap_or_else(|e| panic!("{}: {e}", info.kind));
            assert_eq!(i.boundary_conditions[0].blocks_feature, info.blocks_feature);
            let unit_keys: Vec<&String> = i.boundary_conditions[0].units_si.keys().collect();
            let value_keys: Vec<&String> = i.boundary_conditions[0].values_si.keys().collect();
            assert_eq!(unit_keys, value_keys, "{}", info.kind);
        }
        // ... and kinds that are not advertised are refused, the named rejections with a reason.
        for (kind, why) in SPRINT_REJECTED_BC_KINDS {
            assert!(!kinds.contains(kind));
            let bcs = format!(r#"[{{ "id": "x", "kind": "{kind}", "targets": ["b1:F02"] }}]"#);
            let err = interpret(AL, &bcs).unwrap_err().to_string();
            assert!(err.contains(why), "{err}");
        }
        for kind in ["remote_force", "moment", "thermal", "gravity"] {
            let bcs = format!(r#"[{{ "id": "x", "kind": "{kind}", "targets": ["b1:F02"] }}]"#);
            assert_eq!(
                interpret(AL, &bcs).unwrap_err().code(),
                "unsupported_feature"
            );
        }
        assert_eq!(
            caps["bc_fields"],
            serde_json::json!(["force_n", "pressure_mpa", "displacement_mm"])
        );
        assert_eq!(caps["units"]["length"], "mm");
    }

    #[test]
    fn face_map_keys_parse_as_integers_directly_and_through_buffered_content() {
        let json = r#"{
            "vertices": [[0,0,0],[1,0,0],[0,1,0]],
            "indices": [[0,1,2]],
            "face_pick_ids": [7],
            "face_id_to_entity_ref": {"7": "b1:F07", "4294967295": "b1:F99"}
        }"#;
        // Direct route (what /v1/sprint/verify uses).
        let direct: SprintMeshPayload = serde_json::from_str(json).unwrap();
        assert_eq!(direct.face_id_to_entity_ref[&7], "b1:F07");
        assert_eq!(direct.face_id_to_entity_ref[&u32::MAX], "b1:F99");
        // Buffered route (what an internally tagged enum such as the engine's
        // `GeometrySourceSpec` does to its fields): keys arrive as strings.
        let value: serde_json::Value = serde_json::from_str(json).unwrap();
        let buffered: SprintMeshPayload = serde_json::from_value(value).unwrap();
        assert_eq!(buffered, direct);
        // Round trip.
        let back: SprintMeshPayload =
            serde_json::from_str(&serde_json::to_string(&direct).unwrap()).unwrap();
        assert_eq!(back, direct);

        for bad in ["abc", "-1", "1.5", "", " 1", "01", "4294967296", "+3"] {
            let j = json.replace("\"7\":", &format!("\"{bad}\":"));
            let e = serde_json::from_str::<SprintMeshPayload>(&j)
                .unwrap_err()
                .to_string();
            assert!(
                e.contains("face pick id") || e.contains("32 bits"),
                "key {bad:?}: {e}"
            );
            let v: serde_json::Value = serde_json::from_str(&j).unwrap();
            assert!(
                serde_json::from_value::<SprintMeshPayload>(v).is_err(),
                "key {bad:?}"
            );
        }
    }
}
