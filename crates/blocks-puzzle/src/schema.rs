//! JSON Schema fragments for the `blocks-core` types embedded in the Sprint verify response.
//!
//! `blocks-core` does not derive `JsonSchema` (it has no schema dependency), so the two core
//! types that appear on the Sprint wire are described by hand here. The tests in this module
//! check real serialised values against the fragments, so a core type that stops matching
//! fails the build instead of silently invalidating the published schema.

use schemars::{Schema, SchemaGenerator, json_schema};

use crate::sprint::SPRINT_BC_KINDS;

/// `InterpretedBc.blocks_feature`: exactly the feature types the Sprint kinds table maps to.
pub fn feature_type(_: &mut SchemaGenerator) -> Schema {
    let mut names: Vec<serde_json::Value> = Vec::new();
    for k in SPRINT_BC_KINDS {
        let v = serde_json::to_value(k.blocks_feature).unwrap_or(serde_json::Value::Null);
        if !names.contains(&v) {
            names.push(v);
        }
    }
    json_schema!({
        "type": "string",
        "enum": names,
        "description": "Blocks feature type the boundary condition was solved as."
    })
}

/// `SprintVerifyResponse.confidence` (`blocks_core::ConfidenceReport`). Only the members the
/// cross-application contract names are required; the report may carry more.
pub fn confidence_report(_: &mut SchemaGenerator) -> Schema {
    json_schema!({
        "type": "object",
        "description": "Blocks confidence report. `escalation.recommended` means a full-fidelity solve is advised (for example export the study to Puzzle from Sprint).",
        "required": ["overall_grade", "escalation"],
        "properties": {
            "overall_grade": {
                "type": "string",
                "description": "ballpark_reliable, directional_only or low_confidence_escalate"
            },
            "estimated_uncertainty": {
                "type": "object",
                "required": ["method"],
                "properties": {
                    "primary_field_pct": { "type": ["number", "null"], "description": "Estimated discretisation error of the primary field, percent" },
                    "peak_gradient_pct": { "type": ["number", "null"], "description": "Estimated discretisation error of the peak gradient quantity, percent" },
                    "method": { "type": "string" }
                }
            },
            "geometry_resolution": {
                "type": "object",
                "properties": {
                    "voxel_size_m": { "type": "number", "description": "Voxel size in metres" }
                }
            },
            "physics_flags": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["code", "severity", "message"],
                    "properties": {
                        "code": { "type": "string" },
                        "severity": { "type": "string" },
                        "message": { "type": "string" }
                    }
                }
            },
            "omitted_physics": { "type": "array", "items": { "type": "string" } },
            "escalation": {
                "type": "object",
                "required": ["recommended", "reason"],
                "properties": {
                    "recommended": { "type": "boolean" },
                    "reason": { "type": "string" }
                }
            }
        }
    })
}

/// Minimal JSON Schema instance check covering the keywords the published schemas use
/// (`type`, `enum`, `const`, `required`, `properties`, `additionalProperties`, `items`,
/// `prefixItems`, `patternProperties` (digit keys only), `anyOf`, `oneOf`, `$ref` into `$defs`, `minItems` / `maxItems`). Returns the
/// first violation as a JSON-pointer-like path and a reason. Used by the schema tests here and
/// in `blocksd`; it is not a general-purpose validator.
pub fn check_instance(
    root: &serde_json::Value,
    schema: &serde_json::Value,
    value: &serde_json::Value,
    path: &str,
) -> Result<(), String> {
    use serde_json::Value;
    let obj = match schema {
        Value::Bool(true) => return Ok(()),
        Value::Bool(false) => return Err(format!("{path}: schema is `false`")),
        Value::Object(o) => o,
        _ => return Err(format!("{path}: schema is not an object")),
    };
    if let Some(Value::String(r)) = obj.get("$ref") {
        let name = r
            .strip_prefix("#/$defs/")
            .ok_or_else(|| format!("{path}: unsupported $ref '{r}'"))?;
        let target = root
            .get("$defs")
            .and_then(|d| d.get(name))
            .ok_or_else(|| format!("{path}: unresolved $ref '{r}'"))?;
        return check_instance(root, target, value, path);
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(alts)) = obj.get(key)
            && !alts
                .iter()
                .any(|s| check_instance(root, s, value, path).is_ok())
        {
            return Err(format!("{path}: matches no alternative of {key}"));
        }
    }
    if let Some(t) = obj.get("type") {
        let is = |name: &str| match name {
            "null" => value.is_null(),
            "boolean" => value.is_boolean(),
            "string" => value.is_string(),
            "number" => value.is_number(),
            "integer" => value.is_i64() || value.is_u64(),
            "array" => value.is_array(),
            "object" => value.is_object(),
            _ => false,
        };
        let ok = match t {
            Value::String(n) => is(n),
            Value::Array(ns) => ns.iter().filter_map(Value::as_str).any(is),
            _ => false,
        };
        if !ok {
            return Err(format!("{path}: expected type {t}, found {value}"));
        }
    }
    if let Some(Value::Array(allowed)) = obj.get("enum")
        && !allowed.contains(value)
    {
        return Err(format!("{path}: {value} is not one of {allowed:?}"));
    }
    if let Some(c) = obj.get("const")
        && c != value
    {
        return Err(format!("{path}: expected constant {c}, found {value}"));
    }
    if let Value::Object(map) = value {
        if let Some(Value::Array(req)) = obj.get("required") {
            for r in req.iter().filter_map(Value::as_str) {
                if !map.contains_key(r) {
                    return Err(format!("{path}: missing required member '{r}'"));
                }
            }
        }
        let props = obj.get("properties").and_then(Value::as_object);
        let patterns = obj.get("patternProperties").and_then(Value::as_object);
        for (k, v) in map {
            // The only key pattern the published schemas use is "all decimal digits".
            let by_pattern = match patterns {
                None => None,
                Some(p) => {
                    if let Some(other) = p.keys().find(|pat| pat.as_str() != r"^\d+$") {
                        return Err(format!("{path}: unsupported key pattern '{other}'"));
                    }
                    p.get(r"^\d+$")
                        .filter(|_| !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit()))
                }
            };
            match props.and_then(|p| p.get(k)).or(by_pattern) {
                Some(sub) => check_instance(root, sub, v, &format!("{path}/{k}"))?,
                None => match obj.get("additionalProperties") {
                    Some(Value::Bool(false)) => {
                        return Err(format!("{path}: unexpected member '{k}'"));
                    }
                    Some(sub @ Value::Object(_)) => {
                        check_instance(root, sub, v, &format!("{path}/{k}"))?;
                    }
                    _ => {}
                },
            }
        }
    }
    if let Value::Array(items) = value {
        if let Some(n) = obj.get("minItems").and_then(Value::as_u64)
            && (items.len() as u64) < n
        {
            return Err(format!("{path}: fewer than {n} items"));
        }
        if let Some(n) = obj.get("maxItems").and_then(Value::as_u64)
            && (items.len() as u64) > n
        {
            return Err(format!("{path}: more than {n} items"));
        }
        let prefix = obj
            .get("prefixItems")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        for (i, item) in items.iter().enumerate() {
            let sub = prefix.get(i).or_else(|| obj.get("items"));
            if let Some(sub) = sub {
                check_instance(root, sub, item, &format!("{path}/{i}"))?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use blocks_core::{
        ConfidenceReport, EstimatedUncertainty, GeometryResolutionReport, PhysicsFlag,
    };
    use serde_json::json;

    fn report(flags: Vec<PhysicsFlag>) -> ConfidenceReport {
        ConfidenceReport::from_evidence(
            EstimatedUncertainty {
                primary_field_pct: Some(4.0),
                peak_gradient_pct: None,
                method: "test".into(),
            },
            GeometryResolutionReport {
                voxel_size_m: 0.001,
                active_bricks: 1,
                active_voxels: 1,
                cut_voxels: 0,
                min_wall_voxels: None,
                underresolved_regions: vec![],
            },
            flags,
            vec!["plasticity".into()],
        )
    }

    #[test]
    fn real_confidence_reports_match_the_hand_written_fragment() {
        let schema = confidence_report(&mut SchemaGenerator::default()).to_value();
        for r in [
            report(vec![]),
            report(vec![PhysicsFlag::warning("w", "warned")]),
            report(vec![PhysicsFlag::error("e", "failed")]),
        ] {
            let v = serde_json::to_value(&r).unwrap();
            check_instance(&schema, &schema, &v, "confidence").unwrap();
        }
    }

    #[test]
    fn the_fragment_rejects_a_report_without_escalation() {
        let schema = confidence_report(&mut SchemaGenerator::default()).to_value();
        let mut v = serde_json::to_value(report(vec![])).unwrap();
        let old = v.as_object_mut().unwrap().remove("escalation").unwrap();
        assert!(check_instance(&schema, &schema, &v, "confidence").is_err());
        v["ready_for_puzzle"] = old;
        assert!(check_instance(&schema, &schema, &v, "confidence").is_err());
    }

    #[test]
    fn feature_type_fragment_lists_exactly_the_table_features() {
        let schema = feature_type(&mut SchemaGenerator::default()).to_value();
        assert_eq!(
            schema["enum"],
            json!(["fixed", "force", "pressure", "displacement"])
        );
    }

    #[test]
    fn the_checker_catches_each_kind_of_violation() {
        let s = json!({
            "type": "object", "required": ["a"], "additionalProperties": false,
            "properties": {
                "a": { "type": "integer" },
                "b": { "type": ["string", "null"] },
                "c": { "type": "array", "items": { "$ref": "#/$defs/N" }, "minItems": 1 }
            },
            "$defs": { "N": { "type": "number" } }
        });
        let ok = json!({ "a": 1, "b": null, "c": [1.5] });
        check_instance(&s, &s, &ok, "").unwrap();
        let keyed = json!({
            "type": "object", "additionalProperties": false,
            "patternProperties": { "^\\d+$": { "type": "string" } }
        });
        check_instance(&keyed, &keyed, &json!({ "12": "a" }), "").unwrap();
        assert!(check_instance(&keyed, &keyed, &json!({ "x1": "a" }), "").is_err());
        assert!(check_instance(&keyed, &keyed, &json!({ "12": 3 }), "").is_err());
        for bad in [
            json!({ "b": "x" }),
            json!({ "a": 1.5 }),
            json!({ "a": 1, "z": 0 }),
            json!({ "a": 1, "b": 3 }),
            json!({ "a": 1, "c": [] }),
            json!({ "a": 1, "c": ["x"] }),
        ] {
            assert!(check_instance(&s, &s, &bad, "").is_err(), "{bad}");
        }
    }
}
