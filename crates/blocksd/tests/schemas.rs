//! The JSON Schemas in `schemas/` are generated from the Rust types. This test fails when a
//! checked-in file is stale, and checks real requests, responses and error bodies against them.
//!
//! Refresh the files with `BLOCKS_UPDATE_SCHEMAS=1 cargo test -p blocksd --test schemas`.

mod common;

use std::path::PathBuf;

use blocks_puzzle::schema::check_instance;
use blocksd::schema::{published_schemas, render};
use common::*;
use serde_json::{Value, json};

fn schemas_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../schemas")
}

fn schema(file: &str) -> Value {
    published_schemas()
        .into_iter()
        .find(|(f, _)| *f == file)
        .map(|(_, s)| s)
        .unwrap_or_else(|| panic!("no published schema named {file}"))
}

fn conforms(file: &str, value: &Value) -> Result<(), String> {
    let s = schema(file);
    check_instance(&s, &s, value, "")
}

#[test]
fn checked_in_schemas_are_up_to_date() {
    let dir = schemas_dir();
    let update = std::env::var_os("BLOCKS_UPDATE_SCHEMAS").is_some();
    if update {
        std::fs::create_dir_all(&dir).unwrap();
    }
    let mut expected_files = Vec::new();
    for (file, schema) in published_schemas() {
        expected_files.push(file.to_string());
        let path = dir.join(file);
        let fresh = render(&schema);
        if update {
            std::fs::write(&path, &fresh).unwrap();
            continue;
        }
        let on_disk = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            panic!(
                "{} is missing ({e}); run BLOCKS_UPDATE_SCHEMAS=1 cargo test -p blocksd --test schemas",
                path.display()
            )
        });
        assert!(
            on_disk == fresh,
            "{} is stale: it no longer matches the Rust types. Run BLOCKS_UPDATE_SCHEMAS=1 cargo test -p blocksd --test schemas and commit the result",
            path.display()
        );
    }
    // No orphaned schema files either.
    let mut on_disk: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".schema.json"))
        .collect();
    on_disk.sort();
    expected_files.sort();
    assert_eq!(on_disk, expected_files);
}

#[test]
fn the_request_schema_accepts_real_requests_and_rejects_removed_spellings() {
    let file = "sprint-verify-request.schema.json";
    conforms(file, &sprint_body()).unwrap();
    let mut full = sprint_body();
    full["client_job_id"] = json!("sprint-42");
    full["manifest"]["anchors"] =
        json!({ "b1:F01": { "centroid": [0.0, 5.0, 5.0], "area": 100.0, "normal": [-1, 0, 0] } });
    conforms(file, &full).unwrap();

    let mut with_type = sprint_body();
    with_type["manifest"]["boundary_conditions"][0]["type"] = json!("fixed_support");
    assert!(conforms(file, &with_type).unwrap_err().contains("type"));
    let mut with_pa = sprint_body();
    with_pa["manifest"]["boundary_conditions"][1]["pressure_pa"] = json!(1.0);
    assert!(
        conforms(file, &with_pa)
            .unwrap_err()
            .contains("pressure_pa")
    );
    let mut no_units = sprint_body();
    no_units["manifest"]
        .as_object_mut()
        .unwrap()
        .remove("units");
    assert!(conforms(file, &no_units).unwrap_err().contains("units"));
    let mut no_mesh = sprint_body();
    no_mesh.as_object_mut().unwrap().remove("mesh");
    assert!(conforms(file, &no_mesh).is_err());
}

#[test]
fn real_responses_and_errors_conform_to_their_schemas() {
    let st = state();
    let srv = http(&st);
    let mut body = sprint_body();
    body["client_job_id"] = json!("schema-check");
    body["manifest"]["anchors"] =
        json!({ "b1:F01": { "centroid": [0.0, 5.0, 5.0], "area": 100.0, "normal": [-1, 0, 0] } });
    let r = request(srv.addr(), "POST", "/v1/sprint/verify", Some(&body));
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    let v = r.json();
    conforms("sprint-verify-response.schema.json", &v).unwrap();
    assert_eq!(v["client_job_id"], "schema-check");

    // A response that still used the pre-v3 key would not conform.
    let mut old = v.clone();
    let esc = old["confidence"]
        .as_object_mut()
        .unwrap()
        .remove("escalation")
        .unwrap();
    old["confidence"]["ready_for_puzzle"] = esc;
    assert!(conforms("sprint-verify-response.schema.json", &old).is_err());

    // Error bodies: a dispatcher failure (with `code`) and HTTP-layer refusals (without).
    let mut bad = sprint_body();
    bad["manifest"]["materials"] = json!({});
    let e1 = request(srv.addr(), "POST", "/v1/sprint/verify", Some(&bad));
    assert_eq!(e1.status, 422);
    conforms("error-body.schema.json", &e1.json()).unwrap();
    assert!(e1.json()["code"].is_i64());
    let e2 = request(srv.addr(), "GET", "/no/such/route", None);
    assert_eq!(e2.status, 404);
    conforms("error-body.schema.json", &e2.json()).unwrap();
    let e3 = request_with(srv.addr(), "GET", "/v1/health", None, &[]);
    assert_eq!(e3.status, 401);
    conforms("error-body.schema.json", &e3.json()).unwrap();
    assert!(conforms("error-body.schema.json", &json!({ "message": "x" })).is_err());
}
