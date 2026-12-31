//! Choosing a voxel size and refining hotspots through the daemon, as Sprint does.

mod common;

use common::*;
use serde_json::{Value, json};

fn plan(params: Value) -> (u16, Value) {
    let st = state();
    let srv = http(&st);
    rpc(srv.addr(), "plan_voxel_size", params)
}

fn sprint_mesh_plan() -> Value {
    json!({
        "source": { "kind": "sprint_mesh", "payload": sprint_body()["mesh"] },
        "physics": "solid_mechanics",
    })
}

#[test]
fn a_sprint_mesh_is_planned_and_the_plan_solves() {
    let st = state();
    let srv = http(&st);
    let (status, env) = rpc(srv.addr(), "plan_voxel_size", sprint_mesh_plan());
    assert_eq!(status, 200, "{env}");
    let p = &env["result"];
    assert_eq!(p["verdict"], "resolved", "{p}");
    assert_eq!(p["fits"], true);
    let across = p["thinnest"]["voxels"].as_f64().unwrap();
    assert!((8.0..16.5).contains(&across), "{p}");
    assert!(p["min_voxel_size_m"].as_f64() <= p["voxel_size_m"].as_f64());

    let mut body = sprint_body();
    body["voxel_size_m"] = p["voxel_size_m"].clone();
    let r = request(srv.addr(), "POST", "/v1/sprint/verify", Some(&body));
    assert_eq!(r.status, 200, "{}", r.json());
}

#[test]
fn an_unknown_key_or_a_flow_study_is_refused() {
    let mut p = sprint_mesh_plan();
    p["voxels"] = json!(3);
    assert!(plan(p).0 >= 400);
    let mut p = sprint_mesh_plan();
    p["physics"] = json!("fluid_flow");
    let (status, env) = plan(p);
    assert_eq!(status, 422, "{env}");
}

#[test]
fn verify_refines_hotspots_when_asked() {
    let st = state();
    let srv = http(&st);
    let solve = |n: Option<usize>| {
        let mut body = sprint_body();
        if let Some(n) = n {
            body["refine_hotspots"] = json!(n);
        }
        let r = request(srv.addr(), "POST", "/v1/sprint/verify", Some(&body));
        assert_eq!(r.status, 200, "{}", r.json());
        r.json()
    };
    let (plain, refined) = (solve(None), solve(Some(1)));
    let method = |v: &Value| v["confidence"]["estimated_uncertainty"]["method"].clone();
    assert_ne!(method(&plain), "v2_local_patch_refinement_h_over_2");
    assert_eq!(method(&refined), "v2_local_patch_refinement_h_over_2");
    assert!(refined["max_stress_mpa"].as_f64() >= plain["max_stress_mpa"].as_f64());
}
