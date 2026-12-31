//! End-to-end contract tests: the IPC + HTTP round trip, error statuses and codes, path
//! containment over every transport, and the strict Sprint verify contract.

mod common;

use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::sync::Arc;

use blocksd::{IpcCallError, IpcClient, IpcConfig, IpcServerHandle, WorkspaceRoots};
use common::*;
use serde_json::{Value, json};

/// Successor of the original `blocksd_unix_ipc_http_sprint_verify_and_mmap_shm_roundtrip`:
/// identical physics assertions; the shared-memory leg is replaced by the HTTP field route
/// because the shm data plane was removed.
#[test]
fn blocksd_unix_ipc_http_sprint_verify_and_field_roundtrip() {
    let st = state_default_backend();
    let sock = unique_sock("rt");
    let ipc_srv = IpcServerHandle::spawn(&sock, Arc::clone(&st), IpcConfig::default()).unwrap();
    let http_srv = http(&st);

    // The socket is private to the user.
    assert_eq!(
        std::fs::metadata(&sock).unwrap().permissions().mode() & 0o777,
        0o600
    );

    // 1. Unix socket JSON-RPC: load -> configure -> solve.
    let mut client = IpcClient::connect(&sock).unwrap();
    let health = client.call("health", Value::Null).unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["api_version"], 3);
    for key in [
        "name",
        "version",
        "backend",
        "session_generation",
        "capabilities_hash",
    ] {
        assert!(!health[key].is_null(), "health is missing {key}: {health}");
    }
    assert_eq!(health["capabilities_hash"].as_str().unwrap().len(), 16);

    let model = client.call("load_geometry", box_geometry()).unwrap();
    let model_id = model["model_id"].as_str().unwrap().to_string();
    let study = client
        .call("configure_study", cantilever_spec(&model_id))
        .unwrap();
    let study_id = study["study_id"].as_str().unwrap().to_string();
    let solved = client
        .call("solve", json!({ "study_id": study_id }))
        .unwrap();
    let disp_m = solved["estimates"]["max_displacement_m"].as_f64().unwrap();
    assert!(disp_m > 1.0e-3 && disp_m < 2.0e-3, "disp_m={disp_m}");

    // The removed shm RPC says so, with its own code.
    match client.call_raw("publish_field_shm", json!({ "study_id": study_id })) {
        Err(IpcCallError::Rpc(e)) => {
            assert_eq!(e.error_code, "removed");
            assert_eq!(e.code, -32011);
        }
        other => panic!("expected a 'removed' error, got {other:?}"),
    }

    // 2. HTTP /v1/sprint/verify round trip.
    let mut body = sprint_body();
    body["publish_shm"] = json!(true);
    let r = request(http_srv.addr(), "POST", "/v1/sprint/verify", Some(&body));
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    let v = r.json();
    // Timoshenko tip deflection for this 100 x 10 x 10 mm 6061-T6 cantilever under 500 N is
    // 2.926 mm. (The earlier `> 3.5` bound only held for a fixture whose faces were wound
    // inward, which the mesh check now rejects.)
    let disp = v["max_disp_mm"].as_f64().unwrap();
    assert!(
        (disp - 2.926).abs() / 2.926 < 0.12,
        "tip deflection {disp} mm is not within 12% of 2.926 mm"
    );
    assert!(v["max_stress_mpa"].as_f64().unwrap() > 80.0);
    // shm is gone: no id, and the request flag is called out as deprecated.
    assert!(v.get("shm_field_id").is_none());
    assert!(
        v["deprecations"][0]
            .as_str()
            .unwrap()
            .contains("publish_shm")
    );
    // The material and boundary conditions actually used are echoed.
    assert_eq!(v["material_used"]["name"], "6061-T6 Aluminum");
    assert_eq!(v["material_used"]["E_mpa"], 68900.0);
    assert_eq!(v["material_used"]["bodies"], json!(["b1"]));
    let bcs = v["interpreted_boundary_conditions"].as_array().unwrap();
    assert_eq!(bcs.len(), 2);
    assert_eq!(bcs[0]["id"], "bc_fix");
    assert_eq!(bcs[0]["blocks_feature"], "fixed");
    assert_eq!(bcs[1]["sprint_kind"], "bearing_load");
    assert_eq!(bcs[1]["blocks_feature"], "force");
    assert_eq!(bcs[1]["values_si"]["y"], -500.0);
    assert_eq!(bcs[1]["units_si"]["y"], "N");
    // The response says what its numbers are measured in, and carries `escalation`.
    assert_eq!(v["units"]["stress"], "MPa");
    assert_eq!(v["units"]["displacement"], "mm");
    assert!(v["confidence"]["escalation"]["recommended"].is_boolean());
    assert!(v["confidence"]["escalation"]["reason"].is_string());
    assert!(v["confidence"].get("ready_for_puzzle").is_none());
    // The pre-v3 alias route is gone.
    let r2 = request(http_srv.addr(), "POST", "/solve", Some(&sprint_body()));
    assert_eq!(r2.status, 404);
    assert_eq!(r2.json()["error_code"], "route_not_found");
    // Without publish_shm there is nothing deprecated to report.
    let r3 = request(
        http_srv.addr(),
        "POST",
        "/v1/sprint/verify",
        Some(&sprint_body()),
    );
    assert_eq!(r3.status, 200);
    assert!(r3.json().get("deprecations").is_none());

    // 3. HTTP binary field endpoint for the IPC-solved study.
    let f = request(
        http_srv.addr(),
        "GET",
        &format!("/v1/fields/{study_id}/von_mises_pa"),
        None,
    );
    assert_eq!(f.status, 200);
    assert!(f.headers.contains("X-Blocks-Unit: Pa"));
    let dims: Vec<usize> = f
        .headers
        .lines()
        .find_map(|l| l.strip_prefix("X-Blocks-Dims: "))
        .unwrap()
        .split(',')
        .map(|d| d.trim().parse().unwrap())
        .collect();
    assert_eq!(f.body.len(), dims[0] * dims[1] * dims[2] * 4);
    let peak = f
        .body
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .fold(0.0f32, f32::max);
    assert!(peak > 50e6, "expected > 50 MPa in the field, got {peak}");

    // Unknown study / field over the field route.
    let nf = request(
        http_srv.addr(),
        "GET",
        "/v1/fields/study_does_not_exist/von_mises_pa",
        None,
    );
    assert_eq!(nf.status, 404);
    assert_eq!(nf.json()["error_code"], "not_found");

    ipc_srv.stop();
    assert!(!sock.exists(), "socket must be removed on stop");
    http_srv.stop();
}

#[test]
fn statuses_and_rpc_codes_are_distinct() {
    let st = state();
    let srv = http(&st);
    let a = srv.addr();

    // Unknown method: -32601 / 404.
    let (status, env) = rpc(a, "no_such_method", json!({}));
    assert_eq!(
        (status, env["error"]["code"].as_i64().unwrap()),
        (404, -32601)
    );
    assert_eq!(env["error"]["error_code"], "method_not_found");
    assert_eq!(env["id"], 7);

    // Bad params (missing, wrong type, unknown field): -32602 / 400.
    for params in [
        json!({}),
        json!({ "study_id": 5 }),
        json!({ "study_id": "s", "bogus": 1 }),
    ] {
        let (status, env) = rpc(a, "solve", params.clone());
        assert_eq!(
            (status, env["error"]["code"].as_i64().unwrap()),
            (400, -32602),
            "{params}"
        );
        assert_eq!(env["error"]["error_code"], "invalid_params");
    }

    // Unknown study / model / job: -32002 / 404.
    for (method, params) in [
        ("solve", json!({ "study_id": "study_999" })),
        ("probe", json!({ "study_id": "study_999" })),
        (
            "compare",
            json!({ "study_a": "study_998", "study_b": "study_999" }),
        ),
        ("configure_study", cantilever_spec("model_999")),
        ("job_status", json!({ "job_id": "job_999999" })),
        ("job_result", json!({ "job_id": "job_999999" })),
        ("cancel", json!({ "job_id": "job_999999" })),
    ] {
        let (status, env) = rpc(a, method, params);
        assert_eq!(
            (status, env["error"]["code"].as_i64().unwrap()),
            (404, -32002),
            "{method}: {env}"
        );
        assert_eq!(env["error"]["error_code"], "not_found", "{method}");
    }

    // Engine validation failure: -32001 / 422 with the engine's own error_code.
    let (status, env) = rpc(
        a,
        "load_geometry",
        json!({ "name": "bad", "source": { "kind": "rhai", "script": "this is not rhai (", "bounds_min_m": [0,0,0], "bounds_max_m": [1,1,1] } }),
    );
    assert_eq!(
        (status, env["error"]["code"].as_i64().unwrap()),
        (422, -32001),
        "{env}"
    );

    // Solving before... exporting an unsolved study: 409 not_solved.
    let (_, model) = rpc(a, "load_geometry", box_geometry());
    let model_id = model["result"]["model_id"].as_str().unwrap().to_string();
    let (_, study) = rpc(a, "configure_study", cantilever_spec(&model_id));
    let study_id = study["result"]["study_id"].as_str().unwrap().to_string();
    let ws = unique_dir("unsolved");
    let st2 = state_with(WorkspaceRoots::new([&ws]).unwrap(), 32);
    let srv2 = http(&st2);
    let (_, m2) = rpc(srv2.addr(), "load_geometry", box_geometry());
    let (_, s2) = rpc(
        srv2.addr(),
        "configure_study",
        cantilever_spec(m2["result"]["model_id"].as_str().unwrap()),
    );
    let (status, env) = rpc(
        srv2.addr(),
        "export_study_bundle",
        json!({ "study_id": s2["result"]["study_id"], "out_dir": ws.join("pkg") }),
    );
    assert_eq!(
        (status, env["error"]["code"].as_i64().unwrap()),
        (409, -32010),
        "{env}"
    );
    assert_eq!(env["error"]["error_code"], "not_solved");
    let _ = study_id;

    // Malformed JSON, non-object, batch, wrong jsonrpc version: 400 with -32700 / -32600.
    let port = a.port();
    let post = |body: &str| {
        let raw = format!(
            "POST /v1/rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let r = raw_request(a, raw.as_bytes());
        (r.status, r.json())
    };
    let (status, env) = post("{not json");
    assert_eq!(
        (status, env["error"]["code"].as_i64().unwrap()),
        (400, -32700)
    );
    for bad in [
        r#""a string""#,
        r#"[{"jsonrpc":"2.0","id":1,"method":"health"}]"#,
        r#"{"jsonrpc":"1.0","id":1,"method":"health"}"#,
        r#"{"id":1}"#,
    ] {
        let (status, env) = post(bad);
        assert_eq!(
            (status, env["error"]["code"].as_i64().unwrap()),
            (400, -32600),
            "{bad}"
        );
    }

    // Unknown route and wrong method on a known route.
    assert_eq!(request(a, "GET", "/v1/nope", None).status, 404);
    assert_eq!(request(a, "GET", "/v1/rpc", None).status, 405);
    assert_eq!(
        request(a, "POST", "/v1/health", Some(&json!({}))).status,
        405
    );

    // Malformed JSON on the verify route is 400, not 422.
    let raw = format!(
        "POST /v1/sprint/verify HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: 1\r\nConnection: close\r\n\r\n{{"
    );
    assert_eq!(raw_request(a, raw.as_bytes()).status, 400);
    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn path_parameters_are_contained_over_http_and_ipc() {
    let base = unique_dir("paths");
    let ws = base.join("ws");
    std::fs::create_dir_all(ws.join("pkg")).unwrap();
    std::fs::write(base.join("outside.stl"), "solid t\nendsolid t\n").unwrap();
    std::fs::create_dir_all(base.join("outside_pkg")).unwrap();

    let none = state(); // default: no workspace roots
    let with = state_with(WorkspaceRoots::new([&ws]).unwrap(), 32);
    let http_none = http(&none);
    let http_with = http(&with);
    let sock = unique_sock("paths");
    let ipc = IpcServerHandle::spawn(&sock, Arc::clone(&with), IpcConfig::default()).unwrap();
    let sock_none = unique_sock("pathsn");
    let ipc_none =
        IpcServerHandle::spawn(&sock_none, Arc::clone(&none), IpcConfig::default()).unwrap();

    // Solve a study on the rooted daemon so export has something to write.
    let (_, m) = rpc(http_with.addr(), "load_geometry", box_geometry());
    let (_, s) = rpc(
        http_with.addr(),
        "configure_study",
        cantilever_spec(m["result"]["model_id"].as_str().unwrap()),
    );
    let study_id = s["result"]["study_id"].as_str().unwrap().to_string();
    let (status, _) = rpc(http_with.addr(), "solve", json!({ "study_id": study_id }));
    assert_eq!(status, 200);
    let model_id = m["result"]["model_id"].as_str().unwrap().to_string();

    let evil_paths: Vec<String> = vec![
        base.join("outside.stl").display().to_string(), // absolute, outside the root
        "/etc/passwd".into(),                           // absolute system file
        ws.join("../outside.stl").display().to_string(), // `..` escape
        ws.join("pkg/../../outside.stl").display().to_string(), // nested `..`
        "relative/part.stl".into(),                     // relative
        "../outside.stl".into(),                        // relative `..`
    ];
    let evil_dirs: Vec<String> = vec![
        base.join("outside_pkg").display().to_string(),
        "/tmp".into(),
        "/etc".into(),
        ws.join("..").display().to_string(),
        ws.join("pkg/../../outside_pkg").display().to_string(),
        "relative_dir".into(),
    ];

    // Every path-bearing request, as (method, params).
    let mut cases: Vec<(&str, Value)> = Vec::new();
    for p in &evil_paths {
        cases.push((
            "load_geometry",
            json!({ "name": "x", "source": { "kind": "stl_file", "path": p } }),
        ));
        cases.push((
            "load_geometry",
            json!({ "name": "x", "source": { "kind": "three_mf_file", "path": p } }),
        ));
        cases.push((
            "update_geometry",
            json!({ "model_id": model_id, "source": { "kind": "stl_file", "path": p } }),
        ));
        cases.push((
            "update_geometry",
            json!({ "model_id": model_id, "source": { "kind": "three_mf_file", "path": p } }),
        ));
    }
    for d in &evil_dirs {
        cases.push((
            "load_geometry",
            json!({ "name": "x", "source": { "kind": "design_package", "dir": d } }),
        ));
        cases.push((
            "update_geometry",
            json!({ "model_id": model_id, "source": { "kind": "design_package", "dir": d } }),
        ));
        cases.push((
            "export_study_bundle",
            json!({ "study_id": study_id, "out_dir": d }),
        ));
        cases.push((
            "export_study_bundle",
            json!({ "study_id": study_id, "out_dir": d, "overwrite": true }),
        ));
    }

    let mut ipc_client = IpcClient::connect(&sock).unwrap();
    for (method, params) in &cases {
        // HTTP JSON-RPC.
        let (status, env) = rpc(http_with.addr(), method, params.clone());
        assert_eq!(status, 403, "HTTP {method} {params}: {env}");
        assert_eq!(
            env["error"]["error_code"], "path_not_allowed",
            "{method} {params}"
        );
        assert_eq!(env["error"]["code"], -32003);
        // The same request submitted as an asynchronous job is refused at submit time.
        let r = request(
            http_with.addr(),
            "POST",
            "/v1/jobs",
            Some(&json!({ "method": method, "params": params })),
        );
        assert_eq!(r.status, 403, "job submit {method} {params}");
        // IPC.
        match ipc_client.call_raw(method, params.clone()) {
            Err(IpcCallError::Rpc(e)) => {
                assert_eq!(e.error_code, "path_not_allowed", "IPC {method} {params}")
            }
            other => panic!("IPC {method} {params}: expected path_not_allowed, got {other:?}"),
        }
    }
    // Nothing was written outside the workspace.
    assert!(!base.join("outside_pkg/design.json").exists());
    assert_eq!(
        std::fs::read_dir(base.join("outside_pkg")).unwrap().count(),
        0
    );

    // Default configuration (no roots): even paths that would otherwise be fine are refused,
    // over HTTP and over IPC, with a message that does not depend on the path existing.
    let mut ipc_none_client = IpcClient::connect(&sock_none).unwrap();
    for params in [
        json!({ "name": "x", "source": { "kind": "stl_file", "path": base.join("outside.stl") } }),
        json!({ "name": "x", "source": { "kind": "stl_file", "path": "/definitely/not/here.stl" } }),
        json!({ "name": "x", "source": { "kind": "design_package", "dir": ws.join("pkg") } }),
    ] {
        let (status, env) = rpc(http_none.addr(), "load_geometry", params.clone());
        assert_eq!(status, 403, "{env}");
        assert!(
            env["error"]["message"]
                .as_str()
                .unwrap()
                .contains("no workspace root is configured")
        );
        assert!(matches!(
            ipc_none_client.call_raw("load_geometry", params),
            Err(IpcCallError::Rpc(e)) if e.error_code == "path_not_allowed"
        ));
    }
    let (status, _) = rpc(
        http_none.addr(),
        "export_study_bundle",
        json!({ "study_id": "study_x", "out_dir": ws.join("new") }),
    );
    assert_eq!(status, 403);
    // Path-free geometry still works with no roots.
    let (status, _) = rpc(http_none.addr(), "load_geometry", box_geometry());
    assert_eq!(status, 200);

    // Inside the root: export succeeds, refuses a non-empty directory, honours `overwrite`.
    let out = ws.join("export/pkg");
    let (status, env) = rpc(
        http_with.addr(),
        "export_study_bundle",
        json!({ "study_id": study_id, "out_dir": out }),
    );
    assert_eq!(status, 200, "{env}");
    assert!(out.join("design.json").exists());
    blocks_puzzle::validate_package(&out).unwrap();

    std::fs::write(out.join("notes.txt"), "keep me").unwrap();
    let before = std::fs::read_to_string(out.join("design.json")).unwrap();
    let (status, env) = rpc(
        http_with.addr(),
        "export_study_bundle",
        json!({ "study_id": study_id, "out_dir": out }),
    );
    assert_eq!(status, 422, "{env}");
    assert!(
        env["error"]["message"]
            .as_str()
            .unwrap()
            .contains("non-empty directory")
    );
    assert_eq!(
        std::fs::read_to_string(out.join("design.json")).unwrap(),
        before
    );

    let (status, env) = rpc(
        http_with.addr(),
        "export_study_bundle",
        json!({ "study_id": study_id, "out_dir": out, "overwrite": true, "design_name": "second" }),
    );
    assert_eq!(status, 200, "{env}");
    assert_eq!(
        env["result"]["package_dir"],
        json!(std::fs::canonicalize(&out).unwrap())
    );
    assert_eq!(
        std::fs::read_to_string(out.join("notes.txt")).unwrap(),
        "keep me"
    );
    assert_eq!(
        blocks_puzzle::validate_package(&out).unwrap().name,
        "second"
    );
    // No staging directories are left behind.
    let leftovers: Vec<_> = std::fs::read_dir(ws.join("export"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".blocks-"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");

    // A design package inside the root whose manifest escapes it is refused by the reader.
    let pkg = ws.join("pkg");
    std::fs::write(
        pkg.join("design.json"),
        json!({
            "format": 1, "name": "evil", "units": "m",
            "provenance": { "program": "x", "version": "0", "design_hash": "0", "timestamp_unix_s": 0 },
            "parts": [{ "name": "p", "kind": "explicit", "geometry_file": "../../outside.stl" }]
        })
        .to_string(),
    )
    .unwrap();
    let (status, env) = rpc(
        http_with.addr(),
        "load_geometry",
        json!({ "name": "x", "source": { "kind": "design_package", "dir": pkg } }),
    );
    assert_eq!(status, 422, "{env}");
    assert!(
        env["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not allowed"),
        "{env}"
    );

    drop(ipc);
    drop(ipc_none);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn sprint_verify_rejects_what_it_cannot_honour_with_422_and_names_the_offender() {
    let st = state();
    let srv = http(&st);
    let verify = |body: &Value| {
        let r = request(srv.addr(), "POST", "/v1/sprint/verify", Some(body));
        (r.status, r.json())
    };

    // Unknown fields at every level: 400 invalid_params.
    for pointer in [
        "/extra",
        "/manifest/load_case",
        "/manifest/units/temperature",
        "/manifest/materials/b1/category",
        "/manifest/boundary_conditions/0/load_case",
        "/mesh/normals",
    ] {
        let mut body = sprint_body();
        let (parent, key) = pointer.rsplit_once('/').unwrap();
        body.pointer_mut(parent)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert(key.into(), json!("x"));
        let (status, v) = verify(&body);
        assert_eq!(status, 400, "{pointer}: {v}");
        assert_eq!(v["error_code"], "invalid_params", "{pointer}");
        assert_eq!(v["code"], -32602);
        assert!(
            v["message"].as_str().unwrap().contains(key),
            "{pointer}: {v}"
        );
    }

    // Unknown / unsupported BC kinds: 422 unsupported_feature naming the BC id.
    for kind in ["pinned_support", "frictionless_support", "elastic_support"] {
        let mut body = sprint_body();
        body["manifest"]["boundary_conditions"][0]["kind"] = json!(kind);
        let (status, v) = verify(&body);
        assert_eq!(status, 422, "{kind}: {v}");
        assert_eq!(v["error_code"], "unsupported_feature");
        let msg = v["message"].as_str().unwrap();
        assert!(msg.contains("bc_fix") && msg.contains(kind), "{msg}");
    }

    // BC with no kind, and with missing values.
    let mut body = sprint_body();
    body["manifest"]["boundary_conditions"][0]
        .as_object_mut()
        .unwrap()
        .remove("kind");
    let (status, v) = verify(&body);
    assert_eq!(status, 422, "{v}");
    assert!(v["message"].as_str().unwrap().contains("bc_fix"));
    let mut body = sprint_body();
    body["manifest"]["boundary_conditions"][1]
        .as_object_mut()
        .unwrap()
        .remove("force_n");
    let (status, v) = verify(&body);
    assert_eq!(status, 422, "{v}");
    assert!(v["message"].as_str().unwrap().contains("bc_load"));

    // Missing material, and two distinct materials.
    let mut body = sprint_body();
    body["manifest"]["materials"] = json!({});
    let (status, v) = verify(&body);
    assert_eq!(status, 422, "{v}");
    assert_eq!(v["error_code"], "invalid_parameter");
    assert!(v["message"].as_str().unwrap().contains("no material"));
    let mut body = sprint_body();
    body["manifest"]["materials"]["b2"] =
        json!({ "name": "4140 Alloy Steel", "E_mpa": 205000.0, "nu": 0.29, "rho_kg_m3": 7850.0 });
    let (status, v) = verify(&body);
    assert_eq!(status, 422, "{v}");
    let msg = v["message"].as_str().unwrap();
    assert!(msg.contains("b1") && msg.contains("b2"), "{msg}");

    // Unknown and missing schema_version.
    let mut body = sprint_body();
    body["manifest"]["schema_version"] = json!("9.9");
    let (status, v) = verify(&body);
    assert_eq!(status, 422, "{v}");
    assert!(v["message"].as_str().unwrap().contains("9.9"));
    let mut body = sprint_body();
    body["manifest"]
        .as_object_mut()
        .unwrap()
        .remove("schema_version");
    assert_eq!(verify(&body).0, 400);

    // Schema 0.1 and its aliases are gone: `type`, `pressure_pa`, a missing `units` block.
    let mut body = sprint_body();
    body["manifest"]["schema_version"] = json!("0.1");
    let (status, v) = verify(&body);
    assert_eq!(status, 422, "{v}");
    assert!(v["message"].as_str().unwrap().contains("'0.2'"), "{v}");
    let mut body = sprint_body();
    let bc = body["manifest"]["boundary_conditions"][0]
        .as_object_mut()
        .unwrap();
    let kind = bc.remove("kind").unwrap();
    bc.insert("type".into(), kind);
    let (status, v) = verify(&body);
    assert_eq!(status, 400, "{v}");
    assert!(v["message"].as_str().unwrap().contains("`type`"), "{v}");
    let mut body = sprint_body();
    body["manifest"]["boundary_conditions"][1] = json!({
        "id": "bc_load", "kind": "pressure", "targets": ["b1:F02"], "pressure_pa": 1.0e5
    });
    let (status, v) = verify(&body);
    assert_eq!(status, 400, "{v}");
    assert!(
        v["message"].as_str().unwrap().contains("pressure_pa"),
        "{v}"
    );
    let mut body = sprint_body();
    body["manifest"].as_object_mut().unwrap().remove("units");
    assert_eq!(verify(&body).0, 400);

    // `units.length` must agree with `mesh.vertices_in_mm`.
    let mut body = sprint_body();
    body["mesh"]["vertices_in_mm"] = json!(false);
    let (status, v) = verify(&body);
    assert_eq!(status, 422, "{v}");
    assert!(
        v["message"].as_str().unwrap().contains("vertices_in_mm"),
        "{v}"
    );

    // An anchor for a face the mesh does not carry.
    let mut body = sprint_body();
    body["manifest"]["anchors"] =
        json!({ "b1:F99": { "centroid": [0, 0, 0], "area": 1.0, "normal": [0, 0, 1] } });
    let (status, v) = verify(&body);
    assert_eq!(status, 422, "{v}");
    assert!(v["message"].as_str().unwrap().contains("b1:F99"), "{v}");

    // A malformed client_job_id.
    for bad in [
        json!(""),
        json!("has space"),
        json!("x".repeat(65)),
        json!(7),
    ] {
        let mut body = sprint_body();
        body["client_job_id"] = bad.clone();
        let (status, v) = verify(&body);
        assert_eq!(status, 400, "{bad}: {v}");
        assert_eq!(v["error_code"], "invalid_params", "{bad}");
    }

    // A target that is not an EntityRef of the mesh.
    let mut body = sprint_body();
    body["manifest"]["boundary_conditions"][1]["targets"] = json!(["b1:F99"]);
    let (status, v) = verify(&body);
    assert_eq!(status, 422, "{v}");
    let msg = v["message"].as_str().unwrap();
    assert!(msg.contains("bc_load") && msg.contains("b1:F99"), "{msg}");

    // None of the rejected requests left a model behind or reached the solver.
    let metrics = request(srv.addr(), "GET", "/v1/metrics", None).json();
    assert_eq!(metrics["jobs"]["submitted"], 0, "{metrics}");
}

#[test]
fn ipc_refuses_to_unlink_a_live_socket_and_caps_line_length() {
    let st = state();
    let sock = unique_sock("live");
    let first = IpcServerHandle::spawn(&sock, Arc::clone(&st), IpcConfig::default()).unwrap();
    // A second server on the same path must fail and leave the first one serving.
    let err = IpcServerHandle::spawn(&sock, Arc::clone(&st), IpcConfig::default())
        .err()
        .expect("second bind must fail");
    assert!(err.to_string().contains("live socket"), "{err}");
    let mut c = IpcClient::connect(&sock).unwrap();
    assert_eq!(c.call("health", Value::Null).unwrap()["status"], "ok");
    drop(first);
    assert!(!sock.exists());

    // A stale socket file (no listener) is replaced.
    {
        let _stale = std::os::unix::net::UnixListener::bind(&sock).unwrap();
    }
    assert!(sock.exists());
    let again = IpcServerHandle::spawn(&sock, Arc::clone(&st), IpcConfig::default()).unwrap();
    drop(again);

    // A regular file at the socket path is never replaced.
    std::fs::write(&sock, "not a socket").unwrap();
    assert!(IpcServerHandle::spawn(&sock, Arc::clone(&st), IpcConfig::default()).is_err());
    assert_eq!(std::fs::read_to_string(&sock).unwrap(), "not a socket");
    std::fs::remove_file(&sock).unwrap();

    // Line cap: an over-long request line gets an error and the connection is closed.
    let srv = IpcServerHandle::spawn(
        &sock,
        Arc::clone(&st),
        IpcConfig {
            max_line_bytes: 256,
            max_connections: 2,
        },
    )
    .unwrap();
    let mut s = UnixStream::connect(&sock).unwrap();
    let big = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"health\",\"params\":{{\"pad\":\"{}\"}}}}\n",
        "x".repeat(4096)
    );
    s.write_all(big.as_bytes()).unwrap();
    let mut reader = BufReader::new(s.try_clone().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let v: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(v["error"]["code"], -32600);
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("256 byte limit")
    );
    line.clear();
    assert_eq!(
        reader.read_line(&mut line).unwrap_or(0),
        0,
        "connection must be closed"
    );

    // Malformed JSON on IPC is a parse error and the connection stays usable.
    let mut s = UnixStream::connect(&sock).unwrap();
    s.write_all(b"{nope\n{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"nope\"}\n")
        .unwrap();
    let mut reader = BufReader::new(s.try_clone().unwrap());
    let mut l1 = String::new();
    reader.read_line(&mut l1).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&l1).unwrap()["error"]["code"],
        -32700
    );
    let mut l2 = String::new();
    reader.read_line(&mut l2).unwrap();
    let v2: Value = serde_json::from_str(&l2).unwrap();
    assert_eq!(v2["error"]["code"], -32601);
    assert_eq!(v2["id"], 2);
    drop(srv);
}

/// A face-tagged Sprint mesh loaded as an ordinary geometry source (`source.kind =
/// "sprint_mesh"`) through `/v1/rpc`, then configured against its entity refs and solved.
///
/// The integer keys of `face_id_to_entity_ref` arrive as JSON strings and must parse even
/// though the payload sits inside the internally tagged `GeometrySourceSpec`.
#[test]
fn a_face_tagged_sprint_mesh_loads_through_rpc_and_solves() {
    let st = state();
    let srv = http(&st);
    let mesh = sprint_body()["mesh"].clone();
    assert!(mesh["face_id_to_entity_ref"]["1"].is_string());

    let (status, loaded) = rpc(
        srv.addr(),
        "load_geometry",
        json!({ "name": "sprint_part", "source": { "kind": "sprint_mesh", "payload": mesh } }),
    );
    assert_eq!(status, 200, "load_geometry failed: {loaded}");
    let model = &loaded["result"];
    let regions: Vec<&str> = model["regions"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|r| r["entity_ref"].as_str())
        .collect();
    for face in ["b1:F01", "b1:F02"] {
        assert!(regions.contains(&face), "{face} missing from {regions:?}");
    }

    let mut spec = cantilever_spec(model["model_id"].as_str().unwrap());
    spec["spec"]["features"] = json!([
        { "id": "fix", "type": "fixed", "targets": ["b1:F01"], "values": {} },
        { "id": "load", "type": "force", "targets": ["b1:F02"], "values": { "y": -500.0 } }
    ]);
    let (status, study) = rpc(srv.addr(), "configure_study", spec);
    assert_eq!(status, 200, "configure_study failed: {study}");
    let (status, solved) = rpc(
        srv.addr(),
        "solve",
        json!({ "study_id": study["result"]["study_id"] }),
    );
    assert_eq!(status, 200, "solve failed: {solved}");
    let est = &solved["result"]["estimates"];
    assert!(est["peak_von_mises_pa"].as_f64().unwrap() > 0.0);
    assert!(est["max_displacement_m"].as_f64().unwrap() > 0.0);
}
