//! API version 3: capabilities, `client_job_id`, dropping studies and models, typed engine
//! errors, face anchors and 32-bit pick ids.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use blocks_engine::Session;
use blocksd::jobs::JobFn;
use common::*;
use serde_json::{Value, json};

fn blocker(started: Arc<AtomicBool>) -> JobFn {
    Box::new(move |_sess: &mut Session, cancel: &AtomicBool| {
        started.store(true, Ordering::SeqCst);
        while !cancel.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(5));
        }
        Err(blocksd::RpcFailure::cancelled("blocker cancelled"))
    })
}

fn wait_until(what: &str, mut f: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !f() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn capabilities_route_health_hash_and_rpc_agree() {
    let st = state();
    let srv = http(&st);
    let a = srv.addr();

    let r = request(a, "GET", "/v1/capabilities", None);
    assert_eq!(r.status, 200);
    let caps = r.json();
    assert_eq!(caps["schema_version"], "1");
    assert_eq!(caps["api_version"], 3);
    let sm = &caps["sprint_manifest"];
    assert_eq!(sm["schema_version"], "0.2");
    assert_eq!(
        sm["units"],
        json!({ "length": "mm", "force": "N", "stress": "MPa" })
    );
    let kinds: Vec<&str> = sm["bc_kinds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k.as_str().unwrap())
        .collect();
    for k in [
        "fixed_support",
        "force_load",
        "bearing_load",
        "pressure",
        "displacement",
    ] {
        assert!(kinds.contains(&k), "{k} missing from {kinds:?}");
    }
    assert!(!kinds.contains(&"pinned_support"));
    // The engine half is present (its exact shape belongs to blocks-core).
    assert!(caps.as_object().unwrap().len() > 3, "{caps}");

    // Same document over RPC, and the health hash identifies it.
    let (status, env) = rpc(a, "capabilities", Value::Null);
    assert_eq!(status, 200);
    assert_eq!(env["result"], caps);
    let health = request(a, "GET", "/v1/health", None).json();
    assert_eq!(health["api_version"], 3);
    assert_eq!(health["capabilities_hash"], blocksd::capabilities_hash());
    assert_eq!(health["sprint_manifest_schema_version"], "0.2");

    // Wrong method and stray params are refused.
    assert_eq!(
        request(a, "POST", "/v1/capabilities", Some(&json!({}))).status,
        405
    );
    let (status, env) = rpc(a, "capabilities", json!({ "x": 1 }));
    assert_eq!(status, 400, "{env}");
}

#[test]
fn a_synchronous_verify_is_cancellable_by_its_client_job_id() {
    let st = state();
    let srv = http(&st);
    let a = srv.addr();

    // Occupy the worker so the verify stays queued and observable.
    let started = Arc::new(AtomicBool::new(false));
    let hold = st
        .jobs()
        .submit("hold", blocker(Arc::clone(&started)))
        .unwrap();
    wait_until("hold to start", || started.load(Ordering::SeqCst));

    let mut body = sprint_body();
    body["client_job_id"] = json!("sprint-abc_1");
    let body2 = body.clone();
    let call = std::thread::spawn(move || request(a, "POST", "/v1/sprint/verify", Some(&body2)));
    wait_until("the verify to be registered under the client id", || {
        request(a, "GET", "/v1/jobs/sprint-abc_1", None).status == 200
    });
    let status = request(a, "GET", "/v1/jobs/sprint-abc_1", None).json();
    assert_eq!(status["job_id"], "sprint-abc_1");
    assert_eq!(status["method"], "sprint_verify");
    assert_eq!(status["state"], "queued");

    // A second request with the same live id is a 409, and does not disturb the first.
    let dup = request(a, "POST", "/v1/sprint/verify", Some(&body));
    assert_eq!(dup.status, 409, "{}", String::from_utf8_lossy(&dup.body));
    assert_eq!(dup.json()["error_code"], "job_id_conflict");
    assert_eq!(dup.json()["code"], -32013);
    assert_eq!(
        request(a, "GET", "/v1/jobs/sprint-abc_1", None).json()["state"],
        "queued"
    );

    // Cancel by the client id while the synchronous call is still open.
    let c = request(a, "POST", "/v1/jobs/sprint-abc_1/cancel", None);
    assert_eq!(c.status, 200);
    assert_eq!(c.json()["cancel_requested"], true);
    // (That POST carried no body and no Content-Type; a JSON body is accepted as well.)
    let c2 = request(a, "POST", "/v1/jobs/sprint-abc_1/cancel", Some(&json!({})));
    assert_eq!(c2.status, 200);
    st.jobs().cancel(&hold).unwrap();

    let reply = call.join().unwrap();
    assert_eq!(
        reply.status,
        409,
        "{}",
        String::from_utf8_lossy(&reply.body)
    );
    assert_eq!(reply.json()["error_code"], "cancelled");

    // The id is free again once the call has returned, and is echoed on success.
    wait_until("the id to be released", || {
        request(a, "GET", "/v1/jobs/sprint-abc_1", None).status == 404
    });
    let ok = request(a, "POST", "/v1/sprint/verify", Some(&body));
    assert_eq!(ok.status, 200, "{}", String::from_utf8_lossy(&ok.body));
    assert_eq!(ok.json()["client_job_id"], "sprint-abc_1");
    assert_eq!(request(a, "GET", "/v1/jobs/sprint-abc_1", None).status, 404);
}

#[test]
fn a_client_id_that_looks_like_a_daemon_id_never_collides() {
    let st = state();
    // Take "job_2" as a client id while the worker is held, then submit daemon jobs: the
    // generator must skip the taken id.
    let started = Arc::new(AtomicBool::new(false));
    let hold = st
        .jobs()
        .submit("hold", blocker(Arc::clone(&started)))
        .unwrap();
    assert_eq!(hold, "job_1");
    wait_until("hold to start", || started.load(Ordering::SeqCst));
    let st2 = Arc::clone(&st);
    let sync = std::thread::spawn(move || {
        st2.jobs().run_sync_as(
            "quick",
            Box::new(|_: &mut Session, _: &AtomicBool| Ok(json!({ "ok": true }))),
            Some("job_2"),
        )
    });
    wait_until("job_2 to be registered", || {
        st.jobs().status("job_2").is_some()
    });
    let next = st
        .jobs()
        .submit(
            "quick",
            Box::new(|_: &mut Session, _: &AtomicBool| Ok(json!({ "n": 3 }))),
        )
        .unwrap();
    assert_ne!(next, "job_2");
    // A taken id is refused for a second synchronous caller too.
    let err = st
        .jobs()
        .run_sync_as(
            "quick",
            Box::new(|_: &mut Session, _: &AtomicBool| Ok(Value::Null)),
            Some("job_2"),
        )
        .unwrap_err();
    assert_eq!(
        (err.error_code.as_str(), err.http_status),
        ("job_id_conflict", 409)
    );
    st.jobs().cancel(&hold).unwrap();
    assert_eq!(sync.join().unwrap().unwrap()["ok"], true);
    let (_, r) = st.jobs().result(&next, Duration::from_secs(10)).unwrap();
    assert_eq!(r.unwrap()["n"], 3);
}

#[test]
fn studies_and_models_can_be_dropped_and_errors_are_typed() {
    let st = state();
    let srv = http(&st);
    let a = srv.addr();
    let (_, m) = rpc(a, "load_geometry", box_geometry());
    let model_id = m["result"]["model_id"].as_str().unwrap().to_string();
    let (_, s) = rpc(a, "configure_study", cantilever_spec(&model_id));
    let study_id = s["result"]["study_id"].as_str().unwrap().to_string();

    // Configured but not solved: 409 not_solved (a variant, not a message match).
    let (status, env) = rpc(a, "probe", json!({ "study_id": study_id }));
    assert_eq!(status, 409, "{env}");
    assert_eq!(env["error"]["error_code"], "not_solved");
    assert_eq!(env["error"]["code"], -32010);
    let f = request(
        a,
        "GET",
        &format!("/v1/fields/{study_id}/von_mises_pa"),
        None,
    );
    assert_eq!(f.status, 409);
    // Unknown ids: 404 not_found.
    for (method, params) in [
        ("solve", json!({ "study_id": "study_nope" })),
        ("probe", json!({ "study_id": "study_nope" })),
        ("configure_study", cantilever_spec("model_nope")),
        ("drop_study", json!({ "study_id": "study_nope" })),
        ("drop_model", json!({ "model_id": "model_nope" })),
    ] {
        let (status, env) = rpc(a, method, params);
        assert_eq!(status, 404, "{method}: {env}");
        assert_eq!(env["error"]["error_code"], "not_found", "{method}");
        assert_eq!(env["error"]["code"], -32002, "{method}");
    }

    let (status, _) = rpc(a, "solve", json!({ "study_id": study_id }));
    assert_eq!(status, 200);
    // A second study on the same model, to see drop_model take it along.
    let (_, s2) = rpc(a, "configure_study", cantilever_spec(&model_id));
    let study2 = s2["result"]["study_id"].as_str().unwrap().to_string();

    // DELETE a study: gone for every later call.
    let wrong = request(a, "GET", &format!("/v1/studies/{study_id}"), None);
    assert_eq!(wrong.status, 405);
    let d = request(a, "DELETE", &format!("/v1/studies/{study_id}"), None);
    assert_eq!(d.status, 200, "{}", String::from_utf8_lossy(&d.body));
    assert_eq!(d.json(), json!({ "dropped": true, "study_id": study_id }));
    let again = request(a, "DELETE", &format!("/v1/studies/{study_id}"), None);
    assert_eq!(again.status, 404);
    assert_eq!(again.json()["error_code"], "not_found");
    let f = request(
        a,
        "GET",
        &format!("/v1/fields/{study_id}/von_mises_pa"),
        None,
    );
    assert_eq!(f.status, 404);

    // DELETE the model: its remaining study goes with it.
    let d = request(a, "DELETE", &format!("/v1/models/{model_id}"), None);
    assert_eq!(d.status, 200);
    assert_eq!(d.json()["dropped_study_ids"], json!([study2]));
    let (status, _) = rpc(a, "solve", json!({ "study_id": study2 }));
    assert_eq!(status, 404);
    assert_eq!(
        request(a, "DELETE", &format!("/v1/models/{model_id}"), None).status,
        404
    );
    assert_eq!(request(a, "DELETE", "/v1/models/a/b", None).status, 404);

    // The renamed export method has no alias.
    let (status, env) = rpc(
        a,
        "export_puzzle",
        json!({ "study_id": "s", "out_dir": "/tmp/x" }),
    );
    assert_eq!(status, 404, "{env}");
    assert_eq!(env["error"]["error_code"], "method_not_found");
}

#[test]
fn anchors_come_back_with_hotspots_and_wide_pick_ids_work() {
    let st = state();
    let srv = http(&st);
    let mut body = sprint_body();
    // Pick ids beyond 16 bits.
    let wide = |n: u64| 100_000 + n;
    let ids: Vec<u64> = body["mesh"]["face_pick_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| wide(v.as_u64().unwrap()))
        .collect();
    body["mesh"]["face_pick_ids"] = json!(ids);
    let map: serde_json::Map<String, Value> = (1..=6u64)
        .map(|n| (wide(n).to_string(), json!(format!("b1:F0{n}"))))
        .collect();
    body["mesh"]["face_id_to_entity_ref"] = Value::Object(map);
    let anchors: serde_json::Map<String, Value> = (1..=6u64)
        .map(|n| {
            (
                format!("b1:F0{n}"),
                json!({ "centroid": [n as f64, 0.5, 0.25], "area": 10.0 * n as f64, "normal": [0.0, 0.0, 1.0] }),
            )
        })
        .collect();
    body["manifest"]["anchors"] = Value::Object(anchors.clone());

    let r = request(srv.addr(), "POST", "/v1/sprint/verify", Some(&body));
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    let v = r.json();
    assert!(v["max_disp_mm"].as_f64().unwrap() > 2.5, "{v}");
    let hotspots = v["hotspots"].as_array().unwrap();
    assert!(!hotspots.is_empty());
    let mut with_ref = 0;
    for h in hotspots {
        match h["entity_ref"].as_str() {
            Some(e) => {
                with_ref += 1;
                assert_eq!(h["anchor"], anchors[e], "{h}");
            }
            None => assert!(h["anchor"].is_null(), "{h}"),
        }
    }
    assert!(
        with_ref > 0,
        "expected at least one hotspot on a tagged face: {v}"
    );
}
