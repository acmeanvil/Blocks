//! S-3 / S-4 / S-12: the job model. One worker, bounded queue, per-job cancellation, panic
//! containment, and health / cancel that never wait for a solve.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use blocks_engine::Session;
use blocksd::jobs::JobFn;
use blocksd::{DaemonState, StateConfig, WorkspaceRoots};
use common::*;
use serde_json::{Value, json};

/// A job that occupies the solver worker until its own cancel token is set.
fn blocker(started: Arc<AtomicBool>) -> JobFn {
    Box::new(move |_sess: &mut Session, cancel: &AtomicBool| {
        started.store(true, Ordering::SeqCst);
        while !cancel.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(5));
        }
        Err(blocksd::RpcFailure::solver_failure("solve cancelled"))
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
fn async_job_api_submit_status_result_over_http() {
    let st = state();
    let srv = http(&st);
    let a = srv.addr();

    // Build a study synchronously, then solve it as an asynchronous job.
    let (_, m) = rpc(a, "load_geometry", box_geometry());
    let (_, s) = rpc(
        a,
        "configure_study",
        cantilever_spec(m["result"]["model_id"].as_str().unwrap()),
    );
    let study_id = s["result"]["study_id"].as_str().unwrap().to_string();

    let r = request(
        a,
        "POST",
        "/v1/jobs",
        Some(&json!({ "method": "solve", "params": { "study_id": study_id } })),
    );
    assert_eq!(r.status, 202, "{}", String::from_utf8_lossy(&r.body));
    let job_id = r.json()["job_id"].as_str().unwrap().to_string();

    // Long-poll the result.
    let mut last = Value::Null;
    wait_until("job to finish", || {
        let r = request(
            a,
            "GET",
            &format!("/v1/jobs/{job_id}/result?wait_ms=2000"),
            None,
        );
        last = r.json();
        match r.status {
            202 => {
                assert!(matches!(last["state"].as_str(), Some("queued" | "running")));
                false
            }
            200 => true,
            other => panic!("unexpected status {other}: {last}"),
        }
    });
    assert_eq!(last["state"], "succeeded");
    assert_eq!(last["method"], "solve");
    let disp = last["result"]["estimates"]["max_displacement_m"]
        .as_f64()
        .unwrap();
    assert!(disp > 1.0e-3 && disp < 2.0e-3, "disp={disp}");
    assert!(last["run_ms"].is_u64());

    // Status, list, and the JSON-RPC spellings agree.
    let status = request(a, "GET", &format!("/v1/jobs/{job_id}"), None);
    assert_eq!(status.status, 200);
    assert_eq!(status.json()["state"], "succeeded");
    assert!(
        status.json().get("result").is_none(),
        "status must not carry the result"
    );
    let list = request(a, "GET", "/v1/jobs", None).json();
    assert!(
        list["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|j| j["job_id"] == job_id.as_str())
    );
    let (code, env) = rpc(a, "job_result", json!({ "job_id": job_id }));
    assert_eq!(code, 200);
    assert_eq!(env["result"]["state"], "succeeded");
    let (code, env) = rpc(a, "job_status", json!({ "job_id": job_id }));
    assert_eq!(
        (code, env["result"]["state"].as_str()),
        (200, Some("succeeded"))
    );

    // A job that fails reports its error and the matching HTTP status on the result route.
    let r = request(
        a,
        "POST",
        "/v1/jobs",
        Some(&json!({ "method": "solve", "params": { "study_id": "study_404" } })),
    );
    assert_eq!(r.status, 202);
    let failed_id = r.json()["job_id"].as_str().unwrap().to_string();
    let r = request(
        a,
        "GET",
        &format!("/v1/jobs/{failed_id}/result?wait_ms=10000"),
        None,
    );
    assert_eq!(r.status, 404, "{}", String::from_utf8_lossy(&r.body));
    assert_eq!(r.json()["state"], "failed");
    assert_eq!(r.json()["error"]["error_code"], "not_found");

    // Bad submissions are refused before queueing.
    assert_eq!(
        request(
            a,
            "POST",
            "/v1/jobs",
            Some(&json!({ "method": "nope", "params": {} }))
        )
        .status,
        404
    );
    assert_eq!(
        request(
            a,
            "POST",
            "/v1/jobs",
            Some(&json!({ "method": "solve", "params": { "bogus": 1 } }))
        )
        .status,
        400
    );
    assert_eq!(
        request(a, "POST", "/v1/jobs", Some(&json!({ "params": {} }))).status,
        400
    );
    assert_eq!(request(a, "GET", "/v1/jobs/job_424242", None).status, 404);
    assert_eq!(
        request(a, "GET", "/v1/jobs/job_424242/result", None).status,
        404
    );
    assert_eq!(
        request(a, "POST", "/v1/jobs/job_424242/cancel", Some(&json!({}))).status,
        404
    );
    assert_eq!(
        request(
            a,
            "GET",
            &format!("/v1/jobs/{job_id}/result?wait_ms=abc"),
            None
        )
        .status,
        400
    );
}

#[test]
fn health_metrics_and_cancel_answer_while_the_solver_is_busy() {
    let st = state();
    let srv = http(&st);
    let a = srv.addr();
    let started = Arc::new(AtomicBool::new(false));
    let job_id = st
        .jobs()
        .submit("test_blocker", blocker(Arc::clone(&started)))
        .unwrap();
    wait_until("blocker to start", || started.load(Ordering::SeqCst));

    // Health, metrics, liveness and job status all answer promptly while the worker is busy.
    let t0 = Instant::now();
    let h = request(a, "GET", "/v1/health", None);
    assert_eq!(h.status, 200);
    assert_eq!(h.json()["jobs"]["running"], 1);
    assert_eq!(request(a, "GET", "/v1/metrics", None).status, 200);
    assert_eq!(request_with(a, "GET", "/v1/live", None, &[]).status, 200);
    assert_eq!(
        request(a, "GET", &format!("/v1/jobs/{job_id}"), None).json()["state"],
        "running"
    );
    let (code, env) = rpc(a, "health", json!({}));
    assert_eq!((code, env["result"]["status"].as_str()), (200, Some("ok")));
    assert!(
        t0.elapsed() < Duration::from_secs(3),
        "health blocked behind the solve: {:?}",
        t0.elapsed()
    );

    // A busy daemon is not idle, however long ago the last request was.
    assert_eq!(st.idle_seconds(), 0);

    // Cancel returns immediately and the job ends as cancelled (409 on the result route).
    let t0 = Instant::now();
    let c = request(
        a,
        "POST",
        &format!("/v1/jobs/{job_id}/cancel"),
        Some(&json!({})),
    );
    assert_eq!(c.status, 200);
    assert_eq!(c.json()["cancel_requested"], true);
    assert!(t0.elapsed() < Duration::from_secs(3));
    let r = request(
        a,
        "GET",
        &format!("/v1/jobs/{job_id}/result?wait_ms=10000"),
        None,
    );
    assert_eq!(r.status, 409, "{}", String::from_utf8_lossy(&r.body));
    assert_eq!(r.json()["state"], "cancelled");
    assert_eq!(r.json()["error"]["error_code"], "cancelled");
    wait_until("worker to go idle", || !st.jobs().has_active_jobs());
    let m = request(a, "GET", "/v1/metrics", None).json();
    assert_eq!(m["jobs"]["cancelled"], 1);
}

#[test]
fn cancellation_is_per_job_and_a_later_job_cannot_clear_it() {
    let st = state();
    let started_a = Arc::new(AtomicBool::new(false));
    let started_b = Arc::new(AtomicBool::new(false));
    let a = st
        .jobs()
        .submit("blocker_a", blocker(Arc::clone(&started_a)))
        .unwrap();
    let b = st
        .jobs()
        .submit("blocker_b", blocker(Arc::clone(&started_b)))
        .unwrap();
    // A third job queued behind them; under the old global flag, queueing a new solve cleared
    // a pending cancel.
    let ran_c = Arc::new(AtomicBool::new(false));
    let ran_c2 = Arc::clone(&ran_c);
    let c = st
        .jobs()
        .submit(
            "quick_c",
            Box::new(move |_: &mut Session, _: &AtomicBool| {
                ran_c2.store(true, Ordering::SeqCst);
                Ok(json!({ "ok": true }))
            }),
        )
        .unwrap();
    wait_until("A to start", || started_a.load(Ordering::SeqCst));

    // Cancel the *queued* job B while A is running: A must keep running.
    st.jobs().cancel(&b).unwrap();
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!(
        st.jobs().status(&a).unwrap().state,
        blocksd::jobs::JobState::Running
    );
    assert!(!st.jobs().status(&a).unwrap().cancel_requested);
    assert!(st.jobs().status(&b).unwrap().cancel_requested);

    // Now cancel A. B must end cancelled without ever starting; C must run normally.
    st.jobs().cancel(&a).unwrap();
    let (sa, _) = st.jobs().result(&a, Duration::from_secs(10)).unwrap();
    let (sb, _) = st.jobs().result(&b, Duration::from_secs(10)).unwrap();
    let (sc, rc) = st.jobs().result(&c, Duration::from_secs(10)).unwrap();
    assert_eq!(sa.state, blocksd::jobs::JobState::Cancelled);
    assert_eq!(sb.state, blocksd::jobs::JobState::Cancelled);
    assert!(
        !started_b.load(Ordering::SeqCst),
        "a job cancelled while queued must never run"
    );
    assert_eq!(sc.state, blocksd::jobs::JobState::Succeeded);
    assert!(!sc.cancel_requested);
    assert_eq!(rc.unwrap()["ok"], true);
    assert!(ran_c.load(Ordering::SeqCst));

    // `cancel` with no job_id is an explicit cancel-all and reports what it touched.
    let started_d = Arc::new(AtomicBool::new(false));
    let d = st
        .jobs()
        .submit("blocker_d", blocker(Arc::clone(&started_d)))
        .unwrap();
    wait_until("D to start", || started_d.load(Ordering::SeqCst));
    let out = st.call("cancel", Value::Null).unwrap();
    assert_eq!(out["cancelled_job_ids"], json!([d]));
    let (sd, _) = st.jobs().result(&d, Duration::from_secs(10)).unwrap();
    assert_eq!(sd.state, blocksd::jobs::JobState::Cancelled);
}

#[test]
fn a_real_solve_is_cancellable_through_its_own_token_before_it_starts() {
    // Pins the engine side of the contract: a solve whose token is already set returns
    // promptly as cancelled.
    let st = state();
    let srv = http(&st);
    let a = srv.addr();
    let (_, m) = rpc(a, "load_geometry", box_geometry());
    let (_, s) = rpc(
        a,
        "configure_study",
        cantilever_spec(m["result"]["model_id"].as_str().unwrap()),
    );
    let study_id = s["result"]["study_id"].as_str().unwrap().to_string();

    let started = Arc::new(AtomicBool::new(false));
    let hold = st
        .jobs()
        .submit("hold", blocker(Arc::clone(&started)))
        .unwrap();
    wait_until("hold to start", || started.load(Ordering::SeqCst));
    let r = request(
        a,
        "POST",
        "/v1/jobs",
        Some(&json!({ "method": "solve", "params": { "study_id": study_id } })),
    );
    let solve_id = r.json()["job_id"].as_str().unwrap().to_string();
    assert_eq!(
        request(a, "DELETE", &format!("/v1/jobs/{solve_id}"), None).status,
        200
    );
    st.jobs().cancel(&hold).unwrap();
    let r = request(
        a,
        "GET",
        &format!("/v1/jobs/{solve_id}/result?wait_ms=10000"),
        None,
    );
    assert_eq!(r.status, 409);
    assert_eq!(r.json()["state"], "cancelled");
    // The study is intact and solves normally afterwards.
    let (code, env) = rpc(a, "solve", json!({ "study_id": study_id }));
    assert_eq!(code, 200, "{env}");
}

#[test]
fn a_panicking_job_fails_alone_and_the_daemon_keeps_serving() {
    let st = state();
    let srv = http(&st);
    let a = srv.addr();
    let gen_before = request(a, "GET", "/v1/health", None).json()["session_generation"]
        .as_u64()
        .unwrap();

    // A model loaded before the panic.
    let (_, m) = rpc(a, "load_geometry", box_geometry());
    let old_model = m["result"]["model_id"].as_str().unwrap().to_string();

    // Synchronous path: the caller gets a structured 500, not a hung or dropped connection.
    let err = st
        .jobs()
        .run_sync(
            "test_panic",
            Box::new(|_: &mut Session, _: &AtomicBool| panic!("boom in solver")),
        )
        .unwrap_err();
    assert_eq!(err.error_code, "internal_panic");
    assert_eq!(err.http_status, 500);
    assert!(err.message.contains("boom in solver"), "{}", err.message);

    // Asynchronous path.
    let id = st
        .jobs()
        .submit(
            "test_panic_async",
            Box::new(|_: &mut Session, _: &AtomicBool| panic!("second boom")),
        )
        .unwrap();
    let r = request(
        a,
        "GET",
        &format!("/v1/jobs/{id}/result?wait_ms=10000"),
        None,
    );
    assert_eq!(r.status, 500);
    assert_eq!(r.json()["error"]["error_code"], "internal_panic");

    // The daemon is healthy, says the session was rebuilt, and counts the panics.
    let h = request(a, "GET", "/v1/health", None);
    assert_eq!(h.status, 200);
    assert_eq!(h.json()["status"], "ok");
    assert_eq!(
        h.json()["session_generation"].as_u64().unwrap(),
        gen_before + 2
    );
    let metrics = request(a, "GET", "/v1/metrics", None).json();
    assert_eq!(metrics["jobs"]["panicked"], 2);
    assert_eq!(metrics["worker_alive"], true);

    // Ids from the old session are gone (404), and a full new solve works end to end.
    let (code, env) = rpc(a, "configure_study", cantilever_spec(&old_model));
    assert_eq!(code, 404, "{env}");
    let r = request(a, "POST", "/v1/sprint/verify", Some(&sprint_body()));
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    assert!(r.json()["max_disp_mm"].as_f64().unwrap() > 2.5);
}

#[test]
fn a_failed_session_rebuild_turns_health_into_503() {
    blocksd::log::set_enabled(false);
    // The factory works once (start-up) and panics on the rebuild.
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls2 = Arc::clone(&calls);
    let st = DaemonState::new(
        move || {
            if calls2.fetch_add(1, Ordering::SeqCst) > 0 {
                panic!("cannot rebuild");
            }
            Session::new_cpu_only(64 * 1024 * 1024)
        },
        StateConfig::default(),
    )
    .unwrap();
    let srv = http(&st);
    let a = srv.addr();
    assert_eq!(request(a, "GET", "/v1/health", None).status, 200);

    let err = st
        .jobs()
        .run_sync(
            "test_panic",
            Box::new(|_: &mut Session, _: &AtomicBool| panic!("boom")),
        )
        .unwrap_err();
    assert_eq!(err.error_code, "internal_panic");
    wait_until("worker to stop", || !st.jobs().worker_alive());

    // Health is a 5xx with a structured body, never 200-with-null; liveness still answers.
    let h = request(a, "GET", "/v1/health", None);
    assert_eq!(h.status, 503);
    assert_eq!(h.json()["error_code"], "unavailable");
    let (code, env) = rpc(a, "health", json!({}));
    assert_eq!((code, env["error"]["code"].as_i64()), (503, Some(-32012)));
    assert_eq!(request_with(a, "GET", "/v1/live", None, &[]).status, 200);
    // New work is refused with 503 rather than queued forever.
    let r = request(a, "POST", "/v1/sprint/verify", Some(&sprint_body()));
    assert_eq!(r.status, 503);
}

#[test]
fn the_queue_is_bounded_and_overflow_is_a_fast_503() {
    let st = state_with(WorkspaceRoots::none(), 2);
    let srv = http(&st);
    let a = srv.addr();
    let started = Arc::new(AtomicBool::new(false));
    let running = st
        .jobs()
        .submit("hold", blocker(Arc::clone(&started)))
        .unwrap();
    wait_until("hold to start", || started.load(Ordering::SeqCst));

    // Two jobs fit in the queue behind the running one.
    let mut queued = Vec::new();
    for _ in 0..2 {
        let r = request(
            a,
            "POST",
            "/v1/jobs",
            Some(&json!({ "method": "load_geometry", "params": box_geometry() })),
        );
        assert_eq!(r.status, 202, "{}", String::from_utf8_lossy(&r.body));
        queued.push(r.json()["job_id"].as_str().unwrap().to_string());
    }
    // The next submit, asynchronous or synchronous, fails fast with 503 busy.
    let t0 = Instant::now();
    let r = request(
        a,
        "POST",
        "/v1/jobs",
        Some(&json!({ "method": "load_geometry", "params": box_geometry() })),
    );
    assert_eq!(r.status, 503);
    assert_eq!(r.json()["error_code"], "busy");
    let (code, env) = rpc(a, "load_geometry", box_geometry());
    assert_eq!((code, env["error"]["code"].as_i64()), (503, Some(-32005)));
    assert!(t0.elapsed() < Duration::from_secs(3));
    assert_eq!(
        request(a, "GET", "/v1/health", None).json()["jobs"]["queued"],
        2
    );

    // Draining the queue restores service, and the queued jobs complete.
    st.jobs().cancel(&running).unwrap();
    for id in &queued {
        let r = request(
            a,
            "GET",
            &format!("/v1/jobs/{id}/result?wait_ms=10000"),
            None,
        );
        assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    }
    let (code, _) = rpc(a, "load_geometry", box_geometry());
    assert_eq!(code, 200);
    let m = request(a, "GET", "/v1/metrics", None).json();
    assert_eq!(m["jobs"]["rejected_busy"], 2);
}
