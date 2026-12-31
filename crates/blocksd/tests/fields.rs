//! Phase 3 contract: `result_fields` in the capability document, the per-study field listing,
//! the binary field encoding, probe rows with units, job progress and the results export.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use blocks_engine::Session;
use blocks_puzzle::schema::check_instance;
use blocksd::fields::{ExportedResults, FIELD_ENCODING, read_results_vti};
use blocksd::jobs::{JobFn, JobProgress, progress_reporter};
use blocksd::schema::published_schemas;
use blocksd::{DaemonState, WorkspaceRoots};
use common::*;
use serde_json::{Value, json};

fn conforms(file: &str, value: &Value) {
    let s = published_schemas()
        .into_iter()
        .find(|(f, _)| *f == file)
        .map(|(_, s)| s)
        .unwrap_or_else(|| panic!("no published schema named {file}"));
    check_instance(&s, &s, value, "").unwrap_or_else(|e| panic!("{file}: {e}\n{value}"));
}

/// Load the box, configure the cantilever and solve it; returns the study id.
fn solved_cantilever(st: &Arc<DaemonState>) -> String {
    let model = st.call("load_geometry", box_geometry()).unwrap();
    let study = st
        .call(
            "configure_study",
            cantilever_spec(model["model_id"].as_str().unwrap()),
        )
        .unwrap();
    let id = study["study_id"].as_str().unwrap().to_string();
    st.call("solve", json!({ "study_id": id })).unwrap();
    id
}

fn header<'a>(reply: &'a HttpReply, name: &str) -> &'a str {
    reply
        .headers
        .lines()
        .find_map(|l| {
            l.split_once(": ")
                .filter(|(k, _)| k.eq_ignore_ascii_case(name))
        })
        .map(|(_, v)| v.trim())
        .unwrap_or_else(|| panic!("no {name} header in:\n{}", reply.headers))
}

#[test]
fn capabilities_list_result_fields_for_every_physics() {
    let st = state();
    let caps = st.call("capabilities", Value::Null).unwrap();
    let physics = caps["physics"].as_array().unwrap();
    assert_eq!(physics.len(), 4);
    for entry in physics {
        let fields = &entry["result_fields"];
        conforms("result-fields.schema.json", fields);
        let fields = fields.as_array().unwrap();
        assert!(!fields.is_empty(), "{}", entry["physics"]);
        for f in fields {
            assert!(matches!(f["kind"].as_str(), Some("scalar" | "vector")));
            assert!(!f["unit"].as_str().unwrap().is_empty());
            assert!(!f["label"].as_str().unwrap().is_empty());
        }
    }
    let names = |tag: &str| -> Vec<String> {
        physics.iter().find(|e| e["physics"] == tag).unwrap()["result_fields"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["name"].as_str().unwrap().to_string())
            .collect()
    };
    // The names the engine already served are kept (no contract-name duplicates).
    assert!(names("solid_mechanics").contains(&"von_mises_pa".to_string()));
    assert!(names("heat_transfer").contains(&"temperature_k".to_string()));
    assert!(names("fluid_flow").contains(&"pressure_pa".to_string()));
    assert!(!names("solid_mechanics").contains(&"von_mises".to_string()));
}

#[test]
fn every_listed_field_of_a_study_is_served_by_name_with_its_encoding() {
    let st = state();
    let srv = http(&st);
    let study = solved_cantilever(&st);

    let listing = request(srv.addr(), "GET", &format!("/v1/fields/{study}"), None);
    assert_eq!(
        listing.status,
        200,
        "{}",
        String::from_utf8_lossy(&listing.body)
    );
    let listing = listing.json();
    conforms("study-fields.schema.json", &listing);
    assert_eq!(listing["physics"], "solid_mechanics");
    assert_eq!(listing["encoding"], FIELD_ENCODING);
    let dims: Vec<usize> = listing["grid"]["dims"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_u64().unwrap() as usize)
        .collect();
    let cells: usize = dims.iter().product();
    let fields = listing["fields"].as_array().unwrap();
    assert!(fields.iter().any(|f| f["name"] == "von_mises_pa"));
    // Vector fields are listed and served too: three interleaved components per voxel.
    let disp = fields
        .iter()
        .find(|f| f["name"] == "displacement")
        .expect("displacement is listed");
    assert_eq!(disp["kind"], "vector");
    assert_eq!(disp["components"], 3);
    assert_eq!(disp["unit"], "m");
    // The steel has a yield strength, so the safety factor exists for this study.
    assert!(fields.iter().any(|f| f["name"] == "safety_factor"));
    assert!(
        fields
            .iter()
            .all(|f| f["min"].is_number() && f["max"].is_number())
    );

    for f in fields {
        let name = f["name"].as_str().unwrap();
        let components = f["components"].as_u64().unwrap() as usize;
        let r = request(
            srv.addr(),
            "GET",
            &format!("/v1/fields/{study}/{name}"),
            None,
        );
        assert_eq!(r.status, 200, "{name}");
        assert_eq!(header(&r, "X-Blocks-Field"), name);
        assert_eq!(header(&r, "X-Blocks-Unit"), f["unit"].as_str().unwrap());
        assert_eq!(header(&r, "X-Blocks-Kind"), f["kind"].as_str().unwrap());
        assert_eq!(header(&r, "X-Blocks-Components"), components.to_string());
        assert_eq!(header(&r, "X-Blocks-Encoding"), FIELD_ENCODING);
        assert_eq!(
            header(&r, "X-Blocks-Dims"),
            format!("{},{},{}", dims[0], dims[1], dims[2])
        );
        // 4 bytes per value, `components` values per voxel.
        assert_eq!(r.body.len(), cells * components * 4, "{name}");
        let values: Vec<f32> = r
            .body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert!(values.iter().all(|v| v.is_finite()), "{name}");
        assert!(values.iter().any(|v| *v != 0.0), "{name} is all zero");
    }

    // A field the study does not have is refused by name, not served as zeros.
    let r = request(
        srv.addr(),
        "GET",
        &format!("/v1/fields/{study}/temperature_k"),
        None,
    );
    assert_eq!(r.status, 422);
    assert_eq!(r.json()["error_code"], "invalid_parameter");
    // Unknown and unsolved studies keep their own codes on the listing route.
    let r = request(srv.addr(), "GET", "/v1/fields/study_999", None);
    assert_eq!(r.status, 404);
    assert_eq!(r.json()["error_code"], "not_found");
}

#[test]
fn listing_an_unsolved_study_is_not_solved() {
    let st = state();
    let model = st.call("load_geometry", box_geometry()).unwrap();
    let study = st
        .call(
            "configure_study",
            cantilever_spec(model["model_id"].as_str().unwrap()),
        )
        .unwrap();
    let err = st
        .call("list_fields", json!({ "study_id": study["study_id"] }))
        .unwrap_err();
    assert_eq!(err.error_code, "not_solved");
    assert_eq!(err.http_status, 409);
}

#[test]
fn probe_returns_every_field_at_a_point_with_units() {
    let st = state();
    let study = solved_cantilever(&st);
    let out = st
        .call(
            "probe",
            json!({ "study_id": study, "query": { "points_m": [[0.05, 0.005, 0.005], [5.0, 5.0, 5.0]] } }),
        )
        .unwrap();
    let inside = &out["points"][0];
    let rows = inside["fields"].as_array().unwrap();
    let row = |name: &str| {
        rows.iter()
            .find(|r| r["name"] == name)
            .unwrap_or_else(|| panic!("no {name} row in {rows:?}"))
    };
    assert_eq!(row("von_mises_pa")["unit"], "Pa");
    assert_eq!(row("von_mises_pa")["value"], inside["von_mises_pa"]);
    assert_eq!(row("displacement")["kind"], "vector");
    assert_eq!(row("displacement")["unit"], "m");
    assert_eq!(row("displacement")["value"].as_array().unwrap().len(), 3);
    assert!(row("displacement_magnitude")["value"].as_f64().unwrap() > 0.0);
    // The material has a yield strength, so the safety factor is there, dimensionless.
    assert_eq!(row("safety_factor")["unit"], "1");
    // A structural study has no temperature or flow rows.
    for absent in ["temperature_k", "velocity", "pressure_pa"] {
        assert!(rows.iter().all(|r| r["name"] != absent), "{absent}");
    }
    // Far outside the part nothing was solved: no row is invented.
    let outside = &out["points"][1];
    assert_eq!(outside["inside_solid"], false);
    for r in outside["fields"].as_array().unwrap() {
        assert!(r["value"].is_number() || r["value"].is_array());
    }
}

#[test]
fn job_status_carries_progress_and_never_invents_numbers() {
    let st = state();
    let srv = http(&st);
    let go = Arc::new(AtomicBool::new(false));
    let reported = Arc::new(AtomicBool::new(false));
    let (go2, reported2) = (Arc::clone(&go), Arc::clone(&reported));
    let job: JobFn = Box::new(move |_: &mut Session, _: &AtomicBool| {
        let progress = progress_reporter();
        progress.phase("warming_up");
        reported2.store(true, Ordering::SeqCst);
        while !go2.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(2));
        }
        progress.report(JobProgress {
            phase: "solving".into(),
            iteration: Some(7),
            max_iterations: Some(40),
            residual: Some(f64::NAN),
            fraction: Some(1.75),
        });
        Ok(json!({ "done": true }))
    });
    // A job queued behind it has reported nothing: its progress is null.
    let first = st.jobs().submit("test_progress", job).unwrap();
    let second = st
        .jobs()
        .submit(
            "test_idle",
            Box::new(|_: &mut Session, _: &AtomicBool| Ok(Value::Null)),
        )
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !reported.load(Ordering::SeqCst) {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }

    let running = request(srv.addr(), "GET", &format!("/v1/jobs/{first}"), None).json();
    conforms("job-status.schema.json", &running);
    assert_eq!(running["state"], "running");
    assert_eq!(
        running["progress"],
        json!({ "phase": "warming_up", "iteration": null, "max_iterations": null,
                "residual": null, "fraction": null })
    );
    let queued = request(srv.addr(), "GET", &format!("/v1/jobs/{second}"), None).json();
    conforms("job-status.schema.json", &queued);
    assert!(queued.as_object().unwrap().contains_key("progress"));
    assert!(queued["progress"].is_null());

    go.store(true, Ordering::SeqCst);
    let done = request(
        srv.addr(),
        "GET",
        &format!("/v1/jobs/{first}/result?wait_ms=30000"),
        None,
    )
    .json();
    assert_eq!(done["state"], "succeeded");
    // The last report stays; a non-finite residual is null and the fraction is clamped.
    assert_eq!(
        done["progress"],
        json!({ "phase": "solving", "iteration": 7, "max_iterations": 40,
                "residual": null, "fraction": 1.0 })
    );
    // A reporter taken outside a job is inert.
    progress_reporter().phase("nowhere");
}

#[test]
fn a_real_solve_job_reports_its_phase_without_a_made_up_fraction() {
    let st = state();
    let model = st.call("load_geometry", box_geometry()).unwrap();
    let study = st
        .call(
            "configure_study",
            cantilever_spec(model["model_id"].as_str().unwrap()),
        )
        .unwrap();
    let submitted = st
        .call(
            "job_submit",
            json!({ "method": "solve", "params": { "study_id": study["study_id"] } }),
        )
        .unwrap();
    let done = st
        .call(
            "job_result",
            json!({ "job_id": submitted["job_id"], "wait_ms": 60000 }),
        )
        .unwrap();
    assert_eq!(done["state"], "succeeded", "{done}");
    conforms("job-status.schema.json", &{
        let mut d = done.clone();
        d.as_object_mut().unwrap().remove("result");
        d
    });
    let progress = &done["progress"];
    // The engine's own report: one of its phase names with the iteration it reached.
    let phase = progress["phase"].as_str().unwrap();
    assert!(
        phase.ends_with("structural_pcg") || phase.ends_with("agfem_pcg"),
        "unexpected final phase {phase}"
    );
    assert!(progress["iteration"].is_u64(), "{progress}");
    assert!(progress["max_iterations"].is_u64(), "{progress}");
    assert!(progress["residual"].as_f64().unwrap() >= 0.0, "{progress}");
    // Whatever the engine reported is a number in range; what it did not report is null.
    match progress["fraction"].as_f64() {
        Some(f) => assert!((0.0..=1.0).contains(&f)),
        None => assert!(progress["fraction"].is_null()),
    }
}

#[test]
fn export_results_writes_every_field_with_units_and_reads_back_identically() {
    let ws = unique_dir("results_export");
    let st = state_with(WorkspaceRoots::new([&ws]).unwrap(), 32);
    let srv = http(&st);
    let study = solved_cantilever(&st);
    let out_dir = ws.join("out");

    let exported = st
        .call(
            "export_results",
            json!({ "study_id": study, "out_dir": out_dir }),
        )
        .unwrap();
    conforms("exported-results.schema.json", &exported);
    assert_eq!(exported["format"], "vti");
    let listing = st
        .call("list_fields", json!({ "study_id": study }))
        .unwrap();
    let listed: Vec<&str> = listing["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["name"].as_str().unwrap())
        .collect();

    let vti = read_results_vti(&out_dir.join("results.vti")).unwrap();
    let written: Vec<&str> = vti.arrays.iter().map(|a| a.name.as_str()).collect();
    assert_eq!(written, listed, "every field of the study, in order");
    for (array, meta) in vti
        .arrays
        .iter()
        .zip(exported["fields"].as_array().unwrap())
    {
        assert_eq!(array.unit, meta["unit"].as_str().unwrap());
        assert_eq!(
            array.components as u64,
            meta["components"].as_u64().unwrap()
        );
        // The file holds exactly what the binary field route serves.
        let r = request(
            srv.addr(),
            "GET",
            &format!("/v1/fields/{study}/{}", array.name),
            None,
        );
        let served: Vec<f32> = r
            .body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(array.values, served, "{}", array.name);
        let max = served.iter().fold(f32::MIN, |a, b| a.max(*b));
        if array.components == 1 {
            assert_eq!(meta["max"].as_f64().unwrap(), f64::from(max));
        }
    }
    assert_eq!(
        vti.grid.dims.to_vec(),
        listing["grid"]["dims"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap() as u32)
            .collect::<Vec<_>>()
    );
    // The index file is the same document.
    let index: ExportedResults =
        serde_json::from_str(&std::fs::read_to_string(out_dir.join("results.json")).unwrap())
            .unwrap();
    assert_eq!(
        index,
        serde_json::from_value::<ExportedResults>(exported.clone()).unwrap()
    );

    // Not replaced without `overwrite`; replaced with it; other formats and outside paths refused.
    let again = st
        .call(
            "export_results",
            json!({ "study_id": study, "out_dir": out_dir }),
        )
        .unwrap_err();
    assert_eq!(again.error_code, "invalid_parameter");
    st.call(
        "export_results",
        json!({ "study_id": study, "out_dir": out_dir, "overwrite": true }),
    )
    .unwrap();
    let vtu = st
        .call(
            "export_results",
            json!({ "study_id": study, "out_dir": ws.join("o2"), "format": "vtu" }),
        )
        .unwrap_err();
    assert_eq!(vtu.error_code, "unsupported_feature");
    let outside = st
        .call(
            "export_results",
            json!({ "study_id": study, "out_dir": std::env::temp_dir().join("blocksd_outside_ws") }),
        )
        .unwrap_err();
    assert_eq!(outside.error_code, "path_not_allowed");
    let unknown = st
        .call(
            "export_results",
            json!({ "study_id": "study_404", "out_dir": ws.join("o3") }),
        )
        .unwrap_err();
    assert_eq!(unknown.error_code, "not_found");
    assert!(!ws.join("o3").join("results.vti").exists());
    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn a_modal_solve_lists_serves_and_exports_its_mode_shapes() {
    let ws = unique_dir("modal_export");
    let st = state_with(WorkspaceRoots::new([&ws]).unwrap(), 32);
    let srv = http(&st);
    let model = st.call("load_geometry", box_geometry()).unwrap();
    let study = st
        .call(
            "configure_study",
            cantilever_spec(model["model_id"].as_str().unwrap()),
        )
        .unwrap();
    let study = study["study_id"].as_str().unwrap().to_string();
    let submitted = st
        .call(
            "job_submit",
            json!({ "method": "solve", "params": { "study_id": study, "options": { "modal_modes": 2 } } }),
        )
        .unwrap();
    let done = st
        .call(
            "job_result",
            json!({ "job_id": submitted["job_id"], "wait_ms": 60000 }),
        )
        .unwrap();
    assert_eq!(done["state"], "succeeded", "{done}");
    // The modal summary comes through unchanged: one entry per mode.
    let modes = done["result"]["modes"].as_array().unwrap();
    assert_eq!(modes.len(), 2);
    for (i, m) in modes.iter().enumerate() {
        assert_eq!(m["index"], i as u64 + 1);
        assert!(m["frequency_hz"].as_f64().unwrap() > 0.0);
        assert!(m["converged"].is_boolean());
    }
    // Inside the modal stages only the subspace iteration is reported with numbers; the
    // inner linear solves are reported by phase alone.
    let progress = &done["progress"];
    let phase = progress["phase"].as_str().unwrap();
    if phase.starts_with("modal") && !phase.ends_with("/modal_subspace") {
        assert!(progress["iteration"].is_null(), "{progress}");
    }

    let listing = request(srv.addr(), "GET", &format!("/v1/fields/{study}"), None).json();
    let names: Vec<&str> = listing["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"mode_shape_1") && names.contains(&"mode_shape_2"));
    assert!(!names.contains(&"mode_shape_3"), "{names:?}");
    let r = request(
        srv.addr(),
        "GET",
        &format!("/v1/fields/{study}/mode_shape_2"),
        None,
    );
    assert_eq!(r.status, 200);
    assert_eq!(header(&r, "X-Blocks-Kind"), "vector");
    assert_eq!(header(&r, "X-Blocks-Components"), "3");
    // A mode that was not computed is refused by name.
    let r = request(
        srv.addr(),
        "GET",
        &format!("/v1/fields/{study}/mode_shape_3"),
        None,
    );
    assert_eq!(r.status, 422);

    let out_dir = ws.join("modal");
    st.call(
        "export_results",
        json!({ "study_id": study, "out_dir": out_dir }),
    )
    .unwrap();
    let vti = read_results_vti(&out_dir.join("results.vti")).unwrap();
    let written: Vec<&str> = vti.arrays.iter().map(|a| a.name.as_str()).collect();
    assert_eq!(written, names, "every field of the study, vectors included");
    let shape = vti
        .arrays
        .iter()
        .find(|a| a.name == "mode_shape_1")
        .unwrap();
    assert_eq!(shape.components, 3);
    assert_eq!(shape.unit, "1");
    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn post_jobs_accepts_a_client_job_id_for_polling_and_cancelling() {
    let st = state();
    let srv = http(&st);
    let model = st.call("load_geometry", box_geometry()).unwrap();
    let study = st
        .call(
            "configure_study",
            cantilever_spec(model["model_id"].as_str().unwrap()),
        )
        .unwrap();
    let body = |id: &str| json!({ "method": "solve", "params": { "study_id": study["study_id"] }, "client_job_id": id });
    let r = request(
        srv.addr(),
        "POST",
        "/v1/jobs",
        Some(&body("sprint-solve-1")),
    );
    assert_eq!(r.status, 202, "{}", String::from_utf8_lossy(&r.body));
    assert_eq!(r.json()["job_id"], "sprint-solve-1");
    // The client's id addresses the job on every job route.
    let done = request(
        srv.addr(),
        "GET",
        "/v1/jobs/sprint-solve-1/result?wait_ms=60000",
        None,
    );
    assert_eq!(done.status, 200);
    assert_eq!(done.json()["job_id"], "sprint-solve-1");
    assert_eq!(done.json()["state"], "succeeded");
    // While the finished job is retained its id cannot be reused.
    let again = request(
        srv.addr(),
        "POST",
        "/v1/jobs",
        Some(&body("sprint-solve-1")),
    );
    assert_eq!(again.status, 409);
    assert_eq!(again.json()["error_code"], "job_id_conflict");
    // A malformed id is refused before anything is queued.
    let bad = request(srv.addr(), "POST", "/v1/jobs", Some(&body("has space")));
    assert_eq!(bad.status, 400);
    assert_eq!(bad.json()["error_code"], "invalid_params");
    // A job submitted under a client id can be cancelled by it (before or while it runs).
    let r = request(
        srv.addr(),
        "POST",
        "/v1/jobs",
        Some(&body("sprint-solve-2")),
    );
    assert_eq!(r.status, 202);
    let c = request(srv.addr(), "POST", "/v1/jobs/sprint-solve-2/cancel", None);
    assert_eq!(c.status, 200);
    assert_eq!(c.json()["job_id"], "sprint-solve-2");
    // Without the member the daemon still chooses the id.
    let r = request(
        srv.addr(),
        "POST",
        "/v1/jobs",
        Some(&json!({ "method": "solve", "params": { "study_id": study["study_id"] } })),
    );
    assert!(r.json()["job_id"].as_str().unwrap().starts_with("job_"));
}
