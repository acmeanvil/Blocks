//! The `blocks` binary: `serve` and `mcp` share the daemon / MCP implementations, flags are
//! strict, and `solve` / `check-package` honour the export and package path rules.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

fn blocks() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_blocks"));
    c.env_remove("BLOCKS_WORKSPACE_ROOTS")
        .env_remove("BLOCKS_TOKEN_FILE");
    c
}

fn unique_dir(tag: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let d = std::env::temp_dir().join(format!(
        "blocks_cli_{tag}_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// ASCII STL of a closed 100 x 10 x 10 mm box (in metres), outward normals.
fn box_stl() -> String {
    let (x, y, z) = (0.1f32, 0.01f32, 0.01f32);
    let v = [
        [0.0, 0.0, 0.0],
        [x, 0.0, 0.0],
        [x, y, 0.0],
        [0.0, y, 0.0],
        [0.0, 0.0, z],
        [x, 0.0, z],
        [x, y, z],
        [0.0, y, z],
    ];
    let tris: [([usize; 3], [f32; 3]); 12] = [
        ([0, 2, 1], [0.0, 0.0, -1.0]),
        ([0, 3, 2], [0.0, 0.0, -1.0]),
        ([4, 5, 6], [0.0, 0.0, 1.0]),
        ([4, 6, 7], [0.0, 0.0, 1.0]),
        ([0, 1, 5], [0.0, -1.0, 0.0]),
        ([0, 5, 4], [0.0, -1.0, 0.0]),
        ([3, 6, 2], [0.0, 1.0, 0.0]),
        ([3, 7, 6], [0.0, 1.0, 0.0]),
        ([0, 7, 3], [-1.0, 0.0, 0.0]),
        ([0, 4, 7], [-1.0, 0.0, 0.0]),
        ([1, 2, 6], [1.0, 0.0, 0.0]),
        ([1, 6, 5], [1.0, 0.0, 0.0]),
    ];
    let mut s = String::from("solid box\n");
    for (idx, n) in tris {
        s.push_str(&format!(
            "  facet normal {} {} {}\n    outer loop\n",
            n[0], n[1], n[2]
        ));
        for i in idx {
            s.push_str(&format!(
                "      vertex {} {} {}\n",
                v[i][0], v[i][1], v[i][2]
            ));
        }
        s.push_str("    endloop\n  endfacet\n");
    }
    s.push_str("endsolid box\n");
    s
}

#[test]
fn serve_and_mcp_reject_bad_flags_with_exit_code_2() {
    let rt = unique_dir("flags");
    for args in [
        vec!["serve", "--http", "0.0.0.0:27184"],
        vec!["serve", "--memory-mb", "plenty"],
        vec!["serve", "--idle-timeout-s", "soon"],
        vec!["serve", "--nonsense"],
        vec!["serve", "--socket"],
        vec!["mcp", "--memory-mb", "plenty"],
        vec!["mcp", "--nonsense"],
        vec!["mcp", "--workspace-root"],
        vec!["solve", "--nonsense"],
        vec!["frobnicate"],
    ] {
        let out = blocks()
            .args(&args)
            .env("BLOCKS_RUNTIME_DIR", &rt)
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    // Nothing was started or created by the rejected invocations.
    assert_eq!(std::fs::read_dir(&rt).unwrap().count(), 0);
    // Help documents the security-relevant flags.
    let help = blocks().args(["serve", "--help"]).output().unwrap();
    let text = String::from_utf8_lossy(&help.stdout);
    for flag in [
        "--token-file",
        "--workspace-root",
        "--allow-remote",
        "--max-body-mb",
    ] {
        assert!(text.contains(flag), "serve --help lacks {flag}");
    }
    let _ = std::fs::remove_dir_all(&rt);
}

#[test]
fn blocks_serve_is_the_same_daemon_as_blocksd() {
    let rt = unique_dir("serve");
    std::fs::remove_dir_all(&rt).unwrap();
    let mut child = blocks()
        .args(["serve", "--http", "127.0.0.1:0", "--memory-mb", "256"])
        .env("BLOCKS_RUNTIME_DIR", &rt)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stderr = child.stderr.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            if let Ok(v) = serde_json::from_str::<Value>(&line)
                && v["event"] == "daemon_ready"
            {
                let _ = tx.send(v);
            }
        }
    });
    let ready = match rx.recv_timeout(Duration::from_secs(60)) {
        Ok(v) => v,
        Err(_) => {
            let _ = child.kill();
            panic!("blocks serve did not report daemon_ready");
        }
    };
    assert_eq!(ready["program"], "blocks serve");
    let sock = rt.join("blocks.sock");
    let token_file = rt.join("http-token");
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&rt), 0o700);
    assert_eq!(mode(&sock), 0o600);
    assert_eq!(mode(&token_file), 0o600);
    assert_eq!(ready["token_file"], token_file.display().to_string());

    // Authenticated HTTP, exactly as blocksd.
    let addr: std::net::SocketAddr = ready["http"].as_str().unwrap().parse().unwrap();
    let token = std::fs::read_to_string(&token_file)
        .unwrap()
        .trim()
        .to_string();
    let get = |auth: Option<&str>| -> u16 {
        use std::io::Read;
        let mut tcp = std::net::TcpStream::connect(addr).unwrap();
        let mut req = format!(
            "GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n",
            addr.port()
        );
        if let Some(t) = auth {
            req.push_str(&format!("Authorization: Bearer {t}\r\n"));
        }
        req.push_str("Connection: close\r\n\r\n");
        tcp.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        let _ = tcp.read_to_string(&mut out);
        out.split_whitespace().nth(1).unwrap().parse().unwrap()
    };
    assert_eq!(get(None), 401);
    assert_eq!(get(Some(&token)), 200);

    // SIGTERM cleans up, exactly as blocksd.
    // SAFETY: sending SIGTERM to a child process we own.
    assert_eq!(unsafe { libc::kill(child.id() as i32, libc::SIGTERM) }, 0);
    let deadline = Instant::now() + Duration::from_secs(20);
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            panic!("blocks serve did not exit after SIGTERM");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(status.code(), Some(0));
    assert!(!sock.exists() && !token_file.exists());
    let _ = std::fs::remove_dir_all(&rt);
}

#[test]
fn solve_export_refuses_non_empty_dir_and_same_directory_export_keeps_the_source() {
    let dir = unique_dir("solve");
    let stl = dir.join("beam.stl");
    let original = box_stl();
    std::fs::write(&stl, &original).unwrap();
    let bundle = dir.join("study.json");
    // Export back into the directory the geometry was loaded from.
    std::fs::write(
        &bundle,
        json!({
            "geometry": { "name": "beam", "source": { "kind": "stl_file", "path": stl, "unit_scale": 1.0 } },
            "study": {
                "name": "cli_cantilever",
                "physics": "solid_mechanics",
                "solid_material": "structural_steel",
                "features": [],
                "settings": { "voxel_size_m": 0.0025 }
            },
            "export_bundle_dir": dir,
            "write_vti": false
        })
        .to_string(),
    )
    .unwrap();

    // Without the flag: refused before solving (the directory holds the source and the bundle).
    let out = blocks().arg("solve").arg(&bundle).output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("non-empty directory"), "{err}");
    assert_eq!(std::fs::read_to_string(&stl).unwrap(), original);
    assert!(!dir.join("design.json").exists());

    // With the flag: a raw STL carries no named regions, so no support can be applied and the
    // engine refuses the study as ill-posed. Nothing is exported and the source is untouched.
    // (The successful same-directory export path is covered in blocks-puzzle:
    // `same_directory_export_does_not_truncate_the_source_geometry`.)
    let out = blocks()
        .arg("solve")
        .arg(&bundle)
        .arg("--overwrite-export")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("ill-posed"), "{err}");
    assert_eq!(
        std::fs::read_to_string(&stl).unwrap(),
        original,
        "source geometry was modified"
    );
    assert!(!dir.join("design.json").exists());
    assert!(
        bundle.exists(),
        "unrelated files in the directory must survive"
    );
    // No staging directories left in the parent.
    let leftovers: Vec<String> = std::fs::read_dir(dir.parent().unwrap())
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| {
            n.contains(".blocks-") && n.contains(dir.file_name().unwrap().to_str().unwrap())
        })
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");

    // A study file with an unknown key is rejected rather than half-understood.
    let bad = dir.join("bad.json");
    std::fs::write(&bad, r#"{ "geometry": { "name": "b", "source": { "kind": "box", "min_m": [0,0,0], "max_m": [1,1,1] } }, "study": { "name": "s", "physics": "solid_mechanics" }, "export_dir": "/tmp/x" }"#).unwrap();
    let out = blocks().arg("solve").arg(&bad).output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("export_dir"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn check_package_rejects_manifest_names_that_escape_the_package() {
    let outer = unique_dir("pkg");
    let pkg = outer.join("pkg");
    std::fs::create_dir_all(&pkg).unwrap();
    std::fs::write(outer.join("secret.stl"), box_stl()).unwrap();
    let abs = outer.join("secret.stl").display().to_string();
    for evil in ["../secret.stl", abs.as_str()] {
        std::fs::write(
            pkg.join("design.json"),
            json!({
                "format": 1, "name": "evil", "units": "m",
                "provenance": { "program": "x", "version": "0", "design_hash": "0", "timestamp_unix_s": 0 },
                "parts": [{ "name": "p", "kind": "explicit", "geometry_file": evil }]
            })
            .to_string(),
        )
        .unwrap();
        let out = blocks().arg("check-package").arg(&pkg).output().unwrap();
        assert_eq!(out.status.code(), Some(1), "{evil}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("not allowed"),
            "{evil}"
        );
    }
    let _ = std::fs::remove_dir_all(&outer);
}

#[test]
fn blocks_mcp_confines_paths_to_its_working_directory_by_default() {
    let base = unique_dir("mcp");
    let cwd = base.join("project");
    std::fs::create_dir_all(&cwd).unwrap();
    let mut child = blocks()
        .args(["mcp", "--memory-mb", "256"])
        .current_dir(&cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut next_id = 0;
    let mut call = |name: &str, arguments: Value| -> Value {
        next_id += 1;
        let line = json!({ "jsonrpc": "2.0", "id": next_id, "method": "tools/call", "params": { "name": name, "arguments": arguments } });
        writeln!(stdin, "{line}").unwrap();
        stdin.flush().unwrap();
        let mut resp = String::new();
        stdout.read_line(&mut resp).unwrap();
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["id"], next_id);
        v["result"].clone()
    };

    let model = call(
        "blocks_load_geometry",
        json!({ "name": "b", "source": { "kind": "box", "min_m": [0.0, 0.0, 0.0], "max_m": [0.1, 0.01, 0.01] } }),
    );
    assert_eq!(model["isError"], false, "{model}");
    let cfg = call(
        "blocks_configure_study",
        json!({
            "model_id": model["structuredContent"]["model_id"], "name": "s", "physics": "solid_mechanics",
            "solid_material": "structural_steel",
            "features": [
                { "id": "fix", "type": "fixed", "targets": ["x_min"] },
                { "id": "load", "type": "force", "targets": ["x_max"], "values": { "y": -500.0 } }
            ],
            "settings": { "voxel_size_m": 0.0025 }
        }),
    );
    assert_eq!(cfg["isError"], false, "{cfg}");
    let study_id = cfg["structuredContent"]["study_id"].clone();
    assert_eq!(
        call("blocks_solve", json!({ "study_id": study_id }))["isError"],
        false
    );

    // Outside the working directory: refused, nothing written.
    let outside = base.join("outside");
    for out_dir in [
        outside.display().to_string(),
        "../outside".to_string(),
        "/tmp/blocks_cli_mcp_escape".to_string(),
    ] {
        let r = call(
            "blocks_export_study_bundle",
            json!({ "study_id": study_id, "out_dir": out_dir }),
        );
        assert_eq!(r["isError"], true, "{out_dir}: {r}");
        assert_eq!(
            r["structuredContent"]["error_code"], "path_not_allowed",
            "{out_dir}"
        );
    }
    assert!(!outside.exists());
    let r = call(
        "blocks_load_geometry",
        json!({ "name": "x", "source": { "kind": "stl_file", "path": "/etc/passwd" } }),
    );
    assert_eq!(r["structuredContent"]["error_code"], "path_not_allowed");

    // Inside it (relative path): allowed.
    let r = call(
        "blocks_export_study_bundle",
        json!({ "study_id": study_id, "out_dir": "export/pkg" }),
    );
    assert_eq!(r["isError"], false, "{r}");
    assert!(cwd.join("export/pkg/design.json").exists());

    drop(call);
    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn info_reports_api_version_and_capabilities() {
    let out = blocks().arg("info").output().unwrap();
    assert!(out.status.success());
    let info: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(info["api_version"], 3);
    assert_eq!(info["capabilities_hash"].as_str().unwrap().len(), 16);
    assert!(info["capabilities"]["physics"].is_array(), "{info}");
    assert_eq!(
        info["capabilities"]["sprint_manifest"]["schema_version"],
        "0.2"
    );
}

#[test]
fn solve_rejects_the_retired_export_puzzle_dir_key() {
    let dir = unique_dir("retired_key");
    let stl = dir.join("beam.stl");
    std::fs::write(&stl, box_stl()).unwrap();
    let bundle = dir.join("study.json");
    std::fs::write(
        &bundle,
        json!({
            "geometry": { "name": "beam", "source": { "kind": "stl_file", "path": stl, "unit_scale": 1.0 } },
            "study": { "name": "s", "physics": "solid_mechanics", "solid_material": "structural_steel" },
            "export_puzzle_dir": dir.join("out")
        })
        .to_string(),
    )
    .unwrap();
    let out = blocks().arg("solve").arg(&bundle).output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("export_puzzle_dir"), "{err}");
    assert!(!dir.join("out").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn help_describes_the_study_bundle_and_not_a_puzzle_handoff() {
    let out = blocks().arg("--help").output().unwrap();
    let help = String::from_utf8_lossy(&out.stderr);
    assert!(help.contains("study bundle"), "{help}");
    assert!(help.contains("Sprint's native project export"), "{help}");
    assert!(!help.to_lowercase().contains("handoff"), "{help}");
    assert!(!help.contains("ADR 0101"), "{help}");
}

#[test]
fn solve_exports_every_result_field_with_units_and_the_file_reads_back() {
    let dir = unique_dir("results");
    let study = dir.join("study.json");
    std::fs::write(
        &study,
        json!({
            "geometry": { "name": "beam", "source": { "kind": "box", "min_m": [0.0, 0.0, 0.0], "max_m": [0.1, 0.01, 0.01] } },
            "study": {
                "name": "cli_cantilever",
                "physics": "solid_mechanics",
                "solid_material": "structural_steel",
                "features": [
                    { "id": "fix", "type": "fixed", "targets": ["x_min"], "values": {} },
                    { "id": "load", "type": "force", "targets": ["x_max"], "values": { "y": -500.0 } }
                ],
                "settings": { "voxel_size_m": 0.0025 }
            }
        })
        .to_string(),
    )
    .unwrap();
    let out_dir = dir.join("res");
    let run = || {
        blocks()
            .arg("solve")
            .arg(&study)
            .arg("--export-results")
            .arg(&out_dir)
            .output()
            .unwrap()
    };
    let out = run();
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let listed: Vec<(String, String, u64)> = report["result_fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| {
            (
                f["name"].as_str().unwrap().to_string(),
                f["unit"].as_str().unwrap().to_string(),
                f["components"].as_u64().unwrap(),
            )
        })
        .collect();
    assert!(
        listed
            .iter()
            .any(|(n, u, _)| n == "von_mises_pa" && u == "Pa")
    );

    // Read the file back: every listed field is there with its unit and one value per voxel.
    let vti = blocksd::fields::read_results_vti(&out_dir.join("results.vti")).unwrap();
    let written: Vec<(String, String, u64)> = vti
        .arrays
        .iter()
        .map(|a| (a.name.clone(), a.unit.clone(), a.components as u64))
        .collect();
    assert_eq!(written, listed);
    let cells: usize = vti.grid.dims.iter().map(|d| *d as usize).product();
    for a in &vti.arrays {
        assert_eq!(a.values.len(), cells * a.components);
    }
    // The peak of the exported stress field is the peak the index reports.
    let vm = vti
        .arrays
        .iter()
        .find(|a| a.name == "von_mises_pa")
        .unwrap();
    let peak = vm.values.iter().fold(0.0f32, |m, v| m.max(*v));
    assert!(peak > 0.0);
    let index: Value =
        serde_json::from_str(&std::fs::read_to_string(out_dir.join("results.json")).unwrap())
            .unwrap();
    assert_eq!(index["fields"][0]["max"].as_f64().unwrap(), f64::from(peak));
    assert_eq!(report["results"]["fields"], index["fields"]);

    // A second run does not silently replace the files.
    let again = run();
    assert_eq!(again.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&again.stderr).contains("already exists"));
    let forced = blocks()
        .arg("solve")
        .arg(&study)
        .arg("--export-results")
        .arg(&out_dir)
        .arg("--overwrite-export")
        .output()
        .unwrap();
    assert_eq!(forced.status.code(), Some(0));
    let _ = std::fs::remove_dir_all(&dir);
}
