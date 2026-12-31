//! S-1 / S-5 / S-17: authentication, browser defences and bounded request parsing.

mod common;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

use blocksd::{HttpConfig, HttpServerHandle};
use common::*;
use serde_json::json;

#[test]
fn liveness_is_unauthenticated_and_discloses_only_name_and_version() {
    let st = state();
    let srv = http(&st);
    let r = request_with(srv.addr(), "GET", "/v1/live", None, &[]);
    assert_eq!(r.status, 200);
    let v = r.json();
    let obj = v.as_object().unwrap();
    assert_eq!(obj.len(), 2, "liveness must disclose nothing else: {v}");
    assert_eq!(v["name"], "blocksd");
    assert_eq!(v["version"], env!("CARGO_PKG_VERSION"));
}

#[test]
fn every_other_route_requires_the_bearer_token() {
    let st = state();
    let srv = http(&st);
    let body = json!({ "jsonrpc": "2.0", "id": 1, "method": "health" });
    let routes: [(&str, &str, Option<&serde_json::Value>); 12] = [
        ("GET", "/v1/health", None),
        ("GET", "/v1/capabilities", None),
        ("DELETE", "/v1/studies/study_1", None),
        ("DELETE", "/v1/models/model_1", None),
        ("GET", "/v1/metrics", None),
        ("POST", "/v1/rpc", Some(&body)),
        ("POST", "/v1/sprint/verify", Some(&body)),
        ("POST", "/solve", Some(&body)),
        ("POST", "/v1/jobs", Some(&body)),
        ("GET", "/v1/jobs/job_1", None),
        ("GET", "/v1/fields/study_1/von_mises_pa", None),
        ("GET", "/no/such/route", None),
    ];
    for (method, path, body) in routes {
        // Missing token.
        let r = request_with(srv.addr(), method, path, body, &[]);
        assert_eq!(r.status, 401, "{method} {path} without token");
        assert!(
            r.headers.contains("WWW-Authenticate: Bearer"),
            "{}",
            r.headers
        );
        assert_eq!(r.json()["error_code"], "unauthorized");
        // Wrong token (same length as the real one, and a prefix of it).
        let wrong = format!("Bearer {}", "x".repeat(TOKEN.len()));
        for bad in [wrong.as_str(), "Bearer test-token", "Basic dGVzdA==", TOKEN] {
            let r = request_with(srv.addr(), method, path, body, &[("Authorization", bad)]);
            assert_eq!(r.status, 401, "{method} {path} with '{bad}'");
        }
    }
    // With the token the same health route works.
    let ok = request(srv.addr(), "GET", "/v1/health", None);
    assert_eq!(ok.status, 200);
    assert_eq!(ok.json()["status"], "ok");
    // Failures were counted.
    let metrics = request(srv.addr(), "GET", "/v1/metrics", None).json();
    assert!(metrics["http"]["auth_failures"].as_u64().unwrap() >= 9 * 5);
}

#[test]
fn foreign_or_missing_host_is_rejected_even_with_a_valid_token() {
    let st = state();
    let srv = http(&st);
    let port = srv.addr().port();
    let auth = format!("Authorization: Bearer {TOKEN}\r\n");
    for host in [
        "evil.example".to_string(),
        format!("evil.example:{port}"),
        "localhost".to_string(),                       // right name, no port
        format!("127.0.0.1:{}", port.wrapping_add(1)), // right address, wrong port
        format!("127.0.0.1.evil.example:{port}"),
    ] {
        let raw =
            format!("GET /v1/health HTTP/1.1\r\nHost: {host}\r\n{auth}Connection: close\r\n\r\n");
        let r = raw_request(srv.addr(), raw.as_bytes());
        assert_eq!(r.status, 403, "Host: {host}");
        assert_eq!(r.json()["error_code"], "forbidden_host");
        // The unauthenticated liveness route is protected too.
        let raw = format!("GET /v1/live HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n");
        assert_eq!(
            raw_request(srv.addr(), raw.as_bytes()).status,
            403,
            "live, Host: {host}"
        );
    }
    // No Host header at all.
    let raw = format!("GET /v1/health HTTP/1.1\r\n{auth}Connection: close\r\n\r\n");
    assert_eq!(raw_request(srv.addr(), raw.as_bytes()).status, 403);

    // All three loopback spellings are accepted.
    for host in [
        format!("127.0.0.1:{port}"),
        format!("localhost:{port}"),
        format!("LOCALHOST:{port}"),
        format!("[::1]:{port}"),
    ] {
        let raw =
            format!("GET /v1/health HTTP/1.1\r\nHost: {host}\r\n{auth}Connection: close\r\n\r\n");
        assert_eq!(
            raw_request(srv.addr(), raw.as_bytes()).status,
            200,
            "Host: {host}"
        );
    }
}

#[test]
fn any_request_with_an_origin_header_is_rejected() {
    let st = state();
    let srv = http(&st);
    let auth = format!("Bearer {TOKEN}");
    let port = srv.addr().port();
    let same_origin = format!("http://127.0.0.1:{port}");
    for origin in ["https://evil.example", "null", same_origin.as_str()] {
        let r = request_with(
            srv.addr(),
            "GET",
            "/v1/health",
            None,
            &[("Authorization", &auth), ("Origin", origin)],
        );
        assert_eq!(r.status, 403, "Origin: {origin}");
        assert_eq!(r.json()["error_code"], "forbidden_origin");
        let r = request_with(srv.addr(), "GET", "/v1/live", None, &[("Origin", origin)]);
        assert_eq!(r.status, 403, "live with Origin: {origin}");
    }
    // A CORS preflight is refused as well (it carries Origin and no token).
    let raw = format!(
        "OPTIONS /v1/rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: https://evil.example\r\nAccess-Control-Request-Method: POST\r\nConnection: close\r\n\r\n"
    );
    let r = raw_request(srv.addr(), raw.as_bytes());
    assert_eq!(r.status, 403);
    assert!(
        !r.headers
            .to_ascii_lowercase()
            .contains("access-control-allow")
    );
}

#[test]
fn post_requires_json_content_type_and_content_length() {
    let st = state();
    let srv = http(&st);
    let port = srv.addr().port();
    let body = r#"{"jsonrpc":"2.0","id":1,"method":"health"}"#;
    for ct in [
        "text/plain",
        "application/x-www-form-urlencoded",
        "multipart/form-data",
        "application/jsonx",
    ] {
        let raw = format!(
            "POST /v1/rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let r = raw_request(srv.addr(), raw.as_bytes());
        assert_eq!(r.status, 415, "Content-Type: {ct}");
    }
    // No content type at all.
    let raw = format!(
        "POST /v1/rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    assert_eq!(raw_request(srv.addr(), raw.as_bytes()).status, 415);
    // A charset parameter is fine.
    let raw = format!(
        "POST /v1/rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let r = raw_request(srv.addr(), raw.as_bytes());
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["result"]["status"], "ok");
    // No Content-Length, and chunked encoding.
    let raw = format!(
        "POST /v1/rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"
    );
    assert_eq!(raw_request(srv.addr(), raw.as_bytes()).status, 411);
    let raw = format!(
        "POST /v1/rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n"
    );
    assert_eq!(raw_request(srv.addr(), raw.as_bytes()).status, 501);
}

#[test]
fn oversize_body_is_refused_from_the_header_without_reading_or_allocating_it() {
    let st = state();
    let mut cfg = HttpConfig::new(TOKEN);
    cfg.max_body_bytes = 1024;
    let srv = HttpServerHandle::spawn("127.0.0.1:0", Arc::clone(&st), cfg).unwrap();
    let port = srv.addr().port();
    // Declared lengths just over the cap, absurdly large, and beyond u64: the body is never sent.
    for len in ["1025", "999999999999999999", "99999999999999999999999999"] {
        let raw = format!(
            "POST /v1/rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"
        );
        let t0 = Instant::now();
        let r = raw_request(srv.addr(), raw.as_bytes());
        assert_eq!(r.status, 413, "Content-Length: {len}");
        assert_eq!(r.json()["error_code"], "payload_too_large");
        assert!(
            t0.elapsed() < Duration::from_secs(5),
            "must be refused immediately"
        );
    }
    // Malformed lengths are a 400, never a silent zero.
    for len in ["-1", "abc", "1 2", "+5", ""] {
        let raw = format!(
            "POST /v1/rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"
        );
        assert_eq!(
            raw_request(srv.addr(), raw.as_bytes()).status,
            400,
            "Content-Length: '{len}'"
        );
    }
    // A body exactly at the cap is accepted and parsed.
    let mut body = String::from(r#"{"jsonrpc":"2.0","id":1,"method":"health","params":{}}"#);
    while body.len() < 1024 {
        body.push(' ');
    }
    let raw = format!(
        "POST /v1/rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: 1024\r\nConnection: close\r\n\r\n{body}"
    );
    assert_eq!(raw_request(srv.addr(), raw.as_bytes()).status, 200);
    // A body shorter than declared is a 400.
    let raw = format!(
        "POST /v1/rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: 500\r\nConnection: close\r\n\r\n{{}}"
    );
    let mut tcp = TcpStream::connect(srv.addr()).unwrap();
    tcp.write_all(raw.as_bytes()).unwrap();
    tcp.shutdown(std::net::Shutdown::Write).unwrap();
    let mut out = Vec::new();
    let _ = tcp.read_to_end(&mut out);
    assert_eq!(parse_reply(&out).status, 400);
    let metrics = request(srv.addr(), "GET", "/v1/metrics", None).json();
    assert!(metrics["http"]["oversize"].as_u64().unwrap() >= 3);
}

#[test]
fn slow_request_is_cut_off_at_the_total_deadline_not_per_read() {
    let st = state();
    let mut cfg = HttpConfig::new(TOKEN);
    cfg.request_timeout = Duration::from_millis(600);
    let srv = HttpServerHandle::spawn("127.0.0.1:0", Arc::clone(&st), cfg).unwrap();
    let port = srv.addr().port();

    // Slow headers: one byte every 100 ms would keep a per-read timeout alive forever.
    let mut tcp = TcpStream::connect(srv.addr()).unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let t0 = Instant::now();
    let head = format!("GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-Slow: ");
    tcp.write_all(head.as_bytes()).unwrap();
    let writer = {
        let mut w = tcp.try_clone().unwrap();
        std::thread::spawn(move || {
            for _ in 0..60 {
                if w.write_all(b"a").is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        })
    };
    let mut out = Vec::new();
    let _ = tcp.read_to_end(&mut out);
    let elapsed = t0.elapsed();
    let r = parse_reply(&out);
    assert_eq!(r.status, 408);
    assert_eq!(r.json()["error_code"], "request_timeout");
    assert!(
        elapsed >= Duration::from_millis(500),
        "cut off too early: {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_secs(4),
        "deadline was not enforced: {elapsed:?}"
    );
    drop(tcp);
    let _ = writer.join();

    // Slow body after valid, authenticated headers.
    let mut tcp = TcpStream::connect(srv.addr()).unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let t0 = Instant::now();
    let head = format!(
        "POST /v1/rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: 1000\r\n\r\n{{"
    );
    tcp.write_all(head.as_bytes()).unwrap();
    let mut out = Vec::new();
    let _ = tcp.read_to_end(&mut out);
    assert_eq!(parse_reply(&out).status, 408);
    assert!(t0.elapsed() < Duration::from_secs(4));

    let metrics = request(srv.addr(), "GET", "/v1/metrics", None).json();
    assert!(metrics["http"]["timeouts"].as_u64().unwrap() >= 2);
}

#[test]
fn over_long_lines_and_too_many_headers_are_refused() {
    let st = state();
    let srv = http(&st);
    let port = srv.addr().port();
    // Request line longer than the cap.
    let raw = format!(
        "GET /{} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n",
        "a".repeat(20_000)
    );
    assert_eq!(raw_request(srv.addr(), raw.as_bytes()).status, 431);
    // One header line longer than the cap.
    let raw = format!(
        "GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-Big: {}\r\n\r\n",
        "b".repeat(20_000)
    );
    assert_eq!(raw_request(srv.addr(), raw.as_bytes()).status, 431);
    // More header lines than allowed.
    let mut raw = format!("GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n");
    for i in 0..200 {
        raw.push_str(&format!("X-H{i}: v\r\n"));
    }
    raw.push_str("\r\n");
    assert_eq!(raw_request(srv.addr(), raw.as_bytes()).status, 431);
    // Garbage request line and unsupported methods.
    assert_eq!(raw_request(srv.addr(), b"NOT-HTTP\r\n\r\n").status, 400);
    let raw = format!(
        "PUT /v1/rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {TOKEN}\r\nConnection: close\r\n\r\n"
    );
    assert_eq!(raw_request(srv.addr(), raw.as_bytes()).status, 405);
}

#[test]
fn connections_beyond_the_cap_get_503() {
    let st = state();
    let mut cfg = HttpConfig::new(TOKEN);
    cfg.max_connections = 2;
    cfg.request_timeout = Duration::from_secs(5);
    let srv = HttpServerHandle::spawn("127.0.0.1:0", Arc::clone(&st), cfg).unwrap();
    // Two idle connections occupy both slots.
    let c1 = TcpStream::connect(srv.addr()).unwrap();
    let c2 = TcpStream::connect(srv.addr()).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    let r = request(srv.addr(), "GET", "/v1/health", None);
    assert_eq!(r.status, 503);
    assert_eq!(r.json()["error_code"], "too_many_connections");
    // Freeing the slots restores service.
    drop(c1);
    drop(c2);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if request(srv.addr(), "GET", "/v1/health", None).status == 200 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "service did not recover after connections closed"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn non_loopback_bind_and_empty_token_are_refused_by_the_server_itself() {
    let st = state();
    let err = HttpServerHandle::spawn("0.0.0.0:0", Arc::clone(&st), HttpConfig::new(TOKEN))
        .err()
        .expect("non-loopback bind must be refused");
    assert!(err.to_string().contains("non-loopback"), "{err}");
    assert!(HttpServerHandle::spawn("127.0.0.1:0", Arc::clone(&st), HttpConfig::new("")).is_err());
    // With the explicit opt-in the bind is permitted.
    let mut cfg = HttpConfig::new(TOKEN);
    cfg.allow_remote = true;
    HttpServerHandle::spawn("0.0.0.0:0", Arc::clone(&st), cfg).unwrap();
}
