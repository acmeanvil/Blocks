//! Structured logging: one JSON object per line on stderr.
//!
//! Every line has `ts_ms` (Unix milliseconds), `level`, `event`, and event-specific fields such
//! as `request_id`, `job_id` and `duration_ms`. Secrets (the bearer token, request bodies) are
//! never logged.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

static ENABLED: AtomicBool = AtomicBool::new(true);

/// Turn log output on or off process-wide (on by default).
pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Emit one structured log line. `fields` must be a JSON object (anything else is stored under
/// the key `detail`).
pub fn event(level: &str, event: &str, fields: Value) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let mut obj = Map::new();
    obj.insert("ts_ms".into(), json!(now_unix_ms()));
    obj.insert("level".into(), json!(level));
    obj.insert("event".into(), json!(event));
    match fields {
        Value::Object(m) => obj.extend(m),
        Value::Null => {}
        other => {
            obj.insert("detail".into(), other);
        }
    }
    let line = Value::Object(obj).to_string();
    let stderr = std::io::stderr();
    let mut lock = stderr.lock();
    let _ = writeln!(lock, "{line}");
}

pub fn info(name: &str, fields: Value) {
    event("info", name, fields);
}

pub fn warn(name: &str, fields: Value) {
    event("warn", name, fields);
}

pub fn error(name: &str, fields: Value) {
    event("error", name, fields);
}

/// Install a process-wide panic hook that records every panic (message, source location and
/// thread name) as a structured `panic` log line, then runs the previously installed hook so
/// the usual backtrace output is preserved.
pub fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let message = panic_message(info.payload());
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()));
        let thread = std::thread::current().name().map(str::to_string);
        error(
            "panic",
            json!({ "message": message, "location": location, "thread": thread }),
        );
        previous(info);
    }));
}

/// Best-effort text of a panic payload.
pub fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}
