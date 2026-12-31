//! JSON Schemas of the Sprint verify contract, generated from the Rust types.
//!
//! The checked-in copies live in `schemas/` at the workspace root:
//!
//! | File | Type |
//! |---|---|
//! | `sprint-verify-request.schema.json` | [`SprintVerifyRequest`] |
//! | `sprint-verify-response.schema.json` | `blocks_puzzle::SprintVerifyResponse` |
//! | `error-body.schema.json` | [`ErrorBody`] |
//!
//! `tests/schemas.rs` regenerates them and fails when a checked-in file differs. To refresh
//! the files after changing a type, run
//! `BLOCKS_UPDATE_SCHEMAS=1 cargo test -p blocksd --test schemas`.

use blocks_puzzle::SprintVerifyResponse;
use schemars::generate::SchemaSettings;
use serde_json::Value;

use crate::rpc::{API_VERSION, ErrorBody, SprintVerifyRequest};

/// `(file name, schema)` for every published schema, in a fixed order.
pub fn published_schemas() -> Vec<(&'static str, Value)> {
    let generator = || SchemaSettings::draft2020_12().into_generator();
    let stamp = |file: &str, mut schema: Value| {
        if let Some(obj) = schema.as_object_mut() {
            obj.insert(
                "$id".into(),
                Value::String(format!(
                    "https://blocks.invalid/schemas/v{API_VERSION}/{file}"
                )),
            );
            obj.insert(
                "x-blocks-api-version".into(),
                Value::Number(API_VERSION.into()),
            );
        }
        schema
    };
    vec![
        (
            "sprint-verify-request.schema.json",
            stamp(
                "sprint-verify-request.schema.json",
                generator()
                    .into_root_schema_for::<SprintVerifyRequest>()
                    .to_value(),
            ),
        ),
        (
            "sprint-verify-response.schema.json",
            stamp(
                "sprint-verify-response.schema.json",
                generator()
                    .into_root_schema_for::<SprintVerifyResponse>()
                    .to_value(),
            ),
        ),
        (
            "error-body.schema.json",
            stamp(
                "error-body.schema.json",
                generator().into_root_schema_for::<ErrorBody>().to_value(),
            ),
        ),
    ]
}

/// The exact bytes of a schema file: pretty JSON with a trailing newline.
pub fn render(schema: &Value) -> String {
    let mut s = serde_json::to_string_pretty(schema).unwrap_or_else(|_| "{}".into());
    s.push('\n');
    s
}
