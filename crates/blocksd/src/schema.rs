//! JSON Schemas of the daemon's contract, generated from the Rust types.
//!
//! The checked-in copies live in `schemas/` at the workspace root:
//!
//! | File | Type |
//! |---|---|
//! | `sprint-verify-request.schema.json` | [`SprintVerifyRequest`] |
//! | `sprint-verify-response.schema.json` | `blocks_puzzle::SprintVerifyResponse` |
//! | `error-body.schema.json` | [`ErrorBody`] |
//! | `job-status.schema.json` | [`JobStatus`] (with `progress`) |
//! | `result-fields.schema.json` | `result_fields` of a physics in `/v1/capabilities` |
//! | `study-fields.schema.json` | [`StudyFields`], body of `GET /v1/fields/<study_id>` |
//! | `exported-results.schema.json` | [`ExportedResults`], result of `export_results` and content of `results.json` |
//!
//! `blocks-mcp` builds the `outputSchema` of its tools from these same generators
//! ([`schema_for`]), so a tool's declared output and the published file cannot drift apart.
//!
//! `tests/schemas.rs` regenerates them and fails when a checked-in file differs. To refresh
//! the files after changing a type, run
//! `BLOCKS_UPDATE_SCHEMAS=1 cargo test -p blocksd --test schemas`.

use blocks_puzzle::SprintVerifyResponse;
use schemars::generate::SchemaSettings;
use serde_json::Value;

use crate::fields::{ExportedResults, ResultFieldInfo, StudyFields};
use crate::jobs::JobStatus;
use crate::rpc::{API_VERSION, ErrorBody, SprintVerifyRequest};

/// Draft 2020-12 schema of a type, exactly as the published files are generated (without the
/// `$id` / version stamp).
pub fn schema_for<T: schemars::JsonSchema>() -> Value {
    SchemaSettings::draft2020_12()
        .into_generator()
        .into_root_schema_for::<T>()
        .to_value()
}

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
        (
            "job-status.schema.json",
            stamp("job-status.schema.json", schema_for::<JobStatus>()),
        ),
        (
            "result-fields.schema.json",
            stamp(
                "result-fields.schema.json",
                schema_for::<Vec<ResultFieldInfo>>(),
            ),
        ),
        (
            "study-fields.schema.json",
            stamp("study-fields.schema.json", schema_for::<StudyFields>()),
        ),
        (
            "exported-results.schema.json",
            stamp(
                "exported-results.schema.json",
                schema_for::<ExportedResults>(),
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
