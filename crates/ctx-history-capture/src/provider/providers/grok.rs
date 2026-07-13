use std::{
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

use chrono::{DateTime, TimeZone, Utc};
use ctx_history_core::{
    AgentType, CaptureProvider, EventRole, EventType, Fidelity, ProviderCaptureEnvelope,
    ProviderCursorCheckpoint, ProviderCursorRange, ProviderEventEnvelope, ProviderSessionEnvelope,
    ProviderSourceEnvelope, ProviderSourceTrust, SessionStatus,
    PROVIDER_CAPTURE_ENVELOPE_SCHEMA_VERSION,
};
use serde_json::{json, Value};

use crate::common::time::parse_rfc3339_utc;
use crate::provider::adapter::GrokSessionTreeAdapter;
use crate::provider::importer::provider_cursor_stream;
use crate::provider::native::{
    provider_capped_json, provider_policy_body, provider_policy_event_text, provider_value_text,
};
use crate::{
    CaptureError, ProviderAdapterContext, ProviderCaptureAdapter, ProviderImportFailure,
    ProviderNormalizationResult, Result, PROVIDER_MAX_PREVIEW_CHARS,
};

impl ProviderCaptureAdapter for GrokSessionTreeAdapter {
    fn provider(&self) -> CaptureProvider {
        CaptureProvider::Grok
    }

    fn source_format(&self) -> &str {
        "grok_session_tree"
    }

    fn normalize_path(
        &self,
        path: &Path,
        context: &ProviderAdapterContext,
    ) -> Result<ProviderNormalizationResult> {
        normalize_grok_session_tree(path, context)
    }
}

pub(crate) fn normalize_grok_session_tree(
    path: &Path,
    context: &ProviderAdapterContext,
) -> Result<ProviderNormalizationResult> {
    let mut session_dirs = Vec::new();
    collect_grok_session_dirs(path, &mut session_dirs)?;
    session_dirs.sort();
    if session_dirs.is_empty() {
        return Err(CaptureError::InvalidProviderTranscriptPath {
            path: path.to_path_buf(),
            reason: "no Grok session directories with summary.json were found under ~/.grok/sessions",
        });
    }

    let mut merged = ProviderNormalizationResult::default();
    for session_dir in session_dirs {
        let mut result = normalize_grok_session_dir(&session_dir, context)?;
        merged.summary.merge(result.summary);
        merged.captures.append(&mut result.captures);
        merged.files_touched.append(&mut result.files_touched);
    }
    Ok(merged)
}

fn collect_grok_session_dirs(root: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let meta = fs::symlink_metadata(root)?;
    if meta.file_type().is_file() {
        if root.file_name().and_then(|n| n.to_str()) == Some("summary.json") {
            if let Some(parent) = root.parent() {
                out.push(parent.to_path_buf());
            }
        }
        return Ok(());
    }
    if !meta.file_type().is_dir() {
        return Ok(());
    }
    if root.join("summary.json").is_file() {
        out.push(root.to_path_buf());
        return Ok(());
    }
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            collect_grok_session_dirs(&path, out)?;
        }
    }
    Ok(())
}

fn normalize_grok_session_dir(
    session_dir: &Path,
    context: &ProviderAdapterContext,
) -> Result<ProviderNormalizationResult> {
    let summary_path = session_dir.join("summary.json");
    let summary_raw = fs::read_to_string(&summary_path)?;
    let summary: Value = serde_json::from_str(&summary_raw).map_err(|err| {
        CaptureError::InvalidPayload(format!(
            "{}: malformed summary.json: {err}",
            summary_path.display()
        ))
    })?;

    let provider_session_id = summary
        .pointer("/info/id")
        .or_else(|| summary.get("id"))
        .and_then(Value::as_str)
        .unwrap_or("unknown-session")
        .to_owned();
    let cwd = summary
        .pointer("/info/cwd")
        .or_else(|| summary.get("cwd"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned);
    let started_at = summary
        .get("created_at")
        .and_then(Value::as_str)
        .and_then(parse_rfc3339_utc)
        .or_else(|| {
            summary
                .get("last_active_at")
                .and_then(Value::as_str)
                .and_then(parse_rfc3339_utc)
        })
        .unwrap_or(context.imported_at);
    let ended_at = summary
        .get("updated_at")
        .and_then(Value::as_str)
        .and_then(parse_rfc3339_utc);

    let chat_path = session_dir.join("chat_history.jsonl");
    let updates_path = session_dir.join("updates.jsonl");
    let event_path = if chat_path.is_file() {
        chat_path
    } else if updates_path.is_file() {
        updates_path
    } else {
        let mut result = ProviderNormalizationResult::default();
        result.summary.failed += 1;
        result.summary.failures.push(ProviderImportFailure {
            line: 0,
            error: format!(
                "{}: missing chat_history.jsonl and updates.jsonl",
                session_dir.display()
            ),
        });
        return Ok(result);
    };

    let file = File::open(&event_path)?;
    let reader = BufReader::new(file);
    let mut result = ProviderNormalizationResult::default();
    let source_format = "grok_session_tree";
    let raw_source_path = event_path.display().to_string();
    let mut line_number = 0usize;
    let mut has_real = false;

    for line in reader.lines() {
        line_number += 1;
        let line = match line {
            Ok(line) => line,
            Err(err) => {
                result.summary.failed += 1;
                result.summary.failures.push(ProviderImportFailure {
                    line: line_number,
                    error: format!("{}: {err}", event_path.display()),
                });
                continue;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = match serde_json::from_str(&line) {
            Ok(value) => value,
            Err(err) => {
                result.summary.failed += 1;
                result.summary.failures.push(ProviderImportFailure {
                    line: line_number,
                    error: format!("{}: malformed JSONL: {err}", event_path.display()),
                });
                continue;
            }
        };

        let (event_type, role, text, occurred_at) = grok_event_fields(&value, started_at);
        if matches!(event_type, EventType::Message) && !text.trim().is_empty() {
            has_real = true;
        }
        let (text, truncated, _retention) =
            provider_policy_event_text(event_type, &text, &value);
        let event_id = format!("{provider_session_id}:line:{line_number}");
        let body = provider_capped_json(
            &provider_policy_body(event_type, &value),
            PROVIDER_MAX_PREVIEW_CHARS,
        );

        result.captures.push((
            line_number,
            ProviderCaptureEnvelope {
                schema_version: PROVIDER_CAPTURE_ENVELOPE_SCHEMA_VERSION,
                provider: CaptureProvider::Grok,
                source: ProviderSourceEnvelope {
                    source_format: source_format.to_owned(),
                    machine_id: context.machine_id.clone(),
                    observed_at: context.imported_at,
                    raw_source_path: Some(raw_source_path.clone()),
                    source_root: context
                        .source_root_display()
                        .or_else(|| Some(session_dir.display().to_string())),
                    trust: ProviderSourceTrust::ProviderNative,
                    fidelity: Fidelity::Imported,
                    cursor: Some(ProviderCursorRange {
                        before: None,
                        after: Some(ProviderCursorCheckpoint {
                            stream: provider_cursor_stream(
                                CaptureProvider::Grok,
                                source_format,
                            ),
                            cursor: event_id.clone(),
                            observed_at: occurred_at,
                        }),
                    }),
                    idempotency_key: Some(format!(
                        "provider-source:grok:{source_format}:{provider_session_id}"
                    )),
                    metadata: json!({
                        "adapter": source_format,
                        "session_dir": session_dir.display().to_string(),
                        "summary_title": summary.get("generated_title").or_else(|| summary.get("session_summary")),
                    }),
                },
                session: ProviderSessionEnvelope {
                    provider_session_id: provider_session_id.clone(),
                    parent_provider_session_id: None,
                    root_provider_session_id: None,
                    external_agent_id: summary
                        .get("agent_name")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    agent_type: AgentType::Primary,
                    role_hint: Some("primary".to_owned()),
                    is_primary: true,
                    status: SessionStatus::Imported,
                    started_at,
                    ended_at,
                    cwd: cwd.clone(),
                    fidelity: Fidelity::Imported,
                    idempotency_key: Some(format!(
                        "provider-session:grok:{provider_session_id}"
                    )),
                    artifacts: Vec::new(),
                    metadata: json!({
                        "source_format": source_format,
                        "model": summary.get("current_model_id"),
                        "title": summary.get("generated_title").or_else(|| summary.get("session_summary")),
                        "summary": provider_capped_json(&summary, PROVIDER_MAX_PREVIEW_CHARS),
                    }),
                },
                event: Some(ProviderEventEnvelope {
                    provider_event_index: (line_number - 1) as u64,
                    provider_event_hash: Some(event_id.clone()),
                    cursor: Some(event_id.clone()),
                    event_type,
                    role: Some(role),
                    occurred_at,
                    fidelity: Fidelity::Imported,
                    idempotency_key: Some(format!(
                        "provider-event:grok:{source_format}:{event_id}"
                    )),
                    artifacts: Vec::new(),
                    payload: json!({
                        "entry_type": value.get("type").or_else(|| value.get("method")),
                        "event_id": event_id,
                        "text": text,
                        "truncated": truncated,
                        "body": body,
                    }),
                    metadata: json!({
                        "source_format": source_format,
                    }),
                }),
            },
        ));
    }

    if !has_real {
        result.summary.skipped += 1;
        result.summary.skipped_events += result.captures.len();
        result.captures.clear();
    }

    Ok(result)
}

fn grok_event_fields(
    value: &Value,
    fallback: DateTime<Utc>,
) -> (EventType, EventRole, String, DateTime<Utc>) {
    // chat_history.jsonl: {type: system|user|assistant|tool..., content: ...}
    if let Some(kind) = value.get("type").and_then(Value::as_str) {
        let role = match kind {
            "user" => EventRole::User,
            "assistant" => EventRole::Assistant,
            "system" => EventRole::System,
            "tool" | "tool_result" => EventRole::Tool,
            _ => EventRole::Unknown,
        };
        let event_type = match kind {
            "user" | "assistant" => EventType::Message,
            "tool" | "function_call" => EventType::ToolCall,
            "tool_result" => EventType::ToolOutput,
            "system" => EventType::Notice,
            _ => EventType::Notice,
        };
        let text = value
            .get("content")
            .and_then(provider_value_text)
            .unwrap_or_default();
        let occurred_at = value
            .get("timestamp")
            .and_then(|ts| match ts {
                Value::String(s) => parse_rfc3339_utc(s),
                Value::Number(n) => n
                    .as_i64()
                    .and_then(|secs| Utc.timestamp_opt(secs, 0).single()),
                _ => None,
            })
            .unwrap_or(fallback);
        return (event_type, role, text, occurred_at);
    }

    // updates.jsonl ACP stream
    let method = value.get("method").and_then(Value::as_str).unwrap_or("");
    let occurred_at = value
        .get("timestamp")
        .and_then(Value::as_i64)
        .and_then(|secs| Utc.timestamp_opt(secs, 0).single())
        .unwrap_or(fallback);
    let update = value.pointer("/params/update");
    let session_update = update
        .and_then(|u| u.get("sessionUpdate"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let text = update
        .and_then(|u| {
            u.pointer("/message/content")
                .or_else(|| u.get("content"))
                .or_else(|| u.get("text"))
                .and_then(provider_value_text)
        })
        .unwrap_or_else(|| method.to_owned());
    let (event_type, role) = match session_update {
        "agent_message_chunk" | "user_message_chunk" | "message" => {
            let role = if session_update.starts_with("user") {
                EventRole::User
            } else {
                EventRole::Assistant
            };
            (EventType::Message, role)
        }
        "tool_call" | "tool_call_update" => (EventType::ToolCall, EventRole::Assistant),
        _ => (EventType::Notice, EventRole::System),
    };
    (event_type, role, text, occurred_at)
}
