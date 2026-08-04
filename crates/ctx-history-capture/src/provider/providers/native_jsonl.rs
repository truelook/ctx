use std::{
    collections::BTreeMap,
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
};

use chrono::{DateTime, FixedOffset, NaiveDate, TimeZone, Utc};
use ctx_history_core::{
    AgentType, CaptureProvider, EventRole, EventType, Fidelity, ProviderCaptureEnvelope,
    ProviderCursorCheckpoint, ProviderCursorRange, ProviderEventEnvelope, ProviderSessionEnvelope,
    ProviderSourceEnvelope, ProviderSourceTrust, SessionStatus,
    PROVIDER_CAPTURE_ENVELOPE_SCHEMA_VERSION,
};
use serde_json::{json, Value};

use crate::common::io::{
    collect_jsonl_paths, ensure_regular_provider_transcript_file,
    read_provider_jsonl_record_or_skip_oversized,
};
use crate::common::time::parse_rfc3339_utc;
use crate::provider::file_touches::provider_file_touches_from_raw_value;
use crate::provider::importer::provider_cursor_stream;
use crate::provider::native::{
    antigravity_tool_call_text, provider_capped_json, provider_capped_json_value,
    provider_policy_body, provider_policy_event_text, provider_role, provider_value_text,
};
use crate::{
    CaptureError, ProviderAdapterContext, ProviderImportFailure, ProviderNormalizationResult,
    Result, PROVIDER_MAX_PREVIEW_CHARS,
};

mod windsurf;

pub(crate) use windsurf::{windsurf_event_body, windsurf_event_text};

pub(crate) fn normalize_jsonl_tree(
    path: &Path,
    context: &ProviderAdapterContext,
    provider: CaptureProvider,
    source_format: &'static str,
) -> Result<ProviderNormalizationResult> {
    let mut paths = Vec::new();
    collect_jsonl_paths(path, &mut paths)?;
    paths.retain(|path| provider_jsonl_path_is_native(provider, path));
    if provider == CaptureProvider::Antigravity {
        paths = antigravity_preferred_transcript_paths(paths);
    }
    paths.sort();
    if paths.is_empty() {
        return Err(CaptureError::InvalidProviderTranscriptPath {
            path: path.to_path_buf(),
            reason: native_jsonl_missing_reason(provider),
        });
    }

    let mut merged = ProviderNormalizationResult::default();
    for path in paths {
        let mut result =
            normalize_native_jsonl_session_file(&path, context, provider, source_format)?;
        merged.summary.merge(result.summary);
        merged.captures.append(&mut result.captures);
        merged.files_touched.append(&mut result.files_touched);
    }
    Ok(merged)
}

pub(crate) fn native_jsonl_missing_reason(provider: CaptureProvider) -> &'static str {
    match provider {
        CaptureProvider::Pi => "no Pi session JSONL files found",
        CaptureProvider::Antigravity => {
            "no Antigravity transcript JSONL files found under brain/*/.system_generated/logs"
        }
        CaptureProvider::Gemini => "no Gemini CLI chat JSONL transcripts found under chats",
        CaptureProvider::Tabnine => "no Tabnine CLI chat JSONL transcripts found under chats",
        CaptureProvider::Cursor => {
            "no Cursor agent transcript JSONL files found under projects/*/agent-transcripts"
        }
        CaptureProvider::Windsurf => {
            "no Windsurf Cascade hook transcript JSONL files found under ~/.windsurf/transcripts"
        }
        CaptureProvider::Qoder => {
            "no Qoder transcript JSONL files found under ~/.qoder/projects/*/transcript"
        }
        CaptureProvider::CopilotCli => "no Copilot CLI session events.jsonl transcripts found",
        CaptureProvider::FactoryAiDroid => "no Factory AI Droid session JSONL transcripts found",
        CaptureProvider::QwenCode => "no Qwen Code chat JSONL transcripts found under chats",
        CaptureProvider::KimiCodeCli => "no Kimi Code CLI wire.jsonl transcripts found",
        CaptureProvider::MistralVibe => {
            "no Mistral Vibe meta.json/messages.jsonl session directories found"
        }
        CaptureProvider::Mux => "no Mux chat.jsonl or partial.json session files found",
        _ => "no native provider JSONL transcripts found",
    }
}

pub(crate) fn provider_jsonl_path_is_native(provider: CaptureProvider, path: &Path) -> bool {
    match provider {
        CaptureProvider::Antigravity => {
            matches!(
                path.file_name().and_then(|name| name.to_str()),
                Some("transcript_full.jsonl" | "transcript.jsonl")
            )
        }
        CaptureProvider::Gemini | CaptureProvider::Tabnine => path
            .components()
            .any(|component| component.as_os_str() == "chats"),
        CaptureProvider::Cursor => path
            .components()
            .any(|component| component.as_os_str() == "agent-transcripts"),
        CaptureProvider::Windsurf => path.extension().and_then(|ext| ext.to_str()) == Some("jsonl"),
        CaptureProvider::Qoder => {
            path.extension().and_then(|ext| ext.to_str()) == Some("jsonl")
                && path
                    .components()
                    .any(|component| component.as_os_str() == "transcript")
        }
        CaptureProvider::CopilotCli => {
            path.file_name().and_then(|name| name.to_str()) == Some("events.jsonl")
        }
        CaptureProvider::QwenCode => path
            .components()
            .any(|component| component.as_os_str() == "chats"),
        CaptureProvider::KimiCodeCli => {
            path.file_name().and_then(|name| name.to_str()) == Some("wire.jsonl")
                && path
                    .components()
                    .any(|component| component.as_os_str() == "agents")
        }
        _ => true,
    }
}

pub(crate) fn antigravity_preferred_transcript_paths(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut by_session: BTreeMap<String, PathBuf> = BTreeMap::new();
    for path in paths {
        let session =
            antigravity_session_id_from_path(&path).unwrap_or_else(|| path.display().to_string());
        let prefer_new =
            path.file_name().and_then(|name| name.to_str()) == Some("transcript_full.jsonl");
        let replace = by_session
            .get(&session)
            .map(|current| {
                prefer_new
                    && current.file_name().and_then(|name| name.to_str())
                        != Some("transcript_full.jsonl")
            })
            .unwrap_or(true);
        if replace {
            by_session.insert(session, path);
        }
    }
    by_session.into_values().collect()
}

pub(crate) fn normalize_native_jsonl_session_file(
    path: &Path,
    context: &ProviderAdapterContext,
    provider: CaptureProvider,
    source_format: &'static str,
) -> Result<ProviderNormalizationResult> {
    ensure_regular_provider_transcript_file(path)?;
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut result = ProviderNormalizationResult::default();
    let mut rows = Vec::new();
    let mut line = Vec::new();
    let mut line_number = 0usize;

    while read_provider_jsonl_record_or_skip_oversized(
        &mut reader,
        &mut line,
        &mut line_number,
        &mut result.summary,
    )? {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let value: Value = match serde_json::from_slice(&line) {
            Ok(value) => value,
            Err(err) => {
                result.summary.failed += 1;
                result.summary.failures.push(ProviderImportFailure {
                    line: line_number,
                    error: native_jsonl_file_failure(path, format!("malformed JSONL: {err}")),
                });
                continue;
            }
        };
        rows.push((line_number, value));
    }

    let header_index = if provider == CaptureProvider::Antigravity {
        if rows.is_empty() {
            if result.summary.failed == 0 {
                result.summary.failed += 1;
                result.summary.failures.push(ProviderImportFailure {
                    line: 0,
                    error: native_jsonl_file_failure(path, native_jsonl_missing_reason(provider)),
                });
            }
            return Ok(result);
        }
        0
    } else if provider == CaptureProvider::Windsurf {
        if rows.is_empty() {
            return Err(CaptureError::InvalidProviderTranscriptPath {
                path: path.to_path_buf(),
                reason: native_jsonl_missing_reason(provider),
            });
        }
        0
    } else {
        if rows.is_empty() {
            if result.summary.failed == 0 {
                result.summary.failed += 1;
                result.summary.failures.push(ProviderImportFailure {
                    line: 0,
                    error: native_jsonl_missing_reason(provider).to_owned(),
                });
            }
            return Ok(result);
        }
        let Some(header_index) = rows
            .iter()
            .position(|(_, value)| native_jsonl_header_session_id(provider, value).is_some())
        else {
            if let Some((line_number, _)) = rows.first() {
                result.summary.failed += 1;
                result.summary.failures.push(ProviderImportFailure {
                    line: *line_number,
                    error: "no importable native JSONL session header".to_owned(),
                });
                return Ok(result);
            }
            return Err(CaptureError::InvalidProviderTranscriptPath {
                path: path.to_path_buf(),
                reason: native_jsonl_missing_reason(provider),
            });
        };
        header_index
    };

    let header = rows[header_index].1.clone();
    let native_session_id = match provider {
        CaptureProvider::Antigravity => {
            antigravity_session_id_from_path(path).unwrap_or_else(|| "unknown-session".to_owned())
        }
        CaptureProvider::Windsurf => {
            windsurf_session_id_from_path(path).unwrap_or_else(|| "unknown-session".to_owned())
        }
        _ => native_jsonl_header_session_id(provider, &header)
            .unwrap_or_else(|| "unknown-session".to_owned()),
    };
    let (provider_session_id, parent_provider_session_id, external_agent_id, agent_type) =
        native_jsonl_path_session(provider, path, &header, &native_session_id);
    // Prefer real provider clocks over import wall-clock.
    // session_start / meta rows often lack timestamps (Factory, etc.); scan
    // message rows, then file mtime — never stamp the whole session as "now"
    // just because the header was metadata-only.
    let started_at = {
        let mut candidates: Vec<DateTime<Utc>> = Vec::new();
        if let Some(ts) = native_jsonl_timestamp(&header)
            .or_else(|| native_jsonl_header_start_time(provider, &header))
        {
            candidates.push(ts);
        }
        if provider == CaptureProvider::Cursor {
            if let Some(ts) = cursor_timestamp_from_value(&header) {
                candidates.push(ts);
            }
        }
        for (_, value) in &rows {
            if let Some(ts) = native_jsonl_timestamp(value) {
                candidates.push(ts);
            }
            if provider == CaptureProvider::Cursor {
                if let Some(ts) = cursor_timestamp_from_value(value) {
                    candidates.push(ts);
                }
            }
        }
        let from_messages = candidates.into_iter().min();
        from_messages
            .or_else(|| path_mtime_utc(path))
            .unwrap_or(context.imported_at)
    };
    let cwd = native_jsonl_header_cwd(provider, &header).or_else(|| {
        (provider == CaptureProvider::Cursor)
            .then(|| cursor_cwd_from_path(path))
            .flatten()
    });
    let is_subagent = parent_provider_session_id.is_some() || agent_type == AgentType::Subagent;
    let raw_source_path = path.display().to_string();

    for (line_number, value) in rows {
        let occurred_at = native_jsonl_timestamp(&value)
            .or_else(|| {
                (provider == CaptureProvider::Cursor)
                    .then(|| cursor_timestamp_from_value(&value))
                    .flatten()
            })
            .unwrap_or(started_at);
        let event = native_jsonl_event(provider, source_format, &value, line_number, occurred_at);
        if let Some(event) = &event {
            result
                .files_touched
                .extend(provider_file_touches_from_raw_value(
                    provider,
                    &provider_session_id,
                    source_format,
                    Some(raw_source_path.as_str()),
                    &value,
                    event,
                    line_number,
                ));
        }
        result.captures.push((
            line_number,
            ProviderCaptureEnvelope {
                schema_version: PROVIDER_CAPTURE_ENVELOPE_SCHEMA_VERSION,
                provider,
                source: ProviderSourceEnvelope {
                    source_format: source_format.to_owned(),
                    machine_id: context.machine_id.clone(),
                    observed_at: context.imported_at,
                    raw_source_path: Some(raw_source_path.clone()),
                    source_root: context
                        .source_root_display()
                        .or_else(|| Some(raw_source_path.clone())),
                    trust: ProviderSourceTrust::ProviderNative,
                    fidelity: Fidelity::Imported,
                    cursor: Some(ProviderCursorRange {
                        before: None,
                        after: Some(ProviderCursorCheckpoint {
                            stream: provider_cursor_stream(provider, source_format),
                            cursor: format!("{}:line:{line_number}", path.display()),
                            observed_at: occurred_at,
                        }),
                    }),
                    idempotency_key: Some(format!(
                        "provider-source:{}:{source_format}:{provider_session_id}",
                        provider.as_str()
                    )),
                    metadata: json!({
                        "adapter": source_format,
                        "native_session_id": native_session_id,
                        "source_path": raw_source_path.clone(),
                    }),
                },
                session: ProviderSessionEnvelope {
                    provider_session_id: provider_session_id.clone(),
                    parent_provider_session_id: parent_provider_session_id.clone(),
                    root_provider_session_id: parent_provider_session_id.clone(),
                    external_agent_id: external_agent_id.clone(),
                    agent_type,
                    role_hint: Some(if is_subagent { "subagent" } else { "primary" }.to_owned()),
                    is_primary: !is_subagent,
                    status: native_jsonl_session_status(provider, &header),
                    started_at,
                    ended_at: None,
                    cwd: cwd.clone(),
                    fidelity: Fidelity::Imported,
                    idempotency_key: Some(format!(
                        "provider-session:{}:{provider_session_id}",
                        provider.as_str()
                    )),
                    artifacts: Vec::new(),
                    metadata: native_jsonl_session_metadata(provider, source_format, &header, path),
                },
                event,
            },
        ));
    }

    Ok(result)
}

fn native_jsonl_file_failure(path: &Path, reason: impl AsRef<str>) -> String {
    format!("{}: {}", path.display(), reason.as_ref())
}

pub(crate) fn native_jsonl_header_session_id(
    provider: CaptureProvider,
    value: &Value,
) -> Option<String> {
    match provider {
        CaptureProvider::Gemini | CaptureProvider::Tabnine => {
            value.get("sessionId").and_then(Value::as_str)
        }
        CaptureProvider::FactoryAiDroid => (value.get("type").and_then(Value::as_str)
            == Some("session_start"))
        .then(|| {
            value
                .get("sessionId")
                .or_else(|| value.get("id"))
                .and_then(Value::as_str)
        })
        .flatten(),
        CaptureProvider::CopilotCli => (value.get("type").and_then(Value::as_str)
            == Some("session.start"))
        .then(|| value.pointer("/data/sessionId").and_then(Value::as_str))
        .flatten(),
        CaptureProvider::QwenCode => value.get("sessionId").and_then(Value::as_str),
        CaptureProvider::Qoder => value.get("sessionId").and_then(Value::as_str),
        CaptureProvider::Cursor => (value.get("role").is_some()
            || value.get("event").is_some()
            || value.get("message").is_some())
        .then_some("cursor-path-session"),
        _ => None,
    }
    .filter(|id| !id.trim().is_empty())
    .map(str::to_owned)
}

pub(crate) fn native_jsonl_header_start_time(
    provider: CaptureProvider,
    value: &Value,
) -> Option<DateTime<Utc>> {
    match provider {
        CaptureProvider::Antigravity => value.get("created_at").and_then(Value::as_str),
        CaptureProvider::Gemini | CaptureProvider::Tabnine => {
            value.get("startTime").and_then(Value::as_str)
        }
        CaptureProvider::CopilotCli => value.pointer("/data/startTime").and_then(Value::as_str),
        _ => None,
    }
    .and_then(parse_rfc3339_utc)
}

pub(crate) fn native_jsonl_header_cwd(provider: CaptureProvider, value: &Value) -> Option<String> {
    match provider {
        CaptureProvider::Gemini | CaptureProvider::Tabnine => value
            .get("directories")
            .and_then(Value::as_array)
            .and_then(|dirs| dirs.first())
            .and_then(Value::as_str),
        CaptureProvider::FactoryAiDroid => value.get("cwd").and_then(Value::as_str),
        CaptureProvider::CopilotCli => value.pointer("/data/context/cwd").and_then(Value::as_str),
        CaptureProvider::QwenCode => value.get("cwd").and_then(Value::as_str),
        CaptureProvider::Qoder => value.get("cwd").and_then(Value::as_str),
        _ => None,
    }
    .filter(|cwd| !cwd.trim().is_empty())
    .map(str::to_owned)
}

pub(crate) fn native_jsonl_path_session(
    provider: CaptureProvider,
    path: &Path,
    header: &Value,
    native_session_id: &str,
) -> (String, Option<String>, Option<String>, AgentType) {
    match provider {
        CaptureProvider::Gemini | CaptureProvider::Tabnine => {
            let parent = path
                .parent()
                .and_then(Path::file_name)
                .and_then(|name| name.to_str());
            if parent.is_some_and(|name| name != "chats") {
                return (
                    native_session_id.to_owned(),
                    parent.map(str::to_owned),
                    None,
                    AgentType::Subagent,
                );
            }
            (native_session_id.to_owned(), None, None, AgentType::Primary)
        }
        CaptureProvider::FactoryAiDroid => {
            let parent = header
                .get("parent")
                .or_else(|| header.get("callingSessionId"))
                .and_then(Value::as_str)
                .filter(|id| !id.trim().is_empty())
                .map(str::to_owned);
            let agent_type = if parent.is_some()
                || header.get("decompSessionType").and_then(Value::as_str) == Some("worker")
            {
                AgentType::Subagent
            } else {
                AgentType::Primary
            };
            (
                native_session_id.to_owned(),
                parent,
                header
                    .get("decompMissionId")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                agent_type,
            )
        }
        CaptureProvider::Cursor => {
            let is_subagent = path
                .components()
                .any(|component| component.as_os_str() == "subagents");
            if is_subagent {
                let session = path
                    .file_stem()
                    .and_then(|name| name.to_str())
                    .unwrap_or(native_session_id)
                    .to_owned();
                let parent = path
                    .parent() // .../subagents
                    .and_then(Path::parent) // .../<parent-session>
                    .and_then(Path::file_name)
                    .and_then(|name| name.to_str())
                    .map(str::to_owned);
                (session, parent, None, AgentType::Subagent)
            } else {
                let session = path
                    .parent()
                    .and_then(Path::file_name)
                    .and_then(|name| name.to_str())
                    .unwrap_or(native_session_id)
                    .to_owned();
                (session, None, None, AgentType::Primary)
            }
        }
        _ => (native_session_id.to_owned(), None, None, AgentType::Primary),
    }
}

pub(crate) fn antigravity_session_id_from_path(path: &Path) -> Option<String> {
    let components: Vec<String> = path
        .components()
        .filter_map(|component| component.as_os_str().to_str().map(str::to_owned))
        .collect();
    components
        .windows(2)
        .find_map(|window| {
            (window[0] == "brain" && !window[1].trim().is_empty()).then(|| window[1].clone())
        })
        .or_else(|| {
            components.windows(2).find_map(|window| {
                (window[1] == ".system_generated" && !window[0].trim().is_empty())
                    .then(|| window[0].clone())
            })
        })
        .or_else(|| {
            path.file_stem()
                .and_then(|stem| stem.to_str())
                .filter(|stem| !stem.trim().is_empty())
                .map(str::to_owned)
        })
}

pub(crate) fn windsurf_session_id_from_path(path: &Path) -> Option<String> {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.trim().is_empty())
        .map(str::to_owned)
}

pub(crate) fn native_jsonl_timestamp(value: &Value) -> Option<DateTime<Utc>> {
    value
        .get("timestamp")
        .and_then(Value::as_str)
        .and_then(parse_rfc3339_utc)
        .or_else(|| {
            value
                .get("created_at")
                .and_then(Value::as_str)
                .and_then(parse_rfc3339_utc)
        })
        .or_else(|| {
            value
                .pointer("/time/created")
                .and_then(Value::as_i64)
                .and_then(DateTime::<Utc>::from_timestamp_millis)
        })
}

pub(crate) fn native_jsonl_session_status(
    provider: CaptureProvider,
    header: &Value,
) -> SessionStatus {
    if provider == CaptureProvider::CopilotCli
        && header.get("type").and_then(Value::as_str) == Some("abort")
    {
        SessionStatus::Interrupted
    } else {
        SessionStatus::Imported
    }
}

pub(crate) fn native_jsonl_session_metadata(
    provider: CaptureProvider,
    source_format: &str,
    header: &Value,
    path: &Path,
) -> Value {
    json!({
        "source_format": source_format,
        "provider": provider.as_str(),
        "source_path": path.display().to_string(),
        "header": provider_capped_json(header, PROVIDER_MAX_PREVIEW_CHARS),
    })
}

pub(crate) fn native_jsonl_event(
    provider: CaptureProvider,
    source_format: &str,
    value: &Value,
    line_number: usize,
    occurred_at: DateTime<Utc>,
) -> Option<ProviderEventEnvelope> {
    let event_type = native_jsonl_event_type(provider, value);
    let entry_type = native_jsonl_entry_type(provider, value);
    let role = native_jsonl_role(provider, value);
    let text = native_jsonl_event_text(provider, value, event_type, &entry_type);
    let body_value = if provider == CaptureProvider::Windsurf {
        windsurf_event_body(value)
    } else {
        value.clone()
    };
    let (text, truncated, retention) = provider_policy_event_text(event_type, &text, &body_value);
    let event_id = native_jsonl_event_id(provider, value, line_number);
    let tool_calls = if provider == CaptureProvider::Antigravity {
        value.get("tool_calls").map(|calls| {
            provider_capped_json_value(
                &provider_policy_body(EventType::ToolCall, calls),
                PROVIDER_MAX_PREVIEW_CHARS,
            )
        })
    } else {
        None
    };
    let body = provider_capped_json(
        &provider_policy_body(event_type, &body_value),
        PROVIDER_MAX_PREVIEW_CHARS,
    );

    Some(ProviderEventEnvelope {
        provider_event_index: (line_number - 1) as u64,
        provider_event_hash: Some(event_id.clone()),
        cursor: Some(event_id.clone()),
        event_type,
        role: Some(role),
        occurred_at,
        fidelity: Fidelity::Imported,
        idempotency_key: Some(format!(
            "provider-event:{}:{source_format}:{event_id}",
            provider.as_str()
        )),
        artifacts: Vec::new(),
        payload: json!({
            "entry_type": entry_type,
            "event_id": event_id,
            "native_step_index": value.get("step_index").and_then(Value::as_u64),
            "text": text,
            "truncated": truncated,
            "tool_calls": tool_calls,
            "body": body,
            "content_retention": retention.as_str(),
        }),
        metadata: json!({
            "source": source_format,
            "source_format": source_format,
            "line": line_number,
            "entry_type": entry_type,
            "status": value.get("status").and_then(Value::as_str),
            "model": native_jsonl_model(provider, value),
            "tokens": native_jsonl_tokens(provider, value),
        }),
    })
}

pub(crate) fn native_jsonl_event_id(
    provider: CaptureProvider,
    value: &Value,
    line_number: usize,
) -> String {
    if provider == CaptureProvider::Antigravity {
        if let Some(step_index) = value.get("step_index").and_then(Value::as_u64) {
            return format!("step-{step_index}");
        }
    }
    value
        .get("id")
        .or_else(|| value.get("uuid"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| format!("line-{line_number}"))
}

pub(crate) fn native_jsonl_entry_type(provider: CaptureProvider, value: &Value) -> String {
    match provider {
        CaptureProvider::Antigravity => value
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("unknown"),
        CaptureProvider::Gemini | CaptureProvider::Tabnine => {
            if value.get("$set").is_some() {
                "$set"
            } else if value.get("$rewindTo").is_some() {
                "$rewindTo"
            } else {
                value
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
            }
        }
        _ => value
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("unknown"),
    }
    .to_owned()
}

pub(crate) fn native_jsonl_event_type(provider: CaptureProvider, value: &Value) -> EventType {
    match provider {
        CaptureProvider::Antigravity => match value.get("type").and_then(Value::as_str) {
            Some("USER_INPUT" | "CONVERSATION_HISTORY") => EventType::Message,
            Some("PLANNER_RESPONSE") => {
                if value.get("tool_calls").is_some() {
                    EventType::ToolCall
                } else {
                    EventType::Message
                }
            }
            Some("CODE_ACTION") => EventType::ToolCall,
            Some("CHECKPOINT") => EventType::Summary,
            Some("SYSTEM_MESSAGE") => EventType::Notice,
            _ => EventType::Notice,
        },
        CaptureProvider::Gemini | CaptureProvider::Tabnine => {
            if value.get("$set").is_some() || value.get("$rewindTo").is_some() {
                EventType::Notice
            } else if value.get("toolCalls").is_some() {
                if gemini_tool_calls_have_result(value) {
                    EventType::ToolOutput
                } else {
                    EventType::ToolCall
                }
            } else {
                match value.get("type").and_then(Value::as_str) {
                    Some("user" | "gemini" | "tabnine") => EventType::Message,
                    _ => EventType::Notice,
                }
            }
        }
        CaptureProvider::FactoryAiDroid => match value.get("type").and_then(Value::as_str) {
            Some("message") if droid_content_has(value, "tool_use") => EventType::ToolCall,
            Some("message") if droid_content_has(value, "tool_result") => EventType::ToolOutput,
            Some("message") => EventType::Message,
            Some("compaction_state") => EventType::Summary,
            Some("todo_state" | "session_start") => EventType::Notice,
            _ => EventType::Notice,
        },
        CaptureProvider::CopilotCli => match value.get("type").and_then(Value::as_str) {
            Some("user.message" | "assistant.message") => EventType::Message,
            Some("tool.execution_start") => EventType::ToolCall,
            Some("tool.execution_complete") => EventType::ToolOutput,
            Some("session.truncation") => EventType::Summary,
            Some("abort") => EventType::Notice,
            _ => EventType::Notice,
        },
        CaptureProvider::Cursor => {
            if native_jsonl_content_has(value, "tool_result") {
                EventType::ToolOutput
            } else if native_jsonl_content_has(value, "tool_use") {
                EventType::ToolCall
            } else {
                match value
                    .get("event")
                    .or_else(|| value.get("type"))
                    .or_else(|| value.get("role"))
                    .and_then(Value::as_str)
                {
                    Some("turn_ended" | "summary") => EventType::Summary,
                    Some("user" | "assistant") => EventType::Message,
                    _ => EventType::Notice,
                }
            }
        }
        CaptureProvider::Windsurf => match value.get("type").and_then(Value::as_str) {
            Some("user_input" | "planner_response") => EventType::Message,
            Some("code_action") => EventType::ToolCall,
            Some("summary" | "checkpoint") => EventType::Summary,
            _ => EventType::Notice,
        },
        CaptureProvider::Qoder => match value.get("type").and_then(Value::as_str) {
            Some("assistant") if native_jsonl_content_has(value, "tool_use") => EventType::ToolCall,
            Some("user") if native_jsonl_content_has(value, "tool_result") => EventType::ToolOutput,
            Some("user" | "assistant") => EventType::Message,
            Some("progress") => EventType::Notice,
            Some("session_meta") => EventType::Notice,
            _ if value.get("toolUseResult").is_some() => EventType::ToolOutput,
            _ => EventType::Notice,
        },
        CaptureProvider::QwenCode => match value.get("type").and_then(Value::as_str) {
            Some("user" | "assistant") if native_jsonl_content_has(value, "tool_use") => {
                EventType::ToolCall
            }
            Some("tool_result") => EventType::ToolOutput,
            Some("user" | "assistant") => EventType::Message,
            Some("system") => EventType::Notice,
            _ if value.get("toolCallResult").is_some() => EventType::ToolOutput,
            _ => EventType::Notice,
        },
        _ => EventType::Notice,
    }
}

pub(crate) fn native_jsonl_role(provider: CaptureProvider, value: &Value) -> EventRole {
    match provider {
        CaptureProvider::Antigravity => match value.get("source").and_then(Value::as_str) {
            Some("user") => EventRole::User,
            Some("planner" | "agent" | "assistant") => EventRole::Assistant,
            Some("tool" | "executor") => EventRole::Tool,
            Some("system") => EventRole::System,
            _ => match value.get("type").and_then(Value::as_str) {
                Some("USER_INPUT") => EventRole::User,
                Some("SYSTEM_MESSAGE" | "CHECKPOINT") => EventRole::System,
                _ => EventRole::Assistant,
            },
        },
        CaptureProvider::Gemini | CaptureProvider::Tabnine => {
            match value.get("type").and_then(Value::as_str) {
                Some("user") => EventRole::User,
                Some("gemini" | "tabnine") => EventRole::Assistant,
                _ => EventRole::System,
            }
        }
        CaptureProvider::FactoryAiDroid => provider_role(
            value
                .get("role")
                .or_else(|| value.pointer("/message/role"))
                .and_then(Value::as_str),
        ),
        CaptureProvider::CopilotCli => match value.get("type").and_then(Value::as_str) {
            Some("user.message") => EventRole::User,
            Some("assistant.message") => EventRole::Assistant,
            Some("tool.execution_start" | "tool.execution_complete") => EventRole::Tool,
            _ => EventRole::System,
        },
        CaptureProvider::Cursor => provider_role(
            value
                .get("role")
                .or_else(|| value.pointer("/message/role"))
                .and_then(Value::as_str),
        ),
        CaptureProvider::Windsurf => match value.get("type").and_then(Value::as_str) {
            Some("user_input") => EventRole::User,
            Some("planner_response") => EventRole::Assistant,
            Some("code_action") => EventRole::Tool,
            _ => EventRole::Unknown,
        },
        CaptureProvider::Qoder => provider_role(
            value
                .pointer("/message/role")
                .or_else(|| value.get("type"))
                .and_then(Value::as_str),
        ),
        CaptureProvider::QwenCode => provider_role(
            value
                .pointer("/message/role")
                .or_else(|| value.get("type"))
                .and_then(Value::as_str),
        ),
        _ => EventRole::Unknown,
    }
}

pub(crate) fn native_jsonl_event_text(
    provider: CaptureProvider,
    value: &Value,
    event_type: EventType,
    entry_type: &str,
) -> String {
    match provider {
        CaptureProvider::Antigravity => value
            .get("content")
            .and_then(provider_value_text)
            .map(|content| {
                value
                    .get("tool_calls")
                    .and_then(antigravity_tool_call_text)
                    .map(|tools| format!("{content}\n{tools}"))
                    .unwrap_or(content)
            })
            .or_else(|| value.get("thinking").and_then(provider_value_text))
            .or_else(|| value.get("tool_calls").and_then(antigravity_tool_call_text))
            .unwrap_or_default(),
        CaptureProvider::Gemini | CaptureProvider::Tabnine => value
            .get("content")
            .and_then(provider_value_text)
            .or_else(|| value.get("toolCalls").and_then(provider_value_text))
            .or_else(|| value.get("$set").and_then(provider_value_text))
            .or_else(|| {
                value
                    .get("$rewindTo")
                    .and_then(Value::as_str)
                    .map(|id| format!("rewind to {id}"))
            })
            .unwrap_or_default(),
        CaptureProvider::FactoryAiDroid => value
            .get("content")
            .or_else(|| value.pointer("/message/content"))
            .and_then(provider_value_text)
            .or_else(|| {
                value
                    .get("summary")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .or_else(|| value.get("items").and_then(provider_value_text))
            .unwrap_or_default(),
        CaptureProvider::CopilotCli => value
            .pointer("/data/content")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| {
                value
                    .pointer("/data/result/content")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .or_else(|| {
                value
                    .pointer("/data/error/message")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .or_else(|| {
                value
                    .pointer("/data/toolName")
                    .and_then(Value::as_str)
                    .map(|tool| format!("tool {tool}"))
            })
            .unwrap_or_default(),
        CaptureProvider::Cursor => value
            .pointer("/message/content")
            .or_else(|| value.get("content"))
            .and_then(provider_value_text)
            .or_else(|| value.get("text").and_then(Value::as_str).map(str::to_owned))
            .unwrap_or_default(),
        CaptureProvider::Windsurf => windsurf_event_text(value, entry_type),
        CaptureProvider::Qoder => {
            let primary = if event_type == EventType::ToolOutput {
                value
                    .get("toolUseResult")
                    .or_else(|| value.pointer("/message/content"))
            } else {
                value
                    .pointer("/message/content")
                    .or_else(|| value.get("toolUseResult"))
            };
            primary
                .or_else(|| value.pointer("/data/content"))
                .and_then(provider_value_text)
                .unwrap_or_default()
        }
        CaptureProvider::QwenCode => value
            .pointer("/message/content")
            .or_else(|| value.get("message"))
            .and_then(provider_value_text)
            .or_else(|| value.get("toolCallResult").and_then(provider_value_text))
            .or_else(|| value.get("content").and_then(provider_value_text))
            .unwrap_or_default(),
        _ => String::new(),
    }
}

pub(crate) fn native_jsonl_model(provider: CaptureProvider, value: &Value) -> Option<Value> {
    match provider {
        CaptureProvider::Antigravity => value.get("model").cloned(),
        CaptureProvider::Gemini | CaptureProvider::Tabnine => value.get("model").cloned(),
        CaptureProvider::FactoryAiDroid => value
            .get("model")
            .cloned()
            .or_else(|| value.pointer("/message/model").cloned())
            .or_else(|| value.pointer("/metadata/model").cloned()),
        CaptureProvider::CopilotCli => value.pointer("/data/selectedModel").cloned(),
        CaptureProvider::QwenCode => value
            .get("model")
            .cloned()
            .or_else(|| value.pointer("/message/model").cloned()),
        CaptureProvider::Qoder => value
            .get("model")
            .cloned()
            .or_else(|| value.pointer("/message/model").cloned()),
        _ => None,
    }
}

pub(crate) fn native_jsonl_tokens(_provider: CaptureProvider, value: &Value) -> Option<Value> {
    value
        .get("tokens")
        .or_else(|| value.get("usageMetadata"))
        .cloned()
}

pub(crate) fn gemini_tool_calls_have_result(value: &Value) -> bool {
    value
        .get("toolCalls")
        .and_then(Value::as_array)
        .map(|calls| calls.iter().any(|call| call.get("result").is_some()))
        .unwrap_or(false)
}

pub(crate) fn droid_content_has(value: &Value, expected: &str) -> bool {
    value
        .get("content")
        .or_else(|| value.pointer("/message/content"))
        .and_then(Value::as_array)
        .map(|blocks| {
            blocks
                .iter()
                .any(|block| block.get("type").and_then(Value::as_str) == Some(expected))
        })
        .unwrap_or(false)
}

pub(crate) fn native_jsonl_content_has(value: &Value, expected: &str) -> bool {
    value
        .pointer("/message/content")
        .or_else(|| value.get("content"))
        .and_then(Value::as_array)
        .map(|blocks| {
            blocks
                .iter()
                .any(|block| block.get("type").and_then(Value::as_str) == Some(expected))
        })
        .unwrap_or(false)
}


/// Parse Cursor's embedded human timestamps, e.g.
/// `<timestamp>Saturday, Jul 11, 2026, 10:30 AM (UTC-4)</timestamp>`
pub(crate) fn cursor_timestamp_from_value(value: &Value) -> Option<DateTime<Utc>> {
    let text = value
        .pointer("/message/content")
        .or_else(|| value.get("content"))
        .and_then(provider_value_text)
        .or_else(|| value.get("text").and_then(Value::as_str).map(str::to_owned))?;
    cursor_timestamp_from_text(&text)
}

pub(crate) fn cursor_timestamp_from_text(text: &str) -> Option<DateTime<Utc>> {
    let start = text.find("<timestamp>")? + "<timestamp>".len();
    let end = text[start..].find("</timestamp>")? + start;
    let raw = text[start..end].trim();
    parse_cursor_human_timestamp(raw)
}

pub(crate) fn parse_cursor_human_timestamp(raw: &str) -> Option<DateTime<Utc>> {
    // Formats observed:
    // "Saturday, Jul 11, 2026, 10:30 AM (UTC-4)"
    // "Friday, Jul 10, 2026, 2:39 PM (UTC-4)"
    let raw = raw.trim();
    let (datetime_part, tz_part) = if let Some(idx) = raw.rfind(" (UTC") {
        (&raw[..idx], &raw[idx + 2..raw.len().saturating_sub(1)])
    } else {
        (raw, "UTC")
    };
    // Drop leading weekday if present
    let datetime_part = datetime_part
        .split_once(", ")
        .map(|(_, rest)| rest)
        .unwrap_or(datetime_part);

    // "Jul 11, 2026, 10:30 AM"
    let parts: Vec<&str> = datetime_part.split(", ").collect();
    if parts.len() < 2 {
        return None;
    }
    let month_day = parts[0].trim(); // Jul 11
    let year: i32 = parts[1].trim().parse().ok()?;
    let time_part = if parts.len() >= 3 {
        parts[2].trim()
    } else {
        "12:00 AM"
    };

    let mut md = month_day.split_whitespace();
    let mon = md.next()?;
    let day: u32 = md.next()?.parse().ok()?;
    let month = match mon {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };

    let (clock, meridiem) = {
        let mut bits = time_part.split_whitespace();
        let clock = bits.next()?;
        let meridiem = bits.next().unwrap_or("AM");
        (clock, meridiem)
    };
    let (hour_s, minute_s) = clock.split_once(':')?;
    let mut hour: u32 = hour_s.parse().ok()?;
    let minute: u32 = minute_s.parse().ok()?;
    let mer = meridiem.to_ascii_uppercase();
    if mer == "PM" && hour < 12 {
        hour += 12;
    } else if mer == "AM" && hour == 12 {
        hour = 0;
    }

    let naive = NaiveDate::from_ymd_opt(year, month, day)?.and_hms_opt(hour, minute, 0)?;

    // tz_part like "UTC-4" or "UTC+5:30" or "UTC"
    let offset_secs = parse_utc_offset_label(tz_part)?;
    let offset = FixedOffset::east_opt(offset_secs)?;
    Some(offset.from_local_datetime(&naive).single()?.with_timezone(&Utc))
}

fn parse_utc_offset_label(label: &str) -> Option<i32> {
    let label = label.trim();
    if label == "UTC" || label == "GMT" {
        return Some(0);
    }
    let rest = label.strip_prefix("UTC")?;
    if rest.is_empty() {
        return Some(0);
    }
    let sign = match rest.chars().next()? {
        '+' => 1,
        '-' => -1,
        _ => return None,
    };
    let body = &rest[1..];
    let (h, m) = if let Some((h, m)) = body.split_once(':') {
        (h.parse::<i32>().ok()?, m.parse::<i32>().ok()?)
    } else {
        (body.parse::<i32>().ok()?, 0)
    };
    Some(sign * (h * 3600 + m * 60))
}

/// Derive a workspace path from Cursor's projects/<slug>/agent-transcripts/... layout.
pub(crate) 
fn path_mtime_utc(path: &Path) -> Option<DateTime<Utc>> {
    let modified = std::fs::metadata(path).ok()?.modified().ok()?;
    let datetime = DateTime::<Utc>::from(modified);
    Some(datetime)
}

fn cursor_cwd_from_path(path: &Path) -> Option<String> {
    let components: Vec<&str> = path
        .components()
        .filter_map(|c| c.as_os_str().to_str())
        .collect();
    let projects_idx = components.iter().position(|c| *c == "projects")?;
    let slug = components.get(projects_idx + 1)?;
    if *slug == "empty-window" {
        return None;
    }
    // Users-scottanderson-workspace-tl-pulse -> /Users/scottanderson/workspace/tl/pulse
    if let Some(rest) = slug.strip_prefix("Users-") {
        // rest: scottanderson-workspace-tl-pulse
        // Heuristic: home is /Users/<user>, then remaining segments after first token
        let mut parts = rest.split('-').collect::<Vec<_>>();
        if parts.is_empty() {
            return None;
        }
        let user = parts.remove(0);
        if parts.is_empty() {
            return Some(format!("/Users/{user}"));
        }
        // Common pattern: <user>-workspace-... or <user>-Library-...
        return Some(format!("/Users/{user}/{}", parts.join("/")));
    }
    if let Some(rest) = slug.strip_prefix("Users-scottanderson-cursor-worktrees-") {
        return Some(format!(
            "/Users/scottanderson/.cursor/worktrees/{}",
            rest.replace('-', "/")
        ));
    }
    None
}


#[cfg(test)]
mod cursor_timestamp_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_cursor_human_timestamp_with_offset() {
        let ts = parse_cursor_human_timestamp("Saturday, Jul 11, 2026, 10:30 AM (UTC-4)")
            .expect("parse");
        // 10:30 AM EDT = 14:30 UTC
        assert_eq!(ts.to_rfc3339(), "2026-07-11T14:30:00+00:00");
    }

    #[test]
    fn extracts_timestamp_from_cursor_message_value() {
        let value = json!({
            "role": "user",
            "message": {
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": "<timestamp>Friday, Jul 10, 2026, 2:39 PM (UTC-4)</timestamp>\n<user_query>\nhello grill-with-docs\n</user_query>"
                }]
            }
        });
        let ts = cursor_timestamp_from_value(&value).expect("ts");
        assert_eq!(ts.to_rfc3339(), "2026-07-10T18:39:00+00:00");
    }

    #[test]
    fn derives_cwd_from_cursor_project_slug() {
        let path = PathBuf::from(
            "/Users/scottanderson/.cursor/projects/Users-scottanderson-workspace-tl-pulse/agent-transcripts/abc/abc.jsonl",
        );
        assert_eq!(
            cursor_cwd_from_path(&path).as_deref(),
            Some("/Users/scottanderson/workspace/tl/pulse")
        );
    }
}
