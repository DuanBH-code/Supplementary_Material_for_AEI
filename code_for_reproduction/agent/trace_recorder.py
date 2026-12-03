"""Per-round trace recorder and audit for the DAG optimization system.

Captures the full call sequence of every agent invocation (LLM calls with
full message history, tool calls with full input/output) plus the outer state
machine transitions.

Per-attempt artifacts written into ``trace_dir`` (``run/agent_round_NNNN/trace/``):

* ``raw.attempt_NN.jsonl`` — chronological untruncated event stream, flushed
  per line so the trace survives a process kill. Outer state-machine
  transitions are emitted via :meth:`RoundTraceRecorder.record_state`.
* ``trace_summary.attempt_NN.md`` — human-readable skeleton timeline rebuilt
  from the raw events (truncation happens only at render time).

Plus one shared index file:

* ``attempts.json`` — list of every attempt in the round (start time,
  elapsed_s, ok flag, error or response preview).

Events are tagged with their source: explicit outer-state names passed by the
state machine, or the ``lc_agent_name`` metadata that deepagents sets on every
Runnable.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

SUMMARY_MESSAGE_CHARS = 240
SUMMARY_TOOL_ARGS_CHARS = 300
SUMMARY_TOOL_INPUT_CHARS = 300
SUMMARY_TOOL_OUTPUT_CHARS = 400
SUMMARY_CONTENT_CHARS = 300


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except Exception:
        return str(value)


def _truncate(value: Any, max_chars: int) -> str:
    text = _stringify(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"... [truncated {len(text) - max_chars} chars]"


def _json_ready(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except Exception:
            return str(value)
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return str(value)


def _serialize_message(msg: Any) -> dict:
    if isinstance(msg, dict):
        role = msg.get("role") or msg.get("type") or "?"
        content = msg.get("content", "")
        tool_calls = msg.get("tool_calls", []) or []
        name = msg.get("name")
    else:
        role = getattr(msg, "type", "?")
        content = getattr(msg, "content", "")
        tool_calls = getattr(msg, "tool_calls", []) or []
        name = getattr(msg, "name", None)

    out: dict = {"role": role, "content": _json_ready(content)}
    if name:
        out["name"] = name
    if tool_calls:
        out["tool_calls"] = [
            {"name": t.get("name"), "args": _json_ready(t.get("args", {}))}
            for t in tool_calls
        ]
    return out


class RoundTraceRecorder(BaseCallbackHandler):
    """Streams every event, fully untruncated, to ``raw.attempt_NN.jsonl``.

    One recorder instance covers one outer attempt of a round; the same
    instance is passed as a callback to every agent invocation within that
    attempt, and the outer state machine calls :meth:`record_state` at each
    state boundary.
    """

    raise_error = False
    run_inline = True

    def __init__(self, trace_dir: str | Path, attempt: int = 1) -> None:
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.attempt = int(attempt)
        self.events_path = self.trace_dir / f"raw.attempt_{self.attempt:02d}.jsonl"
        self.events_path.write_text("", encoding="utf-8")
        self.t0 = time.time()
        self._lock = threading.Lock()
        self._current_source: str | None = None

    # ------------------------------------------------------------- helpers
    def _agent(self, metadata: dict | None) -> str | None:
        name = (metadata or {}).get("lc_agent_name")
        return name or self._current_source

    def _emit(self, event: dict) -> None:
        event["ts"] = _utc_now()
        event["elapsed_s"] = round(time.time() - self.t0, 3)
        try:
            line = json.dumps(event, default=str, ensure_ascii=False)
        except Exception as exc:
            line = json.dumps({"event": "serialize_error", "error": str(exc)})
        with self._lock, self.events_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    # -------------------------------------------------- outer state machine
    def record_state(self, state_name: str, detail: dict | None = None) -> None:
        """Record an outer state-machine transition (source tag for events)."""
        self._current_source = f"outer:{state_name}"
        self._emit(
            {
                "event": "state_transition",
                "agent": "outer_state_machine",
                "state": state_name,
                "detail": _json_ready(detail or {}),
            }
        )

    def record_agent_invocation(self, agent_name: str, payload: dict | None = None) -> None:
        self._current_source = agent_name
        self._emit(
            {
                "event": "agent_invocation",
                "agent": agent_name,
                "payload": _json_ready(payload or {}),
            }
        )

    def record_agent_result(
        self,
        agent_name: str,
        ok: bool,
        structured_response: Any = None,
        error: str | None = None,
    ) -> None:
        self._emit(
            {
                "event": "agent_result",
                "agent": agent_name,
                "ok": bool(ok),
                "structured_response": _json_ready(structured_response),
                "error": error,
            }
        )
        self._current_source = None

    # ----------------------------------------------------------------- LLM
    def on_chat_model_start(
        self,
        serialized: dict | None,
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict | None = None,
        **kwargs: Any,
    ) -> None:
        msgs = messages[0] if messages else []
        model = "?"
        if serialized:
            model = (
                serialized.get("kwargs", {}).get("model")
                or serialized.get("kwargs", {}).get("model_name")
                or "?"
            )
        self._emit(
            {
                "event": "llm_start",
                "agent": self._agent(metadata),
                "model": model,
                "n_messages": len(msgs),
                "messages": [_serialize_message(m) for m in msgs],
                "run_id": str(run_id),
                "parent_run_id": str(parent_run_id) if parent_run_id else None,
            }
        )

    def on_llm_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict | None = None,
        **kwargs: Any,
    ) -> None:
        text = ""
        tool_calls: list[dict] = []
        invalid_tool_calls: list[dict] = []
        usage: dict = {}
        finish_reason = None
        try:
            gens = getattr(response, "generations", [[]])
            if gens and gens[0]:
                gen = gens[0][0]
                msg = getattr(gen, "message", None)
                if msg is not None:
                    text = getattr(msg, "content", "") or ""
                    for t in getattr(msg, "tool_calls", None) or []:
                        tool_calls.append(
                            {
                                "name": t.get("name"),
                                "args": _json_ready(t.get("args", {})),
                                "id": t.get("id"),
                            }
                        )
                    # Tool calls whose JSON arguments failed to parse never
                    # reach `tool_calls` — without recording them here, a
                    # malformed structured-output call looks like an empty
                    # final answer (round 2 rl_state_summarizer failure).
                    for t in getattr(msg, "invalid_tool_calls", None) or []:
                        raw_args = t.get("args")
                        invalid_tool_calls.append(
                            {
                                "name": t.get("name"),
                                "error": t.get("error"),
                                "args_chars": len(raw_args)
                                if isinstance(raw_args, str)
                                else None,
                                "args_preview": _truncate(raw_args, 800),
                            }
                        )
                    usage = _json_ready(getattr(msg, "usage_metadata", None) or {})
                    meta = getattr(msg, "response_metadata", None) or {}
                    gen_info = getattr(gen, "generation_info", None) or {}
                    finish_reason = (
                        meta.get("finish_reason")
                        or meta.get("stop_reason")
                        or gen_info.get("finish_reason")
                    )
        except Exception as exc:
            text = f"<on_llm_end parse error: {exc}>"
        event = {
            "event": "llm_end",
            "agent": self._agent(metadata),
            "content": _json_ready(text),
            "tool_calls": tool_calls,
            "usage": usage,
            "run_id": str(run_id),
            "parent_run_id": str(parent_run_id) if parent_run_id else None,
        }
        if invalid_tool_calls:
            event["invalid_tool_calls"] = invalid_tool_calls
        if finish_reason is not None:
            event["finish_reason"] = finish_reason
        self._emit(event)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._emit(
            {
                "event": "llm_error",
                "error_type": type(error).__name__,
                "error": str(error),
                "run_id": str(run_id),
            }
        )

    # ---------------------------------------------------------------- Tool
    def on_tool_start(
        self,
        serialized: dict | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict | None = None,
        inputs: dict | None = None,
        **kwargs: Any,
    ) -> None:
        self._emit(
            {
                "event": "tool_start",
                "agent": self._agent(metadata),
                "tool": (serialized or {}).get("name") or "?",
                "input": _json_ready(inputs if inputs is not None else input_str),
                "run_id": str(run_id),
                "parent_run_id": str(parent_run_id) if parent_run_id else None,
            }
        )

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._emit(
            {
                "event": "tool_end",
                "output": _json_ready(output),
                "run_id": str(run_id),
            }
        )

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._emit(
            {
                "event": "tool_error",
                "error_type": type(error).__name__,
                "error": str(error),
                "run_id": str(run_id),
            }
        )


# =====================================================================
# Post-run helpers
# =====================================================================

def record_attempt(
    trace_dir: str | Path,
    *,
    round_num: int,
    attempt: int,
    started_at: str,
    elapsed_s: float,
    ok: bool,
    content: str | None = None,
    error: str | None = None,
    extra: dict | None = None,
) -> Path:
    """Append a per-attempt summary entry to ``attempts.json``."""
    trace_dir = Path(trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    path = trace_dir / "attempts.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except json.JSONDecodeError:
        data = {}
    data.setdefault("round", round_num)
    data.setdefault("attempts", [])
    entry: dict = {
        "attempt": int(attempt),
        "started_at": started_at,
        "ended_at": _utc_now(),
        "elapsed_s": round(float(elapsed_s), 3),
        "ok": bool(ok),
    }
    if content is not None:
        entry["final_response_preview"] = _truncate(content, 1000)
    if error is not None:
        entry["error"] = _truncate(error, 1500)
    if extra:
        entry["extra"] = _json_ready(extra)
    data["attempts"].append(entry)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def render_summary(trace_dir: str | Path, round_num: int, attempt: int = 1) -> Path:
    """Build a truncated, human-readable Markdown skeleton from the raw trace."""
    trace_dir = Path(trace_dir)
    raw_path = trace_dir / f"raw.attempt_{int(attempt):02d}.jsonl"
    out_path = trace_dir / f"trace_summary.attempt_{int(attempt):02d}.md"

    if not raw_path.exists():
        out_path.write_text(
            f"# Round {round_num} trace (attempt {attempt})\n\n(no events recorded)\n",
            encoding="utf-8",
        )
        return out_path

    events: list[dict] = []
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    lines: list[str] = [
        f"# Round {round_num} agent trace (attempt {attempt})\n",
        f"_{len(events)} events recorded. Source: `{raw_path.name}` (untruncated)._\n",
    ]

    counts: dict[str, int] = {}
    for ev in events:
        counts[ev.get("event", "?")] = counts.get(ev.get("event", "?"), 0) + 1
    lines.append("## Event counts\n")
    for k in sorted(counts):
        lines.append(f"- `{k}`: {counts[k]}")
    lines.append("\n## Chronological timeline\n")

    current_agent: str | None = None
    for ev in events:
        kind = ev.get("event")
        t = ev.get("elapsed_s", 0)
        agent = ev.get("agent") or current_agent or "?"
        if agent != current_agent and agent not in (None, "?"):
            current_agent = agent
            lines.append(f"\n### → source: `{agent}`\n")

        if kind == "state_transition":
            lines.append(
                f"- **[{t:>7.2f}s] STATE** `{ev.get('state')}` "
                f"{_truncate(ev.get('detail'), 200)}"
            )
        elif kind == "agent_invocation":
            lines.append(
                f"- **[{t:>7.2f}s] invoke agent** `{ev.get('agent')}` "
                f"payload: {_truncate(ev.get('payload'), 300)}"
            )
        elif kind == "agent_result":
            lines.append(
                f"- **[{t:>7.2f}s] agent result** ok={ev.get('ok')} "
                f"structured: {_truncate(ev.get('structured_response'), 400)}"
                + (f" error: {_truncate(ev.get('error'), 300)}" if ev.get("error") else "")
            )
        elif kind == "llm_start":
            msgs = ev.get("messages") or []
            last = msgs[-1] if msgs else {}
            lines.append(
                f"- **[{t:>7.2f}s] LLM call** (model=`{ev.get('model', '?')}`, "
                f"msgs={ev.get('n_messages', 0)})"
            )
            if last:
                preview = _truncate(last.get("content"), SUMMARY_MESSAGE_CHARS).replace("\n", " ")
                lines.append(f"  - last input ({last.get('role')}): {preview}")
        elif kind == "llm_end":
            tcs = ev.get("tool_calls") or []
            if tcs:
                for tc in tcs:
                    args = _truncate(tc.get("args"), SUMMARY_TOOL_ARGS_CHARS).replace("\n", " ")
                    lines.append(f"  - LLM → tool `{tc.get('name')}`({args})")
            else:
                preview = _truncate(ev.get("content"), SUMMARY_CONTENT_CHARS).replace("\n", " ")
                if preview:
                    lines.append(f"  - LLM → text: {preview}")
            for itc in ev.get("invalid_tool_calls") or []:
                err = _truncate(itc.get("error"), 200).replace("\n", " ")
                lines.append(
                    f"  - LLM → INVALID tool call `{itc.get('name')}` "
                    f"(args_chars={itc.get('args_chars')}): {err}"
                )
            if ev.get("finish_reason"):
                lines.append(f"  - finish_reason: {ev['finish_reason']}")
            usage = ev.get("usage") or {}
            if usage:
                lines.append(
                    f"  - tokens: in={usage.get('input_tokens')} out={usage.get('output_tokens')}"
                )
        elif kind == "tool_start":
            inp = _truncate(ev.get("input"), SUMMARY_TOOL_INPUT_CHARS).replace("\n", " ")
            lines.append(f"- **[{t:>7.2f}s] tool_start** `{ev.get('tool')}` input: {inp}")
        elif kind == "tool_end":
            out = _truncate(ev.get("output"), SUMMARY_TOOL_OUTPUT_CHARS).replace("\n", " ")
            lines.append(f"  - tool_end → {out}")
        elif kind in ("tool_error", "llm_error"):
            err = _truncate(ev.get("error"), 400).replace("\n", " ")
            lines.append(f"- **[{t:>7.2f}s] {kind}** {ev.get('error_type')}: {err}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
