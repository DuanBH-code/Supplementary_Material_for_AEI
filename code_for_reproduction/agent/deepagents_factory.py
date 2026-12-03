"""Centralized construction of bounded DeepAgents LLM agents.

Every LLM agent in this system is built through :func:`build_bounded_agent`,
which enforces the project's hard constraints in one place:

* the DeepAgents built-in ``general-purpose`` subagent is disabled;
* built-in filesystem tools (read and write) and shell ``execute`` are
  removed — agents only see the explicit deterministic read tools they are
  registered with;
* filesystem write permission is denied as defense in depth;
* deepagents' generic ``BASE_AGENT_PROMPT`` is suppressed so each agent's
  system prompt is exactly what it declares;
* every agent must declare a Pydantic ``response_format``.

Invocation goes through :func:`invoke_structured_agent`, which validates the
structured output deterministically and allows a bounded number of repair
re-invocations before reporting failure to the outer state machine.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable, Sequence

from deepagents import (
    CompiledSubAgent,
    FilesystemPermission,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.middleware import filesystem as _deepagents_filesystem_middleware
from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel

from agent.config import AGENT_RECURSION_LIMIT, MAX_STRUCTURED_OUTPUT_REPAIRS, MODEL_ID
from agent.schemas import validate_structured_output
from agent.tools import reset_read_once_guard

logger = logging.getLogger(__name__)

# Built-in harness tools that no agent in this project may use. All file
# knowledge flows through explicit deterministic read tools instead.
# ``write_todos`` is excluded too: every agent here performs one bounded,
# single-shot structured task, and todo bookkeeping only burns LLM turns.
_EXCLUDED_BUILTIN_TOOLS = frozenset(
    {
        "ls",
        "read_file",
        "write_file",
        "edit_file",
        "glob",
        "grep",
        "delete",
        "execute",
        "write_todos",
    }
)

_DENY_ALL_WRITES = [
    FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
]

_PROFILE_REGISTERED = False

# Deterministic read tools (defined in agent/tools.py) whose full output an
# agent has no other way to retrieve. deepagents' built-in FilesystemMiddleware
# (mandatory: it's in graph.py's _REQUIRED_MIDDLEWARE and cannot be excluded
# via HarnessProfile) silently evicts any tool result over ~20,000 tokens
# (~80,000 chars) to a virtual filesystem path and replaces it in-context
# with a note telling the model to fetch it back with the `read_file` tool.
# That recovery path is a dead end here: `read_file` is one of the built-in
# tools this project strips from every agent (see _EXCLUDED_BUILTIN_TOOLS
# below), and repeated calls to our own read tools are blocked by the
# read-once guard (agent/tools.py), which just points back at the
# already-evicted placeholder. Once a whitelisted source file (e.g.
# scripts/rl.py) grows past the eviction threshold, code_editor_agent never
# actually sees its content and fabricates patches against it — this is what
# caused round 1's edit_failed loop (three `git apply` failures against a
# hallucinated file structure). There is no supported constructor argument
# to raise/disable this threshold for the FilesystemMiddleware instance
# create_deep_agent installs internally, so these tool names are exempted
# directly, matching the pattern deepagents itself uses for tools with their
# own truncation/pagination story (ls, glob, grep, read_file, ...).
_TOOLS_EXEMPT_FROM_LARGE_RESULT_EVICTION = ("read_source_file",)


def _ensure_no_read_file_black_hole() -> None:
    """Exempt this project's own large-payload read tools from deepagents'
    tool-result eviction (see `_TOOLS_EXEMPT_FROM_LARGE_RESULT_EVICTION`).

    `TOOLS_EXCLUDED_FROM_EVICTION` is read as a live module global inside
    `FilesystemMiddleware.wrap_tool_call`/`awrap_tool_call` at call time (not
    captured at construction time), so extending it here before any agent
    runs is sufficient — no need to reach into already-built agent graphs.
    Idempotent: safe to call more than once.
    """
    current = _deepagents_filesystem_middleware.TOOLS_EXCLUDED_FROM_EVICTION
    missing = tuple(
        name for name in _TOOLS_EXEMPT_FROM_LARGE_RESULT_EVICTION if name not in current
    )
    if missing:
        _deepagents_filesystem_middleware.TOOLS_EXCLUDED_FROM_EVICTION = current + missing


def _ensure_no_filesystem_prompt_injection() -> None:
    """Stop deepagents' FilesystemMiddleware from appending its filesystem
    instructions to every system message.

    Even with all built-in filesystem tools stripped via
    `HarnessProfile.excluded_tools`, the mandatory FilesystemMiddleware's
    `wrap_model_call`/`awrap_model_call` still appends
    `_FILESYSTEM_SYSTEM_PROMPT_TEMPLATE` ("## Following Conventions /
    ## Filesystem Tools `ls`, `read_file`, ... / ## Large Tool Results") to
    the system message on every model call — instructions for tools our
    agents cannot see, which only confuse the model and waste tokens.

    `create_deep_agent` builds FilesystemMiddleware internally without
    exposing its `system_prompt` override, but the template is a module
    global read at call time (like `TOOLS_EXCLUDED_FROM_EVICTION` above), so
    blanking it here disables the injection: the middleware joins/strips the
    parts to an empty string and skips `append_to_system_message` entirely.
    Idempotent: safe to call more than once.
    """
    _deepagents_filesystem_middleware._FILESYSTEM_SYSTEM_PROMPT_TEMPLATE = ""


def _ensure_harness_profile() -> None:
    """Register the project-wide harness profile once per process.

    Applies to every model resolved through the configured provider: disables
    the general-purpose subagent and strips built-in filesystem/shell tools.
    """
    global _PROFILE_REGISTERED
    if _PROFILE_REGISTERED:
        return
    _ensure_no_read_file_black_hole()
    _ensure_no_filesystem_prompt_injection()
    provider = MODEL_ID.split(":", 1)[0] if ":" in MODEL_ID else MODEL_ID
    register_harness_profile(
        provider,
        HarnessProfile(
            # Empty string (not None) fills the CUSTOM prompt slot, replacing
            # deepagents' built-in BASE_AGENT_PROMPT ("You are a deep agent,
            # ...") that create_deep_agent would otherwise append after every
            # agent's own system_prompt. Our agents carry complete
            # role-specific prompts; the generic harness guidance only
            # dilutes them.
            base_system_prompt="",
            excluded_tools=_EXCLUDED_BUILTIN_TOOLS,
            excluded_middleware=frozenset({"TodoListMiddleware"}),
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )
    _PROFILE_REGISTERED = True


def build_bounded_agent(
    *,
    name: str,
    system_prompt: str,
    tools: Sequence[Callable],
    response_format: type[BaseModel],
    subagents: Sequence[dict | CompiledSubAgent] | None = None,
    model: str | None = None,
):
    """Build one bounded LLM agent with a minimal, explicit tool list.

    Every agent, including the S3 candidate editor, declares a Pydantic
    ``response_format``. ToolStrategy makes the provider-facing schema
    explicit and repairs malformed structured calls inside the bounded agent
    run before deterministic controller code consumes them.
    """
    _ensure_harness_profile()
    # Force ToolStrategy: structured output is returned via a synthetic tool
    # call instead of provider-native JSON mode. Some OpenRouter models (e.g.
    # GLM) ignore the native json_schema response_format and wrap the final
    # answer in markdown fences, which makes ProviderStrategy raise a hard
    # StructuredOutputValidationError. Tool calling is reliable, and
    # handle_errors=True lets the framework feed validation errors back to the
    # model within the same run (bounded by AGENT_RECURSION_LIMIT).
    return create_deep_agent(
        model=model or MODEL_ID,
        system_prompt=system_prompt,
        tools=list(tools),
        subagents=list(subagents) if subagents else None,
        response_format=ToolStrategy(schema=response_format, handle_errors=True),
        permissions=list(_DENY_ALL_WRITES),
        name=name,
    )


def _final_text(result: dict) -> str:
    messages = result.get("messages") or []
    if not messages:
        return ""
    last = messages[-1]
    content = getattr(last, "content", last)
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("text"):
                parts.append(str(block["text"]))
        return "\n".join(parts)
    return str(content)


def _invalid_structured_call(
    result: dict, schema_name: str
) -> tuple[str | None, str | None]:
    """Recover the raw arguments of a malformed structured-output tool call.

    ToolStrategy returns structured output through a tool call named after the
    schema. When the model emits that call but its JSON arguments fail to
    parse (observed with GLM on large nested schemas, e.g. round 2's
    rl_state_summarizer_agent: ~3000 output tokens, empty ``content``, empty
    ``tool_calls``), langchain parks it on the final AIMessage as an
    ``invalid_tool_call``. The agent loop then sees no tool calls, treats the
    message as a final answer and ends the run silently — ``handle_errors``
    never fires because the structured-output middleware only inspects valid
    ``tool_calls``.

    Returns ``(raw_args_string, provider_parse_error)`` for the best-matching
    invalid call (schema-named preferred), or ``(None, None)``.
    """
    messages = result.get("messages") or []
    if not messages:
        return None, None
    calls = getattr(messages[-1], "invalid_tool_calls", None) or []
    match: dict | None = None
    for call in calls:
        if not isinstance(call, dict):
            continue
        if call.get("name") == schema_name:
            match = call
            break
        if match is None:
            match = call
    if match is None:
        return None, None
    args = match.get("args")
    return ("" if args is None else str(args)), match.get("error")


def _args_excerpt(raw_args: str, head: int = 500, tail: int = 200) -> str:
    """Bounded excerpt of malformed tool-call args for the repair prompt.

    Repair attempts are fresh conversations, so the model never sees its own
    failed output; showing it the head and tail of the malformed JSON tells it
    what actually went wrong (bad escape, truncation, ...).
    """
    if len(raw_args) <= head + tail:
        return raw_args
    omitted = len(raw_args) - head - tail
    return raw_args[:head] + f" ... [{omitted} chars omitted] ... " + raw_args[-tail:]


def invoke_structured_agent(
    agent,
    *,
    agent_name: str,
    task_payload: dict,
    schema: type[BaseModel],
    recorder=None,
    max_repairs: int = MAX_STRUCTURED_OUTPUT_REPAIRS,
) -> tuple[BaseModel | None, str | None]:
    """Invoke a bounded agent and return validated structured output.

    The task payload is serialized to a compact JSON user message. On schema
    failure the agent is re-invoked up to ``max_repairs`` times with the
    structured validation error appended. Returns ``(model, None)`` on
    success or ``(None, error)`` on failure.
    """
    base_message = json.dumps(task_payload, ensure_ascii=False, indent=2)
    last_error: str | None = None

    for attempt in range(1, max_repairs + 2):
        # Each attempt is a fresh conversation: re-arm the deterministic
        # read-once guard so the agent can read each source once again.
        reset_read_once_guard()
        message = base_message
        if last_error:
            message = (
                base_message
                + "\n\nYour previous response failed structured-output validation:\n"
                + last_error
                + f"\nReturn output strictly matching the {schema.__name__} schema."
            )
        if recorder is not None:
            recorder.record_agent_invocation(
                agent_name, {"attempt": attempt, "task": task_payload}
            )
        try:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": message}]},
                config={
                    "recursion_limit": AGENT_RECURSION_LIMIT,
                    "callbacks": [recorder] if recorder else [],
                    "metadata": {"lc_agent_name": agent_name},
                },
            )
        except Exception as exc:  # LLM/provider failure is a round failure, not a crash
            last_error = f"{type(exc).__name__}: {exc}"
            logger.error("Agent %s invocation failed: %s", agent_name, last_error)
            if recorder is not None:
                recorder.record_agent_result(agent_name, ok=False, error=last_error)
            continue

        structured = result.get("structured_response")
        if structured is not None:
            parsed, error = validate_structured_output(structured, schema)
        else:
            raw_args, provider_error = _invalid_structured_call(
                result, schema.__name__
            )
            if raw_args is not None:
                # The model did attempt the structured tool call but its args
                # were unparseable JSON; try to salvage them deterministically
                # before burning a repair attempt.
                parsed, error = validate_structured_output(raw_args, schema)
                if parsed is None:
                    error = (
                        f"your {schema.__name__} structured-output tool call was "
                        f"emitted but its JSON arguments could not be parsed "
                        f"({provider_error or error}). Malformed arguments "
                        f"excerpt:\n{_args_excerpt(raw_args)}\n"
                        "Emit the tool call again with strictly valid JSON: "
                        "keep string values compact, escape newlines/quotes "
                        "correctly, and do not truncate the JSON."
                    )
            else:
                parsed, error = validate_structured_output(_final_text(result), schema)
        if parsed is not None:
            if recorder is not None:
                recorder.record_agent_result(
                    agent_name, ok=True, structured_response=parsed
                )
            return parsed, None
        last_error = error
        logger.warning(
            "Agent %s structured output invalid (attempt %d): %s",
            agent_name,
            attempt,
            error,
        )
        if recorder is not None:
            recorder.record_agent_result(agent_name, ok=False, error=error)

    return None, last_error or "structured output validation failed"
