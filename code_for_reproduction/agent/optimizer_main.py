"""Deterministic outer state machine — the ONLY runtime entrypoint.

Run with::

    python -m agent.optimizer_main

This module is a fixed Python state machine, not a free-form planner. It
executes the bootstrap steps A0–A9 and, per round, the fixed state sequence
S1–S8 (project_plan.md sections 6–8). LLM agents are invoked only at explicit
state boundaries, and every real state change (files, git, graph, memory,
SOTA, evaluation artifacts) goes through deterministic tools in
``agent/tools.py``.
"""
from __future__ import annotations

from rescue_core import _workflow as _native_workflow

import json
import logging
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.config import (
    EDITABLE_FILES,
    MAX_DIRECTION_PLAN_RETRIES,
    MAX_MEMORY_REPAIR_ATTEMPTS,
    MAX_ROUNDS,
    ROOT_RL_RUN_NAME,
    ROOT_TRIAL_ID,
    RUN_DIR,
    STRUCTURAL_EXPLORATION_INTERVAL,
)
from agent.deepagents_factory import invoke_structured_agent
from agent.s3_controller import mark_candidate_finalized, run_candidate_edit_stage
from agent.schemas import (
    CandidateConformanceDecision,
    CandidateTurnDeclaration,
    DirectionOutput,
    ImplementationResult,
    OptimizationMemory,
    RLSummaryProposal,
    RootGraphNodeProposal,
    RoundResult,
    S3Failure,
    VerifierOutput,
)
from agent import tools
from agent.tools import RoundContext, set_round_context
from agent.trace_recorder import RoundTraceRecorder, record_attempt, render_summary

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("optimizer_main")

INTER_ROUND_DELAY_S = 10


class BootstrapError(RuntimeError):
    """Raised when a bootstrap step fails; the run must stop."""


def _load_env() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            key = key.strip()
            if key.startswith("export "):
                key = key.removeprefix("export ").strip()
            if key.startswith("os.environ[") and key.endswith("]"):
                key = key[len("os.environ["):-1].strip().strip('"').strip("'")
            os.environ.setdefault(key, value.strip().strip('"').strip("'"))


# =====================================================================
# Lazily-built agent registry (each agent constructed once per process)
# =====================================================================

class AgentRegistry:
    def __init__(self) -> None:
        self._cache: dict[str, object] = {}

    def get(self, name: str):
        if name not in self._cache:
            from agent import subagents as sub

            builders = {
                "rl_state_summarizer_agent": sub.build_rl_state_summarizer_agent,
                "graph_initializer_agent": sub.build_graph_initializer_agent,
                "direction_agent": sub.build_direction_agent,
                "code_editor_agent": sub.build_code_editor_agent,
                "patch_conformance_agent": sub.build_patch_conformance_agent,
                "verifier_agent": sub.build_verifier_agent,
                "memory_curator_agent": sub.build_memory_curator_agent,
            }
            logger.info("Building agent: %s", name)
            self._cache[name] = builders[name]()
        return self._cache[name]


AGENTS = AgentRegistry()


# =====================================================================
# Shared LLM-backed steps
# =====================================================================

def ensure_rl_summary(trial_id: str, recorder=None) -> None:
    """Guarantee scripts/rl_summary.json matches scripts/rl.py (A6 / S1 / S5)."""
    return _native_workflow.ensure_rl_summary(sys.modules[__name__], trial_id, recorder)


def refresh_optimization_memory(updated_after_trial_id: str, recorder=None, max_attempts: int=1) -> tuple[bool, str | None]:
    """Invoke memory_curator_agent and write memory (A8 / S8 / B0)."""
    return _native_workflow.refresh_optimization_memory(sys.modules[__name__], updated_after_trial_id, recorder, max_attempts)


# =====================================================================
# Bootstrap state machine (A0–A9)
# =====================================================================

def run_bootstrap_state_machine() -> dict:
    return _native_workflow.run_bootstrap_state_machine(sys.modules[__name__])


# =====================================================================
# Round state machine (S1–S8)
# =====================================================================

def _fail_round(ctx: RoundContext, recorder: RoundTraceRecorder, round_status: str, failure_summary: str) -> RoundResult:
    return _native_workflow._fail_round(sys.modules[__name__], ctx, recorder, round_status, failure_summary)


def _direction_plan_valid(direction: DirectionOutput) -> str | None:
    """Deterministic boundary check of the edit plan; returns error or None.

    Unconditional for every round_intent (including structural_exploration):
    allowed_files must be exactly ``EDITABLE_FILES`` (["scripts/rl.py"]).
    There is no per-round-type relaxation and no exceptional edit mechanism.
    """
    return _native_workflow._direction_plan_valid(sys.modules[__name__], direction)


def run_optimization_round(ctx: RoundContext, memory_recommendation: dict) -> RoundResult:
    return _native_workflow.run_optimization_round(sys.modules[__name__], ctx, memory_recommendation)


# =====================================================================
# Main loop
# =====================================================================

def _memory_is_stale() -> bool:
    """True when memory is missing or behind the current graph revision."""
    return _native_workflow._memory_is_stale(sys.modules[__name__])


def main() -> None:
    return _native_workflow.main(sys.modules[__name__])


if __name__ == "__main__":
    main()
