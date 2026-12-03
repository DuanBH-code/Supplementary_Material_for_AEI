"""Central, read-only configuration for the DAG-based RL optimization system.

This module is the single source of truth for paths, the frozen evaluation
protocol, parallelism budgets, goal thresholds, and model configuration.
It must never be edited by any LLM agent (see ``READONLY_FILES``).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------
IS_WINDOWS = os.name == "nt"
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
TESTS_DIR = PROJECT_ROOT / "tests"
RUN_DIR = PROJECT_ROOT / "run"
AGENT_LOGS_DIR = PROJECT_ROOT / "agent_logs"
CACHE_DIR = PROJECT_ROOT / "cache"

RL_SCRIPT = SCRIPTS_DIR / "rl.py"
ENV_SCRIPT = SCRIPTS_DIR / "quake_rescue_env.py"
HEURISTIC_SCRIPT = SCRIPTS_DIR / "heuristic.py"
MAIN_SCRIPT = SCRIPTS_DIR / "main.py"
EVAL_DIAGNOSTICS_SCRIPT = SCRIPTS_DIR / "eval_diagnostics.py"
TEST_SCRIPT = TESTS_DIR / "test.py"

ENV_SUMMARY_PATH = SCRIPTS_DIR / "env_summary.json"
RL_SUMMARY_PATH = SCRIPTS_DIR / "rl_summary.json"

OPTIMIZATION_GRAPH_PATH = AGENT_LOGS_DIR / "optimization_graph.json"
OPTIMIZATION_MEMORY_PATH = AGENT_LOGS_DIR / "optimization_memory.json"
SOTA_PATH = AGENT_LOGS_DIR / "SOTA.json"
FAILED_ROUNDS_PATH = AGENT_LOGS_DIR / "failed_rounds.jsonl"
BASELINE_PATH = AGENT_LOGS_DIR / "baseline_heuristic.json"
OPTIMIZER_LOCK_PATH = AGENT_LOGS_DIR / "optimizer.lock"

ROOT_TRIAL_ID = "trial_0000"
ROOT_RL_RUN_NAME = "root_current_rl"

# ---------------------------------------------------------------------------
# File editing boundaries
# ---------------------------------------------------------------------------
# The single editable-file set for ALL rounds and ALL round intents. There is
# no exceptional-edit mechanism: tests/test.py is a read-only fixed oracle.
EDITABLE_FILES = [
    "scripts/rl.py",
]

READONLY_FILES = [
    "scripts/quake_rescue_env.py",
    "scripts/heuristic.py",
    "scripts/main.py",
    "scripts/eval_diagnostics.py",
    "agent/config.py",
    "agent/tools.py",
    "agent/schemas.py",
]

# Files committed by finalize_trial_state for ordinary successful trials.
TRIAL_COMMIT_FILES = [
    "scripts/rl.py",
    "scripts/rl_summary.json",
]

# ---------------------------------------------------------------------------
# Frozen evaluation protocol (never modified by agents)
# ---------------------------------------------------------------------------
FULL_EVAL_SEEDS = [0, 1, 2, 3, 4]
FULL_EVAL_EPISODES_PER_SEED = 20
FULL_EVAL_EPISODE_SEED_STRIDE = 1000
EVALUATION_PROTOCOL_VERSION = "full_eval_v1"

GOAL_MEAN_DELTA_THRESHOLD = 0.1
GOAL_STD_DELTA_MAX: float | None = None


def full_eval_episode_seed_base(training_seed: int) -> int:
    """Return the first paired evaluation episode seed for a training seed."""
    return int(training_seed) * FULL_EVAL_EPISODE_SEED_STRIDE


# ---------------------------------------------------------------------------
# Outer state machine limits
# ---------------------------------------------------------------------------
MAX_ROUNDS = int(os.environ.get("OPTIMIZER_MAX_ROUNDS", "30"))
MAX_MEMORY_REPAIR_ATTEMPTS = 3
MAX_STRUCTURED_OUTPUT_REPAIRS = 1
# Extra direction_agent re-invocations when the returned plan fails the
# deterministic boundary check (_direction_plan_valid), before the round
# is declared failed.
MAX_DIRECTION_PLAN_RETRIES = 1

# Every Nth round is a structural_exploration round; the rest exploit.
STRUCTURAL_EXPLORATION_INTERVAL = 2

# ---------------------------------------------------------------------------
# S3 candidate editor hard budgets (program-enforced; never relaxable by the
# model or by prompts)
# ---------------------------------------------------------------------------
# The editor lands the plan in stages across turns (cheap local gates per
# stage; conformance + fixed tests only after it declares plan_complete), so
# the budget covers several stages plus a completion declaration and repairs.
MAX_S3_EDITOR_TURNS = 10
MAX_EDITOR_TRANSPORT_RETRIES_PER_TURN = 1
MAX_EDIT_REPLACEMENTS_PER_TURN = 8
MAX_EDIT_OLD_CHARS_PER_REPLACEMENT = 8_000
MAX_EDIT_NEW_CHARS_PER_REPLACEMENT = 12_000
MAX_EDIT_PAYLOAD_CHARS_PER_TURN = 24_000
MAX_CHANGED_LINES_PER_TURN = 160
MAX_CANDIDATE_DIFF_LINES = 500
MAX_CANDIDATE_DIFF_BYTES = 100_000
MAX_EDITOR_CONTEXT_CHARS = 24_000
MAX_EDITOR_READ_BYTES_PER_TURN = 65_536
MAX_EDITOR_DIFF_PREVIEW_CHARS = 12_000

# ---------------------------------------------------------------------------
# Parallelism / CPU budget
# ---------------------------------------------------------------------------
THREADS_PER_PROC = 1
N_ENVS_PER_SEED = 4
MAX_PARALLEL_SEEDS = len(FULL_EVAL_SEEDS)

try:
    _env_override = int(os.environ.get("FULL_EVAL_MAX_PARALLEL_SEEDS", ""))
    MAX_PARALLEL_SEEDS = max(1, min(len(FULL_EVAL_SEEDS), _env_override))
except (TypeError, ValueError):
    pass


def thread_limit_env() -> dict[str, str]:
    """Environment overrides pinning math libraries to ``THREADS_PER_PROC``."""
    val = str(THREADS_PER_PROC)
    return {
        "OMP_NUM_THREADS": val,
        "MKL_NUM_THREADS": val,
        "OPENBLAS_NUM_THREADS": val,
        "NUMEXPR_NUM_THREADS": val,
        "VECLIB_MAXIMUM_THREADS": val,
    }


# ---------------------------------------------------------------------------
# Subprocess timeouts (seconds)
# ---------------------------------------------------------------------------
SEED_SUBPROCESS_TIMEOUT = 3600 * 8   # per-seed full train + evaluate
RUN_TESTS_TIMEOUT = 1800             # tests/test.py
SYNTAX_CHECK_TIMEOUT = 120           # import-only syntax check
BASELINE_EVAL_TIMEOUT = 3600 * 2     # heuristic baseline evaluation subprocess

# ---------------------------------------------------------------------------
# Git conventions
# ---------------------------------------------------------------------------
TRIAL_BRANCH_PREFIX = ""  # trial branches are named exactly after trial ids
GIT_AUTHOR_NAME = "optimization-agent"
GIT_AUTHOR_EMAIL = "agent@local"

# ---------------------------------------------------------------------------
# LLM model configuration (OpenRouter via deepagents provider profile)
# ---------------------------------------------------------------------------
MODEL_ID = os.environ.get("OPTIMIZER_MODEL_ID", "openrouter:xiaomi/mimo-v2.5-pro")
# code_editor_agent needs to hold a full ~2000-line scripts/rl.py in context
# and emit an exact unified diff; it gets its own (overridable) model instead
# of silently falling back to MODEL_ID.
EDITOR_MODEL_ID = os.environ.get(
    "OPTIMIZER_EDITOR_MODEL_ID", "openrouter:xiaomi/mimo-v2.5-pro" # anthropic/claude-sonnet-5    openai/gpt-5.6-luna-pro
)

LLM_REQUEST_TIMEOUT = 300
LLM_MAX_RETRIES = 3

# LangGraph recursion limit for each bounded agent invocation.
AGENT_RECURSION_LIMIT = 50
