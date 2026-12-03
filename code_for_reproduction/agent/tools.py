"""Deterministic tools for the DAG-based RL optimization system.

Only the functions in this module (invoked by the outer state machine in
``agent/optimizer_main.py``) may modify real project state: files, git,
``agent_logs/``, ``run/``, ``scripts/rl_summary.json``,
``optimization_graph.json`` and ``optimization_memory.json``.

LLM agents receive a small subset of read-only tools from this module
(``read_env_summary``, ``read_rl_summary``, ``read_source_file``, ...).
Those read tools return JSON strings and never write anything.

Round-scoped read tools (``read_diff_summary``, ``load_comparison_full_metrics``,
``read_memory_recommendation_tool``) resolve their target through a
module-level :class:`RoundContext` set by the outer state machine, so
agent-facing tool signatures stay parameterless and cannot be abused to read
arbitrary paths.

The S3 candidate editor's restricted tools
(``read_candidate_source_range``, ``search_candidate_source``,
``preview_candidate_diff``, ``stage_replacement``,
``discard_staged_replacements``) are bound to a per-turn
:class:`EditorTurnSession` installed by ``agent/s3_controller.py``. The editor
stages exact replacements (validated immediately, held in the session) and
returns a small structured declaration; only the controller mutates the
workspace.
"""
from __future__ import annotations

from rescue_core import _ledger as _native_ledger
from rescue_core import _identity as _native_identity

import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from agent.config import (
    AGENT_LOGS_DIR,
    BASELINE_PATH,
    ENV_SUMMARY_PATH,
    EVALUATION_PROTOCOL_VERSION,
    FAILED_ROUNDS_PATH,
    FULL_EVAL_EPISODES_PER_SEED,
    FULL_EVAL_EPISODE_SEED_STRIDE,
    FULL_EVAL_SEEDS,
    GIT_AUTHOR_EMAIL,
    GIT_AUTHOR_NAME,
    GOAL_MEAN_DELTA_THRESHOLD,
    GOAL_STD_DELTA_MAX,
    MAX_PARALLEL_SEEDS,
    N_ENVS_PER_SEED,
    OPTIMIZATION_GRAPH_PATH,
    OPTIMIZATION_MEMORY_PATH,
    OPTIMIZER_LOCK_PATH,
    PROJECT_ROOT,
    RL_SCRIPT,
    RL_SUMMARY_PATH,
    ROOT_RL_RUN_NAME,
    ROOT_TRIAL_ID,
    RUN_DIR,
    RUN_TESTS_TIMEOUT,
    SEED_SUBPROCESS_TIMEOUT,
    SOTA_PATH,
    SYNTAX_CHECK_TIMEOUT,
    TEST_SCRIPT,
    THREADS_PER_PROC,
    TRIAL_COMMIT_FILES,
    full_eval_episode_seed_base,
    thread_limit_env,
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

COMPARISON_FNAME = "comparison_full.json"
PER_SEED_RESULT_FNAME = "rl_eval_results.json"

# Read tools that agents may call on source files. Environment source is
# deliberately excluded: env knowledge must come from env_summary.json.
SOURCE_READ_WHITELIST = (
    "scripts/rl.py",
    "tests/test.py",
    "scripts/heuristic.py",
    "scripts/eval_diagnostics.py",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _text_subprocess_env(*overrides: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for override in overrides:
        env.update(override)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    return env

def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"sha256:{digest}"


def eval_protocol_metadata() -> dict:
    return {
        "version": EVALUATION_PROTOCOL_VERSION,
        "training_seeds": list(FULL_EVAL_SEEDS),
        "episodes_per_seed": FULL_EVAL_EPISODES_PER_SEED,
        "episode_seed_stride": FULL_EVAL_EPISODE_SEED_STRIDE,
        "episode_seed_bases": {
            str(seed): full_eval_episode_seed_base(seed) for seed in FULL_EVAL_SEEDS
        },
        "paired": True,
        "std_scope": "training_seed_group_means",
    }


def eval_protocol_hash() -> str:
    canonical = json.dumps(eval_protocol_metadata(), sort_keys=True)
    return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


# ===================================================================
# Round context (set by the outer state machine before invoking agents)
# ===================================================================

@dataclass
class RoundContext:
    round_num: int = 0
    trial_id: str = ""
    parent_trial_id: str | None = None
    round_intent: str = ""
    round_output_dir: Path | None = None
    direction_output: dict = field(default_factory=dict)
    # ---- S3 candidate protocol (paths are RELATIVE to round_output_dir) ----
    expected_base_commit: str = ""
    run_session_id: str = ""
    candidate_manifest_path: str = ""
    editor_turn: int = 0
    active_transaction_id: str | None = None
    failure_packet_path: str = ""
    active_diff_path: str = ""
    active_diff_summary_path: str = ""
    final_diff_path: str = ""
    implementation_result_path: str = ""


_ROUND_CONTEXT = RoundContext()


def set_round_context(ctx: RoundContext) -> None:
    global _ROUND_CONTEXT
    _ROUND_CONTEXT = ctx


def get_round_context() -> RoundContext:
    return _ROUND_CONTEXT


# ===================================================================
# Optimizer lock (Step A0)
# ===================================================================

def _lock_holder_alive(path: Path) -> int | None:
    """Return the live holder pid recorded in the lock file, if any."""
    data = _read_json(path) or {}
    pid = data.get("pid")
    if not isinstance(pid, int):
        return None
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return None
    return pid if pid != os.getpid() else None


def acquire_optimizer_lock() -> dict:
    """Prevent concurrent optimizer runs via atomic lock-file creation.

    The lock file is created with O_CREAT|O_EXCL (atomic on POSIX and NTFS),
    so two processes can never both believe they created it. A lock whose
    recorded pid is dead is removed and re-acquired atomically.
    """
    AGENT_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"pid": os.getpid(), "acquired_at": _utc_now()}, ensure_ascii=False
    )
    for _ in range(2):
        try:
            fd = os.open(
                str(OPTIMIZER_LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_WRONLY
            )
        except FileExistsError:
            holder = _lock_holder_alive(OPTIMIZER_LOCK_PATH)
            if holder is not None:
                return {
                    "locked": False,
                    "error": f"another optimizer (pid={holder}) holds the lock",
                    "lock_path": str(OPTIMIZER_LOCK_PATH),
                }
            try:
                OPTIMIZER_LOCK_PATH.unlink()  # stale lock (dead pid): retry
            except OSError:
                pass
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        return {"locked": True, "lock_path": str(OPTIMIZER_LOCK_PATH)}
    return {
        "locked": False,
        "error": "could not atomically acquire optimizer lock",
        "lock_path": str(OPTIMIZER_LOCK_PATH),
    }


def release_optimizer_lock() -> dict:
    data = _read_json(OPTIMIZER_LOCK_PATH) or {}
    if data.get("pid") == os.getpid():
        try:
            OPTIMIZER_LOCK_PATH.unlink()
        except OSError:
            pass
        return {"released": True}
    return {"released": False}


# ===================================================================
# Git / state tools
# ===================================================================

def _git_run(args: list[str], check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(PROJECT_ROOT),
        check=check,
        env=_text_subprocess_env(),
    )


def _git_run_bytes(args: list[str]) -> subprocess.CompletedProcess:
    """Run Git without text decoding or newline translation."""
    return subprocess.run(
        ["git", *args],
        capture_output=True,
        cwd=str(PROJECT_ROOT),
        env=_text_subprocess_env(),
    )


def _atomic_write_bytes_preserving_mode(path: Path, content: bytes) -> None:
    """Atomically replace a tracked file while preserving its permission bits."""
    mode = stat.S_IMODE(path.stat().st_mode)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _canonicalize_trial_file(commit: str, rel_path: str) -> dict:
    """Materialize a tracked file as the commit's canonical Git blob.

    Git's clean filters decide whether the worktree file is logically equal to
    the commit. This tolerates platform EOL conversion while still rejecting
    real content drift. The final write makes all later byte-level SHA-256
    checks platform-independent.
    """
    base = _git_run(["rev-parse", "--verify", f"{commit}:{rel_path}"])
    if base.returncode != 0:
        return {"ok": True, "skipped": True, "path": rel_path}

    target = PROJECT_ROOT / rel_path
    if not target.is_file():
        return {"ok": False, "error": f"tracked trial file missing: {rel_path}"}

    worktree = _git_run(["hash-object", f"--path={rel_path}", "--", rel_path])
    if worktree.returncode != 0:
        return {
            "ok": False,
            "error": f"git hash-object failed for {rel_path}: {worktree.stderr[-500:]}",
        }
    base_oid = base.stdout.strip()
    if worktree.stdout.strip() != base_oid:
        return {
            "ok": False,
            "error": f"{rel_path} has real content changes after checkout",
        }

    blob = _git_run_bytes(["cat-file", "blob", base_oid])
    if blob.returncode != 0:
        error = blob.stderr.decode("utf-8", errors="replace")
        return {
            "ok": False,
            "error": f"git cat-file failed for {rel_path}: {error[-500:]}",
        }

    canonicalized = target.read_bytes() != blob.stdout
    if canonicalized:
        _atomic_write_bytes_preserving_mode(target, blob.stdout)
    return {
        "ok": True,
        "skipped": False,
        "path": rel_path,
        "canonicalized": canonicalized,
    }


def _git_current_commit() -> str | None:
    proc = _git_run(["rev-parse", "HEAD"])
    return proc.stdout.strip() if proc.returncode == 0 else None


def _git_current_branch() -> str | None:
    proc = _git_run(["rev-parse", "--abbrev-ref", "HEAD"])
    if proc.returncode != 0:
        return None
    name = proc.stdout.strip()
    return None if name == "HEAD" else name


def _git_branch_exists(branch: str) -> bool:
    if not branch:
        return False
    proc = _git_run(["rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"])
    return proc.returncode == 0


def get_current_git_state() -> dict:
    """Return current branch, commit, and dirty status."""
    status = _git_run(["status", "--porcelain"])
    return {
        "branch": _git_current_branch(),
        "commit": _git_current_commit(),
        "dirty": bool(status.stdout.strip()),
        "dirty_files": status.stdout.strip().splitlines()[:20],
    }


def ensure_gitignore_for_global_state() -> dict:
    """Verify agent_logs/ and run/ are git-ignored (infrastructure precondition).

    Ordinary trials must not modify .gitignore; if the check fails, the whole
    run fails explicitly and a maintainer must fix .gitignore once.
    """
    probes = {
        "agent_logs/": "agent_logs/optimization_graph.json",
        "run/": "run/agent_round_0001/probe.json",
    }
    missing = []
    for label, probe in probes.items():
        proc = _git_run(["check-ignore", "-q", probe])
        if proc.returncode != 0:
            missing.append(label)
    if missing:
        return {
            "gitignore_ready": False,
            "missing": missing,
            "error": (
                ".gitignore must ignore agent_logs/ and run/. This is a "
                "one-time infrastructure commit for the maintainer; ordinary "
                "trials will not modify .gitignore."
            ),
        }
    return {"gitignore_ready": True, "ignored_paths": ["agent_logs/", "run/"]}


def _restore_uncommitted_trial_files() -> None:
    """Discard uncommitted changes to trial-owned files only.

    Never touches agent_logs/ or run/ (both git-ignored) and never deletes
    global state. Untracked scripts/rl_summary.json is left in place.
    """
    tracked = [
        p for p in TRIAL_COMMIT_FILES
        if _git_run(["ls-files", "--error-unmatch", p]).returncode == 0
    ]
    if tracked:
        _git_run(["checkout", "--", *tracked])


def git_checkout_trial(trial_id: str) -> dict:
    """Deterministically check out the branch for ``trial_id``.

    Restores uncommitted modifications to trial files first, never touches
    ``agent_logs/`` or ``run/``, and verifies the resulting branch.
    """
    if not _git_branch_exists(trial_id):
        return {"checked_out": False, "error": f"branch not found: {trial_id}"}
    _restore_uncommitted_trial_files()
    proc = _git_run(["checkout", trial_id])
    if proc.returncode != 0:
        return {
            "checked_out": False,
            "error": f"git checkout failed: {proc.stderr[-800:]}",
        }
    branch = _git_current_branch()
    if branch != trial_id:
        return {
            "checked_out": False,
            "error": f"post-checkout branch mismatch: {branch} != {trial_id}",
        }
    commit = _git_current_commit()
    if not commit:
        return {"checked_out": False, "error": "unable to resolve post-checkout HEAD"}
    canonicalized_files = []
    for rel_path in TRIAL_COMMIT_FILES:
        normalized = _canonicalize_trial_file(commit, rel_path)
        if not normalized.get("ok"):
            return {
                "checked_out": False,
                "error": normalized.get("error", "trial file canonicalization failed"),
            }
        if normalized.get("canonicalized"):
            canonicalized_files.append(rel_path)
    return {
        "checked_out": True,
        "trial_id": trial_id,
        "branch": branch,
        "commit": commit,
        "canonicalized_files": canonicalized_files,
    }


def git_create_trial_branch(
    parent_trial_id: str,
    new_trial_id: str,
    round_num: int,
) -> dict:
    """Create a fresh trial branch from the parent and the round output dir."""
    if not _git_branch_exists(parent_trial_id):
        return {"created": False, "error": f"parent branch missing: {parent_trial_id}"}
    current = _git_current_branch()
    if current != parent_trial_id:
        result = git_checkout_trial(parent_trial_id)
        if not result.get("checked_out"):
            return {"created": False, "error": result.get("error")}
    proc = _git_run(["checkout", "-B", new_trial_id])
    if proc.returncode != 0:
        return {
            "created": False,
            "error": f"git checkout -B failed: {proc.stderr[-800:]}",
        }
    round_output_dir = RUN_DIR / f"agent_round_{round_num:04d}"
    (round_output_dir / "trace").mkdir(parents=True, exist_ok=True)
    return {
        "created": True,
        "new_trial_id": new_trial_id,
        "branch": new_trial_id,
        "base_commit": _git_current_commit(),
        "round_output_dir": str(round_output_dir),
    }


def git_restore_failed_trial(parent_trial_id: str | None) -> dict:
    """After a failed round, restore the worktree to the parent trial state."""
    _restore_uncommitted_trial_files()
    target = parent_trial_id if parent_trial_id and _git_branch_exists(parent_trial_id) else ROOT_TRIAL_ID
    if not _git_branch_exists(target):
        return {"restored": False, "error": f"no restore target branch: {target}"}
    result = git_checkout_trial(target)
    if not result.get("checked_out"):
        return {"restored": False, "error": result.get("error")}
    return {
        "restored": True,
        "branch": result.get("branch"),
        "canonicalized_files": result.get("canonicalized_files", []),
    }


def ensure_root_branch() -> dict:
    """Create the root trial branch from the current HEAD if missing."""
    if _git_branch_exists(ROOT_TRIAL_ID):
        return {"root_branch_ready": True, "created": False}
    proc = _git_run(["branch", ROOT_TRIAL_ID])
    if proc.returncode != 0:
        return {"root_branch_ready": False, "error": proc.stderr[-800:]}
    return {"root_branch_ready": True, "created": True}


# ===================================================================
# Summary tools: env_summary.json / rl_summary.json
# ===================================================================

ENV_SUMMARY_REQUIRED_KEYS = (
    "environment_overview",
    "observation_contract",
    "action_space_contract",
    "action_mask_contract",
    "reward_contract",
    "diagnostics_guide",
    "public_interfaces",
    "invariants",
)


def ensure_env_summary() -> dict:
    """Fail fast unless a valid scripts/env_summary.json exists (Step A3)."""
    if not ENV_SUMMARY_PATH.exists():
        return {
            "env_summary_ready": False,
            "error": (
                f"{ENV_SUMMARY_PATH} is missing. It must be generated before "
                "running the optimizer (it is the agents' only entry point to "
                "environment knowledge)."
            ),
        }
    data = _read_json(ENV_SUMMARY_PATH)
    if data is None:
        return {"env_summary_ready": False, "error": "env_summary.json is not valid JSON"}
    missing = [k for k in ENV_SUMMARY_REQUIRED_KEYS if k not in data]
    if missing:
        return {
            "env_summary_ready": False,
            "error": f"env_summary.json missing required keys: {missing}",
        }
    return {"env_summary_ready": True, "path": str(ENV_SUMMARY_PATH)}


def write_env_summary(data: dict) -> dict:
    """Maintainer-only helper to write scripts/env_summary.json."""
    _write_json_atomic(ENV_SUMMARY_PATH, data)
    return {"written": True, "path": str(ENV_SUMMARY_PATH)}


def validate_rl_summary_hash() -> dict:
    """Check rl_summary.rl_code_hash against sha256(scripts/rl.py)."""
    return _native_identity.validate_rl_summary_hash(sys.modules[__name__])


def write_rl_summary(proposal: dict) -> dict:
    """Write scripts/rl_summary.json from an RLSummaryProposal dict.

    The canonical ``rl_code_hash`` is recomputed here from the current
    scripts/rl.py; the summarizer agent's own hash value is ignored.
    """
    return _native_identity.write_rl_summary(sys.modules[__name__], proposal)


# ===================================================================
# LLM-visible read-only tools (return JSON strings)
# ===================================================================
# Read-once guard: "read each source at most once per task" used to be a
# prompt-only rule, and some models ignore it — round 4 re-read the same
# 9-20KB JSON payloads up to 12 times, flooding their own context. The
# guard makes the rule deterministic: the first successful call returns
# the full content, repeated calls return a short reminder instead.
# ``reset_read_once_guard`` is called before every agent invocation
# attempt (one conversation = one scope).

_READ_ONCE_SEEN: set[str] = set()


def reset_read_once_guard() -> None:
    """Clear the read-once guard before a fresh agent conversation."""
    _READ_ONCE_SEEN.clear()


def _read_once_repeat(key: str) -> str | None:
    if key in _READ_ONCE_SEEN:
        return json.dumps(
            {
                "note": (
                    f"{key} was already returned earlier in this conversation. "
                    "Reuse the content already in your context; repeated reads "
                    "return nothing new."
                )
            }
        )
    return None


def read_env_summary() -> str:
    """Read scripts/env_summary.json — the canonical earthquake-rescue
    environment knowledge for this project (observation/action/mask/reward
    contracts, diagnostics guide, invariants). Returns full content only on
    the first call; repeated calls return a short reminder note."""
    repeat = _read_once_repeat("read_env_summary")
    if repeat is not None:
        return repeat
    data = _read_json(ENV_SUMMARY_PATH)
    if data is None:
        return json.dumps({"error": "env_summary.json missing or unparseable"})
    _READ_ONCE_SEEN.add("read_env_summary")
    return json.dumps(data, ensure_ascii=False)


def read_rl_summary() -> str:
    """Read scripts/rl_summary.json — the structured summary of the current
    RL algorithm state (fingerprint, modifiable regions, constraints). The
    hash is verified against scripts/rl.py; a stale summary returns an error
    instead of stale content. Returns full content only on the first call;
    repeated calls return a short reminder note."""
    repeat = _read_once_repeat("read_rl_summary")
    if repeat is not None:
        return repeat
    check = validate_rl_summary_hash()
    if not check.get("valid"):
        return json.dumps({"error": f"rl_summary unusable: {check.get('reason')}"})
    data = _read_json(RL_SUMMARY_PATH)
    _READ_ONCE_SEEN.add("read_rl_summary")
    return json.dumps(data, ensure_ascii=False)


def _numbered_lines(text: str) -> str:
    """Prefix each line with its 1-based line number, e.g. '   531| ...'.

    This lets callers compute exact unified-diff hunk line ranges without
    having to count lines themselves. The 'LINE_NO| ' prefix is metadata
    only — it is not part of the file content and must never be copied into
    a diff/patch.
    """
    lines = text.splitlines()
    width = max(len(str(len(lines))), 4)
    return "\n".join(f"{i:>{width}}| {line}" for i, line in enumerate(lines, start=1))


def read_source_file(rel_path: str) -> str:
    """Read one whitelisted project source file (e.g. 'scripts/rl.py',
    'tests/test.py'). Returns JSON with 'path' and 'content'. Each line of
    'content' is prefixed with its 1-based line number as 'LINE_NO| '
    (e.g. '   531| def read_source_file...') so line numbers for diff hunks
    can be read off directly instead of counted by hand. That prefix is
    metadata only: strip it before using the line as diff/patch content.
    Environment source is not readable — use read_env_summary instead. Each
    file returns full content only on the first call; repeated calls return
    a short reminder note."""
    raw = str(rel_path).strip().replace("\\", "/").lstrip("/")
    if raw not in SOURCE_READ_WHITELIST:
        return json.dumps(
            {
                "error": f"'{raw}' is not readable",
                "readable_files": list(SOURCE_READ_WHITELIST),
            }
        )
    repeat = _read_once_repeat(f"read_source_file:{raw}")
    if repeat is not None:
        return repeat
    path = PROJECT_ROOT / raw
    if not path.is_file():
        return json.dumps({"error": f"file not found: {raw}"})
    text = path.read_text(encoding="utf-8", errors="replace")
    _READ_ONCE_SEEN.add(f"read_source_file:{raw}")
    return json.dumps(
        {
            "path": raw,
            "content": _numbered_lines(text),
            "note": (
                "Each line is prefixed with 'LINE_NO| ' (metadata only, not "
                "part of the file). Use these numbers for unified-diff hunk "
                "headers, but never include the 'LINE_NO| ' prefix itself in "
                "a diff's context/added/removed lines."
            ),
        },
        ensure_ascii=False,
    )


def read_optimization_graph() -> str:
    """Read the graph revision, concise trial evidence, and all graph edges."""
    repeat = _read_once_repeat("read_optimization_graph")
    if repeat is not None:
        return repeat
    data = _read_json(OPTIMIZATION_GRAPH_PATH)
    if data is None:
        return json.dumps({"error": "optimization_graph.json missing"})
    fingerprint_fields = (
        "algorithm_family",
        "algorithm_variant",
        "implementation_framework",
    )
    result = {
        "graph_revision": data.get("graph_revision"),
        "nodes": {
            trial_id: {
                "rl_code_fingerprint": {
                    key: fingerprint[key]
                    for key in fingerprint_fields
                    if key in fingerprint
                },
                "metrics": node.get("metrics", {}),
                "diagnosis": node.get("diagnosis"),
            }
            for trial_id, node in data.get("nodes", {}).items()
            for fingerprint in (node.get("rl_code_fingerprint") or {},)
        },
        "edges": data.get("edges", []),
    }
    _READ_ONCE_SEEN.add("read_optimization_graph")
    return json.dumps(result, ensure_ascii=False)


def read_previous_memory() -> str:
    """Read agent_logs/optimization_memory.json — the previous round's
    compressed decision recommendations (may not exist yet). Returns full
    content only on the first call in a conversation."""
    repeat = _read_once_repeat("read_previous_memory")
    if repeat is not None:
        return repeat
    data = _read_json(OPTIMIZATION_MEMORY_PATH)
    if data is None:
        return json.dumps({"note": "no previous optimization_memory.json"})
    _READ_ONCE_SEEN.add("read_previous_memory")
    return json.dumps(data, ensure_ascii=False)


def read_sota() -> str:
    """Read agent_logs/SOTA.json — the current best evaluated trial. Returns
    full content only on the first call in a conversation."""
    repeat = _read_once_repeat("read_sota")
    if repeat is not None:
        return repeat
    data = _read_json(SOTA_PATH)
    if data is None:
        return json.dumps({"note": "no SOTA recorded yet"})
    _READ_ONCE_SEEN.add("read_sota")
    return json.dumps(data, ensure_ascii=False)


def read_baseline() -> str:
    """Read agent_logs/baseline_heuristic.json — the frozen heuristic
    baseline metrics that every trial is compared against."""
    data = _read_json(BASELINE_PATH)
    if data is None:
        return json.dumps({"error": "baseline_heuristic.json missing"})
    # Strip bulky per-episode arrays for LLM consumption.
    slim = {k: v for k, v in data.items() if k != "per_seed_episode_rescue_ratios"}
    return json.dumps(slim, ensure_ascii=False)


def read_memory_recommendation_tool() -> str:
    """Read the memory recommendation block selected for the current round
    intent (exploit_current_code or structural_exploration). Returns full
    content only on the first call; repeated calls return a short reminder
    note."""
    repeat = _read_once_repeat("read_memory_recommendation_tool")
    if repeat is not None:
        return repeat
    ctx = get_round_context()
    result = read_memory_recommendation(ctx.round_intent or "exploit_current_code")
    _READ_ONCE_SEEN.add("read_memory_recommendation_tool")
    return json.dumps(result, ensure_ascii=False)


def read_edit_plan() -> str:
    """Read the DirectionOutput edit plan for the current round (the plan the
    editor must implement and the conformance reviewer must check against)."""
    ctx = get_round_context()
    if not ctx.direction_output:
        return json.dumps({"error": "no edit plan in current round context"})
    return json.dumps(ctx.direction_output, ensure_ascii=False)


def read_candidate_diff_summary() -> str:
    """Read the program-generated summary of the CURRENT candidate diff for
    this round (stats, hunk headers, bounded preview). This is the real diff
    the conformance reviewer must audit."""
    ctx = get_round_context()
    if ctx.round_output_dir is None or not ctx.active_diff_summary_path:
        return json.dumps({"error": "no active candidate diff summary"})
    path = Path(ctx.round_output_dir) / ctx.active_diff_summary_path
    data = _read_json(path)
    if data is None:
        return json.dumps({"error": f"no candidate diff summary at {path.name}"})
    return json.dumps(data, ensure_ascii=False)


def read_diff_summary() -> str:
    """Read the deterministic summary of this round's FINAL frozen diff
    (changed-line stats, hunk headers, bounded preview). Only available once
    S3 has frozen the implementation."""
    ctx = get_round_context()
    if ctx.round_output_dir is None:
        return json.dumps({"error": "no active round"})
    round_dir = Path(ctx.round_output_dir)
    impl = _read_json(round_dir / ctx.implementation_result_path) if ctx.implementation_result_path else None
    summary_rel = (impl or {}).get("final_diff_summary_path")
    if not summary_rel:
        return json.dumps({"error": "no frozen implementation result for this round"})
    data = _read_json(round_dir / summary_rel)
    if data is None:
        return json.dumps({"error": f"final diff summary missing at {summary_rel}"})
    return json.dumps(data, ensure_ascii=False)


def load_comparison_full_metrics() -> str:
    """Load the canonical comparison_full.json for the current round: RL vs
    frozen heuristic baseline metrics, paired deltas, and aggregated
    diagnostics. This is the only valid source of evaluation conclusions."""
    ctx = get_round_context()
    if ctx.round_output_dir is None:
        return json.dumps({"error": "no active round"})
    path = Path(ctx.round_output_dir) / COMPARISON_FNAME
    data = _read_json(path)
    if data is None:
        return json.dumps({"error": f"missing or unparseable {path}"})
    slim = dict(data)
    diag = slim.get("diagnostics")
    if isinstance(diag, dict) and "per_seed" in diag:
        slim["diagnostics"] = {k: v for k, v in diag.items() if k != "per_seed"}
    return json.dumps(slim, ensure_ascii=False)


# ===================================================================
# Graph / memory / SOTA state
# ===================================================================

def _initial_graph() -> dict:
    return _native_ledger._initial_graph(sys.modules[__name__])


def _load_graph() -> dict:
    return _native_ledger._load_graph(sys.modules[__name__])


def _bump_graph_revision(graph: dict) -> None:
    return _native_ledger._bump_graph_revision(sys.modules[__name__], graph)


def graph_exists() -> bool:
    return _native_ledger.graph_exists(sys.modules[__name__])


def init_graph_with_root_node(proposal: dict, root_metrics: dict, root_commit: str | None) -> dict:
    """Initialize optimization_graph.json with the trial_0000 root node."""
    return _native_ledger.init_graph_with_root_node(sys.modules[__name__], proposal, root_metrics, root_commit)


def successful_trial_ids() -> list[str]:
    return _native_ledger.successful_trial_ids(sys.modules[__name__])


def successful_round_count() -> int:
    """Number of successfully finalized optimization rounds (root excluded).

    Used by the intent schedule (B1): only rounds that actually produced a
    succeeded graph node advance the schedule, so a failed round is retried
    with the same intent instead of silently skipping it.
    """
    return _native_ledger.successful_round_count(sys.modules[__name__])


def next_round_num() -> int:
    return _native_ledger.next_round_num(sys.modules[__name__])


def _advance_round_counter(round_num: int) -> None:
    """Advance graph.next_round_num past ``round_num`` without adding nodes."""
    return _native_ledger._advance_round_counter(sys.modules[__name__], round_num)


def read_memory_recommendation(round_intent: str) -> dict:
    """Deterministically extract the intent block for this round from memory.

    Guarantees the recommended parent is a successful graph node; falls back
    to backup parent, then SOTA, then root.
    """
    return _native_ledger.read_memory_recommendation(sys.modules[__name__], round_intent)


def write_optimization_memory(memory: dict) -> dict:
    """Write agent_logs/optimization_memory.json (validated upstream)."""
    return _native_ledger.write_optimization_memory(sys.modules[__name__], memory)


def memory_exists() -> bool:
    return _native_ledger.memory_exists(sys.modules[__name__])


def update_sota(trial_id: str, metrics: dict, git_commit: str | None) -> dict:
    """Update SOTA.json when the trial beats the current SOTA mean."""
    return _native_ledger.update_sota(sys.modules[__name__], trial_id, metrics, git_commit)


def record_failed_trial(round_num: int, trial_id: str, parent_trial_id: str | None, round_status: str, failure_summary: str) -> dict:
    """Append a failed round record to agent_logs/failed_rounds.jsonl."""
    return _native_ledger.record_failed_trial(sys.modules[__name__], round_num, trial_id, parent_trial_id, round_status, failure_summary)


# ===================================================================
# S3 restricted candidate editor tools (bound to a per-turn session)
# ===================================================================
# The editor sees only these read tools. They are bound to the active
# EditorTurnSession installed by agent/s3_controller.py before each editor
# invocation. All limits are program-enforced hard budgets.

MAX_CANDIDATE_READ_LINES = 200
MAX_CANDIDATE_READ_CHARS = 20_000
MAX_CANDIDATE_SEARCH_QUERY_CHARS = 200
MAX_CANDIDATE_SEARCH_MATCHES = 20


@dataclass
class EditorTurnSession:
    """Mutable per-turn binding between editor tools and the workspace."""

    workspace: object  # CandidateWorkspace (untyped to avoid import cycle)
    transaction_id: str
    editor_turn: int
    read_bytes_used: int = 0
    # Replacements staged via stage_replacement (list[ExactReplacement]).
    # The controller merges them with the final declaration into the
    # CandidateTurnSubmission it applies.
    staged: list = field(default_factory=list)
    # Last stage_replacement rejection, echoed into the failure packet when
    # the editor declares status='updated' without any staged replacement.
    last_stage_error: str | None = None


_EDITOR_SESSION: EditorTurnSession | None = None


def set_editor_turn_session(session: EditorTurnSession | None) -> None:
    global _EDITOR_SESSION
    _EDITOR_SESSION = session


def get_editor_turn_session() -> EditorTurnSession | None:
    return _EDITOR_SESSION


def _editor_session_or_error() -> tuple[EditorTurnSession | None, str | None]:
    session = _EDITOR_SESSION
    if session is None:
        return None, json.dumps({"error": "no active editor turn session"})
    return session, None


def _candidate_response_meta(session: EditorTurnSession) -> dict:
    manifest = session.workspace.read_manifest()
    return {
        "candidate_revision": manifest.revision,
        "current_file_sha256": manifest.current_file_sha256,
    }


def _charge_read_budget(session: EditorTurnSession, payload: str) -> str | None:
    from agent.config import MAX_EDITOR_READ_BYTES_PER_TURN

    size = len(payload.encode("utf-8"))
    if session.read_bytes_used + size > MAX_EDITOR_READ_BYTES_PER_TURN:
        return json.dumps(
            {
                "error": (
                    "per-turn read budget exhausted "
                    f"({MAX_EDITOR_READ_BYTES_PER_TURN} bytes); return your "
                    "structured proposal with what you already know"
                )
            }
        )
    session.read_bytes_used += size
    return None


def read_candidate_source_range(start_line: int, end_line: int) -> str:
    """Read a line range of the candidate scripts/rl.py (1-based, inclusive).
    Max 200 lines / 20,000 chars per call; per-turn read budget 64 KiB.
    Each line is prefixed with 'LINE_NO| ' metadata (never part of content).
    The response carries the current candidate revision and file SHA-256."""
    session, err = _editor_session_or_error()
    if err:
        return err
    try:
        start = int(start_line)
        end = int(end_line)
    except (TypeError, ValueError):
        return json.dumps({"error": "start_line/end_line must be integers"})
    if start < 1 or end < start:
        return json.dumps({"error": "require 1 <= start_line <= end_line"})
    if end - start + 1 > MAX_CANDIDATE_READ_LINES:
        return json.dumps(
            {"error": f"range exceeds {MAX_CANDIDATE_READ_LINES} lines per call"}
        )
    text = session.workspace.candidate_path.read_text(
        encoding="utf-8", errors="replace"
    )
    lines = text.splitlines()
    if start > len(lines):
        return json.dumps(
            {"error": f"start_line {start} beyond end of file ({len(lines)} lines)"}
        )
    chunk_lines = lines[start - 1 : min(end, len(lines))]
    width = max(len(str(len(lines))), 4)
    numbered = "\n".join(
        f"{i:>{width}}| {line}"
        for i, line in enumerate(chunk_lines, start=start)
    )
    truncated = False
    if len(numbered) > MAX_CANDIDATE_READ_CHARS:
        numbered = numbered[:MAX_CANDIDATE_READ_CHARS]
        truncated = True
    payload = json.dumps(
        {
            "file": session.workspace.editable_file,
            "start_line": start,
            "end_line": min(end, len(lines)),
            "total_lines": len(lines),
            "content": numbered,
            "truncated": truncated,
            **_candidate_response_meta(session),
        },
        ensure_ascii=False,
    )
    budget_err = _charge_read_budget(session, payload)
    return budget_err if budget_err else payload


def search_candidate_source(query: str) -> str:
    """Search the candidate scripts/rl.py for a LITERAL substring (no regex).
    Query max 200 chars; returns at most 20 matches with line numbers and the
    matching line text. The response carries revision and file SHA-256."""
    session, err = _editor_session_or_error()
    if err:
        return err
    query = str(query)
    if not query:
        return json.dumps({"error": "query must be non-empty"})
    if len(query) > MAX_CANDIDATE_SEARCH_QUERY_CHARS:
        return json.dumps(
            {"error": f"query exceeds {MAX_CANDIDATE_SEARCH_QUERY_CHARS} chars"}
        )
    text = session.workspace.candidate_path.read_text(
        encoding="utf-8", errors="replace"
    )
    matches = []
    truncated = False
    for lineno, line in enumerate(text.splitlines(), start=1):
        if query in line:
            if len(matches) >= MAX_CANDIDATE_SEARCH_MATCHES:
                truncated = True
                break
            matches.append({"line": lineno, "text": line[:400]})
    payload = json.dumps(
        {
            "file": session.workspace.editable_file,
            "query": query,
            "matches": matches,
            "match_count": len(matches),
            "truncated": truncated,
            **_candidate_response_meta(session),
        },
        ensure_ascii=False,
    )
    budget_err = _charge_read_budget(session, payload)
    return budget_err if budget_err else payload


def preview_candidate_diff() -> str:
    """Preview the CURRENT cumulative candidate diff vs the base commit:
    per-file stats, hunk headers, and a bounded text preview (never the full
    diff). The response carries revision and file SHA-256."""
    from agent.config import MAX_EDITOR_DIFF_PREVIEW_CHARS

    session, err = _editor_session_or_error()
    if err:
        return err
    ws = session.workspace
    manifest = ws.read_manifest()
    proc = subprocess.run(
        ["git", "diff", manifest.base_commit, "--", ws.editable_file],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(ws.project_root),
        env=_text_subprocess_env(),
    )
    diff_text = proc.stdout or ""
    hunk_headers = [l for l in diff_text.splitlines() if l.startswith("@@")]
    added = sum(
        1
        for l in diff_text.splitlines()
        if l.startswith("+") and not l.startswith("+++")
    )
    removed = sum(
        1
        for l in diff_text.splitlines()
        if l.startswith("-") and not l.startswith("---")
    )
    preview = diff_text[:MAX_EDITOR_DIFF_PREVIEW_CHARS]
    payload = json.dumps(
        {
            "file": ws.editable_file,
            "added_lines": added,
            "removed_lines": removed,
            "hunk_headers": hunk_headers[:40],
            "preview": preview,
            "preview_truncated": len(diff_text) > MAX_EDITOR_DIFF_PREVIEW_CHARS,
            **_candidate_response_meta(session),
        },
        ensure_ascii=False,
    )
    budget_err = _charge_read_budget(session, payload)
    return budget_err if budget_err else payload


def stage_replacement(old_lines: list[str], new_lines: list[str]) -> str:
    """Stage ONE exact replacement of the candidate scripts/rl.py for this
    turn. old_lines/new_lines are arrays of single source lines (one array
    element per line, NO newline characters, never the 'LINE_NO| ' read
    prefix); they are joined with newlines and matched EXACTLY. old_lines
    must occur exactly once in the file. Insert = new_lines repeats old_lines
    plus the added lines; delete = new_lines []. The whole staged batch is
    re-validated immediately: on error nothing is staged and the reason is
    returned. Staged replacements are applied atomically by the controller
    after your final declaration."""
    from agent.candidate_workspace import OperationRejected, apply_exact_replacements
    from agent.schemas import ExactReplacement

    session, err = _editor_session_or_error()
    if err:
        return err

    def _reject(message: str) -> str:
        session.last_stage_error = message
        return json.dumps(
            {"staged": False, "error": message, "staged_count": len(session.staged)},
            ensure_ascii=False,
        )

    for name, lines in (("old_lines", old_lines), ("new_lines", new_lines)):
        if not isinstance(lines, list) or any(
            not isinstance(line, str) for line in lines
        ):
            return _reject(f"{name} must be an array of strings")
        if any("\n" in line or "\r" in line for line in lines):
            return _reject(
                f"every {name} element must be ONE line without newline "
                "characters (split multi-line text into array elements)"
            )
    try:
        rep = ExactReplacement(old="\n".join(old_lines), new="\n".join(new_lines))
    except Exception as exc:  # pydantic length bounds
        return _reject(f"replacement rejected by schema: {str(exc)[:400]}")

    snapshot = session.workspace.candidate_path.read_text(
        encoding="utf-8", errors="replace"
    )
    try:
        apply_exact_replacements(snapshot, [*session.staged, rep])
    except OperationRejected as exc:
        return _reject(exc.message)

    session.staged.append(rep)
    session.last_stage_error = None
    return json.dumps(
        {
            "staged": True,
            "replacement_index": len(session.staged) - 1,
            "staged_count": len(session.staged),
            "old_chars": len(rep.old),
            "new_chars": len(rep.new),
            **_candidate_response_meta(session),
        },
        ensure_ascii=False,
    )


def discard_staged_replacements() -> str:
    """Discard ALL replacements staged so far this turn (e.g. after deciding
    a staged edit was wrong). The candidate file itself is untouched."""
    session, err = _editor_session_or_error()
    if err:
        return err
    discarded = len(session.staged)
    session.staged.clear()
    return json.dumps({"discarded": discarded, "staged_count": 0})


# ===================================================================
# Syntax / test gates
# ===================================================================

# Full failing-gate logs are persisted to disk for inspection; keep a generous
# tail bound so a runaway training loop cannot bloat the session directory.
FULL_GATE_LOG_MAX_CHARS = 100_000


def _error_excerpt(text: str, limit: int = 2000) -> str:
    """Bounded excerpt of a failing gate log that preserves the error signal.

    Blind head/tail slicing can drop the actual failure: the traceback sits at
    the END of the log while the ``[FAIL] <test>`` summary lines sit before
    it, and both can be pushed out of a fixed-size window by verbose training
    output (progress tables, PASS lines). Keep the failure-marker lines plus
    the last traceback block — the final exception line above all — and only
    fall back to plain tail truncation when no markers are found.
    """
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    markers = [
        line
        for line in text.splitlines()
        if line.startswith("[FAIL]")
        or line.startswith("failed:")
        or re.search(r"\d+\s+tests?\s+(?:passed|failed)", line, re.IGNORECASE)
    ]
    header = "\n".join(markers[:10])[:600]
    tb_start = text.rfind("Traceback (most recent call last):")
    core = text[tb_start:] if tb_start != -1 else text
    budget = limit - len(header) - 32
    if len(core) > budget:
        # Keep the start of the block (outermost failing call site) and the
        # end (the exception type and message).
        head_len = budget // 3
        core = core[:head_len] + "\n...[truncated]...\n" + core[head_len - budget:]
    excerpt = f"{header}\n...\n{core}" if header else core
    return excerpt[-limit:]


def run_syntax_check() -> dict:
    """Import-only syntax check of scripts/rl.py public interfaces."""
    cmd = [
        sys.executable,
        "-c",
        "from scripts.rl import RLTrainer, TrainConfig, make_env; print('ok')",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=SYNTAX_CHECK_TIMEOUT,
            cwd=str(PROJECT_ROOT),
            env=_text_subprocess_env(thread_limit_env()),
        )
        if proc.returncode == 0:
            return {"passed": True, "output": proc.stdout[-2000:]}
        combined = f"{proc.stdout}\n{proc.stderr}".strip()
        return {
            "passed": False,
            "output": _error_excerpt(combined),
            "full_output": combined[-FULL_GATE_LOG_MAX_CHARS:],
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "output": f"syntax check timed out after {SYNTAX_CHECK_TIMEOUT}s"}


def run_edit_tests() -> dict:
    """Run the fixed project test entrypoint tests/test.py (only)."""
    cmd = [sys.executable, str(TEST_SCRIPT)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=RUN_TESTS_TIMEOUT,
            cwd=str(PROJECT_ROOT),
            env=_text_subprocess_env(thread_limit_env()),
        )
    except subprocess.TimeoutExpired:
        return {
            "tests_passed": False,
            "test_count": 0,
            "error_summary": f"tests timed out after {RUN_TESTS_TIMEOUT}s",
        }
    combined = f"{proc.stdout}\n{proc.stderr}".strip()
    passed = proc.returncode == 0
    test_count = 0
    match = re.search(r"(\d+)\s+tests?\s+passed", combined, re.IGNORECASE)
    if match:
        test_count = int(match.group(1))
    return {
        "tests_passed": passed,
        "test_count": test_count,
        "error_summary": None if passed else _error_excerpt(combined),
        "full_output": None if passed else combined[-FULL_GATE_LOG_MAX_CHARS:],
    }


# ===================================================================
# Evaluation tools
# ===================================================================

def _baseline_valid(data: dict | None) -> bool:
    return _native_identity._baseline_valid(sys.modules[__name__], data)


def ensure_heuristic_baseline() -> dict:
    """Run/reuse the frozen heuristic baseline on the paired episode banks."""
    data = _read_json(BASELINE_PATH)
    if _baseline_valid(data):
        return {
            "baseline_ready": True,
            "baseline_path": str(BASELINE_PATH),
            "mean_rescue_ratio": data["mean_rescue_ratio"],
            "std_rescue_ratio": data["std_rescue_ratio"],
            "eval_protocol_hash": data["eval_protocol_hash"],
            "reused_cache": True,
        }

    import numpy as np

    from scripts.heuristic import HeuristicPolicy, evaluate_policy
    from scripts.quake_rescue_env import EnvConfig, QuakeRescueEnv

    policy = HeuristicPolicy()
    per_seed_means: dict[str, float] = {}
    per_seed_episode_ratios: dict[str, list[float]] = {}
    all_ratios: list[float] = []

    for seed in FULL_EVAL_SEEDS:
        env = QuakeRescueEnv(EnvConfig(seed=seed))
        results = evaluate_policy(
            env,
            policy,
            n_episodes=FULL_EVAL_EPISODES_PER_SEED,
            seed=full_eval_episode_seed_base(seed),
        )
        ratios = [float(v) for v in results["episode_rescue_ratios"]]
        per_seed_episode_ratios[str(seed)] = ratios
        per_seed_means[str(seed)] = round(float(np.mean(ratios)), 4)
        all_ratios.extend(ratios)

    seed_means = list(per_seed_means.values())
    baseline = {
        "policy": "heuristic",
        "evaluation_protocol_version": EVALUATION_PROTOCOL_VERSION,
        "eval_protocol_hash": eval_protocol_hash(),
        "evaluation_protocol": eval_protocol_metadata(),
        "mean_rescue_ratio": round(float(np.mean(all_ratios)), 4),
        "std_rescue_ratio": round(float(np.std(seed_means)), 4),
        "episode_std_rescue_ratio": round(float(np.std(all_ratios)), 4),
        "per_seed_means": per_seed_means,
        "per_seed_episode_rescue_ratios": per_seed_episode_ratios,
        "frozen_at": _utc_now(),
    }
    _write_json_atomic(BASELINE_PATH, baseline)
    return {
        "baseline_ready": True,
        "baseline_path": str(BASELINE_PATH),
        "mean_rescue_ratio": baseline["mean_rescue_ratio"],
        "std_rescue_ratio": baseline["std_rescue_ratio"],
        "eval_protocol_hash": baseline["eval_protocol_hash"],
        "reused_cache": False,
    }


def run_seed_training_subprocess(
    seed: int,
    seed_dir: Path,
    episodes_per_seed: int = FULL_EVAL_EPISODES_PER_SEED,
    timeout: int = SEED_SUBPROCESS_TIMEOUT,
    implementation_id: str | None = None,
) -> dict:
    """Train + evaluate one seed in an isolated subprocess.

    The child imports RLTrainer/TrainConfig with editor-modified defaults but
    ``n_envs`` is pinned from agent config so parallelism cannot be silently
    changed via scripts/rl.py. Writes rl_eval_results.json into seed_dir,
    stamped with the implementation id, the eval protocol hash, and the hash
    of the scripts/rl.py the subprocess ACTUALLY imported.
    """
    seed_dir.mkdir(parents=True, exist_ok=True)
    base = full_eval_episode_seed_base(seed)
    script = (
        "import sys, os, json, hashlib, traceback\n"
        f"sys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
        "try:\n"
        "    import torch\n"
        f"    torch.set_num_threads({int(THREADS_PER_PROC)})\n"
        "    from scripts.quake_rescue_env import EnvConfig\n"
        "    import scripts.rl as _rl_module\n"
        "    from scripts.rl import RLTrainer, TrainConfig\n"
        f"    seed = {int(seed)}\n"
        f"    seed_dir = {str(seed_dir)!r}\n"
        f"    eps = {int(episodes_per_seed)}\n"
        f"    base = {int(base)}\n"
        "    _rl_path = _rl_module.__file__\n"
        "    with open(_rl_path, 'rb') as _f:\n"
        "        _rl_hash = 'sha256:' + hashlib.sha256(_f.read()).hexdigest()\n"
        "    os.makedirs(seed_dir, exist_ok=True)\n"
        "    env_cfg = EnvConfig(seed=seed)\n"
        f"    train_cfg = TrainConfig(seed=seed, n_envs={int(N_ENVS_PER_SEED)})\n"
        "    trainer = RLTrainer(env_cfg, train_cfg, output_dir=seed_dir)\n"
        "    train_time = trainer.train()\n"
        "    results = trainer.evaluate(n_episodes=eps, seed=base)\n"
        f"    results['evaluation_protocol_version'] = {EVALUATION_PROTOCOL_VERSION!r}\n"
        "    results['evaluation_training_seed'] = seed\n"
        "    results['evaluation_episode_seed_base'] = base\n"
        "    results['evaluation_episode_seeds'] = list(range(base, base + eps))\n"
        f"    results['implementation_id'] = {implementation_id!r}\n"
        f"    results['eval_protocol_hash'] = {eval_protocol_hash()!r}\n"
        "    results['rl_source_sha256'] = _rl_hash\n"
        "    try:\n"
        "        from scripts.eval_diagnostics import run_diagnostic_rollout\n"
        "        results['diagnostics'] = run_diagnostic_rollout(trainer, n_episodes=eps, seed=base, deterministic=True)\n"
        "    except Exception:\n"
        "        traceback.print_exc()\n"
        "        results['diagnostics'] = {'available': False, 'error': 'diagnostic_rollout_failed'}\n"
        "    trainer.save_results(results, train_time)\n"
        "    print('SEED_OK', json.dumps({'mean_rescue_ratio': results['mean_rescue_ratio']}))\n"
        "except Exception:\n"
        "    traceback.print_exc()\n"
        "    sys.exit(1)\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=str(PROJECT_ROOT),
            env=_text_subprocess_env(thread_limit_env()),
        )
        return {
            "seed": seed,
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout_tail": (proc.stdout or "")[-2000:],
            "stderr_tail": (proc.stderr or "")[-2000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "seed": seed,
            "ok": False,
            "returncode": -1,
            "stdout_tail": (exc.stdout or "")[-2000:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": f"TimeoutExpired after {timeout}s",
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "seed": seed,
            "ok": False,
            "returncode": -1,
            "stdout_tail": "",
            "stderr_tail": f"subprocess error: {exc}",
        }


def _seed_result_complete(round_dir: Path, seed: int, implementation_id: str | None=None, source_sha256: str | None=None) -> bool:
    """True iff an existing seed result may be reused for THIS implementation.

    Reuse requires the implementation id, the actually-imported source hash,
    the eval protocol hash, and the seed/episode protocol to all match.
    """
    return _native_identity._seed_result_complete(sys.modules[__name__], round_dir, seed, implementation_id, source_sha256)


def _avg_numeric_tree(values: list):
    """Average identically-shaped JSON metric trees (dicts/lists/numbers)."""
    import numpy as np

    first = values[0]
    if isinstance(first, bool):
        return first
    if isinstance(first, dict):
        keys: list = []
        for value in values:
            if isinstance(value, dict):
                for key in value:
                    if key not in keys:
                        keys.append(key)
        return {
            key: _avg_numeric_tree(
                [v[key] for v in values if isinstance(v, dict) and key in v]
            )
            for key in keys
        }
    if isinstance(first, list):
        arrays = [v for v in values if isinstance(v, list)]
        if (
            arrays
            and all(len(a) == len(arrays[0]) for a in arrays)
            and all(
                isinstance(x, (int, float)) and not isinstance(x, bool)
                for a in arrays
                for x in a
            )
        ):
            return [
                round(float(np.mean([a[i] for a in arrays])), 4)
                for i in range(len(arrays[0]))
            ]
        return first
    if isinstance(first, (int, float)):
        nums = [
            float(v)
            for v in values
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        return round(float(np.mean(nums)), 4) if nums else first
    return first


def _aggregate_diagnostics(per_seed: dict[str, dict]) -> dict:
    usable = {
        seed: diag
        for seed, diag in per_seed.items()
        if isinstance(diag, dict) and diag.get("available") is True
    }
    if not usable:
        return {"available": False, "per_seed": per_seed}
    return {
        "available": True,
        "seeds": sorted(usable.keys()),
        "mean": _avg_numeric_tree(list(usable.values())),
        "per_seed": per_seed,
    }


def aggregate_seed_results(
    round_output_dir: Path,
    trial_id: str,
    parent_trial_id: str | None,
    implementation_id: str | None = None,
    frozen_source_sha256: str | None = None,
) -> dict:
    """Aggregate per-seed results into the canonical comparison_full.json."""
    import numpy as np

    round_dir = Path(round_output_dir)
    baseline = _read_json(BASELINE_PATH)
    if not _baseline_valid(baseline):
        return {"error": "frozen heuristic baseline missing or protocol-stale"}

    per_seed_means: dict[str, float] = {}
    per_seed_episode_ratios: dict[str, list[float]] = {}
    per_seed_diagnostics: dict[str, dict] = {}
    missing: list[int] = []

    for seed in FULL_EVAL_SEEDS:
        if not _seed_result_complete(
            round_dir, seed, implementation_id, frozen_source_sha256
        ):
            missing.append(seed)
            continue
        data = _read_json(round_dir / f"seed_{seed}" / PER_SEED_RESULT_FNAME) or {}
        mean = float(data.get("mean_rescue_ratio", float("nan")))
        if not math.isfinite(mean):
            missing.append(seed)
            continue
        key = str(seed)
        per_seed_means[key] = mean
        per_seed_episode_ratios[key] = [
            float(v) for v in data.get("episode_rescue_ratios", [])
        ]
        if isinstance(data.get("diagnostics"), dict):
            per_seed_diagnostics[key] = data["diagnostics"]

    if missing:
        return {"error": f"required seeds missing or invalid: {missing}", "missing_seeds": missing}

    seed_keys = [str(s) for s in FULL_EVAL_SEEDS]
    seed_means = [per_seed_means[k] for k in seed_keys]
    rl_mean = float(np.mean(seed_means))
    rl_std = float(np.std(seed_means))
    baseline_per_seed = {k: float(v) for k, v in baseline["per_seed_means"].items()}
    paired_deltas = {
        k: round(per_seed_means[k] - baseline_per_seed[k], 4) for k in seed_keys
    }
    mean_delta = float(np.mean(list(paired_deltas.values())))
    goal_reached = mean_delta > GOAL_MEAN_DELTA_THRESHOLD
    if GOAL_STD_DELTA_MAX is not None:
        goal_reached = goal_reached and rl_std < GOAL_STD_DELTA_MAX

    comparison = {
        "evaluation_protocol_version": EVALUATION_PROTOCOL_VERSION,
        "eval_protocol_hash": eval_protocol_hash(),
        "implementation_id": implementation_id,
        "trial_id": trial_id,
        "parent_trial_id": parent_trial_id,
        "rl": {
            "mean_rescue_ratio": round(rl_mean, 4),
            "std_rescue_ratio": round(rl_std, 4),
            "per_seed": [
                {
                    "seed": int(k),
                    "mean_rescue_ratio": round(per_seed_means[k], 4),
                    "episode_rescue_ratios": per_seed_episode_ratios[k],
                }
                for k in seed_keys
            ],
        },
        "baseline": {
            "policy": "heuristic",
            "mean_rescue_ratio": baseline["mean_rescue_ratio"],
            "std_rescue_ratio": baseline["std_rescue_ratio"],
            "per_seed_means": baseline_per_seed,
        },
        "comparison": {
            "mean_delta": round(mean_delta, 4),
            "paired_deltas": paired_deltas,
            "goal_reached": bool(goal_reached),
        },
        "diagnostics": _aggregate_diagnostics(per_seed_diagnostics),
        "generated_at": _utc_now(),
    }
    _write_json_atomic(round_dir / COMPARISON_FNAME, comparison)
    return comparison


def validate_comparison_full(round_output_dir: Path, expected_implementation_id: str | None=None) -> dict:
    """Validate the canonical comparison artifact for a round."""
    return _native_identity.validate_comparison_full(sys.modules[__name__], round_output_dir, expected_implementation_id)


def run_full_train_and_evaluate(
    trial_id: str,
    parent_trial_id: str | None,
    round_output_dir: Path,
    resume: bool = True,
    implementation_id: str | None = None,
    frozen_source_sha256: str | None = None,
) -> dict:
    """Run the complete paired full evaluation for a round.

    Per seed: isolated training + canonical evaluation + diagnostic rollout,
    bounded parallelism, deterministic aggregation into comparison_full.json.
    Seed results are only reused when their implementation identity matches.
    """
    round_dir = Path(round_output_dir)
    round_dir.mkdir(parents=True, exist_ok=True)

    if frozen_source_sha256 is not None:
        actual = sha256_of_file(RL_SCRIPT)
        if actual != frozen_source_sha256:
            return {
                "evaluation_completed": False,
                "error": (
                    "frozen source hash mismatch before evaluation: "
                    f"{actual[:20]} != {frozen_source_sha256[:20]}"
                ),
                "failed_seeds": [],
                "seed_status": [],
            }

    pending = [
        seed
        for seed in FULL_EVAL_SEEDS
        if not (
            resume
            and _seed_result_complete(
                round_dir, seed, implementation_id, frozen_source_sha256
            )
        )
    ]

    seed_status: list[dict] = []
    if pending:
        max_workers = max(1, min(MAX_PARALLEL_SEEDS, len(pending)))
        if max_workers == 1:
            seed_status = [
                run_seed_training_subprocess(
                    seed,
                    round_dir / f"seed_{seed}",
                    implementation_id=implementation_id,
                )
                for seed in pending
            ]
        else:
            by_seed: dict[int, dict] = {}
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    pool.submit(
                        run_seed_training_subprocess,
                        seed,
                        round_dir / f"seed_{seed}",
                        implementation_id=implementation_id,
                    ): seed
                    for seed in pending
                }
                for fut in as_completed(futures):
                    seed = futures[fut]
                    try:
                        by_seed[seed] = fut.result()
                    except Exception as exc:  # pragma: no cover - defensive
                        by_seed[seed] = {
                            "seed": seed,
                            "ok": False,
                            "stderr_tail": f"worker raised: {exc}",
                        }
            seed_status = [by_seed[s] for s in pending]

    failed_seeds = [
        seed
        for seed in FULL_EVAL_SEEDS
        if not _seed_result_complete(
            round_dir, seed, implementation_id, frozen_source_sha256
        )
    ]
    if failed_seeds:
        return {
            "evaluation_completed": False,
            "error": f"seeds failed or incomplete: {failed_seeds}",
            "failed_seeds": failed_seeds,
            "seed_status": seed_status,
        }

    if frozen_source_sha256 is not None:
        actual = sha256_of_file(RL_SCRIPT)
        if actual != frozen_source_sha256:
            return {
                "evaluation_completed": False,
                "error": (
                    "frozen source hash mismatch after evaluation: "
                    f"{actual[:20]} != {frozen_source_sha256[:20]}"
                ),
                "failed_seeds": [],
                "seed_status": seed_status,
            }

    comparison = aggregate_seed_results(
        round_dir,
        trial_id,
        parent_trial_id,
        implementation_id=implementation_id,
        frozen_source_sha256=frozen_source_sha256,
    )
    if "error" in comparison:
        return {
            "evaluation_completed": False,
            "error": comparison["error"],
            "failed_seeds": comparison.get("missing_seeds", []),
            "seed_status": seed_status,
        }
    check = validate_comparison_full(round_dir, expected_implementation_id=implementation_id)
    if not check.get("valid"):
        return {
            "evaluation_completed": False,
            "error": f"comparison_full.json invalid: {check.get('reason')}",
            "failed_seeds": [],
            "seed_status": seed_status,
        }
    return {
        "evaluation_completed": True,
        "comparison_full_path": str(round_dir / COMPARISON_FNAME),
        "rl_mean_rescue_ratio": comparison["rl"]["mean_rescue_ratio"],
        "rl_std_rescue_ratio": comparison["rl"]["std_rescue_ratio"],
        "baseline_mean_rescue_ratio": comparison["baseline"]["mean_rescue_ratio"],
        "mean_delta_vs_heuristic": comparison["comparison"]["mean_delta"],
        "goal_reached": comparison["comparison"]["goal_reached"],
        "diagnostics_available": comparison["diagnostics"].get("available", False),
        "failed_seeds": [],
        "eval_protocol_hash": comparison["eval_protocol_hash"],
    }


def ensure_root_rl_evaluation() -> dict:
    """Ensure run/root_current_rl/comparison_full.json exists (Step A5)."""
    root_dir = RUN_DIR / ROOT_RL_RUN_NAME
    check = validate_comparison_full(root_dir)
    if check.get("valid"):
        data = _read_json(root_dir / COMPARISON_FNAME) or {}
        return {
            "evaluation_completed": True,
            "reused_cache": True,
            "comparison_full_path": str(root_dir / COMPARISON_FNAME),
            "rl_mean_rescue_ratio": (data.get("rl") or {}).get("mean_rescue_ratio"),
            "rl_std_rescue_ratio": (data.get("rl") or {}).get("std_rescue_ratio"),
            "baseline_mean_rescue_ratio": (data.get("baseline") or {}).get("mean_rescue_ratio"),
            "mean_delta_vs_heuristic": (data.get("comparison") or {}).get("mean_delta"),
            "goal_reached": (data.get("comparison") or {}).get("goal_reached"),
            "diagnostics_available": (data.get("diagnostics") or {}).get("available", False),
            "failed_seeds": [],
            "eval_protocol_hash": data.get("eval_protocol_hash"),
        }
    result = run_full_train_and_evaluate(
        trial_id=ROOT_TRIAL_ID,
        parent_trial_id=None,
        round_output_dir=root_dir,
    )
    result["reused_cache"] = False
    return result


# ===================================================================
# Finalization tools
# ===================================================================

def _round_metrics_from_comparison(comparison: dict) -> dict:
    rl = comparison.get("rl") or {}
    baseline = comparison.get("baseline") or {}
    comp = comparison.get("comparison") or {}
    return {
        "mean_rescue_ratio": rl.get("mean_rescue_ratio"),
        "std_rescue_ratio": rl.get("std_rescue_ratio"),
        "baseline_mean_rescue_ratio": baseline.get("mean_rescue_ratio"),
        "mean_delta_vs_heuristic": comp.get("mean_delta"),
    }


def _diagnostics_summary(comparison: dict) -> dict:
    diag = comparison.get("diagnostics") or {}
    if not diag.get("available"):
        return {"available": False}
    mean = diag.get("mean") or {}
    return {
        "available": True,
        "noop_while_assignable_rate_per_type": mean.get(
            "noop_while_assignable_rate_per_type", {}
        ),
        "discovery_ratio": mean.get("discovery_ratio"),
        "road_restoration_ratio": mean.get("road_restoration_ratio"),
        "clearance_unlock": mean.get("clearance_unlock", {}),
        "discovered_rescuable_unrescued_backlog": mean.get(
            "discovered_rescuable_unrescued_backlog", {}
        ),
        "rl_heuristic_exact_action_agreement_when_assignable": mean.get(
            "rl_heuristic_exact_action_agreement_when_assignable"
        ),
    }


def _git_commit_paths(paths: list[str], message: str, force_add: bool = False) -> dict:
    add_args = ["add"] + (["-f"] if force_add else []) + ["--", *paths]
    add = _git_run(add_args)
    if add.returncode != 0:
        return {"committed": False, "error": f"git add failed: {add.stderr[-800:]}"}
    status = _git_run(["status", "--porcelain", "--", *paths])
    if not status.stdout.strip():
        return {"committed": True, "commit": _git_current_commit(), "no_changes": True}
    commit = _git_run(
        [
            "-c", f"user.name={GIT_AUTHOR_NAME}",
            "-c", f"user.email={GIT_AUTHOR_EMAIL}",
            "commit", "-m", message, "--", *paths,
        ]
    )
    if commit.returncode != 0:
        return {"committed": False, "error": f"git commit failed: {commit.stderr[-800:]}"}
    return {"committed": True, "commit": _git_current_commit(), "no_changes": False}


def finalize_root_trial_state_if_needed() -> dict:
    """Commit the root evaluated RL state on trial_0000 (Step A9)."""
    return _native_identity.finalize_root_trial_state_if_needed(sys.modules[__name__])


def write_finalize_result(round_output_dir: Path, payload: dict) -> dict:
    path = Path(round_output_dir) / "finalize_result.json"
    _write_json_atomic(path, payload)
    return {"written": True, "path": str(path)}


def finalize_trial_state(trial_id: str, parent_trial_id: str, round_num: int, round_intent: str, round_output_dir: Path, direction_output: dict, implementation_result: dict, verifier_output: dict, eval_output: dict) -> dict:
    """Finalize one successfully evaluated trial (deterministic, atomic-ish).

    Verifies the full implementation identity chain (branch/HEAD, frozen
    source hash, final diff hash, comparison implementation id, rl_summary
    hash) BEFORE committing; then commits only scripts/rl.py +
    scripts/rl_summary.json, appends the graph node + edge, updates SOTA and
    writes finalize_result.json.
    """
    return _native_identity.finalize_trial_state(sys.modules[__name__], trial_id, parent_trial_id, round_num, round_intent, round_output_dir, direction_output, implementation_result, verifier_output, eval_output)
