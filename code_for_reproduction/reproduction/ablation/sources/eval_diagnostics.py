"""Project-owned diagnostic evaluation rollout (READ-ONLY).

This module is intentionally NOT part of the editable optimization target
(``scripts/rl.py``). It computes stable, algorithm-agnostic diagnostic metrics
during evaluation so every trial is measured the *same* way regardless of how
the editor changes the policy / architecture / reward shaping.

The metrics produced here are strictly **additive**: they never alter the
canonical ``mean_rescue_ratio`` produced by ``RLTrainer.evaluate``. They are
written into each per-seed ``rl_eval_results.json`` (under ``"diagnostics"``)
and aggregated by ``agent.tools.aggregate_seed_results`` into the per-round
``comparison_full.json`` so the verifier subagent can read them via
``load_metrics`` and diagnose the optimized model.

Metrics collected per evaluation rollout:

* ``noop_while_assignable_rate_per_type`` — per unit-type fraction of
  assignable decision points where the policy picked no-op. A unit is
  assignable when its action mask contains at least one legal non-no-op action.
* ``discovered_rescuable_unrescued_backlog`` — actual state backlog of
  discovered, still-rescuable, unrescued survivors over time (summary stats +
  a decile curve), including survivors discovered at reset.
* ``clearance_unlock`` — clearance productivity (segments actually cleared per
  clearance assignment).
* ``discovery_ratio`` — final fraction of survivors discovered by the policy.
* ``road_restoration_ratio`` — final fraction of initially blocked roads that
  were reopened by clearance work.
* ``mean_valid_actions_per_unit`` — mean number of valid actions per unit
  after the action filter (with and without the no-op column).
* ``rl_heuristic_exact_action_agreement_when_assignable`` — exact RL/heuristic
  action agreement, measured only at assignable decision points so forced
  no-op states do not inflate the metric.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sb3_contrib.common.maskable.utils import get_action_masks

from sources.heuristic import _expert_actions
from sources.quake_rescue_env import UNIT_TYPE_ORDER, SurvivorState

_N_DECILES = 10


def _unwrap_quake_env(env):
    """Return the innermost (unwrapped) environment instance."""
    inner = env
    while hasattr(inner, "env"):
        inner = inner.env
    return inner


def _resample_curve(values: List[float], n_bins: int = _N_DECILES) -> List[float]:
    """Resample a variable-length series onto ``n_bins`` equal progress bins."""
    if not values:
        return [0.0] * n_bins
    arr = np.asarray(values, dtype=float)
    if arr.size == 1:
        return [float(arr[0])] * n_bins
    xp = np.linspace(0.0, 1.0, arr.size)
    xq = (np.arange(n_bins) + 0.5) / n_bins
    return [round(float(v), 4) for v in np.interp(xq, xp, arr)]


def _rate(numerator: float, denominator: float) -> float:
    return round(float(numerator) / float(denominator), 4) if denominator else 0.0


def _discovered_rescuable_unrescued_count(env) -> int:
    """Count currently discovered survivors who remain rescuable and unrescued."""
    return sum(
        1
        for survivor in getattr(env, "survivors", [])
        if bool(getattr(survivor, "discovered", False))
        and getattr(survivor, "state", None) == SurvivorState.RESCUABLE
    )


def _discovery_ratio(env) -> float:
    survivors = getattr(env, "survivors", [])
    total = max(int(getattr(env, "survivor_count", len(survivors))), 1)
    discovered = sum(1 for survivor in survivors if bool(getattr(survivor, "discovered", False)))
    return float(discovered) / float(total)


def _road_restoration_ratio(env) -> float:
    initial_blocked = max(int(getattr(env, "initial_blocked_road_count", 0)), 1)
    reopened = int(getattr(env, "reopened_road_count", 0))
    return float(reopened) / float(initial_blocked)


def run_diagnostic_rollout(
    trainer,
    n_episodes: int = 20,
    seed: int = 1000,
    deterministic: bool = True,
) -> Dict[str, Any]:
    """Run an inference-only diagnostic rollout and return the metric block.

    Args:
        trainer: an ``RLTrainer`` instance after ``train()`` (uses its
            ``eval_env``, ``output_dir`` and ``train_cfg`` only).
        n_episodes: number of evaluation episodes (mirrors the canonical eval).
        seed: episode seed base; episode ``ep`` uses ``seed + ep`` exactly as
            ``RLTrainer.evaluate`` does so the rollouts are comparable.
        deterministic: deterministic policy actions (matches canonical eval).

    Returns:
        A JSON-serializable dict of diagnostic metrics. On any failure it
        returns ``{"available": False, "error": <str>}`` instead of raising,
        so a diagnostics problem can never fail an otherwise-valid evaluation.
    """
    try:
        return _run_diagnostic_rollout_impl(
            trainer,
            n_episodes=n_episodes,
            seed=seed,
            deterministic=deterministic,
        )
    except Exception as exc:  # pragma: no cover - defensive: never break eval
        return {"available": False, "error": f"diagnostic_rollout_failed: {exc}"}


def _run_diagnostic_rollout_impl(
    trainer,
    n_episodes: int,
    seed: int,
    deterministic: bool,
) -> Dict[str, Any]:
    model = trainer.model
    eval_env = trainer.eval_env
    types = list(UNIT_TYPE_ORDER)

    total_unit_steps = 0
    total_assignments = 0
    valid_actions_sum = 0.0
    valid_actions_excl_noop_sum = 0.0
    assignable_agree_total = 0
    assignable_agree_match = 0

    per_type_assignable_steps = {t: 0 for t in types}
    per_type_noop_while_assignable = {t: 0 for t in types}
    per_type_assignable_agree_total = {t: 0 for t in types}
    per_type_assignable_agree_match = {t: 0 for t in types}

    clearance_assignments = 0
    cleared_segments_total = 0
    episodes_with_clearance = 0
    cleared_per_episode: List[int] = []
    final_discovery_ratios: List[float] = []
    final_road_restoration_ratios: List[float] = []

    backlog_curves: List[List[float]] = []
    all_backlog_values: List[int] = []
    final_backlogs: List[int] = []
    peak_backlog = 0

    for ep in range(n_episodes):
        obs, _ = eval_env.reset(seed=seed + ep)
        inner = _unwrap_quake_env(eval_env)
        unit_types = [str(getattr(u, "type", "")) for u in getattr(inner, "units", [])]
        n_units = len(unit_types)

        backlog_series: List[int] = [_discovered_rescuable_unrescued_count(inner)]
        ep_cleared = 0
        ep_has_clearance = False
        done = False

        while not done:
            masks = get_action_masks(eval_env)
            action, _state = model.predict(
                obs,
                action_masks=masks,
                deterministic=deterministic,
            )
            action = np.asarray(action).reshape(-1).astype(int)

            try:
                expert = np.asarray(
                    _expert_actions(obs, action_masks=masks)
                ).reshape(-1).astype(int)
            except Exception:
                expert = None

            mask_mat = np.asarray(masks, dtype=bool).reshape(n_units, -1)
            total_unit_steps += n_units
            valid_actions_sum += float(mask_mat.sum())
            valid_actions_excl_noop_sum += float(mask_mat[:, 1:].sum())

            assigned_targets: List[int] = []
            for u in range(n_units):
                a = int(action[u]) if u < action.size else 0
                utype = unit_types[u]
                assignable = bool(mask_mat[u, 1:].any())
                if assignable and utype in per_type_assignable_steps:
                    per_type_assignable_steps[utype] += 1
                if a > 0:
                    assigned_targets.append(a)
                    if utype == "clearance":
                        clearance_assignments += 1
                        ep_has_clearance = True
                elif assignable and utype in per_type_noop_while_assignable:
                    per_type_noop_while_assignable[utype] += 1

                if expert is not None and u < expert.size and assignable:
                    assignable_agree_total += 1
                    if utype in per_type_assignable_agree_total:
                        per_type_assignable_agree_total[utype] += 1
                    if a == int(expert[u]):
                        assignable_agree_match += 1
                        if utype in per_type_assignable_agree_match:
                            per_type_assignable_agree_match[utype] += 1

            total_assignments += len(assigned_targets)

            obs, _reward, terminated, truncated, info = eval_env.step(action)
            done = bool(terminated) or bool(truncated)

            facts = info.get("step_facts", {}) if isinstance(info, dict) else {}
            backlog_series.append(_discovered_rescuable_unrescued_count(inner))
            step_cleared = int(facts.get("cleared_delta", 0))
            ep_cleared += step_cleared
            cleared_segments_total += step_cleared

        final_discovery_ratios.append(_discovery_ratio(inner))
        final_road_restoration_ratios.append(_road_restoration_ratio(inner))
        if backlog_series:
            backlog_curves.append(_resample_curve(backlog_series))
            all_backlog_values.extend(backlog_series)
            final_backlogs.append(backlog_series[-1])
            peak_backlog = max(peak_backlog, max(backlog_series))
        cleared_per_episode.append(ep_cleared)
        if ep_has_clearance:
            episodes_with_clearance += 1

    noop_while_assignable_rate_per_type = {
        t: _rate(per_type_noop_while_assignable[t], per_type_assignable_steps[t])
        for t in types
    }
    assignable_agreement_by_type = {
        t: _rate(per_type_assignable_agree_match[t], per_type_assignable_agree_total[t])
        for t in types
    }
    mean_curve = (
        [round(float(v), 4) for v in np.mean(np.asarray(backlog_curves), axis=0)]
        if backlog_curves
        else [0.0] * _N_DECILES
    )

    return {
        "available": True,
        "n_episodes": int(n_episodes),
        "total_assignments": int(total_assignments),
        "total_unit_steps": int(total_unit_steps),
        "mean_valid_actions_per_unit": _rate(valid_actions_sum, total_unit_steps),
        "mean_valid_actions_per_unit_excl_noop": _rate(
            valid_actions_excl_noop_sum, total_unit_steps
        ),
        "noop_while_assignable_rate_per_type": noop_while_assignable_rate_per_type,
        "assignable_unit_steps_per_type": {
            t: int(per_type_assignable_steps[t]) for t in types
        },
        "noop_while_assignable_count_per_type": {
            t: int(per_type_noop_while_assignable[t]) for t in types
        },
        "rl_heuristic_exact_action_agreement_when_assignable": _rate(
            assignable_agree_match,
            assignable_agree_total,
        ),
        "rl_heuristic_exact_action_agreement_when_assignable_by_type": (
            assignable_agreement_by_type
        ),
        "clearance_unlock": {
            "clearance_assignments": int(clearance_assignments),
            "cleared_segments_total": int(cleared_segments_total),
            "cleared_segments_per_clearance_assignment": _rate(
                cleared_segments_total,
                clearance_assignments,
            ),
            "mean_cleared_per_episode": (
                round(float(np.mean(cleared_per_episode)), 3)
                if cleared_per_episode
                else 0.0
            ),
            "episodes_with_clearance": int(episodes_with_clearance),
        },
        "discovery_ratio": (
            round(float(np.mean(final_discovery_ratios)), 4)
            if final_discovery_ratios
            else 0.0
        ),
        "road_restoration_ratio": (
            round(float(np.mean(final_road_restoration_ratios)), 4)
            if final_road_restoration_ratios
            else 0.0
        ),
        "discovered_rescuable_unrescued_backlog": {
            "mean_backlog": (
                round(float(np.mean(all_backlog_values)), 3)
                if all_backlog_values
                else 0.0
            ),
            "peak_backlog": int(peak_backlog),
            "final_backlog_mean": (
                round(float(np.mean(final_backlogs)), 3) if final_backlogs else 0.0
            ),
            "backlog_curve_deciles": mean_curve,
        },
    }


__all__ = ["run_diagnostic_rollout"]
