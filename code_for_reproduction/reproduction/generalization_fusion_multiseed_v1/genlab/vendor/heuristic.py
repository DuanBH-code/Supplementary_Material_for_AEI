"""Heuristic policy and evaluation utilities for the OSM quake-rescue env.

The new environment exposes five unit types and richer observations:

* drone: scan damaged/uncertain buildings quickly.
* search: confirm survivors in reachable buildings.
* rescue: stabilize discovered survivors.
* medical: triage discovered survivors to slow decay.
* clearance: reopen damaged road segments near high-value buildings.

The policy is intentionally stateless and mask-aware.  When an action mask is
provided it only selects legal assignments, so routing and type-specific
constraints remain owned by the environment.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from genlab.vendor.environment import EnvConfig, QuakeRescueEnv, UNIT_TYPE_ORDER


# ---------------------------------------------------------------------------
# Observation indices
# ---------------------------------------------------------------------------

B_X = 0
B_Y = 1
B_AREA = 2
B_LEVELS = 3
B_TYPE = 4
B_VULNERABILITY = 5
B_DAMAGE_STATE = 6
B_COLLAPSE_PROB = 7
B_ACCESSIBILITY = 8
B_ESTIMATED_TRAPPED = 9
B_DISCOVERED = 10
B_RESCUE_RATIO = 11
B_DRONE_SCANNED = 12
B_SEARCHED = 13
B_MEDICAL_TRIAGED = 14
B_SEVERITY = 15
B_COMPLETED = 16
B_UNCERTAINTY = 17

U_TYPE = 0
U_NEEDS_ASSIGNMENT = 16

TYPE_DRONE = 0
TYPE_SEARCH = 1
TYPE_RESCUE = 2
TYPE_MEDICAL = 3
TYPE_CLEARANCE = 4

_NEG_INF = -1.0e18


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _decode_unit_type(raw_type: float, type_count: int = len(UNIT_TYPE_ORDER)) -> int:
    """Map normalized or raw unit-type values to a unit-type index.

    New observations encode five types as ``index / 4`` when normalized.
    The optional ``type_count`` keeps the helper usable with older three-type
    traces during offline analysis.
    """

    max_index = max(int(type_count) - 1, 0)
    if raw_type <= 1.0 + 1e-6:
        return int(np.clip(round(raw_type * max_index), 0, max_index))
    return int(np.clip(round(raw_type), 0, max_index))


def _is_new_building_obs(buildings: np.ndarray) -> bool:
    return buildings.ndim == 2 and buildings.shape[1] >= 18


def _normalize_action_masks(
    action_masks: Optional[np.ndarray],
    num_units: int,
    num_buildings: int,
) -> Optional[np.ndarray]:
    if action_masks is None:
        return None
    masks = np.asarray(action_masks, dtype=bool)
    if masks.ndim == 2:
        return masks[:, : num_buildings + 1]
    expected = num_units * (num_buildings + 1)
    if masks.size < expected:
        return None
    return masks.reshape(num_units, -1)[:, : num_buildings + 1]


def _building_distance(obs: dict, unit_idx: int, building_idx: int) -> float:
    buildings = obs["buildings"]
    dists = obs.get("node_to_node_dists")
    if dists is None:
        return 1.0
    row = buildings.shape[0] + unit_idx
    if row >= dists.shape[0] or building_idx >= dists.shape[1]:
        return 1.0
    dist = float(dists[row, building_idx])
    if not np.isfinite(dist):
        return 1.0
    return dist


def _safe_col(buildings: np.ndarray, idx: int, default: float = 0.0) -> np.ndarray:
    if buildings.shape[1] <= idx:
        return np.full(buildings.shape[0], default, dtype=np.float32)
    return buildings[:, idx].astype(np.float32)


def _legacy_expert_actions(
    obs: dict,
    action_masks: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compatibility path for old three-type, seven-column observations."""

    buildings = obs["buildings"]
    units = obs["units"]
    num_buildings = buildings.shape[0]
    num_units = units.shape[0]
    masks = _normalize_action_masks(action_masks, num_units, num_buildings)

    scanned = buildings[:, 3] > 0.5
    searched = buildings[:, 4] > 0.5
    completed = buildings[:, 5] > 0.5
    severity = buildings[:, 6].astype(np.float32)

    actions = np.zeros(num_units, dtype=np.int64)
    reserved = np.zeros((3, num_buildings), dtype=np.float32)

    for uid in range(num_units):
        if units.shape[1] > U_NEEDS_ASSIGNMENT and float(units[uid, U_NEEDS_ASSIGNMENT]) <= 0.5:
            continue
        utype = _decode_unit_type(float(units[uid, U_TYPE]), type_count=3)
        valid = masks[uid] if masks is not None else None
        scores = np.full(num_buildings, _NEG_INF, dtype=np.float32)
        for b in range(num_buildings):
            action_id = b + 1
            if valid is not None and not valid[action_id]:
                continue
            dist = _building_distance(obs, uid, b)
            if utype == TYPE_DRONE:
                if completed[b]:
                    continue
                scores[b] = (
                    1.8 * float(not scanned[b])
                    + 0.25 * float(severity[b])
                    - 3.0 * dist
                    - 0.25 * reserved[utype, b]
                )
            elif utype == TYPE_SEARCH:
                if completed[b] or searched[b]:
                    continue
                scores[b] = (
                    1.2 * float(scanned[b])
                    + 1.6 * float(not searched[b])
                    + 0.18 * float(severity[b])
                    - 3.0 * dist
                    - 0.25 * reserved[utype, b]
                )
            else:
                if completed[b]:
                    continue
                scores[b] = (
                    0.65 * float(searched[b])
                    + 0.35 * float(scanned[b])
                    + 0.3 * float(severity[b])
                    - 3.0 * dist
                    - 0.15 * reserved[utype, b]
                )
        best = int(np.argmax(scores)) if np.max(scores) > _NEG_INF / 2 else -1
        if best >= 0:
            actions[uid] = best + 1
            reserved[utype, best] += 1.0
    return actions


def _candidate_scores(
    obs: dict,
    unit_idx: int,
    reserved: Optional[np.ndarray] = None,
    action_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Score all buildings for one unit under the new environment schema."""

    buildings = obs["buildings"]
    units = obs["units"]
    num_buildings = buildings.shape[0]
    scores = np.full(num_buildings, _NEG_INF, dtype=np.float32)

    utype = _decode_unit_type(float(units[unit_idx, U_TYPE]))
    if units.shape[1] > U_NEEDS_ASSIGNMENT and float(units[unit_idx, U_NEEDS_ASSIGNMENT]) <= 0.5:
        return scores

    scanned = _safe_col(buildings, B_DRONE_SCANNED) > 0.5
    searched = _safe_col(buildings, B_SEARCHED) > 0.5
    triaged = _safe_col(buildings, B_MEDICAL_TRIAGED) > 0.5
    completed = _safe_col(buildings, B_COMPLETED) > 0.5
    accessibility = _safe_col(buildings, B_ACCESSIBILITY, 1.0)
    estimated = _safe_col(buildings, B_ESTIMATED_TRAPPED)
    discovered = _safe_col(buildings, B_DISCOVERED)
    rescue_ratio = _safe_col(buildings, B_RESCUE_RATIO)
    damage_state = _safe_col(buildings, B_DAMAGE_STATE)
    collapse = _safe_col(buildings, B_COLLAPSE_PROB)
    severity = _safe_col(buildings, B_SEVERITY)
    uncertainty = _safe_col(buildings, B_UNCERTAINTY, 0.5)
    vulnerability = _safe_col(buildings, B_VULNERABILITY, 0.5)

    if reserved is None:
        reserved = np.zeros((len(UNIT_TYPE_ORDER), num_buildings), dtype=np.float32)

    for b in range(num_buildings):
        action_id = b + 1
        if action_mask is not None and (action_id >= len(action_mask) or not action_mask[action_id]):
            continue

        dist = min(_building_distance(obs, unit_idx, b), 1.5)
        res_penalty = float(reserved[utype, b]) if utype < reserved.shape[0] else 0.0
        hazard = 0.45 * float(damage_state[b]) + 0.8 * float(collapse[b]) + 0.5 * float(vulnerability[b])
        survivor_signal = 3.0 * float(discovered[b]) + 1.25 * float(estimated[b])
        access_need = 1.0 - float(accessibility[b])

        if utype == TYPE_DRONE:
            if completed[b] or scanned[b]:
                continue
            scores[b] = (
                3.0
                + 1.1 * float(uncertainty[b])
                + 0.9 * float(severity[b])
                + 0.6 * hazard
                + 0.25 * survivor_signal
                - 2.4 * dist
                - 0.35 * res_penalty
            )

        elif utype == TYPE_SEARCH:
            if completed[b] or searched[b]:
                continue
            scores[b] = (
                2.2
                + 1.3 * float(scanned[b])
                + 1.0 * float(uncertainty[b])
                + 0.75 * float(severity[b])
                + 0.55 * hazard
                + 0.35 * survivor_signal
                - 2.7 * dist
                - 0.45 * res_penalty
            )

        elif utype == TYPE_RESCUE:
            if completed[b]:
                continue
            scores[b] = (
                survivor_signal
                + 1.0 * float(searched[b])
                + 0.45 * float(scanned[b])
                + 0.85 * float(severity[b])
                + 0.5 * float(triaged[b])
                + 0.5 * (1.0 - float(rescue_ratio[b]))
                - 2.8 * dist
                - 0.75 * res_penalty
            )

        elif utype == TYPE_MEDICAL:
            if completed[b] or triaged[b]:
                continue
            scores[b] = (
                1.6 * float(discovered[b] > 0.0)
                + 2.4 * float(discovered[b])
                + 0.7 * float(searched[b])
                + 0.75 * float(severity[b])
                + 0.35 * hazard
                - 2.6 * dist
                - 0.55 * res_penalty
            )

        elif utype == TYPE_CLEARANCE:
            scores[b] = (
                2.8 * access_need
                + 0.95 * float(severity[b])
                + 0.55 * hazard
                + 0.55 * survivor_signal
                + 0.45 * float(discovered[b] > 0.0)
                - 2.0 * dist
                - 0.65 * res_penalty
            )

    return scores


def _expert_actions(
    obs: dict,
    action_masks: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return a MultiDiscrete action for the current observation."""

    buildings = obs["buildings"]
    if not _is_new_building_obs(buildings):
        return _legacy_expert_actions(obs, action_masks=action_masks)

    units = obs["units"]
    num_buildings = buildings.shape[0]
    num_units = units.shape[0]
    masks = _normalize_action_masks(action_masks, num_units, num_buildings)

    actions = np.zeros(num_units, dtype=np.int64)
    reserved = np.zeros((len(UNIT_TYPE_ORDER), num_buildings), dtype=np.float32)

    # Dispatch life-saving and infrastructure-enabling units first, then
    # exploration units.  Reservations reduce duplicate assignments.
    priority = {
        TYPE_CLEARANCE: 0,
        TYPE_MEDICAL: 1,
        TYPE_RESCUE: 2,
        TYPE_SEARCH: 3,
        TYPE_DRONE: 4,
    }
    unit_order = sorted(
        range(num_units),
        key=lambda uid: priority.get(_decode_unit_type(float(units[uid, U_TYPE])), 99),
    )

    for uid in unit_order:
        if units.shape[1] > U_NEEDS_ASSIGNMENT and float(units[uid, U_NEEDS_ASSIGNMENT]) <= 0.5:
            continue
        mask_row = masks[uid] if masks is not None else None
        scores = _candidate_scores(obs, uid, reserved=reserved, action_mask=mask_row)
        if np.max(scores) <= _NEG_INF / 2:
            continue
        best = int(np.argmax(scores))
        actions[uid] = best + 1
        utype = _decode_unit_type(float(units[uid, U_TYPE]))
        reserved[utype, best] += 1.0

    return actions


# ---------------------------------------------------------------------------
# Policy class
# ---------------------------------------------------------------------------

class HeuristicPolicy:
    """Stateless heuristic policy with a Stable-Baselines-like interface."""

    def predict(self, obs: dict, action_masks: Optional[np.ndarray] = None) -> np.ndarray:
        return _expert_actions(obs, action_masks=action_masks)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_policy(
    env: QuakeRescueEnv,
    policy: HeuristicPolicy,
    n_episodes: int = 10,
    seed: int = 0,
) -> Dict[str, object]:
    """Run full heuristic rollouts and collect episode-level statistics."""

    episode_rewards: List[float] = []
    episode_rescued: List[int] = []
    episode_dead: List[int] = []
    episode_rescue_ratios: List[float] = []
    episode_lengths: List[int] = []
    episode_metrics: List[Dict[str, object]] = []

    t0 = time.time()

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        total_reward = 0.0
        steps = 0
        done = False
        final_info: Dict[str, object] = {}

        while not done:
            masks = env.action_masks() if hasattr(env, "action_masks") else None
            actions = policy.predict(obs, action_masks=masks)
            obs, reward, terminated, truncated, info = env.step(actions)
            total_reward += float(reward)
            steps += 1
            done = bool(terminated) or bool(truncated)
            if done:
                final_info = dict(info)

        rescued = int(getattr(env, "rescued_count", 0))
        dead = int(getattr(env, "dead_count", 0))
        survivor_count = int(getattr(env, "survivor_count", 0))
        ratio = rescued / survivor_count if survivor_count > 0 else 0.0

        episode_rewards.append(float(total_reward))
        episode_rescued.append(rescued)
        episode_dead.append(dead)
        episode_rescue_ratios.append(float(ratio))
        episode_lengths.append(steps)
        episode_metrics.append(final_info)

    wall_time = time.time() - t0

    return {
        "episode_rewards": episode_rewards,
        "episode_rescued": episode_rescued,
        "episode_dead": episode_dead,
        "episode_rescue_ratios": episode_rescue_ratios,
        "episode_lengths": episode_lengths,
        "episode_metrics": episode_metrics,
        "mean_reward": float(np.mean(episode_rewards)) if episode_rewards else 0.0,
        "std_reward": float(np.std(episode_rewards)) if episode_rewards else 0.0,
        "mean_rescued": float(np.mean(episode_rescued)) if episode_rescued else 0.0,
        "mean_dead": float(np.mean(episode_dead)) if episode_dead else 0.0,
        "mean_rescue_ratio": float(np.mean(episode_rescue_ratios)) if episode_rescue_ratios else 0.0,
        "mean_length": float(np.mean(episode_lengths)) if episode_lengths else 0.0,
        "wall_time_s": wall_time,
    }


__all__ = [
    "HeuristicPolicy",
    "evaluate_policy",
    "_candidate_scores",
    "_decode_unit_type",
    "_expert_actions",
]
