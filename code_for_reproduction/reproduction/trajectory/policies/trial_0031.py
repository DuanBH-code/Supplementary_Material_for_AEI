"""Baseline masked PPO for earthquake rescue dispatch.

This file is the *editable optimization target* of the DAG-based optimization
loop (``agent/optimizer_main.py``). It deliberately starts as a simple,
readable baseline: a stock ``MaskablePPO`` with independent per-unit
categorical action branches, a compact feature extractor, and a minimal
``step_facts``-driven reward-shaping wrapper. It is not expected to perform
well yet — the optimization rounds improve it.

Frozen public interface (relied on by ``agent/tools.py``, ``scripts/main.py``,
``scripts/eval_diagnostics.py`` and ``tests/test.py``):

* ``TrainConfig``       — dataclass of tunable hyperparameters.
* ``make_env(cfg, ...)`` — build a mask-exposing training/eval environment.
* ``RLTrainer(env_cfg, train_cfg, output_dir)`` with
  ``.train()`` (returns wall time, saves ``final_model.zip``),
  ``.evaluate(n_episodes, seed, deterministic)`` (returns a dict containing
  ``mean_rescue_ratio`` and ``episode_rescue_ratios``),
  ``.save_results(results, train_time)``, and the attributes
  ``.model`` / ``.eval_env`` / ``.train_cfg`` / ``.output_dir``.

Design notes for future optimization rounds:

* All scalar hyperparameters and reward weights live in ``TrainConfig`` /
  ``RewardShaperConfig`` dataclass defaults, so most rounds are a one-line
  default-value diff.
* The environment is a frozen simulator that emits only the objective reward
  and reports factual per-step deltas via ``info["step_facts"]``; every piece
  of reward shaping must live here in ``RewardShapingWrapper`` and is disabled
  for evaluation.
* The joint action is one ``MultiDiscrete`` decision (one branch per unit,
  each branch = no-op + one entry per building). The baseline treats branches
  as conditionally independent given the shared features; coordination
  between units is an obvious axis for later structural improvements.
"""
from __future__ import annotations

import csv
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, fields, is_dataclass
from typing import Any, Dict, List, Mapping, Optional

import gymnasium as gym
import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableMultiInputActorCriticPolicy
from sb3_contrib.common.maskable.utils import get_action_masks
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
from torch import nn

from scripts.quake_rescue_env import EnvConfig, QuakeRescueEnv

logger = logging.getLogger(__name__)

_ENV_CONFIG_FIELDS = {field.name for field in fields(EnvConfig)}

# Keep evaluation seeds disjoint from the training seed range.
EVAL_ENV_SEED_OFFSET = 10_000

# Distance skip connection normalization constant (trial_0029)
DIST_MAX_NORM = 2000.0


# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    """Tunable knobs for the baseline masked PPO run."""

    total_timesteps: int = 2_000_000
    learning_rate: float = 3.0e-4
    n_steps: int = 512
    batch_size: int = 256
    n_epochs: int = 8
    gamma: float = 0.998
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    clip_range: float = 0.2
    seed: int = 42
    device: str = "auto"
    verbose: int = 1
    n_envs: int = 4
    features_dim: int = 384
    use_reward_shaping: bool = True
    fast_observations: bool = True


# ---------------------------------------------------------------------------
# Env-config helpers
# ---------------------------------------------------------------------------

def _coerce_env_config(env_cfg: Optional[Any] = None, seed: Optional[int] = None) -> EnvConfig:
    """Create an EnvConfig from None, an EnvConfig/dataclass, or a mapping."""

    if env_cfg is None:
        data: Dict[str, Any] = {}
    elif is_dataclass(env_cfg):
        data = asdict(env_cfg)
    elif isinstance(env_cfg, Mapping):
        data = dict(env_cfg)
    else:
        raise TypeError("env_cfg must be None, EnvConfig, a dataclass, or a mapping.")

    filtered = {k: v for k, v in data.items() if k in _ENV_CONFIG_FIELDS}
    cfg = EnvConfig(**filtered)
    if seed is not None:
        cfg.seed = int(seed)
        cfg.__post_init__()
    return cfg


def _clone_env_config(cfg: EnvConfig, seed: Optional[int] = None) -> EnvConfig:
    return _coerce_env_config(cfg, seed=seed if seed is not None else cfg.seed)


def _unwrap_env(env: gym.Env) -> QuakeRescueEnv:
    """Return the innermost environment of a wrapper stack."""

    while hasattr(env, "env"):
        env = env.env
    return env


# ---------------------------------------------------------------------------
# Feature extractor
# ---------------------------------------------------------------------------

class QuakeFeatureExtractor(BaseFeaturesExtractor):
    """Compact shared encoder over the Dict observation.

    Each observation block is flattened through a small linear encoder and the
    encodings are fused into one ``features_dim`` vector consumed by both the
    actor and the critic. From the full ``node_to_node_dists`` matrix only the
    unit-to-building block is used — it is the part that directly matters for
    dispatch decisions.
    """

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 384):
        super().__init__(observation_space, int(features_dim))
        spaces_dict = observation_space.spaces
        self.n_buildings = int(spaces_dict["buildings"].shape[0])
        self.n_units = int(spaces_dict["units"].shape[0])
        self.scalar_keys = [
            key for key in ("time", "rescued", "dead", "resources", "global")
            if key in spaces_dict
        ]

        road_flat = int(np.prod(spaces_dict["roads"].shape)) if "roads" in spaces_dict else 0
        dist_flat = self.n_units * self.n_buildings
        scalar_flat = int(sum(np.prod(spaces_dict[key].shape) for key in self.scalar_keys))

        def _block(in_dim: int, out_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.ReLU(),
                nn.LayerNorm(out_dim),
            )

        # Per-building encoder: 18 features -> d_b dims
        self._d_b = 32
        self.clearance_raw_dim = 4
        self.clearance_context_dim = 16
        self.clearance_encoder = nn.Sequential(
            nn.Linear(self.clearance_raw_dim, self.clearance_context_dim),
            nn.LayerNorm(self.clearance_context_dim),
        )
        self.building_net = _block(18 + self.clearance_context_dim + 4, self._d_b)  # +4 urgency features
        self.building_pool_proj = _block(self._d_b, 128)

        # Auxiliary building-level prediction heads (stop-gradient isolated)
        self.rescue_head = nn.Sequential(nn.Linear(self._d_b, 16), nn.ReLU(), nn.Linear(16, 1))
        self.death_head = nn.Sequential(nn.Linear(self._d_b, 16), nn.ReLU(), nn.Linear(16, 1))

        # Per-unit encoder: 17 features -> d_u dims
        self._d_u = 64
        self.unit_net = _block(17, self._d_u)

        # Unit-conditioned building attention
        self._d_attn = 16
        self.attn_query_proj = nn.Linear(self._d_u, self._d_b)
        self.attn_output_proj = nn.Linear(self._d_b, self._d_attn)

        self.dist_net = _block(dist_flat, 64)
        self.road_net = _block(road_flat, 64) if road_flat > 0 else None
        self.scalar_net = _block(max(scalar_flat, 1), 32)

        # building_pool_proj: 128, attn_flat: n_units * d_attn, unit pooled: d_u,
        # dist: 64, road: 64 (if present), scalar: 32
        attn_flat_dim = self.n_units * self._d_attn
        combined = 128 + attn_flat_dim + self._d_u + 64 + 32 + (64 if self.road_net is not None else 0)
        self.combine = nn.Sequential(
            nn.Linear(combined, int(features_dim)),
            nn.ReLU(),
            nn.LayerNorm(int(features_dim)),
        )

        # Learnable scale for attention-to-logit skip connection
        self.attn_logit_scale = nn.Parameter(th.tensor(0.1))
        self._cached_attn_logits = None
        self._cached_urgency_scores = None
        # Auxiliary predictions add 2 * n_buildings features to the output
        self._features_dim = features_dim + self.n_buildings * 2

    def forward(self, obs: Dict[str, th.Tensor]) -> th.Tensor:
        batch = obs["buildings"].shape[0]

        # --- Clearance context computation ---
        buildings_raw = obs["buildings"]  # [B, 36, 18]
        bldg_pos = buildings_raw[:, :, :2]  # [B, 36, 2]

        roads = obs["roads"]  # [B, 160, 10]
        road_node1 = roads[:, :, 0].long()  # node ID of endpoint 1
        road_node2 = roads[:, :, 1].long()  # node ID of endpoint 2
        road_pos1 = roads[:, :, 2:4]  # (x1, y1)
        road_pos2 = roads[:, :, 4:6]  # (x2, y2)
        road_blocked = roads[:, :, 7]  # blocked flag

        # Build node position lookup [B, 48, 2] via scatter
        n_nodes = obs["node_to_node_dists"].shape[1]
        node_pos = th.zeros(batch, n_nodes, 2, dtype=roads.dtype, device=roads.device)
        node_count = th.zeros(batch, n_nodes, 1, dtype=roads.dtype, device=roads.device)
        idx1 = road_node1.unsqueeze(-1).expand_as(road_pos1)
        idx2 = road_node2.unsqueeze(-1).expand_as(road_pos2)
        node_pos.scatter_add_(1, idx1, road_pos1)
        node_pos.scatter_add_(1, idx2, road_pos2)
        node_count.scatter_add_(1, road_node1.unsqueeze(-1),
                               th.ones(batch, roads.shape[1], 1, dtype=roads.dtype, device=roads.device))
        node_count.scatter_add_(1, road_node2.unsqueeze(-1),
                               th.ones(batch, roads.shape[1], 1, dtype=roads.dtype, device=roads.device))
        node_pos = node_pos / node_count.clamp(min=1)

        # Map each building to nearest road node
        bldg_node_dists = th.cdist(bldg_pos, node_pos)  # [B, 36, 48]
        nearest_node = bldg_node_dists.argmin(dim=-1)  # [B, 36]

        # Building-to-building shortest-path distances via node_to_node_dists
        dists = obs["node_to_node_dists"]  # [B, 48, 48]
        nn_exp = nearest_node.unsqueeze(-1).expand(batch, self.n_buildings, n_nodes)
        bldg_to_all = th.gather(dists, 1, nn_exp)  # [B, 36, 48]
        nn_col = nearest_node.unsqueeze(1).expand(batch, self.n_buildings, self.n_buildings)
        bldg_to_bldg = th.gather(bldg_to_all, 2, nn_col)  # [B, 36, 36]

        # Mask diagonal for mean; set to -inf for max
        diag_mask = th.eye(self.n_buildings, device=roads.device).unsqueeze(0).bool()
        bldg_for_mean = bldg_to_bldg.clone()
        bldg_for_mean[diag_mask.expand_as(bldg_for_mean)] = 0
        off_diag = self.n_buildings - 1
        mean_dist = bldg_for_mean.sum(dim=-1) / off_diag  # [B, 36]

        bldg_for_max = bldg_to_bldg.clone()
        bldg_for_max[diag_mask.expand_as(bldg_for_max)] = float("-inf")
        max_dist = bldg_for_max.max(dim=-1).values  # [B, 36]

        mean_dist = th.nan_to_num(mean_dist, nan=0.0, posinf=10.0)
        max_dist = th.nan_to_num(max_dist, nan=0.0, posinf=10.0)

        # Nearby road blockage fraction
        rn1 = road_node1.unsqueeze(1)  # [B, 1, 160]
        rn2 = road_node2.unsqueeze(1)  # [B, 1, 160]
        nn_exp2 = nearest_node.unsqueeze(-1)  # [B, 36, 1]
        adj_mask = ((rn1 == nn_exp2) | (rn2 == nn_exp2)).float()
        nearby_blocked = (adj_mask * road_blocked.unsqueeze(1)).sum(-1)
        nearby_total = adj_mask.sum(-1).clamp(min=1)
        nearby_blocked_frac = nearby_blocked / nearby_total

        # Unreachable building fraction
        threshold = 5.0
        unreachable_count = (bldg_to_bldg > threshold).float().sum(-1) / off_diag
        unreachable_count = th.nan_to_num(unreachable_count, nan=0.0)

        # Stack raw features and standardize per batch
        clearance_raw = th.stack(
            [mean_dist, max_dist, nearby_blocked_frac, unreachable_count], dim=-1
        )  # [B, 36, 4]
        clearance_raw = (clearance_raw - clearance_raw.mean(dim=1, keepdim=True)) / (
            clearance_raw.std(dim=1, keepdim=True) + 1e-8
        )
        clearance_ctx = self.clearance_encoder(clearance_raw)  # [B, 36, 16]

        # --- Building encoding with clearance context + urgency ---
        buildings_aug = th.cat([buildings_raw, clearance_ctx], dim=-1)  # [B, 36, 34]

        # Compute 4 urgency features per building from raw observations
        time_since_discovery = buildings_raw[:, :, 6].clamp(min=0.0, max=1.0)
        unrescued_count = buildings_raw[:, :, 8]
        time_since_triage = buildings_raw[:, :, 11]
        urgency_score = (
            unrescued_count / th.clamp(time_since_discovery + 1.0, min=1.0)
        ) * (1.0 + time_since_triage / 240.0)
        # Normalize urgency_score to [0, 1] across buildings in the batch
        urgency_max = urgency_score.amax(dim=1, keepdim=True).clamp(min=1e-8)
        urgency_score = urgency_score / urgency_max
        # Cache urgency_score for type-specific bias in policy (trial_0024)
        self._cached_urgency_scores = urgency_score  # [B, 36]
        urgency_features = th.stack(
            [time_since_discovery, unrescued_count, time_since_triage, urgency_score],
            dim=-1,
        )  # [B, 36, 4]

        # raw(18) + clearance_context(16) + urgency(4) = 38
        buildings_aug = th.cat([buildings_aug, urgency_features], dim=-1)  # [B, 36, 38]
        building_embs = self.building_net(
            buildings_aug.reshape(batch * self.n_buildings, -1)
        ).reshape(batch, self.n_buildings, self._d_b)
        building_pooled = self.building_pool_proj(building_embs.mean(dim=1))

        # === Auxiliary building-level predictions (stop-gradient isolated) ===
        detached_bld = building_embs.detach()  # CRITICAL: prevents aux gradients from corrupting encoder
        self._last_detached_building_embs = detached_bld  # Cache for policy rescue-prediction bias (trial_0027)
        aux_rescue_logits = self.rescue_head(detached_bld).squeeze(-1)  # [batch, 36]
        aux_death_logits = self.death_head(detached_bld).squeeze(-1)    # [batch, 36]
        # Cache for auxiliary loss callback
        self._cached_bld_emb_np = detached_bld.detach().cpu().numpy()
        self._cached_building_obs_np = obs["buildings"].detach().cpu().numpy()

        # Per-unit encoding -> (batch, n_units, d_u)
        unit_embs = self.unit_net(
            obs["units"].reshape(batch * self.n_units, -1)
        ).reshape(batch, self.n_units, self._d_u)
        unit_pooled = unit_embs.mean(dim=1)

        # Unit-conditioned building attention
        queries = self.attn_query_proj(unit_embs)  # (batch, n_units, d_b)
        attn_scores = th.bmm(queries, building_embs.transpose(1, 2)) / math.sqrt(self._d_b)
        self._cached_attn_logits = attn_scores * self.attn_logit_scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_contexts = th.bmm(attn_weights, building_embs)  # (batch, n_units, d_b)
        attn_projected = F.relu(self.attn_output_proj(attn_contexts))  # (batch, n_units, d_attn)
        attn_flat = attn_projected.reshape(batch, -1)  # (batch, n_units * d_attn)

        parts = [building_pooled, attn_flat, unit_pooled]

        # Unit rows sit after the building rows in the square distance matrix.
        dist_sub = obs["node_to_node_dists"][
            :,
            self.n_buildings : self.n_buildings + self.n_units,
            : self.n_buildings,
        ]
        parts.append(self.dist_net(dist_sub.reshape(batch, -1)))

        # Cache normalized unit-to-building distances for skip connection (trial_0029)
        # Shape: (batch, n_units, n_buildings) = (batch, 12, 36)
        self.cached_dist_logits = th.clamp(dist_sub / DIST_MAX_NORM, 0.0, 1.0)

        if self.road_net is not None:
            parts.append(self.road_net(obs["roads"].reshape(batch, -1)))

        scalar_parts = [obs[key].reshape(batch, -1) for key in self.scalar_keys]
        if scalar_parts:
            scalar = th.cat(scalar_parts, dim=-1)
        else:
            scalar = th.zeros((batch, 1), dtype=parts[0].dtype, device=parts[0].device)
        parts.append(self.scalar_net(scalar))

        features = self.combine(th.cat(parts, dim=-1))
        # Concatenate auxiliary building-level predictions as additional features
        return th.cat([features, aux_rescue_logits, aux_death_logits], dim=-1)  # [batch, features_dim + 72]


# ---------------------------------------------------------------------------
# Reward shaping
# ---------------------------------------------------------------------------

@dataclass
class RewardShaperConfig:
    """Training-time reward-shaping weights.

    The frozen environment returns only the objective reward (rescues, deaths,
    terminal ratio) and reports factual per-step deltas in
    ``info["step_facts"]``. This config maps those facts onto a dense shaping
    signal along the scan -> search -> discovery -> triage -> rescue task
    chain. Shaping is applied only to training envs; evaluation always runs on
    the pure objective.
    """

    per_scan: float = 0.02
    per_search: float = 0.05
    per_discovery: float = 0.05
    per_triage: float = 0.05
    per_clearance: float = 0.10
    invalid_assignment: float = -0.10
    step_penalty: float = -0.001
    passivity_penalty_weight: float = 0.03
    backlog_penalty_weight: float = 0.015


class RewardShapingWrapper(gym.Wrapper):
    """Add dense shaping from ``info["step_facts"]`` to the objective reward."""

    def __init__(self, env: gym.Env, config: Optional[RewardShaperConfig] = None):
        super().__init__(env)
        self.shaper_cfg = config or RewardShaperConfig()
        self.backlog_count = 0

    def step(self, action):
        # Capture action masks BEFORE stepping to reflect decision-point state
        pre_step_masks = self.env.action_masks().reshape(12, 37)
        obs, reward, terminated, truncated, info = self.env.step(action)
        cfg = self.shaper_cfg
        facts = info.get("step_facts", {}) if isinstance(info, dict) else {}

        shaping = cfg.step_penalty
        shaping += facts.get("new_scans", 0) * cfg.per_scan
        shaping += facts.get("new_searches", 0) * cfg.per_search
        shaping += facts.get("new_discoveries", 0) * cfg.per_discovery
        shaping += facts.get("new_triaged", 0) * cfg.per_triage
        shaping += facts.get("cleared_delta", 0) * cfg.per_clearance
        shaping += facts.get("invalid_assignments", 0) * cfg.invalid_assignment

        # Passivity penalty: penalize assignable units that chose no-op
        assignable = pre_step_masks[:, 1:].any(axis=1)  # (12,) bool
        action_arr = np.asarray(action)
        chose_noop = (action_arr == 0)  # (12,) bool
        passivity_penalty = cfg.passivity_penalty_weight * float((assignable & chose_noop).sum())
        shaping -= passivity_penalty

        # Backlog penalty: penalize discovered-but-unrescued survivors
        new_disc = facts.get('new_discoveries', 0)
        rescued = facts.get('rescued_delta', 0)
        dead = facts.get('dead_delta', 0)
        self.backlog_count = max(self.backlog_count + new_disc - rescued - dead, 0)
        backlog_penalty = -cfg.backlog_penalty_weight * self.backlog_count
        shaping += backlog_penalty

        if shaping:
            reward = float(reward) + float(shaping)
            info = dict(info)
            info["reward_shaping_total"] = float(shaping)

        # Reset backlog counter on episode boundary
        if facts.get('ended', False):
            self.backlog_count = 0

        return obs, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        return _mask_fn(self.env)


# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

def _mask_fn(env) -> np.ndarray:
    if hasattr(env, "action_masks"):
        return np.asarray(env.action_masks(), dtype=bool)
    return np.asarray(_unwrap_env(env).action_masks(), dtype=bool)


def make_env(
    cfg: Optional[Any] = None,
    use_reward_shaping: bool = True,
    heuristic_filter_k: int = 0,
    local_filter_k: int = 0,
    action_filter_mode: str = "none",
    fast_observations: Optional[bool] = None,
    reward_shaper_config: Optional[RewardShaperConfig] = None,
    use_heuristic_obs: bool = False,
    heuristic_prior_config: Optional[Any] = None,
) -> gym.Env:
    """Create a QuakeRescueEnv wrapped for MaskablePPO.

    The baseline keeps native env action masks authoritative and applies no
    candidate filtering or heuristic observation augmentation; the
    ``heuristic_filter_k`` / ``local_filter_k`` / ``use_heuristic_obs`` /
    ``heuristic_prior_config`` parameters are accepted for interface
    compatibility and are currently no-ops. ``action_filter_mode`` must be
    "none" or "native".

    ``use_reward_shaping=True`` wraps the env in ``RewardShapingWrapper``;
    pass ``False`` (e.g. for evaluation) to score on the pure objective.
    """

    if action_filter_mode not in ("none", "native"):
        raise ValueError(f"Unsupported action_filter_mode: {action_filter_mode!r}")

    env_cfg = _coerce_env_config(cfg)
    if fast_observations is not None:
        env_cfg.fast_observations = bool(fast_observations)
        if hasattr(env_cfg, "full_distance_observations"):
            env_cfg.full_distance_observations = not env_cfg.fast_observations
    env: gym.Env = QuakeRescueEnv(env_cfg)

    if use_reward_shaping:
        env = RewardShapingWrapper(env, reward_shaper_config or RewardShaperConfig())

    return ActionMasker(env, _mask_fn)


# ---------------------------------------------------------------------------
# Training callback
# ---------------------------------------------------------------------------

class EpisodeMetricsCallback(BaseCallback):
    """Record per-episode reward and terminal environment metrics to CSV."""

    def __init__(self, log_path: str, flush_every: int = 10, verbose: int = 0):
        super().__init__(verbose)
        self.log_path = log_path
        self.flush_every = max(int(flush_every), 1)
        self._episode_idx = 0
        self._rows: List[Dict[str, Any]] = []
        self._ep_rewards: Optional[np.ndarray] = None
        self._ep_steps: Optional[np.ndarray] = None

    def _on_step(self) -> bool:
        rewards = np.asarray(self.locals.get("rewards", [0.0]), dtype=np.float32).reshape(-1)
        dones = np.asarray(self.locals.get("dones", [False]), dtype=bool).reshape(-1)
        infos = list(self.locals.get("infos", [{} for _ in range(len(rewards))]))

        if self._ep_rewards is None or len(self._ep_rewards) != len(rewards):
            self._ep_rewards = np.zeros(len(rewards), dtype=np.float64)
            self._ep_steps = np.zeros(len(rewards), dtype=np.int64)

        self._ep_rewards += rewards
        self._ep_steps += 1

        for idx, done in enumerate(dones):
            if not done:
                continue
            info = infos[idx] if idx < len(infos) else {}
            rescued = int(info.get("rescued_count", -1))
            dead = int(info.get("dead_count", -1))
            survivor_count = int(info.get("survivor_count", 1))
            ratio = float(
                info.get("rescue_ratio", rescued / survivor_count if survivor_count > 0 else 0.0)
            )
            row = {
                "episode": self._episode_idx,
                "timestep": self.num_timesteps,
                "reward": round(float(self._ep_rewards[idx]), 4),
                "rescued": rescued,
                "dead": dead,
                "rescue_ratio": round(ratio, 4),
                "steps": int(self._ep_steps[idx]),
                "reopened_road_count": int(info.get("reopened_road_count", -1)),
                "cleared_road_count": int(info.get("cleared_road_count", -1)),
                "invalid_assignments": int(info.get("invalid_assignments", -1)),
            }
            self._rows.append(row)
            self._episode_idx += 1
            self._ep_rewards[idx] = 0.0
            self._ep_steps[idx] = 0

            if self._episode_idx % self.flush_every == 0:
                self._flush_csv()
                logger.info(
                    "[Train monitor] ep=%d ts=%d reward=%.2f rescued=%d dead=%d ratio=%.3f",
                    row["episode"],
                    row["timestep"],
                    row["reward"],
                    row["rescued"],
                    row["dead"],
                    row["rescue_ratio"],
                )

        return True

    def _on_training_end(self) -> None:
        self._flush_csv()

    def _flush_csv(self):
        if not self._rows:
            return
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        keys = list(self._rows[0].keys())
        with open(self.log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self._rows)

    @property
    def logged_rows(self) -> List[Dict[str, Any]]:
        return list(self._rows)


class _BestModelCallback(BaseCallback):
    """Periodically evaluate and save the best model by mean rescue ratio."""

    def __init__(
        self,
        eval_env: gym.Env,
        eval_freq: int = 50_000,
        n_eval_episodes: int = 10,
        eval_seed: int = 9999,
        best_model_save_path: str = "",
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.eval_seed = eval_seed
        self.best_model_save_path = best_model_save_path
        self.best_mean_ratio = -float("inf")

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq != 0:
            return True

        ratios: List[float] = []
        for ep in range(self.n_eval_episodes):
            obs, _ = self.eval_env.reset(seed=self.eval_seed + ep)
            done = False
            while not done:
                masks = self.eval_env.action_masks()
                action, _ = self.model.predict(obs, action_masks=masks, deterministic=True)
                obs, _reward, terminated, truncated, _info = self.eval_env.step(action)
                done = bool(terminated) or bool(truncated)

            inner = _unwrap_env(self.eval_env)
            rescued = int(getattr(inner, "rescued_count", 0))
            survivor_count = int(getattr(inner, "survivor_count", 0))
            ratio = rescued / survivor_count if survivor_count > 0 else 0.0
            ratios.append(ratio)

        mean_ratio = float(np.mean(ratios))
        if self.verbose >= 1:
            logger.info(
                "[BestModel eval] ts=%d mean_ratio=%.4f (best=%.4f)",
                self.num_timesteps, mean_ratio, self.best_mean_ratio,
            )
        if mean_ratio > self.best_mean_ratio:
            self.best_mean_ratio = mean_ratio
            if self.best_model_save_path:
                os.makedirs(self.best_model_save_path, exist_ok=True)
                self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                if self.verbose >= 1:
                    logger.info("[BestModel] New best saved: ratio=%.4f", mean_ratio)
        return True


class AuxBuildingLossCallback(BaseCallback):
    """Compute BCE auxiliary loss on detached building embeddings at rollout end.

    Trains rescue_head/death_head with stop-gradient isolation: head
    parameters receive gradients *only* from this callback's BCE loss,
    NOT from PPO loss (building embeddings are detached in forward()).

    Column indices (rescue_col, death_col) identify per-building rescued
    and dead counts in the buildings observation tensor [36, 18].
    """

    def __init__(
        self,
        aux_weight: float = 0.05,
        lr: float = 3e-4,
        rescue_col: Optional[int] = None,
        death_col: Optional[int] = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.aux_weight = aux_weight
        self.lr = lr
        self.rescue_col = rescue_col
        self.death_col = death_col
        self._bld_emb_list: list = []
        self._bld_obs_list: list = []
        self._head_optimizer: Optional[Any] = None

    def _on_training_start(self) -> None:
        fe = self.model.policy.features_extractor
        head_params = list(fe.rescue_head.parameters()) + list(fe.death_head.parameters())
        self._head_optimizer = th.optim.Adam(head_params, lr=self.lr)

    def _on_step(self) -> bool:
        fe = self.model.policy.features_extractor
        cached_emb = getattr(fe, '_cached_bld_emb_np', None)
        cached_obs = getattr(fe, '_cached_building_obs_np', None)
        if cached_emb is not None and cached_obs is not None:
            self._bld_emb_list.append(cached_emb)
            self._bld_obs_list.append(cached_obs)
            fe._cached_bld_emb_np = None
            fe._cached_building_obs_np = None
        return True

    def _on_rollout_end(self) -> None:
        if not self._bld_emb_list or self.rescue_col is None or self.death_col is None:
            self._bld_emb_list.clear()
            self._bld_obs_list.clear()
            return

        fe = self.model.policy.features_extractor
        device = self.model.device

        bld_embs = np.concatenate(self._bld_emb_list, axis=0)  # [N, 36, 32]
        bld_obs = np.concatenate(self._bld_obs_list, axis=0)   # [N, 36, 18]

        bld_embs_t = th.from_numpy(bld_embs).float().to(device)
        bld_obs_t = th.from_numpy(bld_obs).float().to(device)

        with th.enable_grad():
            rescue_logits = fe.rescue_head(bld_embs_t).squeeze(-1)  # [N, 36]
            death_logits = fe.death_head(bld_embs_t).squeeze(-1)    # [N, 36]

            rescue_labels = (bld_obs_t[:, :, self.rescue_col] > 0).float()
            death_labels = (bld_obs_t[:, :, self.death_col] > 0).float()

            rescue_loss = F.binary_cross_entropy_with_logits(rescue_logits, rescue_labels)
            death_loss = F.binary_cross_entropy_with_logits(death_logits, death_labels)
            total_loss = self.aux_weight * (rescue_loss + death_loss)

            self._head_optimizer.zero_grad()
            total_loss.backward()
            self._head_optimizer.step()

        if self.verbose >= 2:
            logger.info(
                "[AuxBldLoss] loss=%.6f (rescue=%.6f, death=%.6f) N=%d",
                total_loss.item(), rescue_loss.item(), death_loss.item(),
                bld_embs.shape[0],
            )

        self._bld_emb_list.clear()
        self._bld_obs_list.clear()


# ---------------------------------------------------------------------------
# Skip-connection policy
# ---------------------------------------------------------------------------

class SkipConnectionMaskablePolicy(MaskableMultiInputActorCriticPolicy):
    """MaskableMultiInputActorCriticPolicy with attention-to-logit skip connection.

    Adds cached raw cross-attention scores directly to action logits before
    distribution construction, bypassing the shared bottleneck.
    """

    # --- Anti-duplication constants (trial_0015) ---
    # Unit-type groupings by index in the MultiDiscrete action vector.
    # Medical ([9]) excluded: single-unit type needs no peer coordination.
    UNIT_TYPE_GROUPS = {
        "drone": [0, 1, 2],
        "search": [3, 4],
        "rescue": [5, 6, 7, 8],
        "clearance": [10, 11],
    }
    COORDINATION_SCALE = 0.3  # strength of peer-mean logit suppression
    NUM_UNITS = 12
    NUM_ACTIONS = 37  # 1 no-op + 36 buildings

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Type-specific urgency logit bias (trial_0024): learnable scalar
        # applied only to rescue+medical unit action logits.
        self.urgency_logit_bias = nn.Parameter(th.zeros(1))
        # Rescue-prediction logit bias weight (trial_0027): learnable scalar
        # applied to rescue+medical units via sigmoid(rescue_head) predictions.
        self.rescue_pred_weight = nn.Parameter(th.zeros(1))
        # Distance skip connection scale (trial_0029): learnable scalar
        # applied as -scale * normalized_distance to building logits.
        self.dist_skip_scale = nn.Parameter(th.tensor(0.5))
        # Learnable no-op suppression for rescue+medical units (trial_0031):
        # subtracted from no-op logit when valid building targets exist.
        self.noop_suppress = nn.Parameter(th.tensor([0.1]))
        # Boolean mask: True for rescue units [5-8] and medical unit [9].
        self.register_buffer(
            'rescue_medical_mask',
            th.tensor(
                [False, False, False, False, False,
                 True, True, True, True, True,
                 False, False],
                dtype=th.bool,
            ),
        )

    def predict(self, observation, state=None, episode_start=None,
                deterministic=False, action_masks=None):
        """Cache action masks for conditional noop suppression in forward pass."""
        if action_masks is not None:
            masks_t = th.as_tensor(
                action_masks, dtype=th.bool, device=next(self.parameters()).device
            )
            # Ensure 2D shape (n_envs, NUM_UNITS * NUM_ACTIONS)
            if masks_t.dim() == 1:
                masks_t = masks_t.reshape(-1, self.NUM_UNITS * self.NUM_ACTIONS)
            self._current_action_masks = masks_t
        else:
            self._current_action_masks = None
        return super().predict(
            observation, state=state, episode_start=episode_start,
            deterministic=deterministic, action_masks=action_masks,
        )

    def evaluate_actions(self, obs, actions, action_masks=None):
        """Cache action masks for conditional noop suppression during training."""
        if action_masks is not None:
            masks_t = th.as_tensor(
                action_masks, dtype=th.bool, device=actions.device
            )
            if masks_t.dim() == 1:
                masks_t = masks_t.reshape(-1, self.NUM_UNITS * self.NUM_ACTIONS)
            self._current_action_masks = masks_t
        else:
            self._current_action_masks = None
        return super().evaluate_actions(obs, actions, action_masks=action_masks)

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor):
        mean_actions = self.action_net(latent_pi)  # (batch, 444)

        # Inject attention skip connection if available
        feat_ex = self.features_extractor
        cached = getattr(feat_ex, '_cached_attn_logits', None)
        if cached is not None:
            # Apply type-specific urgency bias (trial_0024)
            urgency_scores = getattr(feat_ex, '_cached_urgency_scores', None)
            if urgency_scores is not None:
                # urgency_scores: [B, 36], rescue_medical_mask: [12]
                # Bias only affects rescue+medical unit rows (indices 5-9)
                cached = cached + self.urgency_logit_bias * (
                    urgency_scores.unsqueeze(1)
                    * self.rescue_medical_mask.unsqueeze(0).unsqueeze(2)
                )
            batch_size = mean_actions.shape[0]
            n_units = int(feat_ex.n_units)
            n_buildings = int(feat_ex.n_buildings)
            n_actions_per_unit = n_buildings + 1  # no-op + buildings
            # Reshape to (batch, n_units, n_actions_per_unit)
            ma = mean_actions.view(batch_size, n_units, n_actions_per_unit)
            # Add attention logits to building columns (skip no-op col 0)
            ma[:, :, 1 : 1 + n_buildings] = ma[:, :, 1 : 1 + n_buildings] + cached
            mean_actions = ma.view(batch_size, -1)

        # Anti-duplication: subtract peer-mean building logits for same-type
        # units to reduce duplicate assignments. This is a soft winner-take-all
        # at the logit level, parameter-free and differentiable.
        # COORDINATION_SCALE controls suppression strength.
        # See trial_0015 rationale.
        batch_size = mean_actions.shape[0]
        logits = mean_actions.view(batch_size, self.NUM_UNITS, self.NUM_ACTIONS)
        # Rescue-prediction logit bias (trial_0027): learned per-building
        # predictions weighted by rescue_pred_weight, applied to rescue+medical units only.
        detached_bld_embs = getattr(feat_ex, '_last_detached_building_embs', None)
        if detached_bld_embs is not None:
            rescue_preds = feat_ex.rescue_head(detached_bld_embs).reshape(batch_size, -1)  # [B, 36]
            rescue_pred_bias_per_bld = self.rescue_pred_weight * th.sigmoid(rescue_preds)  # [B, 36]
            # Zero tensor matching logits; bias only rescue+medical building columns
            rescue_pred_bias = logits.new_zeros(logits.shape)
            rescue_pred_bias[:, self.rescue_medical_mask, 1:] = rescue_pred_bias_per_bld.unsqueeze(1)
            logits = logits + rescue_pred_bias
        # Distance skip connection (trial_0029): inject -scale * normalized
        # unit-to-building distances into building logits for all units.
        cached_dist = getattr(feat_ex, 'cached_dist_logits', None)
        if cached_dist is not None:
            # cached_dist: (batch, n_units, n_buildings) = (batch, 12, 36)
            dist_bias = self.dist_skip_scale * (-cached_dist)  # negative so closer = higher logit
            # Pad no-op column with zeros, then add to logits
            dist_bias_padded = th.cat([th.zeros(batch_size, self.NUM_UNITS, 1, device=logits.device), dist_bias], dim=-1)
            logits = logits + dist_bias_padded
        # Conditional no-op suppression for rescue+medical units (trial_0031):
        # reduce no-op logit only when at least one valid building target exists.
        cached_masks = getattr(self, '_current_action_masks', None)
        if cached_masks is not None:
            # Reshape to (n, NUM_UNITS, NUM_ACTIONS) and validate batch match
            masks_flat = cached_masks.reshape(-1)
            n_per_env = self.NUM_UNITS * self.NUM_ACTIONS
            n_cached = masks_flat.numel() // n_per_env
            if n_cached == batch_size:
                masks_2d = masks_flat.view(batch_size, self.NUM_UNITS, self.NUM_ACTIONS)
                has_valid_target = masks_2d[:, :, 1:].any(dim=-1)  # (batch, 12)
                suppress_val = th.clamp(F.softplus(self.noop_suppress), 0.0, 0.5)
                suppress_mask = (
                    has_valid_target & self.rescue_medical_mask.unsqueeze(0)
                ).unsqueeze(-1).float()
                logits[:, :, 0:1] = logits[:, :, 0:1] - suppress_val * suppress_mask
        building_logits = logits[:, :, 1:]  # (batch, 12, 36) skip no-op col

        for _type_name, indices in self.UNIT_TYPE_GROUPS.items():
            K = len(indices)
            if K <= 1:
                continue
            idx = list(indices)
            # Sum building logits across all same-type units
            type_sum = building_logits[:, idx, :].sum(dim=1, keepdim=True)
            # Self-excluded peer mean: (total - self) / (K - 1)
            self_excluded_mean = (type_sum - building_logits[:, idx, :]) / (K - 1)
            building_logits[:, idx, :] = (
                building_logits[:, idx, :]
                - self.COORDINATION_SCALE * self_excluded_mean
            )

        logits[:, :, 1:] = building_logits
        mean_actions = logits.view(batch_size, -1)

        return self.action_dist.proba_distribution(mean_actions)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class RLTrainer:
    """End-to-end train, evaluate, and save pipeline."""

    def __init__(
        self,
        env_cfg: Optional[Any],
        train_cfg: TrainConfig,
        output_dir: str = "run/default",
    ):
        self.env_cfg = _coerce_env_config(env_cfg)
        self.train_cfg = train_cfg
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        base_seed = int(self.env_cfg.seed)
        # Capture only picklable plain values (not ``self``) so the env
        # factories can be shipped to SubprocVecEnv workers via cloudpickle.
        env_cfg_value = self.env_cfg
        tcfg = train_cfg

        def _make_env_fn(rank: int):
            def _init():
                cfg = _clone_env_config(env_cfg_value, seed=base_seed + rank)
                return make_env(
                    cfg,
                    use_reward_shaping=tcfg.use_reward_shaping,
                    fast_observations=tcfg.fast_observations,
                )

            return _init

        if train_cfg.n_envs > 1:
            env_fns = [_make_env_fn(rank) for rank in range(train_cfg.n_envs)]
            try:
                vec_env = SubprocVecEnv(env_fns)
            except Exception as exc:  # pragma: no cover - platform fallback
                logger.warning(
                    "SubprocVecEnv unavailable (%s); falling back to DummyVecEnv.",
                    exc,
                )
                vec_env = DummyVecEnv(env_fns)
            self.train_env = VecMonitor(vec_env)
        else:
            self.train_env = _make_env_fn(0)()

        self.eval_env = make_env(
            _clone_env_config(self.env_cfg, seed=base_seed + EVAL_ENV_SEED_OFFSET),
            use_reward_shaping=False,
            fast_observations=train_cfg.fast_observations,
        )

        policy_kwargs = {
            "features_extractor_class": QuakeFeatureExtractor,
            "features_extractor_kwargs": {"features_dim": train_cfg.features_dim},
            "net_arch": dict(pi=[256, 128], vf=[256, 128]),
        }

        self.model = MaskablePPO(
            SkipConnectionMaskablePolicy,
            self.train_env,
            learning_rate=train_cfg.learning_rate,
            n_steps=train_cfg.n_steps,
            batch_size=train_cfg.batch_size,
            n_epochs=train_cfg.n_epochs,
            gamma=train_cfg.gamma,
            gae_lambda=train_cfg.gae_lambda,
            ent_coef=train_cfg.ent_coef,
            vf_coef=train_cfg.vf_coef,
            max_grad_norm=train_cfg.max_grad_norm,
            clip_range=train_cfg.clip_range,
            seed=train_cfg.seed,
            device=train_cfg.device,
            verbose=train_cfg.verbose,
            policy_kwargs=policy_kwargs,
        )

        # Cosine LR schedule: 3e-4 at start → 5e-5 at end
        self.model.lr_schedule = lambda progress: 5e-5 + (3e-4 - 5e-5) * 0.5 * (1 + math.cos(math.pi * (1 - progress)))

        self.metrics_cb = EpisodeMetricsCallback(
            log_path=os.path.join(output_dir, "training_log.csv"),
        )
        self._best_model_callback = _BestModelCallback(
            eval_env=self.eval_env,
            eval_freq=50_000,
            n_eval_episodes=10,
            eval_seed=9999,
            best_model_save_path=self.output_dir,
            verbose=train_cfg.verbose,
        )
        # Auxiliary building-level BCE loss callback (stop-gradient isolated)
        # Building obs columns: 9=rescued_count, 10=dead_count per building
        self._aux_bld_callback = AuxBuildingLossCallback(
            aux_weight=0.05,
            lr=train_cfg.learning_rate,
            rescue_col=9,
            death_col=10,
            verbose=train_cfg.verbose,
        )

    @property
    def env(self):
        return self.train_env

    def train(self, total_timesteps: Optional[int] = None) -> float:
        ts = int(total_timesteps or self.train_cfg.total_timesteps)
        logger.info("Starting baseline MaskablePPO for %d timesteps", ts)
        t0 = time.time()

        combined_cb = CallbackList([self.metrics_cb, self._best_model_callback, self._aux_bld_callback])
        self.model.learn(total_timesteps=ts, callback=combined_cb)
        elapsed = time.time() - t0
        logger.info("Training finished in %.1f s", elapsed)

        # Load best checkpoint if available
        best_path = os.path.join(self.output_dir, "best_model.zip")
        if os.path.exists(best_path):
            self.model = MaskablePPO.load(best_path)
            logger.info(
                "Loaded best checkpoint from %s (best_mean_ratio=%.4f)",
                best_path, self._best_model_callback.best_mean_ratio,
            )

        self.model.save(os.path.join(self.output_dir, "final_model"))
        self.metrics_cb._flush_csv()
        return elapsed

    def evaluate(
        self,
        n_episodes: int = 20,
        seed: int = 1000,
        deterministic: bool = True,
    ) -> Dict[str, Any]:
        rewards: List[float] = []
        rescued_list: List[int] = []
        dead_list: List[int] = []
        ratio_list: List[float] = []
        length_list: List[int] = []
        metrics_list: List[Dict[str, Any]] = []

        for ep in range(n_episodes):
            obs, _ = self.eval_env.reset(seed=seed + ep)
            total_reward = 0.0
            steps = 0
            done = False
            final_info: Dict[str, Any] = {}
            while not done:
                masks = get_action_masks(self.eval_env)
                action, _state = self.model.predict(
                    obs,
                    action_masks=masks,
                    deterministic=deterministic,
                )
                obs, reward, terminated, truncated, info = self.eval_env.step(action)
                total_reward += float(reward)
                steps += 1
                done = bool(terminated) or bool(truncated)
                if done:
                    final_info = dict(info)

            inner = _unwrap_env(self.eval_env)
            rescued = int(getattr(inner, "rescued_count", 0))
            dead = int(getattr(inner, "dead_count", 0))
            survivor_count = int(getattr(inner, "survivor_count", 0))
            ratio = rescued / survivor_count if survivor_count > 0 else 0.0

            rewards.append(float(total_reward))
            rescued_list.append(rescued)
            dead_list.append(dead)
            ratio_list.append(float(ratio))
            length_list.append(steps)
            metrics_list.append(final_info)

        return {
            "episode_rewards": [round(r, 4) for r in rewards],
            "episode_rescued": rescued_list,
            "episode_dead": dead_list,
            "episode_rescue_ratios": [round(r, 4) for r in ratio_list],
            "episode_lengths": length_list,
            "episode_metrics": metrics_list,
            "mean_reward": round(float(np.mean(rewards)), 4) if rewards else 0.0,
            "std_reward": round(float(np.std(rewards)), 4) if rewards else 0.0,
            "mean_rescued": round(float(np.mean(rescued_list)), 2) if rescued_list else 0.0,
            "mean_dead": round(float(np.mean(dead_list)), 2) if dead_list else 0.0,
            "mean_rescue_ratio": round(float(np.mean(ratio_list)), 4) if ratio_list else 0.0,
            "mean_length": round(float(np.mean(length_list)), 2) if length_list else 0.0,
        }

    # Retained alias: diagnostics/analysis code may unwrap via the trainer.
    _get_quake_env = staticmethod(_unwrap_env)

    def save_results(self, eval_results: Dict[str, Any], train_time: float):
        with open(os.path.join(self.output_dir, "rl_eval_results.json"), "w") as f:
            json.dump(eval_results, f, indent=2)

        meta = {
            "algorithm": "baseline_masked_multidiscrete_ppo",
            "policy_class": type(self.model.policy).__name__,
            "training_flow": "train_to_budget_then_evaluate_final_policy",
            "train_config": asdict(self.train_cfg),
            "env_config": asdict(self.env_cfg),
            "train_wall_time_s": round(float(train_time), 2),
            "total_episodes_logged": len(self.metrics_cb.logged_rows),
        }
        with open(os.path.join(self.output_dir, "training_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, default=str)

        self._log_output_summary()

    def _log_output_summary(self):
        for fname in (
            "training_log.csv",
            "training_meta.json",
            "final_model.zip",
            "rl_eval_results.json",
        ):
            path = os.path.join(self.output_dir, fname)
            logger.info("  [%s] %s", "OK" if os.path.exists(path) else "MISSING", fname)


__all__ = [
    "TrainConfig",
    "QuakeFeatureExtractor",
    "RewardShaperConfig",
    "RewardShapingWrapper",
    "make_env",
    "RLTrainer",
    "EVAL_ENV_SEED_OFFSET",
]
