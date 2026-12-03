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
from sb3_contrib.common.maskable.utils import get_action_masks
from sb3_contrib.common.wrappers import ActionMasker
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
from torch import nn

from scripts.quake_rescue_env import EnvConfig, QuakeRescueEnv

logger = logging.getLogger(__name__)

_ENV_CONFIG_FIELDS = {field.name for field in fields(EnvConfig)}

# Keep evaluation seeds disjoint from the training seed range.
EVAL_ENV_SEED_OFFSET = 10_000


# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    """Tunable knobs for the baseline masked PPO run."""

    total_timesteps: int = 1_000_000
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
        self.building_net = _block(18, self._d_b)
        self.building_pool_proj = _block(self._d_b, 128)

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

    def forward(self, obs: Dict[str, th.Tensor]) -> th.Tensor:
        batch = obs["buildings"].shape[0]

        # Per-building encoding -> (batch, n_buildings, d_b)
        building_embs = self.building_net(
            obs["buildings"].reshape(batch * self.n_buildings, -1)
        ).reshape(batch, self.n_buildings, self._d_b)
        building_pooled = self.building_pool_proj(building_embs.mean(dim=1))

        # Per-unit encoding -> (batch, n_units, d_u)
        unit_embs = self.unit_net(
            obs["units"].reshape(batch * self.n_units, -1)
        ).reshape(batch, self.n_units, self._d_u)
        unit_pooled = unit_embs.mean(dim=1)

        # Unit-conditioned building attention
        queries = self.attn_query_proj(unit_embs)  # (batch, n_units, d_b)
        attn_scores = th.bmm(queries, building_embs.transpose(1, 2)) / math.sqrt(self._d_b)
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

        if self.road_net is not None:
            parts.append(self.road_net(obs["roads"].reshape(batch, -1)))

        scalar_parts = [obs[key].reshape(batch, -1) for key in self.scalar_keys]
        if scalar_parts:
            scalar = th.cat(scalar_parts, dim=-1)
        else:
            scalar = th.zeros((batch, 1), dtype=parts[0].dtype, device=parts[0].device)
        parts.append(self.scalar_net(scalar))

        return self.combine(th.cat(parts, dim=-1))


# ---------------------------------------------------------------------------
# Per-unit-type feature projections
# ---------------------------------------------------------------------------

class TypeProjectionModule(nn.Module):
    """Per-unit-type feature projections for gradient disentanglement.
    Near-identity initialized so initial behaviour ≈ unprojected."""

    TYPE_NAMES = ('drone', 'search', 'rescue', 'medical', 'clearance')

    def __init__(self, features_dim: int = 384):
        super().__init__()
        self.projections = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(features_dim, features_dim), nn.ReLU())
            for name in self.TYPE_NAMES
        })
        # Near-identity initialization: weight ≈ I + N(0,0.01), bias = 0
        for proj in self.projections.values():
            linear = proj[0]
            with th.no_grad():
                nn.init.eye_(linear.weight)
                linear.weight.add_(th.randn_like(linear.weight) * 0.01)
                nn.init.zeros_(linear.bias)

    def forward(self, features: th.Tensor, unit_obs: th.Tensor) -> th.Tensor:
        """
        features: (batch, features_dim) — shared features from QuakeFeatureExtractor
        unit_obs: (batch, 12, 17) — unit observations, cols 0-4 = type one-hot
        returns:  (batch, 12, features_dim) — per-unit type-projected features
        """
        features_dim = features.shape[-1]
        type_indices = unit_obs[:, :, :5].argmax(dim=-1)  # (batch, 12)

        expanded = features.unsqueeze(1).expand(-1, 12, -1)  # (batch, 12, features_dim)

        # Apply all 5 projections to the full (batch, 12, features_dim) tensor
        all_projected = [self.projections[name](expanded) for name in self.TYPE_NAMES]
        stacked = th.stack(all_projected, dim=0)  # (5, batch, 12, features_dim)

        # Gather correct projection per unit using type indices
        idx = type_indices.unsqueeze(0).unsqueeze(-1).expand(-1, -1, -1, features_dim)
        result = th.gather(stacked, 0, idx).squeeze(0)  # (batch, 12, features_dim)
        return result


class TypeProjectedMaskablePolicy(MaskableActorCriticPolicy):
    """MaskableActorCriticPolicy with per-unit-type feature projections.
    Policy path: type-projected features → shared MLP [256,128] → shared action_net(128→37)
    Value path: unprojected shared features → value MLP [256,128] → value_net(128→1)
    """

    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        # Extract features_dim from features_extractor_kwargs before super().__init__
        fe_kwargs = kwargs.get('features_extractor_kwargs', {})
        features_dim = fe_kwargs.get('features_dim', 384)

        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

        # Replace action_net: shared Linear(128→37) instead of independent Linear(128→444)
        latent_dim_pi = self.mlp_extractor.latent_dim_pi
        self.action_net = nn.Linear(latent_dim_pi, 37)

        # Add type projection module
        self.type_projection = TypeProjectionModule(features_dim=features_dim)

    def _get_action_logits(self, obs):
        """Core method: extract features → type project → policy_net → action_net → reshape.
        Returns (action_logits, features, batch_size) where action_logits is (batch, 444)."""
        features = self.extract_features(obs)  # (batch, 384)
        unit_obs = obs['units']  # (batch, 12, 17)
        batch_size = features.shape[0]

        projected = self.type_projection(features, unit_obs)  # (batch, 12, 384)
        projected_flat = projected.reshape(batch_size * 12, -1)  # (batch*12, 384)

        latent_pi = self.mlp_extractor.policy_net(projected_flat)  # (batch*12, 128)
        action_logits = self.action_net(latent_pi)  # (batch*12, 37)
        action_logits = action_logits.reshape(batch_size, -1)  # (batch, 444)

        return action_logits, features, batch_size

    def forward(self, obs, deterministic=False, action_masks=None):
        action_logits, features, _ = self._get_action_logits(obs)
        # Value path: UNPROJECTED shared features
        latent_vf = self.mlp_extractor.value_net(features)
        values = self.value_net(latent_vf)
        # Distribution
        if action_masks is None:
            action_masks = getattr(self, '_action_masks', None)
        distribution = self.action_dist.proba_distribution(action_logits)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return actions, values, log_prob

    def evaluate_actions(self, obs, actions, action_masks=None):
        action_logits, features, _ = self._get_action_logits(obs)
        distribution = self.action_dist.proba_distribution(action_logits)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        log_prob = distribution.log_prob(actions)
        # Value path: UNPROJECTED
        latent_vf = self.mlp_extractor.value_net(features)
        values = self.value_net(latent_vf)
        return values, log_prob, distribution.entropy()

    def _predict(self, observation, deterministic=False, action_masks=None):
        action_logits, _, _ = self._get_action_logits(observation)
        if action_masks is None:
            action_masks = getattr(self, '_action_masks', None)
        distribution = self.action_dist.proba_distribution(action_logits)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        return distribution.get_actions(deterministic=deterministic)

    def get_distribution(self, obs, action_masks=None):
        action_logits, _, _ = self._get_action_logits(obs)
        distribution = self.action_dist.proba_distribution(action_logits)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        return distribution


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


class RewardShapingWrapper(gym.Wrapper):
    """Add dense shaping from ``info["step_facts"]`` to the objective reward."""

    def __init__(self, env: gym.Env, config: Optional[RewardShaperConfig] = None):
        super().__init__(env)
        self.shaper_cfg = config or RewardShaperConfig()

    def step(self, action):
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

        if shaping:
            reward = float(reward) + float(shaping)
            info = dict(info)
            info["reward_shaping_total"] = float(shaping)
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
            TypeProjectedMaskablePolicy,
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

    @property
    def env(self):
        return self.train_env

    def train(self, total_timesteps: Optional[int] = None) -> float:
        ts = int(total_timesteps or self.train_cfg.total_timesteps)
        logger.info("Starting baseline MaskablePPO for %d timesteps", ts)
        t0 = time.time()

        combined_cb = CallbackList([self.metrics_cb, self._best_model_callback])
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
