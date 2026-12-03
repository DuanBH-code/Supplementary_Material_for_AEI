"""Fixed project test entrypoint (interface / compatibility oracle).

Run as ``python tests/test.py``. Exit code 0 iff all tests pass.

Purpose: catch broken public interfaces and contract violations introduced by
edits to ``scripts/rl.py`` BEFORE spending hours on full training. Tests are
deliberately fast (tiny training budget on CPU) and algorithm-family-agnostic:
they check interfaces and contracts, not learning performance.

This file may only be modified when a change to scripts/rl.py explicitly
requires an interface-compatibility update — never to weaken the oracle.
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

FAILURES: list[str] = []
PASSED: int = 0


def check(name: str, fn) -> None:
    global PASSED
    try:
        fn()
        PASSED += 1
        print(f"[PASS] {name}")
    except Exception:
        FAILURES.append(name)
        print(f"[FAIL] {name}")
        traceback.print_exc()


# ---------------------------------------------------------------------------
# 1. Import / public-interface contract
# ---------------------------------------------------------------------------

def test_imports():
    from scripts.rl import RLTrainer, TrainConfig, make_env  # noqa: F401
    from scripts.quake_rescue_env import EnvConfig, QuakeRescueEnv  # noqa: F401
    from scripts.heuristic import HeuristicPolicy, evaluate_policy  # noqa: F401


def test_train_config_constructible():
    from scripts.rl import TrainConfig

    cfg = TrainConfig()
    for field in ("total_timesteps", "seed", "n_envs"):
        assert hasattr(cfg, field), f"TrainConfig missing field: {field}"
    TrainConfig(seed=3, n_envs=1)


# ---------------------------------------------------------------------------
# 2. Environment contracts (read-only sanity; env itself is frozen)
# ---------------------------------------------------------------------------

def test_env_contracts():
    from scripts.quake_rescue_env import EnvConfig, QuakeRescueEnv

    env = QuakeRescueEnv(EnvConfig(seed=0))
    obs, info = env.reset(seed=0)
    n_units = len(env.units)
    nvec = np.asarray(env.action_space.nvec)
    assert nvec.shape[0] == n_units, "one sub-action per unit"
    for key in ("buildings", "units", "roads", "global", "resources", "time"):
        assert key in obs, f"observation missing key: {key}"
    mask = np.asarray(env.action_masks())
    assert mask.dtype == bool
    assert mask.size == int(nvec.sum()), "flat mask must cover all sub-actions"
    mask2d = mask.reshape(n_units, -1)
    assert mask2d[:, 0].all(), "no-op column must always be legal"
    obs2, reward, terminated, truncated, step_info = env.step(np.zeros(n_units, dtype=np.int64))
    assert isinstance(step_info, dict) and "step_facts" in step_info


# ---------------------------------------------------------------------------
# 3. make_env wrapper stack contract
# ---------------------------------------------------------------------------

def test_make_env_masks():
    from sb3_contrib.common.maskable.utils import get_action_masks

    from scripts.quake_rescue_env import EnvConfig
    from scripts.rl import make_env

    env = make_env(EnvConfig(seed=0))
    obs, _ = env.reset(seed=0)
    masks = get_action_masks(env)
    m = np.asarray(masks)
    assert m.dtype == bool and m.size > 0, "wrapped env must expose action masks"
    nvec = np.asarray(env.action_space.nvec)
    assert m.reshape(nvec.shape[0], -1).shape[1] == int(nvec[0])
    action = np.zeros(nvec.shape[0], dtype=np.int64)
    env.step(action)


def test_make_env_native_masks_with_reward_shaping():
    from sb3_contrib.common.maskable.utils import get_action_masks

    from scripts.quake_rescue_env import EnvConfig
    from scripts.rl import make_env

    env = make_env(
        EnvConfig(seed=0),
        action_filter_mode="none",
        use_reward_shaping=True,
        use_heuristic_obs=True,
    )
    obs, _ = env.reset(seed=0)
    masks = get_action_masks(env)
    m = np.asarray(masks)
    nvec = np.asarray(env.action_space.nvec)
    assert m.dtype == bool
    assert m.size == int(nvec.sum())
    assert m.reshape(nvec.shape[0], -1)[:, 0].all()
    action = np.zeros(nvec.shape[0], dtype=np.int64)
    env.step(action)


# ---------------------------------------------------------------------------
# 4. Heuristic expert compatibility (BC / agreement diagnostics depend on it)
# ---------------------------------------------------------------------------

def test_expert_actions_respect_masks():
    from sb3_contrib.common.maskable.utils import get_action_masks

    from scripts.heuristic import _expert_actions
    from scripts.quake_rescue_env import EnvConfig
    from scripts.rl import make_env

    env = make_env(EnvConfig(seed=0))
    obs, _ = env.reset(seed=0)
    nvec = np.asarray(env.action_space.nvec)
    n_units = nvec.shape[0]
    for _ in range(5):
        masks = get_action_masks(env)
        actions = np.asarray(_expert_actions(obs, action_masks=masks)).reshape(-1)
        assert actions.shape[0] == n_units
        mask2d = np.asarray(masks, dtype=bool).reshape(n_units, -1)
        for u in range(n_units):
            assert mask2d[u, int(actions[u])], f"expert action violates mask (unit {u})"
        obs, _r, term, trunc, _i = env.step(actions)
        if term or trunc:
            break


# ---------------------------------------------------------------------------
# 5. Micro train + evaluate smoke test (the critical pre-training gate)
# ---------------------------------------------------------------------------

def test_trainer_micro_train_and_evaluate():
    from scripts.quake_rescue_env import EnvConfig
    from scripts.rl import RLTrainer, TrainConfig

    with tempfile.TemporaryDirectory() as tmp:
        cfg = TrainConfig(seed=0, n_envs=1)
        # Shrink the training budget to a smoke test regardless of the
        # editor-set defaults. These fields exist in every PPO-family config;
        # if a future algorithm family renames them, update this block
        # together with the interface change (never remove the smoke test).
        cfg.total_timesteps = 64
        if hasattr(cfg, "n_steps"):
            cfg.n_steps = 32
        if hasattr(cfg, "batch_size"):
            cfg.batch_size = 16
        if hasattr(cfg, "n_epochs"):
            cfg.n_epochs = 1
        for field in ("bc_pretrain_steps", "bc_n_episodes", "bc_reg_weight"):
            if hasattr(cfg, field):
                setattr(cfg, field, 0)

        trainer = RLTrainer(EnvConfig(seed=0), cfg, output_dir=tmp)
        trainer.train(total_timesteps=cfg.total_timesteps)
        assert os.path.exists(os.path.join(tmp, "final_model.zip"))
        assert not os.path.exists(os.path.join(tmp, "best_model.zip"))

        results = trainer.evaluate(n_episodes=1, seed=1000, deterministic=True)
        assert "mean_rescue_ratio" in results, "evaluate must return mean_rescue_ratio"
        assert "episode_rescue_ratios" in results
        ratio = float(results["mean_rescue_ratio"])
        assert 0.0 <= ratio <= 1.0, f"rescue ratio out of range: {ratio}"
        assert len(results["episode_rescue_ratios"]) == 1


def main() -> int:
    print("=" * 60)
    print("Project interface test suite (tests/test.py)")
    print("=" * 60)
    check("imports", test_imports)
    check("train_config_constructible", test_train_config_constructible)
    check("env_contracts", test_env_contracts)
    check("make_env_masks", test_make_env_masks)
    check("make_env_native_masks_with_reward_shaping", test_make_env_native_masks_with_reward_shaping)
    check("expert_actions_respect_masks", test_expert_actions_respect_masks)
    check("trainer_micro_train_and_evaluate", test_trainer_micro_train_and_evaluate)

    print("-" * 60)
    print(f"{PASSED} tests passed, {len(FAILURES)} failed")
    if FAILURES:
        print("failed:", ", ".join(FAILURES))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
