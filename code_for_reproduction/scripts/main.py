"""Unified entry point for running heuristic evaluation + RL training & evaluation.

Usage::

    python scripts/main.py <run_name>

All artefacts are saved under ``run/<run_name>/``.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

# Ensure the project root is importable regardless of working directory.
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.quake_rescue_env import EnvConfig, QuakeRescueEnv
from scripts.heuristic import HeuristicPolicy, evaluate_policy
from scripts.rl import RLTrainer, TrainConfig


def _setup_logging(log_path: str) -> logging.Logger:
    """Configure root logger to write to both console and a file."""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


def main(run_name: str):
    # ---- output directory --------------------------------------------------
    output_dir = os.path.join(PROJECT_ROOT, "run", run_name)
    os.makedirs(output_dir, exist_ok=True)

    logger = _setup_logging(os.path.join(output_dir, "run.log"))
    logger.info("=== Run '%s' started ===", run_name)

    # ---- shared configs ----------------------------------------------------
    seed = 42
    env_cfg = EnvConfig(seed=seed, fast_observations=True)
    train_cfg = TrainConfig(seed=seed)
    n_eval_episodes = 20

    # Save configs
    config_dump = {
        "run_name": run_name,
        "env_config": asdict(env_cfg),
        "train_config": asdict(train_cfg),
        "n_eval_episodes": n_eval_episodes,
    }
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config_dump, f, indent=2, default=str)
    logger.info("Configs saved to config.json")

    # ================================================================
    # Phase 1: Heuristic evaluation
    # ================================================================
    logger.info("--- Phase 1: Heuristic Evaluation ---")
    h_env = QuakeRescueEnv(env_cfg)
    h_policy = HeuristicPolicy()

    h_results = evaluate_policy(h_env, h_policy, n_episodes=n_eval_episodes, seed=seed)
    with open(os.path.join(output_dir, "heuristic_results.json"), "w") as f:
        json.dump(h_results, f, indent=2)

    logger.info(
        "Heuristic  — mean_reward=%.2f  mean_rescued=%.1f  mean_rescue_ratio=%.3f",
        h_results["mean_reward"],
        h_results["mean_rescued"],
        h_results["mean_rescue_ratio"],
    )

    # ================================================================
    # Phase 2: RL training
    # ================================================================
    logger.info("--- Phase 2: RL Training (MaskablePPO) ---")
    trainer = RLTrainer(
        env_cfg=env_cfg,
        train_cfg=train_cfg,
        output_dir=output_dir,
    )
    train_time = trainer.train()
    logger.info("Training wall time: %.1f s", train_time)

    # ================================================================
    # Phase 3: RL evaluation
    # ================================================================
    logger.info("--- Phase 3: RL Evaluation ---")
    rl_results = trainer.evaluate(n_episodes=n_eval_episodes, seed=seed)
    trainer.save_results(rl_results, train_time)

    logger.info(
        "RL (PPO)   — mean_reward=%.2f  mean_rescued=%.1f  mean_rescue_ratio=%.3f",
        rl_results["mean_reward"],
        rl_results["mean_rescued"],
        rl_results["mean_rescue_ratio"],
    )

    # ================================================================
    # Phase 4: Comparison
    # ================================================================
    logger.info("--- Phase 4: Performance Comparison ---")
    comparison = {
        "heuristic": {
            "mean_reward": h_results["mean_reward"],
            "std_reward": h_results["std_reward"],
            "mean_rescued": h_results["mean_rescued"],
            "mean_dead": h_results["mean_dead"],
            "mean_rescue_ratio": h_results["mean_rescue_ratio"],
            "mean_length": h_results["mean_length"],
        },
        "rl_ppo": {
            "mean_reward": rl_results["mean_reward"],
            "std_reward": rl_results["std_reward"],
            "mean_rescued": rl_results["mean_rescued"],
            "mean_dead": rl_results["mean_dead"],
            "mean_rescue_ratio": rl_results["mean_rescue_ratio"],
            "mean_length": rl_results["mean_length"],
        },
        "rl_improvement": {
            "reward_delta": round(rl_results["mean_reward"] - h_results["mean_reward"], 4),
            "rescued_delta": round(rl_results["mean_rescued"] - h_results["mean_rescued"], 2),
            "rescue_ratio_delta": round(
                rl_results["mean_rescue_ratio"] - h_results["mean_rescue_ratio"], 4
            ),
        },
    }
    with open(os.path.join(output_dir, "comparison.json"), "w") as f:
        json.dump(comparison, f, indent=2)

    logger.info("Comparison saved.  RL reward delta = %+.2f", comparison["rl_improvement"]["reward_delta"])

    # ================================================================
    # Output summary — verify all expected files
    # ================================================================
    expected_files = [
        "config.json",
        "run.log",
        "heuristic_results.json",
        "training_log.csv",
        "training_meta.json",
        "final_model.zip",
        "rl_eval_results.json",
        "comparison.json",
    ]
    logger.info("--- Output file summary ---")
    all_present = True
    for fname in expected_files:
        fpath = os.path.join(output_dir, fname)
        exists = os.path.exists(fpath)
        if not exists:
            all_present = False
        logger.info("  [%s] %s", "OK" if exists else "MISSING", fname)

    if all_present:
        logger.info("All %d expected output files present.", len(expected_files))
    else:
        logger.warning("Some output files are missing — check the log above.")

    logger.info("=== Run '%s' finished ===", run_name)
    logger.info("All outputs saved to %s", output_dir)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/main.py <run_name>")
        sys.exit(1)
    main(sys.argv[1])
