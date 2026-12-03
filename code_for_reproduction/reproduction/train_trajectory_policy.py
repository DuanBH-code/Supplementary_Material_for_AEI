"""Train one hash-verified historical policy into a new output directory."""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--seed", type=int, choices=range(5), default=0)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="64-step interface check; not a paper-budget run")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive.")
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new output directory; existing results are never overwritten.")
    index = json.loads((ROOT / "reproduction/trajectory/policy_index.json").read_text())
    if args.trial not in index:
        parser.error("Select a validated trial from policy_index.json.")
    entry = index[args.trial]
    source = ROOT / "reproduction/trajectory" / entry["path"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
        raise RuntimeError("Archived policy does not match its evaluated historical identity.")
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import torch
    torch.set_num_threads(1)
    module = importlib.import_module("reproduction.trajectory.policies." + args.trial)
    from scripts.quake_rescue_env import EnvConfig
    cfg = module.TrainConfig(seed=args.seed)
    if hasattr(cfg, "device"):
        cfg.device = "cpu"
    if args.smoke:
        for field, value in {"total_timesteps": 64, "n_steps": 32, "batch_size": 16,
                             "n_epochs": 1, "n_envs": 1, "bc_pretrain_steps": 0,
                             "bc_n_episodes": 0, "bc_reg_weight": 0}.items():
            if hasattr(cfg, field):
                setattr(cfg, field, value)
    output.mkdir(parents=True)
    trainer = module.RLTrainer(EnvConfig(seed=args.seed), cfg, output_dir=str(output))
    try:
        elapsed = trainer.train(total_timesteps=cfg.total_timesteps)
        result = trainer.evaluate(n_episodes=args.episodes, seed=args.seed * 1000, deterministic=True)
        trainer.save_results(result, elapsed)
        record = {"trial_id": args.trial, "training_seed": args.seed, "policy_sha256": entry["sha256"],
                  "historical_commit": entry["commit"], "mode": "64-step smoke" if args.smoke else "new full-budget training",
                  "requested_timesteps": cfg.total_timesteps, "evaluation_seed_base": args.seed * 1000,
                  "evaluation_episodes": args.episodes, "torch": torch.__version__, "mean_rescue_ratio": float(result["mean_rescue_ratio"])}
        (output / "reproduction_run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        print(json.dumps(record, indent=2), flush=True)
    finally:
        training = trainer.model.get_env()
        if training is not None:
            training.close()
        trainer.eval_env.close()


if __name__ == "__main__":
    main()
