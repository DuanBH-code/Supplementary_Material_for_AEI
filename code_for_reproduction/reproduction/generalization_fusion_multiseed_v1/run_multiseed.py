"""Portable five-training-seed experiment runner.

Run from this directory with Python 3.12.  All paths are relative to this
file, so the complete directory can be copied to another macOS or Windows
computer without changing source paths.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runtime_cache" / "matplotlib"))

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion_dispatcher import FusedDispatcher
from fusion_policy import FusionPolicy, FusionRelationalNetwork, dynamic_pack, load_network, save_network
from genlab.common import protocol
from genlab.environment import ScenarioEnv, make_raw
from genlab.evaluation import evaluate, heuristic


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def config():
    return read_json(ROOT / "configs" / "fusion_config.json")


def cells():
    return protocol()["groups"]["G2"]["training_cells"]


def seed_dir(seed):
    return ROOT / "runs" / f"seed_{int(seed)}"


def train(seed):
    cfg = config(); tcfg = cfg["training"]
    out = seed_dir(seed); (out / "models").mkdir(parents=True, exist_ok=True)
    model_path = out / "models" / "fusion_ppo.pt"
    record_path = out / "training.json"
    if record_path.exists():
        record = read_json(record_path)
        if (record["training_config"] != tcfg or record["seed"] != int(seed)
                or not model_path.exists()
                or hashlib.sha256(model_path.read_bytes()).hexdigest() != record["model_sha256"]):
            raise ValueError(f"Existing training differs or is incomplete: {out.name}")
        print(json.dumps({"phase": "train", "seed": int(seed), "status": "already_complete"}), flush=True)
        return
    local_cells = cells()
    vec = DummyVecEnv([
        lambda env_seed=int(seed) + i: ScenarioEnv(local_cells, seed=env_seed,
            building_cap=tcfg["building_padding"], unit_cap=tcfg["unit_padding"])
        for i in range(tcfg["n_envs"])
    ])
    lr_start, lr_end = tcfg["learning_rate_start"], tcfg["learning_rate_end"]
    lr_schedule = lambda progress: lr_end + (lr_start - lr_end) * progress
    model = MaskablePPO(
        FusionPolicy, vec, learning_rate=lr_schedule,
        n_steps=tcfg["n_steps"], batch_size=tcfg["batch_size"], n_epochs=tcfg["n_epochs"],
        gamma=tcfg["gamma"], gae_lambda=tcfg["gae_lambda"], ent_coef=tcfg["ent_coef"],
        clip_range=tcfg["clip_range"], policy_kwargs={"hidden": tcfg["hidden"],
        "prior_gain": tcfg["prior_gain"], "attention_gain": tcfg["attention_gain"],
        "bilinear_gain": tcfg["bilinear_gain"]}, seed=int(seed), device=tcfg["device"], verbose=1,
    )
    started = time.time()
    with (out / "training_stdout.log").open("w", encoding="utf-8") as log:
        with redirect_stdout(log):
            model.learn(total_timesteps=tcfg["requested_steps"])
    save_network(model.policy.network, out / "models" / "fusion_ppo.pt", model.num_timesteps,
                 {"hidden": tcfg["hidden"], "prior_gain": tcfg["prior_gain"],
                  "attention_gain": tcfg["attention_gain"], "bilinear_gain": tcfg["bilinear_gain"]})
    model.save(out / "models" / "fusion_ppo")
    write_json(out / "training.json", {
        "seed": int(seed), "requested_steps": tcfg["requested_steps"],
        "actual_steps": int(model.num_timesteps), "wall_seconds": time.time() - started,
        "cells": local_cells, "training_config": tcfg,
        "model_sha256": hashlib.sha256((out / "models" / "fusion_ppo.pt").read_bytes()).hexdigest(),
    })
    vec.close()
    print(json.dumps({"phase": "train", "seed": int(seed), "steps": int(model.num_timesteps)}, ensure_ascii=False), flush=True)


def test_seeds():
    ecfg = config()["evaluation"]; p = protocol()
    base = ecfg["test_seed_base"]; episodes = ecfg["episodes_per_cell"]
    return {cell["id"]: [base + i * 1000 + k for k in range(episodes)]
            for i, cell in enumerate(p["test_cells"]) }


def eval_policy(label, predict, output_root, seed_map):
    for cell in protocol()["test_cells"]:
        out = output_root / label / f"{cell['id']}.json"
        rows = evaluate(predict, cell, seed_map[cell["id"]], journal=out)
        print(json.dumps({"label": label, "cell": cell["id"], "episodes": len(rows),
                          "mean_rescue_ratio": float(np.mean([x["rescue_ratio"] for x in rows]))}, ensure_ascii=False), flush=True)


def evaluate_seed(seed):
    cfg = config(); out = seed_dir(seed); model_path = out / "models" / "fusion_ppo.pt"
    if not model_path.is_file(): raise FileNotFoundError(f"Missing local model: {model_path}")
    network = load_network(model_path)
    dispatcher = FusedDispatcher(cfg["deployment"], network)
    eval_policy("FUSION", dispatcher, out / "test", test_seeds())
    write_json(out / "evaluation.json", {"seed": int(seed), "policy": "FUSION",
              "deployment": cfg["deployment"], "test_seed_base": cfg["evaluation"]["test_seed_base"],
              "episodes_per_cell": cfg["evaluation"]["episodes_per_cell"]})


def evaluate_baselines():
    root = ROOT / "baselines"; seeds = test_seeds()
    eval_policy("H0", lambda raw, mask: heuristic(raw, mask), root, seeds)
    eval_policy("H1", lambda raw, mask: heuristic(raw, mask, {"distance_delta": -1.0, "demand_delta": 1.0}), root, seeds)
    write_json(root / "baseline_config.json", {"H0": "vendor expert actions", "H1": {"distance_delta": -1.0, "demand_delta": 1.0}, "test_seed_base": config()["evaluation"]["test_seed_base"], "episodes_per_cell": config()["evaluation"]["episodes_per_cell"]})


def hierarchical_bootstrap(seed_episode_deltas, replicate_count, rng, selected_seeds=None):
    """Resample models and paired scenarios; preserve their crossed design."""
    deltas = np.asarray(seed_episode_deltas, dtype=float)
    n_seeds, n_episodes = deltas.shape
    if selected_seeds is None:
        selected_seeds = rng.integers(n_seeds, size=(replicate_count, n_seeds))
    selected_episodes = rng.integers(n_episodes, size=(replicate_count, n_episodes))
    sampled = deltas[selected_seeds[:, :, None], selected_episodes[:, None, :]]
    return sampled.mean(axis=(1, 2))


def complete_ratios(path, expected_seeds):
    data = read_json(path)
    rows = data["episodes"]
    if not data.get("complete") or [r["scenario_seed"] for r in rows] != expected_seeds:
        raise ValueError(f"Incomplete or different scenario seeds: {path.relative_to(ROOT)}")
    ratios = np.asarray([r["rescue_ratio"] for r in rows], dtype=float)
    if not np.isfinite(ratios).all():
        raise ValueError(f"Nonfinite rescue ratio: {path.relative_to(ROOT)}")
    return ratios


def aggregate():
    cfg = config(); p = protocol(); seeds = cfg["training_seeds"]; baseline_root = ROOT / "baselines"
    labels = ["H0", "H1"]; cell_stats = {}; delta_arrays = {}
    rng = np.random.default_rng(cfg["evaluation"]["bootstrap_seed"])
    seed_map = test_seeds()
    for cell in p["test_cells"]:
        cid = cell["id"]
        base_ratios = {label: complete_ratios(baseline_root / label / f"{cid}.json", seed_map[cid]) for label in labels}
        seed_means = {seed: complete_ratios(seed_dir(seed) / "test" / "FUSION" / f"{cid}.json", seed_map[cid]) for seed in seeds}
        fusion = np.stack([seed_means[seed] for seed in seeds])
        metrics = {"FUSION": {"seed_means": [float(x.mean()) for x in fusion], "mean": float(fusion.mean()), "sd_across_seeds": float(fusion.mean(1).std(ddof=1))}}
        paired = {}
        for label in labels:
            deltas = fusion - base_ratios[label][None, :]
            means = deltas.mean(axis=1)
            boots = hierarchical_bootstrap(deltas, cfg["evaluation"]["bootstrap_replicates"], rng)
            paired[label] = {"mean_delta": float(deltas.mean()), "ci95": np.quantile(boots, [.025, .975]).tolist(),
                             "seed_mean_deltas": [float(x) for x in means], "win": int((deltas > 0).sum()),
                             "tie": int((deltas == 0).sum()), "loss": int((deltas < 0).sum())}
        cell_stats[cid] = {"episodes_per_seed": len(base_ratios["H1"]), "metrics": metrics,
                           "baselines": {label: float(base_ratios[label].mean()) for label in labels}, "paired": paired}
        delta_arrays[cid] = {label: fusion - base_ratios[label][None, :] for label in labels}
    groups = {"native_T0": ["T0"], "interpolation_T0_T4_T8": ["T0", "T1", "T2", "T3", "T4", "T8"],
              "extrapolation_T5_T7": ["T5", "T6", "T7"], "all_10_equal_cells": [c["id"] for c in p["test_cells"]]}
    aggregates = {}
    for group, selected in groups.items():
        result = {"cells": selected, "means": {}, "paired": {}}
        result["means"]["H0"] = float(np.mean([cell_stats[c]["baselines"]["H0"] for c in selected]))
        result["means"]["H1"] = float(np.mean([cell_stats[c]["baselines"]["H1"] for c in selected]))
        result["means"]["FUSION"] = float(np.mean([cell_stats[c]["metrics"]["FUSION"]["mean"] for c in selected]))
        for label in ["H0", "H1"]:
            cell_means = [cell_stats[c]["paired"][label]["mean_delta"] for c in selected]
            selected_seeds = rng.integers(len(seeds), size=(cfg["evaluation"]["bootstrap_replicates"], len(seeds)))
            boots = np.stack([hierarchical_bootstrap(delta_arrays[c][label], cfg["evaluation"]["bootstrap_replicates"], rng, selected_seeds) for c in selected])
            aggregate_boot = boots.mean(axis=0)
            result["paired"][label] = {"mean_delta": float(np.mean(cell_means)), "ci95": np.quantile(aggregate_boot, [.025, .975]).tolist()}
        aggregates[group] = result
    output = {"method": "crossed paired bootstrap: same resampled training seeds across cells; resampled scenarios shared by all selected models within each cell; equal weight per test cell", "training_seeds": seeds, "episodes_per_cell_per_seed": cfg["evaluation"]["episodes_per_cell"], "bootstrap_replicates": cfg["evaluation"]["bootstrap_replicates"], "seed": cfg["evaluation"]["bootstrap_seed"], "cells": cell_stats, "aggregates": aggregates}
    write_json(ROOT / "aggregate" / "multiseed_statistics.json", output)
    try:
        import matplotlib.pyplot as plt
        all_cells = [c["id"] for c in p["test_cells"]]
        x = np.arange(len(all_cells)); width = 0.25
        values = {
            "H0": [cell_stats[c]["baselines"]["H0"] * 100 for c in all_cells],
            "H1": [cell_stats[c]["baselines"]["H1"] * 100 for c in all_cells],
            "FUSION": [cell_stats[c]["metrics"]["FUSION"]["mean"] * 100 for c in all_cells],
        }
        fig, ax = plt.subplots(figsize=(10, 4.8))
        for i, label in enumerate(("H0", "H1", "FUSION")):
            ax.bar(x + (i - 1) * width, values[label], width, label=label)
        ax.set_ylabel("Mean rescue ratio (%)")
        ax.set_xlabel("Test cell")
        ax.set_xticks(x, all_cells)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(ncol=3, frameon=False)
        fig.tight_layout()
        fig.savefig(ROOT / "aggregate" / "performance_multiseed.png", dpi=160)
        plt.close(fig)
    except Exception as exc:
        write_json(ROOT / "aggregate" / "plot_error.json", {"error": repr(exc)})
    print(json.dumps(aggregates, ensure_ascii=False), flush=True)


def contracts():
    cfg = config()
    required = [ROOT / "configs" / "protocol.json", ROOT / "data" / "hit_first_campus_2km_osm_scenario.json",
                ROOT / "genlab" / "environment.py", ROOT / "genlab" / "vendor" / "environment.py"]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    cell = cells()[0]
    env = make_raw(cell, 7654321)
    raw, _ = env.reset(seed=7654321)
    network = FusionRelationalNetwork(hidden=cfg["training"]["hidden"], prior_gain=cfg["training"]["prior_gain"],
                                      attention_gain=cfg["training"]["attention_gain"], bilinear_gain=cfg["training"]["bilinear_gain"])
    with torch.no_grad():
        logits, value = network({k: torch.as_tensor(v).unsqueeze(0) for k, v in dynamic_pack(raw).items()})
    env.close()
    result = {"passed": not missing and bool(torch.isfinite(logits).all()) and bool(torch.isfinite(value).all()),
              "training_seeds": cfg["training_seeds"], "local_root": str(ROOT.name),
              "external_paths_in_runner": False, "missing": missing,
              "dynamic_shape_B_U_actions": list(logits.shape[1:]),
              "required_local_files": [str(path.relative_to(ROOT)) for path in required]}
    write_json(ROOT / "checks" / "package_contract.json", result); print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["train", "evaluate", "baselines", "aggregate", "contracts"])
    parser.add_argument("--seed", type=int, choices=config()["training_seeds"])
    parser.add_argument("--all", action="store_true", help="apply phase to all five configured seeds")
    args = parser.parse_args()
    runtime = {"python": sys.version, "platform": platform.platform(), "command": sys.argv[1:],
               "packages": {name: importlib.metadata.version(name) for name in
                            ["torch", "numpy", "scipy", "gymnasium", "stable-baselines3", "sb3-contrib", "matplotlib"]}}
    runtime_name = f"{args.phase}_seed_{args.seed}" if args.seed is not None else args.phase
    write_json(ROOT / "checks" / f"runtime_{runtime_name}.json", runtime)
    if args.phase == "train":
        targets = config()["training_seeds"] if args.all else [args.seed]
        if None in targets: parser.error("train requires --seed or --all")
        for seed in targets: train(seed)
    elif args.phase == "evaluate":
        targets = config()["training_seeds"] if args.all else [args.seed]
        if None in targets: parser.error("evaluate requires --seed or --all")
        for seed in targets: evaluate_seed(seed)
    elif args.phase == "baselines": evaluate_baselines()
    elif args.phase == "aggregate": aggregate()
    else: contracts()


if __name__ == "__main__": main()
