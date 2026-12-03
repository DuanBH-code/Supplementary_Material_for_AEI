"""Audit saved episodes and regenerate paper statistics without running the simulator.

Run with a Python environment containing NumPy. Inputs are read only.
The original bootstrap draw order is reproduced separately from the additional
bootstrap for relative gains, which resamples its denominator as well.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
SOURCE = ROOT.parent / "generalization_fusion_multiseed_v1"
SINGLE = ROOT.parent / "generalization_fusion_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(deltas, count, rng, model_draws=None):
    # Match run_multiseed.py, including array dimensions and RNG draw order.
    m, n = deltas.shape
    if model_draws is None:
        model_draws = rng.integers(m, size=(count, m))
    episode_draws = rng.integers(n, size=(count, n))
    return deltas[model_draws[:, :, None], episode_draws[:, None, :]].mean(axis=(1, 2))


def main():
    cfg = read(SOURCE / "configs/fusion_config.json")
    protocol = read(SOURCE / "configs/protocol.json")
    reference = read(SOURCE / "aggregate/multiseed_statistics.json")
    cells, models = protocol["test_cells"], cfg["training_seeds"]
    count = cfg["evaluation"]["bootstrap_replicates"]
    rng = np.random.default_rng(cfg["evaluation"]["bootstrap_seed"])
    sources, episode_rows, training_rows, evaluations, arrays, cell_stats = [], [], [], [], {}, {}

    def track(path):
        sources.append({"path": str(path.relative_to(PROJECT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size})
        return read(path) if path.suffix == ".json" else None

    for path in [SOURCE / "configs/fusion_config.json", SOURCE / "configs/protocol.json", SOURCE / "aggregate/multiseed_statistics.json",
                 SOURCE / "run_multiseed.py", SOURCE / "fusion_policy.py", SOURCE / "fusion_dispatcher.py",
                 SOURCE / "genlab/environment.py", SOURCE / "genlab/evaluation.py", SOURCE / "genlab/vendor/heuristic.py"]:
        track(path)
    baseline_cfg = track(SOURCE / "baselines/baseline_config.json")
    assert baseline_cfg["test_seed_base"] == cfg["evaluation"]["test_seed_base"]
    assert baseline_cfg["H1"] == {"distance_delta": -1.0, "demand_delta": 1.0}
    for seed in models:
        base = SOURCE / "runs" / f"seed_{seed}"
        training = track(base / "training.json")
        evaluation = track(base / "evaluation.json")
        checkpoint = base / "models/fusion_ppo.pt"
        track(checkpoint)
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == training["model_sha256"]
        assert training["seed"] == seed and training["training_config"] == cfg["training"]
        assert training["cells"] == protocol["groups"]["G2"]["training_cells"]
        assert training["actual_steps"] == cfg["training"]["requested_steps"] == 100352
        assert evaluation["deployment"] == cfg["deployment"]
        assert evaluation["seed"] == seed and evaluation["test_seed_base"] == cfg["evaluation"]["test_seed_base"]
        assert evaluation["episodes_per_cell"] == cfg["evaluation"]["episodes_per_cell"]
        training_rows.append({"training_seed": seed, "actual_steps": training["actual_steps"], "wall_seconds": training["wall_seconds"], "model_sha256": training["model_sha256"]})
    assert len({r["model_sha256"] for r in training_rows}) == len(models)

    def load(path, cell, index, label, seed=None):
        data = track(path)
        rows = data["episodes"]
        expected = [cfg["evaluation"]["test_seed_base"] + index * 1000 + k for k in range(100)]
        assert data["complete"] is True and len(rows) == 100
        assert [r["scenario_seed"] for r in rows] == expected
        for r in rows:
            assert r["cell_id"] == cell["id"] and r["buildings"] == cell["buildings"]
            assert r["units"] == sum(cell["resources"])
            assert r["survivor_count"] == r["configured_survivors"] == cell["survivors"]
            assert 0 <= r["rescue_ratio"] <= 1 and np.isfinite(r["rescue_ratio"])
            assert abs(r["rescue_ratio"] - r["rescued_count"] / r["survivor_count"]) < 1e-12
            episode_rows.append({"cell": cell["id"], "policy": label, "training_seed": seed,
                "scenario_seed": r["scenario_seed"], "buildings": r["buildings"], "units": r["units"], "survivors": r["survivor_count"],
                "rescued_count": r["rescued_count"], "rescue_ratio": r["rescue_ratio"]})
        evaluations.append({"cell": cell["id"], "policy": label, "training_seed": seed, "episodes": len(rows), "complete": True})
        return np.array([r["rescue_ratio"] for r in rows]), np.array([r["rescued_count"] for r in rows]), rows

    for i, cell in enumerate(cells):
        cid = cell["id"]
        baselines = {label: load(SOURCE / "baselines" / label / f"{cid}.json", cell, i, label) for label in ["H0", "H1"]}
        fusion_data = [load(SOURCE / "runs" / f"seed_{s}" / "test/FUSION" / f"{cid}.json", cell, i, "FUSION", s) for s in models]
        fusion = np.stack([x[0] for x in fusion_data])
        arrays[cid] = {"FUSION": fusion, **{h: x[0] for h, x in baselines.items()}}
        result = {"FUSION_mean": float(fusion.mean()), "seed_means": fusion.mean(1).tolist(),
                  "sd_across_seeds": float(fusion.mean(1).std(ddof=1)), "baselines": {}, "paired": {}}
        for label in ["H0", "H1"]:
            base = baselines[label][0]
            delta = fusion - base[None, :]
            boots = bootstrap(delta, count, rng)
            result["baselines"][label] = float(base.mean())
            result["paired"][label] = {"mean_delta": float(delta.mean()), "ci95": np.quantile(boots, [.025, .975]).tolist(),
                "relative_gain_pct": float(100 * delta.mean() / base.mean()),
                "seed_mean_deltas": delta.mean(1).tolist(), "win": int((delta > 0).sum()), "tie": int((delta == 0).sum()), "loss": int((delta < 0).sum()),
                "extra_rescued_per_episode": float(cell["survivors"] * delta.mean())}
            ref = reference["cells"][cid]["paired"][label]
            assert np.allclose(result["paired"][label]["ci95"], ref["ci95"], rtol=0, atol=1e-12)
            assert abs(delta.mean() - ref["mean_delta"]) < 1e-12
        cell_stats[cid] = result

    groups = {"native_T0": ["T0"], "interpolation_T0_T4_T8": ["T0", "T1", "T2", "T3", "T4", "T8"],
              "extrapolation_T5_T7": ["T5", "T6", "T7"], "all_10_equal_cells": [c["id"] for c in cells]}
    aggregates = {}
    for name, selected in groups.items():
        means = {h: float(np.mean([arrays[c][h].mean() for c in selected])) for h in ["H0", "H1", "FUSION"]}
        result = {"cells": selected, "means": means, "paired": {}}
        for label in ["H0", "H1"]:
            draws = rng.integers(len(models), size=(count, len(models)))
            boots = np.stack([bootstrap(arrays[c]["FUSION"] - arrays[c][label][None, :], count, rng, draws) for c in selected]).mean(0)
            result["paired"][label] = {"mean_delta": means["FUSION"] - means[label], "ci95": np.quantile(boots, [.025, .975]).tolist(),
                                      "relative_gain_pct": float(100 * (means["FUSION"] / means[label] - 1))}
            assert np.allclose(result["paired"][label]["ci95"], reference["aggregates"][name]["paired"][label]["ci95"], rtol=0, atol=1e-12)
        assert np.allclose(list(means.values()), [reference["aggregates"][name]["means"][h] for h in means], rtol=0, atol=1e-12)
        aggregates[name] = result

    # An additional bootstrap jointly resamples FUSION and baseline means, so
    # relative-gain confidence limits include uncertainty in the denominator.
    relative_rng = np.random.default_rng(20261007)
    model_draws = relative_rng.integers(len(models), size=(count, len(models)))
    boot_fusion, boot_base = {}, {h: {} for h in ["H0", "H1"]}
    for cell in cells:
        cid = cell["id"]
        draws = relative_rng.integers(100, size=(count, 100))
        boot_fusion[cid] = arrays[cid]["FUSION"][model_draws[:, :, None], draws[:, None, :]].mean((1, 2))
        for h in ["H0", "H1"]:
            boot_base[h][cid] = arrays[cid][h][draws].mean(1)
            gains = 100 * (boot_fusion[cid] / boot_base[h][cid] - 1)
            cell_stats[cid]["paired"][h]["relative_ci95_pct"] = np.quantile(gains, [.025, .975]).tolist()
    for result in aggregates.values():
        selected = result["cells"]
        for h in ["H0", "H1"]:
            f = np.mean([boot_fusion[c] for c in selected], axis=0)
            b = np.mean([boot_base[h][c] for c in selected], axis=0)
            result["paired"][h]["relative_ci95_pct"] = np.quantile(100 * (f / b - 1), [.025, .975]).tolist()

    # This additional partition separates composition shift from seen sizes.
    subgroup_cells = {"Seen size and composition": ["T0", "T1", "T2", "T3", "T4"],
                      "Size extrapolation": ["T5", "T6", "T7"], "Composition shift": ["T8"], "Size and load shift": ["T9_load"]}
    subgroup_results = {}
    for name, selected in subgroup_cells.items():
        means = {h: float(np.mean([arrays[c][h].mean() for c in selected])) for h in ["FUSION", "H0", "H1"]}
        paired = {}
        for h in ["H0", "H1"]:
            f = np.mean([boot_fusion[c] for c in selected], axis=0)
            b = np.mean([boot_base[h][c] for c in selected], axis=0)
            paired[h] = {"delta_pp": float(100 * (means["FUSION"] - means[h])), "ci95_pp": np.quantile(100*(f-b), [.025, .975]).tolist(),
                         "relative_gain_pct": float(100*(means["FUSION"]/means[h]-1)), "relative_ci95_pct": np.quantile(100*(f/b-1), [.025, .975]).tolist()}
        subgroup_results[name] = {"cells": selected, "means": means, "paired": paired}

    all_result = aggregates["all_10_equal_cells"]
    seed_table = []
    for j, seed in enumerate(models):
        f = np.mean([arrays[c["id"]]["FUSION"][j].mean() for c in cells])
        seed_table.append({"training_seed": seed, "fusion_pct": 100 * f,
                           "delta_h1_pp": 100*(f-all_result["means"]["H1"]), "delta_h0_pp": 100*(f-all_result["means"]["H0"]),
                           "positive_h1_cells": sum(cell_stats[c["id"]]["paired"]["H1"]["seed_mean_deltas"][j] > 0 for c in cells)})
    totals = {h: {key: sum(cell_stats[c["id"]]["paired"][h][key] for c in cells) for key in ["win", "tie", "loss"]} for h in ["H0", "H1"]}
    extra = {h: sum(cell_stats[c["id"]]["paired"][h]["extra_rescued_per_episode"]*100 for c in cells) for h in ["H0", "H1"]}
    positive_cells = {h: sum(cell_stats[c["id"]]["paired"][h]["mean_delta"] > 0 for c in cells) for h in ["H0", "H1"]}
    positive_model_cells = {h: sum(sum(d > 0 for d in cell_stats[c["id"]]["paired"][h]["seed_mean_deltas"]) for c in cells) for h in ["H0", "H1"]}
    result = {"policy_id": "joint_neural_d-2_r4", "plot_label": "FUSION", "training_seeds": models,
        "training_config": cfg["training"], "deployment_config": cfg["deployment"], "test_cells": cells,
        "cells": cell_stats, "aggregates": aggregates, "subgroups": subgroup_results, "seed_summary": seed_table,
        "totals": {"unique_scenarios": 1000, "episodes_per_model": 1000, "fusion_episodes": 5000, "baseline_episodes": 2000,
                   "policy_cell_evaluations": len(evaluations), "total_executed_episodes": len(episode_rows),
                   "three_policy_episodes_per_model_comparison": 3000, "extra_rescued_per_1000_scenarios_mean_over_models": extra,
                   "positive_cells": positive_cells, "positive_model_cells": positive_model_cells, "win_tie_loss_model_scenario_comparisons": totals,
                   "training_steps_total": sum(r["actual_steps"] for r in training_rows),
                   "sd_seed_aggregate_pct": float(np.std([r["fusion_pct"] for r in seed_table], ddof=1))},
        "bootstrap": {"original_replay": {"seed": cfg["evaluation"]["bootstrap_seed"], "replicates": count, "matches_saved_intervals": True},
                      "additional_relative_and_subgroup": {"seed": 20261007, "replicates": count, "resamples_denominator": True},
                      "design": "crossed paired; same model draws across fixed cells; same scenario draws for all models and baselines within cell; equal cell weights",
                      "intervals": "percentile 95%; pointwise and unadjusted; cells are fixed, not resampled"}}
    assert len(evaluations) == 70 and len(episode_rows) == 7000
    write(ROOT / "data/statistics.json", result)
    write(ROOT / "data/source_manifest.json", {"inputs": sources, "runtime": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform()},
        "scope": "Existing saved results only; no training, simulation, or selection rerun.", "original_single_model_results": "Not pooled as an additional sixth model."})
    csv_write(ROOT / "data/episodes.csv", episode_rows)
    csv_write(ROOT / "data/evaluation_completeness.csv", evaluations)
    csv_write(ROOT / "data/training_summary.csv", training_rows)
    csv_write(ROOT / "data/seed_summary.csv", seed_table)
    table = []
    for cell in cells:
        cid, r = cell["id"], cell_stats[cell["id"]]
        row = {"cell": cid, "buildings": cell["buildings"], "units": sum(cell["resources"]), "survivors": cell["survivors"],
               "resource_composition": "/".join(map(str, cell["resources"])), "fusion_pct": 100*r["FUSION_mean"], "fusion_sd_across_seeds_pct": 100*r["sd_across_seeds"]}
        for h in ["H0", "H1"]:
            p = r["paired"][h]
            row.update({f"{h.lower()}_pct": 100*r["baselines"][h], f"gain_{h.lower()}_pp": 100*p["mean_delta"],
                        f"gain_{h.lower()}_ci_low_pp": 100*p["ci95"][0], f"gain_{h.lower()}_ci_high_pp": 100*p["ci95"][1],
                        f"relative_gain_{h.lower()}_pct": p["relative_gain_pct"],
                        f"relative_gain_{h.lower()}_ci_low_pct": p["relative_ci95_pct"][0], f"relative_gain_{h.lower()}_ci_high_pct": p["relative_ci95_pct"][1],
                        f"win_{h.lower()}": p["win"], f"tie_{h.lower()}": p["tie"], f"loss_{h.lower()}": p["loss"]})
        table.append(row)
    csv_write(ROOT / "data/per_condition.csv", table)
    write(ROOT / "reports/data_validation.json", {"passed": True, "complete_evaluations": 70, "complete_episodes": 7000,
        "paired_by_scenario_seed": True, "identical_cells_and_deployment": True, "five_distinct_checkpoint_hashes": True,
        "checkpoint_hashes_match_training_records": True, "ratios_match_rescued_counts": True,
        "recomputed_all_saved_absolute_confidence_intervals": True, "numeric_tolerance": 1e-12,
        "model_loading_and_simulator_reexecution": False})
    print(json.dumps({"all_10_equal_cells": all_result, "totals": result["totals"], "seed_summary": seed_table}, indent=2))


if __name__ == "__main__":
    main()
