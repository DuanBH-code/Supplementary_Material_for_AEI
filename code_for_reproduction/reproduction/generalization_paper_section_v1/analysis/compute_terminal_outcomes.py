"""Recompute three-category terminal survivor outcomes across ten operating conditions (Manuscript Table 8).

Reads archived evaluation logs for the five variable-entity hybrid models
(seeds 20261002-20261006) and the calibrated domain-informed expert heuristic (H1)
under ``reproduction/generalization_fusion_multiseed_v1/`` and writes:
  - ``reproduction/generalization_paper_section_v1/data/terminal_outcomes_table8.json``
  - ``reproduction/generalization_paper_section_v1/data/terminal_outcomes_table8.csv``
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEN_RAW = ROOT / "generalization_fusion_multiseed_v1"
OUT_DIR = ROOT / "generalization_paper_section_v1" / "data"

SEEDS = [20261002, 20261003, 20261004, 20261005, 20261006]
CELLS = ["T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9_load"]


def _load_json_with_sha(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def main() -> None:
    cond_rows = []
    fingerprints = []

    for cell in CELLS:
        label = cell.replace("_load", "")
        h1_path = GEN_RAW / "baselines" / "H1" / f"{cell}.json"
        h1_obj, h1_sha = _load_json_with_sha(h1_path)
        fingerprints.append({
            "path": h1_path.relative_to(ROOT.parent).as_posix(),
            "sha256": h1_sha,
        })
        h1_eps = h1_obj["episodes"]
        h1_r = math.fsum(e["rescue_ratio"] for e in h1_eps) / len(h1_eps)
        h1_d = math.fsum(e["death_ratio"] for e in h1_eps) / len(h1_eps)
        h1_a = math.fsum(e["alive_ratio"] for e in h1_eps) / len(h1_eps)
        h1_u = h1_a - h1_r

        hyb_r_vals, hyb_d_vals, hyb_a_vals = [], [], []
        for seed in SEEDS:
            f_path = GEN_RAW / "runs" / f"seed_{seed}" / "test" / "FUSION" / f"{cell}.json"
            f_obj, f_sha = _load_json_with_sha(f_path)
            fingerprints.append({
                "path": f_path.relative_to(ROOT.parent).as_posix(),
                "sha256": f_sha,
            })
            for ep in f_obj["episodes"]:
                hyb_r_vals.append(ep["rescue_ratio"])
                hyb_d_vals.append(ep["death_ratio"])
                hyb_a_vals.append(ep["alive_ratio"])

        hyb_r = math.fsum(hyb_r_vals) / len(hyb_r_vals)
        hyb_d = math.fsum(hyb_d_vals) / len(hyb_d_vals)
        hyb_a = math.fsum(hyb_a_vals) / len(hyb_a_vals)
        hyb_u = hyb_a - hyb_r

        cond_rows.append({
            "cell_in_raw_logs": cell,
            "manuscript_condition": label,
            "unique_scenarios": len(h1_eps),
            "hybrid_model_scenario_records": len(hyb_r_vals),
            "heuristic_scenario_records": len(h1_eps),
            "hybrid": {
                "rescue_ratio": hyb_r,
                "death_ratio": hyb_d,
                "alive_ratio": hyb_a,
                "alive_unrescued_ratio": hyb_u,
            },
            "calibrated_heuristic_H1": {
                "rescue_ratio": h1_r,
                "death_ratio": h1_d,
                "alive_ratio": h1_a,
                "alive_unrescued_ratio": h1_u,
            },
            "hybrid_minus_H1_pp": {
                "rescue_ratio": (hyb_r - h1_r) * 100.0,
                "death_ratio": (hyb_d - h1_d) * 100.0,
                "alive_unrescued_ratio": (hyb_u - h1_u) * 100.0,
            },
        })

    def mean(values: list[float]) -> float:
        return math.fsum(values) / len(values)

    keys = ["rescue_ratio", "death_ratio", "alive_ratio", "alive_unrescued_ratio"]
    overall = {
        "hybrid": {k: mean([c["hybrid"][k] for c in cond_rows]) for k in keys},
        "calibrated_heuristic_H1": {k: mean([c["calibrated_heuristic_H1"][k] for c in cond_rows]) for k in keys},
    }
    overall["hybrid_minus_H1_pp"] = {
        k: (overall["hybrid"][k] - overall["calibrated_heuristic_H1"][k]) * 100.0
        for k in ["rescue_ratio", "death_ratio", "alive_unrescued_ratio"]
    }

    summary = {
        "description": (
            "Post-hoc descriptive three-category terminal survivor outcomes across ten operating conditions "
            "(Manuscript Table 8), recomputed directly from archived episode evaluation logs."
        ),
        "models": len(SEEDS),
        "model_seeds": SEEDS,
        "unique_scenarios": sum(c["unique_scenarios"] for c in cond_rows),
        "hybrid_model_scenario_records": sum(c["hybrid_model_scenario_records"] for c in cond_rows),
        "heuristic_scenario_records": sum(c["heuristic_scenario_records"] for c in cond_rows),
        "overall_equal_condition_weight": overall,
        "conditions": cond_rows,
        "source_log_sha256": fingerprints,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "terminal_outcomes_table8.json"
    csv_path = OUT_DIR / "terminal_outcomes_table8.csv"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    def fmt_pct(ratio_val: float) -> str:
        from decimal import Decimal, ROUND_HALF_EVEN
        return str(Decimal(f"{ratio_val * 100.0:.10f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_EVEN))

    def fmt_pp(pp_val: float) -> str:
        from decimal import Decimal, ROUND_HALF_EVEN
        q = Decimal(f"{pp_val:.10f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_EVEN)
        return f"+{q}" if q >= 0 else str(q)

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "condition", "hybrid_rescued_pct", "H1_rescued_pct", "delta_rescued_pp",
            "hybrid_deceased_pct", "H1_deceased_pct", "delta_deceased_pp",
            "hybrid_alive_unrescued_pct", "H1_alive_unrescued_pct", "delta_alive_unrescued_pp",
        ])
        for c in cond_rows:
            writer.writerow([
                c["manuscript_condition"],
                fmt_pct(c["hybrid"]["rescue_ratio"]),
                fmt_pct(c["calibrated_heuristic_H1"]["rescue_ratio"]),
                fmt_pp(c["hybrid_minus_H1_pp"]["rescue_ratio"]),
                fmt_pct(c["hybrid"]["death_ratio"]),
                fmt_pct(c["calibrated_heuristic_H1"]["death_ratio"]),
                fmt_pp(c["hybrid_minus_H1_pp"]["death_ratio"]),
                fmt_pct(c["hybrid"]["alive_unrescued_ratio"]),
                fmt_pct(c["calibrated_heuristic_H1"]["alive_unrescued_ratio"]),
                fmt_pp(c["hybrid_minus_H1_pp"]["alive_unrescued_ratio"]),
            ])
        writer.writerow([
            "All conditions",
            fmt_pct(overall["hybrid"]["rescue_ratio"]),
            fmt_pct(overall["calibrated_heuristic_H1"]["rescue_ratio"]),
            fmt_pp(overall["hybrid_minus_H1_pp"]["rescue_ratio"]),
            fmt_pct(overall["hybrid"]["death_ratio"]),
            fmt_pct(overall["calibrated_heuristic_H1"]["death_ratio"]),
            fmt_pp(overall["hybrid_minus_H1_pp"]["death_ratio"]),
            fmt_pct(overall["hybrid"]["alive_unrescued_ratio"]),
            fmt_pct(overall["calibrated_heuristic_H1"]["alive_unrescued_ratio"]),
            fmt_pp(overall["hybrid_minus_H1_pp"]["alive_unrescued_ratio"]),
        ])

    print(f"Wrote {json_path.relative_to(ROOT.parent)}")
    print(f"Wrote {csv_path.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
