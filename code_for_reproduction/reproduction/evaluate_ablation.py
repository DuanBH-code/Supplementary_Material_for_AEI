"""Evaluate one archived selected checkpoint; record a new evaluation separately."""
from pathlib import Path
import argparse
import importlib.util
import json
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="D1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 100:
        parser.error("--episodes must be between 1 and 100.")
    args.output = args.output.resolve()
    base = Path(__file__).resolve().parent / "ablation"
    spec = importlib.util.spec_from_file_location("submission_ablation", base / "experiment.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    if args.variant not in worker.REGISTRY["variants"] or args.seed not in range(10):
        parser.error("Select a registered variant and a training seed from 0 to 9.")
    if args.output.exists():
        parser.error("Choose a new output filename; frozen results are never overwritten.")
    checkpoint = base / f"results/train/{args.variant}/seed_{args.seed}/selected_model.zip"
    if not checkpoint.is_file():
        parser.error("The compact data package includes the D1 seed-0 ablation checkpoint only. "
                     "For other variants or seeds, create a new ablation run and train the model first; "
                     "all archived episode results remain available for statistical reconstruction.")
    module = worker.load_variant(args.variant)
    from sb3_contrib import MaskablePPO
    model = MaskablePPO.load(checkpoint, device="cpu")
    protocol = json.loads((base / "configs/protocol.json").read_text())
    seeds = protocol["test_seeds"][:args.episodes]
    rows = worker.evaluate(lambda obs, mask: model.predict(obs, action_masks=mask, deterministic=True)[0],
                           module, seeds)
    worker.write(args.output, {"variant": args.variant, "training_seed": args.seed,
                              "checkpoint": str(checkpoint.relative_to(base)),
                              "evaluation_seeds": seeds, "episodes": rows,
                              "scope": "New evaluation of an archived checkpoint; original results retained."})
    print(json.dumps({"episodes": len(rows), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
