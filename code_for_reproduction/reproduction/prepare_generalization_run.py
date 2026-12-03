"""Copy only the generalization experiment inputs into a new independent run."""
from pathlib import Path
import argparse
import json
import re
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.name):
        parser.error("Use 1–64 letters, numbers, hyphens or underscores.")
    root = Path(__file__).resolve().parent
    source = root / "generalization_fusion_multiseed_v1"
    target = root / "new_runs" / args.name
    target.mkdir(parents=True, exist_ok=False)
    for name in ["run_multiseed.py", "fusion_policy.py", "fusion_dispatcher.py", "build_manifest.py", "requirements.txt", "environment.yml"]:
        shutil.copyfile(source / name, target / name)
    for name in ["genlab", "configs", "data"]:
        shutil.copytree(source / name, target / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    print(json.dumps({"created": str(target), "example": f"python {target}/run_multiseed.py train --all"}, indent=2))


if __name__ == "__main__":
    main()
