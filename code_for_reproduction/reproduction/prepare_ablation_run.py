"""Create a new result directory without overwriting the published experiment."""
from pathlib import Path
import argparse
import json
import re
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="A new local experiment name")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.name):
        parser.error("Use 1–64 letters, numbers, hyphens or underscores.")
    root = Path(__file__).resolve().parent
    target = root / "new_runs" / args.name
    target.mkdir(parents=True, exist_ok=False)
    source = root / "ablation"
    for name in ["experiment.py", "build_variants.py", "verify_variants.py", "summarize.py",
                 "analyze_holdout.py", "analyze_inference.py", "requirements-portable.txt"]:
        shutil.copyfile(source / name, target / name)
    shutil.copytree(source / "sources", target / "sources", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (target / "configs").mkdir()
    for name in ["protocol.json", "variants.json"]:
        shutil.copyfile(source / "configs" / name, target / "configs" / name)
    (target / "analysis").mkdir()
    (target / "figures").mkdir()
    print(json.dumps({"created": str(target), "example": f"python {target}/experiment.py train --variant D1 --seed 0"}, indent=2))


if __name__ == "__main__":
    main()
