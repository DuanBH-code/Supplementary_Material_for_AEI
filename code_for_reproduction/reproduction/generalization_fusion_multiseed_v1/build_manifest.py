"""Create a local manifest without reading any path outside this package."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parent
SKIP = {".git", ".venv", "__pycache__", "runtime_cache", "runs", "baselines", "aggregate",
        ".file-log.lock", "PACKAGE_MANIFEST.json", "FILE_LOG.md", "FILE_INDEX.json", "FILE_HISTORY.jsonl"}


def main():
    files = {}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or any(part in SKIP for part in path.relative_to(ROOT).parts):
            continue
        files[str(path.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(path.read_bytes()).hexdigest()
    data = {"manifest_version": 1, "package": ROOT.name,
            "created_by": "build_manifest.py", "python_requested": "3.12",
            "host_at_manifest_time": {"python": sys.version, "platform": platform.platform()},
            "business_files_sha256": files,
            "output_directories": ["runs/", "baselines/", "aggregate/", "checks/"]}
    (ROOT / "PACKAGE_MANIFEST.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(files), "manifest": "PACKAGE_MANIFEST.json"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
