"""Run code with external experiment data in an independent local workspace."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from release_tools.package_layout import copy_data_file, data_directory, data_manifest, sha256, verify_data

IGNORED = {".git", ".venv", ".build", "__pycache__", ".pytest_cache", "runtime_cache", ".runtime_cache", "new_runs",
           ".specstory", ".cursor", ".codex", ".agents", ".claude", ".gemini", "__MACOSX"}
IGNORED_FILES = {".env", ".DS_Store", ".cursorindexingignore", ".cursorrules",
                 "AGENTS.md", "CLAUDE.md", "GEMINI.md", "CODEX.md", "copilot-instructions.md"}


def code_files():
    for current, directories, names in os.walk(ROOT):
        directories[:] = [d for d in directories if d not in IGNORED]
        for name in names:
            path = Path(current) / name
            if name in IGNORED_FILES or name.startswith("._") or path.suffix in {".pyc", ".pyo"}:
                continue
            if path.is_symlink():
                raise ValueError("Code package contains an unsupported symlink.")
            yield path


def identity(directory):
    records = {p.relative_to(ROOT).as_posix(): sha256(p) for p in code_files()
               if p.suffix in {".py", ".whl", ".json", ".txt"} or p.name in {".gitignore", ".gitattributes"}}
    return {"code_sha256": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
            "data_manifest_sha256": sha256(directory / "DATA_MANIFEST.json")}


def prepare(directory, name, verify=False):
    manifest = data_manifest(directory)
    parent = directory / "_workspaces"
    parent.mkdir(exist_ok=True)
    if parent.is_symlink():
        raise ValueError("Workspace parent must not be a symlink.")
    workspace = parent / name
    marker = workspace / ".workspace-package.json"
    expected = identity(directory)
    if workspace.exists():
        if workspace.is_symlink() or not marker.is_file():
            raise ValueError("Existing workspace is not managed by this launcher; choose a new --workspace-name.")
        if json.loads(marker.read_text())["identity"] != expected:
            raise ValueError("Code or data package changed; choose a new --workspace-name to preserve existing work.")
        if verify:
            result = verify_data(directory)
            if not result["passed"]:
                raise ValueError("\n".join(result["errors"]))
        return workspace
    result = verify_data(directory)
    if not result["passed"]:
        raise ValueError("\n".join(result["errors"]))
    workspace.mkdir()
    try:
        for source in code_files():
            target = workspace / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        for item in manifest["files"]:
            target = workspace / item["path"]
            if target.exists():
                raise ValueError("Code/data path collision: " + item["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            # Expand into independent files without changing the archived inputs.
            copy_data_file(directory, item, target)
        marker.write_text(json.dumps({"identity": expected, "source_code": str(ROOT), "source_data": str(directory),
                                      "data_files_verified": result["files_checked"]}, indent=2) + "\n")
    except Exception:
        shutil.rmtree(workspace)
        raise
    return workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--workspace-name", default="local")
    parser.add_argument("--verify-data", action="store_true")
    parser.add_argument("--prepare", action="store_true", help="Initialize local Git in the run workspace")
    parser.add_argument("--module")
    parser.add_argument("script", nargs="?")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.workspace_name):
        parser.error("Use 1–64 letters, digits, underscores or hyphens for the workspace name.")
    if args.module and args.script:
        parser.error("Select a script or --module, not both.")
    if not args.prepare and not args.module and not args.script:
        parser.error("Select a script, --module or --prepare.")
    script = None
    if args.script:
        script = Path(args.script)
        if script.is_absolute() or ".." in script.parts or script.suffix != ".py":
            parser.error("Select a Python script relative to the code package.")
    directory = data_directory(args.data_dir)
    if directory.is_relative_to(ROOT):
        parser.error("Keep the data package outside the code directory.")
    workspace = prepare(directory, args.workspace_name, args.verify_data)
    if script and (not (workspace / script).is_file() or not (workspace / script).resolve().is_relative_to(workspace)):
        parser.error("Selected script is not present in the run workspace.")
    print("Run workspace: " + str(workspace), flush=True)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for name in list(environment):
        if name.startswith("GIT_"):
            environment.pop(name)
    if args.prepare:
        command = [sys.executable, "-B", str(workspace / "release_tools/prepare_workspace.py")]
    elif args.module:
        command = [sys.executable, "-B", "-m", args.module, *args.arguments]
    else:
        command = [sys.executable, "-B", str(workspace / script), *args.arguments]
    return subprocess.run(command, cwd=workspace, env=environment).returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc))
