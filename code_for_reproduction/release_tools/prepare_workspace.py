"""Initialize a fresh local experiment repository after extracting the package."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    # Never inherit an enclosing checkout or a caller's alternate index/worktree.
    for name in list(env):
        if name.startswith("GIT_") and name not in {"GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL"}:
            env.pop(name)

    def git(*args):
        return subprocess.check_output(["git", "-c", "core.hooksPath=" + os.devnull, *args],
                                       cwd=ROOT, env=env, text=True).strip()

    existed = (ROOT / ".git").exists()
    if not existed:
        git("init", "--initial-branch=codex/reproduction", str(ROOT))
    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise SystemExit("Refusing to operate on an enclosing Git repository.")
    if not existed:
        # Checkpoints remain distributed in the folder; local policy commits need no duplicate blobs.
        (ROOT / ".git/info/exclude").write_text("*.zip\n*.pt\n", encoding="utf-8")
        git("config", "user.name", "Local reproduction")
        git("config", "user.email", "reproduction@localhost")
        git("add", "--all")
        git("commit", "-m", "Initialize independent paper reproduction workspace")
    print(json.dumps({"root": str(ROOT), "created": not existed, "head": git("rev-parse", "HEAD")}, indent=2))


if __name__ == "__main__":
    main()
