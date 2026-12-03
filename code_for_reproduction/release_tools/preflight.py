"""Prevent this nested delivery workspace from operating on its parent Git repo."""
from __future__ import annotations

import subprocess
from pathlib import Path


def require_optimizer_workspace(project_root: Path) -> None:
    root = Path(project_root).resolve()
    if not (root / ".git").exists():
        raise RuntimeError(
            "Initialize a separate Git repository inside this submission directory "
            "before running the optimizer. Never use the parent development repository."
        )
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=str(root), capture_output=True, text=True, check=False,
    )
    if result.returncode or Path(result.stdout.strip()).resolve() != root:
        raise RuntimeError(
            "The active Git repository does not belong to this submission directory; "
            "optimizer startup is blocked to protect the original project."
        )


if __name__ == "__main__":
    require_optimizer_workspace(Path(__file__).resolve().parents[1])
    print("Independent optimizer workspace: passed")
