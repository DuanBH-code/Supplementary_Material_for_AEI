"""Cross-platform Git checkout normalization tests."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent import tools  # noqa: E402


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=False,
    )


class TestTrialCheckoutCanonicalization(unittest.TestCase):
    def test_checkout_materializes_canonical_blob_with_autocrlf_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            source = repo / "scripts" / "rl.py"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"def value():\n    return 1\n")
            (repo / ".gitattributes").write_text(
                "* text=auto eol=lf\n", encoding="utf-8"
            )

            _git(repo, "init", "-b", "main")
            _git(repo, "config", "core.autocrlf", "false")
            _git(repo, "config", "user.name", "test")
            _git(repo, "config", "user.email", "test@local")
            _git(repo, "add", ".gitattributes", "scripts/rl.py")
            _git(repo, "commit", "-m", "base")
            _git(repo, "branch", "trial_0000")

            _git(repo, "checkout", "-b", "other")
            source.write_bytes(b"def value():\n    return 2\n")
            _git(repo, "add", "scripts/rl.py")
            _git(repo, "commit", "-m", "other")

            _git(repo, "config", "core.autocrlf", "true")
            _git(repo, "checkout", "trial_0000")
            # Simulate a platform/tool rewriting an otherwise identical text
            # file to CRLF despite the repository's canonical LF policy.
            source.write_bytes(source.read_bytes().replace(b"\n", b"\r\n"))
            self.assertIn(b"\r\n", source.read_bytes())

            with (
                patch.object(tools, "PROJECT_ROOT", repo),
                patch.object(tools, "TRIAL_COMMIT_FILES", ["scripts/rl.py"]),
            ):
                result = tools.git_checkout_trial("trial_0000")

            self.assertTrue(result["checked_out"], result)
            self.assertEqual(source.read_bytes(), b"def value():\n    return 1\n")
            self.assertFalse(_git(repo, "status", "--porcelain").stdout.strip())


if __name__ == "__main__":
    unittest.main(verbosity=2)
