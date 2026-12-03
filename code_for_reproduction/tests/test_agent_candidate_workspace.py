"""Candidate workspace / transaction tests (temporary Git repos; no LLM).

Run with:
    .venv/bin/python -m unittest discover -s tests -p 'test_agent_*.py' -v
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.candidate_workspace import (  # noqa: E402
    CandidateWorkspace,
    OperationRejected,
    ProtocolConflict,
    WorkspaceConflict,
    WorkspaceError,
    apply_exact_replacements,
    sha256_of_bytes,
)
from agent.schemas import (  # noqa: E402
    CandidateTurnSubmission,
    ExactReplacement,
)

BASE_SOURCE = (
    "import math\n"
    "\n"
    "def alpha():\n"
    "    return 1\n"
    "\n"
    "def beta():\n"
    "    return 2\n"
    "\n"
    "def gamma():\n"
    "    return 3\n"
)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=False,
    )


class TempRepoCase(unittest.TestCase):
    """Base fixture: temp git repo with a tracked scripts/rl.py candidate."""

    TRIAL_ID = "trial_0004"

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name) / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        (self.repo / "scripts" / "rl.py").write_bytes(BASE_SOURCE.encode("utf-8"))
        _git(self.repo, "init", "-b", "main")
        _git(self.repo, "config", "core.autocrlf", "false")
        _git(self.repo, "config", "user.name", "test")
        _git(self.repo, "config", "user.email", "test@local")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-m", "base")
        _git(self.repo, "checkout", "-b", self.TRIAL_ID)
        self.base_commit = _git(self.repo, "rev-parse", "HEAD").stdout.strip()
        # Round/session artifact dirs live OUTSIDE the repo worktree here so
        # they never show up as untracked files.
        self.round_dir = Path(self._tmp.name) / "run" / "agent_round_0004"
        self.session_id = uuid.uuid4().hex
        self.artifact_dir = self.round_dir / "trace" / "sessions" / self.session_id

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def make_workspace(self, **kwargs) -> CandidateWorkspace:
        defaults = dict(
            project_root=self.repo,
            artifact_dir=self.artifact_dir,
            trial_id=self.TRIAL_ID,
            run_session_id=self.session_id,
            expected_base_commit=self.base_commit,
        )
        defaults.update(kwargs)
        return CandidateWorkspace(**defaults)

    def submit(self, ws, txn_id, replacements, summary="edit"):
        return ws.submit_turn(
            txn_id,
            CandidateTurnSubmission(
                status="updated",
                replacements=replacements,
                summary=summary,
            ),
        )


class TestCumulativeEditing(TempRepoCase):
    def test_two_turns_accumulate_revisions_0_1_2(self):
        ws = self.make_workspace()
        manifest = ws.initialize_candidate()
        self.assertEqual(manifest.revision, 0)

        txn1 = ws.begin_transaction(1)
        r1 = self.submit(
            ws, txn1.transaction_id,
            [ExactReplacement(old="return 1", new="return 10")],
        )
        self.assertEqual(r1.result_revision, 1)
        self.assertIn("return 10", ws.candidate_path.read_text())

        txn2 = ws.begin_transaction(2)
        r2 = self.submit(
            ws, txn2.transaction_id,
            [ExactReplacement(old="return 2", new="return 20")],
        )
        self.assertEqual(r2.result_revision, 2)
        text = ws.candidate_path.read_text()
        # Cumulative: BOTH edits present — turn 2 built on turn 1.
        self.assertIn("return 10", text)
        self.assertIn("return 20", text)
        manifest = ws.read_manifest()
        self.assertEqual(manifest.revision, 2)
        self.assertEqual(
            manifest.current_file_sha256,
            sha256_of_bytes(ws.candidate_path.read_bytes()),
        )


class TestInitializationGuards(TempRepoCase):
    def test_crlf_worktree_is_canonicalized_before_byte_identity(self):
        _git(self.repo, "config", "core.autocrlf", "true")
        candidate = self.repo / "scripts" / "rl.py"
        candidate.write_bytes(BASE_SOURCE.replace("\n", "\r\n").encode("utf-8"))

        self.assertIn(b"\r\n", candidate.read_bytes())
        self.assertEqual(
            _git(
                self.repo,
                "hash-object",
                "--path=scripts/rl.py",
                "--",
                "scripts/rl.py",
            ).stdout.strip(),
            _git(
                self.repo,
                "rev-parse",
                f"{self.base_commit}:scripts/rl.py",
            ).stdout.strip(),
        )

        ws = self.make_workspace()
        manifest = ws.initialize_candidate()

        self.assertEqual(candidate.read_bytes(), BASE_SOURCE.encode("utf-8"))
        self.assertEqual(
            manifest.base_file_sha256,
            sha256_of_bytes(BASE_SOURCE.encode("utf-8")),
        )

    def test_crlf_initialization_supports_multiline_edit_and_replay(self):
        _git(self.repo, "config", "core.autocrlf", "true")
        candidate = self.repo / "scripts" / "rl.py"
        candidate.write_bytes(BASE_SOURCE.replace("\n", "\r\n").encode("utf-8"))
        ws = self.make_workspace()
        ws.initialize_candidate()

        txn = ws.begin_transaction(1)
        self.submit(
            ws,
            txn.transaction_id,
            [
                ExactReplacement(
                    old="def alpha():\n    return 1",
                    new="def alpha():\n    return 10",
                )
            ],
        )
        diff_info = ws.materialize_candidate_diff()
        replay_hash = ws.verify_final_diff_replay(Path(diff_info["diff_path"]))

        self.assertEqual(replay_hash, ws.read_manifest().current_file_sha256)
        self.assertNotIn(b"\r\n", candidate.read_bytes())

    def test_unstaged_real_content_change_rejected(self):
        candidate = self.repo / "scripts" / "rl.py"
        candidate.write_text(BASE_SOURCE + "# real drift\n", encoding="utf-8")
        ws = self.make_workspace()

        with self.assertRaises(WorkspaceConflict):
            ws.initialize_candidate()

    def test_wrong_branch_rejected(self):
        _git(self.repo, "checkout", "main")
        ws = self.make_workspace()
        with self.assertRaises(WorkspaceConflict):
            ws.initialize_candidate()

    def test_wrong_head_rejected(self):
        (self.repo / "scripts" / "rl.py").write_text(
            BASE_SOURCE + "# extra\n", encoding="utf-8"
        )
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-m", "advance head")
        ws = self.make_workspace()  # expected_base_commit is the OLD commit
        with self.assertRaises(WorkspaceConflict):
            ws.initialize_candidate()

    def test_staged_change_rejected(self):
        (self.repo / "scripts" / "rl.py").write_text(
            BASE_SOURCE + "# staged\n", encoding="utf-8"
        )
        _git(self.repo, "add", "scripts/rl.py")
        ws = self.make_workspace()
        with self.assertRaises(WorkspaceConflict):
            ws.initialize_candidate()

    def test_unexpected_untracked_rejected(self):
        (self.repo / "rogue.txt").write_text("x", encoding="utf-8")
        ws = self.make_workspace()
        with self.assertRaises(WorkspaceConflict):
            ws.initialize_candidate()

    def test_expected_untracked_with_recorded_hash_tolerated(self):
        payload = b'{"ok": true}'
        (self.repo / "scripts" / "rl_summary.json").write_bytes(payload)
        ws = self.make_workspace()
        ws.register_expected_untracked(
            "scripts/rl_summary.json", sha256_of_bytes(payload)
        )
        manifest = ws.initialize_candidate()
        self.assertEqual(manifest.status, "editable")

    def test_symlink_candidate_rejected(self):
        real = self.repo / "scripts" / "rl_real.py"
        candidate = self.repo / "scripts" / "rl.py"
        real.write_text(BASE_SOURCE, encoding="utf-8")
        candidate.unlink()
        try:
            os.symlink(real, candidate)
        except OSError as exc:
            self.skipTest(f"symlink creation unavailable: {exc}")
        ws = self.make_workspace()
        with self.assertRaises(WorkspaceConflict):
            ws.initialize_candidate()

    def test_initialize_only_once(self):
        ws = self.make_workspace()
        ws.initialize_candidate()
        with self.assertRaises(WorkspaceError):
            ws.initialize_candidate()

    def test_stale_transaction_hash_rejected_on_submit(self):
        ws = self.make_workspace()
        ws.initialize_candidate()
        txn = ws.begin_transaction(1)
        # External write after the snapshot -> submit must refuse.
        ws.candidate_path.write_text(BASE_SOURCE + "# drift\n", encoding="utf-8")
        with self.assertRaises(WorkspaceConflict):
            self.submit(
                ws, txn.transaction_id,
                [ExactReplacement(old="return 1", new="return 10")],
            )


class TestBatchValidation(TempRepoCase):
    def setUp(self) -> None:
        super().setUp()
        self.ws = self.make_workspace()
        self.ws.initialize_candidate()
        self.before_bytes = self.ws.candidate_path.read_bytes()

    def _assert_untouched(self):
        self.assertEqual(self.ws.candidate_path.read_bytes(), self.before_bytes)
        manifest = self.ws.read_manifest()
        self.assertEqual(manifest.revision, 0)
        self.assertEqual(
            manifest.current_file_sha256, sha256_of_bytes(self.before_bytes)
        )

    def test_zero_matches_rejected_atomically(self):
        txn = self.ws.begin_transaction(1)
        with self.assertRaises(OperationRejected):
            self.submit(
                self.ws, txn.transaction_id,
                [ExactReplacement(old="NO_SUCH_ANCHOR", new="x")],
            )
        self._assert_untouched()

    def test_two_matches_rejected_atomically(self):
        txn = self.ws.begin_transaction(1)
        with self.assertRaises(OperationRejected):
            self.submit(
                self.ws, txn.transaction_id,
                [ExactReplacement(old="def ", new="def x_")],  # matches 3x
            )
        self._assert_untouched()

    def test_overlapping_replacements_rejected(self):
        txn = self.ws.begin_transaction(1)
        with self.assertRaises(OperationRejected):
            self.submit(
                self.ws, txn.transaction_id,
                [
                    ExactReplacement(
                        old="def alpha():\n    return 1", new="def alpha():\n    return 9"
                    ),
                    ExactReplacement(old="return 1", new="return 99"),
                ],
            )
        self._assert_untouched()

    def test_over_budget_rejected(self):
        txn = self.ws.begin_transaction(1)
        with self.assertRaises(OperationRejected):
            self.submit(
                self.ws, txn.transaction_id,
                [
                    ExactReplacement(old="return 1", new="x" * 12_000),
                    ExactReplacement(old="return 2", new="y" * 12_000),
                ],
            )
        self._assert_untouched()

    def test_mid_batch_failure_leaves_nothing_applied(self):
        txn = self.ws.begin_transaction(1)
        with self.assertRaises(OperationRejected):
            self.submit(
                self.ws, txn.transaction_id,
                [
                    ExactReplacement(old="return 1", new="return 10"),  # valid
                    ExactReplacement(old="MISSING", new="x"),  # invalid
                ],
            )
        self._assert_untouched()

    def test_whole_file_replacement_rejected(self):
        txn = self.ws.begin_transaction(1)
        with self.assertRaises(OperationRejected):
            self.submit(
                self.ws, txn.transaction_id,
                [ExactReplacement(old=BASE_SOURCE, new="print('new')\n")],
            )
        self._assert_untouched()

    def test_pure_function_order_independence(self):
        a = ExactReplacement(old="return 1", new="return 10")
        b = ExactReplacement(old="return 3", new="return 30")
        self.assertEqual(
            apply_exact_replacements(BASE_SOURCE, [a, b]),
            apply_exact_replacements(BASE_SOURCE, [b, a]),
        )


class TestIdempotencyAndConflict(TempRepoCase):
    def test_same_payload_replay_returns_original_receipt(self):
        ws = self.make_workspace()
        ws.initialize_candidate()
        txn = ws.begin_transaction(1)
        sub = CandidateTurnSubmission(
            status="updated",
            replacements=[ExactReplacement(old="return 1", new="return 10")],
            summary="s",
        )
        r1 = ws.submit_turn(txn.transaction_id, sub)
        r2 = ws.submit_turn(txn.transaction_id, sub)  # replay
        self.assertEqual(r1.receipt_id, r2.receipt_id)
        self.assertEqual(ws.read_manifest().revision, 1)  # no double-apply

    def test_different_payload_same_transaction_conflicts(self):
        ws = self.make_workspace()
        ws.initialize_candidate()
        txn = ws.begin_transaction(1)
        ws.submit_turn(
            txn.transaction_id,
            CandidateTurnSubmission(
                status="updated",
                replacements=[ExactReplacement(old="return 1", new="return 10")],
            ),
        )
        with self.assertRaises(ProtocolConflict):
            ws.submit_turn(
                txn.transaction_id,
                CandidateTurnSubmission(
                    status="updated",
                    replacements=[ExactReplacement(old="return 2", new="return 20")],
                ),
            )

    def test_reconcile_prepared_transaction_completes_bookkeeping(self):
        ws = self.make_workspace()
        ws.initialize_candidate()
        txn = ws.begin_transaction(1)
        receipt = self.submit(
            ws, txn.transaction_id,
            [ExactReplacement(old="return 1", new="return 10")],
        )
        # A fresh workspace instance over the same artifacts reconciles fine.
        ws2 = self.make_workspace()
        manifest = ws2.verify_workspace()
        self.assertEqual(manifest.revision, receipt.result_revision)


class TestRollbackAndDrift(TempRepoCase):
    def test_restore_produces_higher_revision(self):
        ws = self.make_workspace()
        ws.initialize_candidate()
        base_hash = ws.read_manifest().current_file_sha256
        txn = ws.begin_transaction(1)
        receipt = self.submit(
            ws, txn.transaction_id,
            [ExactReplacement(old="return 1", new="return 10")],
        )
        manifest = ws.restore_checkpoint(
            base_hash, revoked_after_sha256=receipt.after_sha256, reason="reject"
        )
        self.assertEqual(manifest.revision, 2)  # rollback is a NEW revision
        self.assertEqual(manifest.current_file_sha256, base_hash)
        self.assertNotIn("return 10", ws.candidate_path.read_text())

    def test_external_drift_blocks_restore(self):
        ws = self.make_workspace()
        ws.initialize_candidate()
        base_hash = ws.read_manifest().current_file_sha256
        txn = ws.begin_transaction(1)
        receipt = self.submit(
            ws, txn.transaction_id,
            [ExactReplacement(old="return 1", new="return 10")],
        )
        # External process rewrites the candidate...
        ws.candidate_path.write_text("# hijacked\n" + BASE_SOURCE, encoding="utf-8")
        with self.assertRaises(WorkspaceConflict):
            ws.restore_checkpoint(
                base_hash,
                revoked_after_sha256=receipt.after_sha256,
                reason="reject",
            )
        # ...and the hijacked content is NOT overwritten.
        self.assertIn("# hijacked", ws.candidate_path.read_text())


class TestDiffAndFreeze(TempRepoCase):
    def _edited_workspace(self):
        ws = self.make_workspace()
        ws.initialize_candidate()
        txn = ws.begin_transaction(1)
        self.submit(
            ws, txn.transaction_id,
            [ExactReplacement(old="return 1", new="return 10")],
        )
        return ws

    def test_final_diff_replays_to_identical_hash(self):
        ws = self._edited_workspace()
        diff_info = ws.materialize_candidate_diff()
        replay_hash = ws.verify_final_diff_replay(Path(diff_info["diff_path"]))
        self.assertEqual(replay_hash, ws.read_manifest().current_file_sha256)

    def test_freeze_rejects_further_mutations(self):
        ws = self._edited_workspace()
        diff_info = ws.materialize_candidate_diff()
        ws.freeze(diff_info["diff_sha256"], "impl_x")
        with self.assertRaises(WorkspaceError):
            ws.begin_transaction(2)
        with self.assertRaises(WorkspaceError):
            ws.restore_checkpoint(
                ws.read_manifest().base_file_sha256,
                revoked_after_sha256=ws.read_manifest().current_file_sha256,
                reason="late",
            )

    def test_status_transitions(self):
        ws = self._edited_workspace()
        diff_info = ws.materialize_candidate_diff()
        manifest = ws.freeze(diff_info["diff_sha256"], "impl_x")
        self.assertEqual(manifest.status, "frozen")
        manifest = ws.finalize()
        self.assertEqual(manifest.status, "finalized")
        with self.assertRaises(WorkspaceError):
            ws._transition_status(manifest, "editable")

    def test_empty_diff_rejected(self):
        ws = self.make_workspace()
        ws.initialize_candidate()
        with self.assertRaises(OperationRejected):
            ws.materialize_candidate_diff()

    def test_content_addressed_diff_not_duplicated(self):
        ws = self._edited_workspace()
        d1 = ws.materialize_candidate_diff()
        d2 = ws.materialize_candidate_diff()
        self.assertEqual(d1["diff_sha256"], d2["diff_sha256"])
        self.assertEqual(d1["diff_path"], d2["diff_path"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
