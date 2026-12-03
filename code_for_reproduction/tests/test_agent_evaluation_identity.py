"""S4 cache / freeze / finalize identity tests (no live LLM, no training).

Run with:
    .venv/bin/python -m unittest discover -s tests -p 'test_agent_*.py' -v
"""
from __future__ import annotations

import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import agent.schemas as schemas  # noqa: E402
from agent import tools  # noqa: E402
from agent.candidate_workspace import compute_implementation_id  # noqa: E402
from agent.config import (  # noqa: E402
    EVALUATION_PROTOCOL_VERSION,
    FULL_EVAL_EPISODES_PER_SEED,
)
from agent.s3_controller import mark_candidate_finalized  # noqa: E402
from agent.schemas import CandidateManifest, ImplementationResult  # noqa: E402
from agent.tools import (  # noqa: E402
    RoundContext,
    full_eval_episode_seed_base,
    set_round_context,
)

IMPL_A = "sha256:" + "a" * 64
IMPL_B = "sha256:" + "b" * 64
SRC_A = "sha256:" + "1" * 64
SRC_B = "sha256:" + "2" * 64


def _write_seed_result(round_dir: Path, seed: int, **overrides) -> None:
    data = {
        "mean_rescue_ratio": 0.5,
        "episode_rescue_ratios": [0.5] * FULL_EVAL_EPISODES_PER_SEED,
        "evaluation_protocol_version": EVALUATION_PROTOCOL_VERSION,
        "evaluation_episode_seed_base": full_eval_episode_seed_base(seed),
        "eval_protocol_hash": tools.eval_protocol_hash(),
        "implementation_id": IMPL_A,
        "rl_source_sha256": SRC_A,
    }
    data.update(overrides)
    seed_dir = round_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / tools.PER_SEED_RESULT_FNAME).write_text(
        json.dumps(data), encoding="utf-8"
    )


class TestSeedCacheIdentity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.round_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_matching_identity_allows_reuse(self):
        _write_seed_result(self.round_dir, 0)
        self.assertTrue(
            tools._seed_result_complete(self.round_dir, 0, IMPL_A, SRC_A)
        )

    def test_different_implementation_id_not_reused(self):
        _write_seed_result(self.round_dir, 0)
        self.assertFalse(
            tools._seed_result_complete(self.round_dir, 0, IMPL_B, SRC_A)
        )

    def test_different_source_hash_not_reused(self):
        _write_seed_result(self.round_dir, 0)
        self.assertFalse(
            tools._seed_result_complete(self.round_dir, 0, IMPL_A, SRC_B)
        )

    def test_missing_eval_protocol_hash_not_reused(self):
        _write_seed_result(self.round_dir, 0, eval_protocol_hash=None)
        self.assertFalse(
            tools._seed_result_complete(self.round_dir, 0, IMPL_A, SRC_A)
        )

    def test_wrong_episode_base_not_reused(self):
        _write_seed_result(self.round_dir, 0, evaluation_episode_seed_base=12345)
        self.assertFalse(
            tools._seed_result_complete(self.round_dir, 0, IMPL_A, SRC_A)
        )


class TestComparisonIdentity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.round_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_comparison(self, implementation_id) -> None:
        data = {
            "evaluation_protocol_version": EVALUATION_PROTOCOL_VERSION,
            "eval_protocol_hash": tools.eval_protocol_hash(),
            "implementation_id": implementation_id,
            "rl": {"mean_rescue_ratio": 0.5, "std_rescue_ratio": 0.01},
            "comparison": {"mean_delta": 0.1},
            "diagnostics": {"available": False},
        }
        (self.round_dir / tools.COMPARISON_FNAME).write_text(
            json.dumps(data), encoding="utf-8"
        )

    def test_comparison_validates_implementation_id(self):
        self._write_comparison(IMPL_A)
        ok = tools.validate_comparison_full(
            self.round_dir, expected_implementation_id=IMPL_A
        )
        self.assertTrue(ok["valid"])
        bad = tools.validate_comparison_full(
            self.round_dir, expected_implementation_id=IMPL_B
        )
        self.assertFalse(bad["valid"])
        self.assertIn("implementation_id", bad["reason"])


class TestImplementationId(unittest.TestCase):
    def test_deterministic_and_diff_sensitive(self):
        a1 = compute_implementation_id("commit1", "sha256:deadbeef")
        a2 = compute_implementation_id("commit1", "sha256:deadbeef")
        b = compute_implementation_id("commit1", "sha256:cafebabe")
        c = compute_implementation_id("commit2", "sha256:deadbeef")
        self.assertEqual(a1, a2)
        self.assertNotEqual(a1, b)
        self.assertNotEqual(a1, c)


class TestS7IdentityGate(unittest.TestCase):
    """finalize_trial_state must fail BEFORE any commit/graph update when
    identity is inconsistent (here: branch != trial)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.round_dir = Path(self._tmp.name)
        data = {
            "evaluation_protocol_version": EVALUATION_PROTOCOL_VERSION,
            "eval_protocol_hash": tools.eval_protocol_hash(),
            "implementation_id": IMPL_A,
            "rl": {"mean_rescue_ratio": 0.5, "std_rescue_ratio": 0.01},
            "comparison": {"mean_delta": 0.1, "goal_reached": False},
            "diagnostics": {"available": False},
        }
        (self.round_dir / tools.COMPARISON_FNAME).write_text(
            json.dumps(data), encoding="utf-8"
        )
        self.impl = ImplementationResult(
            trial_id="trial_9999",
            candidate_id="trial_9999:x",
            base_commit="0" * 40,
            candidate_revision=1,
            frozen_file_sha256=SRC_A,
            final_diff_path="trace/final.diff",
            final_diff_sha256="sha256:" + "d" * 64,
            final_diff_summary_path="trace/final_diff_summary.json",
            validation_report_ref="trace/x.json",
            conformance_artifact_ref="trace/x.json",
            implementation_id=IMPL_A,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_branch_mismatch_fails_before_commit(self):
        head_before = tools._git_current_commit()
        graph_before = tools._load_graph()
        result = tools.finalize_trial_state(
            trial_id="trial_9999",  # not the current branch
            parent_trial_id="trial_0000",
            round_num=9999,
            round_intent="exploit_current_code",
            round_output_dir=self.round_dir,
            direction_output={},
            implementation_result=self.impl.model_dump(mode="json"),
            verifier_output={},
            eval_output={},
        )
        self.assertFalse(result.get("finalized"))
        self.assertIn("branch", str(result.get("error")))
        # No commit and no graph mutation happened.
        self.assertEqual(tools._git_current_commit(), head_before)
        self.assertEqual(
            tools._load_graph().get("graph_revision"),
            graph_before.get("graph_revision"),
        )

    def test_comparison_implementation_mismatch_fails(self):
        impl = self.impl.model_copy(update={"implementation_id": IMPL_B})
        result = tools.finalize_trial_state(
            trial_id="trial_9999",
            parent_trial_id="trial_0000",
            round_num=9999,
            round_intent="exploit_current_code",
            round_output_dir=self.round_dir,
            direction_output={},
            implementation_result=impl.model_dump(mode="json"),
            verifier_output={},
            eval_output={},
        )
        self.assertFalse(result.get("finalized"))
        self.assertIn("implementation_id", str(result.get("error")))


class TestManifestFinalization(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.round_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_manifest(self, status: str) -> RoundContext:
        manifest = CandidateManifest(
            candidate_id="trial_0004:s",
            trial_id="trial_0004",
            run_session_id="s",
            branch="trial_0004",
            base_commit="0" * 40,
            base_file_sha256=SRC_A,
            current_file_sha256=SRC_A,
            revision=1,
            status=status,
        )
        path = self.round_dir / "trace" / "sessions" / "s" / "candidate_manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(manifest.model_dump_json(), encoding="utf-8")
        return RoundContext(
            round_output_dir=self.round_dir,
            candidate_manifest_path=str(path.relative_to(self.round_dir)),
        )

    def test_frozen_manifest_becomes_finalized(self):
        ctx = self._write_manifest("frozen")
        self.assertTrue(mark_candidate_finalized(ctx))
        data = json.loads(
            (self.round_dir / ctx.candidate_manifest_path).read_text()
        )
        self.assertEqual(data["status"], "finalized")

    def test_editable_manifest_not_finalized(self):
        ctx = self._write_manifest("editable")
        self.assertFalse(mark_candidate_finalized(ctx))


class TestNoLegacyEditorProtocol(unittest.TestCase):
    """Section 12.2 item 11: S6/S7 never touch EditorOutput / patch summaries."""

    def test_legacy_schemas_removed(self):
        for name in ("EditorOutput", "EditPatchProposal", "PatchConformanceResult"):
            self.assertFalse(
                hasattr(schemas, name), f"schemas.{name} must be deleted"
            )

    def test_legacy_tools_removed(self):
        for name in (
            "apply_code_patch",
            "summarize_git_diff",
            "read_attempt_feedback",
            "reset_worktree_to_trial_branch_head",
            "submit_candidate_turn",
        ):
            self.assertFalse(hasattr(tools, name), f"tools.{name} must be deleted")

    def test_finalize_signature_uses_implementation_result(self):
        params = inspect.signature(tools.finalize_trial_state).parameters
        self.assertIn("implementation_result", params)
        self.assertNotIn("editor_output", params)

    def test_round_context_has_no_attempt_fields(self):
        ctx = RoundContext()
        self.assertFalse(hasattr(ctx, "attempt_num"))
        self.assertFalse(hasattr(ctx, "attempt_feedback"))

    def test_read_diff_summary_uses_explicit_final_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            round_dir = Path(tmp)
            (round_dir / "trace").mkdir()
            impl = {
                "final_diff_summary_path": "trace/final_diff_summary.json",
            }
            (round_dir / "trace" / "implementation_result.json").write_text(
                json.dumps(impl), encoding="utf-8"
            )
            summary = {"added_lines": 3, "removed_lines": 1}
            (round_dir / "trace" / "final_diff_summary.json").write_text(
                json.dumps(summary), encoding="utf-8"
            )
            ctx = RoundContext(
                round_output_dir=round_dir,
                implementation_result_path="trace/implementation_result.json",
            )
            set_round_context(ctx)
            try:
                data = json.loads(tools.read_diff_summary())
            finally:
                set_round_context(RoundContext())
            self.assertEqual(data["added_lines"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
