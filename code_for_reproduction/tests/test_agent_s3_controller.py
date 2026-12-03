"""S3 controller state-machine tests (fake editor/gates; no live LLM).

Run with:
    .venv/bin/python -m unittest discover -s tests -p 'test_agent_*.py' -v
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent import config as agent_config  # noqa: E402
from agent.candidate_workspace import sha256_of_bytes  # noqa: E402
from agent.s3_controller import S3Gates, run_candidate_edit_stage  # noqa: E402
from agent.schemas import (  # noqa: E402
    CandidateConformanceDecision,
    ConformanceFinding,
    CandidateTurnDeclaration,
    CandidateTurnSubmission,
    DirectionOutput,
    ImplementationResult,
    S3Failure,
)
from agent.tools import (  # noqa: E402
    RoundContext,
    discard_staged_replacements,
    get_editor_turn_session,
    read_candidate_source_range,
    search_candidate_source,
    stage_replacement,
)

BASE_SOURCE = (
    "import math\n"
    "\n"
    "def alpha():\n"
    "    return 1\n"
    "\n"
    "def beta():\n"
    "    return 2\n"
)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=str(repo), capture_output=True, text=True, check=False
    )


def _direction() -> DirectionOutput:
    return DirectionOutput(
        trial_id="trial_0004",
        parent_trial_id="trial_0000",
        round_intent="exploit_current_code",
        recommended_next_change="change alpha to return 10",
        hypothesis="h",
        rationale="r",
        allowed_files=["scripts/rl.py"],
        required_changes=["alpha() must return 10"],
        proceed_to_edit=True,
    )


PASS = CandidateConformanceDecision(verdict="pass")


def conformance_returning(*decisions):
    """Fake conformance invoker yielding the given decisions in order."""
    queue = list(decisions)

    def _invoke(payload):
        d = queue.pop(0) if queue else PASS
        return d, None

    return _invoke


def gates_ok() -> S3Gates:
    return S3Gates(
        syntax_check=lambda: {"passed": True, "output": "ok"},
        run_tests=lambda: {"tests_passed": True, "test_count": 1, "error_summary": None},
    )


class FakeEditor:
    """Scripted editor: each entry is a callable(session) run per invocation."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.invocations = 0
        self.messages = []

    def __call__(self, message: str):
        self.invocations += 1
        self.messages.append(message)
        if not self.turns:
            return None
        action = self.turns.pop(0)
        return action(get_editor_turn_session())


def proposes(status, replacements=None, summary="s", blocked_reason=None,
             plan_complete=False, transport_error=None):
    """Action: stages the given replacements, then returns a declaration.

    Staging rejections are deliberately ignored (a stubborn model); the
    controller's declaration/staged-batch consistency check handles them.
    """

    def _action(session):
        for rep in replacements or []:
            stage_replacement(
                old_lines=rep["old"].split("\n"),
                new_lines=rep["new"].split("\n"),
            )
        declaration = CandidateTurnDeclaration(
            status=status,
            plan_complete=plan_complete,
            summary=summary,
            blocked_reason=blocked_reason,
        )
        return declaration, transport_error

    return _action


def silent(transport_error=None):
    """Action: model returns without a structured proposal."""

    def _action(session):
        return None, transport_error

    return _action


class ControllerCase(unittest.TestCase):
    TRIAL_ID = "trial_0004"

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name) / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        # Avoid platform newline translation: CandidateWorkspace compares the
        # worktree bytes with `git show`, whose blob always uses LF here.
        (self.repo / "scripts" / "rl.py").write_bytes(BASE_SOURCE.encode("utf-8"))
        _git(self.repo, "init", "-b", "main")
        _git(self.repo, "config", "core.autocrlf", "false")
        _git(self.repo, "config", "user.name", "test")
        _git(self.repo, "config", "user.email", "test@local")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-m", "base")
        _git(self.repo, "checkout", "-b", self.TRIAL_ID)
        self.base_commit = _git(self.repo, "rev-parse", "HEAD").stdout.strip()
        self.round_dir = Path(self._tmp.name) / "run" / "agent_round_0004"
        (self.round_dir / "trace").mkdir(parents=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def make_ctx(self) -> RoundContext:
        return RoundContext(
            round_num=4,
            trial_id=self.TRIAL_ID,
            parent_trial_id="trial_0000",
            round_intent="exploit_current_code",
            round_output_dir=self.round_dir,
            expected_base_commit=self.base_commit,
            run_session_id=uuid.uuid4().hex,
        )

    def run_stage(self, editor, conformance=None, gates=None, ctx=None, max_turns=6):
        ctx = ctx or self.make_ctx()
        result = run_candidate_edit_stage(
            ctx,
            _direction(),
            recorder=None,
            invoke_editor=editor,
            invoke_conformance=conformance or conformance_returning(),
            gates=gates or gates_ok(),
            project_root=self.repo,
            max_turns=max_turns,
        )
        return ctx, result


GOOD_EDIT = [{"old": "return 1", "new": "return 10"}]
SECOND_EDIT = [{"old": "return 2", "new": "return 20"}]


class TestHappyPath(ControllerCase):
    def test_single_turn_success_produces_implementation_result(self):
        editor = FakeEditor([proposes("updated", GOOD_EDIT, plan_complete=True)])
        ctx, result = self.run_stage(editor)
        self.assertIsInstance(result, ImplementationResult)
        self.assertEqual(result.trial_id, self.TRIAL_ID)
        self.assertEqual(result.base_commit, self.base_commit)
        self.assertEqual(result.candidate_revision, 1)
        # final.diff promoted into THIS round's trace dir.
        final_diff = self.round_dir / result.final_diff_path
        self.assertTrue(final_diff.is_file())
        self.assertEqual(sha256_of_bytes(final_diff.read_bytes()), result.final_diff_sha256)
        self.assertTrue((self.round_dir / result.final_diff_summary_path).is_file())
        impl_file = self.round_dir / "trace" / "implementation_result.json"
        self.assertTrue(impl_file.is_file())
        # Manifest frozen after success.
        manifest = json.loads(
            (self.round_dir / ctx.candidate_manifest_path).read_text()
        )
        self.assertEqual(manifest["status"], "frozen")
        self.assertEqual(manifest["implementation_id"], result.implementation_id)

    def test_all_artifacts_confined_to_round_session_dir(self):
        editor = FakeEditor([proposes("updated", GOOD_EDIT, plan_complete=True)])
        ctx, result = self.run_stage(editor)
        session_dir = self.round_dir / "trace" / "sessions" / ctx.run_session_id
        self.assertTrue(session_dir.is_dir())
        self.assertTrue((session_dir / "candidate_manifest.json").is_file())
        self.assertTrue(any((session_dir / "transactions").iterdir()))
        self.assertTrue(any((session_dir / "receipts").iterdir()))
        self.assertTrue(any((session_dir / "diffs").iterdir()))
        # Nothing candidate-related outside the round dir.
        run_root = self.round_dir.parent
        stray = [
            p for p in run_root.rglob("candidate_manifest.json")
            if not str(p).startswith(str(self.round_dir))
        ]
        self.assertEqual(stray, [])

    def test_gate_failure_preserves_cumulative_candidate(self):
        # Turn 1 edit passes gates except tests; turn 2 adds a second edit;
        # the candidate then contains BOTH edits (no reset in between).
        tests_results = iter([
            {"tests_passed": False, "test_count": 0, "error_summary": "boom"},
            {"tests_passed": True, "test_count": 1, "error_summary": None},
        ])
        gates = S3Gates(
            syntax_check=lambda: {"passed": True, "output": "ok"},
            run_tests=lambda: next(tests_results),
        )
        editor = FakeEditor([
            proposes("updated", GOOD_EDIT, plan_complete=True),
            proposes("updated", SECOND_EDIT, plan_complete=True),
        ])
        ctx, result = self.run_stage(editor, gates=gates)
        self.assertIsInstance(result, ImplementationResult)
        text = (self.repo / "scripts" / "rl.py").read_text()
        self.assertIn("return 10", text)
        self.assertIn("return 20", text)
        self.assertEqual(result.candidate_revision, 2)


class TestStagedSubmission(ControllerCase):
    """Staged protocol: local gates per stage, whole-plan gates at completion."""

    def test_stages_accumulate_and_final_gates_run_once(self):
        conf_calls = []

        def conformance(payload):
            conf_calls.append(payload)
            return PASS, None

        tests_calls = []

        def run_tests():
            tests_calls.append(1)
            return {"tests_passed": True, "test_count": 1, "error_summary": None}

        gates = S3Gates(
            syntax_check=lambda: {"passed": True, "output": "ok"},
            run_tests=run_tests,
        )
        editor = FakeEditor([
            proposes("updated", GOOD_EDIT, summary="stage one"),
            proposes("updated", SECOND_EDIT, summary="stage two"),
            proposes("no_change", plan_complete=True, summary="done"),
        ])
        ctx, result = self.run_stage(editor, conformance=conformance, gates=gates)
        self.assertIsInstance(result, ImplementationResult)
        # Two committed stages; the completion declaration adds no revision.
        self.assertEqual(result.candidate_revision, 2)
        text = (self.repo / "scripts" / "rl.py").read_text()
        self.assertIn("return 10", text)
        self.assertIn("return 20", text)
        # Whole-plan gates ran exactly once, at the completion declaration.
        self.assertEqual(len(conf_calls), 1)
        self.assertEqual(len(tests_calls), 1)
        # Stage progress is fed back to later (fresh-conversation) turns.
        third_payload = json.loads(editor.messages[2])
        self.assertEqual(
            third_payload["progress"]["completed_stages"],
            ["stage one", "stage two"],
        )
        manifest = json.loads(
            (self.round_dir / ctx.candidate_manifest_path).read_text()
        )
        self.assertEqual(manifest["status"], "frozen")

    def test_stage_syntax_failure_rolls_back_to_previous_good_state(self):
        syntax_results = iter([
            {"passed": False, "output": "SyntaxError: bad stage"},
            {"passed": True, "output": "ok"},
        ])
        gates = S3Gates(
            syntax_check=lambda: next(syntax_results),
            run_tests=lambda: {
                "tests_passed": True, "test_count": 1, "error_summary": None,
            },
        )
        editor = FakeEditor([
            proposes("updated", GOOD_EDIT, summary="broken stage"),
            proposes("updated", GOOD_EDIT, plan_complete=True,
                     summary="corrected stage"),
        ])
        ctx, result = self.run_stage(editor, gates=gates)
        self.assertIsInstance(result, ImplementationResult)
        # rev1 = failed stage, rev2 = rollback restore, rev3 = corrected stage
        self.assertEqual(result.candidate_revision, 3)
        # Turn 2 saw the rolled-back (base) candidate, not the broken stage.
        second_payload = json.loads(editor.messages[1])
        self.assertEqual(
            second_payload["current_file_sha256"],
            sha256_of_bytes(BASE_SOURCE.encode("utf-8")),
        )
        failure = second_payload["previous_failure"]
        self.assertEqual(failure["stage"], "syntax")
        self.assertIn("ROLLED BACK", failure["issues"][0]["message"])

    def test_completion_declaration_without_any_stage_is_no_progress(self):
        editor = FakeEditor([
            proposes("no_change", plan_complete=True),
            proposes("no_change", plan_complete=True),
        ])
        ctx, result = self.run_stage(editor)
        self.assertIsInstance(result, S3Failure)
        self.assertEqual(result.category, "no_progress")
        self.assertEqual(editor.invocations, 2)

    def test_repeated_premature_completion_declaration_trips_breaker(self):
        fix = CandidateConformanceDecision(
            verdict="fix",
            findings=[
                ConformanceFinding(
                    kind="missing_required_change", message="beta not changed"
                )
            ],
            fix_guidance=["change beta too"],
        )
        conf_calls = []

        def conformance(payload):
            conf_calls.append(payload)
            return fix, None

        editor = FakeEditor([
            proposes("updated", GOOD_EDIT, summary="stage one"),
            proposes("no_change", plan_complete=True),
            proposes("no_change", plan_complete=True),
        ])
        ctx, result = self.run_stage(editor, conformance=conformance)
        self.assertIsInstance(result, S3Failure)
        self.assertEqual(result.stage, "conformance")
        self.assertEqual(result.category, "no_progress")
        # The revision-scoped cache reused the decision: reviewer ran once.
        self.assertEqual(len(conf_calls), 1)


class TestFailureModes(ControllerCase):
    def test_blocked_terminates_round_and_abandons(self):
        editor = FakeEditor([
            proposes("blocked", blocked_reason="cannot do this safely")
        ])
        ctx, result = self.run_stage(editor)
        self.assertIsInstance(result, S3Failure)
        self.assertEqual(result.category, "blocked")
        manifest = json.loads(
            (self.round_dir / ctx.candidate_manifest_path).read_text()
        )
        self.assertEqual(manifest["status"], "abandoned")

    def test_no_change_twice_trips_breaker(self):
        editor = FakeEditor([proposes("no_change"), proposes("no_change")])
        ctx, result = self.run_stage(editor)
        self.assertIsInstance(result, S3Failure)
        self.assertEqual(result.category, "no_progress")
        self.assertEqual(editor.invocations, 2)

    def test_turns_exhausted(self):
        # Editor keeps making valid edits but tests always fail.
        gates = S3Gates(
            syntax_check=lambda: {"passed": True, "output": "ok"},
            run_tests=lambda: {
                "tests_passed": False, "test_count": 0, "error_summary": "fail",
            },
        )
        edits = [
            proposes("updated", [{"old": "return 1", "new": "return 10"}],
                     plan_complete=True),
            proposes("updated", [{"old": "return 10", "new": "return 11"}],
                     plan_complete=True),
        ]
        editor = FakeEditor(edits)
        ctx, result = self.run_stage(editor, gates=gates, max_turns=2)
        self.assertIsInstance(result, S3Failure)
        self.assertEqual(result.category, "turns_exhausted")

    def test_valid_proposal_with_late_error_is_applied_once(self):
        # A valid structured proposal remains authoritative even if an injected
        # invoker also reports a late transport warning.
        editor = FakeEditor([
            proposes("updated", GOOD_EDIT, plan_complete=True,
                     transport_error="ProviderDied: boom")
        ])
        ctx, result = self.run_stage(editor)
        self.assertIsInstance(result, ImplementationResult)
        self.assertEqual(result.candidate_revision, 1)  # exactly one apply
        self.assertEqual(editor.invocations, 1)  # no retry when receipt exists

    def test_no_proposal_transport_retry_is_bounded(self):
        # Model returns no proposal; transport retry happens once per turn; the
        # candidate stays unchanged throughout.
        editor = FakeEditor([silent("timeout"), silent("timeout")] * 6)
        before = (self.repo / "scripts" / "rl.py").read_bytes()
        ctx, result = self.run_stage(editor, max_turns=2)
        self.assertIsInstance(result, S3Failure)
        # 2 turns x (1 initial + 1 transport retry) = 4 invocations max
        self.assertLessEqual(editor.invocations, 4)
        self.assertEqual((self.repo / "scripts" / "rl.py").read_bytes(), before)

    def test_operation_rejection_keeps_file_and_consumes_turn(self):
        editor = FakeEditor([
            proposes("updated", [{"old": "NO_ANCHOR", "new": "x"}]),
            proposes("updated", GOOD_EDIT, plan_complete=True),
        ])
        ctx, result = self.run_stage(editor)
        self.assertIsInstance(result, ImplementationResult)
        self.assertEqual(result.candidate_revision, 1)
        self.assertEqual(editor.invocations, 2)

    def test_repeated_operation_rejection_trips_operation_breaker(self):
        rejected = [{"old": "NO_ANCHOR", "new": "x"}]
        editor = FakeEditor([
            proposes("updated", rejected),
            proposes("updated", rejected),
        ])
        ctx, result = self.run_stage(editor)
        self.assertIsInstance(result, S3Failure)
        self.assertEqual(result.stage, "operation")
        self.assertEqual(result.category, "no_progress")
        self.assertEqual(editor.invocations, 2)

        manifest = json.loads(
            (self.round_dir / ctx.candidate_manifest_path).read_text()
        )
        self.assertEqual(manifest["revision"], 0)

    def test_conformance_reject_rolls_back_to_higher_revision(self):
        reject = CandidateConformanceDecision(
            verdict="reject",
            findings=[
                ConformanceFinding(
                    kind="unplanned_change", message="off-plan rewrite"
                )
            ],
        )
        editor = FakeEditor([
            proposes("updated", GOOD_EDIT, plan_complete=True),  # rejected
            proposes("updated", GOOD_EDIT, plan_complete=True),  # accepted
        ])
        ctx, result = self.run_stage(
            editor, conformance=conformance_returning(reject, PASS)
        )
        self.assertIsInstance(result, ImplementationResult)
        # rev1 = edit, rev2 = rollback restore, rev3 = re-edit
        self.assertEqual(result.candidate_revision, 3)

    def test_conformance_fix_keeps_candidate(self):
        fix = CandidateConformanceDecision(
            verdict="fix",
            findings=[
                ConformanceFinding(
                    kind="missing_required_change", message="alpha not changed"
                )
            ],
            fix_guidance=["also change beta"],
        )
        editor = FakeEditor([
            proposes("updated", GOOD_EDIT, plan_complete=True),
            proposes("updated", SECOND_EDIT, plan_complete=True),
        ])
        ctx, result = self.run_stage(
            editor, conformance=conformance_returning(fix, PASS)
        )
        self.assertIsInstance(result, ImplementationResult)
        text = (self.repo / "scripts" / "rl.py").read_text()
        self.assertIn("return 10", text)  # first edit survived the fix verdict
        self.assertIn("return 20", text)
        self.assertEqual(result.candidate_revision, 2)

    def test_external_drift_is_workspace_conflict_and_not_overwritten(self):
        hijack = "# hijacked\n" + BASE_SOURCE

        def drift_then_propose(session):
            stage_replacement(old_lines=["return 1"], new_lines=["return 10"])
            (self.repo / "scripts" / "rl.py").write_bytes(hijack.encode("utf-8"))
            return CandidateTurnDeclaration(
                status="updated", plan_complete=False
            ), None

        editor = FakeEditor([drift_then_propose])
        ctx, result = self.run_stage(editor)
        self.assertIsInstance(result, S3Failure)
        self.assertEqual(result.category, "workspace_conflict")
        # The unknown content was NOT overwritten by cleanup or rollback.
        self.assertEqual(
            (self.repo / "scripts" / "rl.py").read_text(), hijack
        )


class TestEditorRestrictedTools(ControllerCase):
    def test_invalid_structured_proposal_consumes_turn_and_forwards_failure(self):
        captured = {}

        def invalid_proposal(session):
            captured["transaction_id"] = session.transaction_id
            return {
                "status": "updated",
                "replacements": [{}, {}],
                "summary": "malformed",
            }, None

        editor = FakeEditor([
            invalid_proposal,
            proposes("updated", GOOD_EDIT, plan_complete=True),
        ])
        ctx, result = self.run_stage(editor)

        self.assertIsInstance(result, ImplementationResult)
        self.assertEqual(editor.invocations, 2)  # no transport retry

        second_payload = json.loads(editor.messages[1])
        previous_failure = second_payload["previous_failure"]
        self.assertEqual(previous_failure["stage"], "submission")
        self.assertIn(
            "replacements",
            previous_failure["issues"][0]["message"],
        )

        session_dir = (
            self.round_dir / "trace" / "sessions" / ctx.run_session_id
        )
        transaction = json.loads(
            (
                session_dir
                / "transactions"
                / f"{captured['transaction_id']}.json"
            ).read_text()
        )
        self.assertEqual(transaction["state"], "rejected")
        self.assertIsNone(transaction["receipt_ref"])
        self.assertEqual(len(list((session_dir / "receipts").iterdir())), 1)

    def test_repeated_invalid_proposal_trips_breaker_on_second_turn(self):
        def invalid_proposal(session):
            return {"status": "updated", "replacements": [{}]}, None

        editor = FakeEditor([invalid_proposal, invalid_proposal])
        ctx, result = self.run_stage(editor)

        self.assertIsInstance(result, S3Failure)
        self.assertEqual(result.stage, "submission")
        self.assertEqual(result.category, "no_progress")
        self.assertEqual(editor.invocations, 2)  # no transport retries

        manifest = json.loads(
            (self.round_dir / ctx.candidate_manifest_path).read_text()
        )
        self.assertEqual(manifest["revision"], 0)
        session_dir = (
            self.round_dir / "trace" / "sessions" / ctx.run_session_id
        )
        receipts_dir = session_dir / "receipts"
        self.assertTrue(
            not receipts_dir.exists() or not any(receipts_dir.iterdir())
        )

    def test_read_and_search_within_session(self):
        captured = {}

        def probing_editor(session):
            captured["read"] = json.loads(read_candidate_source_range(1, 5))
            captured["too_big"] = json.loads(read_candidate_source_range(1, 500))
            captured["search"] = json.loads(search_candidate_source("return 1"))
            stage_replacement(old_lines=["return 1"], new_lines=["return 10"])
            return CandidateTurnDeclaration(
                status="updated", plan_complete=True
            ), None

        editor = FakeEditor([probing_editor])
        ctx, result = self.run_stage(editor)
        self.assertIsInstance(result, ImplementationResult)
        self.assertIn("content", captured["read"])
        self.assertIn("current_file_sha256", captured["read"])
        self.assertIn("error", captured["too_big"])  # >200 lines rejected
        self.assertEqual(captured["search"]["match_count"], 1)

    def test_tools_unusable_outside_turn(self):
        self.assertIn("error", json.loads(read_candidate_source_range(1, 5)))
        self.assertIn("error", json.loads(search_candidate_source("x")))
        self.assertIn("error", json.loads(stage_replacement(["a"], ["b"])))
        self.assertIn("error", json.loads(discard_staged_replacements()))


class TestStagingProtocol(ControllerCase):
    """stage_replacement / discard_staged_replacements + declaration merge."""

    def test_stage_rejection_gives_immediate_feedback_and_stages_nothing(self):
        captured = {}

        def action(session):
            captured["bad_anchor"] = json.loads(
                stage_replacement(["NO_SUCH_ANCHOR"], ["x"])
            )
            captured["newline"] = json.loads(
                stage_replacement(["a\nb"], ["c"])
            )
            captured["good"] = json.loads(
                stage_replacement(["    return 1"], ["    return 10"])
            )
            return CandidateTurnDeclaration(
                status="updated", plan_complete=True
            ), None

        editor = FakeEditor([action])
        ctx, result = self.run_stage(editor)
        self.assertIsInstance(result, ImplementationResult)
        self.assertFalse(captured["bad_anchor"]["staged"])
        self.assertIn("not found", captured["bad_anchor"]["error"])
        self.assertFalse(captured["newline"]["staged"])
        self.assertIn("ONE line", captured["newline"]["error"])
        self.assertTrue(captured["good"]["staged"])
        self.assertEqual(captured["good"]["staged_count"], 1)
        # Only the confirmed replacement was applied.
        text = (self.repo / "scripts" / "rl.py").read_text()
        self.assertIn("return 10", text)

    def test_discard_staged_replacements_clears_batch(self):
        captured = {}

        def action(session):
            stage_replacement(["    return 1"], ["    return 10"])
            captured["discard"] = json.loads(discard_staged_replacements())
            stage_replacement(["    return 2"], ["    return 20"])
            return CandidateTurnDeclaration(
                status="updated", plan_complete=True
            ), None

        editor = FakeEditor([action])
        ctx, result = self.run_stage(editor)
        self.assertIsInstance(result, ImplementationResult)
        self.assertEqual(captured["discard"], {"discarded": 1, "staged_count": 0})
        text = (self.repo / "scripts" / "rl.py").read_text()
        self.assertIn("return 20", text)
        self.assertNotIn("return 10", text)  # discarded edit never applied

    def test_updated_declaration_without_staged_batch_is_rejected(self):
        def declare_without_staging(session):
            stage_replacement(["NO_SUCH_ANCHOR"], ["x"])  # rejected, not staged
            return CandidateTurnDeclaration(
                status="updated", plan_complete=False
            ), None

        editor = FakeEditor([
            declare_without_staging,
            proposes("updated", GOOD_EDIT, plan_complete=True),
        ])
        ctx, result = self.run_stage(editor)
        self.assertIsInstance(result, ImplementationResult)
        self.assertEqual(editor.invocations, 2)
        failure = json.loads(editor.messages[1])["previous_failure"]
        self.assertEqual(failure["stage"], "operation")
        message = failure["issues"][0]["message"]
        self.assertIn("no replacements were staged", message)
        # The last staging rejection is echoed for cross-turn diagnosability.
        self.assertIn("not found", message)

    def test_no_change_declaration_with_pending_staged_batch_is_rejected(self):
        def stale_staged(session):
            stage_replacement(["    return 1"], ["    return 10"])
            return CandidateTurnDeclaration(
                status="no_change", plan_complete=True
            ), None

        editor = FakeEditor([
            stale_staged,
            proposes("updated", GOOD_EDIT, plan_complete=True),
        ])
        ctx, result = self.run_stage(editor)
        self.assertIsInstance(result, ImplementationResult)
        failure = json.loads(editor.messages[1])["previous_failure"]
        self.assertIn("staged replacement(s) are pending", failure["issues"][0]["message"])


class TestEditorStructuredSchema(unittest.TestCase):
    def test_declaration_schema_carries_no_edit_content(self):
        schema = CandidateTurnDeclaration.model_json_schema()
        self.assertEqual(
            set(schema["properties"]),
            {"status", "plan_complete", "summary", "blocked_reason"},
        )
        # plan_complete must be required: as an optional field the editor
        # model omitted it and a silent False default failed round 3.
        self.assertEqual(set(schema["required"]), {"status", "plan_complete"})
        self.assertFalse(schema["additionalProperties"])
        self.assertNotIn("$defs", schema)

    def test_internal_submission_still_bounds_replacements(self):
        schema = CandidateTurnSubmission.model_json_schema()
        replacement = schema["$defs"]["ExactReplacement"]
        self.assertEqual(set(replacement["required"]), {"old", "new"})
        self.assertFalse(replacement["additionalProperties"])
        self.assertEqual(replacement["properties"]["old"]["minLength"], 1)
        self.assertEqual(schema["properties"]["replacements"]["maxItems"], 8)

    def test_editor_exposes_restricted_tools_and_strict_declaration(self):
        from agent.subagents import code_editor

        sentinel = object()
        with patch.object(
            code_editor, "build_bounded_agent", return_value=sentinel
        ) as builder:
            self.assertIs(code_editor.build_code_editor_agent(), sentinel)
        kwargs = builder.call_args.kwargs
        self.assertIs(kwargs["response_format"], CandidateTurnDeclaration)
        self.assertEqual(
            [tool.__name__ for tool in kwargs["tools"]],
            [
                "read_candidate_source_range",
                "search_candidate_source",
                "preview_candidate_diff",
                "stage_replacement",
                "discard_staged_replacements",
            ],
        )

    def test_all_bounded_agents_use_toolstrategy_with_repair(self):
        from agent import deepagents_factory
        from langchain.agents.structured_output import ToolStrategy

        with patch.object(deepagents_factory, "_ensure_harness_profile"), patch.object(
            deepagents_factory, "create_deep_agent", return_value=object()
        ) as create:
            deepagents_factory.build_bounded_agent(
                name="schema_test",
                system_prompt="test",
                tools=[],
                response_format=CandidateTurnSubmission,
            )
        strategy = create.call_args.kwargs["response_format"]
        self.assertIsInstance(strategy, ToolStrategy)
        self.assertIs(strategy.schema, CandidateTurnSubmission)
        self.assertTrue(strategy.handle_errors)


class TestDirectionBoundary(unittest.TestCase):
    """Section 12.2 item 12: allowed_files boundary for every round_intent."""

    def _direction(self, intent, allowed):
        return DirectionOutput(
            trial_id="t",
            parent_trial_id="p",
            round_intent=intent,
            recommended_next_change="c",
            hypothesis="h",
            rationale="r",
            allowed_files=allowed,
            required_changes=["x"],
            proceed_to_edit=True,
        )

    def test_tests_py_rejected_for_all_intents(self):
        from agent.optimizer_main import _direction_plan_valid

        for intent in ("exploit_current_code", "structural_exploration"):
            err = _direction_plan_valid(
                self._direction(intent, ["scripts/rl.py", "tests/test.py"])
            )
            self.assertIsNotNone(err, f"intent={intent} must reject tests/test.py")
            err = _direction_plan_valid(
                self._direction(intent, ["scripts/heuristic.py"])
            )
            self.assertIsNotNone(err)
            err = _direction_plan_valid(self._direction(intent, ["scripts/rl.py"]))
            self.assertIsNone(err)

    def test_no_exceptional_editable_files_in_config(self):
        self.assertFalse(hasattr(agent_config, "EXCEPTIONAL_EDITABLE_FILES"))
        self.assertEqual(agent_config.EDITABLE_FILES, ["scripts/rl.py"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
