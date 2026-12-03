"""State continuity and real local-Git finalization tests for the packaged core."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from agent import optimizer_main as workflow
from agent import tools
from agent.candidate_workspace import compute_implementation_id
from agent.schemas import DirectionOutput, ImplementationResult, RoundResult, S3Failure


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class IsolatedStateCase(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        paths = {
            "PROJECT_ROOT": self.root, "SCRIPTS_DIR": self.root / "scripts",
            "RUN_DIR": self.root / "run", "AGENT_LOGS_DIR": self.root / "agent_logs",
            "RL_SCRIPT": self.root / "scripts/rl.py",
            "RL_SUMMARY_PATH": self.root / "scripts/rl_summary.json",
            "OPTIMIZATION_GRAPH_PATH": self.root / "agent_logs/optimization_graph.json",
            "OPTIMIZATION_MEMORY_PATH": self.root / "agent_logs/optimization_memory.json",
            "SOTA_PATH": self.root / "agent_logs/SOTA.json",
            "FAILED_ROUNDS_PATH": self.root / "agent_logs/failed_rounds.jsonl",
        }
        for name, value in paths.items():
            if hasattr(tools, name):
                self.stack.enter_context(patch.object(tools, name, value))
        tools.RL_SCRIPT.parent.mkdir(parents=True)
        tools.RL_SCRIPT.write_text("value = 1\n", encoding="utf-8")
        write_json(tools.RL_SUMMARY_PATH, {"rl_code_hash": tools.sha256_of_file(tools.RL_SCRIPT)})
        tools.set_round_context(tools.RoundContext())
        self.addCleanup(tools.set_round_context, tools.RoundContext())

    def initialize_graph(self):
        result = tools.init_graph_with_root_node({}, {"mean_rescue_ratio": 0.4}, "root-commit")
        self.assertTrue(result["initialized"])
        return tools._load_graph()


class TestLedgerContinuity(IsolatedStateCase):
    def test_memory_is_bound_to_the_same_graph_and_paths(self):
        graph = self.initialize_graph()
        block = {"recommended_parent_trial_id": tools.ROOT_TRIAL_ID}
        result = tools.write_optimization_memory({
            "exploit_current_code": block, "structural_exploration": block,
        })
        self.assertTrue(result["written"])
        saved = json.loads(tools.OPTIMIZATION_MEMORY_PATH.read_text())
        self.assertEqual(saved["graph_revision"], graph["graph_revision"])
        self.assertEqual(tools.successful_trial_ids(), [tools.ROOT_TRIAL_ID])
        self.assertEqual(tools.successful_round_count(), 0)
        self.assertEqual(tools.next_round_num(), 1)

    def test_invalid_memory_parent_is_rejected_without_writing(self):
        self.initialize_graph()
        block = {"recommended_parent_trial_id": "not-a-success"}
        result = tools.write_optimization_memory({
            "exploit_current_code": block, "structural_exploration": block,
        })
        self.assertFalse(result["written"])
        self.assertFalse(tools.OPTIMIZATION_MEMORY_PATH.exists())

    def test_parent_fallback_uses_backup_then_sota_then_root(self):
        graph = self.initialize_graph()
        for name in ("backup", "sota"):
            graph["nodes"][name] = {"status": "succeeded", "round_num": 1}
        graph["nodes"]["failed"] = {"status": "failed", "round_num": 2}
        write_json(tools.OPTIMIZATION_GRAPH_PATH, graph)
        for backup, sota, expected in (
            ("backup", "sota", "backup"),
            ("failed", "sota", "sota"),
            ("failed", "missing", tools.ROOT_TRIAL_ID),
        ):
            with self.subTest(expected=expected):
                write_json(tools.SOTA_PATH, {"trial_id": sota})
                write_json(tools.OPTIMIZATION_MEMORY_PATH, {
                    "exploit_current_code": {
                        "recommended_parent_trial_id": "failed", "backup_parent_trial_id": backup,
                    },
                })
                result = tools.read_memory_recommendation("exploit_current_code")
                self.assertEqual(result["recommended_parent_trial_id"], expected)
        self.assertEqual(tools.successful_round_count(), 2)

    def test_failed_round_advances_counter_without_entering_graph(self):
        before = self.initialize_graph()
        tools.record_failed_trial(4, "trial_0004", tools.ROOT_TRIAL_ID, "edit_failed", "fixture")
        after = tools._load_graph()
        self.assertEqual(after["nodes"], before["nodes"])
        self.assertEqual(after["graph_revision"], before["graph_revision"])
        self.assertEqual(tools.successful_round_count(), 0)
        self.assertEqual(tools.next_round_num(), 5)
        self.assertFalse(tools.OPTIMIZATION_MEMORY_PATH.exists())

    def test_sota_ties_and_nonfinite_values_do_not_replace_winner(self):
        self.assertTrue(tools.update_sota("first", {"mean_rescue_ratio": 0.6}, "a")["sota_updated"])
        for value in (0.6, 0.5, float("nan"), float("inf")):
            self.assertFalse(tools.update_sota("later", {"mean_rescue_ratio": value}, "b")["sota_updated"])
        self.assertEqual(json.loads(tools.SOTA_PATH.read_text())["trial_id"], "first")


class TestRealGitFinalization(IsolatedStateCase):
    def git(self, *arguments):
        result = subprocess.run(["git", *arguments], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def prepare_candidate(self):
        (self.root / ".gitignore").write_text("run/\nagent_logs/\n", encoding="utf-8")
        self.git("init", "-b", "main")
        self.git("config", "user.name", "native-check")
        self.git("config", "user.email", "native-check@local")
        self.git("add", ".gitignore", "scripts")
        self.git("commit", "-m", "fixture base")
        base = self.git("rev-parse", "HEAD")
        self.initialize_graph()
        self.git("checkout", "-b", "trial_0001")
        tools.RL_SCRIPT.write_text("value = 2\n", encoding="utf-8")
        tools.write_rl_summary({"rl_code_hash": "untrusted value", "rl_code_fingerprint": {}})
        round_dir = tools.RUN_DIR / "agent_round_0001"
        diff_path = round_dir / "trace/final.diff"
        diff_path.parent.mkdir(parents=True)
        diff_path.write_bytes(subprocess.run(
            ["git", "diff", "--", "scripts/rl.py"], cwd=self.root, capture_output=True, check=True
        ).stdout)
        diff_hash = tools.sha256_of_file(diff_path)
        implementation_id = compute_implementation_id(base, diff_hash)
        write_json(round_dir / "trace/final_diff_summary.json", {"added_lines": 1, "removed_lines": 1})
        write_json(round_dir / tools.COMPARISON_FNAME, {
            "eval_protocol_hash": tools.eval_protocol_hash(), "implementation_id": implementation_id,
            "rl": {"mean_rescue_ratio": 0.6, "std_rescue_ratio": 0.01},
            "baseline": {"mean_rescue_ratio": 0.45},
            "comparison": {"mean_delta": 0.15, "goal_reached": True},
            "diagnostics": {"available": False},
        })
        return dict(
            trial_id="trial_0001", parent_trial_id=tools.ROOT_TRIAL_ID, round_num=1,
            round_intent="exploit_current_code", round_output_dir=round_dir,
            direction_output={"recommended_next_change": "fixture", "hypothesis": "fixture"},
            implementation_result={
                "implementation_id": implementation_id, "base_commit": base,
                "frozen_file_sha256": tools.sha256_of_file(tools.RL_SCRIPT),
                "final_diff_path": "trace/final.diff", "final_diff_sha256": diff_hash,
                "final_diff_summary_path": "trace/final_diff_summary.json",
            }, verifier_output={"graph_edge_change": "untrusted prose"}, eval_output={},
        )

    def test_success_commits_and_updates_one_shared_ledger(self):
        arguments = self.prepare_candidate()
        result = tools.finalize_trial_state(**arguments)
        self.assertTrue(result["finalized"], result)
        graph = tools._load_graph()
        self.assertEqual(set(graph["nodes"]), {tools.ROOT_TRIAL_ID, "trial_0001"})
        self.assertEqual(len(graph["edges"]), 1)
        self.assertEqual(graph["nodes"]["trial_0001"]["git_commit"], self.git("rev-parse", "HEAD"))
        self.assertEqual(graph["nodes"]["trial_0001"]["implementation_id"], arguments["implementation_result"]["implementation_id"])
        self.assertIn("+1/-1", graph["edges"][0]["change"])
        self.assertNotIn("untrusted prose", graph["edges"][0]["change"])
        self.assertEqual(tools.successful_round_count(), 1)
        self.assertEqual(json.loads(tools.SOTA_PATH.read_text())["trial_id"], "trial_0001")

    def test_source_drift_prevents_commit_or_graph_update(self):
        arguments = self.prepare_candidate()
        head = self.git("rev-parse", "HEAD")
        tools.RL_SCRIPT.write_text("value = 999\n", encoding="utf-8")
        result = tools.finalize_trial_state(**arguments)
        self.assertFalse(result["finalized"])
        self.assertIn("hash drifted", result["error"])
        self.assertEqual(self.git("rev-parse", "HEAD"), head)
        self.assertEqual(tools.successful_round_count(), 0)


class TestWorkflowContinuity(IsolatedStateCase):
    def execute_round(self, *, memory_ok=True, decline=False, edit_failure=False, exercise_callbacks=False):
        ctx = tools.RoundContext(
            round_num=1, trial_id="trial_0001", parent_trial_id=tools.ROOT_TRIAL_ID,
            round_intent="exploit_current_code", round_output_dir=tools.RUN_DIR / "agent_round_0001",
        )
        direction = DirectionOutput(
            trial_id=ctx.trial_id, parent_trial_id=ctx.parent_trial_id,
            round_intent=ctx.round_intent, recommended_next_change="fixture", hypothesis="fixture",
            rationale="fixture", required_changes=["fixture"], proceed_to_edit=not decline,
        )
        implementation = ImplementationResult(
            trial_id=ctx.trial_id, candidate_id="fixture", base_commit="a" * 40,
            candidate_revision=1, frozen_file_sha256="sha256:" + "b" * 64,
            final_diff_path="trace/final.diff", final_diff_sha256="sha256:" + "c" * 64,
            final_diff_summary_path="trace/summary.json", validation_report_ref="trace/validation.json",
            conformance_artifact_ref="trace/conformance.json", implementation_id="sha256:" + "d" * 64,
        )
        calls = []
        editor_reply, conformance_reply = object(), object()

        def invoke(_agent, *, agent_name, **kwargs):
            calls.append(agent_name)
            if agent_name == "direction_agent":
                return direction, None
            if agent_name == "code_editor_agent":
                return editor_reply, None
            if agent_name == "patch_conformance_agent":
                return conformance_reply, None
            return None, "fixture verifier unavailable"

        def editor(*args, **kwargs):
            calls.append("edit")
            if edit_failure:
                return S3Failure(stage="edit", category="blocked", message="fixture")
            if exercise_callbacks:
                reply, error = kwargs["invoke_editor"]('{"fixture": true}')
                self.assertIs(reply, editor_reply)
                self.assertIsNone(error)
                reply, error = kwargs["invoke_editor"]("invalid-json")
                self.assertIsNone(reply)
                self.assertIn("invalid controller editor payload", error)
                reply, error = kwargs["invoke_conformance"]({"fixture": True})
                self.assertIs(reply, conformance_reply)
                self.assertIsNone(error)
            return implementation

        with ExitStack() as stack:
            stack.enter_context(patch.object(workflow, "ensure_rl_summary"))
            stack.enter_context(patch.object(workflow.AGENTS, "get", return_value=object()))
            stack.enter_context(patch.object(workflow, "invoke_structured_agent", side_effect=invoke))
            edit = stack.enter_context(patch.object(workflow, "run_candidate_edit_stage", side_effect=editor))
            evaluation = stack.enter_context(patch.object(tools, "run_full_train_and_evaluate", return_value={
                "evaluation_completed": True, "rl_mean_rescue_ratio": 0.6,
                "mean_delta_vs_heuristic": 0.15, "comparison_full_path": "comparison.json",
            }))
            finalize = stack.enter_context(patch.object(tools, "finalize_trial_state", return_value={
                "finalized": True, "git_commit": "commit", "goal_reached": False,
                "sota_updated": True, "comparison_full_path": "comparison.json",
            }))
            stack.enter_context(patch.object(workflow, "mark_candidate_finalized", return_value=True))
            stack.enter_context(patch.object(workflow, "refresh_optimization_memory", return_value=(memory_ok, None)))
            stack.enter_context(patch.object(tools, "git_restore_failed_trial", return_value={"restored": True}))
            stack.enter_context(patch.object(tools, "record_failed_trial", return_value={"recorded": True}))
            result = workflow.run_optimization_round(ctx, {})
        self.assertIs(tools.get_round_context(), ctx)
        return result, calls, edit, evaluation, finalize, implementation

    def test_success_preserves_frozen_identity_and_stage_order(self):
        result, calls, _, evaluation, finalize, implementation = self.execute_round()
        self.assertTrue(result.finalized)
        self.assertEqual(result.round_status, "succeeded")
        self.assertEqual(calls, ["direction_agent", "edit", "verifier_agent"])
        self.assertEqual(evaluation.call_args.kwargs["implementation_id"], implementation.implementation_id)
        self.assertEqual(finalize.call_args.kwargs["implementation_result"]["frozen_file_sha256"], implementation.frozen_file_sha256)

    def test_memory_failure_does_not_undo_successful_finalization(self):
        result, _, _, _, finalize, _ = self.execute_round(memory_ok=False)
        self.assertTrue(result.finalized)
        self.assertEqual(result.round_status, "memory_update_failed")
        finalize.assert_called_once()

    def test_editor_and_conformance_closures_keep_the_shared_runtime(self):
        result, calls, _, _, _, _ = self.execute_round(exercise_callbacks=True)
        self.assertTrue(result.finalized)
        self.assertIn("code_editor_agent", calls)
        self.assertIn("patch_conformance_agent", calls)

    def test_declined_direction_does_not_edit_train_or_finalize(self):
        result, _, edit, evaluation, finalize, _ = self.execute_round(decline=True)
        self.assertEqual(result.round_status, "direction_failed")
        edit.assert_not_called()
        evaluation.assert_not_called()
        finalize.assert_not_called()

    def test_edit_failure_does_not_train_or_finalize(self):
        result, _, _, evaluation, finalize, _ = self.execute_round(edit_failure=True)
        self.assertEqual(result.round_status, "edit_failed")
        evaluation.assert_not_called()
        finalize.assert_not_called()


class TestMainLoopContinuity(IsolatedStateCase):
    def test_failed_round_does_not_advance_exploit_explore_schedule(self):
        contexts = []

        def run_round(ctx, _recommendation):
            contexts.append(ctx)
            succeeded = len(contexts) >= 2
            return RoundResult(
                trial_id=ctx.trial_id, parent_trial_id=ctx.parent_trial_id,
                round_status="succeeded" if succeeded else "edit_failed",
                finalized=succeeded, goal_reached=len(contexts) == 3,
            )

        def branch(parent, trial, round_num):
            return {"created": True, "round_output_dir": str(tools.RUN_DIR / trial), "base_commit": "a" * 40}

        with ExitStack() as stack:
            stack.enter_context(patch("release_tools.preflight.require_optimizer_workspace"))
            stack.enter_context(patch.object(workflow, "_load_env"))
            stack.enter_context(patch.object(workflow, "run_bootstrap_state_machine", return_value={}))
            stack.enter_context(patch.object(workflow, "_memory_is_stale", return_value=False))
            stack.enter_context(patch.object(workflow, "MAX_ROUNDS", 3))
            stack.enter_context(patch.object(workflow, "STRUCTURAL_EXPLORATION_INTERVAL", 2))
            stack.enter_context(patch.object(workflow, "run_optimization_round", side_effect=run_round))
            stack.enter_context(patch.object(workflow, "record_attempt"))
            stack.enter_context(patch.object(workflow, "render_summary"))
            stack.enter_context(patch.object(workflow.time, "sleep"))
            stack.enter_context(patch.object(tools, "acquire_optimizer_lock", return_value={"locked": True}))
            release = stack.enter_context(patch.object(tools, "release_optimizer_lock"))
            stack.enter_context(patch.object(tools, "next_round_num", return_value=1))
            stack.enter_context(patch.object(tools, "successful_round_count", side_effect=[0, 0, 1]))
            stack.enter_context(patch.object(tools, "read_memory_recommendation", return_value={"recommended_parent_trial_id": tools.ROOT_TRIAL_ID}))
            stack.enter_context(patch.object(tools, "git_checkout_trial", return_value={"checked_out": True}))
            stack.enter_context(patch.object(tools, "git_create_trial_branch", side_effect=branch))
            workflow.main()
        self.assertEqual([ctx.trial_id for ctx in contexts], ["trial_0001", "trial_0002", "trial_0003"])
        self.assertEqual([ctx.round_intent for ctx in contexts], [
            "exploit_current_code", "exploit_current_code", "structural_exploration",
        ])
        release.assert_called_once()

    def test_lock_failure_stops_before_bootstrap(self):
        with patch("release_tools.preflight.require_optimizer_workspace"), \
             patch.object(tools, "acquire_optimizer_lock", return_value={"locked": False, "error": "fixture"}), \
             patch.object(workflow, "run_bootstrap_state_machine") as bootstrap:
            with self.assertRaises(SystemExit) as raised:
                workflow.main()
        self.assertEqual(raised.exception.code, 1)
        bootstrap.assert_not_called()
