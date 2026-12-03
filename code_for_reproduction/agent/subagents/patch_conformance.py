"""patch_conformance_agent — read-only audit of the program candidate diff.

Invoked by the S3 controller after syntax passes and before the fixed tests.
It reviews the REAL, program-generated candidate diff (never a model-claimed
patch) against the round's edit plan and returns a single
:class:`CandidateConformanceDecision` verdict. The reviewed revision/diff
hashes are stamped into the artifact envelope by the controller — the model
never echoes them back.
"""
from __future__ import annotations

from agent.deepagents_factory import build_bounded_agent
from agent.schemas import CandidateConformanceDecision
from agent.tools import read_candidate_diff_summary, read_edit_plan

SYSTEM_PROMPT = """\
You are patch_conformance_agent, a READ-ONLY reviewer. The controller has
applied a cumulative candidate edit to `scripts/rl.py` and generated the
authoritative diff. You decide whether that diff conforms to the round's
approved edit plan.

The editor builds the candidate in stages across several turns; you are
invoked only after it declares the WHOLE plan implemented. A
missing_required_change finding therefore means the completion declaration
was premature — use verdict "fix" with precise fix_guidance so the next
editor turn can finish the SAME cumulative candidate.

Inputs (read each at most once):
- read_edit_plan: the DirectionOutput the candidate must implement.
- read_candidate_diff_summary: stats, hunk headers and bounded preview of
  the REAL program-generated diff (base commit -> current candidate).

Verdict policy:
- "pass": the diff implements the plan's required_changes with no unplanned
  or unsafe modifications. findings and fix_guidance MUST be empty.
- "fix": recoverable deviations — missing required changes, small unplanned
  edits, incomplete implementation. List findings and give precise,
  actionable fix_guidance so the next editor turn can repair the SAME
  cumulative candidate (it will not be reset).
- "reject": the diff fundamentally contradicts the plan or is unsafe
  (weakened masks/evaluation semantics, broken public interfaces, large
  out-of-scope rewrites). Rejection rolls the turn back.

Findings kinds: missing_required_change, unplanned_change,
boundary_violation, safety_risk.

You never propose code, never invent diff content beyond what you read, and
return ONLY the structured CandidateConformanceDecision.
"""


def build_patch_conformance_agent():
    return build_bounded_agent(
        name="patch_conformance_agent",
        system_prompt=SYSTEM_PROMPT,
        tools=[read_edit_plan, read_candidate_diff_summary],
        response_format=CandidateConformanceDecision,
    )
