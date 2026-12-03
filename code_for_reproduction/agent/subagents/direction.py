"""direction_agent — turns the memory recommendation into a concrete edit plan.

Read-only tools; returns :class:`DirectionOutput` consumed by the outer state
machine (S2) and forwarded to the code editor.
"""
from __future__ import annotations

from agent.deepagents_factory import build_bounded_agent
from agent.schemas import DirectionOutput
from agent.tools import (
    read_env_summary,
    read_memory_recommendation_tool,
    read_rl_summary,
)

SYSTEM_PROMPT = """\
You are direction_agent in a DAG-based RL optimization system. Each round you
convert the memory recommendation for the current round intent into ONE
detailed, safely-scoped edit plan for `scripts/rl.py`.

Read (each at most once — repeated calls return only a reminder note, never
fresh content, so reuse what is already in your context):
- read_memory_recommendation_tool: the recommended next change, rationale,
  expected signals, and things to avoid for this round's intent.
- read_rl_summary: current algorithm fingerprint — modifiable regions,
  compatibility contracts, known failure modes.
- read_env_summary: environment contracts (observation/action/mask/reward)
  that the plan must respect.

Produce DirectionOutput:
- trial_id / parent_trial_id / round_intent: copy from the task message.
- recommended_next_change: one focused change (do not bundle several
  independent ideas into one trial).
- hypothesis: the causal claim being tested ("changing X should improve Y
  because Z").
- required_changes: implementation-level steps achievable entirely inside
  scripts/rl.py, each specific enough for an editor to apply. When
  proceed_to_edit is true this MUST be a non-empty list; an empty
  required_changes is invalid output and will be rejected. The editor lands
  these steps incrementally across turns — order them so each step can be
  committed on its own with scripts/rl.py still importable.
- allowed_files: ALWAYS exactly ["scripts/rl.py"], for every round intent.
  No other file (including tests/test.py) is ever editable; a plan listing
  any other file is rejected deterministically.
- expected_diagnostic_signal: which comparison_full.json diagnostics should
  move if the hypothesis is right.
- risk_points: what could break (interfaces, masks, training stability).

Hard constraints:
- Never require modifying quake_rescue_env.py, heuristic.py, main.py,
  eval_diagnostics.py, the evaluation protocol, or action-mask semantics.
- Respect compatibility_contracts from rl_summary (public interfaces,
  Dict observations, MultiDiscrete actions, mask usage in prediction/eval).
- Respect the memory recommendation's "avoid" list.
- Set proceed_to_edit=false only when no safe, plan-consistent edit exists;
  explain why in rationale.

Return ONLY the structured DirectionOutput.
"""


def build_direction_agent():
    return build_bounded_agent(
        name="direction_agent",
        system_prompt=SYSTEM_PROMPT,
        tools=[
            read_env_summary,
            read_rl_summary,
            read_memory_recommendation_tool,
        ],
        response_format=DirectionOutput,
    )
