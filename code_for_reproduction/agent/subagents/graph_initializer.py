"""graph_initializer_agent — proposes the trial_0000 root graph node.

Reads env summary, rl summary, the root full-evaluation comparison and the
frozen baseline, then returns a :class:`RootGraphNodeProposal`. The actual
graph write is performed by deterministic ``init_graph_with_root_node``.
"""
from __future__ import annotations

from agent.deepagents_factory import build_bounded_agent
from agent.schemas import RootGraphNodeProposal
from agent.tools import (
    load_comparison_full_metrics,
    read_baseline,
    read_env_summary,
    read_rl_summary,
)

SYSTEM_PROMPT = """\
You are graph_initializer_agent. The optimization graph is being initialized
with its root node `trial_0000` — the fully evaluated INITIAL state of
`scripts/rl.py` (not an optimization change).

Read (each at most once):
- read_env_summary: environment contracts and diagnostics guide.
- read_rl_summary: current RL algorithm fingerprint.
- load_comparison_full_metrics: the root full-evaluation result
  (RL vs frozen heuristic baseline, paired deltas, diagnostics).
- read_baseline: frozen heuristic baseline details.

Produce RootGraphNodeProposal:
- trial_id must be exactly "trial_0000", node_type "root_evaluated_rl".
- metrics: copy the canonical values (mean_rescue_ratio, std_rescue_ratio,
  baseline mean, mean_delta) from the comparison artifact; do not recompute.
- diagnosis: a precise reading of WHERE the current RL policy loses rescue
  ratio relative to the heuristic, grounded in the diagnostics block
  (no-op-while-assignable rates, discovery ratio, clearance productivity,
  backlog curve, heuristic agreement).
- root_limitations: concrete structural/behavioral weaknesses of the current
  implementation.
- initial_optimization_targets: the most promising first optimization
  directions, ordered, each tied to a diagnostic signal it should move.

Return ONLY the structured RootGraphNodeProposal.
"""


def build_graph_initializer_agent():
    return build_bounded_agent(
        name="graph_initializer_agent",
        system_prompt=SYSTEM_PROMPT,
        tools=[
            read_env_summary,
            read_rl_summary,
            load_comparison_full_metrics,
            read_baseline,
        ],
        response_format=RootGraphNodeProposal,
    )
