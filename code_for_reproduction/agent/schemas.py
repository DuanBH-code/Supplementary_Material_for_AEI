"""Pydantic structured-output schemas for all LLM agents.

Every LLM agent in this system is created with ``response_format`` bound to
one of these models, and the outer state machine validates the returned
``structured_response`` again through :func:`validate_structured_output`
before consuming it. LLM agents never write project state; these schemas are
proposals consumed by deterministic tools.
"""
from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from agent.config import (
    MAX_EDIT_NEW_CHARS_PER_REPLACEMENT,
    MAX_EDIT_OLD_CHARS_PER_REPLACEMENT,
    MAX_EDIT_REPLACEMENTS_PER_TURN,
)


class LenientModel(BaseModel):
    """Base schema: ignore unknown extra fields instead of failing the round."""

    model_config = ConfigDict(extra="ignore")


class StrictModel(BaseModel):
    """Base schema for program-authoritative artifacts: unknown fields fail."""

    model_config = ConfigDict(extra="forbid")


# ===================================================================
# RL code fingerprint / rl_summary.json
# ===================================================================

class RLCodeFingerprint(LenientModel):
    """Algorithm-family-agnostic fingerprint of the current scripts/rl.py.

    The free-form descriptive fields are deliberately plain strings, not
    nested objects: this schema is returned via a ToolStrategy tool call, and
    a deeply nested ~3000-token JSON argument is exactly what GLM repeatedly
    corrupted in round 2 (unparseable args -> invalid_tool_call -> silent
    agent failure). Flat compact strings keep the tool-call JSON shallow and
    short. No consumer reads inside these fields — downstream code only uses
    algorithm_family/variant/framework and the list[str] contract fields.
    """

    algorithm_family: str
    algorithm_variant: str | None = None
    implementation_framework: str | None = None

    policy_or_model_class: str | None = None
    actor_architecture: str | None = None
    critic_architecture: str | None = None
    feature_extractor: str = ""
    observation_processing: str = ""
    action_space_handling: str = ""
    action_mask_usage: str = ""
    action_filtering_or_candidate_generation: str | None = None

    reward_design: str = ""
    training_objective: str | None = None
    rollout_or_replay_regime: str | None = None
    optimization_hyperparameters: str = ""
    schedules_and_callbacks: str = ""
    exploration_strategy: str | None = None
    imitation_or_auxiliary_losses: str | None = None
    normalization_or_scaling: str | None = None

    evaluation_entrypoints: str = ""
    checkpointing_and_loading: str = ""
    public_interfaces: list[str] = Field(default_factory=list)
    compatibility_contracts: list[str] = Field(default_factory=list)
    modifiable_regions: list[str] = Field(default_factory=list)
    forbidden_or_high_risk_regions: list[str] = Field(default_factory=list)
    known_failure_modes: list[str] = Field(default_factory=list)

    @field_validator(
        "feature_extractor",
        "observation_processing",
        "action_space_handling",
        "action_mask_usage",
        "action_filtering_or_candidate_generation",
        "reward_design",
        "rollout_or_replay_regime",
        "optimization_hyperparameters",
        "schedules_and_callbacks",
        "exploration_strategy",
        "imitation_or_auxiliary_losses",
        "normalization_or_scaling",
        "evaluation_entrypoints",
        "checkpointing_and_loading",
        mode="before",
    )
    @classmethod
    def _coerce_freeform_to_str(cls, value: Any) -> Any:
        # Accept legacy/model-emitted objects instead of failing the round:
        # serialize them to a compact JSON string.
        if value is None or isinstance(value, str):
            return value
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return str(value)


class RLSummaryProposal(LenientModel):
    """Proposal produced by rl_state_summarizer_agent.

    ``rl_code_hash`` is recomputed and overwritten by the deterministic
    ``write_rl_summary`` tool; the agent's value is advisory only.
    """

    rl_code_hash: str = ""
    generated_at_trial_id: str
    rl_code_fingerprint: RLCodeFingerprint
    implementation_summary: str
    known_constraints: list[str] = Field(default_factory=list)
    summarizer_confidence: float = Field(ge=0.0, le=1.0)


# ===================================================================
# Bootstrap: root graph node proposal
# ===================================================================

class RootGraphNodeProposal(LenientModel):
    trial_id: Literal["trial_0000"]
    parent_trial_id: None = None
    node_type: Literal["root_evaluated_rl"]
    rl_code_fingerprint: dict = Field(default_factory=dict)
    metrics: dict = Field(default_factory=dict)
    diagnosis: str
    root_limitations: list[str] = Field(default_factory=list)
    initial_optimization_targets: list[str] = Field(default_factory=list)


# ===================================================================
# Round S2: direction
# ===================================================================

RoundIntent = Literal["exploit_current_code", "structural_exploration"]


class DirectionOutput(LenientModel):
    trial_id: str
    parent_trial_id: str
    round_intent: RoundIntent
    recommended_next_change: str
    hypothesis: str
    rationale: str
    allowed_files: list[str] = Field(default_factory=lambda: ["scripts/rl.py"])
    required_changes: list[str] = Field(default_factory=list)
    expected_diagnostic_signal: list[str] = Field(default_factory=list)
    risk_points: list[str] = Field(default_factory=list)
    proceed_to_edit: bool

    @model_validator(mode="after")
    def _require_changes_when_proceeding(self) -> "DirectionOutput":
        # Rounds 4 and 6 were wasted because the model omitted
        # required_changes while still setting proceed_to_edit=true; failing
        # validation here routes the error into the structured-output repair
        # loop instead of killing the whole round downstream.
        if self.proceed_to_edit and not [c for c in self.required_changes if c.strip()]:
            raise ValueError(
                "required_changes must be a non-empty list of concrete, "
                "editor-executable steps when proceed_to_edit is true"
            )
        return self


# ===================================================================
# Round S3: controller-managed cumulative candidate protocol
# ===================================================================

CandidateStatus = Literal["editable", "frozen", "finalized", "abandoned"]

# Legal manifest status transitions (enforced by CandidateWorkspace):
#   editable -> frozen -> finalized ; editable/frozen -> abandoned
CANDIDATE_STATUS_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "editable": ("frozen", "abandoned"),
    "frozen": ("finalized", "abandoned"),
    "finalized": (),
    "abandoned": (),
}


class CandidateManifest(StrictModel):
    """Program-owned authoritative state of the single-file candidate."""

    schema_version: int = 1
    candidate_id: str
    trial_id: str
    run_session_id: str
    backend: Literal["in_place_trial_worktree"] = "in_place_trial_worktree"
    branch: str
    base_commit: str
    editable_file: str = "scripts/rl.py"
    base_file_sha256: str
    current_file_sha256: str
    revision: int = 0
    status: CandidateStatus = "editable"
    active_transaction_id: str | None = None
    final_diff_sha256: str | None = None
    implementation_id: str | None = None


class ExactReplacement(StrictModel):
    """The only edit operation the candidate protocol can express.

    Program-internal: the editor never emits this shape directly. It stages
    each replacement through the ``stage_replacement`` tool as arrays of
    single lines (the only payload shape every tool-call transport carries
    reliably); the tool joins them with ``\\n`` into this exact form.
    """

    old: str = Field(min_length=1, max_length=MAX_EDIT_OLD_CHARS_PER_REPLACEMENT)
    new: str = Field(max_length=MAX_EDIT_NEW_CHARS_PER_REPLACEMENT)


CandidateTurnStatus = Literal["updated", "no_change", "blocked"]


class CandidateTurnDeclaration(StrictModel):
    """Editor-facing terminal declaration for one turn (ToolStrategy schema).

    Carries no edit content: replacements are staged one by one through the
    ``stage_replacement`` tool during the turn (validated immediately against
    the candidate snapshot). The controller merges this declaration with the
    staged batch into the internal :class:`CandidateTurnSubmission`.
    """

    status: CandidateTurnStatus
    # Required (no default) on purpose: round 3 failed because the editor
    # model omitted this optional field, it silently defaulted to False, and
    # a fully implemented plan was discarded as "no progress". A missing
    # field now fails validation and is repaired inside the agent run.
    plan_complete: bool = Field(
        description=(
            "Required every turn. true only when the ENTIRE edit plan is in "
            "the cumulative candidate after this turn; false while stages "
            "remain."
        )
    )
    summary: str = Field(default="", max_length=500)
    blocked_reason: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def _check_status_consistency(self) -> "CandidateTurnDeclaration":
        if self.status == "blocked" and not (self.blocked_reason or "").strip():
            raise ValueError("status='blocked' requires blocked_reason")
        if self.status == "blocked" and self.plan_complete:
            raise ValueError("status='blocked' cannot declare plan_complete")
        return self


class CandidateTurnSubmission(StrictModel):
    """Full per-turn proposal the controller assembles and applies.

    Program-internal since the staging protocol: built by the S3 controller
    from a validated :class:`CandidateTurnDeclaration` plus the replacements
    staged in the :class:`~agent.tools.EditorTurnSession`.
    """

    status: CandidateTurnStatus
    replacements: list[ExactReplacement] = Field(
        default_factory=list,
        max_length=MAX_EDIT_REPLACEMENTS_PER_TURN,
    )
    # Editor's declaration that the ENTIRE edit plan is now in the cumulative
    # candidate. While False, the turn is an intermediate stage: the
    # controller runs only the cheap local gates (boundary/syntax/diff
    # budget) and defers conformance + fixed tests to the completion turn.
    plan_complete: bool = False
    summary: str = Field(default="", max_length=500)
    blocked_reason: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def _check_status_consistency(self) -> "CandidateTurnSubmission":
        if self.status == "updated" and not self.replacements:
            raise ValueError("status='updated' requires a non-empty replacements list")
        if self.status in ("no_change", "blocked") and self.replacements:
            raise ValueError(f"status='{self.status}' must not carry replacements")
        if self.status == "blocked" and not (self.blocked_reason or "").strip():
            raise ValueError("status='blocked' requires blocked_reason")
        if self.status == "blocked" and self.plan_complete:
            raise ValueError("status='blocked' cannot declare plan_complete")
        return self


TransactionState = Literal["open", "prepared", "committed", "rejected", "rolled_back"]


class TransactionArtifact(StrictModel):
    """Durable record of one edit transaction (program-generated)."""

    transaction_id: str
    editor_turn: int
    base_revision: int
    before_sha256: str
    state: TransactionState
    payload_sha256: str | None = None
    after_sha256: str | None = None
    receipt_ref: str | None = None


class CandidateTurnReceipt(StrictModel):
    """Program-generated authoritative receipt for one terminal submission."""

    receipt_id: str
    trial_id: str
    candidate_id: str
    editor_turn: int
    transaction_id: str
    status: CandidateTurnStatus
    # Copied from the submission: whether the editor declared the whole plan
    # implemented (old receipts without the field default to False).
    plan_complete: bool = False
    payload_sha256: str
    base_revision: int
    result_revision: int
    before_sha256: str
    after_sha256: str
    summary: str = ""
    blocked_reason: str | None = None
    created_at: str


class FailureIssue(StrictModel):
    message: str = Field(max_length=1000)
    traceback_excerpt: str | None = Field(default=None, max_length=2000)


class FailurePacket(StrictModel):
    """Bounded failure input for the next editor turn."""

    failure_id: str
    stage: str
    candidate_revision: int
    current_file_sha256: str
    failure_fingerprint: str
    issues: list[FailureIssue] = Field(default_factory=list, max_length=8)
    validation_report_ref: str | None = None


class ConformanceFinding(StrictModel):
    kind: Literal[
        "missing_required_change",
        "unplanned_change",
        "boundary_violation",
        "safety_risk",
    ]
    message: str = Field(max_length=1000)


class CandidateConformanceDecision(StrictModel):
    """Single-verdict output of the read-only conformance agent."""

    verdict: Literal["pass", "fix", "reject"]
    findings: list[ConformanceFinding] = Field(default_factory=list)
    fix_guidance: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _pass_must_be_clean(self) -> "CandidateConformanceDecision":
        if self.verdict == "pass" and (self.findings or self.fix_guidance):
            raise ValueError("verdict='pass' requires empty findings and fix_guidance")
        return self


class ImplementationResult(StrictModel):
    """Program-generated identity of the frozen implementation (S3 output)."""

    schema_version: int = 1
    trial_id: str
    candidate_id: str
    base_commit: str
    candidate_revision: int
    frozen_file_sha256: str
    final_diff_path: str
    final_diff_sha256: str
    final_diff_summary_path: str
    validation_report_ref: str
    conformance_artifact_ref: str
    implementation_id: str


class S3Failure(StrictModel):
    """Structured S3 failure returned by the controller (maps to edit_failed)."""

    stage: str
    category: Literal[
        "workspace_conflict",
        "blocked",
        "no_progress",
        "turns_exhausted",
        "protocol_failure",
        "init_failed",
    ]
    message: str
    failure_packet_ref: str | None = None


# ===================================================================
# Round S6: verifier
# ===================================================================

class VerifierOutput(LenientModel):
    trial_id: str
    parent_trial_id: str
    comparison_full_path: str
    metrics_used: dict = Field(default_factory=dict)
    diagnosis: str
    observed_effect_summary: str
    likely_causal_interpretation: str
    limitations: list[str] = Field(default_factory=list)
    graph_node_diagnosis: str
    graph_edge_hypothesis: str
    graph_edge_change: str
    graph_edge_observed_effect_summary: str
    recommended_memory_notes: list[str] = Field(default_factory=list)


# ===================================================================
# Round S8 / bootstrap A8: memory
# ===================================================================

class MemoryIntentBlock(LenientModel):
    recommended_parent_trial_id: str
    recommended_next_change: str
    rationale: str
    expected_signal: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)
    backup_parent_trial_id: str | None = None


class OptimizationMemory(LenientModel):
    graph_revision: str
    updated_after_trial_id: str
    global_sota_trial_id: str
    goal_status: Literal["not_reached", "reached"]
    exploit_current_code: MemoryIntentBlock
    structural_exploration: MemoryIntentBlock
    recent_lessons: list[str] = Field(default_factory=list)
    avoid_next: list[str] = Field(default_factory=list)


# ===================================================================
# Round result (outer state machine)
# ===================================================================

RoundStatus = Literal[
    "succeeded",
    "direction_failed",
    "edit_failed",
    "evaluation_failed",
    "memory_update_failed",
]


class RoundResult(LenientModel):
    round_status: RoundStatus
    trial_id: str
    parent_trial_id: str | None = None
    finalized: bool = False
    comparison_full_path: str | None = None
    git_commit: str | None = None
    goal_reached: bool | None = None
    sota_updated: bool | None = None
    failure_summary: str | None = None


# ===================================================================
# Deterministic structured-output validation
# ===================================================================

def _strip_markdown_fences(text: str) -> str:
    """Remove a surrounding ```/```json markdown code fence, if present.

    Some models wrap their final JSON answer in a markdown code fence even
    when asked for raw JSON; this makes the text parseable again.
    """
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    first_newline = stripped.find("\n")
    if first_newline == -1:
        return stripped
    body = stripped[first_newline + 1 :]
    closing = body.rfind("```")
    if closing != -1:
        body = body[:closing]
    return body.strip()


def validate_structured_output(
    payload: Any,
    schema: type[BaseModel],
) -> tuple[BaseModel | None, str | None]:
    """Validate an agent's structured output against ``schema``.

    Accepts a Pydantic instance (already parsed by deepagents), a dict, or a
    JSON string (optionally wrapped in a markdown code fence). Returns
    ``(model, None)`` on success or ``(None, error)`` with a compact
    structured error message suitable for a repair prompt.
    """
    try:
        if isinstance(payload, schema):
            return payload, None
        if isinstance(payload, BaseModel):
            return schema.model_validate(payload.model_dump()), None
        if isinstance(payload, str):
            payload = json.loads(_strip_markdown_fences(payload))
        if isinstance(payload, dict):
            return schema.model_validate(payload), None
        return None, (
            f"structured output must be {schema.__name__}, "
            f"got {type(payload).__name__}"
        )
    except json.JSONDecodeError as exc:
        return None, f"structured output is not valid JSON: {exc}"
    except ValidationError as exc:
        errors = "; ".join(
            f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}"
            for err in exc.errors()[:10]
        )
        return None, f"{schema.__name__} validation failed: {errors}"
