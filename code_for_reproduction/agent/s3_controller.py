"""Public compatibility API for the compiled S3 candidate-edit controller.

Role definitions and registered tools remain in the public Python project.
The deterministic controller is provided by the platform rescue-core wheel.
"""
from __future__ import annotations

try:
    from rescue_core._editor_controller import (
        ConformanceInvoker,
        EditorInvoker,
        S3Controller,
        S3Gates,
        mark_candidate_finalized,
        run_candidate_edit_stage,
    )
except ModuleNotFoundError as exc:
    if exc.name in {"rescue_core", "rescue_core._editor_controller"}:
        raise ModuleNotFoundError(
            "The native rescue-core controller is not installed. Install the "
            "wheel matching your operating system and Python version from wheels/."
        ) from exc
    raise

__all__ = [
    "ConformanceInvoker", "EditorInvoker", "S3Controller", "S3Gates",
    "mark_candidate_finalized", "run_candidate_edit_stage",
]
