"""Public compatibility API for the compiled candidate transaction engine.

Install the platform wheel in ``wheels/`` before importing this module.
The implementation is provided by ``rescue_core._workspace``.
"""
from __future__ import annotations

try:
    from rescue_core._workspace import (
        CandidateWorkspace,
        OperationRejected,
        ProtocolConflict,
        WorkspaceConflict,
        WorkspaceError,
        apply_exact_replacements,
        canonical_payload_sha256,
        compute_implementation_id,
        sha256_of_bytes,
    )
except ModuleNotFoundError as exc:
    if exc.name in {"rescue_core", "rescue_core._workspace"}:
        raise ModuleNotFoundError(
            "The native rescue-core package is not installed. Install the wheel "
            "matching your operating system and Python version from wheels/."
        ) from exc
    raise

__all__ = [
    "CandidateWorkspace", "OperationRejected", "ProtocolConflict", "WorkspaceConflict",
    "WorkspaceError", "apply_exact_replacements", "canonical_payload_sha256",
    "compute_implementation_id", "sha256_of_bytes",
]
