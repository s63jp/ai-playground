"""Unified brain registry — milestone 1: READ-ONLY discovery, validation and index.

One logical registry for every brain type (ML networks, RL checkpoints, and
later the .aipg portable format). Existing artefacts stay where they are, in
their native formats and stores; the registry only adds a write-once manifest
per brain that names the brain type and points at the real artefact.

Layout (under <experiments>/brains/):
    manifests/<brain_id>.json   one write-once manifest per registered brain
    index.json                  DERIVED; rebuilt from manifests, never authoritative

This milestone reads and verifies. It never writes a manifest, never writes a
brain artefact, and creates no directories unless `write_index()` is asked to
write `index.json`. See docs/PROJECT_REVIEW_2026-11-20.md.
"""
from .lock import RegistryLock, RegistryLockError  # noqa: F401
from .writer import register_brain  # noqa: F401
from .load import load_brain  # noqa: F401
from .resume import resume_rl_brain, continue_fork_rl_brain  # noqa: F401
from .transfer_fork import transfer_rl_brain  # noqa: F401
from .aipg import export_brain, import_brain  # noqa: F401
from .evaluations import record_evaluation, list_evaluations, compare_evaluations  # noqa: F401
from .registry import (  # noqa: F401
    BrainRegistry,
    default_root,
    INDEX_FORMAT,
    MANIFEST_FORMAT,
    STATUS_OK,
    STATUS_MISSING,
    STATUS_MISMATCH,
    STATUS_INVALID,
    STATUS_UNSUPPORTED,
    STATUS_UNKNOWN_TYPE,
)
