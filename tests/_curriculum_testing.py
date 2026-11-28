"""Phase A test support: test-only ladders, curriculum identities and legacy checkpoints.

Nothing here is production code. The ladders exist only when a test requests one of the explicit
fixtures in tests/conftest.py, which registers it in `rl.continuation_policy.TEST_LADDERS` for that test.

    ZERO_TEST_LADDER        'zero_test'       one zero-target standing stage, no gates (no progression)
    TWO_STAGE_TEST_LADDER   'test_two_stage'  two zero-target stages, no gates: lets a test exercise
                                              budget-driven stage transitions without any production ladder
    LOCOMOTION_TEST_LADDER  'test_locomotion' one stage with a forward target velocity: refused by the
                                              locomotion rule unless capability evidence is injected

`write_legacy_checkpoint` produces a LEGACY checkpoint (no curriculum identity) with a valid content hash,
exactly the shape of a checkpoint written before Phase A, so refusal paths can be tested without any
bypass in the production writer.
"""
from __future__ import annotations

import json
from pathlib import Path

from playground.rl import continuation_policy as cp
from playground.rl.curriculum import Stage

ZERO_TARGET_LADDER_ID = "zero_test"
TWO_STAGE_LADDER_ID = "test_two_stage"
LOCOMOTION_LADDER_ID = "test_locomotion"

CAPABILITY_C1_TO_C5 = frozenset({"limb_control", "head_trunk", "balance_shift", "coordinated_standing",
                                 "recovery"})


def _zero_phase(assist: float = 0.6) -> dict:
    return {"gravity_scale": 1.0, "upright_assist": assist, "max_steps": 400,
            "target_velocity": [0.0, 0.0, 0.0]}


ZERO_TEST_LADDER = cp.LadderSpec(
    ZERO_TARGET_LADDER_ID,
    (Stage("standing", "Zero-target test stage", "test only", 400, _zero_phase(), True),),
    gates_required=False, test_only=True)

TWO_STAGE_TEST_LADDER = cp.LadderSpec(
    TWO_STAGE_LADDER_ID,
    (Stage("standing", "Zero-target test stage", "test only", 400, _zero_phase(), True),
     Stage("test_hold", "Second zero-target test stage", "test only", 400, _zero_phase(0.3), True)),
    gates_required=False, test_only=True)

LOCOMOTION_TEST_LADDER = cp.LadderSpec(
    LOCOMOTION_LADDER_ID,
    (Stage("test_walk", "Test-only forward movement", "test only", 400,
           {"gravity_scale": 1.0, "upright_assist": 0.3, "max_steps": 400,
            "target_velocity": [0.0, 0.25, 0.0]}, True),),
    gates_required=False, test_only=True)


def register_test_ladder(monkeypatch, spec: cp.LadderSpec) -> cp.LadderSpec:
    """Register a test ladder for the current test only (monkeypatch undoes it)."""
    monkeypatch.setitem(cp.TEST_LADDERS, spec.id, spec)
    return spec


def identity(ladder_id: str = ZERO_TARGET_LADDER_ID, index: int = 0, gate_evidence=None) -> dict:
    """A curriculum identity for a test checkpoint. The ladder must be registered (or production)."""
    return cp.make_identity(cp.resolve_ladder(ladder_id), index, gate_evidence)


def write_legacy_checkpoint(path) -> Path:
    """Turn a checkpoint written by the production writer into a LEGACY one: remove the curriculum
    identity and re-seal the content hash, exactly as a pre-Phase-A checkpoint looks on disk."""
    from playground.rl.checkpoint import _hash
    p = Path(path)
    body = json.loads(p.read_text(encoding="utf-8"))
    body["meta"].pop(cp.IDENTITY_KEY, None)
    body["content_sha256"] = _hash({k: v for k, v in body.items() if k != "content_sha256"})
    p.write_text(json.dumps(body), encoding="utf-8")
    return p


def rewrite_identity(path, **changes) -> Path:
    """Change fields of a checkpoint's identity and re-seal it (for version / stage mismatch tests)."""
    from playground.rl.checkpoint import _hash
    p = Path(path)
    body = json.loads(p.read_text(encoding="utf-8"))
    body["meta"][cp.IDENTITY_KEY].update(changes)
    body["content_sha256"] = _hash({k: v for k, v in body.items() if k != "content_sha256"})
    p.write_text(json.dumps(body), encoding="utf-8")
    return p


def tree_snapshot(root) -> dict:
    """{relative path: (size, mtime_ns)} of every file and folder under root (empty when absent)."""
    root = Path(root)
    if not root.exists():
        return {}
    out = {}
    for p in sorted(root.rglob("*")):
        st = p.stat()
        out[p.relative_to(root).as_posix()] = ("dir" if p.is_dir() else st.st_size, st.st_mtime_ns)
    return out
