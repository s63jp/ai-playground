"""Regression guards for the protected parts of the project. Read-only: nothing here trains or writes.

These tests exist so that a later change cannot quietly open the S1 launch gate, rewrite the
protected baselines, reorder the default curriculum, or route new code through the legacy
`attach()` path that design decision D1 forbids.
"""
import hashlib
import json
from pathlib import Path

import pytest

from playground.rl import curriculum as cur

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "baselines"


def test_the_s1_launch_authorisation_is_still_closed():
    assert cur.M7_S1_LAUNCH_AUTHORISED is False
    reason = cur.m7_s1_launch_block_reason()
    assert reason and "not authorised" in reason


def test_the_default_curriculum_is_unchanged():
    assert [s.id for s in cur.DEFAULT_STAGES] == [
        "standing", "controlled", "sustained", "disturbance", "terrain", "navigation"]
    assert [s.env_ready for s in cur.DEFAULT_STAGES] == [True, True, True, False, False, False]


def test_the_s1_ladder_order_is_unchanged():
    assert [s.id for s in cur.M7_S1_STAGES] == [
        "standing", "m7_s1_left_arm", "m7_s1_right_arm", "m7_s1_head",
        "m7_s1_torso", "m7_s1_left_leg", "m7_s1_right_leg", "m7_s1_all"]


def test_every_protected_baseline_file_still_matches_its_manifest_hash():
    manifest = json.loads((BASELINES / "manifest.json").read_text(encoding="utf-8"))
    checked = 0
    for name, entry in manifest["brains"].items():
        for f in entry.get("files", []):
            path = BASELINES / f["path"]
            assert path.is_file(), f"baseline file missing: {f['path']}"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == f["sha256"], f"baseline file changed: {f['path']}"
            checked += 1
    assert checked > 0


def test_no_new_code_calls_the_legacy_attach_path():
    """D1: unified-path code must never mutate a registered artefact through ml.registry.attach()."""
    new_modules = [
        ROOT / "playground" / "brains" / "evaluations.py",
        ROOT / "playground" / "brains" / "hook.py",
        ROOT / "playground" / "rl" / "gated_training.py",
        ROOT / "playground" / "rl" / "retention.py",
        ROOT / "playground" / "rl" / "capability_gates.py",
    ]
    import ast
    for path in new_modules:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "attach"]
        assert not calls, f"{path.name} calls attach()"


def test_an_ungated_trainer_exists_only_on_an_ungated_test_ladder(test_two_stage_ladder):
    """Phase A: a trainer built without a gate keeps its defaults (no gate field, no gate events) on an
    ungated TEST ladder, and is refused outright on the production S1 ladder (no budget-only progression)."""
    from playground.rl.ppo import (
        Critic,
        PPOConfig,
        PPOError,
        PPOTrainer,
        TanhGaussianActor,
    )
    actor = TanhGaussianActor(68, 14, hidden=(8, 8), seed=1)
    critic = Critic(68, hidden=(8, 8), seed=1)
    t = PPOTrainer(None, actor, critic, PPOConfig(hidden=(8, 8)), seed=0, total_steps=1,
                   curriculum=cur.Curriculum(None, stages=list(test_two_stage_ladder.stages)))
    assert t.gate is None and t.gate_events == []
    assert t._next_gate_at == 0
    with pytest.raises(PPOError, match="R_GATES_REQUIRED"):
        PPOTrainer(None, actor, critic, PPOConfig(hidden=(8, 8)), seed=0, total_steps=1,
                   curriculum=cur.Curriculum(None, stages=list(cur.M7_S1_STAGES)))


def test_the_capability_plan_still_blocks_stages_three_to_six():
    from playground.rl import capability_gates as cg
    blocked = [s.id for s in cg.CAPABILITY_LADDER if s.gate is None]
    assert blocked == ["balance_shift", "coordinated_standing", "recovery", "walking"]
