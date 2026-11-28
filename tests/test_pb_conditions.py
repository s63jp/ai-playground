"""M-B5: pure tests for opt-in condition variation (rl/conditions.py, the env hook, DEF-12 path parameterisation).

No env construction and no MuJoCo model: the env changes are checked statically (source/AST) and through the
definitions only. The SIM-class proof that a v4 episode without the new keys is bit-identical to pre-M-B5 belongs to
a later SIM step (M-B6), not here. Run under the Phase B guard:
    python -m pytest -p tests.phase_b_guard tests/test_pb_conditions.py
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from playground.rl import conditions as cd
from playground.rl import continuation_policy as cp
from playground.rl import curriculum as cur
from playground.rl import pb_evidence as ev

ROOT = Path(__file__).resolve().parent.parent
JOINTS = ["left_shoulder", "left_elbow", "waist_yaw"]
DT = 0.02

# Fingerprints recorded at HEAD e814428 (before M-B5) from the ladder definitions.
EXPECTED_FINGERPRINTS = {
    "walking": "994cc5b16d34833a002e8c26f30ffe24247d6ee3521eef03b66e5bf89bfb9ab1",
    "m7_s1": "3859b850fd763f19a84e811cf335f424544d2dd977ed69d613873e124c99663f",
    "m7_s1_left_arm": "600c94b8a023057acd6218b2aa282681c95435f79c37fb40268b4e24d9607b9d",
    "m7_s1_right_arm": "16b222eb30733d8318c6b6b2d2f965d45210825434a434dc5b233b25e43fab1b",
    "m7_s1_head": "1358db889d21c38ee1594cc472b56f1268a19102c4e8d74c1e21d26237fbed48",
    "m7_s1_torso": "618ca76fc24ea7c50c42c958f954bc8bf91ad7e895b2b3997dd1ceee627bb86f",
    "m7_s1_left_leg": "b931717e6fea166b6d2390a1957df01adc8b82f8fd153a522427109bb377f0e4",
    "m7_s1_right_leg": "8d1cede651ebf42914d4ab7bf6baa0964efbf3dae1969f5095d6911d817add20",
    "m7_s1_all": "e4c3ae0cf2cf1216995f3f13b4a42c6c266536cc14376f5146d60edcad75d265",
}
EXPECTED_PHASES_SHA = "e99a71b029ac35568c4f524b9d3ab5d74643f5e0f19752c11fc730ee08ee2c0e"


# ------------------------------------------------------------------ definitions unchanged

def test_ladder_fingerprints_unchanged():
    got = {"walking": cp.ladder_fingerprint(cp.resolve_ladder("walking").stages),
           "m7_s1": cp.ladder_fingerprint(cp.resolve_ladder("m7_s1").stages)}
    for s in cur.M7_S1_STAGES[1:]:
        got[s.id] = cp.ladder_fingerprint(cp.resolve_ladder(cp.live_ladder_id(s.id)).stages)
    assert got == EXPECTED_FINGERPRINTS


def test_phase_dicts_unchanged_and_carry_no_new_keys():
    payload = [[s.id, s.phase] for s in cur.M7_S1_STAGES] + [[s.id, s.phase] for s in cur.DEFAULT_STAGES]
    sha = hashlib.sha256(json.dumps(payload, sort_keys=True, default=list).encode()).hexdigest()
    assert sha == EXPECTED_PHASES_SHA
    for s in list(cur.M7_S1_STAGES) + list(cur.DEFAULT_STAGES):
        assert "reset_perturbation" not in s.phase


# ------------------------------------------------------------------ perturbation specs and instances

SPEC = {"joint_offsets": {"left_shoulder": [-0.1, 0.1], "left_elbow": [0.0, 0.05]},
        "joint_velocities": {"left_elbow": [-0.2, 0.2]}, "xy": [-0.02, 0.02]}


def test_spec_validation():
    v = cd.validate_spec(SPEC, JOINTS)
    assert v["xy"] == (-0.02, 0.02) and v["joint_offsets"]["left_shoulder"] == (-0.1, 0.1)
    for bad in ({"yaw": [0, 1]}, {"joint_offsets": {"nope": [0, 1]}}, {"xy": [1, 0]},
                {"xy": [0, float("nan")]}, {"joint_offsets": [0, 1]}, "x"):
        with pytest.raises(cd.ConditionError):
            cd.validate_spec(bad, JOINTS)


def test_sampling_is_deterministic_and_within_ranges():
    spec = cd.validate_spec(SPEC, JOINTS)
    a, b = cd.sample_reset_perturbation(7, spec), cd.sample_reset_perturbation(7, spec)
    assert a == b
    assert a != cd.sample_reset_perturbation(8, spec)
    for j, (lo, hi) in spec["joint_offsets"].items():
        assert lo <= a["joint_offsets"][j] <= hi
    assert all(-0.02 <= x <= 0.02 for x in a["xy"])
    assert cd.validate_instance(a, JOINTS) == a
    assert cd.sample_reset_perturbation(1, {}) == {}


def test_descriptor_hook_is_deterministic():
    inst = cd.sample_reset_perturbation(3, cd.validate_spec(SPEC, JOINTS))
    desc = {"format": ev.DESCRIPTOR_FORMAT, "family": "cal", "set_id": "cal-x", "index": 0,
            "seed": ev.H("cal", "cal-x", 0), "reset_perturbation": inst, "command_plan": {},
            "disturbance_schedule": [], "distribution_spec_sha256": "a" * 64, "generator_sha256": "b" * 64}
    assert cd.instance_from_descriptor(desc, JOINTS) == inst
    assert ev.fingerprint(desc) == ev.fingerprint(json.loads(json.dumps(desc)))
    with pytest.raises(cd.ConditionError):
        cd.instance_from_descriptor({**desc, "family": "nope"}, JOINTS)
    with pytest.raises(cd.ConditionError):
        cd.instance_from_descriptor({**desc, "reset_perturbation": {"joint_offsets": {"x": 1.0}}}, JOINTS)


# ------------------------------------------------------------------ trajectory schedules

def test_schedule_maths():
    ramp = cd.segment_targets(cd.Segment("ramp", 10, 0.0, 0.5), DT)
    assert ramp[-1] == pytest.approx(0.5) and np.allclose(np.diff(ramp), 0.05)
    mj = cd.segment_targets(cd.Segment("min_jerk", 100, 0.0, 0.7), DT)
    assert mj[-1] == pytest.approx(0.7)
    assert abs(mj[-1] - mj[-2]) < 1e-4                        # zero end velocity (minimum jerk)
    assert np.all(np.diff(mj) >= -1e-12)                       # monotone
    sine = cd.segment_targets(cd.Segment("sine", 50, 0.1, amplitude=0.2, frequency=1.0), DT)
    assert sine[-1] == pytest.approx(0.1 + 0.2 * math.sin(2 * math.pi * 1.0 * 50 * DT), abs=1e-12)
    full = cd.schedule_targets([cd.Segment("hold", 5, 0.0), cd.Segment("ramp", 10, 0.0, 0.5),
                                cd.Segment("hold", 5, 0.5)], DT)
    assert len(full) == 20 and full[-1] == 0.5
    with pytest.raises(cd.ConditionError):
        cd.schedule_targets([cd.Segment("ramp", 5, 0.0, 0.5), cd.Segment("ramp", 5, 0.4, 0.6)], DT)
    assert cd.peak_velocity(ramp, DT, start=0.0) == pytest.approx(2.5)
    assert cd.check_velocity_bound(ramp, DT, bound=3.0, start=0.0)
    assert not cd.check_velocity_bound(ramp, DT, bound=2.0, start=0.0)
    for bad in (lambda: cd.Segment("spin", 5, 0.0), lambda: cd.Segment("ramp", 0, 0.0),
                lambda: cd.Segment("sine", 5, 0.0)):
        with pytest.raises(cd.ConditionError):
            bad()


# ------------------------------------------------------------------ env hook: static checks only

def _env_tree():
    return ast.parse((ROOT / "playground/rl/env.py").read_text(encoding="utf-8"))


def _method(tree, name):
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LocoEnv")
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)


def test_reset_applies_perturbation_only_when_opted_in():
    reset = _method(_env_tree(), "reset")
    calls = [n for n in ast.walk(reset) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "_apply_reset_perturbation"]
    assert len(calls) == 1
    guarded = [n for n in ast.walk(reset) if isinstance(n, ast.If) and any(c is calls[0] for c in ast.walk(n))]
    src = ast.unparse(guarded[-1].test)
    assert src == "self._condition is not None or self._reset_perturbation is not None"


def test_init_defaults_and_set_phase_is_non_cumulative():
    init_src = ast.unparse(_method(_env_tree(), "__init__"))
    assert "self._reset_perturbation = None" in init_src and "self._condition = None" in init_src
    sp = ast.unparse(_method(_env_tree(), "set_phase"))
    assert "if 'reset_perturbation' in phase:" in sp
    assert "self._reset_perturbation = None" in sp            # absent key clears it
    assert "requires contract version 4" in sp


def test_no_rotation_dof_written():
    src = ast.unparse(_method(_env_tree(), "_apply_reset_perturbation"))
    assert "aq + 3" not in src and "quat" not in src           # the root has only slide joints


# ------------------------------------------------------------------ DEF-12: probe path parameterisation (not run)

def _probe_module():
    spec = importlib.util.spec_from_file_location("m7_s1_probe_under_test", ROOT / "reports/m7_s1_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                               # module top level only; main() is not called
    return mod


def test_probe_p2_path_is_explicit(tmp_path):
    mod = _probe_module()
    f = tmp_path / "p2.json"
    f.write_text("{}")
    assert mod.resolve_p2_path(["--p2", str(f)], {}) == f
    assert mod.resolve_p2_path([], {"AIPG_P2_PATH": str(f)}) == f
    with pytest.raises(SystemExit):
        mod.resolve_p2_path(["--p2", str(tmp_path / "missing.json")], {})
    with pytest.raises(SystemExit):
        mod.resolve_p2_path(["--p2"], {})


# ------------------------------------------------------------------ M-B6.3: assist exemption (static checks only)

def test_assist_exempt_is_opt_in_and_non_cumulative():
    tree = _env_tree()
    assert "self._assist_exempt = frozenset()" in ast.unparse(_method(tree, "__init__"))
    sp = ast.unparse(_method(tree, "set_phase"))
    assert "if 'assist_exempt' in phase:" in sp and sp.count("self._assist_exempt = frozenset()") == 1
    step = ast.unparse(_method(tree, "step"))
    loop = step[step.index("if self.upright_assist > 0.0:"):]
    assert "if name in self._assist_exempt:" in loop and "continue" in loop.split("_assist_exempt:")[1][:40]
