"""M-B9.1: pure tests for the Phase B isolation reward components (option A: posture_hold, root_anchor, action_d2)
and the exploration schedule (option B: log_std_max_schedule). No env construction, no MuJoCo model, no training.
Run under the Phase B guard:  python -m pytest -p tests.phase_b_guard tests/test_pb_isolation_rewards.py
"""
from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest

from playground.rl import continuation_policy as cp
from playground.rl import curriculum as cur
from playground.rl import env as rl_env
from playground.rl import ppo
from playground.rl.rewards import (
    COMPONENT_KEYS,
    DEFAULTS,
    LIMB_GROUPS,
    MeasuredStep,
    compute_reward,
)

NEW = ("posture_hold", "root_anchor", "action_d2")
LEFT_ARM_ON = {"mask": (1, 0, 0, 0), "limb_targets": [0.0] * 15, "com_shift": (0.0, 0.0),
               "waypoint": (0.0, 0.0, 0.0), "stop": 0, "limb_group": "left_arm"}


def _ms(**kw):
    base = {"position_before": np.zeros(3), "position_after": np.zeros(3), "velocity": np.zeros(3), "up_z": 1.0,
            "effort_j": 0.0, "window_s": 0.2, "fell": False, "up_z_window": [1.0, 1.0],
            "target_velocity": (0.0, 0.0, 0.0)}
    base.update(kw)
    return MeasuredStep(**base)


Q = np.linspace(-0.7, 0.7, 15)            # measured angles, rad
OFF = np.array([0.03, -0.04])             # root offset, m
A0, A1, A2 = (np.full(15, 0.1), np.full(15, -0.2), np.full(15, 0.3))   # a_{t-2}, a_{t-1}, a_t


# ------------------------------------------------------------------ defaults and identity

def test_new_components_registered_and_default_zero():
    for k in NEW:
        assert DEFAULTS[k] == 0.0
        assert k in COMPONENT_KEYS


def test_defaults_leave_every_existing_term_and_total_bit_identical():
    """With default coefficients the new fields change nothing: same total, same historical components."""
    old = _ms(commands=dict(LEFT_ARM_ON), joint_pos_norm=np.zeros(15))
    new = _ms(commands=dict(LEFT_ARM_ON), joint_pos_norm=np.zeros(15), joint_pos_rad=Q, root_offset_xy=OFF)
    coeffs = {"limb_tracking": 2.0}
    t_old, c_old = compute_reward(old, A2, A1, coeffs)
    t_new, c_new = compute_reward(new, A2, A1, coeffs, prev2_action=A0)
    assert t_new == t_old
    for k in COMPONENT_KEYS:
        assert c_new[k] == c_old[k]
    assert all(c_new[k] == 0.0 for k in NEW)


def test_unknown_coefficients_still_refused():
    with pytest.raises(ValueError):
        compute_reward(_ms(), np.zeros(15), np.zeros(15), {"posture_hold_typo": 1.0})


# ------------------------------------------------------------------ exact math and gates

def test_posture_hold_exact_math_over_the_uncommanded_joints():
    m = _ms(commands=dict(LEFT_ARM_ON), joint_pos_rad=Q)
    _, c = compute_reward(m, np.zeros(15), np.zeros(15), {"posture_hold": 3.0})
    others = [j for j in range(15) if j not in LIMB_GROUPS["left_arm"]]
    assert len(others) == 13 and 1 not in others and 2 not in others
    assert c["posture_hold"] == pytest.approx(-3.0 * float(np.mean(Q[others] ** 2)), abs=1e-15)
    # the commanded joints do not count: moving them leaves the term unchanged
    q2 = Q.copy()
    q2[[1, 2]] = [1.3, -1.1]
    _, c2 = compute_reward(_ms(commands=dict(LEFT_ARM_ON), joint_pos_rad=q2), np.zeros(15), np.zeros(15),
                           {"posture_hold": 3.0})
    assert c2["posture_hold"] == c["posture_hold"]


@pytest.mark.parametrize("case", ["mask_off", "no_angles", "group_all", "zero_coeff"])
def test_posture_hold_gates(case):
    cmd = dict(LEFT_ARM_ON)
    kw = {"joint_pos_rad": Q}
    w = 3.0
    if case == "mask_off":
        cmd["mask"] = (0, 0, 0, 0)
    elif case == "no_angles":
        kw = {}
    elif case == "group_all":
        cmd["limb_group"] = "all"
    else:
        w = 0.0
    _, c = compute_reward(_ms(commands=cmd, **kw), np.zeros(15), np.zeros(15), {"posture_hold": w})
    assert c["posture_hold"] == 0.0


def test_root_anchor_exact_math_and_gates():
    _, c = compute_reward(_ms(commands=dict(LEFT_ARM_ON), root_offset_xy=OFF), np.zeros(15), np.zeros(15),
                          {"root_anchor": 5.0})
    assert c["root_anchor"] == pytest.approx(-5.0 * float(OFF @ OFF), abs=1e-15)
    off_cmd = dict(LEFT_ARM_ON, mask=(0, 0, 0, 0))
    _, c0 = compute_reward(_ms(commands=off_cmd, root_offset_xy=OFF), np.zeros(15), np.zeros(15),
                           {"root_anchor": 5.0})
    _, c1 = compute_reward(_ms(commands=dict(LEFT_ARM_ON)), np.zeros(15), np.zeros(15), {"root_anchor": 5.0})
    assert c0["root_anchor"] == 0.0 and c1["root_anchor"] == 0.0


def test_action_d2_exact_math_and_gates():
    m = _ms(commands=dict(LEFT_ARM_ON))
    _, c = compute_reward(m, A2, A1, {"action_d2": 0.5}, prev2_action=A0)
    d2 = A2 - 2 * A1 + A0
    assert c["action_d2"] == pytest.approx(-0.5 * float(d2 @ d2), abs=1e-12)
    # no a_{t-2} (an episode's first two decisions) or mask off => 0
    _, c_none = compute_reward(m, A2, A1, {"action_d2": 0.5})
    _, c_off = compute_reward(_ms(), A2, A1, {"action_d2": 0.5}, prev2_action=A0)
    assert c_none["action_d2"] == 0.0 and c_off["action_d2"] == 0.0
    # a constant-velocity action ramp has zero second difference
    _, c_lin = compute_reward(m, np.full(15, 0.3), np.full(15, 0.2), {"action_d2": 0.5},
                              prev2_action=np.full(15, 0.1))
    assert c_lin["action_d2"] == pytest.approx(0.0, abs=1e-15)


def test_env_step_wires_the_measured_fields_and_a_t_minus_2():
    """Static: LocoEnv.step passes measured angles, the root offset from the episode start and a_{t-2}; reset
    clears a_{t-2}. (Behaviour on the real env is exercised by the M-B9.2 SIM probe, not here.)"""
    step = inspect.getsource(rl_env.LocoEnv.step)
    reset = inspect.getsource(rl_env.LocoEnv.reset)
    assert "joint_pos_rad=jpos_rad" in step and "root_offset_xy=root_off" in step
    assert "prev2_action=self.prev2_action" in step
    assert 'self._metrics.get("start_position")' in step
    assert "self.prev2_action = None" in reset


# ------------------------------------------------------------------ m7_pb ladder v3 (M-B10.3)

RATIFIED = {"limb_tracking": 2.0,
            "posture_hold_k": 0.28, "posture_hold_k_scale": 0.58,
            "root_anchor_k": 0.29, "root_anchor_k_scale": 0.014,
            "action_d2_k": 0.28, "action_d2_k_scale": 0.025}


def test_m7_pb_ladder_v3_carries_exactly_the_ratified_coefficients():
    """Ratified 2026-11-28 (M-B10.2): the two arm stages carry exactly the bounded kernel terms (the v2 quadratics
    are off); the blocked leg stages keep limb_tracking only. v1 ecbf4e6bb4e9, v2 01dc32c758b9 (M-B9.2b);
    v3 is pinned here so any later change is a deliberate re-pin."""
    by_id = {s.id: s for s in cur.M7_PB_STAGES}
    for sid in ("pb1_left_arm", "pb1_right_arm"):
        assert by_id[sid].phase["reward_coeffs"] == RATIFIED, sid
        assert not set(by_id[sid].phase["reward_coeffs"]) & set(NEW), sid
    for sid in ("pb1_left_leg", "pb1_right_leg"):
        assert by_id[sid].phase["reward_coeffs"] == {"limb_tracking": 2.0}, sid
        assert by_id[sid].env_ready is False
    assert cp.ladder_fingerprint(cp.resolve_ladder("m7_pb").stages).startswith("22bb8d82a6a4")
    assert cur.M7_PB_LAUNCH_AUTHORISED is False and cur.M7_S1_LAUNCH_AUTHORISED is False


def test_ratified_coefficients_are_known_reward_keys():
    for k in RATIFIED:
        assert k in DEFAULTS


# ------------------------------------------------------------------ option B: exploration schedule

def test_schedule_parsing_forms_and_validation():
    assert ppo.parse_log_std_schedule(None) is None
    assert ppo.parse_log_std_schedule("0:0.0,1000000:-1.0") == ((0, 0.0), (1_000_000, -1.0))
    assert ppo.parse_log_std_schedule([[0, 0.0], [10, -1.0]]) == ((0, 0.0), (10, -1.0))
    for bad in ("0:0.0,0:-1.0", "5:0.0,3:-1.0", "-1:0.0", "x:y", [[0, math.inf]]):
        with pytest.raises(ppo.PPOError):
            ppo.parse_log_std_schedule(bad)


def test_ceiling_is_piecewise_linear_and_flat_outside():
    s = ((100, 0.0), (300, -1.0), (500, -1.5))
    assert ppo.log_std_ceiling(None, 50) is None
    assert ppo.log_std_ceiling(s, 0) == 0.0
    assert ppo.log_std_ceiling(s, 200) == pytest.approx(-0.5)
    assert ppo.log_std_ceiling(s, 400) == pytest.approx(-1.25)
    assert ppo.log_std_ceiling(s, 10_000) == -1.5


def test_config_serialisation_unchanged_without_a_schedule_and_round_trips_with_one():
    plain = ppo.PPOConfig()
    assert "log_std_max_schedule" not in plain.as_dict()
    sched = ppo.PPOConfig(log_std_max_schedule="0:0.0,1000:-1.0")
    d = sched.as_dict()
    assert d["log_std_max_schedule"] == [[0, 0.0], [1000, -1.0]]
    back = ppo.PPOConfig(**{k: (tuple(v) if k == "hidden" else v) for k, v in d.items()})
    assert back.log_std_max_schedule == ((0, 0.0), (1000, -1.0))
    assert ppo.PPOConfig.from_rl_cfg({"ppo": {"log_std_max_schedule": [[0, -0.5]]}}).log_std_max_schedule \
        == ((0, -0.5),)


def test_trainer_applies_the_ceiling_and_projects_the_parameter():
    actor = ppo.TanhGaussianActor(4, 3, hidden=(8,), seed=1, log_std_init=0.5)
    stub = SimpleNamespace(cfg=ppo.PPOConfig(log_std_max_schedule="0:0.0,1000:-1.0"), actor=actor,
                           total_valid_steps=500)
    c = ppo.PPOTrainer._apply_log_std_schedule(stub)
    assert c == pytest.approx(-0.5)
    assert actor.log_std_max == pytest.approx(-0.5)
    assert float(actor.log_std.detach().max()) == pytest.approx(-0.5)   # projected down from 0.5
    # no schedule: nothing changes
    actor2 = ppo.TanhGaussianActor(4, 3, hidden=(8,), seed=1, log_std_init=0.5)
    stub2 = SimpleNamespace(cfg=ppo.PPOConfig(), actor=actor2, total_valid_steps=500)
    assert ppo.PPOTrainer._apply_log_std_schedule(stub2) is None
    assert actor2.log_std_max == 2.0 and float(actor2.log_std.detach().max()) == pytest.approx(0.5)
