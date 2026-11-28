"""M-B10.1: pure tests for the bounded (kernel) forms of the Phase B isolation terms (owner decision on M-B9.6, R1):
posture_hold_k, root_anchor_k, action_d2_k. No env construction, no MuJoCo model, no training.
Run under the Phase B guard:  python -m pytest -p tests.phase_b_guard tests/test_pb_kernel_rewards.py
"""
from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from playground.rl import curriculum as cur
from playground.rl.rewards import (
    COMPONENT_KEYS,
    DEFAULTS,
    KERNEL_SCALE_KEYS,
    LIMB_GROUPS,
    MeasuredStep,
    compute_reward,
    kernel_bonus,
)

KERNEL = ("posture_hold_k", "root_anchor_k", "action_d2_k")
LEFT_ARM_ON = {"mask": (1, 0, 0, 0), "limb_targets": [0.0] * 15, "com_shift": (0.0, 0.0),
               "waypoint": (0.0, 0.0, 0.0), "stop": 0, "limb_group": "left_arm"}
Q = np.linspace(-0.7, 0.7, 15)
OFF = np.array([0.03, -0.04])
A0, A1, A2 = (np.full(15, 0.1), np.full(15, -0.2), np.full(15, 0.3))


def _ms(**kw):
    base = {"position_before": np.zeros(3), "position_after": np.zeros(3), "velocity": np.zeros(3), "up_z": 1.0,
            "effort_j": 0.0, "window_s": 0.2, "fell": False, "up_z_window": [1.0, 1.0],
            "target_velocity": (0.0, 0.0, 0.0)}
    base.update(kw)
    return MeasuredStep(**base)


def _full(**kw):
    return _ms(commands=dict(LEFT_ARM_ON), joint_pos_rad=Q, root_offset_xy=OFF, **kw)


# ------------------------------------------------------------------ registration and identity

def test_kernel_components_registered_default_off_with_unit_scales():
    for k in KERNEL:
        assert k in COMPONENT_KEYS and DEFAULTS[k] == 0.0
    for k in KERNEL_SCALE_KEYS:
        assert DEFAULTS[k] == 1.0 and k not in COMPONENT_KEYS


def test_defaults_leave_every_other_term_and_the_total_bit_identical():
    coeffs = {"limb_tracking": 2.0, "posture_hold": 0.19, "root_anchor": 10.0, "action_d2": 5.0}
    t, c = compute_reward(_full(), A2, A1, coeffs, prev2_action=A0)
    assert all(c[k] == 0.0 for k in KERNEL)
    assert t == pytest.approx(sum(v for k, v in c.items() if k not in KERNEL), abs=0)
    # the ratified v2 quadratic values are unchanged by the refactor
    others = [j for j in range(15) if j not in LIMB_GROUPS["left_arm"]]
    d2 = A2 - 2 * A1 + A0
    assert c["posture_hold"] == -0.19 * float(np.mean(Q[others] ** 2))
    assert c["root_anchor"] == -10.0 * float(OFF @ OFF)
    assert c["action_d2"] == -5.0 * float(d2 @ d2)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
def test_scales_must_be_finite_and_positive(bad):
    for k in KERNEL_SCALE_KEYS:
        with pytest.raises(ValueError):
            compute_reward(_ms(), np.zeros(15), np.zeros(15), {k: bad})


# ------------------------------------------------------------------ exact math

def test_exact_kernel_values():
    co = {"posture_hold_k": 0.3, "posture_hold_k_scale": 0.05, "root_anchor_k": 0.2, "root_anchor_k_scale": 0.01,
          "action_d2_k": 0.4, "action_d2_k_scale": 2.0}
    _, c = compute_reward(_full(), A2, A1, co, prev2_action=A0)
    others = [j for j in range(15) if j not in LIMB_GROUPS["left_arm"]]
    d2 = A2 - 2 * A1 + A0
    assert c["posture_hold_k"] == pytest.approx(0.3 * math.exp(-float(np.mean(Q[others] ** 2)) / 0.05), rel=1e-12)
    assert c["root_anchor_k"] == pytest.approx(0.2 * math.exp(-float(OFF @ OFF) / 0.01), rel=1e-12)
    assert c["action_d2_k"] == pytest.approx(0.4 * math.exp(-float(d2 @ d2) / 2.0), rel=1e-12)


def test_kernel_is_bounded_in_zero_to_w_and_monotone():
    w, s = 0.25, 0.1
    xs = [0.0, 1e-6, 0.05, 0.1, 1.0, 10.0, 1e6]
    vals = [kernel_bonus(x, w, s) for x in xs]
    assert vals[0] == w
    assert all(0.0 <= v <= w for v in vals)
    assert all(a >= b for a, b in pairwise(vals))
    assert kernel_bonus(1e6, w, s) == 0.0          # far from target: no bonus, never a penalty


def test_per_step_total_cannot_go_negative_through_kernel_terms_however_large_the_deviation():
    """The property run 2 lacked: with only the kernel forms on, wild actions and a far-drifted root cost no more
    than losing the bonus, so the per-step total stays at the positive base terms."""
    co = {"posture_hold_k": 0.3, "root_anchor_k": 0.3, "action_d2_k": 0.3}
    m = _ms(commands=dict(LEFT_ARM_ON), joint_pos_rad=np.full(15, 3.0), root_offset_xy=np.array([50.0, 50.0]))
    big = np.ones(15)
    _, c = compute_reward(m, big, -big, co, prev2_action=big)
    assert all(0.0 <= c[k] <= 0.3 for k in KERNEL)
    base = c["alive"] + c["upright"] + c["velocity_tracking"]
    assert sum(c[k] for k in KERNEL) >= 0.0 and base > 0.0


# ------------------------------------------------------------------ gates (gated ⇒ 0, never w)

@pytest.mark.parametrize("case", ["mask_off", "missing_measurement", "zero_weight"])
def test_gates_give_zero_not_the_full_bonus(case):
    co = {"posture_hold_k": 0.3, "root_anchor_k": 0.3, "action_d2_k": 0.3}
    cmd = dict(LEFT_ARM_ON)
    kw = {"joint_pos_rad": Q, "root_offset_xy": OFF}
    prev2 = A0
    if case == "mask_off":
        cmd["mask"] = (0, 0, 0, 0)
    elif case == "missing_measurement":
        kw, prev2 = {}, None
    else:
        co = {k: 0.0 for k in co}
    _, c = compute_reward(_ms(commands=cmd, **kw), A2, A1, co, prev2_action=prev2)
    assert all(c[k] == 0.0 for k in KERNEL), c


def test_posture_kernel_gated_when_the_group_covers_every_joint():
    cmd = dict(LEFT_ARM_ON, limb_group="all")
    _, c = compute_reward(_ms(commands=cmd, joint_pos_rad=Q), A2, A1, {"posture_hold_k": 0.3})
    assert c["posture_hold_k"] == 0.0


def test_posture_kernel_ignores_the_commanded_joints():
    co = {"posture_hold_k": 0.3, "posture_hold_k_scale": 0.05}
    q2 = Q.copy()
    q2[[1, 2]] = [1.3, -1.1]
    _, c1 = compute_reward(_ms(commands=dict(LEFT_ARM_ON), joint_pos_rad=Q), A2, A1, co)
    _, c2 = compute_reward(_ms(commands=dict(LEFT_ARM_ON), joint_pos_rad=q2), A2, A1, co)
    assert c1["posture_hold_k"] == c2["posture_hold_k"]


# ------------------------------------------------------------------ ladder v3 (M-B10.3) uses them on the arm stages

def test_m7_pb_v3_arm_stages_use_the_kernel_forms_and_their_values_are_valid():
    for s in cur.M7_PB_STAGES:
        co = s.phase.get("reward_coeffs", {})
        if s.id in ("pb1_left_arm", "pb1_right_arm"):
            assert set(KERNEL) | set(KERNEL_SCALE_KEYS) <= set(co), s.id
            compute_reward(_ms(), np.zeros(15), np.zeros(15), co)        # validates keys and scales
        else:
            assert not set(co) & (set(KERNEL) | set(KERNEL_SCALE_KEYS)), s.id
    assert cur.M7_PB_LAUNCH_AUTHORISED is False and cur.M7_S1_LAUNCH_AUTHORISED is False


def test_v3_bonus_per_step_is_bounded_by_the_sum_of_the_ratified_weights():
    co = dict(next(s for s in cur.M7_PB_STAGES if s.id == "pb1_left_arm").phase["reward_coeffs"])
    _, c = compute_reward(_full(), A2, A1, co, prev2_action=A0)
    assert 0.0 <= sum(c[k] for k in KERNEL) <= co["posture_hold_k"] + co["root_anchor_k"] + co["action_d2_k"]
    assert all(c[k] == 0.0 for k in ("posture_hold", "root_anchor", "action_d2"))
