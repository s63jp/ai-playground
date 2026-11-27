"""M-B2: pure synthetic tests for playground/rl/capability_metrics.py (gate matrix rev 3, section 1).

Synthetic arrays only: no env, no MuJoCo model, no torch. Run under the Phase B guard:
    python -m pytest -p tests.phase_b_guard tests/test_capability_metrics.py
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from playground.rl import capability_metrics as cm

DT = cm.sampling_interval(10, 0.002)


def test_sampling_interval_matches_contract_v4():
    assert DT == pytest.approx(0.02)
    with pytest.raises(ValueError):
        cm.sampling_interval(0, 0.002)


# ---------------------------------------------------------------- jerk vs acceleration on polynomials

def test_cubic_has_constant_jerk_and_quadratic_has_zero_jerk():
    t = np.arange(60) * DT
    cubic = 2.0 * t ** 3 - t ** 2 + 0.5 * t
    quad = 3.0 * t ** 2 + t
    j_c = cm.jerk(cubic, DT)[3:, 0]
    assert np.allclose(j_c, 12.0, atol=1e-6)            # d3/dt3 (2 t^3) = 12
    assert np.allclose(cm.jerk(quad, DT)[3:, 0], 0.0, atol=1e-6)
    assert np.allclose(cm.acceleration(quad, DT)[2:, 0], 6.0, atol=1e-6)
    s = cm.smoothness(cubic, np.zeros_like(cubic), DT)
    assert s.jerk_rms[0] == pytest.approx(12.0, rel=1e-6)
    assert s.acceleration_rms[0] > 0                    # M5b is a different quantity from M5a


def test_differences_never_cross_episode_boundaries():
    q = np.concatenate([np.zeros(5), np.full(5, 100.0)])
    valid = np.ones(10, dtype=bool); valid[5] = False   # boundary sample is not usable
    v = cm.velocity(q, DT, valid)[:, 0]
    assert np.all(np.isnan(v[:1])) and np.all(np.isnan(v[5:7]))
    assert np.nanmax(np.abs(v)) == 0.0                  # the 0 -> 100 jump is never differenced
    assert np.isnan(cm.jerk(q, DT, valid)[:3, 0]).all()


def test_dt_scaling():
    q = np.linspace(0, 1, 40) ** 2
    a = np.sin(np.linspace(0, 3, 40))
    s1, s2 = cm.smoothness(q, a, DT), cm.smoothness(q, a, 2 * DT)
    assert s1.acceleration_rms[0] == pytest.approx(4 * s2.acceleration_rms[0])
    assert s1.jerk_rms[0] == pytest.approx(8 * s2.jerk_rms[0], rel=1e-6, abs=1e-9)
    assert s1.action_rate_rms[0] == pytest.approx(2 * s2.action_rate_rms[0])
    assert s1.action_second_difference_rms[0] == pytest.approx(4 * s2.action_second_difference_rms[0])
    st = cm.settling_time(np.r_[np.ones(5), np.zeros(10)], 0.1, 3, 2 * DT)
    assert st.seconds == pytest.approx(5 * 2 * DT)


def test_cross_joint_summary_is_max_not_mean():
    assert cm.worst_over_joints([0.1, 0.9, 0.2]) == 0.9
    assert math.isnan(cm.worst_over_joints([np.nan]))


# ---------------------------------------------------------------- saturation-only tracking

def test_saturation_only_tracking_is_detected():
    # Targets reached, but only by slamming the action against the limit (bang-bang).
    a = np.r_[np.ones(20), -np.ones(20), np.ones(20)]
    assert cm.action_saturation(a, 0.02) == 1.0
    smooth = 0.3 * np.sin(np.linspace(0, 6, 60))
    assert cm.action_saturation(smooth, 0.02) == 0.0
    bang = cm.smoothness(np.zeros(60), a, DT).action_rate_rms[0]
    gentle = cm.smoothness(np.zeros(60), smooth, DT).action_rate_rms[0]
    assert bang > 10 * gentle
    assert np.allclose(cm.torque_saturation([5, 0], [10, 10]), [0.5, 0.0])
    # only the commanded columns count
    two = np.c_[a, np.zeros(60)]
    assert cm.action_saturation(two, 0.02, commanded=[1]) == 0.0


# ---------------------------------------------------------------- overshoot then settle

def test_overshoot_then_settle():
    k = np.arange(80)
    target = 0.7
    q = target * (1 - np.exp(-k / 4.0) * np.cos(k / 3.0))   # overshoots, rings down
    e = q - target
    os_ = cm.overshoot(q, 0.0, target, delta_min=0.05)
    assert not os_.excluded and 0.1 < os_.value < 1.0
    st = cm.settling_time(e, band=0.01, hold_windows=5, dt=DT)
    assert st.settled and st.index > 5
    m1 = cm.steady_tracking(e, st)
    assert m1.settled and m1.max <= 0.01 + 1e-12 and m1.n == 80 - st.index
    assert cm.oscillation_rate(e[:30], hysteresis=0.02, dt=DT) > 0
    assert cm.oscillation_rate(e[st.index:], hysteresis=0.02, dt=DT) == 0.0


def test_overshoot_excludes_small_changes_and_handles_negative_steps():
    assert cm.overshoot([0.0, 0.01], 0.0, 0.01, delta_min=0.05).excluded
    o = cm.overshoot([0.0, -0.8, -0.7], 0.0, -0.7, delta_min=0.05)
    assert o.value == pytest.approx(0.1 / 0.7)
    assert cm.overshoot([0.0, 0.5, 0.69], 0.0, 0.7, delta_min=0.05).value == 0.0


def test_never_settles_fails_and_m1_reports_not_settled():
    e = 0.2 * np.sin(np.arange(50))
    st = cm.settling_time(e, band=0.01, hold_windows=3, dt=DT)
    assert not st.settled
    assert not cm.steady_tracking(e, st).settled


# ---------------------------------------------------------------- transition tracking (M2)

def test_transition_lag_recovered_and_compensated():
    qs = np.r_[np.zeros(10), np.linspace(0, 0.7, 30), np.full(30, 0.7)]
    lag = 4
    q = np.r_[np.zeros(lag), qs[:-lag]]
    m2 = cm.transition_tracking(q, qs, DT, max_lag=10)
    assert m2.lag_windows == lag and m2.lag_seconds == pytest.approx(lag * DT)
    assert m2.lag_compensated_rms == pytest.approx(0.0, abs=1e-12)
    assert m2.rms > 0.01


# ---------------------------------------------------------------- another limb drifting (M6)

def test_another_limb_drifting_is_flagged_per_limb():
    k = np.arange(100)
    rest = np.array([0.0, 0.1, -0.1, 0.0])
    q = np.tile(rest, (100, 1)).astype(float)
    q[:, 2] += 0.002 * k                                     # one non-commanded joint drifts
    u = cm.uncommanded_movement(q, rest, DT)
    assert u.max_abs_dev[2] == pytest.approx(0.198)
    assert np.allclose(u.max_abs_dev[[0, 1, 3]], 0.0)
    assert u.rms_velocity[2] == pytest.approx(0.002 / DT)
    by_limb = cm.group_by_limb(u.max_abs_dev, {"right_arm": [0, 1], "left_leg": [2, 3]})
    assert by_limb["right_arm"] == 0.0 and by_limb["left_leg"] == pytest.approx(0.198)


# ---------------------------------------------------------------- lean compensation (M7, M8)

def test_lean_compensation_is_measured():
    n = 50
    lean = np.linspace(0, 0.3, n)                        # chest tilts to fake the movement
    still = cm.compensation(np.zeros((n, 2)), np.zeros(n), np.zeros((n, 3)), np.zeros((n, 2)), [0, 0], np.zeros(n))
    leaning = cm.compensation(np.c_[np.linspace(0, 0.05, n), np.zeros(n)], np.zeros(n),
                              np.c_[np.zeros(n), np.full(n, 0.3), np.zeros(n)],
                              np.c_[np.linspace(0, 0.04, n), np.zeros(n)], [0, 0], lean)
    assert still.chest_tilt_change == 0.0 and still.com_excursion == 0.0
    assert leaning.chest_tilt_change == pytest.approx(0.3)
    assert leaning.com_excursion == pytest.approx(0.04)
    assert leaning.root_xy_displacement == pytest.approx(0.05)
    assert leaning.torso_angvel_rms == pytest.approx(0.3)
    p = cm.posture(np.cos(lean), np.cos(lean), np.zeros(n))
    assert p.chest_up_z_min == pytest.approx(math.cos(0.3))


def test_slip_and_unplanned_contacts():
    xy = np.c_[np.linspace(0, 0.1, 11), np.zeros(11)]
    fz = np.r_[np.full(6, 100.0), np.zeros(5)]
    assert cm.foot_slip(xy, fz, force_threshold=10.0) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        cm.compensation(np.zeros((3, 2)), np.zeros(3), np.zeros((3, 3)), np.zeros((3, 2)), [0, 0], np.zeros(3),
                        feet={"l": (xy[:3], fz[:3])})
    c = np.array([1, 1, 0, 0, 1, 1], dtype=bool)
    assert cm.contact_changes(c) == 2 and cm.contact_changes(c, planned=[2]) == 1
    assert cm.wrap_angle(3 * np.pi) == pytest.approx(-np.pi)


# ---------------------------------------------------------------- non-diverse episodes (R)

def test_non_diverse_episodes_fail_repeatability():
    r = cm.repeatability([True] * 10, [{"m1": 0.01}] * 10, distinct_conditions=False)
    assert not r.passed
    ok = cm.repeatability([True] * 10, [{"m1": 0.01 * i} for i in range(10)])
    assert ok.passed and ok.distribution["m1"]["max"] == pytest.approx(0.09)
    one_bad = cm.repeatability([True] * 9 + [False])
    assert not one_bad.passed and one_bad.failed_indices == (9,)
    assert not cm.repeatability([]).passed


def test_confirm_set_size_formula():
    assert cm.confirm_set_size(0.05) == math.ceil(math.log(0.05) / math.log(0.95)) == 59
    assert cm.confirm_set_size(0.10) == 29
    with pytest.raises(ValueError):
        cm.confirm_set_size(0.0)


# ---------------------------------------------------------------- remaining metric families

def test_falls_effort_rom_noise_floor():
    f = cm.falls([{"fallen": True}, {"terminated": True, "faulted_windows": 2}, {}])
    assert f.episodes_fallen_or_terminated == 2 and f.faulted_windows == 2
    w = cm.joint_work(np.full((10, 2), 2.0), np.full((10, 2), 0.5), 0.002)
    assert w == pytest.approx(10 * 2 * 1.0 * 0.002)
    assert cm.commanded_travel(np.c_[[0, 0.35, 0.0], [0, 0, 0.7]]) == pytest.approx(1.4)
    assert cm.effort(2.0, 1.0) == 2.0 and cm.effort(1.0, 0.0) == float("inf")
    assert cm.range_of_motion([0, 0.3, 0.6], [0, 0.7, 0.35]) == pytest.approx(0.6 / 0.7)
    assert cm.band_above_noise_floor(0.2, 0.1) and not cm.band_above_noise_floor(0.1, 0.1)


def test_com_metrics():
    cmd = cm.com_command([0.0, 0.0], [1.0, -0.5], [0.04, 0.04])
    assert np.allclose(cmd, [0.04, -0.02])
    com = np.tile(cmd, (20, 1)) + 0.001
    st = cm.settling_time(np.linalg.norm(com - cmd, axis=1), 0.005, 3, DT)
    assert cm.com_steady_error(com, cmd, st).max == pytest.approx(math.sqrt(2) * 0.001)
    share = cm.force_share([60, 50, 0], [40, 50, 0])
    assert share[0] == pytest.approx(0.6) and np.isnan(share[2])
    assert cm.time_to_share([0.5, 0.55, 0.7], 0.7, 0.01, DT) == pytest.approx(2 * DT)
    square = [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]]
    assert cm.support_margin([0, 0], square) == pytest.approx(0.1)
    assert cm.support_margin([0.2, 0], square) == pytest.approx(-0.1)
    tt = cm.com_transition_tracking(np.c_[np.zeros(10), np.zeros(10)], np.c_[np.zeros(10), np.zeros(10)], DT, 3)
    assert set(tt) == {"x", "y"}


def test_disturbance_and_gait():
    d = cm.disturbance_response(False, np.r_[np.ones(5), np.zeros(10)], np.zeros(15), np.r_[0.2, -0.3, 0.0],
                                quiet_com_speed=0.05, quiet_angvel=0.1, hold_windows=3, dt=DT, steps_taken=0, slip=0.0)
    assert d.survived and d.time_to_quiet == pytest.approx(5 * DT) and d.peak_tilt == pytest.approx(0.3)
    t = cm.step_timing([0.0, 0.5, 1.0, 1.5])
    assert t["period_mean"] == pytest.approx(0.5) and t["period_cv"] == pytest.approx(0.0)
    assert cm.symmetry_ratio([0.4], [0.5]) == pytest.approx(0.8)
    assert cm.double_support_fraction([1, 1, 0, 1], [1, 0, 1, 1]) == 0.5
    assert cm.placement_error([0.3, 0.4], [0, 0]) == pytest.approx(0.5)
    assert cm.swing_clearance([0.0, 0.05, 0.02]) == pytest.approx(0.05)
    assert cm.touchdown_impact([0, 0, 300, 200, 50], 2, 3) == 300


def test_regression_battery():
    ok = cm.regression_check("m1", 0.010, 0.011, band=0.02, tolerance=0.005)
    worse = cm.regression_check("m1", 0.010, 0.019, band=0.02, tolerance=0.005)
    band = cm.regression_check("m1", 0.010, 0.021, band=0.02, tolerance=1.0)
    hi = cm.regression_check("rom", 0.95, 0.80, band=0.9, tolerance=0.01, lower_is_better=False)
    assert not ok.regressed and worse.regressed and band.band_failed and hi.regressed
    assert cm.regression_battery([ok])["passed"]
    assert cm.regression_battery([ok, worse])["regressed"] == ["m1"]
    assert not cm.regression_battery([])["passed"]


def test_no_threshold_defaults():
    import inspect
    for fn, params in [(cm.settling_time, ("band", "hold_windows")), (cm.overshoot, ("delta_min",)),
                       (cm.oscillation_rate, ("hysteresis",)), (cm.action_saturation, ("epsilon",)),
                       (cm.transition_tracking, ("max_lag",)), (cm.regression_check, ("band", "tolerance"))]:
        sig = inspect.signature(fn)
        for p in params:
            assert sig.parameters[p].default is inspect.Parameter.empty, (fn.__name__, p)
