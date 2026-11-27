"""Phase B capability metrics: pure functions implementing the rev 3 capability gate matrix, section 1.

Single source: ``PHASE_B_CAPABILITY_GATE_MATRIX_rev3.md`` section 1 (outside the repo; see docs/PHASE_B_DESIGN.md).

Rules implemented here (gate matrix section 1.1):
  * one sample per decision window; ``dt = action_repeat * timestep`` is always passed in, never assumed;
  * finite differences are taken only inside one contiguous run of valid samples, never across an
    episode boundary, a termination or a missing sample;
  * every metric is per joint; a cross-joint summary is the MAXIMUM over joints (never an average);
  * across episodes the gate uses the per-episode worst case (rule R).

This module never imports an environment, MuJoCo or torch, and never chooses a threshold. Every calibrated
quantity ([CAL-x]) and design target ([TGT-x]) is a required argument with no default.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------------------------- sampling


def sampling_interval(action_repeat: int, timestep: float) -> float:
    """dt = action_repeat * timestep (seconds). Current config: 10 * 0.002 = 0.02 s."""
    if action_repeat <= 0 or timestep <= 0:
        raise ValueError("action_repeat and timestep must be positive")
    return float(action_repeat) * float(timestep)


def _as2d(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError("expected shape (K,) or (K, J)")
    return a


def contiguous_runs(valid: Sequence[bool]) -> list[tuple[int, int]]:
    """Half-open index ranges [start, stop) of consecutive True samples."""
    v = np.asarray(valid, dtype=bool)
    runs, start = [], None
    for k, ok in enumerate(v):
        if ok and start is None:
            start = k
        elif not ok and start is not None:
            runs.append((start, k)); start = None
    if start is not None:
        runs.append((start, len(v)))
    return runs


_STENCILS = {1: np.array([1.0, -1.0]), 2: np.array([1.0, -2.0, 1.0]), 3: np.array([1.0, -3.0, 3.0, -1.0])}


def finite_difference(x, dt: float, order: int, valid: Sequence[bool] | None = None) -> np.ndarray:
    """Backward finite difference of ``order`` (1, 2 or 3) divided by dt**order, per column.

    Returns shape (K, J) with NaN wherever the full stencil (k, k-1, ..., k-order) is not inside one
    contiguous valid run. ``valid`` marks usable samples; False at an episode boundary, termination or a
    missing sample splits the run.
    """
    if order not in _STENCILS:
        raise ValueError("order must be 1, 2 or 3")
    if dt <= 0:
        raise ValueError("dt must be positive")
    a = _as2d(x)
    k_total = a.shape[0]
    v = np.ones(k_total, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if v.shape[0] != k_total:
        raise ValueError("valid must have one entry per sample")
    out = np.full_like(a, np.nan)
    c = _STENCILS[order]
    for s, e in contiguous_runs(v):
        for k in range(s + order, e):
            out[k] = sum(c[i] * a[k - i] for i in range(order + 1))
    return out / dt ** order


def velocity(q, dt, valid=None):
    """v_k = (q_k - q_{k-1}) / dt  [rad/s]"""
    return finite_difference(q, dt, 1, valid)


def acceleration(q, dt, valid=None):
    """acc_k = (q_k - 2 q_{k-1} + q_{k-2}) / dt^2  [rad/s^2]"""
    return finite_difference(q, dt, 2, valid)


def jerk(q, dt, valid=None):
    """jerk_k = (q_k - 3 q_{k-1} + 3 q_{k-2} - q_{k-3}) / dt^3  [rad/s^3]"""
    return finite_difference(q, dt, 3, valid)


def action_rate(a, dt, valid=None):
    """(a_k - a_{k-1}) / dt  [nu/s]"""
    return finite_difference(a, dt, 1, valid)


def action_second_difference(a, dt, valid=None):
    """(a_k - 2 a_{k-1} + a_{k-2}) / dt^2  [nu/s^2]"""
    return finite_difference(a, dt, 2, valid)


def rms_per_joint(x) -> np.ndarray:
    """RMS per column, ignoring NaN. A column with no finite sample gives NaN."""
    a = _as2d(x)
    out = np.full(a.shape[1], np.nan)
    for j in range(a.shape[1]):
        col = a[:, j][np.isfinite(a[:, j])]
        if col.size:
            out[j] = float(np.sqrt(np.mean(col ** 2)))
    return out


def worst_over_joints(per_joint) -> float:
    """Cross-joint summary: the maximum (worst case), never an average. NaN if nothing is finite."""
    a = np.asarray(per_joint, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.max()) if a.size else float("nan")


# ----------------------------------------------------------------------------------- M4 / M1 tracking


@dataclass(frozen=True)
class Settling:
    settled: bool
    index: int | None          # windows from the first window of the target change
    seconds: float | None


def settling_time(error, band: float, hold_windows: int, dt: float) -> Settling:
    """M4: first k with |e_k| <= band [CAL-M4-B] for ``hold_windows`` [CAL-M4-H] consecutive windows.
    Index 0 is the first window of the target change. Not settled before the series ends -> failure."""
    if band <= 0 or hold_windows < 1:
        raise ValueError("band must be > 0 and hold_windows >= 1")
    e = np.abs(np.asarray(error, dtype=float))
    run = 0
    for k, ek in enumerate(e):
        run = run + 1 if (np.isfinite(ek) and ek <= band) else 0
        if run >= hold_windows:
            first = k - hold_windows + 1
            return Settling(True, first, first * dt)
    return Settling(False, None, None)


@dataclass(frozen=True)
class SteadyTracking:
    settled: bool
    mean: float | None
    p95: float | None
    max: float | None
    n: int


def steady_tracking(error, settle: Settling) -> SteadyTracking:
    """M1 for one hold and one joint: mean, p95 and max of |e_k| over the steady part (settling point to the
    end of the hold). If the joint never settles the steady part is empty: reported 'not settled'."""
    if not settle.settled:
        return SteadyTracking(False, None, None, None, 0)
    e = np.abs(np.asarray(error, dtype=float))[settle.index:]
    e = e[np.isfinite(e)]
    if e.size == 0:
        return SteadyTracking(False, None, None, None, 0)
    return SteadyTracking(True, float(e.mean()), float(np.percentile(e, 95)), float(e.max()), int(e.size))


# --------------------------------------------------------------------------------------- M2 transition


@dataclass(frozen=True)
class TransitionTracking:
    rms: float
    lag_windows: int
    lag_seconds: float
    lag_compensated_rms: float


def _ncc(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    xs, ys = x - x.mean(), y - y.mean()
    den = math.sqrt(float((xs ** 2).sum()) * float((ys ** 2).sum()))
    return float((xs * ys).sum() / den) if den > 0 else float("nan")


def transition_tracking(q, q_target, dt: float, max_lag: int) -> TransitionTracking:
    """M2 for one joint over one transition window or trajectory.

    RMS of e_k = q_k - q*_k; lag L* in {0..max_lag} [CAL-M2-L] maximising the normalised cross-correlation of
    q_k with q*_{k-L} (ties -> smallest L; if no lag gives a defined correlation, L* = 0); lag-compensated RMS of
    q_k - q*_{k-L*} over the overlapping samples."""
    if max_lag < 0:
        raise ValueError("max_lag must be >= 0")
    q = np.asarray(q, dtype=float); qs = np.asarray(q_target, dtype=float)
    if q.shape != qs.shape or q.ndim != 1:
        raise ValueError("q and q_target must be 1-D and the same length")
    e = q - qs
    rms = float(np.sqrt(np.mean(e ** 2)))
    best_l, best_c = 0, -np.inf
    for lag in range(min(max_lag, q.size - 2) + 1):
        c = _ncc(q[lag:], qs[: q.size - lag])
        if np.isfinite(c) and c > best_c + 1e-12:
            best_l, best_c = lag, c
    ec = q[best_l:] - qs[: q.size - best_l]
    return TransitionTracking(rms, best_l, best_l * dt, float(np.sqrt(np.mean(ec ** 2))))


# -------------------------------------------------------------------------------------------- M3 overshoot


@dataclass(frozen=True)
class Overshoot:
    excluded: bool             # |delta| < delta_min: excluded and counted, not scored
    value: float | None        # fraction of |delta|


def overshoot(q, q_old: float, q_new: float, delta_min: float) -> Overshoot:
    """M3: max(0, max_k sign(delta) * (q_k - q*_new)) / |delta| over the transition and following hold.
    Target changes with |delta| < delta_min [CAL-M3-D] are excluded (and should be counted by the caller)."""
    if delta_min <= 0:
        raise ValueError("delta_min must be > 0")
    d = float(q_new) - float(q_old)
    if abs(d) < delta_min:
        return Overshoot(True, None)
    q = np.asarray(q, dtype=float)
    q = q[np.isfinite(q)]
    peak = float(np.max(np.sign(d) * (q - q_new))) if q.size else 0.0
    return Overshoot(False, max(0.0, peak) / abs(d))


# --------------------------------------------------------------------------------- M5 smoothness family


@dataclass(frozen=True)
class Smoothness:
    jerk_rms: np.ndarray                     # M5a rad/s^3 per joint
    acceleration_rms: np.ndarray             # M5b rad/s^2
    action_rate_rms: np.ndarray              # M5c nu/s
    action_second_difference_rms: np.ndarray  # M5d nu/s^2


def smoothness(q, a, dt: float, valid=None) -> Smoothness:
    """M5a-d per joint over the given windows (contiguity respected)."""
    return Smoothness(rms_per_joint(jerk(q, dt, valid)), rms_per_joint(acceleration(q, dt, valid)),
                      rms_per_joint(action_rate(a, dt, valid)), rms_per_joint(action_second_difference(a, dt, valid)))


def oscillation_rate(error, hysteresis: float, dt: float) -> float:
    """M5e: sign changes of e per second of steady hold, counted with hysteresis h [CAL-M5-H]: a change counts
    only when e crosses from >= +h to <= -h or the reverse."""
    if hysteresis <= 0:
        raise ValueError("hysteresis must be > 0")
    e = np.asarray(error, dtype=float)
    if e.size == 0:
        return 0.0
    state, changes = 0, 0
    for x in e:
        if not np.isfinite(x):
            continue
        s = 1 if x >= hysteresis else (-1 if x <= -hysteresis else 0)
        if s and state and s != state:
            changes += 1
        if s:
            state = s
    return changes / (e.size * dt)


def action_saturation(a, epsilon: float, commanded: Sequence[int] | None = None) -> float:
    """M5f: fraction of (k, commanded joint) samples with |a_k| >= 1 - epsilon [CAL-M5-S].
    Env clip counts are reported alongside by the caller (they come from the env)."""
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must be in (0, 1)")
    x = _as2d(a)
    if commanded is not None:
        x = x[:, list(commanded)]
    x = x[np.isfinite(x)]
    return float(np.mean(np.abs(x) >= 1.0 - epsilon)) if x.size else float("nan")


def torque_saturation(saturated_substeps, total_substeps) -> np.ndarray:
    """M5g: per-joint fraction of PD substeps that were torque-saturated (from the B1 per-joint counters)."""
    s = np.asarray(saturated_substeps, dtype=float); t = np.asarray(total_substeps, dtype=float)
    if np.any(t <= 0):
        raise ValueError("total_substeps must be positive")
    return s / t


# ------------------------------------------------------------------------------- M6 uncommanded movement


@dataclass(frozen=True)
class Uncommanded:
    max_abs_dev: np.ndarray
    rms_dev: np.ndarray
    rms_velocity: np.ndarray


def uncommanded_movement(q, q_rest, dt: float, valid=None) -> Uncommanded:
    """M6 for non-commanded joints (columns of q): max and RMS of |q - q_rest|, and RMS of v.
    q_rest is the reference controller's value for that joint under the same CAL condition."""
    x = _as2d(q); r = np.asarray(q_rest, dtype=float)
    dev = np.abs(x - r[None, :])
    if valid is not None:
        dev = dev[np.asarray(valid, dtype=bool)]
    return Uncommanded(np.nanmax(dev, axis=0), rms_per_joint(dev), rms_per_joint(velocity(x, dt, valid)))


def group_by_limb(values, limbs: dict[str, Sequence[int]]) -> dict[str, float]:
    """Worst case (max) of a per-joint array within each limb group."""
    v = np.asarray(values, dtype=float)
    return {name: worst_over_joints(v[list(idx)]) for name, idx in limbs.items()}


# ------------------------------------------------------------------------------------- M7 compensation


def wrap_angle(x):
    return (np.asarray(x, dtype=float) + np.pi) % (2 * np.pi) - np.pi


def foot_slip(foot_xy, normal_force, force_threshold: float) -> float:
    """Per-foot slip: horizontal foot displacement accumulated over consecutive samples in which the normal force
    exceeds f_c [CAL-M7-F] at both ends of the step."""
    p = _as2d(foot_xy); f = np.asarray(normal_force, dtype=float)
    loaded = f > force_threshold
    both = loaded[1:] & loaded[:-1]
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return float(steps[both].sum())


def contact_changes(contact, planned: Iterable[int] = ()) -> int:
    """Unplanned contact changes: transitions of a boolean contact state at indices not in ``planned``."""
    c = np.asarray(contact, dtype=bool)
    idx = set(np.nonzero(c[1:] != c[:-1])[0] + 1)
    return len(idx - set(planned))


@dataclass(frozen=True)
class Compensation:
    root_xy_displacement: float
    yaw_change: float
    torso_angvel_rms: float
    com_excursion: float
    chest_tilt_change: float
    foot_slip: dict[str, float] = field(default_factory=dict)
    unplanned_contact_changes: int = 0


def compensation(root_xy, yaw, torso_angvel, com_xy, com_anchor, chest_tilt, feet: dict | None = None,
                 force_threshold: float | None = None, contacts: dict | None = None,
                 planned_contact_changes: dict | None = None) -> Compensation:
    """M7. ``feet`` = {name: (foot_xy (K,2), normal_force (K,))}; slip needs ``force_threshold`` [CAL-M7-F]."""
    r = _as2d(root_xy)
    disp = float(np.linalg.norm(r[-1] - r[0]))
    yw = np.asarray(yaw, dtype=float)
    dyaw = float(abs(np.sum(wrap_angle(np.diff(yw))))) if yw.size > 1 else 0.0
    w = _as2d(torso_angvel)
    w_rms = float(np.sqrt(np.mean(np.sum(w ** 2, axis=1))))
    com = _as2d(com_xy) - np.asarray(com_anchor, dtype=float)[None, :]
    exc = float(np.max(np.linalg.norm(com, axis=1)))
    tilt = np.asarray(chest_tilt, dtype=float)
    dtilt = float(np.max(np.abs(tilt - tilt[0])))
    slip = {}
    if feet:
        if force_threshold is None:
            raise ValueError("force_threshold [CAL-M7-F] is required to measure slip")
        slip = {n: foot_slip(xy, fz, force_threshold) for n, (xy, fz) in feet.items()}
    unplanned = 0
    for n, c in (contacts or {}).items():
        unplanned += contact_changes(c, (planned_contact_changes or {}).get(n, ()))
    return Compensation(disp, dyaw, w_rms, exc, dtilt, slip, unplanned)


# ------------------------------------------------------------------------------------------- M8 posture


@dataclass(frozen=True)
class Posture:
    chest_up_z_min: float
    head_up_z_min: float
    head_pitch_rel_chest_max_abs: float


def posture(chest_up_z, head_up_z, head_pitch_rel_chest) -> Posture:
    """M8: chest up-z min; head world-up z min; head pitch relative to chest, max |.|"""
    return Posture(float(np.nanmin(chest_up_z)), float(np.nanmin(head_up_z)),
                   float(np.nanmax(np.abs(np.asarray(head_pitch_rel_chest, dtype=float)))))


# ------------------------------------------------------------------------------------------ M9 / M10


@dataclass(frozen=True)
class Falls:
    episodes_fallen_or_terminated: int
    faulted_windows: int


def falls(episodes: Iterable[dict]) -> Falls:
    """M9: episodes with ``fallen`` or ``terminated``; total faulted windows. Each episode is a dict with keys
    'fallen', 'terminated' (bool) and optional 'faulted_windows' (int)."""
    n, fw = 0, 0
    for ep in episodes:
        n += int(bool(ep.get("fallen")) or bool(ep.get("terminated")))
        fw += int(ep.get("faulted_windows", 0))
    return Falls(n, fw)


def joint_work(torque, joint_velocity, substep_dt: float) -> float:
    """Measured joint work (J): sum over substeps and joints of |tau * qdot| * substep_dt."""
    t = np.asarray(torque, dtype=float); v = np.asarray(joint_velocity, dtype=float)
    return float(np.sum(np.abs(t * v)) * substep_dt)


def commanded_travel(q_target) -> float:
    """Commanded travel (rad): sum over joints of the total variation of q*."""
    x = _as2d(q_target)
    return float(np.sum(np.abs(np.diff(x, axis=0))))


def effort(work_joules: float, travel_rad: float) -> float:
    """M10: measured joint work (J) / commanded travel (rad). Infinite if work was done with no travel."""
    if travel_rad <= 0:
        return float("inf") if work_joules > 0 else 0.0
    return work_joules / travel_rad


# ---------------------------------------------------------------------------------------------- M11 COM


def com_command(anchor_xy, n, scale) -> np.ndarray:
    """Commanded COM: anchor + n (.) scale (element-wise)."""
    return np.asarray(anchor_xy, dtype=float) + np.asarray(n, dtype=float) * np.asarray(scale, dtype=float)


def com_steady_error(com_xy, command_xy, settle: Settling) -> SteadyTracking:
    """M11a: ||COM_xy - command|| over the steady part of a COM hold (mean, p95, max)."""
    err = np.linalg.norm(_as2d(com_xy) - np.asarray(command_xy, dtype=float)[None, :], axis=1)
    return steady_tracking(err, settle)


def com_transition_tracking(com_xy, command_path_xy, dt: float, max_lag: int) -> dict[str, TransitionTracking]:
    """M11b: M2 applied to each COM coordinate; the gate uses the worse axis."""
    c = _as2d(com_xy); p = _as2d(command_path_xy)
    return {ax: transition_tracking(c[:, i], p[:, i], dt, max_lag) for i, ax in enumerate("xy"[: c.shape[1]])}


def force_share(left_force, right_force) -> np.ndarray:
    """Per-sample left share L / (L + R); NaN where both forces are zero."""
    left = np.asarray(left_force, dtype=float); right = np.asarray(right_force, dtype=float)
    tot = left + right
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, left / np.where(tot > 0, tot, 1.0), np.nan)


def support_margin(point_xy, polygon_xy) -> float:
    """Signed distance of a point to a convex support polygon (positive inside, negative outside).
    ``polygon_xy`` are the contact points; their convex hull is used. Fewer than 3 points: distance to the
    segment/point, negative."""
    p = np.asarray(point_xy, dtype=float)
    hull = _convex_hull(np.asarray(polygon_xy, dtype=float))
    if len(hull) < 3:
        if len(hull) == 0:
            return float("-inf")
        d = min(_seg_dist(p, hull[i], hull[(i + 1) % len(hull)]) for i in range(len(hull)))
        return -d
    inside = True
    dists = []
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        if cross < 0:
            inside = False
        dists.append(_seg_dist(p, a, b))
    d = min(dists)
    return d if inside else -d


def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = 0.0 if not np.any(ab) else float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _convex_hull(pts: np.ndarray) -> list[np.ndarray]:
    """Monotone chain, counter-clockwise."""
    uniq = sorted({(float(x), float(y)) for x, y in pts})
    if len(uniq) <= 2:
        return [np.array(u) for u in uniq]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for pt in uniq:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)
    for pt in reversed(uniq):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)
    return [np.array(u) for u in lower[:-1] + upper[:-1]]


def time_to_share(share, command: float, tolerance: float, dt: float) -> float | None:
    """Seconds until the force share first comes within ``tolerance`` [CAL] of the commanded share."""
    s = np.asarray(share, dtype=float)
    hit = np.nonzero(np.isfinite(s) & (np.abs(s - command) <= tolerance))[0]
    return float(hit[0] * dt) if hit.size else None


# ----------------------------------------------------------------------------------------- M12 disturbance


@dataclass(frozen=True)
class DisturbanceResponse:
    survived: bool
    time_to_quiet: float | None
    peak_tilt: float
    steps_taken: int
    slip: float


def disturbance_response(fallen: bool, com_speed, torso_angvel_norm, tilt, quiet_com_speed: float,
                         quiet_angvel: float, hold_windows: int, dt: float, steps_taken: int,
                         slip: float) -> DisturbanceResponse:
    """M12 for one disturbance, from its onset. Quiet = COM speed <= quiet_com_speed AND torso angular-velocity
    norm <= quiet_angvel [CAL-M12-Q] for ``hold_windows`` consecutive windows."""
    v = np.asarray(com_speed, dtype=float); w = np.asarray(torso_angvel_norm, dtype=float)
    quiet = (v <= quiet_com_speed) & (w <= quiet_angvel)
    run, ttq = 0, None
    for k, ok in enumerate(quiet):
        run = run + 1 if ok else 0
        if run >= hold_windows:
            ttq = (k - hold_windows + 1) * dt
            break
    return DisturbanceResponse(not fallen, ttq, float(np.nanmax(np.abs(tilt))), int(steps_taken), float(slip))


# --------------------------------------------------------------------------------------------- M13 gait


def step_timing(touchdown_times: Sequence[float]) -> dict[str, float]:
    """Step period mean and coefficient of variation from successive touchdown times (s)."""
    t = np.asarray(touchdown_times, dtype=float)
    if t.size < 2:
        return {"period_mean": float("nan"), "period_cv": float("nan")}
    p = np.diff(t)
    m = float(p.mean())
    return {"period_mean": m, "period_cv": float(p.std() / m) if m > 0 else float("nan")}


def symmetry_ratio(left_values, right_values) -> float:
    """L/R symmetry: min(mean L, mean R) / max(mean L, mean R); 1 is perfectly symmetric."""
    lm, rm = float(np.mean(left_values)), float(np.mean(right_values))
    hi = max(abs(lm), abs(rm))
    return 1.0 if hi == 0 else min(abs(lm), abs(rm)) / hi


def double_support_fraction(left_contact, right_contact) -> float:
    lc = np.asarray(left_contact, dtype=bool); rc = np.asarray(right_contact, dtype=bool)
    return float(np.mean(lc & rc)) if lc.size else float("nan")


def placement_error(foot_xy, target_xy) -> float:
    return float(np.linalg.norm(np.asarray(foot_xy, dtype=float) - np.asarray(target_xy, dtype=float)))


def swing_clearance(swing_foot_z, ground_z: float = 0.0) -> float:
    return float(np.nanmax(np.asarray(swing_foot_z, dtype=float)) - ground_z)


def touchdown_impact(normal_force, touchdown_index: int, window: int) -> float:
    """Peak normal force within ``window`` samples after touchdown."""
    f = np.asarray(normal_force, dtype=float)
    return float(np.nanmax(f[touchdown_index: touchdown_index + max(1, window)]))


# ---------------------------------------------------------------------------------------- M14 range


def range_of_motion(q, q_target) -> float:
    """M14: achieved excursion / commanded excursion for one trajectory segment."""
    q = np.asarray(q, dtype=float); qs = np.asarray(q_target, dtype=float)
    cmd = float(np.nanmax(qs) - np.nanmin(qs))
    if cmd <= 0:
        raise ValueError("commanded excursion must be > 0")
    return float(np.nanmax(q) - np.nanmin(q)) / cmd


# ---------------------------------------------------------------------------- noise floor, R and G


def band_above_noise_floor(band: float, noise_floor: float) -> bool:
    """An M5 band is valid only if strictly above the P-10 noise floor (U-10)."""
    return bool(band > noise_floor)


def confirm_set_size(p: float) -> int:
    """CONFIRM size N = ceil(ln 0.05 / ln(1 - p)) for the owner-chosen bound p (D10)."""
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    return math.ceil(math.log(0.05) / math.log(1.0 - p))


@dataclass(frozen=True)
class Repeatability:
    passed: bool
    n_episodes: int
    n_failed: int
    failed_indices: tuple[int, ...]
    distribution: dict[str, dict[str, float]]


def repeatability(per_episode_pass: Sequence[bool], per_episode_metrics: Sequence[dict] | None = None,
                  distinct_conditions: bool = True) -> Repeatability:
    """Rule R: worst case. Every episode in the evaluated set must pass every per-episode criterion. A
    distribution report (mean, p95, max) is kept per numeric metric. Fails if the conditions were not
    physically distinct (RC-PB0-2) or the set is empty."""
    ok = [bool(x) for x in per_episode_pass]
    failed = tuple(i for i, x in enumerate(ok) if not x)
    dist: dict[str, dict[str, float]] = {}
    for key in sorted({k for m in (per_episode_metrics or []) for k in m}):
        vals = np.array([m[key] for m in per_episode_metrics if key in m and m[key] is not None], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            dist[key] = {"mean": float(vals.mean()), "p95": float(np.percentile(vals, 95)), "max": float(vals.max())}
    passed = bool(ok) and not failed and distinct_conditions
    return Repeatability(passed, len(ok), len(failed), failed, dist)


@dataclass(frozen=True)
class RegressionCheck:
    metric: str
    confirmed: float
    current: float
    band_failed: bool
    degradation: float
    regressed: bool


def regression_check(metric: str, confirmed: float, current: float, *, band: float, tolerance: float,
                     lower_is_better: bool = True) -> RegressionCheck:
    """G for one metric: regression = a band failure, or degradation beyond ``tolerance`` [CAL-RB-2] relative to
    the confirmed record. Degradation is measured in the metric's own units, signed so that positive is worse."""
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    band_failed = (current > band) if lower_is_better else (current < band)
    degr = (current - confirmed) if lower_is_better else (confirmed - current)
    return RegressionCheck(metric, float(confirmed), float(current), bool(band_failed), float(degr),
                           bool(band_failed or degr > tolerance))


def regression_battery(checks: Iterable[RegressionCheck]) -> dict:
    """G aggregation: the battery passes only if no check regressed."""
    cs = list(checks)
    bad = [c.metric for c in cs if c.regressed]
    return {"passed": not bad and bool(cs), "n_checks": len(cs), "regressed": bad}
