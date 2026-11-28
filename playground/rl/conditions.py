"""Phase B condition variation (M-B5): pure, opt-in building blocks. No env, MuJoCo or torch imports.

  * Reset perturbation: a DISTRIBUTION spec (the phase key ``reset_perturbation``) and a concrete INSTANCE (what a
    condition descriptor carries). ``sample_reset_perturbation(seed, spec)`` draws an instance deterministically.
    No range is assumed: every range comes from the spec, and the distribution itself is decided at calibration.
  * The condition-descriptor hook: ``instance_from_descriptor`` reads the instance from a validated descriptor.
  * Trajectory schedules (ramps, minimum-jerk segments, sinusoids) as data plus pure evaluation. No stage uses them
    yet (PB2 gates, M-B10).

Absent key / no descriptor means no perturbation at all: ``LocoEnv.reset`` skips the branch entirely, so a v4
episode without these keys runs exactly the pre-M-B5 code path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PERTURBATION_KEYS = ("joint_offsets", "joint_velocities", "xy")
# No separate "yaw": the rig root is three slide joints (agent_x/y/z) with no rotational DOF; the figure's heading
# is the waist_yaw hinge, so a yaw perturbation is exactly joint_offsets["waist_yaw"] (a D6 neutral-hold joint).


class ConditionError(ValueError):
    pass


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _range(r, what):
    if not (isinstance(r, (list, tuple)) and len(r) == 2 and all(_finite(v) for v in r) and r[0] <= r[1]):
        raise ConditionError(f"{what} must be a [low, high] pair of finite numbers with low <= high")
    return float(r[0]), float(r[1])


def validate_spec(spec: dict, joints) -> dict:
    """A reset-perturbation DISTRIBUTION spec: {"joint_offsets": {joint: [lo, hi]} (rad),
    "joint_velocities": {joint: [lo, hi]} (rad/s), "xy": [lo, hi] (m, per axis)}.
    All keys optional; unknown keys and unknown joints are refused. Returns a normalised copy."""
    if not isinstance(spec, dict):
        raise ConditionError("reset_perturbation must be a dict")
    unknown = set(spec) - set(PERTURBATION_KEYS)
    if unknown:
        raise ConditionError(f"unknown reset_perturbation keys: {sorted(unknown)}")
    joints = set(joints)
    out: dict = {}
    for key in ("joint_offsets", "joint_velocities"):
        if key in spec:
            d = spec[key]
            if not isinstance(d, dict):
                raise ConditionError(f"{key} must map joint -> [low, high]")
            bad = set(d) - joints
            if bad:
                raise ConditionError(f"{key}: unknown joints {sorted(bad)}")
            out[key] = {j: _range(r, f"{key}.{j}") for j, r in sorted(d.items())}
    if "xy" in spec:
        out["xy"] = _range(spec["xy"], "xy")
    return out


def sample_reset_perturbation(seed: int, spec: dict) -> dict:
    """One concrete INSTANCE drawn deterministically from a validated spec (sorted key order, one RNG)."""
    rng = np.random.default_rng(int(seed))
    inst: dict = {}
    for key in ("joint_offsets", "joint_velocities"):
        if key in spec:
            inst[key] = {j: float(rng.uniform(lo, hi)) for j, (lo, hi) in sorted(spec[key].items())}
    if "xy" in spec:
        lo, hi = spec["xy"]
        inst["xy"] = [float(rng.uniform(lo, hi)), float(rng.uniform(lo, hi))]
    return inst


def validate_instance(inst: dict, joints) -> dict:
    """A concrete perturbation INSTANCE: joint_offsets {joint: rad}, joint_velocities {joint: rad/s},
    xy [dx, dy] (m). Every value finite; unknown keys or joints refused."""
    if not isinstance(inst, dict):
        raise ConditionError("perturbation instance must be a dict")
    unknown = set(inst) - set(PERTURBATION_KEYS)
    if unknown:
        raise ConditionError(f"unknown perturbation keys: {sorted(unknown)}")
    joints = set(joints)
    out: dict = {}
    for key in ("joint_offsets", "joint_velocities"):
        if key in inst:
            d = inst[key]
            if not isinstance(d, dict) or set(d) - joints or not all(_finite(v) for v in d.values()):
                raise ConditionError(f"{key} must map known joints to finite numbers")
            out[key] = {j: float(v) for j, v in sorted(d.items())}
    if "xy" in inst:
        xy = inst["xy"]
        if not (isinstance(xy, (list, tuple)) and len(xy) == 2 and all(_finite(v) for v in xy)):
            raise ConditionError("xy must be [dx, dy]")
        out["xy"] = [float(xy[0]), float(xy[1])]
    return out


def instance_from_descriptor(descriptor: dict, joints) -> dict:
    """The condition-descriptor hook: the reset-perturbation instance a validated descriptor carries."""
    from .pb_evidence import validate_descriptor
    errs = validate_descriptor(descriptor)
    if errs:
        raise ConditionError(f"invalid condition descriptor: {errs}")
    return validate_instance(descriptor["reset_perturbation"], joints)


# --------------------------------------------------------------------------------- trajectory schedules

SEGMENT_KINDS = ("hold", "ramp", "min_jerk", "sine")


@dataclass(frozen=True)
class Segment:
    """One trajectory segment for one joint, in windows. ``start``/``end`` in rad. For "sine": centre ``start``,
    amplitude ``amplitude`` (rad), ``frequency`` (Hz); ``end`` is ignored."""
    kind: str
    windows: int
    start: float
    end: float = 0.0
    amplitude: float = 0.0
    frequency: float = 0.0

    def __post_init__(self):
        if self.kind not in SEGMENT_KINDS:
            raise ConditionError(f"unknown segment kind {self.kind!r}")
        if not isinstance(self.windows, int) or self.windows < 1:
            raise ConditionError("windows must be a positive int")
        if not all(math.isfinite(v) for v in (self.start, self.end, self.amplitude, self.frequency)):
            raise ConditionError("segment values must be finite")
        if self.kind == "sine" and self.frequency <= 0:
            raise ConditionError("a sine segment needs frequency > 0")


def segment_targets(seg: Segment, dt: float) -> np.ndarray:
    """Target per window k = 1..windows (the value at the END of each window)."""
    if dt <= 0:
        raise ConditionError("dt must be positive")
    s = np.arange(1, seg.windows + 1) / seg.windows                 # normalised time in (0, 1]
    if seg.kind == "hold":
        return np.full(seg.windows, seg.start)
    if seg.kind == "ramp":
        return seg.start + (seg.end - seg.start) * s
    if seg.kind == "min_jerk":
        return seg.start + (seg.end - seg.start) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
    t = np.arange(1, seg.windows + 1) * dt
    return seg.start + seg.amplitude * np.sin(2 * math.pi * seg.frequency * t)


def schedule_targets(segments, dt: float) -> np.ndarray:
    """Concatenate segments for one joint. Each ramp/min-jerk segment must begin where the previous one ended."""
    out, prev_end = [], None
    for seg in segments:
        if prev_end is not None and seg.kind in ("ramp", "min_jerk", "hold") and not math.isclose(
                seg.start, prev_end, abs_tol=1e-9):
            raise ConditionError("discontinuous schedule: a segment must start where the previous one ended")
        y = segment_targets(seg, dt)
        out.append(y)
        prev_end = float(y[-1])
    return np.concatenate(out) if out else np.zeros(0)


def peak_velocity(targets, dt: float, start: float | None = None) -> float:
    """Largest |target velocity| (rad/s) of a schedule, including the step from ``start`` if given."""
    y = np.asarray(targets, dtype=float)
    if start is not None:
        y = np.concatenate([[start], y])
    return float(np.max(np.abs(np.diff(y))) / dt) if y.size > 1 else 0.0


def check_velocity_bound(targets, dt: float, bound: float, start: float | None = None) -> bool:
    """PB2 schedules are velocity-bounded by [CAL-PB2-V]; the bound is an argument, never assumed."""
    if bound <= 0:
        raise ConditionError("bound must be > 0")
    return peak_velocity(targets, dt, start) <= bound
