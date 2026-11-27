"""Capability gates: the progression plan for the movement curriculum, fail-closed.

Progression is decided by DEMONSTRATED capability, never by a decision-step count. Each capability
stage names its prerequisites and its gate. A stage whose gate is not defined, or whose environment
hook does not exist, is BLOCKED: it cannot pass, and nothing downstream of it can open. Nothing here
invents a threshold; a gate exists only where recorded evidence defines it.

Stage order (owner's brief):
    C1 limb_control        independent control of each limb             gate: s1_eval, probe bands
    C2 head_trunk          head, neck and trunk posture                  gate: s1_eval, probe bands
    C3 balance_shift       balance and weight shifting                   BLOCKED: no COM evaluator/bands
    C4 coordinated_standing whole-body standing and balance              BLOCKED: no standing bands
    C5 recovery            recovery from disturbances                    BLOCKED: no disturbance hook
    C6 walking             foot lifting, placement, coordinated gait     BLOCKED: no gait gate; needs C1-C5

This module decides; it never trains, never loads weights and never opens the S1 launch gate
(`curriculum.M7_S1_LAUNCH_AUTHORISED` stays the only authority for that). Gate results come in as the
verdict dicts `rl.s1_eval.evaluate_s1_limb` already returns.
"""
from __future__ import annotations

from dataclasses import dataclass

S1_GATE = "s1_limb"

# The S1 stage ids each capability needs mastered (rl/curriculum.py M7_S1_STAGES).
S1_MEMBERS = {
    "limb_control": ("m7_s1_left_arm", "m7_s1_right_arm", "m7_s1_left_leg", "m7_s1_right_leg"),
    "head_trunk": ("m7_s1_head", "m7_s1_torso"),
}


@dataclass(frozen=True)
class CapabilityStage:
    id: str
    order: int
    name: str
    prerequisites: tuple
    gate: str | None        # None = no evaluator and no measured bands: cannot pass
    members: tuple = ()     # S1 stage ids that must each be mastered (when gate == S1_GATE)
    blocker: str | None = None


CAPABILITY_LADDER = (
    CapabilityStage("limb_control", 1, "Independent control of each limb", (), S1_GATE,
                    S1_MEMBERS["limb_control"]),
    CapabilityStage("head_trunk", 2, "Head, neck and trunk posture", ("limb_control",), S1_GATE,
                    S1_MEMBERS["head_trunk"]),
    CapabilityStage("balance_shift", 3, "Balance and weight shifting", ("head_trunk",), None,
                    blocker="no COM-tracking evaluator or measured bands (the com_shift command and "
                            "com_tracking reward exist; no gate is defined on them)"),
    CapabilityStage("coordinated_standing", 4, "Coordinated whole-body standing and balance",
                    ("balance_shift",), None,
                    blocker="standing criteria exist (rl/retention.py: no falls, drift and reward within "
                            "bounds of the zero-action control under the same protocol) but the "
                            "balance-only protocol (upright_assist 0) has no calibration evidence, and "
                            "C3 has not passed"),
    CapabilityStage("recovery", 5, "Recovery from disturbances", ("coordinated_standing",), None,
                    blocker="env disturbance hook not implemented (curriculum stage 'disturbance' is "
                            "env_ready=False); no recovery gate defined"),
    CapabilityStage("walking", 6, "Walking fundamentals (foot lifting, placement, gait)",
                    ("recovery",), None,
                    blocker="no gait-quality gate defined; walking is trained only as a sustained-speed "
                            "task today, with no balance or foot-placement evidence required"),
)
_BY_ID = {s.id: s for s in CAPABILITY_LADDER}


def stage(stage_id: str) -> CapabilityStage:
    if stage_id not in _BY_ID:
        raise ValueError(f"unknown capability stage {stage_id!r}; choose one of {list(_BY_ID)}")
    return _BY_ID[stage_id]


def _gate_s1(st: CapabilityStage, verdicts: dict) -> dict:
    """Passed only when EVERY member stage has a verdict and each is mastered.
    A member with no verdict is pending; a member with a verdict that is not mastered fails the gate."""
    missing = [m for m in st.members if m not in verdicts]
    failed = [m for m in st.members if m in verdicts and verdicts[m].get("mastered") is not True]
    if failed:
        return {"status": "failed", "reason": f"not mastered: {failed}", "pending": missing}
    if missing:
        return {"status": "pending", "reason": f"no verdict yet for {missing}", "pending": missing}
    return {"status": "passed", "reason": "every member stage mastered on held-out evaluation",
            "pending": []}


def evaluate_stage(stage_id: str, passed: set, verdicts: dict) -> dict:
    """Status of one capability stage.

    passed    ids of capability stages already passed (the caller's record of earlier decisions)
    verdicts  S1 stage id -> verdict dict from rl.s1_eval.evaluate_s1_limb
    Status is one of: passed, failed, pending, locked (prerequisite not passed), blocked (no gate).
    """
    st = stage(stage_id)
    if st.gate is None:
        return {"stage": st.id, "status": "blocked", "reason": st.blocker}
    locked_by = [p for p in st.prerequisites if p not in passed]
    if locked_by:
        return {"stage": st.id, "status": "locked", "reason": f"prerequisites not passed: {locked_by}"}
    if st.gate == S1_GATE:
        out = _gate_s1(st, verdicts)
    else:  # defensive: a gate name without an evaluator here is never a pass
        out = {"status": "blocked", "reason": f"unknown gate {st.gate!r}", "pending": []}
    return {"stage": st.id, **out}


def next_stage(passed: set, verdicts: dict) -> dict:
    """The first capability stage that is not yet passed, with its status. Training may only be
    authorised for this stage (and not beyond it) once it is genuinely passable."""
    for st in CAPABILITY_LADDER:
        if st.id in passed:
            continue
        return evaluate_stage(st.id, passed, verdicts)
    return {"stage": None, "status": "complete", "reason": "every capability stage passed"}


def may_start_locomotion(passed: set) -> tuple[bool, str]:
    """Locomotion (C6) may start only when C1 through C5 are all passed. Fail-closed."""
    needed = [s.id for s in CAPABILITY_LADDER if s.id != "walking"]
    missing = [s for s in needed if s not in passed]
    if missing:
        return False, f"locomotion blocked until these pass: {missing}"
    return True, "C1-C5 passed"


# ---- Central progression guard -------------------------------------------------------------
# Every training launch constructs rl.ppo.PPOTrainer, and PPOTrainer.__init__ calls
# locomotion_refusal(). That is the single enforcement point for the CLI, the Python API, the
# live dashboard session and resume/fork alike. Read-only paths (curriculum report, playback,
# S1 evaluation) never construct a trainer and are not affected.

def requests_locomotion(stages) -> bool:
    """True when a ladder commands forward movement. Fail-closed by construction:
    - no ladder at all (None) counts as locomotion, because an unconstrained trainer runs the env default;
    - a stage with no explicit target_velocity counts as locomotion, because the env falls back to its
      configured walking default;
    - any environment-ready stage with a non-zero target velocity counts as locomotion.
    The M7 limb ladder commands [0, 0, 0] on every stage and therefore is not locomotion."""
    if stages is None:
        return True
    for st in stages:
        if not st.env_ready:
            continue
        phase = st.phase or {}
        if "target_velocity" not in phase:
            return True
        if any(float(v) != 0.0 for v in phase["target_velocity"]):
            return True
    return False


def capability_evidence() -> set:
    """Capability stage ids whose recorded evidence proves they passed. This is the ONLY source the
    locomotion guard trusts. It is empty: no capability stage has a recorded passing gate yet, and
    C3-C5 have no gate at all, so they cannot pass. Wire real verdict records in here, never a
    hand-written set."""
    return set()


def locomotion_refusal(stages) -> str | None:
    """None when the ladder may train; otherwise the reason it is refused. Non-locomotion ladders
    (the limb ladder) are never refused by this guard."""
    if not requests_locomotion(stages):
        return None
    ok, why = may_start_locomotion(capability_evidence())
    return None if ok else why
