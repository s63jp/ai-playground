"""Phase B gate DEFINITIONS (M-B3): registry of learned-capability gates (gate matrix rev 3, section 3) and the
terminal gate (fixes DEF-9 for the Phase B ladder). Definitions only: no evaluator, no thresholds, no env.

DEF-9: ``gated_training.gated_stage_ids`` gates every env-ready stage EXCEPT the last, so the final stage of a ladder
is never gated. Phase B gates every stage including the final one: ``pb_gated_stage_ids``.

PB5 assist-withdrawal levels are owner design targets [TGT-PB5-L] (OD-4); they are not invented here. The registry
holds the template and ``expand_pb5_levels`` builds concrete gates only from explicitly supplied levels.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

JOINT_MOVEMENT = "joint_movement"      # S-1 metric set
BALANCE = "balance"                    # S-1b metric set
COMPOSITE = "composite"
DISTURBANCE = "disturbance"
GAIT = "gait"
LOCOMOTION = "locomotion"

S1_METRICS = ("M1", "M2", "M3", "M4", "M5a", "M5b", "M5c", "M5d", "M5e", "M5f", "M5g", "M6", "M7", "M8", "M9")
S1B_METRICS = ("M11a", "M11b", "M11c", "M11d", "M11e", "M5a", "M5b", "M5c", "M5d", "M5e", "M5f", "M5g", "M7", "M8",
               "M9")


@dataclass(frozen=True)
class GateDef:
    gate_id: str
    stage: str                         # PB1..PB8
    kind: str
    prerequisites: tuple[str, ...]     # gate ids that must be `confirmed` (plus RC-PB0 for the gate set)
    required_metrics: tuple[str, ...]
    blocked_until: tuple[str, ...] = ()   # unresolved items that keep the gate `blocked`
    reserved: bool = False                # defined later (env hooks missing): env_ready=False
    terminal: bool = False


def _g(gid, stage, kind, pre, metrics, blocked=(), reserved=False):
    return GateDef(gid, stage, kind, tuple(pre), tuple(metrics), tuple(blocked), reserved)


_PB1 = ("G-PB1-LA", "G-PB1-RA", "G-PB1-LL", "G-PB1-RL")
_PB2 = ("G-PB2-LA", "G-PB2-RA", "G-PB2-LL", "G-PB2-RL")
_PB2_METRICS = S1_METRICS + ("M10", "M14")

PB_GATES: tuple[GateDef, ...] = (
    _g("G-PB1-LA", "PB1", JOINT_MOVEMENT, (), S1_METRICS),
    _g("G-PB1-RA", "PB1", JOINT_MOVEMENT, ("G-PB1-LA",), S1_METRICS),
    _g("G-PB1-LL", "PB1", JOINT_MOVEMENT, ("G-PB1-RA",), S1_METRICS + ("M11e",), blocked=("U-1",)),
    _g("G-PB1-RL", "PB1", JOINT_MOVEMENT, ("G-PB1-LL",), S1_METRICS + ("M11e",), blocked=("U-1",)),
    _g("G-PB2-LA", "PB2", JOINT_MOVEMENT, ("G-PB1-LA",), _PB2_METRICS),
    _g("G-PB2-RA", "PB2", JOINT_MOVEMENT, ("G-PB1-RA",), _PB2_METRICS),
    _g("G-PB2-LL", "PB2", JOINT_MOVEMENT, _PB1, _PB2_METRICS),
    _g("G-PB2-RL", "PB2", JOINT_MOVEMENT, _PB1, _PB2_METRICS),
    _g("G-PB3-HEAD", "PB3", JOINT_MOVEMENT, _PB1 + _PB2, S1_METRICS),
    _g("G-PB3-TRUNK", "PB3", JOINT_MOVEMENT, ("G-PB3-HEAD",), S1_METRICS, blocked=("U-1",)),
    _g("G-PB3-POSTURE", "PB3", JOINT_MOVEMENT, ("G-PB3-TRUNK",), S1_METRICS),
    _g("G-PB3-ALL", "PB3", JOINT_MOVEMENT, _PB1 + _PB2 + ("G-PB3-HEAD", "G-PB3-TRUNK", "G-PB3-POSTURE"), S1_METRICS),
    _g("G-PB4A", "PB4", BALANCE, ("G-PB3-ALL",), S1B_METRICS, blocked=("U-2", "D5")),
    _g("G-PB4B", "PB4", BALANCE, ("G-PB4A",), S1B_METRICS, blocked=("TGT-PB4-SH",)),
    _g("G-PB4C", "PB4", BALANCE, ("G-PB4B",), S1B_METRICS + S1_METRICS),
    _g("G-PB5-FINAL", "PB5", COMPOSITE, ("G-PB4C",), S1B_METRICS + S1_METRICS, blocked=("TGT-PB5-L", "TGT-PB5-T")),
    _g("G-PB6A", "PB6", DISTURBANCE, ("G-PB5-FINAL",), ("M12", "M7", "M9"), blocked=("U-7",)),
    _g("G-PB7A", "PB7", GAIT, ("G-PB6A",), ("M11e", "M13", "M3", "M4", "M5a", "M5b", "M5c", "M5d", "M5e", "M5f",
                                            "M5g", "M7", "M8", "M9"), blocked=("TGT-PB7-C",)),
    _g("G-PB7B", "PB7", GAIT, ("G-PB7A",), ("M13", "M7", "M11e", "M9"), blocked=("D8", "U-8")),
    _g("G-PB7C", "PB7", GAIT, ("G-PB7B",), ("M13", "M12", "M7", "M9")),
    _g("G-PB6B", "PB6", DISTURBANCE, ("G-PB6A", "G-PB7C"), ("M12", "M13", "M9")),
    _g("G-PB7D", "PB7", GAIT, ("G-PB7C",), ("M13", "M9"), blocked=("TGT-PB7-F",)),
    _g("G-PB7E", "PB7", GAIT, ("G-PB7D", "G-PB6B"), ("M13", "M8", "M9")),
    _g("G-PB8-CTRL", "PB8", LOCOMOTION, ("G-PB7E",), ("M13", "M9"), blocked=("OD-1", "U-13", "TGT-PB8-V1")),
    GateDef("G-PB8-SUST", "PB8", LOCOMOTION, ("G-PB8-CTRL",), ("M13", "M9"), ("OD-1", "U-13", "TGT-PB8-V2"),
            terminal=True),
    _g("G-PB8-TERR", "PB8", LOCOMOTION, ("G-PB8-SUST",), (), reserved=True),
    _g("G-PB8-NAV", "PB8", LOCOMOTION, ("G-PB8-SUST",), (), reserved=True),
)
GATES_BY_ID = {g.gate_id: g for g in PB_GATES}
PB5_LEVEL_TEMPLATE = "G-PB5-W{level}"


def terminal_gate() -> GateDef:
    """The final gate of the Phase B ladder. It is a real gate (DEF-9 fix), not an ungated forever-stage."""
    t = [g for g in PB_GATES if g.terminal]
    assert len(t) == 1
    return t[0]


def pb_gated_stage_ids(stage_ids) -> list:
    """Every stage of a Phase B ladder is gated, INCLUDING the final one (contrast gated_training.gated_stage_ids)."""
    return list(stage_ids)


def expand_pb5_levels(levels) -> list[GateDef]:
    """Concrete G-PB5-W<level> gates from owner-approved assist levels [TGT-PB5-L], in withdrawal order (strictly
    decreasing, each in (0, 1)). G-PB5-FINAL then requires the last level. No levels are assumed."""
    lv = [float(x) for x in levels]
    if not lv or any(not 0.0 < x < 1.0 for x in lv) or any(a <= b for a, b in pairwise(lv)):
        raise ValueError("levels must be non-empty, in (0, 1) and strictly decreasing")
    out, prev = [], "G-PB4C"
    for x in lv:
        gid = PB5_LEVEL_TEMPLATE.format(level=f"{x:g}")
        out.append(GateDef(gid, "PB5", COMPOSITE, (prev,), S1B_METRICS + S1_METRICS))
        prev = gid
    return out


def gate_status_blockers(gate_id: str, resolved: set) -> list[str]:
    """Items that still block a gate (unresolved U-n / D-n / OD-n / TGT-x), given the set already resolved."""
    g = GATES_BY_ID[gate_id]
    if g.reserved:
        return ["reserved: env hooks not implemented (env_ready=False)"]
    return [b for b in g.blocked_until if b not in resolved]


def validate_registry() -> list[str]:
    errs = []
    for g in PB_GATES:
        for p in g.prerequisites:
            if p not in GATES_BY_ID:
                errs.append(f"{g.gate_id}: unknown prerequisite {p}")
        if g.kind == JOINT_MOVEMENT and not set(S1_METRICS) <= set(g.required_metrics):
            errs.append(f"{g.gate_id}: joint-movement gate lacks the S-1 set")
        if g.kind == BALANCE and not set(S1B_METRICS) <= set(g.required_metrics):
            errs.append(f"{g.gate_id}: balance gate lacks the S-1b set")
    seen = set()
    for g in PB_GATES:                       # registry order is a valid topological order
        missing = [p for p in g.prerequisites if p not in seen]
        if missing:
            errs.append(f"{g.gate_id}: prerequisite listed later: {missing}")
        seen.add(g.gate_id)
    return errs
