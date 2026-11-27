"""Read-only progression report for the curriculum surfaces.

Every stage is reported on five separate axes. None of them is inferred from another:

    environment_configured  the env can express the phase (Stage.env_ready). This is configuration only.
    evaluation_available    an evaluator with recorded bands exists for the stage.
    gate_passed             True / False from a recorded verdict, None when no verdict exists.
    retention_holding       True only when a retention check recorded it holding, else None.
    progression_permitted   the stage is genuinely passed AND the progression guard allows it.

`mastered` is True only when gate_passed AND retention_holding are both True. Environment readiness
never implies mastery.

Nothing here trains, loads weights or writes records. It reads the capability evidence and the
verdicts it is given, and reports them.
"""
from __future__ import annotations

from . import capability_gates as cg
from . import curriculum as cur

WALKING = "walking"
M7_S1 = "m7_s1"
CAPABILITY = "capability"


def _entry(stage_id: str, name: str, *, env_configured: bool, evaluation_available: bool,
           gate_passed, retention_holding, progression_permitted: bool, note: str) -> dict:
    mastered = gate_passed is True and retention_holding is True
    return {
        "id": stage_id,
        "name": name,
        "environment_configured": bool(env_configured),
        "evaluation_available": bool(evaluation_available),
        "gate_passed": gate_passed,
        "retention_holding": retention_holding,
        "mastered": bool(mastered),
        "progression_permitted": bool(progression_permitted),
        "note": note,
    }


def walking_ladder() -> dict:
    refusal = cg.locomotion_refusal(cur.DEFAULT_STAGES)
    stages = [
        _entry(s.id, s.name, env_configured=s.env_ready, evaluation_available=False,
               gate_passed=None, retention_holding=None, progression_permitted=False,
               note=("reserved: env hook not implemented" if not s.env_ready else
                     "walking task: no evaluator and no gate defined on this stage"))
        for s in cur.DEFAULT_STAGES
    ]
    return {
        "ladder": WALKING,
        "label": "Walking / environment phases (DEFAULT_STAGES)",
        "role": "locomotion environment phases; the walking ladder is the default when no ladder is named",
        "locomotion_refusal": refusal,
        "stages": stages,
    }


def m7_s1_ladder(verdicts: dict) -> dict:
    stages = []
    for s in cur.M7_S1_STAGES:
        verdict = verdicts.get(s.id)
        if verdict is None:
            gate_passed = None
        else:
            gate_passed = verdict.get("mastered") is True
        stages.append(_entry(
            s.id, s.name, env_configured=s.env_ready, evaluation_available=True,
            gate_passed=gate_passed, retention_holding=None, progression_permitted=False,
            note=("limb learning, not locomotion; S1 launch authorised flag: "
                  + ("open" if cur.M7_S1_LAUNCH_AUTHORISED else "closed")),
        ))
    return {
        "ladder": M7_S1,
        "label": "M7 limb-learning stages (M7_S1_STAGES)",
        "role": "individual limb and head/trunk learning; zero locomotion target on every stage",
        "launch_blocked_reason": cur.m7_s1_launch_block_reason(),
        "stages": stages,
    }


def capability_ladder(evidence=None, verdicts: dict | None = None) -> dict:
    evidence = cg.capability_evidence() if evidence is None else set(evidence)
    verdicts = verdicts or {}
    stages = []
    for st in cg.CAPABILITY_LADDER:
        status = cg.evaluate_stage(st.id, evidence, verdicts)["status"]
        env_ok = bool(st.members) and all(
            any(s.id == m and s.env_ready for s in cur.M7_S1_STAGES) for m in st.members)
        passed = status == "passed"
        stages.append(_entry(
            st.id, st.name, env_configured=env_ok, evaluation_available=st.gate is not None,
            gate_passed=(True if passed else (False if status == "failed" else None)),
            # A capability record is written only after the retention check holds at its transition.
            retention_holding=True if passed else None,
            progression_permitted=passed,
            note=(f"status {status}" + (f": {st.blocker}" if st.blocker else "")),
        ))
    return {
        "ladder": CAPABILITY,
        "label": "Capability progression gates (CAPABILITY_LADDER)",
        "role": "C1-C6 progression; a stage passes only on recorded evidence",
        "locomotion_permitted": dict(zip(("permitted", "reason"), cg.may_start_locomotion(evidence))),
        "stages": stages,
    }


def build_report(verdicts: dict | None = None, evidence=None) -> dict:
    """The full read-only report: three ladders, each stage on the five axes."""
    verdicts = verdicts or {}
    return {
        "ladders": [walking_ladder(), m7_s1_ladder(verdicts), capability_ladder(evidence, verdicts)],
        "guard": {
            "rule": "locomotion requires every C1-C5 capability to pass on recorded evidence",
            "enforced_in": "rl/ppo.py PPOTrainer.__init__ (every training launch path)",
        },
    }


WALKING_IDS = {s.id for s in cur.DEFAULT_STAGES}
M7_IDS = {s.id for s in cur.M7_S1_STAGES}


def _ladder_id(name: str) -> str:
    """The CLI writes the walking ladder as 'default' (its --stages default); map it to WALKING."""
    return WALKING if name == "default" else name


def checkpoint_ladder(path) -> dict:
    """Which curriculum a checkpoint belongs to. Read-only: parses the file's metadata only, without
    loading weights or verifying the content hash (playback does that).

    Order of evidence: the ladder recorded in the checkpoint meta (`stage_ladder`), then the run's
    config.json, then an unambiguous stage id. A stage id shared by two ladders ('standing') is never
    used to guess. Returns {"ladder": id or None, "source": how it was found, "stage_id": ...}."""
    import json
    from pathlib import Path
    p = Path(path)
    try:
        meta = json.loads(p.read_text(encoding="utf-8")).get("meta") or {}
    except (OSError, ValueError):
        return {"ladder": None, "source": "unreadable", "stage_id": None}
    stage_id = (meta.get("curriculum") or {}).get("stage_id") or meta.get("stage")
    recorded = meta.get("stage_ladder")
    if recorded:
        return {"ladder": _ladder_id(recorded), "source": "recorded", "stage_id": stage_id}
    cfg_file = p.parent / "config.json"
    if cfg_file.is_file():
        try:
            run_ladder = json.loads(cfg_file.read_text(encoding="utf-8")).get("stage_ladder")
        except (OSError, ValueError):
            run_ladder = None
        if run_ladder:
            return {"ladder": _ladder_id(run_ladder), "source": "run config", "stage_id": stage_id}
    if stage_id in WALKING_IDS and stage_id not in M7_IDS:
        return {"ladder": WALKING, "source": "inferred from stage id", "stage_id": stage_id}
    if stage_id in M7_IDS and stage_id not in WALKING_IDS:
        return {"ladder": M7_S1, "source": "inferred from stage id", "stage_id": stage_id}
    return {"ladder": None, "source": "unrecorded", "stage_id": stage_id}


def ladder_stages(ladder_id: str) -> tuple:
    """The stage tuple of a recorded ladder id. Unknown ids raise (fail closed).

    READ-ONLY reporting helper. Training paths never use it: since Phase A every training route resolves
    its ladder through rl/continuation_policy.py (the checkpoint's curriculum identity, never a guess)."""
    if ladder_id == WALKING:
        return tuple(cur.DEFAULT_STAGES)
    if ladder_id == M7_S1:
        return tuple(cur.M7_S1_STAGES)
    if ladder_id in cur.STAGE_LADDERS:          # the launcher's own registry, nothing else
        return tuple(cur.STAGE_LADDERS[ladder_id])
    raise ValueError(f"unknown curriculum {ladder_id!r}: refusing to guess its stages")


def ladder_from_meta(meta: dict) -> str:
    """The ladder a checkpoint's meta belongs to. Only the recorded tag or an unambiguous stage id is
    used; a shared stage id ('standing') with no recorded tag is refused rather than guessed.

    READ-ONLY reporting helper (it may infer from an unambiguous stage id). Training paths never use it:
    since Phase A they take the ladder from the curriculum identity via rl/continuation_policy.py."""
    meta = meta or {}
    recorded = meta.get("stage_ladder")
    if recorded:
        return _ladder_id(recorded)
    stage_id = (meta.get("curriculum") or {}).get("stage_id") or meta.get("stage")
    if stage_id in WALKING_IDS and stage_id not in M7_IDS:
        return WALKING
    if stage_id in M7_IDS and stage_id not in WALKING_IDS:
        return M7_S1
    raise ValueError("checkpoint curriculum is unrecorded and cannot be inferred from its stage "
                     f"({stage_id!r}): refusing to choose a ladder for it")
