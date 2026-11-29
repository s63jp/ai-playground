"""Phase A: the ONE continuation policy for every training entry point (curriculum identity + refusals).

Every route that can create a trained brain calls `decide()` BEFORE it creates a folder, writes a file,
registers a brain, writes a database record or adds a lineage entry:

    route "cli"        scripts/rl_ppo.py train  (fresh, resume, continue_fork, transfer_fork)
    route "lifecycle"  brains/resume.py and brains/transfer_fork.py (Python API and the dashboard)
    route "live"       rl_live/session.py (the dashboard's live training session)

Nothing here trains, loads weights or writes. It reads checkpoint metadata dicts and the curriculum
definitions, and returns a `Decision`.

Curriculum identity (`curriculum_identity/1`) is required on every new checkpoint (rl/checkpoint.py
refuses to write without a valid record). A checkpoint without it is LEGACY: it stays readable (inspect,
load and verify, export, evaluation views, playback) but no training, resume or fork may start from it.

Capability gates (approved Phase A rev 2, R3). A ladder with more than one environment-ready stage may
train only on a route that attaches a capability gate to every transition. Stage budgets on the gated S1
path only schedule WHEN a gate is evaluated; they never advance a stage. Production ladders:

    m7_s1              gates required; trainable only via the CLI gated trainer (fresh, same-run resume),
                       and only while the S1 launch flag is open (it is closed)
    m7_s1_live:<limb>  gates required; the live session has no gated trainer, so it is always refused
    walking            gates required; no gait gate exists, so it is always refused

Test-only ladders exist only when a test registers one through the explicit fixture in tests/conftest.py
(`TEST_LADDERS` is empty in production; a test with no fixtures asserts that).

Rule codes, checked in this order (the first failure is the decision; every failure is in `details`):
    R_BAD_INPUT, R_LEGACY_UNSUPPORTED, R_CURRICULUM_VERSION, R_STAGE_MISMATCH,
    R_S1_LAUNCH_BLOCKED, R_GATES_REQUIRED, R_GATED_LINEAGE, R_LOCOMOTION_REFUSED
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

R_BAD_INPUT = "R_BAD_INPUT"
R_LEGACY_UNSUPPORTED = "R_LEGACY_UNSUPPORTED"
R_CURRICULUM_VERSION = "R_CURRICULUM_VERSION"
R_STAGE_MISMATCH = "R_STAGE_MISMATCH"
R_S1_LAUNCH_BLOCKED = "R_S1_LAUNCH_BLOCKED"
R_GATES_REQUIRED = "R_GATES_REQUIRED"
R_GATED_LINEAGE = "R_GATED_LINEAGE"
R_LOCOMOTION_REFUSED = "R_LOCOMOTION_REFUSED"
RULE_ORDER = (R_BAD_INPUT, R_LEGACY_UNSUPPORTED, R_CURRICULUM_VERSION, R_STAGE_MISMATCH,
              R_S1_LAUNCH_BLOCKED, R_GATES_REQUIRED, R_GATED_LINEAGE, R_LOCOMOTION_REFUSED)

IDENTITY_SCHEMA = "curriculum_identity/1"
IDENTITY_KEY = "curriculum_identity"            # the checkpoint meta key that holds the record

ROUTES = ("cli", "lifecycle", "live")
OPERATIONS = ("fresh", "resume", "continue_fork", "transfer_fork")
SOURCE_OPERATIONS = ("resume", "continue_fork", "transfer_fork")

WALKING = "walking"
M7_S1 = "m7_s1"
M7_PB = "m7_pb"          # Phase B ladder (decision D2)
LIVE_PREFIX = "m7_s1_live:"

# Test-only ladders: id -> LadderSpec. EMPTY in production. Only the explicit pytest fixture adds to it.
TEST_LADDERS: dict = {}


class PolicyError(RuntimeError):
    """A malformed identity record handed to a writer (never a policy decision)."""


@dataclass(frozen=True)
class LadderSpec:
    id: str
    stages: tuple
    gates_required: bool
    s1_family: bool = False
    test_only: bool = False
    pb_family: bool = False          # Phase B ladder m7_pb: launch needs the PB flag AND a launch record (D1)


@dataclass
class Decision:
    accepted: bool
    rule: str | None
    message: str
    route: str
    operation: str
    ladder: LadderSpec | None = None
    start_index: int = 0
    source_identity: dict | None = None
    details: list = field(default_factory=list)      # [{"rule", "message"}] for every failed check

    def as_dict(self) -> dict:
        return {"accepted": self.accepted, "rule": self.rule, "message": self.message,
                "route": self.route, "operation": self.operation,
                "ladder_id": self.ladder.id if self.ladder else None,
                "start_index": self.start_index, "details": list(self.details)}


# ------------------------------------------------------------------------------- ladders
def live_ladder_id(limb_stage_id: str) -> str:
    return f"{LIVE_PREFIX}{limb_stage_id}"


def resolve_ladder(ladder_id) -> LadderSpec:
    """The ladder for an explicit id. Unknown ids raise ValueError (fail closed; nothing is guessed)."""
    from . import curriculum as cur
    if not isinstance(ladder_id, str) or not ladder_id:
        raise ValueError("no curriculum ladder id given")
    if ladder_id in TEST_LADDERS:
        return TEST_LADDERS[ladder_id]
    if ladder_id in (WALKING, "default"):
        return LadderSpec(WALKING, tuple(cur.DEFAULT_STAGES), gates_required=True)
    if ladder_id == M7_S1 and M7_S1 in cur.STAGE_LADDERS:
        return LadderSpec(M7_S1, tuple(cur.STAGE_LADDERS[M7_S1]), gates_required=True, s1_family=True)
    if ladder_id == M7_PB and M7_PB in cur.STAGE_LADDERS:
        return LadderSpec(M7_PB, tuple(cur.STAGE_LADDERS[M7_PB]), gates_required=True, pb_family=True)
    if ladder_id.startswith(LIVE_PREFIX):
        limb = ladder_id[len(LIVE_PREFIX):]
        return LadderSpec(ladder_id, tuple(cur.m7_s1_limb_ladder(limb)), gates_required=True, s1_family=True)
    raise ValueError(f"unknown curriculum ladder {ladder_id!r}")


def _canonical_stage(stage) -> dict:
    return {"id": stage.id, "phase": stage.phase, "env_ready": bool(stage.env_ready)}


def ladder_fingerprint(stages) -> str:
    """SHA-256 over the ordered stage ids, phases and readiness flags (durations excluded by design)."""
    payload = json.dumps([_canonical_stage(s) for s in stages], sort_keys=True, separators=(",", ":"),
                         default=list)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def ladder_version(stages) -> str:
    return f"v1-{ladder_fingerprint(stages)[:12]}"


def _env_ready_count(stages) -> int:
    return sum(1 for s in stages if s.env_ready)


# ------------------------------------------------------------------------------- identity record
def _clean_evidence(gate_evidence) -> dict:
    ev = gate_evidence or {}
    mastered = [{"stage_id": str(m["stage_id"]), "protocol_sha256": m.get("protocol_sha256"),
                 "metrics": dict(m.get("metrics") or {})} for m in (ev.get("mastered") or [])]
    decisions = [{"stage_id": str(d["stage_id"]), "gate": d.get("gate"), "passed": bool(d.get("passed")),
                  "protocol_sha256": d.get("protocol_sha256"), "training_steps": d.get("training_steps"),
                  "metrics": dict(d.get("metrics") or {})} for d in (ev.get("decisions") or [])]
    return {"mastered": mastered, "decisions": decisions}


def make_identity(ladder: LadderSpec, stage_index: int, gate_evidence=None) -> dict:
    """The identity record for a checkpoint written at `stage_index` of `ladder`."""
    stages = ladder.stages
    if not isinstance(stage_index, int) or not 0 <= stage_index < len(stages):
        raise PolicyError(f"stage index {stage_index!r} is outside ladder {ladder.id!r}")
    return {"schema": IDENTITY_SCHEMA, "ladder_id": ladder.id,
            "ladder_fingerprint": ladder_fingerprint(stages), "ladder_version": ladder_version(stages),
            "stage_id": stages[stage_index].id, "stage_index": stage_index,
            "gate_evidence": _clean_evidence(gate_evidence)}


def identity_for_curriculum(ladder_id: str, curriculum, gate_evidence=None) -> dict:
    """Identity of a live Curriculum object, checked against the resolved ladder (the curriculum must be
    running exactly that ladder; a mismatch is a programming error and raises)."""
    ladder = resolve_ladder(ladder_id)
    if ladder_fingerprint(curriculum.stages) != ladder_fingerprint(ladder.stages):
        raise PolicyError(f"the curriculum being saved is not ladder {ladder_id!r}")
    return make_identity(ladder, int(curriculum.index), gate_evidence)


def gate_evidence_from_trainer(trainer) -> dict:
    """Gate evidence recorded by a PPOTrainer: the mastered list and every gate decision so far."""
    decisions = [{"stage_id": r.get("stage_id"), "gate": r.get("gate"), "passed": r.get("passed"),
                  "protocol_sha256": r.get("protocol_sha256"), "training_steps": r.get("training_steps"),
                  "metrics": r.get("metrics")} for r in getattr(trainer, "gate_events", []) or []]
    return _clean_evidence({"mastered": getattr(trainer, "_mastered", []) or [], "decisions": decisions})


def validate_identity(rec) -> list:
    """Structural problems with an identity record ([] when well formed). Does not check compatibility."""
    if not isinstance(rec, dict):
        return ["no curriculum identity record"]
    errs = []
    if rec.get("schema") != IDENTITY_SCHEMA:
        errs.append(f"schema is {rec.get('schema')!r}, expected {IDENTITY_SCHEMA!r}")
    for key, typ in (("ladder_id", str), ("ladder_fingerprint", str), ("ladder_version", str),
                     ("stage_id", str), ("stage_index", int)):
        if not isinstance(rec.get(key), typ) or isinstance(rec.get(key), bool):
            errs.append(f"{key} missing or not {typ.__name__}")
    ev = rec.get("gate_evidence")
    if not isinstance(ev, dict) or not isinstance(ev.get("mastered"), list) \
            or not isinstance(ev.get("decisions"), list):
        errs.append("gate_evidence must hold 'mastered' and 'decisions' lists")
    return errs


def require_valid_identity(rec) -> dict:
    """For writers: the record, or PolicyError when it is missing or malformed."""
    errs = validate_identity(rec)
    if errs:
        raise PolicyError("a new checkpoint needs a valid curriculum identity: " + "; ".join(errs))
    return rec


def source_identity(meta) -> dict | None:
    rec = (meta or {}).get(IDENTITY_KEY)
    return rec if isinstance(rec, dict) else None


def check_identity(rec) -> list:
    """Compatibility of a SOURCE identity with today's curriculum: list of (rule, message), [] when OK."""
    if rec is None:
        return [(R_LEGACY_UNSUPPORTED, ("the checkpoint carries no curriculum identity (legacy brain): it can "
                                        "be inspected, loaded, exported, evaluated and played back, but not "
                                        "trained, resumed or forked"))]
    errs = validate_identity(rec)
    if errs:
        return [(R_LEGACY_UNSUPPORTED, "the checkpoint's curriculum identity is malformed: " + "; ".join(errs))]
    try:
        ladder = resolve_ladder(rec["ladder_id"])
    except ValueError as exc:
        return [(R_CURRICULUM_VERSION, f"the checkpoint's curriculum is not available today: {exc}")]
    out = []
    if rec["ladder_fingerprint"] != ladder_fingerprint(ladder.stages):
        out.append((R_CURRICULUM_VERSION,
                    (f"curriculum {ladder.id!r} changed since this checkpoint (recorded {rec['ladder_version']}, "
                     f"current {ladder_version(ladder.stages)})")))
        return out
    idx, sid = rec["stage_index"], rec["stage_id"]
    if not 0 <= idx < len(ladder.stages) or ladder.stages[idx].id != sid:
        out.append((R_STAGE_MISMATCH, f"stage index {idx} does not name stage {sid!r} on ladder {ladder.id!r}"))
    return out


# ------------------------------------------------------------------------------- the decision
def _gate_capable(route: str, operation: str, ladder: LadderSpec) -> bool:
    """Only the CLI's gated trainer attaches a gate to every transition, and only on the S1 ladder or the Phase B
    ladder m7_pb, for a fresh run or a same-run resume."""
    return route == "cli" and ladder.id in (M7_S1, M7_PB) and operation in ("fresh", "resume")


def _has_gate_evidence(rec, trainer_state) -> bool:
    ev = (rec or {}).get("gate_evidence") or {}
    st = trainer_state or {}
    return bool(ev.get("mastered") or ev.get("decisions") or st.get("_gated") is True or st.get("_mastered")
                or int(st.get("_next_gate_at") or 0) > 0
                or int((st.get("_rehearsal") or {}).get("every") or 0) > 0)


def _process_nonce_matches(launch: dict | None, nonce: str | None) -> bool:
    """M-B11: True only for a non-empty nonce equal to the nonce of a well-formed record."""
    if not nonce or not launch or launch.get("problems") or not launch.get("record"):
        return False
    return str(nonce) == str(launch["record"].get("nonce"))


def decide(route: str, operation: str, *, ladder_id: str | None = None, source_meta: dict | None = None,
           source_trainer_state: dict | None = None, launch: dict | None = None, run_name: str | None = None,
           source_checkpoint_sha256: str | None = None, now=None,
           process_launch_nonce: str | None = None) -> Decision:
    """Accept or refuse one training request. Pure: reads definitions and the given metadata only.

    fresh          `ladder_id` names the ladder to train.
    resume/continue_fork   the ladder is the SOURCE's recorded ladder; a `ladder_id` that differs refuses.
    transfer_fork  the child starts at stage 0 of the source's recorded ladder; a `ladder_id` that differs
                   refuses (a transfer never changes curriculum).

    Phase B (m7_pb, decision D1): accepted only when ``M7_PB_LAUNCH_AUTHORISED`` is True AND ``launch`` (the
    result of ``launch_authorisation.load``) is a valid, unexpired, unconsumed record matching exactly this route,
    operation, ``run_name`` and (for a resume) ``source_checkpoint_sha256``. The record is an input, not a second
    authority; a failure refuses under the existing launch-blocked rule.

    M-B11 (owner decision "Gated Start in dashboard", D11 revised for Phase B only): the flag condition is also met
    for ONE process when ``process_launch_nonce`` (the CLI passes its ``PB_LAUNCH_NONCE`` environment value, which
    the dashboard launcher sets in that child only) equals the nonce of the very record given. The record check
    still applies in full, so a nonce cannot authorise any other record, run or route.
    """
    fails: list = []
    ladder = None
    start = 0
    rec = None

    def done() -> Decision:
        fails.sort(key=lambda f: RULE_ORDER.index(f[0]))
        details = [{"rule": r, "message": m} for r, m in fails]
        if fails:
            return Decision(False, fails[0][0], fails[0][1], route, operation, ladder, start, rec, details)
        return Decision(True, None, "accepted", route, operation, ladder, start, rec, details)

    if route not in ROUTES or operation not in OPERATIONS:
        fails.append((R_BAD_INPUT, f"unknown route/operation {route!r}/{operation!r}"))
        return done()
    if route == "live" and operation != "fresh":
        fails.append((R_BAD_INPUT, "the live session only starts fresh brains"))
        return done()

    if operation in SOURCE_OPERATIONS:
        rec = source_identity(source_meta)
        problems = check_identity(rec)
        if problems:
            fails.extend(problems)
            return done()
        ladder = resolve_ladder(rec["ladder_id"])
        if ladder_id is not None:
            try:
                asked = resolve_ladder(ladder_id).id
            except ValueError as exc:
                asked = None
                fails.append((R_CURRICULUM_VERSION, str(exc)))
            if asked is not None and asked != ladder.id:
                fails.append((R_CURRICULUM_VERSION, f"the source belongs to ladder {ladder.id!r}, not {asked!r}"))
        start = 0 if operation == "transfer_fork" else int(rec["stage_index"])
    else:
        try:
            ladder = resolve_ladder(ladder_id)
        except ValueError as exc:
            fails.append((R_CURRICULUM_VERSION, str(exc)))
            return done()

    if ladder.s1_family:
        from .curriculum import m7_s1_launch_block_reason
        block = m7_s1_launch_block_reason()
        if block:
            fails.append((R_S1_LAUNCH_BLOCKED, f"S1 training is blocked: {block}"))
    if ladder.pb_family:
        from . import curriculum as _cur
        if route != "cli":
            fails.append((R_S1_LAUNCH_BLOCKED, f"Phase B training runs only through the CLI, not the {route} route"))
        elif not (_cur.M7_PB_LAUNCH_AUTHORISED or _process_nonce_matches(launch, process_launch_nonce)):
            fails.append((R_S1_LAUNCH_BLOCKED,
                          "Phase B training is blocked: M7_PB_LAUNCH_AUTHORISED is False (decision D1)"))
        else:
            from .launch_authorisation import check as _launch_check
            why = _launch_check(launch, ladder_id=M7_PB, operation=operation, run_name=run_name,
                                source_checkpoint_sha256=source_checkpoint_sha256, now=now)
            if why:
                fails.append((R_S1_LAUNCH_BLOCKED, f"Phase B training is blocked: {why}"))
    if ladder.gates_required and _env_ready_count(ladder.stages) > 1 and not _gate_capable(route, operation, ladder):
        fails.append((R_GATES_REQUIRED,
                      (f"ladder {ladder.id!r} progresses only through capability gates, and the {route} "
                       f"{operation} route cannot attach a gate to every transition; budget-only progression "
                       "is not allowed (Phase B)")))
    if operation in SOURCE_OPERATIONS and _has_gate_evidence(rec, source_trainer_state) \
            and not _gate_capable(route, operation, ladder):
        fails.append((R_GATED_LINEAGE, (f"the source carries capability-gate state, and the {route} {operation} "
                                        "route would drop its gates, mastered record and retention state")))
    from .capability_gates import locomotion_refusal
    why = locomotion_refusal(ladder.stages)
    if why is not None:
        fails.append((R_LOCOMOTION_REFUSED, f"locomotion training refused: {why}"))
    return done()


# ------------------------------------------------------------------------------- trainer backstop
def _test_ladder_for(stages):
    fp = ladder_fingerprint(stages)
    for spec in TEST_LADDERS.values():
        if ladder_fingerprint(spec.stages) == fp:
            return spec
    return None


def trainer_refusal(stages, *, gated: bool) -> str | None:
    """Defence in depth for PPOTrainer.__init__: an ungated trainer may not progress through more than one
    environment-ready stage unless the ladder is a registered test ladder that declares no gates."""
    if stages is None or gated or _env_ready_count(stages) <= 1:
        return None
    spec = _test_ladder_for(stages)
    if spec is not None and not spec.gates_required:
        return None
    return (f"{R_GATES_REQUIRED}: an ungated trainer cannot progress through a multi-stage ladder; "
            "progression requires a capability gate on every transition")
