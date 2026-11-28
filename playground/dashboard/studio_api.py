"""Studio read surface (Stage 1 of the dashboard-as-control-centre plan): READ-ONLY views of the
brain registry, the held-out evaluation records, the capability ladder, the S1 launch gate and the
capability-gate decision log. Nothing here trains, writes, loads weights or changes a gate.

Every route validates its path parameters before any filesystem path is built, so a brain uid or run
name cannot escape its folder. A malformed identifier is a 400, an unknown one a 404.
"""
from __future__ import annotations

import re
from pathlib import Path

from fastapi import HTTPException

from ..brains.evaluations import list_evaluations
from ..brains.registry import UUID4_RE, BrainRegistry
from ..brains.registry import default_root as brains_default_root
from ..rl.capability_gates import CAPABILITY_LADDER, evaluate_stage
from ..rl.curriculum import (
    M7_S1_LAUNCH_AUTHORISED,
    M7_S1_STAGES,
    m7_s1_launch_block_reason,
)
from ..rl.evidence_reader import UI_TEXT, default_inputs, pb0_readiness, read_evidence
from ..rl.gated_training import GATE_LOG, read_gate_log
from ..rl.pb_gates import PB_GATES

ROOT = Path(__file__).resolve().parents[2]
RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$")


def _rl_live_root(cfg: dict) -> Path:
    rl_live_cfg = dict((cfg or {}).get("rl_live") or {})
    return Path(rl_live_cfg.get("out_root") or ROOT / "experiments" / "rl_live")


def phase_b_curriculum(cfg: dict | None = None) -> dict:
    """Phase B gate statuses from recorded evidence only (rl/evidence_reader.py, read-only).

    Evidence inputs come from cfg["phase_b"] ("gate_logs", "commitments", "bands", "known_evaluators"); none are
    configured until their storage paths are decided (ER-6), so every gate reads "absent". Only `confirmed` counts;
    `dev_passed` is shown as "awaiting confirmation" (D10). PB0 readiness is reported separately, never as a
    capability status. Nothing here is consulted by decide()."""
    cfg = cfg or {}
    pb = dict(cfg.get("phase_b") or {})
    sealed = ROOT / "pb_sealed"
    pb.setdefault("commitments", sorted(str(p) for p in (sealed / "commitments").glob("*.json")))
    pb.setdefault("bands", sorted(str(p) for p in (sealed / "bands").glob("*.json")))
    pb.setdefault("known_evaluators", [["pb_eval", "1"]])
    pb.setdefault("gate_logs", sorted(str(p) for p in (ROOT / "experiments" / "rl").glob("pb_*/gate_log.jsonl")))
    root = brains_default_root(cfg)
    inputs = default_inputs(root, gate_logs=[Path(p) for p in pb.get("gate_logs", [])],
                            commitment_files=[Path(p) for p in pb.get("commitments", [])],
                            bands_files=[Path(p) for p in pb.get("bands", [])],
                            known_evaluators=frozenset(tuple(x) for x in pb.get("known_evaluators", [])))
    brains = [r["brain_uid"] for r in BrainRegistry(root).scan() if r.get("status") == "ok" and r.get("brain_uid")]
    ev = read_evidence(inputs, [g.gate_id for g in PB_GATES], brains)
    by_gate: dict = {}
    for st in ev["statuses"]:
        by_gate.setdefault(st["gate_id"], []).append(st)
    gates = []
    for g in PB_GATES:
        per_brain = by_gate.get(g.gate_id, [])
        shown = next((s["status"] for s in per_brain if s["status"] == "confirmed"), None) or             next((s["status"] for s in per_brain if s["status"] != "absent"), "absent")
        gates.append({"gate_id": g.gate_id, "stage": g.stage, "kind": g.kind,
                      "prerequisites": list(g.prerequisites), "blocked_until": list(g.blocked_until),
                      "reserved": g.reserved, "terminal": g.terminal, "status": shown,
                      "ui_text": UI_TEXT[shown], "brains": per_brain})
    return {"ladder": "m7_pb (not yet defined: decision D2, milestone M-B7.4)", "gates": gates,
            "pb0_readiness": pb0_readiness(), "problems": ev["problems"],
            "note": "Only confirmed evidence counts. A development pass is shown as awaiting confirmation."}


def register_studio_routes(app, cfg: dict | None = None):
    cfg = cfg or {}

    @app.get("/api/studio/safety")
    def studio_safety():
        """The S1 launch gate as the server enforces it (the same check the live session runs)."""
        return {"m7_s1_launch_authorised": M7_S1_LAUNCH_AUTHORISED,
                "launch_block_reason": m7_s1_launch_block_reason()}

    @app.get("/api/studio/brains")
    def studio_brains():
        """Every registered brain, verified against its manifest and artefact (read-only)."""
        root = brains_default_root(cfg)
        return {"root": str(root), "brains": BrainRegistry(root).scan()}

    @app.get("/api/studio/brains/{brain_uid}/evaluations")
    def studio_brain_evaluations(brain_uid: str):
        if not UUID4_RE.match(brain_uid):
            raise HTTPException(400, "brain_uid must be a UUIDv4")
        root = brains_default_root(cfg)
        if not (root / "manifests" / f"{brain_uid}.json").is_file():
            raise HTTPException(404, f"no registered brain {brain_uid}")
        return {"brain_uid": brain_uid, "evaluations": list_evaluations(root, brain_uid=brain_uid)}

    @app.get("/api/studio/curriculum")
    def studio_curriculum():
        """The C1-C6 ladder with each stage's gate status computed from recorded evidence only.
        No stage is reported passed unless a verdict proves it; nothing is invented here."""
        passed: set = set()
        verdicts: dict = {}
        stages = []
        for st in CAPABILITY_LADDER:
            status = evaluate_stage(st.id, passed, verdicts)
            stages.append({"id": st.id, "order": st.order, "name": st.name,
                           "prerequisites": list(st.prerequisites), "gate": st.gate,
                           "members": list(st.members), "status": status["status"],
                           "reason": status.get("reason"), "blocker": st.blocker})
        return {"stages": stages,
                "s1_limb_stages": [{"id": s.id, "name": s.name} for s in M7_S1_STAGES[1:]],
                "phase_b": phase_b_curriculum(cfg)}

    @app.get("/api/studio/gates/{run}")
    def studio_gate_log(run: str):
        """The capability-gate decision log of one run (pass, fail and retention checks, verbatim)."""
        if not RUN_NAME_RE.match(run):
            raise HTTPException(400, "run name must be letters, digits, '_', '.' or '-'")
        base = _rl_live_root(cfg).resolve()
        run_dir = (base / run).resolve()
        if run_dir.parent != base:
            raise HTTPException(400, "run must name a folder directly under the RL live experiments")
        if not (run_dir / GATE_LOG).is_file():
            raise HTTPException(404, f"no gate log for run {run}")
        return {"run": run, "gate_log": GATE_LOG, "entries": read_gate_log(run_dir)}
