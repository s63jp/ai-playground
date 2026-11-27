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
from ..rl.curriculum import M7_S1_LAUNCH_AUTHORISED, M7_S1_STAGES, m7_s1_launch_block_reason
from ..rl.gated_training import GATE_LOG, read_gate_log

ROOT = Path(__file__).resolve().parents[2]
RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$")


def _rl_live_root(cfg: dict) -> Path:
    rl_live_cfg = dict((cfg or {}).get("rl_live") or {})
    return Path(rl_live_cfg.get("out_root") or ROOT / "experiments" / "rl_live")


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
                "s1_limb_stages": [{"id": s.id, "name": s.name} for s in M7_S1_STAGES[1:]]}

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
