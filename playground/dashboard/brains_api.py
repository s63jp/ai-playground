"""Brain management routes (dashboard Stage 2).

Thin HTTP layer over the EXISTING lifecycle in playground/brains/* (registry, load, writer, resume,
transfer_fork, aipg, profiles). Nothing here re-implements lifecycle logic. The routes add what an HTTP
surface needs and the lifecycle does not provide on its own:

  * path and identifier validation before any filesystem path is built,
  * a mapping from lifecycle refusal rules to HTTP status codes (a refusal is never a 200).

Phase A: resume, fork and transfer default to a dry run that runs the lifecycle's OWN preflight
(`brains.resume.preflight_continue`, `brains.transfer_fork.preflight_transfer`) against the same live
environment the real call uses, and writes nothing. The real call (`"dry_run": false`) runs exactly that
preflight again before it trains or writes, so an accepted dry run means the real operation passes the
same checks: the verified source load, the continuation policy (legacy, curriculum version, stage, S1
launch block, capability gates, gated lineage, locomotion), the output folder and, for a transfer, the
compatibility law and the in-memory surgery with its round-trip proof. Training is never started by a
read route.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import HTTPException, Request

from ..brains.aipg import MAX_PACKAGE_BYTES, export_brain, import_brain
from ..brains.evaluations import (DIRECTIONS, compare_evaluations, get_evaluation, list_evaluations,
                                  regression_report, retention_evidence)
from ..brains.load import find_record, load_brain
from ..brains.profiles import ProfileError, check_profile, validate_profiles
from ..brains.registry import BRAIN_ID_RE, STATUS_OK, UUID4_RE, BrainRegistry
from ..brains.registry import default_root as brains_default_root
from ..brains.resume import (GATED_ORIGIN, S1_STAGE_PREFIX, continue_fork_rl_brain, preflight_continue,
                             resume_rl_brain)
from ..brains.transfer_fork import assess_compatibility, preflight_transfer, transfer_rl_brain
from ..brains.writer import register_brain
from ..config import resolve_path

MAX_LINEAGE_DEPTH = 256

# refusal rule -> HTTP status. Anything not listed is a 422: the request was understood and refused.
_STATUS_FOR_RULE = {
    "R_BAD_INPUT": 400, "R_INVALID_UID": 400, "R_PROFILE_MALFORMED": 400, "R_BAD_OUTPUT": 400,
    "R_UNKNOWN_UID": 404, "R_BASELINE": 404,
    "R_BRAIN_ID_TAKEN": 409, "R_DUPLICATE_UID": 409, "R_DUPLICATE_IDENTITY": 409, "R_UID_CONFLICT": 409,
    "R_LOCK": 423, "R_LAUNCH_BLOCKED": 409, "R_GATED_LINEAGE": 409,
    # Phase A continuation policy (rl/continuation_policy.py)
    "R_LEGACY_UNSUPPORTED": 409, "R_CURRICULUM_VERSION": 409, "R_STAGE_MISMATCH": 409,
    "R_S1_LAUNCH_BLOCKED": 409, "R_GATES_REQUIRED": 409, "R_LOCOMOTION_REFUSED": 409,
    "R_PACKAGE_UNREADABLE": 422,
    "R_EVAL_BAD_INPUT": 400, "R_EVAL_PROTOCOL": 400, "R_EVAL_METRICS": 400, "R_EVAL_SUBJECT": 400,
    "R_EVAL_NOT_FOUND": 404, "R_EVAL_UNREGISTERED": 404, "R_EVAL_BASELINE": 404,
    "R_EVAL_EXISTS": 409, "R_EVAL_LOCK": 423, "R_NO_PARENT": 409,
}


def _exp_root(cfg: dict) -> Path:
    return resolve_path(cfg, cfg["database"]).parent


def _raise_for(result: dict):
    """Turn a lifecycle refusal into an HTTP error that carries its rule and message verbatim."""
    rule = result.get("rule") or "R_REFUSED"
    raise HTTPException(_STATUS_FOR_RULE.get(rule, 422),
                        {"rule": rule, "message": result.get("message", "refused"), "result": result})


def _uid(brain_uid: str) -> str:
    if not isinstance(brain_uid, str) or not UUID4_RE.match(brain_uid):
        raise HTTPException(400, {"rule": "R_INVALID_UID", "message": "brain_uid must be a UUIDv4"})
    return brain_uid


def _manifest(root: Path, brain_uid: str) -> dict:
    """The stored manifest of a registered brain. Integrity is checked by the registry scan separately."""
    path = root / "manifests" / f"{brain_uid}.json"
    if not path.is_file():
        raise HTTPException(404, {"rule": "R_UNKNOWN_UID", "message": f"no registered brain has uid {brain_uid}"})
    return json.loads(path.read_text(encoding="utf-8"))


def _relative_artefact(exp_root: Path, rel) -> Path:
    """An artefact path given by the client: relative, no '..', and inside the experiments tree."""
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise HTTPException(400, {"rule": "R_BAD_INPUT", "message": "artefact_path must be a relative path without '..'"})
    target = (exp_root / rel).resolve()
    if not target.is_relative_to(exp_root.resolve()) or not target.is_file():
        raise HTTPException(400, {"rule": "R_BAD_INPUT", "message": "artefact_path must name an existing file inside the experiments tree"})
    return target


def _public_loaded(res: dict) -> dict:
    """The loaded brain's public description: no native objects, no weights."""
    return {k: res.get(k) for k in (
        "status", "brain_uid", "brain_id", "brain_type", "identity_sha256", "contract_sha256",
        "contract_check", "artefact_path", "source_artefact_sha256", "lineage", "training",
        "compatibility", "architecture")}


def register_brain_routes(app, cfg: dict | None = None):
    cfg = cfg or {}

    def root() -> Path:
        return brains_default_root(cfg)

    # ------------------------------------------------------------ read-only
    @app.get("/api/brains")
    def brains_list(q: str | None = None, type: str | None = None, status: str | None = None):
        """Every registered brain, verified. Search is server-side over brain_id and uid."""
        records = BrainRegistry(root()).scan()
        if type:
            records = [r for r in records if r.get("brain_type") == type]
        if status:
            records = [r for r in records if r.get("status") == status]
        if q:
            needle = q.lower()
            records = [r for r in records if needle in str(r.get("brain_id") or "").lower()
                       or needle in str(r.get("brain_uid") or "").lower()]
        return {"root": str(root()), "count": len(records), "brains": records}

    @app.get("/api/brains/{brain_uid}")
    def brains_detail(brain_uid: str):
        """Metadata, architecture, lineage summary and integrity status of one brain (read-only)."""
        _uid(brain_uid)
        rec = find_record(root(), brain_uid)
        if rec is None:
            raise HTTPException(404, {"rule": "R_UNKNOWN_UID", "message": f"no registered brain has uid {brain_uid}"})
        manifest = _manifest(root(), brain_uid)
        return {"record": rec, "manifest": manifest,
                "children": _children(root(), brain_uid)}

    @app.get("/api/brains/{brain_uid}/lineage")
    def brains_lineage(brain_uid: str):
        """The ancestor chain (nearest parent first) and the direct children of a brain."""
        _uid(brain_uid)
        _manifest(root(), brain_uid)
        ancestors = []
        seen = {brain_uid}
        current = brain_uid
        for _ in range(MAX_LINEAGE_DEPTH):
            parent = (_manifest(root(), current).get("lineage") or {}).get("parent_brain_uid")
            if not parent:
                break
            if parent in seen:
                raise HTTPException(500, {"rule": "R_LINEAGE_CYCLE", "message": "the lineage contains a cycle"})
            seen.add(parent)
            ancestors.append(_summary(root(), parent))
            current = parent
        return {"brain_uid": brain_uid, "ancestors": ancestors, "children": _children(root(), brain_uid)}

    @app.get("/api/brains/{brain_uid}/history")
    def brains_history(brain_uid: str):
        """Training run and checkpoint history recorded in the manifest (read-only)."""
        _uid(brain_uid)
        manifest = _manifest(root(), brain_uid)
        training = manifest.get("training") or {}
        return {"brain_uid": brain_uid, "training_run_id": training.get("training_run_id"),
                "history": training.get("history") or []}

    @app.get("/api/brains/{brain_uid}/profiles")
    def brains_profiles(brain_uid: str, target_agent: str | None = None,
                        target_contract_version: int | None = None):
        """Declared compatibility profiles, each checked against an optional target. Declared at
        registration and never inferred; a malformed declaration is reported, not hidden."""
        _uid(brain_uid)
        manifest = _manifest(root(), brain_uid)
        declared = (manifest.get("compatibility") or {}).get("profiles") or []
        out = {"brain_uid": brain_uid, "profiles": declared, "checks": []}
        if target_agent is not None and target_contract_version is not None:
            for profile in declared:
                try:
                    out["checks"].append({"profile": profile.get("name"), **check_profile(
                        profile, target_contract_version=int(target_contract_version),
                        target_agent=target_agent)})
                except ProfileError as exc:
                    out["checks"].append({"profile": profile.get("name"), "outcome": "malformed",
                                          "message": str(exc)})
        return out

    @app.post("/api/brains/{brain_uid}/load")
    def brains_load(brain_uid: str):
        """Load and verify a brain (native checks against its registered contract). Writes nothing."""
        _uid(brain_uid)
        res = load_brain(root(), brain_uid, env=None)
        if res.get("status") != "loaded":
            _raise_for(res)
        return _public_loaded(res)

    @app.post("/api/brains/{brain_uid}/transfer/assess")
    def brains_transfer_assess(brain_uid: str, body: dict | None = None):
        """Compatibility of this brain with a target agent's live contract. Pure: reads and writes nothing."""
        _uid(brain_uid)
        body = body or {}
        target = _target_env(body)
        from ..rl.checkpoint import _contract_fingerprint
        fingerprint = _contract_fingerprint(target)
        src = load_brain(root(), brain_uid, env=None)
        if src.get("status") != "loaded":
            _raise_for(src)
        return {"brain_uid": brain_uid, "target_agent": body.get("target_agent"),
                "assessment": assess_compatibility(src["native"]["meta"]["contract"], fingerprint)}

    # ------------------------------------------------------------ writes (validated)
    @app.post("/api/brains/register")
    def brains_register(body: dict | None = None):
        """Register an existing artefact (for example a saved checkpoint) as a brain. Never overwrites:
        a duplicate id or uid is refused by the writer (409)."""
        body = body or {}
        exp = _exp_root(cfg)
        artefact = _relative_artefact(exp, body.get("artefact_path"))
        rel = artefact.relative_to(exp.resolve()).as_posix()
        result = register_brain(root(), rel, brain_type=body.get("brain_type") or "",
                                brain_id=body.get("brain_id") or "",
                                parent_brain_uid=body.get("parent_brain_uid"),
                                training_run_id=body.get("training_run_id"),
                                compatibility_profiles=body.get("compatibility_profiles"))
        if result.get("status") != "registered":
            _raise_for(result)
        return result

    @app.post("/api/brains/{brain_uid}/export")
    def brains_export(brain_uid: str, body: dict | None = None):
        """Export a brain to a .aipg package inside the experiments tree (never over an existing file)."""
        _uid(brain_uid)
        rec = find_record(root(), brain_uid)
        if rec is None:
            raise HTTPException(404, {"rule": "R_UNKNOWN_UID", "message": f"no registered brain has uid {brain_uid}"})
        out_dir = _exp_root(cfg) / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{rec['brain_id']}-{brain_uid[:8]}.aipg"
        if out.exists():
            raise HTTPException(409, {"rule": "R_BAD_OUTPUT", "message": f"{out.name} already exists; export never overwrites"})
        result = export_brain(root(), brain_uid, out, resumable=bool((body or {}).get("resumable", False)))
        if result.get("status") != "exported":
            _raise_for(result)
        return {"exported_to": str(out), "result": result}

    @app.post("/api/brains/import")
    async def brains_import(request: Request):
        """Import a .aipg package sent as the raw request body. The package is validated by the importer
        (structure, checksums, contract, identity, id and uid conflicts); the upload is capped in size."""
        name = request.headers.get("x-filename", "upload.aipg")
        if not name.endswith(".aipg") or "/" in name or "\\" in name or ".." in name:
            raise HTTPException(400, {"rule": "R_BAD_INPUT", "message": "the package file name must end in .aipg"})
        incoming = root() / "incoming"
        incoming.mkdir(parents=True, exist_ok=True)
        dest = incoming / f"{uuid.uuid4().hex}.aipg"
        size = 0
        try:
            with open(dest, "wb") as fh:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_PACKAGE_BYTES:
                        raise HTTPException(413, {"rule": "R_PACKAGE_STRUCTURE",
                                                  "message": "the package exceeds the permitted size"})
                    fh.write(chunk)
            if size == 0:
                raise HTTPException(400, {"rule": "R_BAD_INPUT", "message": "the request body is empty"})
            result = import_brain(root(), dest)
            if result.get("status") not in ("imported", "unchanged"):
                _raise_for(result)
            return {"source_name": name, "result": result}
        finally:
            dest.unlink(missing_ok=True)

    @app.post("/api/brains/{brain_uid}/resume")
    def brains_resume(brain_uid: str, body: dict | None = None):
        """Plan (default) or run the next checkpoint of the brain's own training run."""
        return _continue(brain_uid, body or {}, fork=False)

    @app.post("/api/brains/{brain_uid}/fork")
    def brains_fork(brain_uid: str, body: dict | None = None):
        """Plan (default) or run an independent continuation from the brain's weights."""
        return _continue(brain_uid, body or {}, fork=True)

    @app.post("/api/brains/{brain_uid}/transfer")
    def brains_transfer(brain_uid: str, body: dict | None = None):
        """Plan (default) or run a transfer-fork into a compatible target architecture."""
        _uid(brain_uid)
        body = body or {}
        dry_run = bool(body.get("dry_run", True))
        target = _target_env(body)
        new_id = body.get("new_brain_id") or ""
        if not BRAIN_ID_RE.match(str(new_id)):
            raise HTTPException(400, {"rule": "R_BAD_INPUT", "message": "new_brain_id must be 1-60 letters, digits, '_' or '-'"})
        out_dir = _output_folder(body.get("out_dir"), cfg)
        # the lifecycle's own preflight: the real call below runs exactly this again before it writes
        pre = preflight_transfer(root(), brain_uid, target_env=target, target_agent=body["target_agent"],
                                 out_dir=out_dir, new_brain_id=new_id, profile=body.get("profile"))
        if pre.get("status") != "accepted":
            _raise_for(pre)
        if dry_run:
            return {"dry_run": True, **pre, "written": []}
        result = transfer_rl_brain(root(), brain_uid, target_env=target, target_agent=body["target_agent"],
                                   out_dir=out_dir, new_brain_id=new_id,
                                   profile=body.get("profile"))
        if result.get("status") != "transferred":
            _raise_for(result)
        return {"dry_run": False, "result": result}

    # ------------------------------------------------------------ evaluations (M-G): read and compare only
    # Every route here reads or compares existing records (brains/evaluations.py). None writes anything.
    def _run_dir(uid: str) -> Path:
        """The training run folder of a registered brain, from its verified manifest. It must sit inside
        the experiments tree, otherwise the retention log is not read."""
        m = _manifest(root(), uid)
        rel = (m.get("artefact") or {}).get("path") or ""
        exp = root().parent.resolve()
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise HTTPException(409, {"rule": "R_BAD_OUTPUT", "message": "the manifest artefact path is not usable"})
        target = (exp / rel).resolve()
        if not target.is_relative_to(exp):
            raise HTTPException(409, {"rule": "R_BAD_OUTPUT", "message": "the manifest artefact is outside the experiments tree"})
        return target.parent

    def _metric_specs(text: str) -> list:
        """'name:higher,other:lower' -> [(name, direction)]. Anything else is refused as bad input."""
        specs = []
        for part in (text or "").split(","):
            name, _, direction = part.strip().partition(":")
            if not name or direction not in DIRECTIONS:
                raise HTTPException(400, {"rule": "R_EVAL_METRICS",
                                          "message": "metrics must be name:higher or name:lower, comma-separated"})
            specs.append((name, direction))
        if not specs:
            raise HTTPException(400, {"rule": "R_EVAL_METRICS", "message": "at least one metric is required"})
        return specs

    @app.get("/api/brains/{brain_uid}/evaluations")
    def brains_evaluations(brain_uid: str):
        """Every evaluation record of one brain, oldest first. Invalid (tampered) records are reported."""
        _uid(brain_uid)
        _manifest(root(), brain_uid)
        return {"brain_uid": brain_uid, "evaluations": list_evaluations(root(), brain_uid=brain_uid)}

    @app.get("/api/brains/{brain_uid}/evaluations/{evaluation_uid}")
    def brains_evaluation_detail(brain_uid: str, evaluation_uid: str):
        """One evaluation record with its protocol, seeds, metrics and verdict."""
        _uid(brain_uid)
        _manifest(root(), brain_uid)
        res = get_evaluation(root(), evaluation_uid, brain_uid=brain_uid)
        if res.get("status") == "refused":
            _raise_for(res)
        return res

    @app.get("/api/baselines/{name}/evaluations")
    def baseline_evaluations(name: str):
        """Evaluation records of a protected baseline, by reference (read-only)."""
        if not BRAIN_ID_RE.match(name):
            raise HTTPException(400, {"rule": "R_BAD_INPUT", "message": "baseline name is not valid"})
        return {"baseline": name, "evaluations": list_evaluations(root(), baseline=name)}

    @app.post("/api/evaluations/compare")
    def evaluations_compare(body: dict | None = None):
        """Compare two subjects ({brain_uid} or {baseline}) under one identical protocol."""
        body = body or {}
        protocol = body.get("protocol")
        if not isinstance(protocol, dict):
            raise HTTPException(400, {"rule": "R_EVAL_PROTOCOL", "message": "protocol must be an object"})
        raw = body.get("metric_specs")
        if not isinstance(raw, list) or not raw or not all(
                isinstance(s, (list, tuple)) and len(s) == 2 and isinstance(s[0], str) for s in raw):
            raise HTTPException(400, {"rule": "R_EVAL_METRICS",
                                      "message": "metric_specs must be a list of [name, 'higher'|'lower']"})
        tolerance = body.get("tolerance", 0.0)
        res = compare_evaluations(root(), body.get("child"), body.get("parent"), protocol=protocol,
                                  metric_specs=[(s[0], s[1]) for s in raw], tolerance=tolerance,
                                  baselines_root=None)
        if res.get("status") == "refused":
            _raise_for(res)
        return res

    @app.get("/api/brains/{brain_uid}/retention")
    def brains_retention(brain_uid: str):
        """Gate verdicts in M-G and the trainer's per-check retention log for this brain's run."""
        _uid(brain_uid)
        _manifest(root(), brain_uid)
        return retention_evidence(root(), brain_uid, _run_dir(brain_uid))

    @app.get("/api/brains/{brain_uid}/regression")
    def brains_regression(brain_uid: str, metrics: str = "", tolerance: float = 0.0):
        """This brain against its registered parent, under every protocol it has a valid record for."""
        _uid(brain_uid)
        parent = ((_manifest(root(), brain_uid).get("lineage") or {}).get("parent_brain_uid"))
        if not parent:
            raise HTTPException(409, {"rule": "R_NO_PARENT", "message": "this brain has no registered parent to regress against"})
        if isinstance(tolerance, bool) or tolerance < 0:
            raise HTTPException(400, {"rule": "R_EVAL_METRICS", "message": "tolerance must be a non-negative number"})
        return regression_report(root(), brain_uid, parent, metric_specs=_metric_specs(metrics),
                                 tolerance=tolerance)

    # ------------------------------------------------------------ helpers bound to this app
    def _continue(brain_uid: str, body: dict, *, fork: bool) -> dict:
        _uid(brain_uid)
        dry_run = bool(body.get("dry_run", True))
        new_id = body.get("new_brain_id") or ""
        if not BRAIN_ID_RE.match(str(new_id)):
            raise HTTPException(400, {"rule": "R_BAD_INPUT", "message": "new_brain_id must be 1-60 letters, digits, '_' or '-'"})
        steps = body.get("additional_steps")
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
            raise HTTPException(400, {"rule": "R_BAD_INPUT", "message": "additional_steps must be a non-negative integer"})
        out_dir = _output_folder(body.get("out_dir"), cfg)
        # The lifecycle's own preflight against the same live environment the real run uses: the real
        # call below runs exactly this again before it trains, so an accepted plan is a true prediction.
        from ..rl.env import LocoEnv
        env = LocoEnv()
        pre = preflight_continue(root(), brain_uid, env=env, out_dir=out_dir, additional_steps=steps,
                                 new_brain_id=new_id, fork=fork)
        if pre.get("status") not in ("accepted", "source_reference"):
            _raise_for(pre)
        if dry_run:
            return {"dry_run": True, **pre, "written": []}
        call = continue_fork_rl_brain if fork else resume_rl_brain
        result = call(root(), brain_uid, env=env, out_dir=out_dir, additional_steps=steps,
                      new_brain_id=new_id, stage_budgets=body.get("stage_budgets"))
        if result.get("status") not in ("resumed", "forked", "source_reference"):
            _raise_for(result)
        return {"dry_run": False, "result": result}

    return None


def _children(root: Path, brain_uid: str) -> list:
    out = []
    for rec in BrainRegistry(root).scan():
        uid = rec.get("brain_uid")
        if not uid or uid == brain_uid:
            continue
        path = root / "manifests" / f"{uid}.json"
        try:
            parent = (json.loads(path.read_text(encoding="utf-8")).get("lineage") or {}).get("parent_brain_uid")
        except (OSError, ValueError):
            continue
        if parent == brain_uid:
            out.append(_summary(root, uid))
    return out


def _summary(root: Path, brain_uid: str) -> dict:
    rec = find_record(root, brain_uid) or {}
    return {"brain_uid": brain_uid, "brain_id": rec.get("brain_id"), "brain_type": rec.get("brain_type"),
            "status": rec.get("status")}


def _output_folder(value, cfg) -> Path:
    """A new folder inside the experiments tree for a training or transfer output. The lifecycle checks
    the folder again; this only builds the absolute path a client may name."""
    exp = _exp_root(cfg)
    if not isinstance(value, str) or not value:
        raise HTTPException(400, {"rule": "R_BAD_OUTPUT", "message": "out_dir is required (a new folder under the experiments tree)"})
    path = Path(value)
    if not path.is_absolute():
        path = exp / value
    return path


def _target_env(body: dict):
    """The live environment of a target agent. Only the humanoid body is available to the dashboard."""
    from ..rl.env import LocoEnv
    target = body.get("target_agent")
    if target != "humanoid":
        raise HTTPException(400, {"rule": "R_BAD_INPUT", "message": "target_agent must be 'humanoid' (the only supported target)"})
    return LocoEnv(cfg={"agent_body": {"type": "humanoid"}})
