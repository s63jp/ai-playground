"""M-G: write-once evaluation records for registered brains and protected baselines.

Design §1.8 / decision D1. An evaluation is a separate file; a manifest is never edited:

    <root>/evaluations/<brain_uid>/<evaluation_uid>.json          a registered brain
    <root>/evaluations/baselines/<name>/<evaluation_uid>.json     a protected baseline, by reference

Each record carries the subject's identity and lineage (read from its verified manifest, or from
baselines/manifest.json for a baseline), the protocol that produced the numbers (with its own seal, so
two records are comparable only when the protocol is identical), the seeds, the measured metrics and an
optional verdict. Files are created with exclusive create, so an existing record is never overwritten.

This module RECORDS and COMPARES. It does not run evaluators: those are rl/eval.py and rl/s1_eval.py.
It never calls `ml.registry.attach()`, never loads weights, and never writes a manifest.

Refusals name a rule (R_EVAL_*) and write nothing.
"""
from __future__ import annotations

import json
import math
import time
import uuid
from pathlib import Path

from ..ml.registry import _hash as _seal_hash
from .lock import RegistryLock, RegistryLockError
from .load import find_record
from .registry import BRAIN_ID_RE, STATUS_OK, UUID4_RE, _file_sha256

EVALUATION_FORMAT = "brain_evaluation/1"
REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINES_DIR_NAME = "baselines"          # read-only reference; never written
BASELINES_ROOT = REPO_ROOT / BASELINES_DIR_NAME

RULE_BAD_INPUT = "R_EVAL_BAD_INPUT"
RULE_PROTOCOL = "R_EVAL_PROTOCOL"
RULE_METRICS = "R_EVAL_METRICS"
RULE_SUBJECT = "R_EVAL_SUBJECT"
RULE_UNREGISTERED = "R_EVAL_UNREGISTERED"
RULE_BASELINE = "R_EVAL_BASELINE"
RULE_EXISTS = "R_EVAL_EXISTS"
RULE_LOCK = "R_EVAL_LOCK"
RULE_NOT_FOUND = "R_EVAL_NOT_FOUND"

POLICY_MODES = ("deterministic", "stochastic", "zero_action")
PROTOCOL_KEYS = ("stage_id", "episodes", "seed_base", "max_steps", "policy_mode",
                 "evaluator", "evaluator_version")
DIRECTIONS = ("higher", "lower")
_CONTENT_KEY = "content_sha256"


def _refused(rule: str, message: str, **extra) -> dict:
    return {"status": "refused", "rule": rule, "message": message, **extra}


# ------------------------------------------------------------------ validation
def validate_protocol(protocol) -> str | None:
    """None when the protocol is complete and JSON-serialisable, else the reason."""
    if not isinstance(protocol, dict):
        return "protocol must be an object"
    missing = [k for k in PROTOCOL_KEYS if k not in protocol]
    if missing:
        return f"protocol is missing {missing}"
    if not isinstance(protocol["stage_id"], str) or not protocol["stage_id"]:
        return "protocol.stage_id must be a non-empty string"
    for k in ("episodes", "max_steps"):
        v = protocol[k]
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            return f"protocol.{k} must be a positive integer"
    v = protocol["seed_base"]
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        return "protocol.seed_base must be a non-negative integer"
    if protocol["policy_mode"] not in POLICY_MODES:
        return f"protocol.policy_mode must be one of {list(POLICY_MODES)}"
    for k in ("evaluator", "evaluator_version"):
        if not isinstance(protocol[k], str) or not protocol[k]:
            return f"protocol.{k} must be a non-empty string"
    try:
        json.dumps(protocol, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        return f"protocol is not plain JSON: {exc}"
    return None


def _validate_metrics(metrics) -> str | None:
    if not isinstance(metrics, dict) or not metrics:
        return "metrics must be a non-empty object of numbers"
    for name, v in metrics.items():
        if not isinstance(name, str) or not name:
            return "metric names must be non-empty strings"
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return f"metric {name!r} must be a finite number"
    return None


# ------------------------------------------------------------------ subjects
def _subject_for_brain(root: Path, brain_uid: str) -> dict:
    """Identity and lineage of a registered brain, from its VERIFIED record. Refuses otherwise."""
    if not isinstance(brain_uid, str) or not UUID4_RE.match(brain_uid):
        return _refused(RULE_BAD_INPUT, "brain_uid must be a UUIDv4")
    rec = find_record(root, brain_uid)
    if rec is None:
        return _refused(RULE_UNREGISTERED, f"no registered brain has uid {brain_uid}")
    if rec["status"] != STATUS_OK:
        return _refused(RULE_UNREGISTERED, f"brain {brain_uid} is not verifiable: {rec['status']}",
                        brain_status=rec["status"])
    manifest_path = root / "manifests" / f"{brain_uid}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    training = manifest.get("training") or {}
    history = training.get("history") or []
    lineage = manifest.get("lineage") or {}
    return {
        "kind": "registered", "brain_uid": brain_uid, "brain_id": manifest["brain_id"],
        "brain_type": manifest["brain_type"], "identity_sha256": manifest["identity_sha256"],
        "contract_sha256": manifest.get("contract_sha256"),
        "content_sha256": manifest[_CONTENT_KEY],
        "manifest_file_sha256": _file_sha256(manifest_path),
        "parent_brain_uid": lineage.get("parent_brain_uid"),
        "lineage_id": lineage.get("lineage_id"),
        "training_run_id": training.get("training_run_id"),
        "training_steps": history[-1].get("to_training_steps") if history else None,
    }


def _subject_for_baseline(baselines_root: Path, name: str) -> dict:
    """A protected baseline, by reference: its manifest entry and its files must agree. Read-only."""
    if not isinstance(name, str) or not BRAIN_ID_RE.match(name):
        return _refused(RULE_BAD_INPUT, "baseline name must be 1-60 letters, digits, '_' or '-'")
    manifest_path = Path(baselines_root) / "manifest.json"
    if not manifest_path.is_file():
        return _refused(RULE_BASELINE, f"baselines manifest not found at {manifest_path}")
    entry = (json.loads(manifest_path.read_text(encoding="utf-8")).get("brains") or {}).get(name)
    if entry is None:
        return _refused(RULE_BASELINE, f"{BASELINES_DIR_NAME}/manifest.json names no baseline {name!r}")
    final_rel = entry.get("final_checkpoint")
    final = (Path(baselines_root) / final_rel).resolve() if isinstance(final_rel, str) else None
    if final is None or not final.is_file() or not final.is_relative_to(Path(baselines_root).resolve()):
        return _refused(RULE_BASELINE, f"baseline {name!r} final checkpoint is missing or outside baselines/")
    file_sha = _file_sha256(final)
    listed = {f.get("path"): f.get("sha256") for f in entry.get("files") or []}
    if listed.get(final_rel) != file_sha:
        return _refused(RULE_BASELINE, f"baseline {name!r}: file bytes differ from baselines/manifest.json")
    body = json.loads(final.read_text(encoding="utf-8"))
    if body.get(_CONTENT_KEY) != entry.get("content_sha256"):
        return _refused(RULE_BASELINE, f"baseline {name!r}: content seal differs from baselines/manifest.json")
    return {"kind": "baseline", "name": name, "role": entry.get("role"),
            "content_sha256": entry["content_sha256"], "file_sha256": file_sha,
            "training_steps": entry.get("training_steps"),
            "contract_version": entry.get("contract_version")}


def _resolve_subject(root: Path, brain_uid, baseline, baselines_root) -> dict:
    if (brain_uid is None) == (baseline is None):
        return _refused(RULE_SUBJECT, "exactly one of brain_uid or baseline must be given")
    if baseline is not None:
        return _subject_for_baseline(Path(baselines_root or BASELINES_ROOT), baseline)
    return _subject_for_brain(root, brain_uid)


def _subject_dir(root: Path, subject: dict) -> Path:
    if subject["kind"] == "baseline":
        return root / "evaluations" / "baselines" / subject["name"]
    return root / "evaluations" / subject["brain_uid"]


# ------------------------------------------------------------------ record
def record_evaluation(brains_root, brain_uid: str | None = None, *, baseline: str | None = None,
                      protocol: dict, seeds: list, metrics: dict, verdict: dict | None = None,
                      baselines_root=None, now=time.time, uid_factory=None) -> dict:
    """Write one write-once evaluation record. Returns 'recorded' or a 'refused' dict."""
    root = Path(brains_root)
    problem = validate_protocol(protocol)
    if problem:
        return _refused(RULE_PROTOCOL, problem)
    if not isinstance(seeds, list) or len(seeds) != protocol["episodes"] or \
            not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        return _refused(RULE_PROTOCOL, "seeds must be one integer per episode (protocol.episodes)")
    problem = _validate_metrics(metrics)
    if problem:
        return _refused(RULE_METRICS, problem)
    if verdict is not None:
        try:
            json.dumps(verdict, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            return _refused(RULE_METRICS, f"verdict is not plain JSON: {exc}")

    subject = _resolve_subject(root, brain_uid, baseline, baselines_root)
    if subject.get("status") == "refused":
        return subject

    evaluation_uid = (uid_factory or (lambda: str(uuid.uuid4())))()
    body = {"format": EVALUATION_FORMAT, "evaluation_uid": evaluation_uid, "subject": subject,
            "created_at": now(), "protocol": protocol,
            "protocol_sha256": _seal_hash(protocol), "seeds": list(seeds),
            "metrics": {k: float(v) for k, v in metrics.items()}, "verdict": verdict}
    body[_CONTENT_KEY] = _seal_hash({k: v for k, v in body.items() if k != _CONTENT_KEY})

    target_dir = _subject_dir(root, subject)
    target = target_dir / f"{evaluation_uid}.json"
    try:
        with RegistryLock(root, "evaluation"):
            target_dir.mkdir(parents=True, exist_ok=True)
            if target.exists():
                return _refused(RULE_EXISTS, f"evaluation {evaluation_uid} already exists; records are write-once")
            with open(target, "x", encoding="utf-8") as fh:      # exclusive create
                fh.write(json.dumps(body, indent=2, sort_keys=True) + "\n")
    except RegistryLockError as exc:
        return _refused(RULE_LOCK, exc.message, lock_code=exc.code)
    except FileExistsError:
        return _refused(RULE_EXISTS, f"evaluation {evaluation_uid} already exists; records are write-once")
    return {"status": "recorded", "evaluation_uid": evaluation_uid, "subject": subject,
            "protocol_sha256": body["protocol_sha256"],
            "path": target.relative_to(root).as_posix(), "content_sha256": body[_CONTENT_KEY]}


# ------------------------------------------------------------------ read
def _verify_record(path: Path, subject_dir_name: str, root: Path) -> dict:
    """Read one record and verify its seals. Never raises: an unreadable record is reported."""
    rel = path.relative_to(root).as_posix()
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"status": "invalid", "path": rel, "message": f"unreadable: {exc}"}
    if body.get("format") != EVALUATION_FORMAT:
        return {"status": "invalid", "path": rel, "message": "unknown evaluation format"}
    if body.get(_CONTENT_KEY) != _seal_hash({k: v for k, v in body.items() if k != _CONTENT_KEY}):
        return {"status": "invalid", "path": rel, "message": "content seal does not match (edited?)"}
    if body.get("evaluation_uid") != path.stem:
        return {"status": "invalid", "path": rel, "message": "evaluation_uid does not match file name"}
    if body["protocol_sha256"] != _seal_hash(body["protocol"]):
        return {"status": "invalid", "path": rel, "message": "protocol seal does not match"}
    subj = body["subject"]
    expected_dir = subj.get("name") if subj.get("kind") == "baseline" else subj.get("brain_uid")
    if expected_dir != subject_dir_name:
        return {"status": "invalid", "path": rel, "message": "record is filed under a different subject"}
    return {"status": "valid", "path": rel, **body}


def list_evaluations(brains_root, brain_uid: str | None = None, *, baseline: str | None = None) -> list[dict]:
    """Every record for one subject, oldest first. Each entry is 'valid' or 'invalid' (never raises)."""
    root = Path(brains_root)
    if (brain_uid is None) == (baseline is None):
        return [{"status": "invalid", "message": "exactly one of brain_uid or baseline must be given"}]
    if baseline is not None:
        folder_name = baseline
        folder = root / "evaluations" / "baselines" / baseline
    else:
        folder_name = brain_uid
        folder = root / "evaluations" / brain_uid
    if not folder.is_dir():
        return []
    out = [_verify_record(p, folder_name, root) for p in sorted(folder.glob("*.json"))]
    return sorted(out, key=lambda r: (r.get("created_at") or 0, r.get("evaluation_uid") or r["path"]))


def _latest_matching(records: list[dict], protocol_sha256: str) -> dict | None:
    matching = [r for r in records if r["status"] == "valid" and r["protocol_sha256"] == protocol_sha256]
    return matching[-1] if matching else None


def compare_evaluations(brains_root, child: dict, parent: dict, *, protocol: dict,
                        metric_specs: list, tolerance: float = 0.0, baselines_root=None) -> dict:
    """Compare a child with its parent (or a baseline) under the IDENTICAL protocol.

    `child` and `parent` are {"brain_uid": ...} or {"baseline": name}. `metric_specs` is a list of
    (metric_name, "higher" | "lower"). A delta within `tolerance` is 'unchanged'. Returns the newest
    matching valid record for each side; never compares across protocols."""
    root = Path(brains_root)
    problem = validate_protocol(protocol)
    if problem:
        return _refused(RULE_PROTOCOL, problem)
    if not metric_specs or any(d not in DIRECTIONS for _, d in metric_specs):
        return _refused(RULE_METRICS, "metric_specs needs (name, 'higher'|'lower') pairs")
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or tolerance < 0:
        return _refused(RULE_METRICS, "tolerance must be a non-negative number")
    psha = _seal_hash(protocol)

    def side(ref):
        if not isinstance(ref, dict) or len(ref) != 1:
            return None, _refused(RULE_SUBJECT, "a side is {'brain_uid': ...} or {'baseline': ...}")
        key, value = next(iter(ref.items()))
        if key == "brain_uid" and isinstance(value, str) and UUID4_RE.match(value):
            recs = list_evaluations(root, brain_uid=value)
        elif key == "baseline" and isinstance(value, str) and BRAIN_ID_RE.match(value):
            recs = list_evaluations(root, baseline=value)
        else:
            return None, _refused(RULE_SUBJECT, f"invalid side reference {ref!r}")
        return _latest_matching(recs, psha), None

    c_rec, err = side(child)
    if err:
        return err
    p_rec, err = side(parent)
    if err:
        return err
    if c_rec is None or p_rec is None:
        missing = [n for n, r in (("child", c_rec), ("parent", p_rec)) if r is None]
        return {"status": "no_matched_evaluation", "missing": missing, "protocol_sha256": psha}

    results = {}
    for name, direction in metric_specs:
        if name not in c_rec["metrics"] or name not in p_rec["metrics"]:
            return _refused(RULE_METRICS, f"metric {name!r} is not in both records")
        delta = c_rec["metrics"][name] - p_rec["metrics"][name]
        signed = delta if direction == "higher" else -delta
        if signed > tolerance:
            verdict = "improved"
        elif signed < -tolerance:
            verdict = "regressed"
        else:
            verdict = "unchanged"
        results[name] = {"child": c_rec["metrics"][name], "parent": p_rec["metrics"][name],
                         "delta": delta, "direction": direction, "verdict": verdict}
    kinds = {r["verdict"] for r in results.values()}
    if "improved" in kinds and "regressed" in kinds:
        overall = "mixed"
    elif "regressed" in kinds:
        overall = "regressed"
    elif "improved" in kinds:
        overall = "improved"
    else:
        overall = "unchanged"
    return {"status": "compared", "protocol_sha256": psha, "overall": overall, "metrics": results,
            "child": {"evaluation_uid": c_rec["evaluation_uid"], "subject": c_rec["subject"]},
            "parent": {"evaluation_uid": p_rec["evaluation_uid"], "subject": p_rec["subject"]}}


# ------------------------------------------------------------------ dashboard read views
# These only READ and COMPARE existing records. They reuse list_evaluations and compare_evaluations; they
# do not record, recompute or edit anything.
def get_evaluation(brains_root, evaluation_uid, *, brain_uid: str | None = None,
                   baseline: str | None = None) -> dict:
    """One record of one subject, by uid: the verified record, its 'invalid' report, or a refusal."""
    if not isinstance(evaluation_uid, str) or not UUID4_RE.match(evaluation_uid):
        return _refused(RULE_BAD_INPUT, "evaluation_uid must be a UUIDv4")
    for rec in list_evaluations(brains_root, brain_uid=brain_uid, baseline=baseline):
        if rec.get("evaluation_uid") == evaluation_uid:
            return rec
    return _refused(RULE_NOT_FOUND, f"no evaluation {evaluation_uid} for this subject")


def retention_evidence(brains_root, brain_uid: str, run_dir) -> dict:
    """The gate verdicts recorded in M-G for a brain, and the trainer's own per-check log for its run.

    `run_dir` is the training run folder that holds progress.jsonl (the caller resolves it from the
    verified manifest). A missing log is reported as 'missing', never guessed from the records."""
    root = Path(brains_root)
    gates = []
    for r in list_evaluations(root, brain_uid=brain_uid):
        verdict = r.get("verdict") if r.get("status") == "valid" else None
        if isinstance(verdict, dict) and "gate" in verdict:
            gates.append({"evaluation_uid": r["evaluation_uid"], "created_at": r.get("created_at"),
                          "gate": verdict.get("gate"), "stage_id": verdict.get("stage_id"),
                          "passed": verdict.get("passed"), "protocol_sha256": r.get("protocol_sha256"),
                          "metrics": r.get("metrics")})
    progress = Path(run_dir) / "progress.jsonl"
    gate_checks, retention_checks, log_status = [], [], "missing"
    if progress.is_file():
        log_status = "read"
        with open(progress, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(rec, dict):
                    continue
                if isinstance(rec.get("gate"), dict):
                    g = rec["gate"]
                    gate_checks.append({"iteration": rec.get("iteration"), "stage_id": g.get("stage_id"),
                                        "passed": g.get("passed"), "training_steps": g.get("training_steps")})
                for ev in rec.get("retention") or []:
                    if isinstance(ev, dict):
                        retention_checks.append({"iteration": rec.get("iteration"), **ev})
    return {"brain_uid": brain_uid, "gate_records": gates,
            "run_log": {"status": log_status, "file": progress.name},
            "gate_checks": gate_checks, "retention_checks": retention_checks,
            "retention_failures": sum(1 for c in retention_checks if c.get("passed") is not True)}


def regression_report(brains_root, child_uid: str, parent_uid: str, *, metric_specs: list,
                      tolerance: float = 0.0) -> dict:
    """Compare a brain with its parent under every protocol the child has a valid record for.

    Each protocol is compared only with the parent's newest record under that SAME protocol, through
    compare_evaluations. A protocol the parent has no record for is reported as no_matched_evaluation."""
    root = Path(brains_root)
    protocols = {}
    for r in list_evaluations(root, brain_uid=child_uid):
        if r.get("status") == "valid":
            protocols.setdefault(r["protocol_sha256"], r["protocol"])
    results = []
    for psha, protocol in protocols.items():
        cmp = compare_evaluations(root, {"brain_uid": child_uid}, {"brain_uid": parent_uid},
                                  protocol=protocol, metric_specs=metric_specs, tolerance=tolerance)
        results.append({"protocol_sha256": psha, **cmp})
    counts = {}
    for res in results:
        key = res.get("overall") or res.get("status")
        counts[key] = counts.get(key, 0) + 1
    return {"child_uid": child_uid, "parent_uid": parent_uid, "protocols": len(protocols),
            "counts": counts, "regressed": counts.get("regressed", 0) + counts.get("mixed", 0),
            "results": results}
