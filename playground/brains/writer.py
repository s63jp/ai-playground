"""M-C: brain registration writer for owned ML and RL artefacts (design §1–§2, §2.7, §2.8).

`register_brain()` gives one existing artefact under <experiments>/ a permanent identity:

  1. validate the request and the artefact path (containment, as in the read-only registry)
  2. verify the artefact with its native verifier (file hash and internal seal)
  3. read the contract, architecture and training metadata FROM THE ARTEFACT ITSELF
     (nothing is invented; absent fields are null; a missing contract is a refusal)
  4. compute identity_sha256 = hash(brain_type, artefact_sha256, contract_sha256)
  5. under the registry lock: refuse a duplicate identity or brain_id, publish the manifest
     with an exclusive link (staging -> manifests/<uid>.json), rebuild the derived index

It never writes to the artefact. A rejection writes no manifest. The only files it may write
are under <experiments>/brains/: manifests/, staging/, .lock and index.json.
"""
from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path

from .lock import RegistryLock, RegistryLockError
from .registry import (BRAIN_ID_RE, ML_ARTEFACT_RE, MANIFEST_FORMAT_V2, STATUS_OK, UUID4_RE,
                       BrainRegistry, _Invalid, _VERIFIERS, _file_sha256, _safe_artefact_path,
                       _seal_hash)

REGISTERED_BY = "registry-writer/M-C"

RULE_BAD_INPUT = "R_BAD_INPUT"
RULE_ARTEFACT_MISSING = "R_ARTEFACT_MISSING"
RULE_INTEGRITY = "R_INTEGRITY"
RULE_NO_CONTRACT = "R_NO_CONTRACT"
RULE_DUPLICATE_IDENTITY = "R_DUPLICATE_IDENTITY"
RULE_DUPLICATE_UID = "R_DUPLICATE_UID"
RULE_BRAIN_ID_TAKEN = "R_BRAIN_ID_TAKEN"
RULE_LOCK = "R_LOCK"


class _NoContract(Exception):
    pass


def _reject(rule: str, message: str, **extra) -> dict:
    return {"status": "rejected", "rule": rule, "message": message, "written": [], **extra}


def _dict(v) -> dict:
    return v if isinstance(v, dict) else {}


def _extract_rl(body: dict) -> dict:
    meta = _dict(body.get("meta"))
    contract = meta.get("contract")
    if not isinstance(contract, dict) or not contract:
        raise _NoContract("the checkpoint records no input/output contract")
    policy = _dict(meta.get("policy"))
    return {
        "contract": contract,
        "architecture": {"kind": policy.get("class"), "hidden": policy.get("hidden"),
                         "obs_dim": contract.get("obs_dim"), "action_dim": contract.get("action_dim"),
                         "normaliser_sha256": None},
        "training": {k: meta.get(k) for k in ("seed", "ppo_config", "run_total_steps",
                                              "training_steps", "stage", "run", "trained_through")},
        "version": 1,
        "operation": meta.get("operation"),
        "recorded_run_parent": meta.get("run_parent"),
        "native_format": body.get("format"),
    }


def _extract_ml(body: dict) -> dict:
    spec = _dict(body.get("spec"))
    contract = {"inputs": spec.get("inputs"), "target": spec.get("target")}
    if contract["inputs"] is None or contract["target"] is None:
        raise _NoContract("the model records no named inputs or target")
    normaliser = body.get("normaliser")
    version = body.get("version")
    return {
        "contract": contract,
        "architecture": {"layers": spec.get("layers"), "hidden": spec.get("hidden"),
                         "activation": spec.get("activation"),
                         "normaliser_sha256": (_seal_hash(normaliser) if normaliser is not None else None),
                         "obs_dim": None, "action_dim": None},
        "training": {k: body.get(k) for k in ("train_config", "dataset", "physics_config_hash", "split",
                                              "epochs_run", "best_epoch", "seconds", "device",
                                              "parameters")},
        "version": version if isinstance(version, int) and version >= 1 else 1,
        "operation": None,
        "recorded_run_parent": None,
        "native_format": "ml_model_json_unversioned",
    }


_EXTRACTORS = {"rl_checkpoint": _extract_rl, "ml_model": _extract_ml}


def register_brain(brains_root, artefact_rel: str, *, brain_type: str, brain_id: str,
                   uid: str | None = None, now=time.time) -> dict:
    """Register one existing artefact. Returns a 'registered' or 'rejected' result dict."""
    root = Path(brains_root)
    reg = BrainRegistry(root)

    # 1. request and path -------------------------------------------------------
    if not isinstance(brain_id, str) or not BRAIN_ID_RE.match(brain_id):
        return _reject(RULE_BAD_INPUT, "brain_id must be 1-60 letters, digits, '_' or '-'")
    if brain_type not in _VERIFIERS:
        return _reject(RULE_BAD_INPUT, f"no verifier for brain type {brain_type!r}")
    if uid is not None and not (isinstance(uid, str) and UUID4_RE.match(uid)):
        return _reject(RULE_BAD_INPUT, "uid must be a UUIDv4")
    if not isinstance(artefact_rel, str):
        return _reject(RULE_BAD_INPUT, "artefact path must be a string")
    if brain_type == "ml_model" and not ML_ARTEFACT_RE.match(artefact_rel):
        return _reject(RULE_BAD_INPUT, "ml_model artefact must be ml/models/<owner>/<name>/v<k>.json")
    if brain_type == "rl_checkpoint" and not artefact_rel.endswith(".json"):
        return _reject(RULE_BAD_INPUT, "rl_checkpoint artefact must be a .json checkpoint")
    try:
        full = _safe_artefact_path(reg._experiments_dir(), artefact_rel)
    except _Invalid as exc:
        return _reject(RULE_BAD_INPUT, str(exc))
    if not full.is_file():
        return _reject(RULE_ARTEFACT_MISSING, f"artefact not found: {artefact_rel}")

    # 2. integrity, with the native verifier -----------------------------------
    file_sha = _file_sha256(full)
    status, msg = _VERIFIERS[brain_type](full, file_sha)
    if status != STATUS_OK:
        return _reject(RULE_INTEGRITY, msg)
    body = json.loads(full.read_text(encoding="utf-8"))

    # 3. metadata, read from the artefact -----------------------------------------
    try:
        parts = _EXTRACTORS[brain_type](body)
    except _NoContract as exc:
        return _reject(RULE_NO_CONTRACT, str(exc))

    # 4. identity ----------------------------------------------------------------
    contract_sha = _seal_hash(parts["contract"])
    identity = _seal_hash({"brain_type": brain_type, "artefact_sha256": file_sha,
                           "contract_sha256": contract_sha})
    new_uid = uid or str(uuid.uuid4())

    manifest = {
        "format": MANIFEST_FORMAT_V2,
        "brain_uid": new_uid,
        "brain_id": brain_id,
        "brain_type": brain_type,
        "version": parts["version"],
        "created_at": now(),
        "registered_by": REGISTERED_BY,
        "artefact": {"path": artefact_rel, "file_sha256": file_sha,
                     "bytes": full.stat().st_size, "native_format": parts["native_format"]},
        "identity_sha256": identity,
        "contract_sha256": contract_sha,
        "contract": parts["contract"],
        "architecture": parts["architecture"],
        "compatibility": {"profiles": []},          # declared by the owner later; never inferred
        "training": {**parts["training"], "code_commit": None},
        "lineage": {"lineage_id": None, "parent_brain_uid": None,
                    "operation": parts["operation"], "recorded_run_parent": parts["recorded_run_parent"],
                    "ancestors_sha256": None},
    }
    manifest["content_sha256"] = _seal_hash({k: v for k, v in manifest.items() if k != "content_sha256"})

    # 5. publish under the lock ---------------------------------------------------
    try:
        with RegistryLock(root, operation="register"):
            records = reg.scan()
            dup = next((r for r in records if r.get("identity_sha256") == identity), None)
            if dup is not None:
                return _reject(RULE_DUPLICATE_IDENTITY,
                               "this artefact is already registered (same identity)",
                               existing_brain_uid=dup.get("brain_uid"), identity_sha256=identity)
            if any(r.get("brain_id") == brain_id for r in records):
                return _reject(RULE_BRAIN_ID_TAKEN, f"brain_id {brain_id!r} is already in use")
            written = _publish(root, new_uid, manifest)
            if written is None:
                return _reject(RULE_DUPLICATE_UID, f"a manifest for uid {new_uid} already exists")
            index = reg.write_index()
    except RegistryLockError as exc:
        return _reject(RULE_LOCK, exc.message, lock_code=exc.code, lock_holder=exc.details)

    return {"status": "registered", "brain_uid": new_uid, "brain_id": brain_id,
            "brain_type": brain_type, "identity_sha256": identity, "contract_sha256": contract_sha,
            "written": written, "index_brain_count": len(index["brains"])}


def _publish(root: Path, uid: str, manifest: dict) -> list | None:
    """Stage the manifest, then link it into place. os.link fails if the target exists, so the
    manifest is created exactly once and is never partially visible. Returns the paths written,
    or None if the target already existed."""
    staging_dir = root / "staging" / uid
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged = staging_dir / "manifest.json"
    final = root / "manifests" / f"{uid}.json"
    final.parent.mkdir(parents=True, exist_ok=True)
    try:
        staged.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            os.link(staged, final)
        except FileExistsError:
            return None
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        try:
            (root / "staging").rmdir()          # only removes it when empty
        except OSError:
            pass
    return [f"manifests/{uid}.json", "index.json"]
