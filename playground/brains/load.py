"""M-D part 1: load a registered brain through its existing native loader.

    load_brain(root, brain_uid, env=None) -> {"status": "loaded", ...} or {"status": "refused", ...}

Steps, in order, each refusing with a named rule:
  1. the uid is a UUIDv4 and names a registered manifest           (R_INVALID_UID, R_UNKNOWN_UID)
  2. the registry verifies the manifest, the artefact file hash and the artefact's internal seal
     (its own verifier, with the same statuses the read-only registry reports)   (R_MANIFEST)
  3. the contract is re-derived from the artefact and matches the manifest        (R_CONTRACT)
  4. dispatch to the NATIVE loader for the brain type; nothing is re-implemented:
       rl_checkpoint -> playground.rl.checkpoint.load_checkpoint (contract-checked)
       ml_model      -> playground.ml.nets.Predictor (rebuilds the net from its stored spec)

With `env`, the RL contract is checked against the live environment. Without it, the RL checkpoint
is checked against its own registered contract only, and the result says so ("contract_check").
Loading never writes anything.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..ml.registry import _hash as _seal_hash
from .registry import (STATUS_OK, UUID4_RE, BrainRegistry, _safe_artefact_path)
from .writer import _EXTRACTORS, _NoContract

RULE_INVALID_UID = "R_INVALID_UID"
RULE_UNKNOWN_UID = "R_UNKNOWN_UID"
RULE_MANIFEST = "R_MANIFEST"
RULE_CONTRACT = "R_CONTRACT"
RULE_UNSUPPORTED_TYPE = "R_UNSUPPORTED_TYPE"
RULE_NATIVE_LOAD = "R_NATIVE_LOAD"


def _refused(rule: str, message: str, **extra) -> dict:
    return {"status": "refused", "rule": rule, "message": message, **extra}


class RegisteredContract:
    """Duck-typed stand-in for a live environment, built from a registered contract. It lets the
    native checkpoint loader run its own compatibility check when no live environment is given."""

    def __init__(self, contract: dict):
        self._contract = contract
        self.contract_version = contract.get("contract_version")
        self.obs_dim = contract.get("obs_dim")
        self.action_dim = contract.get("action_dim")

    def observation_layout(self) -> dict:
        return self._contract.get("observation")

    def action_layout(self) -> dict:
        return self._contract.get("action")


def find_record(root, brain_uid: str) -> dict | None:
    """The verified registry record whose brain_uid is `brain_uid`, or None."""
    return next((r for r in BrainRegistry(Path(root)).scan() if r.get("brain_uid") == brain_uid), None)


def load_brain(brains_root, brain_uid, *, env=None) -> dict:
    root = Path(brains_root)
    if not isinstance(brain_uid, str) or not UUID4_RE.match(brain_uid):
        return _refused(RULE_INVALID_UID, "brain_uid must be a UUIDv4")

    # 1-2. registry record and integrity (manifest seal, artefact hash, internal seal) -----------
    rec = find_record(root, brain_uid)
    if rec is None:
        return _refused(RULE_UNKNOWN_UID, f"no registered brain has uid {brain_uid}")
    if rec["status"] != STATUS_OK:
        return _refused(RULE_MANIFEST, rec["message"], brain_status=rec["status"])

    manifest_path = root / "manifests" / f"{brain_uid}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    full = _safe_artefact_path(root.parent, manifest["artefact"]["path"])
    artefact = json.loads(full.read_text(encoding="utf-8"))
    btype = manifest["brain_type"]

    # 3. contract, re-derived from the artefact and compared with the manifest ----------------
    if btype not in _EXTRACTORS:
        return _refused(RULE_UNSUPPORTED_TYPE, f"no native loader for brain type {btype!r}")
    try:
        contract = _EXTRACTORS[btype](artefact)["contract"]
    except _NoContract as exc:
        return _refused(RULE_CONTRACT, str(exc))
    if _seal_hash(contract) != manifest.get("contract_sha256"):
        return _refused(RULE_CONTRACT, "the artefact's contract differs from the registered contract")

    # 4. native loader ----------------------------------------------------------------------------
    if btype == "rl_checkpoint":
        from ..rl.checkpoint import CheckpointError, load_checkpoint
        live = env if env is not None else RegisteredContract(contract)
        try:
            native = load_checkpoint(full, env=live)
        except CheckpointError as exc:
            rule = RULE_CONTRACT if "incompatible with the live contract" in str(exc) else RULE_NATIVE_LOAD
            return _refused(rule, str(exc))
        check = "live_env" if env is not None else "registered_contract"
    else:  # ml_model
        from ..ml.nets import Predictor
        from ..ml import MLError
        try:
            native = Predictor(artefact)
        except MLError as exc:
            return _refused(RULE_NATIVE_LOAD, str(exc))
        check = "stored_spec"

    return {"status": "loaded", "brain_uid": brain_uid, "brain_id": manifest["brain_id"],
            "brain_type": btype, "identity_sha256": manifest.get("identity_sha256"),
            "contract_sha256": manifest.get("contract_sha256"), "contract_check": check,
            "artefact_path": manifest["artefact"]["path"], "artefact_full": str(full),
            "source_artefact_sha256": manifest["artefact"]["file_sha256"],
            "lineage": manifest.get("lineage"), "training": manifest.get("training"),
            "compatibility": manifest.get("compatibility"),
            "architecture": manifest.get("architecture"), "native": native}
