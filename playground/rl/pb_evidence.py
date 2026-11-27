"""Phase B evidence schemas and validators (rev 3 spec section 6 and gate matrix section 4). Pure; non-executing.

Contents:
  * ``capability_gate_result/2`` record schema (a DEV gate result) and its validator;
  * condition descriptors: canonical JSON and fingerprint (SHA-256 of the canonical JSON);
  * seed functions ``H`` (public: TRAIN/CAL/DEV) and ``K`` (keyed HMAC: CONFIRM). These are FUNCTIONS ONLY. They are
    unit-tested on fixed vectors and are never used here to generate a real condition set;
  * commitment format (what the repository may record about a sealed set; never a salt, never CONFIRM fingerprints);
  * attempt-ledger entry schema;
  * the evidence status machine (spec 6.6).

Nothing here is imported by ``continuation_policy`` (``decide()`` stays the single authority and is unchanged).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import re

DOMAIN = b"aipg-pb/v1"
FAMILIES = ("train", "cal", "dev", "confirm")
PUBLIC_FAMILIES = ("train", "cal", "dev")
GATE_RESULT_FORMAT = "capability_gate_result/2"
DESCRIPTOR_FORMAT = "pb_condition_descriptor/1"
COMMITMENT_FORMAT = "pb_condition_commitment/1"
LEDGER_FORMAT = "pb_confirmation_ledger_entry/1"
_SHA = re.compile(r"^[0-9a-f]{64}$")


class EvidenceSchemaError(ValueError):
    pass


def _is_sha(x) -> bool:
    return isinstance(x, str) and bool(_SHA.match(x))


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------- seeds


def _message(tag: str, ident: str, i: int) -> bytes:
    if not isinstance(i, int) or isinstance(i, bool) or i < 0:
        raise ValueError("index must be a non-negative int")
    for part in (tag, ident):
        if not isinstance(part, str) or "\x00" in part:
            raise ValueError("tag and id must be strings without NUL")
    return b"\x00".join([DOMAIN, tag.encode("utf-8"), ident.encode("utf-8"), str(i).encode("ascii")])


def H(tag: str, ident: str, i: int) -> int:
    """Public seed: first 8 bytes (unsigned big-endian) of SHA-256("aipg-pb/v1" 0 tag 0 id 0 decimal(i)).
    Only for the public families TRAIN, CAL and DEV."""
    if tag not in PUBLIC_FAMILIES:
        raise ValueError(f"H is only for public families {PUBLIC_FAMILIES}; CONFIRM uses the keyed K")
    return int.from_bytes(hashlib.sha256(_message(tag, ident, i)).digest()[:8], "big")


def K(salt: bytes, set_id: str, i: int) -> int:
    """Keyed CONFIRM seed: first 8 bytes of HMAC-SHA-256(salt, "aipg-pb/v1" 0 "confirm" 0 set_id 0 decimal(i))."""
    if not isinstance(salt, (bytes, bytearray)) or len(salt) != 32:
        raise ValueError("salt must be exactly 32 bytes")
    return int.from_bytes(hmac.new(bytes(salt), _message("confirm", set_id, i), hashlib.sha256).digest()[:8], "big")


# ------------------------------------------------------------------------------------- descriptors


def canonical_json(obj) -> bytes:
    """Sorted keys, no insignificant whitespace, UTF-8. Non-finite floats are refused."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def fingerprint(descriptor: dict) -> str:
    return sha256_bytes(canonical_json(descriptor))


DESCRIPTOR_KEYS = ("format", "family", "set_id", "index", "seed", "reset_perturbation", "command_plan",
                   "disturbance_schedule", "distribution_spec_sha256", "generator_sha256")


def validate_descriptor(d: dict) -> list[str]:
    errs = []
    if not isinstance(d, dict):
        return ["descriptor is not an object"]
    missing = [k for k in DESCRIPTOR_KEYS if k not in d]
    if missing:
        errs.append(f"missing keys: {missing}")
    extra = sorted(set(d) - set(DESCRIPTOR_KEYS))
    if extra:
        errs.append(f"unknown keys: {extra}")
    if d.get("format") != DESCRIPTOR_FORMAT:
        errs.append("bad format")
    if d.get("family") not in FAMILIES:
        errs.append("bad family")
    if not isinstance(d.get("index"), int) or isinstance(d.get("index"), bool) or d.get("index", -1) < 0:
        errs.append("bad index")
    if not isinstance(d.get("seed"), int) or not 0 <= d.get("seed", -1) < 2 ** 64:
        errs.append("bad seed")
    for k in ("distribution_spec_sha256", "generator_sha256"):
        if not _is_sha(d.get(k)):
            errs.append(f"bad {k}")
    if not isinstance(d.get("set_id"), str) or not d.get("set_id"):
        errs.append("bad set_id")
    try:
        canonical_json(d)
    except (TypeError, ValueError) as e:
        errs.append(f"not canonicalisable: {e}")
    return errs


def public_seed_matches(d: dict) -> bool:
    """For TRAIN/CAL/DEV descriptors: the seed equals H(family, set_id, index)."""
    return d.get("family") in PUBLIC_FAMILIES and d.get("seed") == H(d["family"], d["set_id"], d["index"])


# ------------------------------------------------------------------------------------- commitments


COMMITMENT_KEYS = {"format", "set_id", "family", "count", "distribution_spec_sha256", "generator_sha256",
                   "descriptor_file_sha256", "created_at", "approval_ref"}
CONFIRM_ONLY = {"salt_sha256"}
PUBLIC_ONLY = {"fingerprints"}
FORBIDDEN_IN_REPO = {"salt", "salt_hex", "descriptors", "seeds", "confirm_fingerprints"}


def validate_commitment(c: dict) -> list[str]:
    """A commitment is what the repository may record. A CONFIRM commitment carries the salt SHA but never the salt,
    the descriptors, the seeds or the fingerprints. A public (CAL/DEV) commitment lists its fingerprints."""
    errs = []
    if not isinstance(c, dict):
        return ["commitment is not an object"]
    fam = c.get("family")
    allowed = COMMITMENT_KEYS | (CONFIRM_ONLY if fam == "confirm" else PUBLIC_ONLY)
    missing = sorted(COMMITMENT_KEYS - set(c))
    if missing:
        errs.append(f"missing keys: {missing}")
    leaked = sorted(set(c) & (FORBIDDEN_IN_REPO | (PUBLIC_ONLY if fam == "confirm" else set())))
    if leaked:
        errs.append(f"forbidden in a repository commitment: {leaked}")
    unknown = sorted(set(c) - allowed - FORBIDDEN_IN_REPO - PUBLIC_ONLY)
    if unknown:
        errs.append(f"unknown keys: {unknown}")
    if c.get("format") != COMMITMENT_FORMAT:
        errs.append("bad format")
    if fam not in ("cal", "dev", "confirm"):
        errs.append("bad family (TRAIN is never committed)")
    if not isinstance(c.get("count"), int) or c.get("count", 0) < 1:
        errs.append("bad count")
    for k in ("distribution_spec_sha256", "generator_sha256", "descriptor_file_sha256"):
        if not _is_sha(c.get(k)):
            errs.append(f"bad {k}")
    if fam == "confirm" and not _is_sha(c.get("salt_sha256")):
        errs.append("CONFIRM commitment needs salt_sha256")
    if fam in ("cal", "dev"):
        fps = c.get("fingerprints")
        if not isinstance(fps, list) or len(fps) != c.get("count") or not all(_is_sha(f) for f in fps) \
                or len(set(fps)) != len(fps):
            errs.append("public commitment needs count distinct fingerprints")
    return errs


# ----------------------------------------------------------------------------------- gate records v2

GATE_STATUSES_DEV = ("dev_passed", "dev_failed")
GATE_RESULT_KEYS = {
    "format", "gate_id", "status", "kind", "brain_uid", "ladder_id", "curriculum_fingerprint", "stage_id",
    "protocol_sha256", "dev_set_id", "dev_set_sha256", "bands_sha256", "actor_sha256", "checkpoint_content_sha256",
    "evaluator", "evaluator_version", "action_repeat", "timestep", "dt", "per_episode", "worst_case", "regression",
    "created_at",
}


def validate_gate_result(r: dict) -> list[str]:
    """``capability_gate_result/2``: a DEV gate evaluation. Only the confirmation runner can produce ``confirmed``,
    so this record's status is limited to dev_passed / dev_failed."""
    errs = []
    if not isinstance(r, dict):
        return ["record is not an object"]
    missing = sorted(GATE_RESULT_KEYS - set(r))
    if missing:
        errs.append(f"missing keys: {missing}")
    if r.get("format") != GATE_RESULT_FORMAT:
        errs.append("bad format")
    if r.get("status") not in GATE_STATUSES_DEV:
        errs.append("status must be dev_passed or dev_failed (confirmed comes only from the confirmation runner)")
    if r.get("kind") not in ("stage", "regression"):
        errs.append("bad kind")
    for k in ("protocol_sha256", "dev_set_sha256", "bands_sha256", "actor_sha256", "checkpoint_content_sha256"):
        if not _is_sha(r.get(k)):
            errs.append(f"bad {k}")
    ar, ts, dt = r.get("action_repeat"), r.get("timestep"), r.get("dt")
    if not (isinstance(ar, int) and ar > 0 and isinstance(ts, (int, float)) and ts > 0
            and isinstance(dt, (int, float)) and math.isclose(dt, ar * ts, rel_tol=1e-9)):
        errs.append("dt must equal action_repeat * timestep")
    eps = r.get("per_episode")
    if not isinstance(eps, list) or not eps or not all(isinstance(e, dict) and isinstance(e.get("passed"), bool)
                                                       for e in eps):
        errs.append("per_episode must be a non-empty list of {passed: bool, ...}")
    elif r.get("status") == "dev_passed" and not all(e["passed"] for e in eps):
        errs.append("dev_passed with a failing episode (rule R is worst case)")
    reg = r.get("regression")
    if not isinstance(reg, dict) or not isinstance(reg.get("passed"), bool):
        errs.append("regression must be {passed: bool, ...}")
    elif r.get("status") == "dev_passed" and not reg["passed"]:
        errs.append("dev_passed with a failed regression battery (S-6)")
    return errs


# ------------------------------------------------------------------------------------------ ledger

LEDGER_KEYS = {"format", "gate_id", "set_id", "attempt", "brain_uid", "checkpoint_content_sha256", "protocol_sha256",
               "bands_sha256", "dev_set_sha256", "per_condition", "verdict", "created_at"}


def validate_ledger_entry(e: dict) -> list[str]:
    errs = []
    if not isinstance(e, dict):
        return ["entry is not an object"]
    missing = sorted(LEDGER_KEYS - set(e))
    if missing:
        errs.append(f"missing keys: {missing}")
    if e.get("format") != LEDGER_FORMAT:
        errs.append("bad format")
    if e.get("verdict") not in ("confirmed", "confirm_failed"):
        errs.append("bad verdict")
    if not isinstance(e.get("attempt"), int) or e.get("attempt", 0) < 1:
        errs.append("bad attempt")
    for k in ("checkpoint_content_sha256", "protocol_sha256", "bands_sha256", "dev_set_sha256"):
        if not _is_sha(e.get(k)):
            errs.append(f"bad {k}")
    pc = e.get("per_condition")
    if not isinstance(pc, list) or not pc or not all(isinstance(x, dict) and isinstance(x.get("passed"), bool)
                                                     for x in pc):
        errs.append("per_condition must be a non-empty list of {passed: bool, ...}")
    elif e.get("verdict") == "confirmed" and not all(x["passed"] for x in pc):
        errs.append("confirmed with a failing condition")
    return errs


# ----------------------------------------------------------------------------------- status machine

STATUSES = ("absent", "dev_failed", "dev_passed", "confirm_pending", "confirmed", "confirm_failed", "regressed")
TRANSITIONS = {
    "absent": {"dev_failed", "dev_passed"},
    "dev_failed": {"dev_failed", "dev_passed"},
    "dev_passed": {"confirm_pending", "dev_failed", "dev_passed"},
    "confirm_pending": {"confirmed", "confirm_failed"},
    "confirm_failed": {"dev_failed", "dev_passed"},     # a new checkpoint must pass DEV again first
    "confirmed": {"regressed"},
    "regressed": set(),                                  # the confirmed record is unchanged; a regression is terminal
}
COUNTS_AS_EVIDENCE = frozenset({"confirmed"})          # D10: only confirmed satisfies a prerequisite


class StatusTransitionError(ValueError):
    pass


def transition(current: str, new: str) -> str:
    if current not in TRANSITIONS or new not in STATUSES:
        raise StatusTransitionError(f"unknown status {current!r} -> {new!r}")
    if new not in TRANSITIONS[current]:
        raise StatusTransitionError(f"illegal transition {current} -> {new}")
    return new


def counts_as_evidence(status: str) -> bool:
    return status in COUNTS_AS_EVIDENCE
