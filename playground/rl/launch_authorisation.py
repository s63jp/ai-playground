"""Phase B single-use, run-scoped launch authorisation records (decision D1). M-B7.4.

A record is a JSON file in the authorisation folder outside the repository (OD-3:
``C:\\Users\\jamie\\pb_launch_authorisations\\``), created only on an explicit owner instruction (an M-B8.1-type
step). ``decide()`` receives it as an INPUT (like ``source_meta``); it is not a second authority.

Consumption: immediately after an accepted decision and BEFORE any folder, file, registration or lineage write,
the CLI calls ``consume()``, which creates ``<nonce>.consumed`` next to the record with exclusive create. If that
fails the run aborts, so one record can start at most one process even if the flag stays True.

Nothing here sets a flag, launches anything or creates a record by itself; ``make_record`` exists for the owner's
activation step and is never called by the trainer.
"""
from __future__ import annotations

import json
import os
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path

RECORD_FORMAT = "pb_launch_authorisation/1"
DEFAULT_FOLDER = Path(r"C:\Users\jamie\pb_launch_authorisations")
FIELDS = ("format", "ladder_id", "operation", "run_name", "source_checkpoint_sha256", "max_decisions",
          "issued_at", "expires_at", "nonce", "approval_ref")
_NONCE = re.compile(r"^[0-9a-f]{32}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


def _ts(s):
    dt = datetime.fromisoformat(str(s))
    if dt.tzinfo is None:
        raise ValueError("timestamps must carry a timezone")
    return dt


def validate_record(rec) -> list[str]:
    """Schema problems (empty list = well formed). Says nothing about matching a request or expiry."""
    if not isinstance(rec, dict):
        return ["record is not an object"]
    errs = []
    missing = [f for f in FIELDS if f not in rec]
    if missing:
        errs.append(f"missing fields: {missing}")
    extra = sorted(set(rec) - set(FIELDS))
    if extra:
        errs.append(f"unknown fields: {extra}")
    if rec.get("format") != RECORD_FORMAT:
        errs.append("bad format")
    if rec.get("ladder_id") != "m7_pb":
        errs.append("a launch authorisation is only for ladder m7_pb")
    if rec.get("operation") not in ("fresh", "resume"):
        errs.append("operation must be fresh or resume")
    if rec.get("operation") == "resume" and not _SHA.match(str(rec.get("source_checkpoint_sha256") or "")):
        errs.append("a resume record names the source checkpoint content SHA-256")
    if rec.get("operation") == "fresh" and rec.get("source_checkpoint_sha256") is not None:
        errs.append("a fresh record has no source checkpoint")
    if not isinstance(rec.get("run_name"), str) or not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$",
                                                                 rec.get("run_name", "")):
        errs.append("bad run_name")
    md = rec.get("max_decisions")
    if not isinstance(md, int) or isinstance(md, bool) or md < 1:
        errs.append("max_decisions must be a positive int")
    if not _NONCE.match(str(rec.get("nonce") or "")):
        errs.append("nonce must be 32 lowercase hex characters")
    try:
        if _ts(rec.get("expires_at")) <= _ts(rec.get("issued_at")):
            errs.append("expires_at must be after issued_at")
    except (TypeError, ValueError) as e:
        errs.append(f"bad timestamps: {e}")
    if not isinstance(rec.get("approval_ref"), str) or not rec.get("approval_ref"):
        errs.append("approval_ref is required")
    return errs


def consumed_marker(record_path: Path, nonce: str) -> Path:
    return Path(record_path).parent / f"{nonce}.consumed"


def load(record_path) -> dict:
    """Read a record (read-only) and report whether it has been consumed. Never raises for a bad record: the
    problems are returned for decide() to refuse on."""
    p = Path(record_path)
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return {"record": None, "path": str(p), "consumed": False, "problems": [f"unreadable record: {e}"]}
    problems = validate_record(rec)
    consumed = bool(not problems and consumed_marker(p, rec["nonce"]).exists())
    return {"record": rec, "path": str(p), "consumed": consumed, "problems": problems}


def check(launch: dict | None, *, ladder_id: str, operation: str, run_name: str | None,
          source_checkpoint_sha256: str | None, now: datetime | None = None) -> str | None:
    """None if ``launch`` (as returned by ``load``) authorises exactly this request; otherwise the reason."""
    if not launch:
        return "no launch authorisation record was given"
    if launch.get("problems"):
        return f"invalid launch authorisation record: {launch['problems']}"
    rec = launch["record"]
    if launch.get("consumed"):
        return "the launch authorisation record is already consumed (single use)"
    now = now or datetime.now(UTC)
    if now >= _ts(rec["expires_at"]):
        return "the launch authorisation record has expired"
    if now < _ts(rec["issued_at"]):
        return "the launch authorisation record is not yet valid"
    for key, want in (("ladder_id", ladder_id), ("operation", operation), ("run_name", run_name),
                      ("source_checkpoint_sha256", source_checkpoint_sha256)):
        if rec.get(key) != want:
            return f"the launch authorisation record does not match this request ({key})"
    return None


def consume(launch: dict) -> Path:
    """Create ``<nonce>.consumed`` with exclusive create. Raises FileExistsError if already consumed."""
    marker = consumed_marker(Path(launch["path"]), launch["record"]["nonce"])
    fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "wb") as f:
        f.write(json.dumps({"consumed_at": datetime.now(UTC).isoformat(),
                            "run_name": launch["record"]["run_name"]}).encode("utf-8"))
    return marker


def make_record(*, operation: str, run_name: str, max_decisions: int, issued_at: datetime, expires_at: datetime,
                approval_ref: str, source_checkpoint_sha256: str | None = None) -> dict:
    """Build (not write) a record for the owner's activation step. The nonce is random."""
    rec = {"format": RECORD_FORMAT, "ladder_id": "m7_pb", "operation": operation, "run_name": run_name,
           "source_checkpoint_sha256": source_checkpoint_sha256, "max_decisions": int(max_decisions),
           "issued_at": issued_at.isoformat(), "expires_at": expires_at.isoformat(),
           "nonce": secrets.token_hex(16), "approval_ref": approval_ref}
    errs = validate_record(rec)
    if errs:
        raise ValueError(errs)
    return rec
