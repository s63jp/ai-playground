"""Phase B confirmation runner: SKELETON (M-B3). Rev 3 spec section 6.5.

Implemented and unit-tested (synthetic descriptors in tmp_path only):
  * commitment verification of a confirmation store (descriptor-file SHA and salt SHA);
  * the cross-family collision check;
  * the refusal rules R_CONFIRM_TAMPERED / LEAK / REPEAT / BURNED / TAINTED;
  * exclusive-create ledger writing (attempt numbers can never be reused).

NOT enabled: ``run_confirmation`` raises unconditionally. Enabling it is an M-B7.4 change.

Code access rule (spec 6.5 item 6): ``load_store`` is the only function that opens a confirmation store. It is called
only from this module, and the store path is always an explicit argument (never repository config). A static test
asserts no other module references it.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .pb_evidence import (
    LEDGER_FORMAT,
    canonical_json,
    sha256_bytes,
    validate_commitment,
    validate_ledger_entry,
)

R_CONFIRM_TAMPERED = "R_CONFIRM_TAMPERED"
R_CONFIRM_LEAK = "R_CONFIRM_LEAK"
R_CONFIRM_REPEAT = "R_CONFIRM_REPEAT"
R_CONFIRM_BURNED = "R_CONFIRM_BURNED"
R_CONFIRM_TAINTED = "R_CONFIRM_TAINTED"
REFUSAL_ORDER = (R_CONFIRM_TAMPERED, R_CONFIRM_LEAK, R_CONFIRM_REPEAT, R_CONFIRM_BURNED, R_CONFIRM_TAINTED)

DESCRIPTORS_FILE = "descriptors.json"
SALT_FILE = "salt.bin"
LEDGER_DIR = "ledger"


class ConfirmationDisabled(RuntimeError):
    pass


class ConfirmationRefused(RuntimeError):
    def __init__(self, rule: str, detail: str):
        super().__init__(f"{rule}: {detail}")
        self.rule, self.detail = rule, detail


@dataclass(frozen=True)
class Store:
    root: Path
    salt: bytes
    descriptors_bytes: bytes
    descriptors: list


def load_store(store_root: Path) -> Store:
    """Open a confirmation store (read only). The ONLY store loader; see the module docstring."""
    root = Path(store_root)
    salt = (root / SALT_FILE).read_bytes()
    raw = (root / DESCRIPTORS_FILE).read_bytes()
    return Store(root, salt, raw, json.loads(raw.decode("utf-8")))


def verify_store(store: Store, commitment: dict) -> None:
    """R_CONFIRM_TAMPERED unless the store matches its repository commitment."""
    errs = validate_commitment(commitment)
    if errs or commitment.get("family") != "confirm":
        raise ConfirmationRefused(R_CONFIRM_TAMPERED, f"invalid CONFIRM commitment: {errs}")
    if sha256_bytes(store.descriptors_bytes) != commitment["descriptor_file_sha256"]:
        raise ConfirmationRefused(R_CONFIRM_TAMPERED, "descriptor file SHA differs from the commitment")
    if sha256_bytes(store.salt) != commitment["salt_sha256"]:
        raise ConfirmationRefused(R_CONFIRM_TAMPERED, "salt SHA differs from the commitment")
    if len(store.descriptors) != commitment["count"]:
        raise ConfirmationRefused(R_CONFIRM_TAMPERED, "descriptor count differs from the commitment")


def collision_check(confirm_fingerprints, public_commitments) -> set:
    """Overlap between CONFIRM fingerprints and every committed CAL/DEV fingerprint (public)."""
    public = set()
    for c in public_commitments:
        if c.get("family") in ("cal", "dev"):
            public.update(c.get("fingerprints", []))
    return set(confirm_fingerprints) & public


def ledger_dir(store_root: Path, gate_id: str) -> Path:
    if not gate_id or any(ch in gate_id for ch in '\\/:*?"<>|') or gate_id.startswith("."):
        raise ValueError(f"unsafe gate id {gate_id!r}")
    return Path(store_root) / LEDGER_DIR / gate_id


def read_ledger(store_root: Path, gate_id: str) -> list[dict]:
    d = ledger_dir(store_root, gate_id)
    if not d.is_dir():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("[0-9][0-9][0-9].json"))]


def check_refusals(*, store: Store, commitment: dict, public_commitments: list, confirm_fingerprints: list,
                   ledger: list[dict], ledger_mirror: dict, checkpoint_content_sha256: str, gate_id: str,
                   set_id: str, protocol_sha256: str, bands_sha256: str, dev_set_sha256: str,
                   max_failed_attempts: int) -> None:
    """Raise ConfirmationRefused for the first rule that applies, in REFUSAL_ORDER.

    ``ledger_mirror`` maps attempt number -> the ledger-entry SHA mirrored in the M-G record. ``max_failed_attempts``
    is the owner's K (D10, fixed at M-B7.1); there is no default."""
    if not isinstance(max_failed_attempts, int) or max_failed_attempts < 1:
        raise ValueError("max_failed_attempts (K) must be an int >= 1")
    verify_store(store, commitment)
    for e in ledger:
        mirrored = ledger_mirror.get(e.get("attempt"))
        if validate_ledger_entry(e) or mirrored != sha256_bytes(canonical_json(e)):
            raise ConfirmationRefused(R_CONFIRM_TAMPERED, f"ledger attempt {e.get('attempt')} differs from its mirror")
    if set(ledger_mirror) - {e.get("attempt") for e in ledger}:
        raise ConfirmationRefused(R_CONFIRM_TAMPERED, "a mirrored ledger entry is missing from the store")
    leak = collision_check(confirm_fingerprints, public_commitments)
    if leak:
        raise ConfirmationRefused(R_CONFIRM_LEAK, f"{len(leak)} instance(s) overlap committed CAL/DEV")
    mine = [e for e in ledger if e["gate_id"] == gate_id and e["set_id"] == set_id]
    if any(e["checkpoint_content_sha256"] == checkpoint_content_sha256 for e in mine):
        raise ConfirmationRefused(R_CONFIRM_REPEAT, "this checkpoint was already submitted for this (set, gate)")
    if sum(e["verdict"] == "confirm_failed" for e in mine) >= max_failed_attempts:
        raise ConfirmationRefused(R_CONFIRM_BURNED, f"{max_failed_attempts} failed attempts: set burned for gate")
    if mine:
        first = mine[0]
        if (first["protocol_sha256"], first["bands_sha256"], first["dev_set_sha256"]) != \
                (protocol_sha256, bands_sha256, dev_set_sha256):
            raise ConfirmationRefused(R_CONFIRM_TAINTED, "gate protocol, bands or DEV set changed after first use")


def write_ledger_entry(store_root: Path, entry: dict) -> tuple[Path, str]:
    """Write the next attempt with exclusive create (``open(..., 'x')``). Returns (path, entry SHA for the mirror).
    The attempt number in ``entry`` must be the next free one; an existing file is never overwritten."""
    errs = validate_ledger_entry(entry)
    if errs or entry.get("format") != LEDGER_FORMAT:
        raise ValueError(f"invalid ledger entry: {errs}")
    d = ledger_dir(store_root, entry["gate_id"])
    d.mkdir(parents=True, exist_ok=True)
    existing = sorted(int(p.stem) for p in d.glob("[0-9][0-9][0-9].json"))
    expected = (existing[-1] + 1) if existing else 1
    if entry["attempt"] != expected:
        raise ValueError(f"attempt must be {expected}, got {entry['attempt']}")
    path = d / f"{entry['attempt']:03d}.json"
    data = canonical_json(entry)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return path, sha256_bytes(data)


def run_confirmation(*_args, **_kwargs):
    """Entry point of the confirmation run. Disabled until M-B7.4 enables it under its own approval."""
    raise ConfirmationDisabled("the confirmation runner is not enabled (M-B3 skeleton; enabling is M-B7.4)")
