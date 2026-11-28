"""Read-only brain registry: discover manifests, verify artefacts, rebuild the index.

Manifest (`brain_manifest/1` legacy, `brain_manifest/2` written by M-C), one file per brain.
A /2 manifest is named by its brain_uid (manifests/<brain_uid>.json) and must carry it; a /1
manifest is named by its brain_id. Shape shown is /1:

    {
      "format": "brain_manifest/1",
      "brain_id": "<NAME>",                 # must equal the file name stem
      "brain_type": "rl_checkpoint" | "ml_model" | <future type>,
      "version": 1,
      "created_at": <unix seconds>,
      "artefact": {
          "path": "rl/<run>/ckpt_final.json",   # relative to <experiments>/, never absolute, no '..'
          "file_sha256": "<sha256 of the artefact file bytes>"
      },
      "lineage": {"parent_brain_id": null, "operation": "fresh"},   # optional
      "contract": {...},                    # optional, type-specific
      "compatibility": {...},               # optional
      "training_history": {...},            # optional
      "evaluations": [...],                 # optional
      "content_sha256": "<sha256 of the manifest minus this key>"
    }

Hashing: SHA-256 over json.dumps(obj, sort_keys=True), the repository's convention. The
registry seals manifests with the ML registry's helper (same formula as the RL checkpoint
helper, so either is valid); RL checkpoint verification imports the RL helper lazily, so
importing this module never needs NumPy. Nothing here loads weights.

Containment: artefact paths are resolved (symlinks followed) and must stay inside the
experiments folder, the registry's permitted root. A symlink that escapes it is rejected.

Status of each registered brain (never raises for one bad entry):
    ok                 manifest valid and artefact verified against its recorded hash
    missing_artefact   manifest valid, artefact file not present (any brain type)
    artefact_mismatch  artefact present but its bytes or internal hash differ
    invalid_manifest   manifest unreadable, malformed, unsealed, or its path escapes the root
    unsupported_format manifest written in a format version this code does not know
                       (preserved untouched; listed, never verified)
    unknown_type       valid manifest of a brain type with no verifier here, artefact present
                       (preserved; bytes not verified)

Each record also carries the manifest metadata (version, created_at, lineage, format,
manifest_sha256, contract, compatibility, training_history, evaluations). An optional field
absent from the manifest is reported as null; nothing is invented.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path, PurePosixPath

from ..config import resolve_path
from ..ml.registry import _hash as _seal_hash

MANIFEST_FORMAT = "brain_manifest/1"          # legacy: readable, never written by M-C
MANIFEST_FORMAT_V2 = "brain_manifest/2"       # written by M-C registrations (brain_uid required)
SUPPORTED_MANIFEST_FORMATS = (MANIFEST_FORMAT, MANIFEST_FORMAT_V2)
INDEX_FORMAT = "brain_index/1"

STATUS_OK = "ok"
STATUS_MISSING = "missing_artefact"
STATUS_MISMATCH = "artefact_mismatch"
STATUS_INVALID = "invalid_manifest"
STATUS_UNSUPPORTED = "unsupported_format"
STATUS_UNKNOWN_TYPE = "unknown_type"

BRAIN_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,60}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ML_ARTEFACT_RE = re.compile(r"^ml/models/[A-Za-z0-9_\-]{1,40}/[A-Za-z0-9_\-]{1,40}/v\d+\.json$")

_METADATA_KEYS = ("version", "created_at", "lineage", "format", "contract", "compatibility",
                  "training_history", "evaluations", "brain_uid", "identity_sha256",
                  "contract_sha256", "registered_by", "imported_from")
UUID4_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


class _Invalid(Exception):
    """Internal: a manifest field is wrong or a path escapes the root; the message says which."""


def default_root(cfg: dict) -> Path:
    """<experiments>/brains, beside <experiments>/ml. Derived from the database path so it
    follows the same experiments root as every other store. Does not create anything."""
    return resolve_path(cfg, cfg["database"]).parent / "brains"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_artefact_path(base: Path, rel) -> Path:
    """Resolve a manifest's artefact path under `base` (the experiments folder).

    Refuses absolute paths, drive letters, backslashes and '..' segments syntactically, then
    resolves symlinks and refuses any result outside `base`, so neither a string trick nor a
    symlink can point the registry at files outside the experiments tree."""
    if not isinstance(rel, str) or not rel:
        raise _Invalid("artefact.path must be a non-empty string")
    if "\\" in rel or re.match(r"^[A-Za-z]:", rel):
        raise _Invalid("artefact.path must use forward slashes and no drive letter")
    p = PurePosixPath(rel)
    if p.is_absolute() or any(part in ("..", "") for part in p.parts):
        raise _Invalid("artefact.path must be relative and must not contain '..'")
    root = base.resolve()
    full = root.joinpath(*p.parts).resolve()
    if full == root or not full.is_relative_to(root):
        raise _Invalid("artefact path escapes the registry root (symlink pointing outside)")
    return full


def _blank_metadata() -> dict:
    return {k: None for k in _METADATA_KEYS} | {"manifest_sha256": None}


def _metadata(body: dict) -> dict:
    """Manifest metadata as recorded. Optional fields that are absent come back as None."""
    return {k: body.get(k) for k in _METADATA_KEYS} | {"manifest_sha256": body.get("content_sha256")}


class BrainRegistry:
    """Read-only view over <root>/manifests. Construction creates nothing on disk."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.manifests_dir = self.root / "manifests"
        self.index_path = self.root / "index.json"

    # ------------------------------------------------------------- discovery
    def scan(self) -> list[dict]:
        """Read and verify every manifest. One record per manifest file, sorted by brain_id."""
        if not self.manifests_dir.is_dir():
            return []
        return [self._read_one(p) for p in sorted(self.manifests_dir.glob("*.json"))]

    def list_brains(self, *, status: str | None = None, brain_type: str | None = None) -> list[dict]:
        out = self.scan()
        if status is not None:
            out = [r for r in out if r["status"] == status]
        if brain_type is not None:
            out = [r for r in out if r.get("brain_type") == brain_type]
        return out

    def get(self, key: str) -> dict | None:
        """Look up by brain_id (the slug) or by the manifest's file stem (the brain_uid)."""
        for rec in self.scan():
            if rec["brain_id"] == key or Path(rec["manifest"]).stem == key:
                return rec
        return None

    # ------------------------------------------------------------- one manifest
    def _read_one(self, path: Path) -> dict:
        rec = {"brain_id": path.stem, "manifest": f"manifests/{path.name}", "brain_type": None,
               "artefact_path": None, "artefact_exists": None, "status": None, "message": "",
               **_blank_metadata()}
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return self._done(rec, STATUS_INVALID, f"manifest unreadable: {exc}")
        if not isinstance(body, dict):
            return self._done(rec, STATUS_INVALID, "manifest is not a JSON object")

        rec.update(_metadata(body))
        if isinstance(body.get("brain_id"), str):
            rec["brain_id"] = body["brain_id"]          # the human slug, not the file name
        rec["brain_type"] = body.get("brain_type") if isinstance(body.get("brain_type"), str) else None
        fmt = body.get("format")
        if fmt not in SUPPORTED_MANIFEST_FORMATS:
            if isinstance(fmt, str) and fmt.startswith("brain_manifest/"):
                return self._done(rec, STATUS_UNSUPPORTED,
                                  f"manifest format {fmt!r} is not understood by this code; preserved unread")
            return self._done(rec, STATUS_INVALID, f"unrecognised manifest format {fmt!r}")

        # the manifest's own write-once seal
        seal = body.get("content_sha256")
        if _seal_hash({k: v for k, v in body.items() if k != "content_sha256"}) != seal:
            return self._done(rec, STATUS_INVALID, "manifest content hash differs (edited or truncated)")

        try:
            self._check_fields(path, body)
            artefact = body["artefact"]
            full = _safe_artefact_path(self._experiments_dir(), artefact["path"])
        except _Invalid as exc:
            return self._done(rec, STATUS_INVALID, str(exc))

        rec["artefact_path"] = artefact["path"]
        rec["artefact_exists"] = full.is_file()
        btype = body["brain_type"]

        if btype == "rl_checkpoint" and not artefact["path"].endswith(".json"):
            return self._done(rec, STATUS_INVALID, "rl_checkpoint artefact must be a .json checkpoint")
        if btype == "ml_model" and not ML_ARTEFACT_RE.match(artefact["path"]):
            return self._done(rec, STATUS_INVALID,
                              "ml_model artefact must be ml/models/<owner>/<name>/v<k>.json")

        # a referenced artefact that is absent is missing, whatever its type
        if not rec["artefact_exists"]:
            return self._done(rec, STATUS_MISSING, f"artefact not found: {artefact['path']}")

        if btype not in _VERIFIERS:
            return self._done(rec, STATUS_UNKNOWN_TYPE,
                              f"brain type {btype!r} has no verifier in this code; preserved unverified")
        status, msg = _VERIFIERS[btype](full, artefact["file_sha256"])
        return self._done(rec, status, msg)

    @staticmethod
    def _done(rec: dict, status: str, message: str) -> dict:
        rec["status"] = status
        rec["message"] = message
        rec["usable"] = status == STATUS_OK
        return rec

    def _experiments_dir(self) -> Path:
        # brains live at <experiments>/brains, so artefact paths are relative to <experiments>
        return self.root.parent

    @staticmethod
    def _check_fields(path: Path, body: dict) -> None:
        if body.get("format") == MANIFEST_FORMAT_V2 and "brain_uid" not in body:
            raise _Invalid("brain_manifest/2 requires brain_uid")
        if "brain_uid" in body:
            # registered manifests (M-C): the file is named by the UID, and the UID is a UUIDv4
            if body.get("brain_uid") != path.stem or not UUID4_RE.match(path.stem):
                raise _Invalid("brain_uid must be a UUIDv4 equal to the manifest file name")
        elif body.get("brain_id") != path.stem:
            raise _Invalid(f"brain_id {body.get('brain_id')!r} does not match file name {path.stem!r}")
        if not isinstance(body.get("brain_id"), str) or not BRAIN_ID_RE.match(body["brain_id"]):
            raise _Invalid("brain_id must be 1-60 letters, digits, '_' or '-'")
        if not isinstance(body.get("brain_type"), str) or not body["brain_type"]:
            raise _Invalid("brain_type must be a non-empty string")
        art = body.get("artefact")
        if not isinstance(art, dict):
            raise _Invalid("artefact must be an object with path and file_sha256")
        if not isinstance(art.get("path"), str):
            raise _Invalid("artefact.path must be a string")
        if not isinstance(art.get("file_sha256"), str) or not SHA256_RE.match(art["file_sha256"]):
            raise _Invalid("artefact.file_sha256 must be 64 lowercase hex characters")
        lin = body.get("lineage")
        if lin is not None and not isinstance(lin, dict):
            raise _Invalid("lineage, when present, must be an object")

    # ------------------------------------------------------------- index (derived)
    def build_index(self) -> dict:
        """The derived index, computed in memory. Deterministic: no timestamps of its own."""
        recs = self.scan()
        return {
            "format": INDEX_FORMAT,
            "derived": True,
            "source": "manifests/*.json",
            "counts": dict(sorted(Counter(r["status"] for r in recs).items())),
            "brains": recs,
        }

    def write_index(self) -> dict:
        """Rebuild index.json. The ONLY file this class ever writes; manifests and artefacts
        are untouched. Written atomically via a temp file then os.replace."""
        index = self.build_index()
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / "index.json.tmp"
        tmp.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.index_path)
        return index


# ----------------------------------------------------------------- verifiers
def _verify_bytes_and_seal(path: Path, file_sha256: str, seal_hash, expected_format: str | None,
                           label: str) -> tuple[str, str]:
    if _file_sha256(path) != file_sha256:
        return STATUS_MISMATCH, f"{label} file bytes differ from the manifest's file_sha256"
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return STATUS_MISMATCH, f"{label} is unreadable: {exc}"
    if not isinstance(body, dict):
        return STATUS_MISMATCH, f"{label} is not a JSON object"
    if expected_format is not None and body.get("format") != expected_format:
        return STATUS_MISMATCH, f"{label} format {body.get('format')!r} != {expected_format!r}"
    if seal_hash({k: v for k, v in body.items() if k != "content_sha256"}) != body.get("content_sha256"):
        return STATUS_MISMATCH, f"{label} internal content hash differs"
    return STATUS_OK, f"{label} verified"


def _verify_rl(path: Path, file_sha256: str) -> tuple[str, str]:
    # imported here, not at module top, so importing the registry never needs NumPy
    from ..rl.checkpoint import FORMAT as RL_CHECKPOINT_FORMAT, _hash as rl_hash
    return _verify_bytes_and_seal(path, file_sha256, rl_hash, RL_CHECKPOINT_FORMAT, "rl_checkpoint")


def _verify_ml(path: Path, file_sha256: str) -> tuple[str, str]:
    # ML models are versioned JSON bodies with no format tag, sealed by the ML registry hash
    return _verify_bytes_and_seal(path, file_sha256, _seal_hash, None, "ml_model")


_VERIFIERS = {"rl_checkpoint": _verify_rl, "ml_model": _verify_ml}
