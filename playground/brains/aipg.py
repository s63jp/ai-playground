"""M-I / M-J: portable `.aipg` packages (design §2.6, Part 4).

    export_brain(brains_root, brain_uid, out_path, *, resumable=False) -> result dict
    import_brain(brains_root, package_path)                          -> result dict

A package is a ZIP (deflate) with a fixed member order and fixed timestamps, so the same brain always
exports to the same bytes. The native artefact is carried BYTE-FOR-BYTE: nothing is re-encoded.

Members (format "aipg/1"):
    aipg.json            envelope: format, brain_type, brain_uid, brain_id, identity_sha256,
                         contract_sha256, payload_kind, payload_member, created_at, optimizer_state,
                         export_mode, writer, required_members, sums_sha256
    SHA256SUMS           "<sha256>  <member>" for every member except aipg.json and SHA256SUMS
    manifest.json        the registered manifest, byte-for-byte
    contract.json        copies of the manifest's contract, compatibility, lineage and training blocks
    compatibility.json
    lineage.json
    training.json
    payload/ckpt.json    rl_checkpoint: the native checkpoint, byte-for-byte
    payload/model.json   ml_model:      reserved (ML import is not supported; see below)

Required members: the envelope's `required_members` lists the members essential to the package format
(the manifest, the four sidecars, and the payload). A reader refuses a package that requires a member it
does not understand, and one that lists a required member it does not contain. A package without the
field (written before it existed) is read as requiring nothing beyond the fixed layout.

Optional members: within aipg/1, unknown members with a plain relative name are accepted if they are
listed in SHA256SUMS. They are hashed and reported (ignored_optional_members), not stored.

Trust chain on import: aipg.json's sums_sha256 binds SHA256SUMS; SHA256SUMS lists every other member
with its hash; the manifest is sealed; the payload's file hash equals the manifest's artefact hash; the
payload passes its native verifier; its contract and identity are re-derived and must match. aipg.json
itself is not listed in SHA256SUMS (it carries that list's hash, so listing it would be circular); its
fields are instead cross-checked against the manifest.

Streaming and memory: no archive member is read into a single buffer except the small metadata members
(bounded by MAX_META_BYTES). The payload streams to a staging file under brains/staging/. Optional
members are hashed and discarded. Export writes the zip to a temporary file and streams the payload from
the registered artefact. The native loaders parse a checkpoint as JSON, so verification holds one
checkpoint in memory at a time; that is the remaining peak.

Size limits: each member is read through zipfile, which stops at the size its header declares and checks
its CRC there. Reading counts the bytes that actually decompress, and fails at the first byte past the
per-member or package limit. A header that understates its member is refused by the CRC check, so no
read ever exceeds the declared size. The declared size is also checked against the limit before reading.

Default export is LOADABLE: it refuses a checkpoint that carries optimiser state (R_OPTIMIZER_STATE),
because omitting that state would re-encode the native artefact. `resumable=True` exports it unchanged
and records optimizer_state "included" (design §4.6 / D4).

Import is all-or-nothing: every check runs before any write. The payload is staged under brains/staging/,
verified there, then, under the registry lock, linked to brains/imported/<uid>/ckpt.json, with the manifest
published last. Staging is removed in every case. A UID is never overwritten; an identical UID is a no-op.

Import identity (design §2.6): a new brain_uid is registered with its recorded identity, lineage and
contract, and an `imported_from` block recording the package hash and original path. An existing uid with
identical content is "unchanged". An existing uid with different content is refused. The same identity
under another uid is refused (R_DUPLICATE_IDENTITY).

ML models: export works; import is refused (R_UNSUPPORTED_TYPE), because the registry only accepts ML
artefacts under ml/models/, and placing an imported model there is a separate decision.

Refusal codes:
  R_BAD_INPUT, R_BAD_OUTPUT, R_INVALID_UID, R_UNKNOWN_UID, R_MANIFEST     export / input
  R_OPTIMIZER_STATE      export refused by default (checkpoint carries optimiser state)
  R_PACKAGE_UNREADABLE   not a readable ZIP
  R_PACKAGE_STRUCTURE    unsafe path, link, encrypted or directory entry, invalid name, unexpected payload,
                         missing member, too many members, a size limit exceeded
  R_PACKAGE_VERSION      envelope format not aipg/1
  R_PACKAGE_METADATA     envelope or manifest malformed or missing a required field
  R_PACKAGE_INTEGRITY    hash, seal, consistency, CRC or contract/identity check failed
  R_UNKNOWN_REQUIRED_MEMBER  the envelope requires a member this reader does not understand
  R_UNSUPPORTED_TYPE     brain type cannot be imported
  R_NATIVE_LOAD          the native loader refused the payload
  R_UID_CONFLICT         the uid exists with different content
  R_DUPLICATE_IDENTITY   the same identity is registered under another uid
  R_BRAIN_ID_TAKEN       the brain_id is used by another brain
  R_ARTEFACT_CONFLICT    the destination artefact exists with different bytes
  R_LOCK                 the registry lock could not be taken
  R_IMPORT_FAILED        a write failed; what was created was removed
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import uuid
import zipfile
from pathlib import Path

from ..ml.registry import _hash as _seal_hash
from .load import RULE_INVALID_UID, RULE_MANIFEST, RULE_NATIVE_LOAD, RULE_UNKNOWN_UID, RegisteredContract, find_record
from .lock import RegistryLock, RegistryLockError
from .registry import (BRAIN_ID_RE, MANIFEST_FORMAT_V2, STATUS_OK, UUID4_RE, SHA256_RE, BrainRegistry,
                       _VERIFIERS, _file_sha256, _safe_artefact_path)
from .resume import PROTECTED_BASELINES
from .writer import RULE_LOCK, _EXTRACTORS, _NoContract, _publish

AIPG_FORMAT = "aipg/1"
WRITER = "aipg-writer/M-I"
IMPORTER = "aipg-import/M-J"

ENVELOPE = "aipg.json"
SUMS = "SHA256SUMS"
MANIFEST = "manifest.json"
SIDECARS = {"contract.json": "contract", "compatibility.json": "compatibility",
            "lineage.json": "lineage", "training.json": "training"}
PAYLOAD_MEMBER = {"rl_checkpoint": "payload/ckpt.json", "ml_model": "payload/model.json"}
PAYLOAD_KIND = {"rl_checkpoint": "rl_checkpoint/1", "ml_model": "ml_model_json_unversioned"}
PAYLOAD_NAMES = frozenset(PAYLOAD_MEMBER.values())
MEMBER_ORDER = (ENVELOPE, SUMS, MANIFEST, "contract.json", "compatibility.json", "lineage.json",
                "training.json", PAYLOAD_MEMBER["rl_checkpoint"], PAYLOAD_MEMBER["ml_model"])
KNOWN_MEMBERS = frozenset(MEMBER_ORDER)           # the members this reader understands
META_MEMBERS = frozenset({ENVELOPE, SUMS, MANIFEST, *SIDECARS})   # small; held in memory
REQUIRED_MEMBERS = frozenset(META_MEMBERS)        # the fixed layout; a payload is required separately
ENVELOPE_KEYS = ("format", "brain_type", "brain_uid", "brain_id", "identity_sha256", "contract_sha256",
                 "payload_kind", "payload_member", "created_at", "optimizer_state", "export_mode",
                 "writer", "sums_sha256")
MAX_MEMBER_BYTES = 256 * 2 ** 20                  # per member, decompressed
MAX_PACKAGE_BYTES = 512 * 2 ** 20                 # whole package, decompressed (and the file itself)
MAX_META_BYTES = 4 * 2 ** 20                      # each small metadata member, held in memory
MAX_MEMBERS = 256
READ_CHUNK = 1 << 20
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+){0,3}$")
FIXED_TIME = (1980, 1, 1, 0, 0, 0)
STAGED_PAYLOAD = "payload.json"

RULE_BAD_INPUT = "R_BAD_INPUT"
RULE_BAD_OUTPUT = "R_BAD_OUTPUT"
RULE_OPTIMIZER_STATE = "R_OPTIMIZER_STATE"
RULE_PACKAGE_UNREADABLE = "R_PACKAGE_UNREADABLE"
RULE_PACKAGE_STRUCTURE = "R_PACKAGE_STRUCTURE"
RULE_PACKAGE_VERSION = "R_PACKAGE_VERSION"
RULE_PACKAGE_METADATA = "R_PACKAGE_METADATA"
RULE_PACKAGE_INTEGRITY = "R_PACKAGE_INTEGRITY"
RULE_UNKNOWN_REQUIRED_MEMBER = "R_UNKNOWN_REQUIRED_MEMBER"
RULE_UNSUPPORTED_TYPE = "R_UNSUPPORTED_TYPE"
RULE_UID_CONFLICT = "R_UID_CONFLICT"
RULE_DUPLICATE_IDENTITY = "R_DUPLICATE_IDENTITY"
RULE_BRAIN_ID_TAKEN = "R_BRAIN_ID_TAKEN"
RULE_ARTEFACT_CONFLICT = "R_ARTEFACT_CONFLICT"
RULE_IMPORT_FAILED = "R_IMPORT_FAILED"


class _Refuse(Exception):
    def __init__(self, rule: str, message: str):
        super().__init__(message)
        self.rule = rule
        self.message = message


def _refused(rule: str, message: str, **extra) -> dict:
    return {"status": "refused", "rule": rule, "message": message, "written": [], **extra}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canon(obj) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")


def essential_members(btype: str) -> list:
    """The members a package of this brain type cannot be read without (written as required_members)."""
    return [MANIFEST, *SIDECARS, PAYLOAD_MEMBER[btype]]


def _ordered(names) -> list:
    return [n for n in MEMBER_ORDER if n in names] + sorted(n for n in names if n not in MEMBER_ORDER)


def _sums_bytes(digests: dict) -> bytes:
    return "".join(f"{digests[n]}  {n}\n" for n in sorted(digests)).encode("utf-8")


def _write_zip(dest, sources: dict) -> None:
    """Write the deterministic container to a path or a binary file object. `sources` maps a member
    name to bytes, or to a Path whose bytes are streamed in chunks (never held in memory)."""
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in _ordered(sources):
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            src = sources[name]
            if isinstance(src, bytes):
                z.writestr(info, src)
            else:
                with open(src, "rb") as fin, z.open(info, "w", force_zip64=True) as fout:
                    shutil.copyfileobj(fin, fout, READ_CHUNK)


def _assemble(members: dict, envelope: dict) -> bytes:
    """A complete package in memory from `members` (bytes; excluding the envelope and SUMS), with SUMS and
    the envelope's sums_sha256 computed. Used to build packages in memory (tests and tooling)."""
    digests = {n: _sha(b) for n, b in members.items()}
    sums = _sums_bytes(digests)
    env = {**envelope, "sums_sha256": _sha(sums)}
    buf = io.BytesIO()
    _write_zip(buf, {**members, ENVELOPE: _canon(env), SUMS: sums})
    return buf.getvalue()


def _output_reason(out: Path, root: Path) -> str | None:
    if out.suffix != ".aipg":
        return "the output must end in .aipg"
    if out.exists():
        return "the output already exists; export never overwrites"
    target = out.resolve()
    if not target.parent.is_dir():
        return "the output folder does not exist"
    if target.is_relative_to(root.resolve()):
        return "the output must not be inside the brain registry"
    if target.is_relative_to(PROTECTED_BASELINES.resolve()):
        return "the output must not be inside the protected baselines"
    return None


def _has_optimizer(body: dict) -> bool:
    opt = body.get("optimizer") or {}
    return any(v for v in opt.values()) if isinstance(opt, dict) else False


# ------------------------------------------------------------------ export
def export_brain(brains_root, brain_uid, out_path, *, resumable: bool = False) -> dict:
    root = Path(brains_root)
    if not isinstance(brain_uid, str) or not UUID4_RE.match(brain_uid):
        return _refused(RULE_INVALID_UID, "brain_uid must be a UUIDv4")
    out = Path(out_path)
    reason = _output_reason(out, root)
    if reason is not None:
        return _refused(RULE_BAD_OUTPUT, reason)

    rec = find_record(root, brain_uid)
    if rec is None:
        return _refused(RULE_UNKNOWN_UID, f"no registered brain has uid {brain_uid}")
    if rec["status"] != STATUS_OK:
        return _refused(RULE_MANIFEST, rec["message"], brain_status=rec["status"])

    manifest_bytes = (root / "manifests" / f"{brain_uid}.json").read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    btype = manifest["brain_type"]
    full = _safe_artefact_path(root.parent, manifest["artefact"]["path"])
    status, msg = _VERIFIERS[btype](full, manifest["artefact"]["file_sha256"])
    if status != STATUS_OK:
        return _refused(RULE_MANIFEST, msg, brain_status=status)

    has_opt = False
    if btype == "rl_checkpoint":
        has_opt = _has_optimizer(json.loads(full.read_text(encoding="utf-8")))
    if has_opt and not resumable:
        return _refused(RULE_OPTIMIZER_STATE,
                        "this checkpoint carries optimiser state; a default (loadable) export would have to "
                        "re-encode it, which is not allowed. Export with resumable=True to include it unchanged")

    payload_name = PAYLOAD_MEMBER[btype]
    sources = {MANIFEST: manifest_bytes,
               **{name: _canon(manifest.get(key)) for name, key in SIDECARS.items()},
               payload_name: full}                       # the payload is streamed from the artefact
    digests = {n: (_file_sha256(s) if isinstance(s, Path) else _sha(s)) for n, s in sources.items()}
    sums = _sums_bytes(digests)
    envelope = {
        "format": AIPG_FORMAT, "brain_type": btype, "brain_uid": brain_uid,
        "brain_id": manifest["brain_id"], "identity_sha256": manifest["identity_sha256"],
        "contract_sha256": manifest["contract_sha256"], "payload_kind": PAYLOAD_KIND[btype],
        "payload_member": payload_name, "created_at": manifest["created_at"],
        "optimizer_state": "included" if has_opt else "absent",
        "export_mode": "resumable" if resumable else "loadable", "writer": WRITER,
        "required_members": essential_members(btype), "sums_sha256": _sha(sums),
    }
    sources = {**sources, ENVELOPE: _canon(envelope), SUMS: sums}

    tmp = out.with_name(f".{out.name}.{uuid.uuid4().hex}.tmp")
    try:
        _write_zip(tmp, sources)
        os.link(tmp, out)                                # exclusive: fails if the output appeared
    except FileExistsError:
        return _refused(RULE_BAD_OUTPUT, "the output already exists; export never overwrites")
    finally:
        tmp.unlink(missing_ok=True)
    return {"status": "exported", "brain_uid": brain_uid, "brain_id": manifest["brain_id"],
            "brain_type": btype, "identity_sha256": manifest["identity_sha256"],
            "export_mode": "resumable" if resumable else "loadable",
            "optimizer_state": "included" if has_opt else "absent",
            "required_members": essential_members(btype),
            "package_sha256": _file_sha256(out), "members": _ordered(sources),
            "written": [str(out)]}


# ------------------------------------------------------------------ import: streaming the package
def _check_names(infos) -> None:
    """Every name and entry type, before any member is read."""
    if len(infos) > MAX_MEMBERS:
        raise _Refuse(RULE_PACKAGE_STRUCTURE, f"too many members ({len(infos)})")
    names = [i.filename for i in infos]
    folded = [n.casefold() for n in names]
    if len(set(folded)) != len(folded):
        raise _Refuse(RULE_PACKAGE_STRUCTURE, "a member name appears more than once (case-insensitively)")
    for info in infos:
        n = info.filename
        if n.startswith("/") or "\\" in n or re.match(r"^[A-Za-z]:", n) or ".." in n.split("/"):
            raise _Refuse(RULE_PACKAGE_STRUCTURE, f"unsafe member path {n!r} (traversal or absolute)")
        mode = (info.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            raise _Refuse(RULE_PACKAGE_STRUCTURE, f"member {n!r} is a symbolic link")
        if mode == 0o040000 or n.endswith("/"):
            raise _Refuse(RULE_PACKAGE_STRUCTURE, f"member {n!r} is a directory entry")
        if info.flag_bits & 0x1:
            raise _Refuse(RULE_PACKAGE_STRUCTURE, f"member {n!r} is encrypted")
        if not SAFE_NAME.match(n):
            raise _Refuse(RULE_PACKAGE_STRUCTURE, f"member name {n!r} is not a plain relative path")
        if n.startswith("payload/") and n not in PAYLOAD_NAMES:
            raise _Refuse(RULE_PACKAGE_STRUCTURE, f"unexpected payload member {n!r}")
        if info.file_size > MAX_MEMBER_BYTES:            # early reject on the declaration (never relied on)
            raise _Refuse(RULE_PACKAGE_STRUCTURE, f"member {n!r} exceeds the permitted size")
    missing = sorted(REQUIRED_MEMBERS - set(names))
    if missing:
        raise _Refuse(RULE_PACKAGE_STRUCTURE, f"missing member(s): {missing}")
    if len([n for n in names if n.startswith("payload/")]) != 1:
        raise _Refuse(RULE_PACKAGE_STRUCTURE, "exactly one payload member is required")


def _copy_bounded(z: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int, dest, what: str):
    """Stream one member: count and hash the bytes that actually decompress, write them to `dest` (a
    binary file, or None to discard), and stop at the first byte past `limit`. Returns (count, sha256)."""
    declared = info.file_size
    if declared > limit:
        raise _Refuse(RULE_PACKAGE_STRUCTURE, f"{what} exceeds the permitted size")
    digest = hashlib.sha256()
    count = 0
    try:
        with z.open(info) as fh:
            while True:
                chunk = fh.read(READ_CHUNK)
                if not chunk:
                    break
                count += len(chunk)
                if count > limit:
                    raise _Refuse(RULE_PACKAGE_STRUCTURE, f"{what} expands beyond the permitted size")
                digest.update(chunk)
                if dest is not None:
                    dest.write(chunk)
    except _Refuse:
        raise
    except Exception as exc:
        raise _Refuse(RULE_PACKAGE_INTEGRITY, f"{what} could not be read intact: {exc}")
    if count != declared:
        raise _Refuse(RULE_PACKAGE_INTEGRITY, f"{what} declares {declared} bytes but decompresses to {count}")
    return count, digest.hexdigest()


def _stream_package(pkg: Path, stage: Path) -> dict:
    """Read every member once, from the file on disk. Small metadata is kept in memory; the payload is
    written to the staging folder; every other member is hashed and discarded."""
    try:
        z = zipfile.ZipFile(pkg)
    except zipfile.BadZipFile as exc:
        raise _Refuse(RULE_PACKAGE_UNREADABLE, f"not a readable .aipg (ZIP) package: {exc}")
    with z:
        infos = z.infolist()
        _check_names(infos)
        small, digests = {}, {}
        payload_name = next(i.filename for i in infos if i.filename.startswith("payload/"))
        total = 0
        with open(stage / STAGED_PAYLOAD, "wb") as payload_fh:
            for info in infos:
                n = info.filename
                budget = min(MAX_MEMBER_BYTES, MAX_PACKAGE_BYTES - total)
                what = f"member {n!r}"
                if n in META_MEMBERS:
                    buf = io.BytesIO()
                    count, digest = _copy_bounded(z, info, min(MAX_META_BYTES, budget), buf, what)
                    small[n] = buf.getvalue()
                elif n in PAYLOAD_NAMES:
                    count, digest = _copy_bounded(z, info, budget, payload_fh, what)
                else:
                    count, digest = _copy_bounded(z, info, budget, None, what)
                total += count
                if total > MAX_PACKAGE_BYTES:
                    raise _Refuse(RULE_PACKAGE_STRUCTURE, "the package expands beyond the permitted size")
                digests[n] = digest
    return {"small": small, "digests": digests, "payload_name": payload_name,
            "payload_path": stage / STAGED_PAYLOAD}


def _json_obj(data: bytes, label: str) -> dict:
    try:
        obj = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise _Refuse(RULE_PACKAGE_METADATA, f"{label} is not valid JSON: {exc}")
    if not isinstance(obj, dict):
        raise _Refuse(RULE_PACKAGE_METADATA, f"{label} must be a JSON object")
    return obj


def _parse_sums(data: bytes) -> dict:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise _Refuse(RULE_PACKAGE_INTEGRITY, "SHA256SUMS is not UTF-8")
    listed = {}
    for line in text.splitlines():
        parts = line.split("  ", 1)
        if len(parts) != 2 or not SHA256_RE.match(parts[0]) or parts[1] in listed:
            raise _Refuse(RULE_PACKAGE_INTEGRITY, f"malformed or repeated SHA256SUMS line: {line[:80]!r}")
        listed[parts[1]] = parts[0]
    return listed


def _validate_package(streamed: dict) -> dict:
    """Every check that needs no further disk read. Returns the parts the write phase needs."""
    small, digests = streamed["small"], streamed["digests"]
    names = set(digests)
    env = _json_obj(small[ENVELOPE], ENVELOPE)
    fmt = env.get("format")
    m = re.match(r"^aipg/(\d+)$", fmt) if isinstance(fmt, str) else None
    if m is None or int(m.group(1)) != 1:
        raise _Refuse(RULE_PACKAGE_VERSION, f"unsupported package format {fmt!r}; this reader understands aipg/1")
    missing = [k for k in ENVELOPE_KEYS if k not in env]
    if missing:
        raise _Refuse(RULE_PACKAGE_METADATA, f"envelope is missing {missing}")

    # required_members: absent means nothing beyond the fixed layout (packages written before the field)
    required = env.get("required_members", [])
    if not isinstance(required, list) or not all(isinstance(x, str) for x in required):
        raise _Refuse(RULE_PACKAGE_METADATA, "required_members must be a list of member names")
    unknown_required = sorted(x for x in required if x not in KNOWN_MEMBERS)
    if unknown_required:
        raise _Refuse(RULE_UNKNOWN_REQUIRED_MEMBER,
                      f"the package requires member(s) this reader does not understand: {unknown_required}")
    absent_required = sorted(x for x in required if x not in names)
    if absent_required:
        raise _Refuse(RULE_PACKAGE_STRUCTURE, f"required member(s) missing: {absent_required}")

    btype = env["brain_type"]
    if btype not in PAYLOAD_MEMBER:
        raise _Refuse(RULE_UNSUPPORTED_TYPE, f"brain type {btype!r} cannot be imported")
    if btype == "ml_model":
        raise _Refuse(RULE_UNSUPPORTED_TYPE,
                      "ML models cannot be imported yet: the registry accepts ML artefacts only under ml/models/")
    if env["payload_kind"] != PAYLOAD_KIND[btype] or env["payload_member"] != PAYLOAD_MEMBER[btype]:
        raise _Refuse(RULE_PACKAGE_METADATA, "payload_kind or payload_member does not match the brain type")
    if env["payload_member"] != streamed["payload_name"]:
        raise _Refuse(RULE_PACKAGE_STRUCTURE, "the payload member does not match the envelope")
    if env["optimizer_state"] not in ("absent", "included") or env["export_mode"] not in ("loadable", "resumable"):
        raise _Refuse(RULE_PACKAGE_METADATA, "optimizer_state or export_mode has an unknown value")
    if not isinstance(env["brain_uid"], str) or not UUID4_RE.match(env["brain_uid"]):
        raise _Refuse(RULE_PACKAGE_METADATA, "brain_uid must be a UUIDv4")
    if not isinstance(env["brain_id"], str) or not BRAIN_ID_RE.match(env["brain_id"]):
        raise _Refuse(RULE_PACKAGE_METADATA, "brain_id must be 1-60 letters, digits, '_' or '-'")
    if isinstance(env["created_at"], bool) or not isinstance(env["created_at"], (int, float)):
        raise _Refuse(RULE_PACKAGE_METADATA, "created_at must be a number")
    for k in ("identity_sha256", "contract_sha256", "sums_sha256"):
        if not isinstance(env[k], str) or not SHA256_RE.match(env[k]):
            raise _Refuse(RULE_PACKAGE_METADATA, f"{k} must be 64 lowercase hex characters")

    # the member list
    if digests[SUMS] != env["sums_sha256"]:
        raise _Refuse(RULE_PACKAGE_INTEGRITY, "SHA256SUMS does not match the envelope's sums_sha256")
    listed = _parse_sums(small[SUMS])
    if set(listed) != names - {ENVELOPE, SUMS}:
        raise _Refuse(RULE_PACKAGE_INTEGRITY, "SHA256SUMS does not list exactly the package's members")
    for name, digest in listed.items():
        if digests[name] != digest:
            raise _Refuse(RULE_PACKAGE_INTEGRITY, f"member {name!r} differs from its SHA256SUMS entry")

    # the manifest: its own seal, then agreement with the envelope and the sidecars
    manifest = _json_obj(small[MANIFEST], MANIFEST)
    if manifest.get("format") != MANIFEST_FORMAT_V2:
        raise _Refuse(RULE_PACKAGE_METADATA, f"manifest format {manifest.get('format')!r} is not {MANIFEST_FORMAT_V2!r}")
    if _seal_hash({k: v for k, v in manifest.items() if k != "content_sha256"}) != manifest.get("content_sha256"):
        raise _Refuse(RULE_PACKAGE_INTEGRITY, "manifest content hash differs (edited or truncated)")
    for key in ("brain_uid", "brain_id", "brain_type", "identity_sha256", "contract_sha256"):
        if manifest.get(key) != env[key]:
            raise _Refuse(RULE_PACKAGE_INTEGRITY, f"envelope {key} disagrees with the manifest")
    for name, key in SIDECARS.items():
        try:
            side = json.loads(small[name].decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise _Refuse(RULE_PACKAGE_INTEGRITY, f"{name} is not valid JSON")
        if side != manifest.get(key):
            raise _Refuse(RULE_PACKAGE_INTEGRITY, f"{name} differs from the manifest's {key} block")

    artefact = manifest.get("artefact")
    if not isinstance(artefact, dict) or not isinstance(artefact.get("file_sha256"), str):
        raise _Refuse(RULE_PACKAGE_METADATA, "manifest artefact block is malformed")
    file_sha = digests[env["payload_member"]]
    if file_sha != artefact["file_sha256"]:
        raise _Refuse(RULE_PACKAGE_INTEGRITY, "payload bytes do not match the manifest's artefact hash")
    return {"env": env, "manifest": manifest, "file_sha": file_sha, "btype": btype,
            "optional": sorted(names - KNOWN_MEMBERS)}


def _verify_payload(parts: dict, staged: Path) -> dict:
    """Native verification of the staged payload (the loaders read a path)."""
    btype, env, manifest, file_sha = parts["btype"], parts["env"], parts["manifest"], parts["file_sha"]
    status, msg = _VERIFIERS[btype](staged, file_sha)
    if status != STATUS_OK:
        raise _Refuse(RULE_PACKAGE_INTEGRITY, msg)
    try:
        body = json.loads(staged.read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise _Refuse(RULE_PACKAGE_INTEGRITY, f"the payload is not valid JSON: {exc}")
    try:
        contract = _EXTRACTORS[btype](body)["contract"]
    except _NoContract as exc:
        raise _Refuse(RULE_PACKAGE_INTEGRITY, str(exc))
    contract_sha = _seal_hash(contract)
    if contract_sha != env["contract_sha256"]:
        raise _Refuse(RULE_PACKAGE_INTEGRITY, "the payload's contract differs from the envelope's contract_sha256")
    identity = _seal_hash({"brain_type": btype, "artefact_sha256": file_sha, "contract_sha256": contract_sha})
    if identity != env["identity_sha256"]:
        raise _Refuse(RULE_PACKAGE_INTEGRITY, "the identity re-derived from the payload differs from the envelope")
    if _has_optimizer(body) != (env["optimizer_state"] == "included"):
        raise _Refuse(RULE_PACKAGE_INTEGRITY, "the payload's optimiser state differs from the envelope")
    if manifest.get("contract_sha256") != contract_sha:
        raise _Refuse(RULE_PACKAGE_INTEGRITY, "the payload's contract differs from the manifest")
    from ..rl.checkpoint import CheckpointError, load_checkpoint
    try:
        load_checkpoint(staged, env=RegisteredContract(contract))
    except CheckpointError as exc:
        raise _Refuse(RULE_NATIVE_LOAD, str(exc))
    return {"contract": contract, "contract_sha256": contract_sha, "identity_sha256": identity}


# ------------------------------------------------------------------ import: writing
def import_brain(brains_root, package_path) -> dict:
    root = Path(brains_root)
    pkg = Path(package_path)
    if not pkg.is_file():
        return _refused(RULE_BAD_INPUT, f"package not found: {pkg}")
    if pkg.stat().st_size > MAX_PACKAGE_BYTES:
        return _refused(RULE_PACKAGE_STRUCTURE, "the package file exceeds the permitted size")
    package_sha = _file_sha256(pkg)
    root.mkdir(parents=True, exist_ok=True)
    stage = root / "staging" / f"import-{uuid.uuid4().hex}"
    stage.mkdir(parents=True)
    try:
        streamed = _stream_package(pkg, stage)
        parts = _validate_package(streamed)
        staged = streamed["payload_path"]
        verified = _verify_payload(parts, staged)
        with RegistryLock(root, operation="import"):
            return _register_import(root, staged, parts, verified, package_sha)
    except _Refuse as exc:
        return _refused(exc.rule, exc.message)
    except RegistryLockError as exc:
        return _refused(RULE_LOCK, exc.message, lock_code=exc.code, lock_holder=exc.details)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        try:
            (root / "staging").rmdir()                  # only removes it when empty
        except OSError:
            pass


def _register_import(root: Path, staged: Path, parts: dict, verified: dict, package_sha: str) -> dict:
    env, manifest = parts["env"], parts["manifest"]
    uid, identity, file_sha = env["brain_uid"], verified["identity_sha256"], parts["file_sha"]
    records = BrainRegistry(root).scan()

    existing = next((r for r in records if r.get("brain_uid") == uid), None)
    if existing is not None:
        same = False
        if existing.get("status") == STATUS_OK:
            prior = json.loads((root / "manifests" / f"{uid}.json").read_text(encoding="utf-8"))
            same = (prior.get("identity_sha256") == identity and prior["artefact"]["file_sha256"] == file_sha
                    and prior.get("lineage") == manifest.get("lineage")
                    and prior.get("contract_sha256") == verified["contract_sha256"])
        if same:
            return {"status": "unchanged", "brain_uid": uid, "brain_id": env["brain_id"],
                    "identity_sha256": identity, "written": [],
                    "message": "already registered with identical content; nothing was written"}
        return _refused(RULE_UID_CONFLICT,
                        "this uid is registered with different content; a uid names one weight state",
                        existing_brain_uid=uid)

    dup = next((r for r in records if r.get("identity_sha256") == identity), None)
    if dup is not None:
        return _refused(RULE_DUPLICATE_IDENTITY,
                        "this identity is already registered under another uid",
                        existing_brain_uid=dup.get("brain_uid"), identity_sha256=identity)
    if any(r.get("brain_id") == env["brain_id"] for r in records):
        return _refused(RULE_BRAIN_ID_TAKEN, f"brain_id {env['brain_id']!r} is already in use")

    rel = f"brains/imported/{uid}/ckpt.json"
    dest = root.parent / rel
    dest_dir = dest.parent
    created_dir = not dest_dir.exists()
    created_file = False
    if dest.exists():
        if _file_sha256(dest) != file_sha:
            return _refused(RULE_ARTEFACT_CONFLICT, f"{rel} already exists with different bytes; nothing was changed")
    else:
        dest_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.link(staged, dest)
        except FileExistsError:
            return _refused(RULE_ARTEFACT_CONFLICT, f"{rel} appeared during the import; nothing was changed")
        created_file = True

    def undo() -> None:
        if created_file and dest.exists():
            dest.unlink()
        if created_dir and dest_dir.exists() and not any(dest_dir.iterdir()):
            shutil.rmtree(dest_dir, ignore_errors=True)

    try:
        new = {k: v for k, v in manifest.items() if k != "content_sha256"}
        new["artefact"] = {"path": rel, "file_sha256": file_sha, "bytes": staged.stat().st_size,
                           "native_format": (manifest.get("artefact") or {}).get("native_format")}
        new["imported_from"] = {"package_format": AIPG_FORMAT, "package_sha256": package_sha,
                                "original_artefact_path": manifest["artefact"]["path"],
                                "original_manifest_sha256": manifest["content_sha256"],
                                "imported_by": IMPORTER}
        new["content_sha256"] = _seal_hash(new)
        written = _publish(root, uid, new)
        if written is None:
            undo()
            return _refused(RULE_UID_CONFLICT, "a manifest for this uid appeared during the import")
        index = BrainRegistry(root).write_index()
    except Exception as exc:
        undo()
        return _refused(RULE_IMPORT_FAILED, f"import failed while writing; nothing was kept: {exc}")

    return {"status": "imported", "brain_uid": uid, "brain_id": env["brain_id"],
            "brain_type": env["brain_type"], "identity_sha256": identity,
            "lineage": manifest.get("lineage"), "imported_from": new["imported_from"],
            "artefact_path": rel, "index_brain_count": len(index["brains"]),
            "ignored_optional_members": parts["optional"],
            "written": written + [str(dest)]}
