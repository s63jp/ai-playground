"""Phase B read-only evidence reader (rev 3 spec section 8). M-B4.

Reads recorded gate evidence and reports, per brain and per gate, one status from
``absent, invalid, mismatched_version, dev_failed, dev_passed, confirm_pending, confirm_failed, confirmed, regressed``
with reasons and source references. PB0 readiness is reported separately (``ready`` / ``not_ready`` per RC item) and
never as a capability status.

Hard limits (spec 8.4), each asserted by tests:
  * no write path: this module opens files for reading only, never takes the registry lock, and never reaches
    ``record_evaluation`` / ``register_*``;
  * it never opens the confirmation store or ledger (it does not import ``confirmation``);
  * it is NOT consulted by ``decide()`` (``continuation_policy`` does not import it);
  * ``capability_gates.capability_evidence()`` stays the empty set; launch flags are never read from evidence;
  * the dashboard shows ``absent``, never "pending pass".

Every check fails closed for the record concerned: an unverifiable record is ``invalid`` (or ``mismatched_version``
for curriculum identity), never silently accepted.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .pb_evidence import (
    GATE_RESULT_FORMAT,
    canonical_json,
    sha256_bytes,
    validate_commitment,
    validate_gate_result,
)

READER_STATUSES = ("absent", "invalid", "mismatched_version", "dev_failed", "dev_passed", "confirm_pending",
                   "confirm_failed", "confirmed", "regressed")
UI_TEXT = {
    "absent": "no evidence",
    "invalid": "evidence invalid",
    "mismatched_version": "evidence from another curriculum version",
    "dev_failed": "development check failed",
    "dev_passed": "awaiting confirmation",          # D10: a development pass is not a confirmation
    "confirm_pending": "confirmation pending",
    "confirm_failed": "confirmation failed",
    "confirmed": "confirmed",
    "regressed": "regressed since confirmation",
}
PB_CONFIRMATION_KIND = "pb_confirmation"            # M-G record verdict.kind written only by the confirmation runner
RC_ITEMS = ("RC-PB0-1", "RC-PB0-2", "RC-PB0-3", "RC-PB0-4", "RC-PB0-5", "RC-PB0-6", "RC-PB0-7", "RC-PB0-8")


@dataclass
class Inputs:
    """Everything the reader may look at, all read-only and passed explicitly."""
    gate_logs: Iterable[Path] = ()                   # <run>/gate_log.jsonl files
    commitment_files: Iterable[Path] = ()            # repository commitment JSON files (CAL/DEV/CONFIRM)
    bands_files: Iterable[Path] = ()                 # sealed bands files
    known_evaluators: frozenset = frozenset()        # {(evaluator, evaluator_version)}
    mg_records: Callable[[str], list] | None = None  # brain_uid -> list_evaluations(...) style records
    brain_lookup: Callable[[str], dict | None] | None = None        # brain_uid -> registry record (status 'ok')
    checkpoint_identity: Callable[[str], dict | None] | None = None  # brain_uid -> {checkpoint_content_sha256, actor_sha256}
    ladder_resolver: Callable[[str], object] | None = None          # continuation_policy.resolve_ladder
    ladder_fingerprint: Callable[[object], str] | None = None       # continuation_policy.ladder_fingerprint
    checkpoint_of: Callable[[str], dict | None] | None = None       # brain_uid -> {checkpoint_content_sha256,
                                                                    #  actor_sha256} of its registered artefact


@dataclass
class GateStatus:
    brain_uid: str
    gate_id: str
    status: str = "absent"
    reasons: list = field(default_factory=list)
    sources: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"brain_uid": self.brain_uid, "gate_id": self.gate_id, "status": self.status,
                "ui_text": UI_TEXT[self.status], "reasons": list(self.reasons), "sources": list(self.sources)}


# ------------------------------------------------------------------------------------------ reading


def _read_json(path: Path):
    with open(path, encoding="utf-8") as fh:          # read-only
        return json.load(fh)


def read_jsonl(path: Path) -> tuple[list[dict], list[str]]:
    """Records of a JSONL file; a truncated or malformed line is reported, never guessed."""
    recs, problems = [], []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                problems.append(f"{path.name}:{n}: malformed or truncated line")
                continue
            if isinstance(obj, dict):
                obj["_source"] = f"{path.as_posix()}:{n}"
                recs.append(obj)
            else:
                problems.append(f"{path.name}:{n}: not an object")
    return recs, problems


def _load_commitments(files) -> tuple[dict, list[str]]:
    by_family: dict = {"cal": {}, "dev": {}, "confirm": {}}
    problems = []
    for p in files:
        try:
            c = _read_json(Path(p))
        except (OSError, ValueError) as e:
            problems.append(f"{Path(p).name}: unreadable commitment ({e})")
            continue
        errs = validate_commitment(c)
        if errs:
            problems.append(f"{Path(p).name}: invalid commitment {errs}")
            continue
        by_family[c["family"]][c["set_id"]] = c
    return by_family, problems


def _bands_shas(files) -> set:
    out = set()
    for p in files:
        with open(p, "rb") as fh:
            out.add(sha256_bytes(fh.read()))
    return out


# ------------------------------------------------------------------------------------- validation


def _check_dev_record(r: dict, inp: Inputs, commits: dict, bands: set,
                      subject: str | None = None) -> tuple[str | None, list[str]]:
    """Return (status_or_None, reasons). None status = the record is usable as dev evidence. ``subject`` is the
    registered brain the record is being read for (defaults to the record's own brain_uid)."""
    subject = subject or r.get("brain_uid")
    errs = validate_gate_result(r)
    if errs:
        return "invalid", [f"schema: {e}" for e in errs]
    # 2. brain registered, manifest verifies, subject matches
    rec = inp.brain_lookup(subject) if inp.brain_lookup else None
    if not rec or rec.get("status") != "ok":
        return "invalid", ["brain not registered or manifest does not verify"]
    if rec.get("brain_uid") not in (None, subject):
        return "invalid", ["subject does not match the manifest"]
    # 3. curriculum identity
    try:
        if inp.ladder_resolver is None or inp.ladder_fingerprint is None:
            raise ValueError("no ladder resolver")
        spec = inp.ladder_resolver(r["ladder_id"])
        if inp.ladder_fingerprint(spec.stages) != r["curriculum_fingerprint"]:
            return "mismatched_version", ["curriculum fingerprint differs from today's ladder"]
        if r["stage_id"] not in [s.id for s in spec.stages]:
            return "mismatched_version", ["stage is not on the ladder"]
    except ValueError as e:
        return "mismatched_version", [f"ladder does not resolve: {e}"]
    # 4. protocol SHA recomputes; bands SHA sealed; evaluator known
    proto = r.get("protocol")
    if not isinstance(proto, dict) or sha256_bytes(canonical_json(proto)) != r["protocol_sha256"]:
        return "invalid", ["protocol SHA does not recompute"]
    if r["bands_sha256"] not in bands:
        return "invalid", ["bands SHA matches no sealed bands file"]
    if (r["evaluator"], r["evaluator_version"]) not in inp.known_evaluators:
        return "invalid", ["unknown evaluator version"]
    # 5. actor and checkpoint identity
    ident = None
    if inp.checkpoint_of:
        ident = inp.checkpoint_of(subject)
    if ident is None and inp.checkpoint_identity:
        ident = inp.checkpoint_identity(subject)
    if not ident or ident.get("checkpoint_content_sha256") != r["checkpoint_content_sha256"] \
            or ident.get("actor_sha256") != r["actor_sha256"]:
        return "invalid", ["actor or checkpoint content SHA does not match the brain"]
    # 6. committed DEV set
    dev = commits["dev"].get(r["dev_set_id"])
    if not dev or dev["descriptor_file_sha256"] != r["dev_set_sha256"]:
        return "invalid", ["DEV set is not committed"]
    return None, []


def _confirmation_records(inp: Inputs, brain_uid: str) -> list[dict]:
    if inp.mg_records is None:
        return []
    out = []
    for m in inp.mg_records(brain_uid):
        v = m.get("verdict") if isinstance(m, dict) else None
        if isinstance(v, dict) and v.get("kind") == PB_CONFIRMATION_KIND:
            out.append(m)
    return out


def read_evidence(inp: Inputs, gate_ids: Iterable[str], brain_uids: Iterable[str]) -> dict:
    """Status per brain and gate. Pure read; never writes, never consults the confirmation store."""
    commits, problems = _load_commitments(inp.commitment_files)
    bands = _bands_shas(inp.bands_files)
    records = []
    for p in inp.gate_logs:
        recs, probs = read_jsonl(Path(p))
        records += [r for r in recs if r.get("format") == GATE_RESULT_FORMAT]
        problems += probs
    gate_ids, brain_uids = list(gate_ids), list(brain_uids)
    out = {}
    for b in brain_uids:
        confirms = _confirmation_records(inp, b)
        for g in gate_ids:
            st = GateStatus(b, g)
            ck = (inp.checkpoint_of(b) or {}) if inp.checkpoint_of else {}
            mine = sorted((r for r in records if r.get("gate_id") == g and (
                r.get("brain_uid") == b or (ck.get("checkpoint_content_sha256")
                                            and r.get("checkpoint_content_sha256") == ck["checkpoint_content_sha256"]))),
                          key=lambda r: str(r.get("created_at")))
            valid_dev, bad = [], []
            for r in mine:
                status, reasons = _check_dev_record(r, inp, commits, bands, subject=b)
                if status is None:
                    valid_dev.append(r)
                else:
                    bad.append((status, reasons, r.get("_source")))
            # confirmation records (M-G, written only by the runner)
            valid_conf, conf_bad = [], []
            for m in confirms:
                v = m["verdict"]
                if v.get("gate_id") != g:
                    continue
                reasons = []
                if m.get("status") != "valid":
                    reasons.append("M-G record does not verify")
                c = commits["confirm"].get(v.get("set_id"))
                if not c:
                    reasons.append("CONFIRM set is not committed")
                if not isinstance(v.get("ledger_entry_sha256"), str) or len(v.get("ledger_entry_sha256", "")) != 64:
                    reasons.append("no ledger-entry SHA")
                if not any(r["status"] == "dev_passed" and r["checkpoint_content_sha256"] == v.get(
                        "checkpoint_content_sha256") for r in valid_dev):
                    reasons.append("no matching earlier dev_passed for this checkpoint and gate")
                if v.get("verdict") not in ("confirmed", "confirm_failed"):
                    reasons.append("bad confirmation verdict")
                (conf_bad if reasons else valid_conf).append((m, reasons))
            st.sources = [r.get("_source") for r in mine] + [m.get("path") for m in confirms
                                                              if (m.get("verdict") or {}).get("gate_id") == g]
            if valid_conf:
                last = valid_conf[-1][0]["verdict"]
                st.status = "confirmed" if last["verdict"] == "confirmed" else "confirm_failed"
                if st.status == "confirmed" and any(r["kind"] == "regression" and r["status"] == "dev_failed"
                                                    and str(r["created_at"]) > str(last.get("created_at", ""))
                                                    for r in valid_dev):
                    st.status = "regressed"
            elif valid_dev:
                st.status = valid_dev[-1]["status"]
            elif bad:
                kinds = {s for s, _, _ in bad}
                st.status = "mismatched_version" if kinds == {"mismatched_version"} else "invalid"
            elif conf_bad:
                st.status = "invalid"
            st.reasons = [f"{src}: {'; '.join(rs)}" for _, rs, src in bad] + \
                         [f"{m.get('path')}: {'; '.join(rs)}" for m, rs in conf_bad]
            out[(b, g)] = st.as_dict()
    return {"statuses": list(out.values()), "problems": problems}


def pb0_readiness(evidence: dict | None = None) -> dict:
    """PB0 readiness per RC item. ``evidence`` maps RC id -> {"met": bool, "refs": [...]}; anything absent is
    ``not_ready``. This is readiness of the measurement system, never a learned-capability status."""
    ev = evidence or {}
    items = []
    for rc in RC_ITEMS:
        e = ev.get(rc) or {}
        ok = e.get("met") is True and bool(e.get("refs"))
        items.append({"id": rc, "status": "ready" if ok else "not_ready",
                      "refs": list(e.get("refs") or []), "reason": None if ok else "no recorded evidence"})
    return {"kind": "pb0_readiness", "items": items, "ready": all(i["status"] == "ready" for i in items)}


def default_inputs(brains_root: Path, **kw) -> Inputs:
    """Inputs wired to the real read-only helpers. Imports happen here (not at module import)."""
    from ..brains.evaluations import list_evaluations
    from ..brains.registry import BrainRegistry
    from . import continuation_policy as cp
    reg = BrainRegistry(Path(brains_root))
    return Inputs(mg_records=lambda uid: list_evaluations(brains_root, brain_uid=uid),
                  brain_lookup=reg.get, ladder_resolver=cp.resolve_ladder,
                  ladder_fingerprint=cp.ladder_fingerprint,
                  checkpoint_of=lambda uid: checkpoint_identity_of_brain(reg, uid), **kw)


def checkpoint_identity_of_brain(registry, brain_uid: str) -> dict | None:
    """{checkpoint_content_sha256, actor_sha256} of a registered rl_checkpoint brain, read from the artefact's JSON
    (its content seal and the gate-time ``meta.actor_sha256``). Reads only; never loads weights into a model."""
    rec = registry.get(brain_uid)
    if not rec or rec.get("status") != "ok" or rec.get("brain_type") != "rl_checkpoint" or not rec.get("artefact_path"):
        return None
    path = Path(registry.root).parent / rec["artefact_path"]
    try:
        body = _read_json(path)
    except (OSError, ValueError):
        return None
    actor = (body.get("meta") or {}).get("actor_sha256")
    if not isinstance(actor, str):
        return None
    return {"checkpoint_content_sha256": body.get("content_sha256"), "actor_sha256": actor}
