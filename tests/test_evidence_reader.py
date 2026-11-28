"""M-B4: pure tests for the read-only evidence reader (rl/evidence_reader.py) and its studio wiring.

Fixture evidence lives in tmp_path. No env, no MuJoCo model, no server start. Run under the Phase B guard:
    python -m pytest -p tests.phase_b_guard tests/test_evidence_reader.py
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

from playground.rl import continuation_policy as cp
from playground.rl import evidence_reader as er
from playground.rl import pb_evidence as ev
from playground.rl.capability_gates import capability_evidence

ROOT = Path(__file__).resolve().parent.parent
BRAIN = "123e4567-e89b-42d3-a456-426614174000"
SHA_ACTOR, SHA_CKPT = "1" * 64, "2" * 64
LADDER = SimpleNamespace(stages=(SimpleNamespace(id="pb1_la"), SimpleNamespace(id="pb1_ra")))
FP = "f" * 64
PROTO = {"gate_id": "G-PB1-LA", "episodes": 12}


def _inputs(tmp_path, gate_logs=(), mg=None, **over):
    bands = tmp_path / "bands_pb1.json"
    bands.write_text('{"M1": 0.05}')
    dev = {"format": ev.COMMITMENT_FORMAT, "set_id": "dev-a", "family": "dev", "count": 1,
           "distribution_spec_sha256": "a" * 64, "generator_sha256": "b" * 64, "descriptor_file_sha256": "c" * 64,
           "created_at": "t", "approval_ref": "synthetic", "fingerprints": ["d" * 64]}
    conf = {"format": ev.COMMITMENT_FORMAT, "set_id": "conf-a", "family": "confirm", "count": 3,
            "distribution_spec_sha256": "a" * 64, "generator_sha256": "b" * 64, "descriptor_file_sha256": "e" * 64,
            "salt_sha256": "9" * 64, "created_at": "t", "approval_ref": "synthetic"}
    cfiles = []
    for name, c in (("dev.json", dev), ("conf.json", conf)):
        (tmp_path / name).write_text(json.dumps(c))
        cfiles.append(tmp_path / name)
    kw = {"gate_logs": list(gate_logs), "commitment_files": cfiles, "bands_files": [bands],
          "known_evaluators": frozenset({("pb_eval", "1")}),
          "mg_records": (lambda uid: mg or []),
          "brain_lookup": (lambda uid: {"status": "ok", "brain_uid": uid} if uid == BRAIN else None),
          "checkpoint_identity": (lambda uid: {"checkpoint_content_sha256": SHA_CKPT, "actor_sha256": SHA_ACTOR}),
          "ladder_resolver": (lambda lid: LADDER if lid == "m7_pb" else (_ for _ in ()).throw(ValueError(lid))),
          "ladder_fingerprint": (lambda stages: FP)}
    kw.update(over)
    return er.Inputs(**kw), ev.sha256_bytes(bands.read_bytes())


def _rec(bands_sha, **over):
    r = {"format": ev.GATE_RESULT_FORMAT, "gate_id": "G-PB1-LA", "status": "dev_passed", "kind": "stage",
         "brain_uid": BRAIN, "ladder_id": "m7_pb", "curriculum_fingerprint": FP, "stage_id": "pb1_la",
         "protocol": PROTO, "protocol_sha256": ev.sha256_bytes(ev.canonical_json(PROTO)), "dev_set_id": "dev-a",
         "dev_set_sha256": "c" * 64, "bands_sha256": bands_sha, "actor_sha256": SHA_ACTOR,
         "checkpoint_content_sha256": SHA_CKPT, "evaluator": "pb_eval", "evaluator_version": "1",
         "action_repeat": 10, "timestep": 0.002, "dt": 0.02, "per_episode": [{"passed": True}], "worst_case": {},
         "regression": {"passed": True}, "created_at": "2026-11-27T10:00:00Z"}
    r.update(over)
    return r


def _log(tmp_path, *recs, raw_tail=""):
    p = tmp_path / "gate_log.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs) + raw_tail, encoding="utf-8")
    return p


def _status(inp, gate="G-PB1-LA"):
    out = er.read_evidence(inp, [gate], [BRAIN])
    return out["statuses"][0], out["problems"]


def test_absent_when_there_is_no_evidence(tmp_path):
    inp, _ = _inputs(tmp_path)
    st, _ = _status(inp)
    assert st["status"] == "absent" and st["ui_text"] == "no evidence"


def test_valid_dev_only_is_awaiting_confirmation(tmp_path):
    inp, bsha = _inputs(tmp_path)
    inp.gate_logs = [_log(tmp_path, _rec(bsha))]
    st, _ = _status(inp)
    assert st["status"] == "dev_passed" and st["ui_text"] == "awaiting confirmation"


def test_malformed_record_is_invalid(tmp_path):
    inp, bsha = _inputs(tmp_path)
    bad = _rec(bsha); del bad["dt"]
    inp.gate_logs = [_log(tmp_path, bad)]
    st, _ = _status(inp)
    assert st["status"] == "invalid" and any("schema" in r for r in st["reasons"])


def test_version_mismatch(tmp_path):
    inp, bsha = _inputs(tmp_path)
    inp.gate_logs = [_log(tmp_path, _rec(bsha, curriculum_fingerprint="0" * 64))]
    assert _status(inp)[0]["status"] == "mismatched_version"
    inp.gate_logs = [_log(tmp_path, _rec(bsha, ladder_id="m7_s1_unknown"))]
    assert _status(inp)[0]["status"] == "mismatched_version"
    inp.gate_logs = [_log(tmp_path, _rec(bsha, stage_id="pb9"))]
    assert _status(inp)[0]["status"] == "mismatched_version"


def test_tampered_records_fail_closed(tmp_path):
    inp, bsha = _inputs(tmp_path)
    cases = [_rec(bsha, protocol={**PROTO, "episodes": 1}),            # protocol edited after sealing
             _rec("7" * 64),                                             # bands not sealed
             _rec(bsha, actor_sha256="8" * 64),                          # different actor
             _rec(bsha, dev_set_sha256="6" * 64),                        # DEV set not committed
             _rec(bsha, evaluator_version="2"),                          # unknown evaluator
             _rec(bsha, brain_uid="223e4567-e89b-42d3-a456-426614174000")]
    for c in cases[:-1]:
        inp.gate_logs = [_log(tmp_path, c)]
        assert _status(inp)[0]["status"] == "invalid", c
    inp.gate_logs = [_log(tmp_path, cases[-1])]
    out = er.read_evidence(inp, ["G-PB1-LA"], [cases[-1]["brain_uid"]])
    assert out["statuses"][0]["status"] == "invalid"                    # unregistered brain


def test_truncated_jsonl_line_is_reported_not_guessed(tmp_path):
    inp, bsha = _inputs(tmp_path)
    inp.gate_logs = [_log(tmp_path, _rec(bsha), raw_tail='{"format": "capability_gate_result/2", "gate')]
    st, problems = _status(inp)
    assert st["status"] == "dev_passed"
    assert any("truncated" in p for p in problems)


def _mg(ok=True, verdict="confirmed", ckpt=SHA_CKPT, ledger="5" * 64, created="2026-11-27T11:00:00Z"):
    return {"status": "valid" if ok else "invalid", "path": "evaluations/x.json",
            "verdict": {"kind": er.PB_CONFIRMATION_KIND, "gate_id": "G-PB1-LA", "set_id": "conf-a",
                        "ledger_entry_sha256": ledger, "checkpoint_content_sha256": ckpt, "verdict": verdict,
                        "created_at": created}}


def test_confirmed_needs_matching_dev_pass_and_committed_set(tmp_path):
    inp, bsha = _inputs(tmp_path, mg=[_mg()])
    inp.gate_logs = [_log(tmp_path, _rec(bsha))]
    assert _status(inp)[0]["status"] == "confirmed"
    inp, bsha = _inputs(tmp_path, mg=[_mg()])                           # no dev_passed for that checkpoint
    assert _status(inp)[0]["status"] == "invalid"
    inp, bsha = _inputs(tmp_path, mg=[_mg(ledger="short")])
    inp.gate_logs = [_log(tmp_path, _rec(bsha))]
    assert _status(inp)[0]["status"] == "dev_passed"                     # bad confirmation ignored, dev stands
    inp, bsha = _inputs(tmp_path, mg=[_mg(verdict="confirm_failed")])
    inp.gate_logs = [_log(tmp_path, _rec(bsha))]
    assert _status(inp)[0]["status"] == "confirm_failed"


def test_regression_after_confirmation(tmp_path):
    inp, bsha = _inputs(tmp_path, mg=[_mg()])
    reg = _rec(bsha, kind="regression", status="dev_failed", per_episode=[{"passed": False}],
               created_at="2026-11-27T12:00:00Z")
    inp.gate_logs = [_log(tmp_path, _rec(bsha), reg)]
    assert _status(inp)[0]["status"] == "regressed"


def test_unfixtured_capability_evidence_is_empty():
    assert capability_evidence() == set()


def test_decide_identical_with_and_without_evidence(tmp_path):
    def decisions():
        return [repr(cp.decide(r, o, ladder_id=lid)) for r, o, lid in
                [("cli", "fresh", "walking"), ("cli", "fresh", "m7_s1"), ("live", "fresh", "walking"),
                 ("cli", "fresh", "m7_pb"), ("lifecycle", "resume", None)]]
    before = decisions()
    inp, bsha = _inputs(tmp_path, mg=[_mg()])
    inp.gate_logs = [_log(tmp_path, _rec(bsha))]
    assert _status(inp)[0]["status"] == "confirmed"
    assert decisions() == before


def test_pb0_readiness_is_separate_and_not_ready_today():
    r = er.pb0_readiness()
    assert r["kind"] == "pb0_readiness" and not r["ready"]
    assert {i["status"] for i in r["items"]} == {"not_ready"} and len(r["items"]) == 8
    assert er.pb0_readiness({"RC-PB0-1": {"met": True, "refs": []}})["items"][0]["status"] == "not_ready"


# ------------------------------------------------------------------ hard limits (static)

_WRITE_ATTRS = {"write_text", "write_bytes", "mkdir", "unlink", "rename", "replace", "touch", "rmdir", "remove",
                "makedirs", "rmtree", "record_evaluation", "write_index", "dump"}


def test_reader_has_no_write_calls_and_never_touches_the_store():
    src = (ROOT / "playground/rl/evidence_reader.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            assert name not in _WRITE_ATTRS and not name.startswith("register"), name
            if name == "open":
                modes = [a.value for a in node.args[1:2] if isinstance(a, ast.Constant)] + \
                        [k.value.value for k in node.keywords if k.arg == "mode" and isinstance(k.value, ast.Constant)]
                assert all(set(m) <= {"r", "b", "t"} for m in modes), modes
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
            assert not any("confirmation" in m or "lock" in m for m in mods), mods
    assert "RegistryLock" not in src and "load_store" not in src


def test_continuation_policy_does_not_import_the_reader():
    src = (ROOT / "playground/rl/continuation_policy.py").read_text(encoding="utf-8")
    assert "evidence_reader" not in src


# ------------------------------------------------------------------ studio wiring (direct call, no server)

def test_studio_phase_b_block_reports_absent_and_creates_nothing(cfg, tmp_path):
    from playground.dashboard.studio_api import phase_b_curriculum
    before = sorted(p.as_posix() for p in tmp_path.rglob("*"))
    out = phase_b_curriculum(cfg)
    assert sorted(p.as_posix() for p in tmp_path.rglob("*")) == before
    assert out["gates"] and all(g["status"] == "absent" and g["ui_text"] == "no evidence" for g in out["gates"])
    assert [g["gate_id"] for g in out["gates"] if g["terminal"]] == ["G-PB8-SUST"]
    assert not out["pb0_readiness"]["ready"]
    assert "pending pass" not in json.dumps(out)


# ------------------------------------------------------------------ M-B7.6a (G1-G3)

def test_reader_validates_the_real_sealed_artefacts():
    sealed = ROOT / "pb_sealed"
    inp = er.Inputs(commitment_files=sorted((sealed / "commitments").glob("*.json")),
                    bands_files=sorted((sealed / "bands").glob("*.json")))
    out = er.read_evidence(inp, ["G-PB1-LA"], [BRAIN])
    assert out["problems"] == [] and out["statuses"][0]["status"] == "absent"


def test_run_subject_record_is_credited_to_the_registered_checkpoint(tmp_path):
    reg_uid = "223e4567-e89b-42d3-a456-426614174000"
    inp, bsha = _inputs(tmp_path, brain_lookup=lambda uid: {"status": "ok", "brain_uid": uid} if uid == reg_uid
                        else None, checkpoint_identity=None,
                        checkpoint_of=lambda uid: ({"checkpoint_content_sha256": SHA_CKPT, "actor_sha256": SHA_ACTOR}
                                                   if uid == reg_uid else None))
    inp.gate_logs = [_log(tmp_path, _rec(bsha, brain_uid="run:pb_pb1_left_arm_1"))]
    st = er.read_evidence(inp, ["G-PB1-LA"], [reg_uid])["statuses"][0]
    assert st["status"] == "dev_passed"
    other = er.read_evidence(inp, ["G-PB1-LA"], [BRAIN])["statuses"][0]                  # a different brain
    assert other["status"] == "absent"


def test_checkpoint_identity_of_brain_reads_metadata_only(tmp_path):
    brains = tmp_path / "brains"
    brains.mkdir()
    ck = tmp_path / "rl" / "run" / "gate.json"
    ck.parent.mkdir(parents=True)
    ck.write_text(json.dumps({"content_sha256": SHA_CKPT, "meta": {"actor_sha256": SHA_ACTOR}}))

    class _Reg:
        root = brains

        def get(self, uid):
            return {"status": "ok", "brain_type": "rl_checkpoint", "artefact_path": "rl/run/gate.json"}
    ident = er.checkpoint_identity_of_brain(_Reg(), "u")
    assert ident == {"checkpoint_content_sha256": SHA_CKPT, "actor_sha256": SHA_ACTOR}
    ck.write_text(json.dumps({"content_sha256": SHA_CKPT, "meta": {}}))
    assert er.checkpoint_identity_of_brain(_Reg(), "u") is None                           # fails closed
