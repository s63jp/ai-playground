"""M-B3: pure synthetic tests for pb_evidence, confirmation (skeleton) and pb_gates.

No env, no MuJoCo model, no real seed or condition set. Ledger writing goes only into tmp_path with synthetic
descriptors. Run under the Phase B guard:
    python -m pytest -p tests.phase_b_guard tests/test_pb_evidence.py
"""
from __future__ import annotations

import ast
import hashlib
import hmac
import json
from pathlib import Path

import pytest

from playground.rl import confirmation as cf
from playground.rl import pb_evidence as ev
from playground.rl import pb_gates as pg

ROOT = Path(__file__).resolve().parent.parent
SHA_A, SHA_B, SHA_C = ("a" * 64), ("b" * 64), ("c" * 64)


# ------------------------------------------------------------------ seeds: fixed vectors and the spec formula

def test_public_seed_fixed_vectors():
    assert ev.H("cal", "cal-v1", 0) == 3168657811885400849
    assert ev.H("dev", "dev-v1", 7) == 7762025089755329971
    assert ev.H("train", "run-1", 123) == 13356084624379793762
    msg = b"aipg-pb/v1\x00cal\x00cal-v1\x000"
    assert ev.H("cal", "cal-v1", 0) == int.from_bytes(hashlib.sha256(msg).digest()[:8], "big")


def test_keyed_seed_fixed_vectors():
    salt = bytes(range(32))
    assert ev.K(salt, "confirm-v1", 0) == 4962045628422642358
    assert ev.K(bytes(32), "confirm-v1", 5) == 6018790066082456679
    msg = b"aipg-pb/v1\x00confirm\x00confirm-v1\x000"
    assert ev.K(salt, "confirm-v1", 0) == int.from_bytes(hmac.new(salt, msg, hashlib.sha256).digest()[:8], "big")
    assert ev.K(salt, "confirm-v1", 0) != ev.K(bytes(32), "confirm-v1", 0)


def test_seed_guards():
    with pytest.raises(ValueError):
        ev.H("confirm", "x", 0)                 # CONFIRM never uses the public function
    with pytest.raises(ValueError):
        ev.K(b"short", "x", 0)
    with pytest.raises(ValueError):
        ev.H("dev", "a\x00b", 0)
    with pytest.raises(ValueError):
        ev.H("dev", "x", -1)


# ------------------------------------------------------------------ descriptors and fingerprints

def _desc(family="dev", set_id="dev-test", i=0, **over):
    d = {"format": ev.DESCRIPTOR_FORMAT, "family": family, "set_id": set_id, "index": i,
         "seed": ev.H(family, set_id, i) if family != "confirm" else ev.K(bytes(32), set_id, i),
         "reset_perturbation": {"qpos_offsets": [0.01 * i], "yaw": 0.0, "xy": [0.0, 0.0]},
         "command_plan": {"targets": [0.35, -0.35], "order": [0, 1], "timings": [50, 50]},
         "disturbance_schedule": [], "distribution_spec_sha256": SHA_A, "generator_sha256": SHA_B}
    d.update(over)
    return d


def test_descriptor_fingerprint_is_canonical():
    d = _desc()
    reordered = dict(reversed(list(d.items())))
    assert ev.fingerprint(d) == ev.fingerprint(reordered)
    assert ev.canonical_json(d) == json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
    assert ev.validate_descriptor(d) == []
    assert ev.public_seed_matches(d)
    assert ev.fingerprint(_desc(i=1)) != ev.fingerprint(d)
    assert ev.validate_descriptor({**d, "secret": 1})
    with pytest.raises(ValueError):
        ev.canonical_json({"x": float("nan")})


# ------------------------------------------------------------------ commitments: what may be in the repo

def _public_commit(fps, family="dev", set_id="dev-test"):
    return {"format": ev.COMMITMENT_FORMAT, "set_id": set_id, "family": family, "count": len(fps),
            "distribution_spec_sha256": SHA_A, "generator_sha256": SHA_B, "descriptor_file_sha256": SHA_C,
            "created_at": "2026-11-27T00:00:00Z", "approval_ref": "synthetic", "fingerprints": list(fps)}


def _confirm_commit(desc_bytes, salt, count):
    return {"format": ev.COMMITMENT_FORMAT, "set_id": "confirm-test", "family": "confirm", "count": count,
            "distribution_spec_sha256": SHA_A, "generator_sha256": SHA_B,
            "descriptor_file_sha256": ev.sha256_bytes(desc_bytes), "salt_sha256": ev.sha256_bytes(salt),
            "created_at": "2026-11-27T00:00:00Z", "approval_ref": "synthetic"}


def test_commitment_rules():
    fps = [ev.fingerprint(_desc(i=i)) for i in range(3)]
    assert ev.validate_commitment(_public_commit(fps)) == []
    assert ev.validate_commitment(_public_commit(fps[:2] + fps[:1]))            # duplicate fingerprints
    c = _confirm_commit(b"[]", bytes(32), 1)
    assert ev.validate_commitment(c) == []
    assert any("forbidden" in e for e in ev.validate_commitment({**c, "salt": "00" * 32}))
    assert any("forbidden" in e for e in ev.validate_commitment({**c, "fingerprints": fps}))
    assert ev.validate_commitment({**_public_commit(fps), "family": "train"})


# ------------------------------------------------------------------ gate result v2 and ledger schema

def _gate_result(**over):
    r = {"format": ev.GATE_RESULT_FORMAT, "gate_id": "G-PB1-LA", "status": "dev_passed", "kind": "stage",
         "brain_uid": "b", "ladder_id": "m7_pb", "curriculum_fingerprint": "f", "stage_id": "pb1_la",
         "protocol_sha256": SHA_A, "dev_set_id": "dev-test", "dev_set_sha256": SHA_B, "bands_sha256": SHA_C,
         "actor_sha256": SHA_A, "checkpoint_content_sha256": SHA_B, "evaluator": "e", "evaluator_version": "1",
         "action_repeat": 10, "timestep": 0.002, "dt": 0.02, "per_episode": [{"passed": True}],
         "worst_case": {}, "regression": {"passed": True}, "created_at": "2026-11-27T00:00:00Z"}
    r.update(over)
    return r


def test_gate_result_v2():
    assert ev.validate_gate_result(_gate_result()) == []
    assert ev.validate_gate_result(_gate_result(status="confirmed"))          # only the runner confirms
    assert ev.validate_gate_result(_gate_result(dt=0.01))
    assert ev.validate_gate_result(_gate_result(per_episode=[{"passed": True}, {"passed": False}]))
    assert ev.validate_gate_result(_gate_result(regression={"passed": False}))
    assert ev.validate_gate_result(_gate_result(status="dev_failed", per_episode=[{"passed": False}])) == []


def _entry(attempt, verdict="confirm_failed", ckpt=SHA_A, **over):
    e = {"format": ev.LEDGER_FORMAT, "gate_id": "G-PB1-LA", "set_id": "confirm-test", "attempt": attempt,
         "brain_uid": "b", "checkpoint_content_sha256": ckpt, "protocol_sha256": SHA_A, "bands_sha256": SHA_B,
         "dev_set_sha256": SHA_C, "per_condition": [{"passed": verdict == "confirmed"}], "verdict": verdict,
         "created_at": "2026-11-27T00:00:00Z"}
    e.update(over)
    return e


# ------------------------------------------------------------------ status machine (D10)

def test_status_machine():
    s = "absent"
    for nxt in ("dev_passed", "confirm_pending", "confirmed", "regressed"):
        s = ev.transition(s, nxt)
    with pytest.raises(ev.StatusTransitionError):
        ev.transition("absent", "confirmed")
    with pytest.raises(ev.StatusTransitionError):
        ev.transition("dev_failed", "confirm_pending")
    assert ev.counts_as_evidence("confirmed") and not ev.counts_as_evidence("dev_passed")


# ------------------------------------------------------------------ confirmation skeleton (tmp_path only)

def _store(tmp_path, n=3):
    descs = [_desc("confirm", "confirm-test", i) for i in range(n)]
    raw = ev.canonical_json(descs)
    salt = bytes(range(32))
    (tmp_path / cf.DESCRIPTORS_FILE).write_bytes(raw)
    (tmp_path / cf.SALT_FILE).write_bytes(salt)
    return cf.load_store(tmp_path), _confirm_commit(raw, salt, n), [ev.fingerprint(d) for d in descs]


def _check(store, commit, fps, ledger=(), mirror=None, ckpt=SHA_B, publics=(), **over):
    kw = {"store": store, "commitment": commit, "public_commitments": list(publics), "confirm_fingerprints": fps,
          "ledger": list(ledger), "ledger_mirror": mirror or {}, "checkpoint_content_sha256": ckpt,
          "gate_id": "G-PB1-LA", "set_id": "confirm-test", "protocol_sha256": SHA_A, "bands_sha256": SHA_B,
          "dev_set_sha256": SHA_C, "max_failed_attempts": 2}
    kw.update(over)
    cf.check_refusals(**kw)


def _rule(fn):
    with pytest.raises(cf.ConfirmationRefused) as e:
        fn()
    return e.value.rule


def test_runner_runs_refusals_first_and_writes_one_ledger_entry(tmp_path):
    """Enabled in M-B7.4: refusal rules run before any evaluation; one exclusive-create ledger entry."""
    _st, commit, _fps = _store(tmp_path)
    calls = []
    kw = {"store_root": tmp_path, "commitment": commit, "public_commitments": [], "gate_id": "G-PB1-LA",
          "brain_uid": "b", "checkpoint_content_sha256": SHA_A, "protocol_sha256": SHA_A, "bands_sha256": SHA_B,
          "dev_set_sha256": SHA_C, "max_failed_attempts": 2, "ledger_mirror": {}, "created_at": "t"}
    out = cf.run_confirmation(**kw, evaluate_condition=lambda d: calls.append(d["index"]) or {"passed": True})
    assert out["verdict"] == "confirmed" and out["attempt"] == 1 and len(calls) == 3
    assert len(cf.read_ledger(tmp_path, "G-PB1-LA")) == 1
    calls.clear()                                      # same checkpoint again: refused before evaluating anything
    with pytest.raises(cf.ConfirmationRefused) as e:
        cf.run_confirmation(**{**kw, "ledger_mirror": {1: out["ledger_entry_sha256"]}},
                            evaluate_condition=lambda d: calls.append(1) or {"passed": True})
    assert e.value.rule == cf.R_CONFIRM_REPEAT and calls == []
    out2 = cf.run_confirmation(**{**kw, "checkpoint_content_sha256": SHA_B,
                                  "ledger_mirror": {1: out["ledger_entry_sha256"]}},
                               evaluate_condition=lambda d: {"passed": d["index"] != 1})
    assert out2["verdict"] == "confirm_failed" and out2["n_failed"] == 1 and out2["attempt"] == 2


def test_clean_store_passes_and_tamper_is_refused(tmp_path):
    store, commit, fps = _store(tmp_path)
    _check(store, commit, fps)
    (tmp_path / cf.SALT_FILE).write_bytes(bytes(32))
    assert _rule(lambda: _check(cf.load_store(tmp_path), commit, fps)) == cf.R_CONFIRM_TAMPERED


def test_leak_repeat_burn_taint(tmp_path):
    store, commit, fps = _store(tmp_path)
    leak_pub = _public_commit([fps[1]], family="cal", set_id="cal-test")
    assert _rule(lambda: _check(store, commit, fps, publics=[leak_pub])) == cf.R_CONFIRM_LEAK

    p1, s1 = cf.write_ledger_entry(tmp_path, _entry(1, ckpt=SHA_A))
    ledger, mirror = cf.read_ledger(tmp_path, "G-PB1-LA"), {1: s1}
    _check(store, commit, fps, ledger, mirror, ckpt=SHA_B)                       # new checkpoint is fine
    assert _rule(lambda: _check(store, commit, fps, ledger, mirror, ckpt=SHA_A)) == cf.R_CONFIRM_REPEAT

    _, s2 = cf.write_ledger_entry(tmp_path, _entry(2, ckpt=SHA_C))
    ledger, mirror = cf.read_ledger(tmp_path, "G-PB1-LA"), {1: s1, 2: s2}
    assert _rule(lambda: _check(store, commit, fps, ledger, mirror, ckpt="d" * 64)) == cf.R_CONFIRM_BURNED
    assert _rule(lambda: _check(store, commit, fps, ledger, mirror, ckpt="d" * 64, max_failed_attempts=3,
                                bands_sha256="e" * 64)) == cf.R_CONFIRM_TAINTED
    # ledger altered on disk -> tampered
    p1.write_bytes(ev.canonical_json(_entry(1, ckpt="f" * 64)))
    ledger = cf.read_ledger(tmp_path, "G-PB1-LA")
    assert _rule(lambda: _check(store, commit, fps, ledger, mirror, ckpt="d" * 64,
                                max_failed_attempts=3)) == cf.R_CONFIRM_TAMPERED
    assert _rule(lambda: _check(store, commit, fps, ledger[1:], {2: s2, 1: s1}, ckpt="d" * 64,
                                max_failed_attempts=3)) == cf.R_CONFIRM_TAMPERED


def test_ledger_exclusive_create(tmp_path, monkeypatch):
    cf.write_ledger_entry(tmp_path, _entry(1))
    with pytest.raises(ValueError):
        cf.write_ledger_entry(tmp_path, _entry(1))                              # attempt number reuse
    with pytest.raises(ValueError):
        cf.write_ledger_entry(tmp_path, _entry(3))                              # gaps
    path = cf.ledger_dir(tmp_path, "G-PB1-LA") / "002.json"
    path.write_text("{}")             # a concurrent writer creates 002 after our listing saw only 001 (the race):
    monkeypatch.setattr(Path, "glob", lambda self, pat: iter([self / "001.json"]))
    with pytest.raises(FileExistsError):
        cf.write_ledger_entry(tmp_path, _entry(2))
    monkeypatch.undo()
    assert path.read_text() == "{}"                                            # never overwritten
    with pytest.raises(ValueError):
        cf.ledger_dir(tmp_path, "../escape")
    with pytest.raises(ValueError):
        cf.check_refusals(**{k: None for k in ("store", "commitment", "public_commitments", "confirm_fingerprints",
                                               "ledger", "ledger_mirror", "checkpoint_content_sha256", "gate_id",
                                               "set_id", "protocol_sha256", "bands_sha256", "dev_set_sha256")},
                          max_failed_attempts=0)


# ------------------------------------------------------------------ gate definitions and terminal gate

def test_registry_and_terminal_gate():
    assert pg.validate_registry() == []
    t = pg.terminal_gate()
    assert t.gate_id == "G-PB8-SUST" and not t.reserved
    stages = ["pb1", "pb2", "pb8"]
    assert pg.pb_gated_stage_ids(stages)[-1] == "pb8"                            # DEF-9: final stage is gated
    assert pg.gate_status_blockers("G-PB1-LL", set()) == ["U-1"]
    assert pg.gate_status_blockers("G-PB1-LL", {"U-1"}) == []
    assert pg.gate_status_blockers("G-PB8-NAV", set())[0].startswith("reserved")
    assert set(pg.GATES_BY_ID["G-PB6B"].prerequisites) == {"G-PB6A", "G-PB7C"}
    lv = pg.expand_pb5_levels([0.4, 0.2])
    assert [g.gate_id for g in lv] == ["G-PB5-W0.4", "G-PB5-W0.2"] and lv[0].prerequisites == ("G-PB4C",)
    for bad in ([], [0.2, 0.4], [1.0], [0.3, 0.3]):
        with pytest.raises(ValueError):
            pg.expand_pb5_levels(bad)


# ------------------------------------------------------------------ static code-access checks (spec 6.5 item 6)

def _py_files():
    return [p for p in (ROOT / "playground").rglob("*.py")]


def test_store_loader_referenced_only_in_confirmation():
    users = [p.relative_to(ROOT).as_posix() for p in _py_files() if "load_store" in p.read_text(encoding="utf-8")]
    assert users == ["playground/rl/confirmation.py"]


def test_decide_imports_none_of_the_phase_b_modules():
    tree = ast.parse((ROOT / "playground/rl/continuation_policy.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
    for forbidden in ("pb_evidence", "confirmation", "pb_gates", "capability_metrics", "evidence_reader"):
        assert not any(forbidden in n for n in names), forbidden


def test_phase_b_modules_import_no_env_mujoco_or_torch():
    for mod in ("pb_evidence", "confirmation", "pb_gates", "capability_metrics"):
        tree = ast.parse((ROOT / f"playground/rl/{mod}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for m in mods:
                    assert not any(x in m for x in ("mujoco", "torch", "world", "env")), (mod, m)
