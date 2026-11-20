"""M-C registration writer and lock. Synthetic fixtures in tmp_path only: no real experiments,
checkpoints, baselines or databases are read or written."""
import hashlib
import json
import socket
import uuid
from pathlib import Path

import pytest

from playground.brains import BrainRegistry, register_brain, STATUS_OK
from playground.brains.lock import RegistryLock, RegistryLockError, is_stale, STALE_AFTER_S
from playground.brains.registry import MANIFEST_FORMAT, MANIFEST_FORMAT_V2
from playground.ml.registry import _hash as seal
from playground.rl.checkpoint import FORMAT as RL_FORMAT


# ----------------------------------------------------------------- fixtures
def _write_json(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding="utf-8")


def _rl_body(obs_dim=3, with_contract=True):
    meta = {"seed": 1, "policy": {"class": "TanhGaussianActor", "hidden": [4, 4]},
            "ppo_config": {"hidden": [4, 4]}, "run_total_steps": 10, "training_steps": 10,
            "stage": "standing", "run": "run_a", "trained_through": "test"}
    if with_contract:
        meta["contract"] = {"observation": {"sections": []}, "action": {"joints": []},
                            "contract_version": 4, "obs_dim": obs_dim, "action_dim": 2}
    body = {"format": RL_FORMAT, "meta": meta, "actor": {"w": [1.0, 2.0]}}
    body["content_sha256"] = seal(body)
    return body


def _ml_body(inputs=("a", "b"), target="y", normaliser=True):
    body = {"owner": "researcher", "version": 2,
            "spec": {"name": "net", "inputs": list(inputs), "target": target, "hidden": [4],
                     "layers": 2, "activation": "relu"},
            "metrics": {"x": 1}, "parameters": 17}
    if normaliser:
        body["normaliser"] = {"mean": [0.0, 0.0], "std": [1.0, 1.0]}
    body["content_sha256"] = seal(body)
    return body


@pytest.fixture
def exp(tmp_path):
    root = tmp_path / "experiments"
    root.mkdir()
    _write_json(root / "rl" / "run_a" / "ckpt_final.json", _rl_body())
    _write_json(root / "ml" / "models" / "researcher" / "net" / "v2.json", _ml_body())
    return root


def _brains(exp: Path) -> Path:
    return exp / "brains"


def _manifests(exp: Path) -> list:
    d = _brains(exp) / "manifests"
    return sorted(p.name for p in d.glob("*.json")) if d.is_dir() else []


def _snapshot(root: Path, skip: str = "brains") -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and skip not in p.relative_to(root).parts:
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _lock_file(exp: Path, **fields) -> Path:
    _brains(exp).mkdir(parents=True, exist_ok=True)
    rec = {"owner_id": str(uuid.uuid4()), "hostname": socket.gethostname(), "pid": 999999,
           "operation": "register", "started_at": 0.0, "heartbeat_at": 0.0}
    rec.update(fields)
    p = _brains(exp) / ".lock"
    p.write_text(json.dumps(rec), encoding="utf-8")
    return p


# ----------------------------------------------------------------- successful registration
def test_registers_rl_checkpoint_with_one_manifest_and_index(exp):
    res = register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                         brain_id="rl_standing")
    assert res["status"] == "registered", res
    uid = res["brain_uid"]
    assert str(uuid.UUID(uid)) == uid and uuid.UUID(uid).version == 4
    assert _manifests(exp) == [f"{uid}.json"]
    assert (_brains(exp) / "index.json").is_file()
    rec = BrainRegistry(_brains(exp)).get("rl_standing")
    assert rec["status"] == STATUS_OK and rec["brain_uid"] == uid
    assert rec["identity_sha256"] == res["identity_sha256"]
    assert rec["contract"]["obs_dim"] == 3 and rec["contract"]["contract_version"] == 4
    idx = json.loads((_brains(exp) / "index.json").read_text(encoding="utf-8"))
    assert [b["brain_uid"] for b in idx["brains"]] == [uid]


def test_manifest_records_identity_contract_and_declared_fields(exp):
    res = register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                         brain_id="rl_standing")
    m = json.loads((_brains(exp) / "manifests" / f"{res['brain_uid']}.json").read_text(encoding="utf-8"))
    assert m["format"] == MANIFEST_FORMAT_V2 == "brain_manifest/2"
    assert m["registered_by"].startswith("registry-writer")
    assert m["brain_id"] == "rl_standing" and m["brain_type"] == "rl_checkpoint"
    assert m["artefact"]["path"] == "rl/run_a/ckpt_final.json"
    assert m["artefact"]["file_sha256"] == hashlib.sha256(
        (exp / "rl" / "run_a" / "ckpt_final.json").read_bytes()).hexdigest()
    # identity is exactly the approved formula, which includes brain_type
    assert m["contract_sha256"] == seal(m["contract"])
    assert m["identity_sha256"] == seal({"brain_type": "rl_checkpoint",
                                         "artefact_sha256": m["artefact"]["file_sha256"],
                                         "contract_sha256": m["contract_sha256"]})
    assert m["content_sha256"] == seal({k: v for k, v in m.items() if k != "content_sha256"})
    assert m["compatibility"] == {"profiles": []}            # never inferred
    assert m["lineage"]["lineage_id"] is None                 # legacy: no invented lineage
    assert m["lineage"]["parent_brain_uid"] is None
    assert m["training"]["code_commit"] is None               # not determined, not guessed
    assert m["training"]["seed"] == 1


def test_registers_ml_model_with_contract_and_normaliser_hash(exp):
    res = register_brain(_brains(exp), "ml/models/researcher/net/v2.json", brain_type="ml_model",
                         brain_id="net_v2")
    assert res["status"] == "registered", res
    m = json.loads((_brains(exp) / "manifests" / f"{res['brain_uid']}.json").read_text(encoding="utf-8"))
    assert m["contract"] == {"inputs": ["a", "b"], "target": "y"}
    assert m["architecture"]["normaliser_sha256"] == seal({"mean": [0.0, 0.0], "std": [1.0, 1.0]})
    assert m["version"] == 2 and m["training"]["parameters"] == 17
    assert m["lineage"]["operation"] is None
    assert BrainRegistry(_brains(exp)).get("net_v2")["status"] == STATUS_OK


def test_ml_without_normaliser_records_null_not_an_invented_hash(exp):
    _write_json(exp / "ml" / "models" / "researcher" / "plain" / "v1.json",
                _ml_body(normaliser=False))
    res = register_brain(_brains(exp), "ml/models/researcher/plain/v1.json", brain_type="ml_model",
                         brain_id="plain")
    assert res["status"] == "registered", res
    m = json.loads((_brains(exp) / "manifests" / f"{res['brain_uid']}.json").read_text(encoding="utf-8"))
    assert m["architecture"]["normaliser_sha256"] is None


def test_registration_never_modifies_artefacts_or_other_experiment_files(exp):
    before = _snapshot(exp)
    register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                   brain_id="rl_standing")
    register_brain(_brains(exp), "ml/models/researcher/net/v2.json", brain_type="ml_model",
                   brain_id="net_v2")
    after = _snapshot(exp)
    assert after == before                       # everything outside brains/ is byte-identical


# ----------------------------------------------------------------- duplicates
def test_same_artefact_twice_is_refused_as_duplicate_identity(exp):
    first = register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                           brain_id="rl_one")
    second = register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                            brain_id="rl_two")
    assert second["status"] == "rejected" and second["rule"] == "R_DUPLICATE_IDENTITY"
    assert second["existing_brain_uid"] == first["brain_uid"]
    assert second["written"] == []
    assert len(_manifests(exp)) == 1


def test_brain_id_already_in_use_is_refused(exp):
    register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                   brain_id="taken")
    _write_json(exp / "rl" / "run_b" / "ckpt_final.json", _rl_body(obs_dim=5))   # a different brain
    res = register_brain(_brains(exp), "rl/run_b/ckpt_final.json", brain_type="rl_checkpoint",
                         brain_id="taken")
    assert res["status"] == "rejected" and res["rule"] == "R_BRAIN_ID_TAKEN"
    assert len(_manifests(exp)) == 1


def test_exclusive_publish_refuses_an_existing_manifest_file(exp):
    uid = str(uuid.uuid4())
    target = _brains(exp) / "manifests" / f"{uid}.json"
    _write_json(target, {"placeholder": True})
    before = target.read_bytes()
    res = register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                         brain_id="rl_x", uid=uid)
    assert res["status"] == "rejected" and res["rule"] == "R_DUPLICATE_UID"
    assert target.read_bytes() == before         # never overwritten


# ----------------------------------------------------------------- refusals before any write
def test_tampered_artefact_is_refused_and_nothing_is_written(exp):
    art = exp / "rl" / "run_a" / "ckpt_final.json"
    body = json.loads(art.read_text(encoding="utf-8"))
    body["actor"]["w"] = [9.0, 9.0]                 # internal seal now wrong
    _write_json(art, body)
    res = register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                         brain_id="rl_bad")
    assert res["status"] == "rejected" and res["rule"] == "R_INTEGRITY"
    assert res["written"] == [] and _manifests(exp) == []


def test_missing_artefact_is_refused(exp):
    res = register_brain(_brains(exp), "rl/run_a/nothing_here.json", brain_type="rl_checkpoint",
                         brain_id="rl_gone")
    assert res["status"] == "rejected" and res["rule"] == "R_ARTEFACT_MISSING"
    assert _manifests(exp) == []


def test_checkpoint_without_contract_is_refused(exp):
    _write_json(exp / "rl" / "legacy" / "ckpt.json", _rl_body(with_contract=False))
    res = register_brain(_brains(exp), "rl/legacy/ckpt.json", brain_type="rl_checkpoint",
                         brain_id="legacy")
    assert res["status"] == "rejected" and res["rule"] == "R_NO_CONTRACT"
    assert _manifests(exp) == []


@pytest.mark.parametrize("rel", ["../outside.json", "/abs/x.json", "rl/../../x.json",
                                 "rl\\run_a\\ckpt_final.json"])
def test_artefact_paths_outside_the_experiments_tree_are_refused(exp, rel):
    res = register_brain(_brains(exp), rel, brain_type="rl_checkpoint", brain_id="escape")
    assert res["status"] == "rejected" and res["rule"] == "R_BAD_INPUT"
    assert _manifests(exp) == []


def test_ml_artefact_must_live_in_the_ml_store(exp):
    res = register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="ml_model",
                         brain_id="wrong")
    assert res["status"] == "rejected" and res["rule"] == "R_BAD_INPUT"


def test_invalid_brain_id_and_unknown_type_are_refused(exp):
    assert register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                          brain_id="bad id!")["rule"] == "R_BAD_INPUT"
    assert register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="aipg",
                          brain_id="ok")["rule"] == "R_BAD_INPUT"
    assert _manifests(exp) == []


# ----------------------------------------------------------------- lock behaviour
def test_held_lock_refuses_registration_and_is_left_alone(exp):
    import os
    lock = _lock_file(exp, pid=os.getpid(), heartbeat_at=__import__("time").time(),
                      hostname=socket.gethostname())
    before = lock.read_bytes()
    res = register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                         brain_id="rl_locked")
    assert res["status"] == "rejected" and res["rule"] == "R_LOCK"
    assert res["lock_code"] == "lock_held"
    assert _manifests(exp) == [] and lock.read_bytes() == before


def test_stale_lock_refuses_and_is_never_removed_automatically(exp):
    lock = _lock_file(exp)                           # old heartbeat, dead pid, this host
    res = register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                         brain_id="rl_stale")
    assert res["status"] == "rejected" and res["rule"] == "R_LOCK"
    assert res["lock_code"] == "lock_stale"
    assert lock.is_file()                            # still there: removal is an owner action
    assert _manifests(exp) == []


def test_old_lock_from_another_host_is_not_treated_as_stale(exp):
    lock = _lock_file(exp, hostname="some-other-machine")
    res = register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                         brain_id="rl_remote")
    assert res["lock_code"] == "lock_held"
    assert lock.is_file()


def test_lock_is_released_after_successful_registration(exp):
    register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                   brain_id="rl_done")
    assert not (_brains(exp) / ".lock").exists()


def test_lock_context_releases_only_its_own_lock(exp):
    lock_path = _brains(exp) / ".lock"
    with RegistryLock(_brains(exp), operation="test"):
        assert lock_path.is_file()
        # someone else replaces the lock while we hold it: we must not remove theirs
        lock_path.write_text(json.dumps({"owner_id": "someone-else", "hostname": socket.gethostname(),
                                         "pid": 1, "heartbeat_at": 0}), encoding="utf-8")
    assert lock_path.is_file()
    assert json.loads(lock_path.read_text(encoding="utf-8"))["owner_id"] == "someone-else"


def test_second_lock_acquisition_fails_while_first_is_held(exp):
    with RegistryLock(_brains(exp), operation="first"):
        with pytest.raises(RegistryLockError) as info:
            with RegistryLock(_brains(exp), operation="second"):
                pass
        assert info.value.code == "lock_held"


def test_is_stale_rule_in_isolation():
    now = 10_000.0
    host = socket.gethostname()
    assert is_stale({}, now=now, this_host=host) is False                         # unreadable: never stale
    assert is_stale({"heartbeat_at": now - 1, "hostname": host, "pid": 999999},
                    now=now, this_host=host) is False                             # fresh heartbeat
    assert is_stale({"heartbeat_at": now - STALE_AFTER_S - 5, "hostname": host, "pid": 999999},
                    now=now, this_host=host) is True                              # old, same host, dead pid
    assert is_stale({"heartbeat_at": now - STALE_AFTER_S - 5, "hostname": "elsewhere", "pid": 999999},
                    now=now, this_host=host) is False                             # other host: never auto


# ----------------------------------------------------------------- registry changes
def test_manifest_must_be_named_by_its_brain_uid(exp):
    res = register_brain(_brains(exp), "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                         brain_id="rl_name")
    src = _brains(exp) / "manifests" / f"{res['brain_uid']}.json"
    renamed = _brains(exp) / "manifests" / f"{uuid.uuid4()}.json"
    renamed.write_bytes(src.read_bytes())            # a copy under a different UID file name
    rec = BrainRegistry(_brains(exp)).get(renamed.stem)
    assert rec is None or rec["status"] == "invalid_manifest"
    recs = {r["manifest"]: r for r in BrainRegistry(_brains(exp)).scan()}
    assert recs[f"manifests/{renamed.name}"]["status"] == "invalid_manifest"
    assert recs[f"manifests/{src.name}"]["status"] == STATUS_OK
