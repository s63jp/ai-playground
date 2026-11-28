"""Lock recovery (`brain unlock`) and manifest version reads. Synthetic tmp_path fixtures only."""
import hashlib
import json
import os
import socket
import uuid
from pathlib import Path

import pytest

from playground.brains import BrainRegistry, register_brain, STATUS_OK
from playground.brains import unlock as unlock_mod
from playground.brains.__main__ import main
from playground.brains.registry import MANIFEST_FORMAT, MANIFEST_FORMAT_V2
from playground.ml.registry import _hash as seal
from playground.rl.checkpoint import FORMAT as RL_FORMAT

HOST = socket.gethostname()
DEAD_PID = 999999


# ----------------------------------------------------------------- fixtures
def _rl_body():
    meta = {"seed": 1, "policy": {"class": "TanhGaussianActor", "hidden": [4, 4]},
            "contract": {"observation": {"sections": []}, "action": {"joints": []},
                         "contract_version": 4, "obs_dim": 3, "action_dim": 2}}
    body = {"format": RL_FORMAT, "meta": meta, "actor": {"w": [1.0]}}
    body["content_sha256"] = seal(body)
    return body


@pytest.fixture
def brains(tmp_path):
    exp = tmp_path / "experiments"
    (exp / "rl" / "run_a").mkdir(parents=True)
    (exp / "rl" / "run_a" / "ckpt_final.json").write_text(json.dumps(_rl_body()), encoding="utf-8")
    root = exp / "brains"
    root.mkdir()
    return root


def _write_lock(root: Path, **fields) -> bytes:
    rec = {"owner_id": str(uuid.uuid4()), "hostname": HOST, "pid": DEAD_PID,
           "operation": "register", "started_at": 0.0, "heartbeat_at": 0.0}
    rec.update(fields)
    data = json.dumps(rec, sort_keys=True).encode("utf-8")
    (root / ".lock").write_bytes(data)
    return data


def _token(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _lock_exists(root: Path) -> bool:
    return (root / ".lock").exists()


# ----------------------------------------------------------------- inspect (changes nothing)
def test_inspect_with_no_lock_reports_it(brains):
    from playground.brains.unlock import inspect
    assert inspect(brains)["status"] == "no_lock"


def test_inspect_shows_details_token_and_removability_without_removing(brains):
    from playground.brains.unlock import inspect
    data = _write_lock(brains)
    info = inspect(brains, this_host=HOST)
    assert info["status"] == "present" and info["token"] == _token(data)
    assert info["details"]["pid"] == DEAD_PID and info["removable"] is True
    assert _lock_exists(brains) and (brains / ".lock").read_bytes() == data


# ----------------------------------------------------------------- confirmation required
def test_unlock_without_confirm_removes_nothing(brains):
    data = _write_lock(brains)
    res = unlock_mod.unlock(brains, token=_token(data), confirm=False, this_host=HOST)
    assert res["status"] == "refused" and res["removed"] is False
    assert (brains / ".lock").read_bytes() == data


def test_unlock_with_confirm_but_no_token_is_refused(brains):
    data = _write_lock(brains)
    res = unlock_mod.unlock(brains, token=None, confirm=True, this_host=HOST)
    assert res["status"] == "refused" and res["removed"] is False
    assert (brains / ".lock").read_bytes() == data


def test_wrong_token_is_refused_because_the_lock_changed(brains):
    data = _write_lock(brains)
    res = unlock_mod.unlock(brains, token="0" * 64, confirm=True, this_host=HOST)
    assert res["status"] == "refused" and "changed since it was displayed" in res["reason"]
    assert (brains / ".lock").read_bytes() == data


def test_lock_replaced_after_display_is_not_removed(brains):
    shown = _write_lock(brains, owner_id="first")
    token = _token(shown)
    _write_lock(brains, owner_id="second")           # a new lock appeared after the display
    res = unlock_mod.unlock(brains, token=token, confirm=True, this_host=HOST)
    assert res["removed"] is False
    assert json.loads((brains / ".lock").read_text(encoding="utf-8"))["owner_id"] == "second"


# ----------------------------------------------------------------- live and unknown holders
def test_live_process_lock_is_never_removed_even_with_the_right_token(brains):
    data = _write_lock(brains, pid=os.getpid())      # this test process is alive
    from playground.brains.unlock import inspect
    assert inspect(brains, this_host=HOST)["removable"] is False
    res = unlock_mod.unlock(brains, token=_token(data), confirm=True, this_host=HOST)
    assert res["status"] == "refused" and "still running" in res["reason"]
    assert (brains / ".lock").read_bytes() == data


def test_holder_on_another_host_is_never_removed_here(brains):
    data = _write_lock(brains, hostname="some-other-machine", heartbeat_at=0.0)
    res = unlock_mod.unlock(brains, token=_token(data), confirm=True, this_host=HOST)
    assert res["removed"] is False and "another host" in res["reason"]
    assert (brains / ".lock").read_bytes() == data


def test_unreadable_lock_is_never_removed(brains):
    data = b"{not json"
    (brains / ".lock").write_bytes(data)
    res = unlock_mod.unlock(brains, token=_token(data), confirm=True, this_host=HOST)
    assert res["removed"] is False and "unreadable" in res["reason"]
    assert (brains / ".lock").read_bytes() == data


# ----------------------------------------------------------------- the happy path
def test_confirmed_removal_of_a_dead_holder_lock_succeeds(brains):
    data = _write_lock(brains, heartbeat_at=0.0)     # the heartbeat age does not matter to the owner
    res = unlock_mod.unlock(brains, token=_token(data), confirm=True, this_host=HOST)
    assert res["status"] == "removed" and res["removed"] is True
    assert not _lock_exists(brains)
    assert not any(p.name.startswith(".lock.unlocking") for p in brains.iterdir())


def test_no_lock_means_nothing_to_remove(brains):
    res = unlock_mod.unlock(brains, token="x", confirm=True, this_host=HOST)
    assert res["status"] == "no_lock" and res["removed"] is False


def test_lock_swapped_during_the_move_is_restored_not_removed(brains, monkeypatch):
    shown = _write_lock(brains, owner_id="shown")
    token = _token(shown)
    real_replace = os.replace

    def swap_then_move(src, dst):
        # simulate another process replacing the lock between the check and the move
        _write_lock(brains, owner_id="swapped")
        return real_replace(src, dst)

    monkeypatch.setattr(unlock_mod.os, "replace", swap_then_move)
    res = unlock_mod.unlock(brains, token=token, confirm=True, this_host=HOST)
    assert res["removed"] is False
    assert res["restored"] is True
    assert json.loads((brains / ".lock").read_text(encoding="utf-8"))["owner_id"] == "swapped"
    assert not any(p.name.startswith(".lock.unlocking") for p in brains.iterdir())


# ----------------------------------------------------------------- the command line
def test_cli_inspect_prints_the_token_and_the_command_without_removing(brains, capsys):
    data = _write_lock(brains)
    assert main(["unlock", "--root", str(brains)]) == 0
    out = capsys.readouterr().out
    assert _token(data) in out and "unlock --confirm --token" in out
    assert _lock_exists(brains)


def test_cli_confirm_with_token_removes_the_lock(brains, capsys):
    data = _write_lock(brains)
    assert main(["unlock", "--root", str(brains), "--confirm", "--token", _token(data)]) == 0
    assert not _lock_exists(brains)


def test_cli_refuses_a_live_lock_with_a_nonzero_exit(brains, capsys):
    data = _write_lock(brains, pid=os.getpid())
    assert main(["unlock", "--root", str(brains), "--confirm", "--token", _token(data)]) == 1
    assert _lock_exists(brains)


# ----------------------------------------------------------------- manifest versions
def _make_v1_manifest(brains: Path, exp_root: Path) -> Path:
    """A manifest exactly as the legacy /1 shape: named by its brain_id, no brain_uid."""
    art = exp_root / "rl" / "run_a" / "ckpt_final.json"
    body = {"format": MANIFEST_FORMAT, "brain_id": "legacy_one", "brain_type": "rl_checkpoint",
            "version": 1, "created_at": 1.0,
            "artefact": {"path": "rl/run_a/ckpt_final.json",
                         "file_sha256": hashlib.sha256(art.read_bytes()).hexdigest()}}
    body["content_sha256"] = seal(body)
    p = brains / "manifests" / "legacy_one.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(body), encoding="utf-8")
    return p


def test_legacy_v1_manifest_still_reads_and_is_not_modified(brains):
    exp_root = brains.parent
    p = _make_v1_manifest(brains, exp_root)
    before = p.read_bytes()
    rec = BrainRegistry(brains).get("legacy_one")
    assert rec["status"] == STATUS_OK and rec["usable"] is True
    # a new /2 registration of a different artefact does not touch the legacy file
    other = brains.parent / "rl" / "run_a" / "other.json"
    body = _rl_body()
    body["actor"]["w"] = [2.0]
    body["content_sha256"] = seal({k: v for k, v in body.items() if k != "content_sha256"})
    other.write_text(json.dumps(body), encoding="utf-8")
    res = register_brain(brains, "rl/run_a/other.json", brain_type="rl_checkpoint", brain_id="new_one")
    assert res["status"] == "registered", res
    assert p.read_bytes() == before


def test_new_registrations_write_manifest_v2(brains):
    res = register_brain(brains, "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint",
                         brain_id="v2_one")
    m = json.loads((brains / "manifests" / f"{res['brain_uid']}.json").read_text(encoding="utf-8"))
    assert m["format"] == MANIFEST_FORMAT_V2


def test_v2_manifest_without_brain_uid_is_invalid(brains):
    body = {"format": MANIFEST_FORMAT_V2, "brain_id": "no_uid", "brain_type": "rl_checkpoint",
            "artefact": {"path": "rl/run_a/ckpt_final.json", "file_sha256": "0" * 64}}
    body["content_sha256"] = seal(body)
    (brains / "manifests").mkdir()
    (brains / "manifests" / "no_uid.json").write_text(json.dumps(body), encoding="utf-8")
    rec = BrainRegistry(brains).get("no_uid")
    assert rec["status"] == "invalid_manifest" and "brain_uid" in rec["message"]
