"""M-D post-save hook: register a freshly saved RL checkpoint. Synthetic tmp_path artefacts only."""
import hashlib
import json

import pytest

from playground.brains import BrainRegistry
from playground.brains.hook import register_saved_rl_run

from test_brain_load import _env, make_rl

pytestmark = pytest.mark.usefixtures("test_only_ladder")   # Phase A: explicit test-only ladder


@pytest.fixture
def exp(tmp_path):
    e = tmp_path / "experiments"
    e.mkdir()
    return e


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_a_saved_fresh_checkpoint_is_registered_once_with_its_run_and_steps(exp):
    ckpt = make_rl(exp, _env(), run="run_fresh")
    res = register_saved_rl_run(exp, ckpt, brain_id="fresh_one", training_run_id="run_fresh",
                                training_steps=4096)
    assert res["status"] == "registered", res
    rec = BrainRegistry(exp / "brains").get("fresh_one")
    assert rec["status"] == "ok"
    manifest = json.loads((exp / "brains" / "manifests" / f"{res['brain_uid']}.json").read_text("utf-8"))
    assert manifest["training"]["training_run_id"] == "run_fresh"
    assert manifest["training"]["history"][-1]["to_training_steps"] == 4096
    assert manifest["lineage"].get("parent_brain_uid") is None


def test_the_saved_checkpoint_bytes_are_unchanged_by_registration(exp):
    ckpt = make_rl(exp, _env(), run="run_bytes")
    before = _sha(ckpt)
    register_saved_rl_run(exp, ckpt, brain_id="bytes_one", training_run_id="run_bytes", training_steps=1)
    assert _sha(ckpt) == before


def test_a_second_registration_under_the_same_id_is_rejected_and_writes_nothing_new(exp):
    ckpt = make_rl(exp, _env(), run="run_dup")
    first = register_saved_rl_run(exp, ckpt, brain_id="dup_one", training_run_id="run_dup", training_steps=1)
    assert first["status"] == "registered"
    manifests = sorted(p.name for p in (exp / "brains" / "manifests").glob("*.json"))
    second = register_saved_rl_run(exp, ckpt, brain_id="dup_one", training_run_id="run_dup", training_steps=1)
    assert second["status"] == "rejected"
    assert sorted(p.name for p in (exp / "brains" / "manifests").glob("*.json")) == manifests


def test_a_checkpoint_outside_the_experiments_folder_is_refused(exp, tmp_path):
    outside = tmp_path / "elsewhere" / "ckpt.json"
    outside.parent.mkdir()
    make_rl(exp, _env(), run="run_src")
    outside.write_bytes((exp / "rl" / "run_src" / "ckpt_final.json").read_bytes())
    res = register_saved_rl_run(exp, outside, brain_id="outside", training_run_id="x", training_steps=1)
    assert res["status"] == "refused" and res["rule"] == "R_HOOK_OUTSIDE_EXPERIMENTS"
    assert not (exp / "brains").exists()


def test_a_missing_checkpoint_is_refused(exp):
    res = register_saved_rl_run(exp, exp / "rl" / "nope.json", brain_id="missing",
                                training_run_id="x", training_steps=1)
    assert res["status"] == "refused"
    assert not (exp / "brains").exists()


@pytest.mark.parametrize("op", ["resume", "continue_fork", "transfer_fork"])
def test_only_fresh_runs_are_registered_by_the_cli_hook(exp, op):
    ckpt = make_rl(exp, _env(), run=f"run_{op}")
    res = register_saved_rl_run(exp, ckpt, brain_id=f"{op}_x", training_run_id="x", training_steps=1,
                                operation=op)
    assert res["status"] == "refused" and res["rule"] == "R_HOOK_NOT_FRESH"
    assert not (exp / "brains").exists()
