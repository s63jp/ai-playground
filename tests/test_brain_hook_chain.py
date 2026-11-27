"""M-D hook: parent links for a gate chain. Synthetic tmp_path artefacts only."""
import json

import pytest

from playground.brains import BrainRegistry, register_brain
from playground.brains.hook import register_saved_rl_run

from test_brain_load import _env, make_rl

pytestmark = pytest.mark.usefixtures("test_only_ladder")   # Phase A: explicit test-only ladder


@pytest.fixture
def exp(tmp_path):
    e = tmp_path / "experiments"
    e.mkdir()
    return e


def test_a_child_checkpoint_records_its_parent_in_the_same_run(exp):
    env = _env()
    a = make_rl(exp, env, run="chain_a", name="gate_a.json")
    b = make_rl(exp, env, run="chain_b", name="gate_b.json")
    r1 = register_saved_rl_run(exp, a, brain_id="chain_first", training_run_id="runC", training_steps=10)
    assert r1["status"] == "registered", r1
    r2 = register_saved_rl_run(exp, b, brain_id="chain_second", training_run_id="runC", training_steps=20,
                               parent_brain_uid=r1["brain_uid"])
    assert r2["status"] == "registered", r2
    manifest = json.loads((exp / "brains" / "manifests" / f"{r2['brain_uid']}.json").read_text("utf-8"))
    assert manifest["lineage"]["parent_brain_uid"] == r1["brain_uid"]
    assert manifest["training"]["training_run_id"] == "runC"


def test_a_parent_that_is_not_registered_is_refused_by_the_writer(exp):
    b = make_rl(exp, _env(), run="chain_lone", name="gate_lone.json")
    res = register_saved_rl_run(exp, b, brain_id="orphan", training_run_id="runD", training_steps=5,
                                parent_brain_uid="22222222-2222-4222-8222-222222222222")
    assert res["status"] == "rejected"
    assert BrainRegistry(exp / "brains").get("orphan") is None


def test_the_parent_default_keeps_the_original_hook_behaviour(exp):
    a = make_rl(exp, _env(), run="chain_plain", name="gate_plain.json")
    res = register_saved_rl_run(exp, a, brain_id="plain", training_run_id="runE", training_steps=7)
    assert res["status"] == "registered"
    rec = BrainRegistry(exp / "brains").get("plain")
    assert rec["lineage"] is None or rec["lineage"].get("parent_brain_uid") is None
