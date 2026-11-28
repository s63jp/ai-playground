"""M-D part 2: resuming a registered RL checkpoint into a new run folder. Synthetic tmp_path artefacts only."""
import json

import numpy as np
import pytest

from playground.brains import BrainRegistry, register_brain
from playground.brains.resume import resume_rl_brain
from playground.rl.checkpoint import load_checkpoint

from test_brain_load import _env, make_ml, make_rl

pytestmark = pytest.mark.usefixtures("test_only_ladder")   # Phase A: explicit test-only ladder


@pytest.fixture
def exp(tmp_path):
    e = tmp_path / "experiments"
    e.mkdir()
    (e / "brains").mkdir()
    return e


@pytest.fixture
def root(exp):
    return exp / "brains"


@pytest.fixture
def parent(exp, root):
    env = _env()
    make_rl(exp, env)
    res = register_brain(root, "rl/run_src/ckpt_final.json", brain_type="rl_checkpoint", brain_id="src_rl")
    assert res["status"] == "registered", res
    return res["brain_uid"], env


def _resume(root, uid, env, out_dir, steps=128, new_id="child_rl"):
    return resume_rl_brain(root, uid, env=env, out_dir=out_dir, additional_steps=steps, new_brain_id=new_id)


def test_resume_writes_to_a_separate_new_location(exp, root, parent):
    uid, env = parent
    out = exp / "rl" / "run_resumed"
    res = _resume(root, uid, env, out)
    assert res["status"] == "resumed", res
    assert (out / "ckpt_resumed.json").is_file()
    assert out != (exp / "rl" / "run_src")
    assert sorted(p.name for p in (exp / "rl" / "run_src").iterdir()) == ["ckpt_final.json"]


def test_original_checkpoint_and_manifest_remain_byte_identical(exp, root, parent):
    uid, env = parent
    art = exp / "rl" / "run_src" / "ckpt_final.json"
    man = root / "manifests" / f"{uid}.json"
    art_before, man_before = art.read_bytes(), man.read_bytes()
    assert _resume(root, uid, env, exp / "rl" / "run_resumed")["status"] == "resumed"
    assert art.read_bytes() == art_before
    assert man.read_bytes() == man_before


def test_resumed_checkpoint_gets_a_new_identity_and_weights_change(exp, root, parent):
    uid, env = parent
    res = _resume(root, uid, env, exp / "rl" / "run_resumed")
    assert res["brain_uid"] != uid
    parent_rec = BrainRegistry(root).get(uid)
    child_rec = BrainRegistry(root).get(res["brain_uid"])
    assert child_rec["identity_sha256"] != parent_rec["identity_sha256"]
    assert child_rec["status"] == "ok" and parent_rec["status"] == "ok"
    old = load_checkpoint(exp / "rl" / "run_src" / "ckpt_final.json", env=env)["actor"].state_dict()
    new = load_checkpoint(exp / "rl" / "run_resumed" / "ckpt_resumed.json", env=env)["actor"].state_dict()
    assert any(not np.array_equal(old[k].numpy(), new[k].numpy()) for k in old)


def test_resume_keeps_the_training_run_and_lineage_and_sets_the_parent(exp, root, parent):
    uid, env = parent
    res = _resume(root, uid, env, exp / "rl" / "run_resumed")
    man = json.loads((root / "manifests" / f"{res['brain_uid']}.json").read_text(encoding="utf-8"))
    assert man["lineage"]["parent_brain_uid"] == uid
    assert man["lineage"]["operation"] == "resume"
    assert man["lineage"]["lineage_id"] == uid                  # the root has no lineage_id; it starts here
    assert isinstance(man["lineage"]["ancestors_sha256"], str) and len(man["lineage"]["ancestors_sha256"]) == 64
    assert man["training"]["training_run_id"] == "run_src"       # the ORIGINAL run, not the output folder
    assert res["training_run_id"] == "run_src"
    assert man["registered_by"] == "registry-writer/M-C"


def test_resume_records_the_activity_and_its_new_location_in_history(exp, root, parent):
    uid, env = parent
    res = _resume(root, uid, env, exp / "rl" / "run_resumed", steps=128)
    man = json.loads((root / "manifests" / f"{res['brain_uid']}.json").read_text(encoding="utf-8"))
    hist = man["training"]["history"]
    assert len(hist) == 1
    entry = hist[-1]
    assert entry["operation"] == "resume" and entry["from_brain_uid"] == uid
    assert entry["training_run_id"] == "run_src"
    assert entry["output_location"] == "rl/run_resumed"
    assert entry["from_training_steps"] == res["start_steps"]
    assert entry["to_training_steps"] == res["total_valid_steps"]


def test_a_second_resume_keeps_the_same_run_and_lineage_and_extends_history(exp, root, parent):
    uid, env = parent
    first = _resume(root, uid, env, exp / "rl" / "run_resumed", new_id="gen_one")
    second = _resume(root, first["brain_uid"], env, exp / "rl" / "run_resumed_again", new_id="gen_two")
    assert second["status"] == "resumed", second
    man1 = json.loads((root / "manifests" / f"{first['brain_uid']}.json").read_text(encoding="utf-8"))
    man2 = json.loads((root / "manifests" / f"{second['brain_uid']}.json").read_text(encoding="utf-8"))
    assert man2["lineage"]["parent_brain_uid"] == first["brain_uid"]
    assert man2["lineage"]["lineage_id"] == man1["lineage"]["lineage_id"] == uid
    assert man2["training"]["training_run_id"] == "run_src"
    assert second["brain_uid"] not in (uid, first["brain_uid"])
    assert [e["output_location"] for e in man2["training"]["history"]] == \
        ["rl/run_resumed", "rl/run_resumed_again"]


def test_resumed_contract_is_identical_to_the_parent(exp, root, parent):
    uid, env = parent
    res = _resume(root, uid, env, exp / "rl" / "run_resumed")
    parent_man = json.loads((root / "manifests" / f"{uid}.json").read_text(encoding="utf-8"))
    child_man = json.loads((root / "manifests" / f"{res['brain_uid']}.json").read_text(encoding="utf-8"))
    assert child_man["contract_sha256"] == parent_man["contract_sha256"]
    assert child_man["contract"] == parent_man["contract"]


def test_training_configuration_and_counters_carry_through(exp, root, parent):
    uid, env = parent
    res = _resume(root, uid, env, exp / "rl" / "run_resumed", steps=128)
    parent_body = json.loads((exp / "rl" / "run_src" / "ckpt_final.json").read_text(encoding="utf-8"))
    child_body = json.loads((exp / "rl" / "run_resumed" / "ckpt_resumed.json").read_text(encoding="utf-8"))
    assert child_body["meta"]["ppo_config"] == parent_body["meta"]["ppo_config"]
    assert child_body["meta"]["seed"] == parent_body["meta"]["seed"]
    assert res["start_steps"] == parent_body["rng"]["total_valid_steps"]
    assert res["total_valid_steps"] == res["start_steps"] + 128


def test_resuming_an_ml_model_is_refused_with_a_reason(exp, root):
    make_ml(exp)
    ml = register_brain(root, "ml/models/researcher/net/v1.json", brain_type="ml_model", brain_id="net_ml")
    assert ml["status"] == "registered", ml
    res = _resume(root, ml["brain_uid"], _env(), exp / "rl" / "run_resumed")
    assert res["status"] == "refused" and res["rule"] == "R_UNSUPPORTED_FOR_RESUME"
    assert not (exp / "rl" / "run_resumed").exists()


def test_output_inside_the_source_run_folder_is_refused(exp, root, parent):
    uid, env = parent
    res = _resume(root, uid, env, exp / "rl" / "run_src")
    assert res["status"] == "refused" and res["rule"] == "R_BAD_OUTPUT"
    assert sorted(p.name for p in (exp / "rl" / "run_src").iterdir()) == ["ckpt_final.json"]


def test_output_inside_the_brains_registry_or_baselines_is_refused(exp, root, parent):
    uid, env = parent
    assert _resume(root, uid, env, root / "resumed")["rule"] == "R_BAD_OUTPUT"
    from playground.brains import resume as resume_mod
    assert resume_mod._check_output_folder(resume_mod.PROTECTED_BASELINES / "x", root,
                                           exp / "rl" / "run_src") is not None


def test_output_folder_must_be_new_and_empty(exp, root, parent):
    uid, env = parent
    busy = exp / "rl" / "run_busy"
    busy.mkdir(parents=True)
    (busy / "keep.txt").write_text("x", encoding="utf-8")
    res = _resume(root, uid, env, busy)
    assert res["status"] == "refused" and res["rule"] == "R_BAD_OUTPUT"
    assert (busy / "keep.txt").read_text(encoding="utf-8") == "x"


def test_output_outside_the_experiments_tree_is_refused(exp, root, parent, tmp_path):
    uid, env = parent
    res = _resume(root, uid, env, tmp_path / "elsewhere")
    assert res["status"] == "refused" and res["rule"] == "R_BAD_OUTPUT"


def test_corrupt_parent_artefact_stops_the_resume_before_any_output(exp, root, parent):
    uid, env = parent
    art = exp / "rl" / "run_src" / "ckpt_final.json"
    art.write_bytes(art.read_bytes() + b" ")
    res = _resume(root, uid, env, exp / "rl" / "run_resumed")
    assert res["status"] == "refused" and res["rule"] == "R_MANIFEST"
    assert not (exp / "rl" / "run_resumed").exists()


def test_invalid_uid_and_bad_inputs_are_refused(exp, root, parent):
    uid, env = parent
    assert _resume(root, "not-a-uid", env, exp / "rl" / "a")["rule"] == "R_INVALID_UID"
    assert _resume(root, uid, env, exp / "rl" / "b", steps=0)["rule"] == "R_BAD_INPUT"
    assert _resume(root, uid, env, exp / "rl" / "c", new_id="bad id!")["rule"] == "R_BAD_INPUT"
    assert _resume(root, uid, None, exp / "rl" / "d")["rule"] == "R_BAD_INPUT"


def test_child_is_registered_and_the_parent_stays_usable(exp, root, parent):
    uid, env = parent
    res = _resume(root, uid, env, exp / "rl" / "run_resumed")
    recs = {r["brain_uid"]: r for r in BrainRegistry(root).scan()}
    assert recs[uid]["status"] == "ok" and recs[res["brain_uid"]]["status"] == "ok"
    assert res["brain_id"] == "child_rl"
