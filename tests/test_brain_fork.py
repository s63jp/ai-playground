"""M-E: continue-fork (an independent lineage from a registered RL brain). Synthetic tmp_path artefacts only."""
import json
import uuid

import pytest

from playground.brains import BrainRegistry, register_brain
from playground.brains.resume import continue_fork_rl_brain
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


def _fork(root, uid, env, out_dir, steps=128, new_id="fork_rl", seed=99):
    return continue_fork_rl_brain(root, uid, env=env, out_dir=out_dir, additional_steps=steps,
                                  new_brain_id=new_id, fork_seed=seed)


def _manifest(root, uid):
    return json.loads((root / "manifests" / f"{uid}.json").read_text(encoding="utf-8"))


def _is_uuid4(s):
    return str(uuid.UUID(s, version=4)) == s


def test_fork_trains_into_a_new_folder_and_registers_a_new_brain(exp, root, parent):
    uid, env = parent
    res = _fork(root, uid, env, exp / "rl" / "run_fork")
    assert res["status"] == "forked", res
    assert (exp / "rl" / "run_fork" / "ckpt_resumed.json").is_file()
    assert res["brain_uid"] != uid and _is_uuid4(res["brain_uid"])
    assert res["identity_sha256"] != _manifest(root, uid)["identity_sha256"]
    assert BrainRegistry(root).get(res["brain_uid"])["status"] == "ok"


def test_source_artefact_and_manifest_are_byte_identical_after_the_fork(exp, root, parent):
    uid, env = parent
    art = exp / "rl" / "run_src" / "ckpt_final.json"
    man = root / "manifests" / f"{uid}.json"
    art_before, man_before = art.read_bytes(), man.read_bytes()
    assert _fork(root, uid, env, exp / "rl" / "run_fork")["status"] == "forked"
    assert art.read_bytes() == art_before and man.read_bytes() == man_before
    assert sorted(p.name for p in (exp / "rl" / "run_src").iterdir()) == ["ckpt_final.json"]


def test_fork_gets_a_new_training_run_and_a_new_lineage(exp, root, parent):
    uid, env = parent
    res = _fork(root, uid, env, exp / "rl" / "run_fork")
    man = _manifest(root, res["brain_uid"])
    assert res["training_run_id"] != "run_src" and _is_uuid4(res["training_run_id"])
    assert man["training"]["training_run_id"] == res["training_run_id"]
    assert _is_uuid4(res["lineage_id"]) and res["lineage_id"] != uid
    assert man["lineage"]["lineage_id"] == res["lineage_id"]


def test_fork_records_the_source_as_parent_and_the_fork_operation(exp, root, parent):
    uid, env = parent
    res = _fork(root, uid, env, exp / "rl" / "run_fork")
    man = _manifest(root, res["brain_uid"])
    assert man["lineage"]["parent_brain_uid"] == uid
    assert man["lineage"]["operation"] == "continue_fork"
    assert man["lineage"]["recorded_run_parent"] is None
    assert len(man["lineage"]["ancestors_sha256"]) == 64


def test_fork_keeps_the_source_contract_and_architecture(exp, root, parent):
    uid, env = parent
    res = _fork(root, uid, env, exp / "rl" / "run_fork")
    src, child = _manifest(root, uid), _manifest(root, res["brain_uid"])
    assert child["contract_sha256"] == src["contract_sha256"]
    assert child["contract"] == src["contract"]
    assert child["architecture"] == src["architecture"]


def test_fork_history_records_the_fork_and_the_source_identity(exp, root, parent):
    uid, env = parent
    res = _fork(root, uid, env, exp / "rl" / "run_fork", steps=128, seed=99)
    src, child = _manifest(root, uid), _manifest(root, res["brain_uid"])
    hist = child["training"]["history"]
    assert len(hist) == 1                                   # a new lineage does not inherit the source's history
    entry = hist[0]
    assert entry["operation"] == "continue_fork" and entry["from_brain_uid"] == uid
    assert entry["source_identity_sha256"] == src["identity_sha256"]
    assert entry["seed"] == 99 and entry["output_location"] == "rl/run_fork"
    assert entry["from_training_steps"] == 0 and entry["to_training_steps"] == 128


def test_fork_uses_a_fresh_seed_and_fresh_counters(exp, root, parent):
    uid, env = parent
    res = _fork(root, uid, env, exp / "rl" / "run_fork", steps=128, seed=99)
    body = json.loads((exp / "rl" / "run_fork" / "ckpt_resumed.json").read_text(encoding="utf-8"))
    assert body["meta"]["seed"] == 99
    assert res["start_steps"] == 0 and res["total_valid_steps"] == 128
    assert body["meta"]["forked_from_brain_uid"] == uid


def test_fork_weights_differ_from_the_source(exp, root, parent):
    uid, env = parent
    res = _fork(root, uid, env, exp / "rl" / "run_fork")
    old = load_checkpoint(exp / "rl" / "run_src" / "ckpt_final.json", env=env)["actor"].state_dict()
    new = load_checkpoint(exp / "rl" / "run_fork" / "ckpt_resumed.json", env=env)["actor"].state_dict()
    import numpy as np
    assert any(not np.array_equal(old[k].numpy(), new[k].numpy()) for k in old)
    assert res["status"] == "forked"


# ------------------------------------------------------------------ zero-step behaviour
def test_zero_step_fork_is_a_source_reference_and_writes_nothing(exp, root, parent):
    uid, env = parent
    manifests_before = sorted(p.name for p in (root / "manifests").iterdir())
    index_before = (root / "index.json").read_bytes() if (root / "index.json").exists() else None
    res = _fork(root, uid, env, exp / "rl" / "run_zero", steps=0)
    assert res["status"] == "source_reference"
    assert res["brain_uid"] == uid and res["written"] == []
    assert not (exp / "rl" / "run_zero").exists()
    assert sorted(p.name for p in (root / "manifests").iterdir()) == manifests_before
    assert (root / "index.json").exists() == (index_before is not None)
    if index_before is not None:
        assert (root / "index.json").read_bytes() == index_before


def test_zero_step_still_verifies_the_source_first(exp, root, parent):
    uid, env = parent
    art = exp / "rl" / "run_src" / "ckpt_final.json"
    art.write_bytes(art.read_bytes() + b" ")
    res = _fork(root, uid, env, exp / "rl" / "run_zero", steps=0)
    assert res["status"] == "refused" and res["rule"] == "R_MANIFEST"


# ------------------------------------------------------------------ failure handling
def test_negative_steps_are_refused(exp, root, parent):
    uid, env = parent
    res = _fork(root, uid, env, exp / "rl" / "run_neg", steps=-1)
    assert res["status"] == "refused" and res["rule"] == "R_BAD_INPUT"
    assert not (exp / "rl" / "run_neg").exists()


def test_ml_model_cannot_be_forked(exp, root):
    make_ml(exp)
    ml = register_brain(root, "ml/models/researcher/net/v1.json", brain_type="ml_model", brain_id="net_ml")
    res = _fork(root, ml["brain_uid"], _env(), exp / "rl" / "run_fork")
    assert res["status"] == "refused" and res["rule"] == "R_UNSUPPORTED_FOR_FORK"
    assert not (exp / "rl" / "run_fork").exists()


def test_fork_output_inside_source_run_or_registry_is_refused(exp, root, parent):
    uid, env = parent
    assert _fork(root, uid, env, exp / "rl" / "run_src")["rule"] == "R_BAD_OUTPUT"
    assert _fork(root, uid, env, root / "staging" / "x")["rule"] == "R_BAD_OUTPUT"
    assert sorted(p.name for p in (exp / "rl" / "run_src").iterdir()) == ["ckpt_final.json"]
    assert not (root / "staging").exists()


def test_fork_output_under_baselines_is_refused(exp, root, parent):
    from playground.brains import resume as resume_mod
    uid, env = parent
    res = _fork(root, uid, env, resume_mod.PROTECTED_BASELINES / "fork_out")
    assert res["status"] == "refused" and res["rule"] == "R_BAD_OUTPUT"
    assert not (resume_mod.PROTECTED_BASELINES / "fork_out").exists()


def test_incompatible_environment_is_rejected_before_training(exp, root, parent):
    uid, _ = parent
    env = _env()
    env.obs_dim = int(env.obs_dim) + 1                      # a different observation size
    res = _fork(root, uid, env, exp / "rl" / "run_fork")
    assert res["status"] == "refused" and res["rule"] == "R_CONTRACT"
    assert not (exp / "rl" / "run_fork").exists()


def test_corrupt_source_is_refused_with_no_output(exp, root, parent):
    uid, env = parent
    art = exp / "rl" / "run_src" / "ckpt_final.json"
    art.write_bytes(art.read_bytes() + b" ")
    res = _fork(root, uid, env, exp / "rl" / "run_fork")
    assert res["status"] == "refused" and res["rule"] == "R_MANIFEST"
    assert not (exp / "rl" / "run_fork").exists()


def test_invalid_uid_is_refused(exp, root, parent):
    _, env = parent
    assert _fork(root, "not-a-uid", env, exp / "rl" / "run_fork")["rule"] == "R_INVALID_UID"


def test_fork_output_folder_must_be_new_and_empty(exp, root, parent):
    uid, env = parent
    busy = exp / "rl" / "run_busy"
    busy.mkdir(parents=True)
    (busy / "keep.txt").write_text("x", encoding="utf-8")
    res = _fork(root, uid, env, busy)
    assert res["rule"] == "R_BAD_OUTPUT"
    assert (busy / "keep.txt").read_text(encoding="utf-8") == "x"


def test_a_forked_brain_can_be_resumed_within_its_own_new_lineage(exp, root, parent):
    """The fork is a real root of its own run: resuming it keeps its training run and lineage."""
    from playground.brains.resume import resume_rl_brain
    uid, env = parent
    f = _fork(root, uid, env, exp / "rl" / "run_fork")
    r = resume_rl_brain(root, f["brain_uid"], env=env, out_dir=exp / "rl" / "run_fork_next",
                        additional_steps=128, new_brain_id="fork_next")
    assert r["status"] == "resumed", r
    man = _manifest(root, r["brain_uid"])
    assert man["training"]["training_run_id"] == f["training_run_id"]
    assert man["lineage"]["lineage_id"] == f["lineage_id"]
    assert man["lineage"]["parent_brain_uid"] == f["brain_uid"]
