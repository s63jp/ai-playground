"""M-D part 1: loading registered brains through the native loaders. Synthetic tmp_path artefacts only."""
import hashlib
import json

import pytest

from playground.brains import BrainRegistry, register_brain
from playground.brains.load import RegisteredContract, load_brain
from playground.ml.registry import _hash as seal
from playground.rl.checkpoint import save_checkpoint
from playground.rl.curriculum import Curriculum, M7_S1_STAGES
from playground.rl.env import LocoEnv
from playground.rl.ppo import Critic, PPOConfig, PPOTrainer, TanhGaussianActor

# Phase A: this module builds real brains on the test-only zero-target ladder (explicit opt-in).
pytestmark = pytest.mark.usefixtures("test_only_ladder")

ROLL = 128


def _env():
    return LocoEnv(cfg={"agent_body": {"type": "humanoid"}, "rl": {"max_episode_steps": 200}})


def make_rl(exp, env, run="run_src", name="ckpt_final.json", steps=ROLL):
    """A real checkpoint from a one-iteration PPO run, saved through the native writer."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(7)
    cfg = PPOConfig(rollout_steps=ROLL, epochs=1, minibatch=64, gamma=0.9, gae_lambda=0.9, lr=3e-4)
    actor = TanhGaussianActor(env.obs_dim, env.action_dim, seed=7)
    critic = Critic(env.obs_dim, seed=7)
    # The test-only zero-target ladder (registered by the explicitly requested `test_only_ladder`
    # fixture): production ladders are refused for ungated training (Phase A continuation policy).
    from _curriculum_testing import ZERO_TARGET_LADDER_ID, identity

    from playground.rl.continuation_policy import resolve_ladder
    cur = Curriculum(env, stages=list(resolve_ladder(ZERO_TARGET_LADDER_ID).stages))
    trainer = PPOTrainer(env, actor, critic, cfg, seed=7, total_steps=steps, curriculum=cur)
    trainer.train()
    path = exp / "rl" / run / name
    save_checkpoint(path, actor=actor, critic=critic, optimizer_actor=trainer.opt_a,
                    optimizer_critic=trainer.opt_c, env=env, cfg_dict=cfg.as_dict(), seed=7,
                    trainer_state=trainer.rng_state(),
                    extra_meta={"run": run, "stage": cur.stage.id,
                                "curriculum": {"index": cur.index, "stage_id": cur.stage.id},
                                "stage_ladder": ZERO_TARGET_LADDER_ID,
                                "training_steps": trainer.total_valid_steps},
                    curriculum_identity=identity(ZERO_TARGET_LADDER_ID, cur.index))
    return path


def make_ml(exp, owner="researcher", name="net", version=1):
    """A small stored network in the ML registry's own body shape, sealed by the ML hash."""
    from playground.ml.nets import build_module
    spec = {"name": name, "inputs": ["x1"], "target": "y", "hidden": [4], "activation": "tanh",
            "dropout": 0.0}
    net = build_module(spec, 1)
    body = {"owner": owner, "version": version, "created_at": 1.0, "spec": spec,
            "state_dict": {k: v.tolist() for k, v in net.state_dict().items()},
            "normaliser": {"x_mean": [0.0], "x_std": [1.0], "y_mean": 0.0, "y_std": 1.0},
            "metrics": {}, "dataset": {}, "physics_config_hash": "x"}
    body["content_sha256"] = seal(body)
    p = exp / "ml" / "models" / owner / name / f"v{version}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(body), encoding="utf-8")
    return p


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
def rl_brain(exp, root):
    env = _env()
    make_rl(exp, env)
    res = register_brain(root, "rl/run_src/ckpt_final.json", brain_type="rl_checkpoint", brain_id="src_rl")
    assert res["status"] == "registered", res
    return res["brain_uid"], env


@pytest.fixture
def ml_brain(exp, root):
    make_ml(exp)
    res = register_brain(root, "ml/models/researcher/net/v1.json", brain_type="ml_model", brain_id="net_ml")
    assert res["status"] == "registered", res
    return res["brain_uid"]


# ------------------------------------------------------------------ successful loads
def test_ml_model_loads_through_the_native_predictor(root, ml_brain):
    res = load_brain(root, ml_brain)
    assert res["status"] == "loaded", res
    assert res["brain_type"] == "ml_model" and res["brain_id"] == "net_ml"
    assert res["contract_check"] == "stored_spec"
    value = res["native"].predict({"x1": 0.5})
    assert isinstance(value, float) and value == value          # finite number


def test_rl_checkpoint_loads_with_the_live_environment(root, rl_brain):
    uid, env = rl_brain
    res = load_brain(root, uid, env=env)
    assert res["status"] == "loaded", res
    assert res["contract_check"] == "live_env"
    assert "actor" in res["native"] and "critic" in res["native"]
    assert res["identity_sha256"] and res["contract_sha256"]


def test_rl_checkpoint_without_env_is_checked_against_its_registered_contract(root, rl_brain):
    uid, _ = rl_brain
    res = load_brain(root, uid)
    assert res["status"] == "loaded", res
    assert res["contract_check"] == "registered_contract"


def test_loaded_brain_reports_identity_and_metadata(root, rl_brain):
    uid, env = rl_brain
    res = load_brain(root, uid, env=env)
    rec = BrainRegistry(root).get(uid)
    assert res["identity_sha256"] == rec["identity_sha256"]
    assert res["training"]["seed"] == 7 and res["lineage"]["parent_brain_uid"] is None


# ------------------------------------------------------------------ refusals
def test_invalid_uid_is_refused(root):
    for bad in ("not-a-uid", "", "12345678-1234-1234-1234-123456789012x"):
        res = load_brain(root, bad)
        assert res["status"] == "refused" and res["rule"] == "R_INVALID_UID"


def test_unknown_uid_is_refused(root):
    res = load_brain(root, "00000000-0000-4000-8000-000000000000")
    assert res["status"] == "refused" and res["rule"] == "R_UNKNOWN_UID"


def test_corrupt_manifest_is_refused(root, ml_brain):
    p = root / "manifests" / f"{ml_brain}.json"
    body = json.loads(p.read_text(encoding="utf-8"))
    body["brain_type"] = "ml_model_edited"                       # manifest seal no longer matches
    p.write_text(json.dumps(body), encoding="utf-8")
    res = load_brain(root, ml_brain)
    assert res["status"] == "refused" and res["rule"] == "R_MANIFEST"
    assert res["brain_status"] == "invalid_manifest"


def test_corrupt_artefact_bytes_are_refused(exp, root, ml_brain):
    art = exp / "ml" / "models" / "researcher" / "net" / "v1.json"
    art.write_bytes(art.read_bytes() + b" ")                     # file hash no longer matches
    res = load_brain(root, ml_brain)
    assert res["status"] == "refused" and res["rule"] == "R_MANIFEST"
    assert res["brain_status"] == "artefact_mismatch"


def test_artefact_internal_tamper_is_refused_even_with_a_matching_file_hash(exp, root, ml_brain):
    """The manifest is re-sealed to the tampered file, so only the artefact's own seal can catch it."""
    art = exp / "ml" / "models" / "researcher" / "net" / "v1.json"
    body = json.loads(art.read_text(encoding="utf-8"))
    body["normaliser"]["x_std"] = [9.0]
    art.write_text(json.dumps(body), encoding="utf-8")
    mp = root / "manifests" / f"{ml_brain}.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["artefact"]["file_sha256"] = hashlib.sha256(art.read_bytes()).hexdigest()
    m.pop("content_sha256")
    m["content_sha256"] = seal(m)
    mp.write_text(json.dumps(m), encoding="utf-8")
    res = load_brain(root, ml_brain)
    assert res["status"] == "refused" and res["rule"] == "R_MANIFEST"
    assert "internal content hash" in res["message"]


def test_rl_contract_mismatch_is_refused(root, rl_brain):
    uid, _ = rl_brain
    live = RegisteredContract(json.loads((root / "manifests" / f"{uid}.json")
                                         .read_text(encoding="utf-8"))["contract"])
    live.obs_dim = int(live.obs_dim) + 1                         # a different observation size
    res = load_brain(root, uid, env=live)
    assert res["status"] == "refused" and res["rule"] == "R_CONTRACT"
    assert "incompatible" in res["message"]


def test_nothing_is_written_by_loading(root, rl_brain):
    uid, env = rl_brain
    before = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    load_brain(root, uid, env=env)
    load_brain(root, "00000000-0000-4000-8000-000000000000")
    after = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    assert before == after


# ------------------------------------------------------------------ source is never modified
def test_source_artefact_and_manifest_are_unchanged_after_loading(exp, root, rl_brain):
    uid, env = rl_brain
    art = exp / "rl" / "run_src" / "ckpt_final.json"
    man = root / "manifests" / f"{uid}.json"
    art_before, man_before = art.read_bytes(), man.read_bytes()
    assert load_brain(root, uid, env=env)["status"] == "loaded"
    assert art.read_bytes() == art_before and man.read_bytes() == man_before
