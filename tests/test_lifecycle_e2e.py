"""Phase A: complete fresh-brain lifecycles through the real entry points, and refusals with no side effects.

    fresh -> resume -> fork -> transfer -> resume child

is run through the Python lifecycle API, the CLI (scripts/rl_ppo.py) and the dashboard routes (dry run, then
the real call), on the test-only zero-target ladder (explicit fixture); no production ladder is used and S1
stays closed. Each step checks the curriculum identity written into the new checkpoint.

NO TRAINING, NO SIMULATION: the explicit `no_training` fixture (tests/conftest.py) replaces rollout
collection with a synthetic all-zero buffer and the PPO update with a recorded no-op, and arms trip-wires on
LocoEnv.reset/step and PhysicsWorld.step/_step. PhysicsWorld's construction-time 0.6 s settle is skipped, so
building an env simulates nothing; the env's contract comes from the compiled model. The real PPOTrainer
lifecycle, checkpointing, registry, lineage and policy decisions all still run. No gradient is ever computed:
the only weight change is the fixture's fixed nudge (needed by the real R_NO_WEIGHT_CHANGE rule).

A transfer needs a contract change, so every chain transfers from a contract-v3 lineage to the live v4
humanoid, then resumes the child on v4. The CLI and the dashboard can only train on the live v4 contract, so
their v3 segment (where needed) is created through the Python API, which accepts any live environment.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from _curriculum_testing import (
    ZERO_TARGET_LADDER_ID,
    identity,
    rewrite_identity,
    tree_snapshot,
    write_legacy_checkpoint,
)
from conftest import NO_TRAINING_NUDGE, SimulationAttempted
from fastapi.testclient import TestClient

from playground.brains import register_brain
from playground.brains.resume import continue_fork_rl_brain, resume_rl_brain
from playground.brains.transfer_fork import transfer_rl_brain
from playground.dashboard.server import create_app
from playground.rl import continuation_policy as cp
from playground.rl.checkpoint import save_checkpoint
from playground.rl.curriculum import Curriculum
from playground.rl.env import LocoEnv
from playground.rl.ppo import Critic, PPOConfig, PPOError, PPOTrainer, TanhGaussianActor

# Phase A: explicit test-only ladder; no training and no simulation (see module docstring)
pytestmark = pytest.mark.usefixtures("test_only_ladder", "no_training")

ROLL = 128


def _env4():
    return LocoEnv(cfg={"agent_body": {"type": "humanoid"}, "rl": {"max_episode_steps": 200}})


def _env3():
    return LocoEnv(cfg={"agent_body": {"type": "humanoid"}, "rl": {"max_episode_steps": 200, "contract_version": 3}})


def _fresh(exp, env, run, seed=7):
    """A fresh brain from the real trainer lifecycle (no_training: synthetic rollouts, no weight update),
    saved with its identity."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg = PPOConfig(rollout_steps=ROLL, epochs=1, minibatch=64, gamma=0.9, gae_lambda=0.9, lr=3e-4)
    actor = TanhGaussianActor(env.obs_dim, env.action_dim, seed=seed)
    critic = Critic(env.obs_dim, seed=seed)
    cur = Curriculum(env, stages=list(cp.resolve_ladder(ZERO_TARGET_LADDER_ID).stages))
    trainer = PPOTrainer(env, actor, critic, cfg, seed=seed, total_steps=ROLL, curriculum=cur)
    trainer.train()
    path = exp / "rl" / run / "ckpt_final.json"
    save_checkpoint(path, actor=actor, critic=critic, optimizer_actor=trainer.opt_a,
                    optimizer_critic=trainer.opt_c, env=env, cfg_dict=cfg.as_dict(), seed=seed,
                    trainer_state=trainer.rng_state(),
                    extra_meta={"run": run, "stage": cur.stage.id, "stage_ladder": ZERO_TARGET_LADDER_ID,
                                "curriculum": {"index": cur.index, "stage_id": cur.stage.id},
                                "training_steps": trainer.total_valid_steps},
                    curriculum_identity=identity(ZERO_TARGET_LADDER_ID, cur.index))
    return path


def _register(root, exp, path, brain_id):
    res = register_brain(root, path.relative_to(exp).as_posix(), brain_type="rl_checkpoint", brain_id=brain_id)
    assert res["status"] == "registered", res
    return res["brain_uid"]


def _identity_of(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["meta"][cp.IDENTITY_KEY]


def _assert_identity(path, *, index=0, gated=False):
    rec = _identity_of(path)
    assert cp.validate_identity(rec) == [] and cp.check_identity(rec) == []
    assert rec["ladder_id"] == ZERO_TARGET_LADDER_ID and rec["stage_index"] == index
    assert bool(rec["gate_evidence"]["mastered"] or rec["gate_evidence"]["decisions"]) is gated
    return rec


@pytest.fixture
def exp(tmp_path):
    e = tmp_path / "experiments"
    (e / "brains").mkdir(parents=True)
    return e


@pytest.fixture
def root(exp):
    return exp / "brains"


# ===================================================================== 1. the Python lifecycle API
def _weights(path) -> tuple:
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    return body["actor"], body["critic"]


def test_no_training_fixture_blocks_simulation_and_updates(no_training):
    """The double is armed: building envs simulated nothing (settle skipped), stepping or resetting any env
    raises, and nothing was collected or updated."""
    env = _env4()
    assert _env3().obs_dim != env.obs_dim                 # contracts come from construction alone
    for call in (env.reset, lambda: env.step(None), lambda: env.world.step(), lambda: env.world._step()):
        with pytest.raises(SimulationAttempted):
            call()
    assert no_training["construction_settle_skipped"] > 0       # the settle was there, and was skipped
    assert no_training["collect_rollout"] == 0 and no_training["ppo_update"] == 0


def test_python_api_fresh_resume_fork_transfer_resume_child(exp, root, no_training):
    env3, env4 = _env3(), _env4()
    src = _fresh(exp, env3, "py_fresh")
    _assert_identity(src)
    uid0 = _register(root, exp, src, "py_fresh")
    updates_before = no_training["ppo_update"]

    r1 = resume_rl_brain(root, uid0, env=env3, out_dir=exp / "rl" / "py_resumed", additional_steps=ROLL,
                         new_brain_id="py_resumed")
    assert r1["status"] == "resumed", r1
    _assert_identity(r1["checkpoint"])
    # the trainer loop ran on synthetic rollouts; nothing learned: the critic is byte-identical and exactly one
    # actor tensor moved, by exactly (updates in the resume) x the fixture's fixed nudge
    n = no_training["ppo_update"] - updates_before
    assert n >= 1 and no_training["ppo_update"] == no_training["collect_rollout"]
    (a0, c0), (a1, c1) = _weights(src), _weights(r1["checkpoint"])
    assert c1 == c0 and a1.keys() == a0.keys()
    moved = {k: np.asarray(a1[k]) - np.asarray(a0[k]) for k in a0 if a1[k] != a0[k]}
    assert len(moved) == 1, sorted(moved)
    assert np.allclose(next(iter(moved.values())), n * NO_TRAINING_NUDGE, atol=1e-6)

    r2 = continue_fork_rl_brain(root, r1["brain_uid"], env=env3, out_dir=exp / "rl" / "py_forked",
                                additional_steps=ROLL, new_brain_id="py_forked", fork_seed=5)
    assert r2["status"] == "forked", r2
    _assert_identity(r2["checkpoint"])
    assert r2["lineage_id"] != r1["lineage_id"]

    r3 = transfer_rl_brain(root, r2["brain_uid"], target_env=env4, target_agent="humanoid",
                           out_dir=exp / "rl" / "py_child", new_brain_id="py_child")
    assert r3["status"] == "transferred" and r3["compatibility"] == "prefix_subset", r3
    child = exp / "rl" / "py_child" / "ckpt_transferred.json"
    _assert_identity(child)                                  # a port: stage 0, no gate evidence

    r4 = resume_rl_brain(root, r3["brain_uid"], env=env4, out_dir=exp / "rl" / "py_child_resumed",
                         additional_steps=ROLL, new_brain_id="py_child_resumed")
    assert r4["status"] == "resumed", r4
    _assert_identity(r4["checkpoint"])
    assert r4["parent_brain_uid"] == r3["brain_uid"]


# ===================================================================== 2. the CLI
def _cli():
    path = Path(__file__).resolve().parents[1] / "scripts" / "rl_ppo.py"
    spec = importlib.util.spec_from_file_location("rl_ppo_cli_e2e", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ns(name, out, **kw):
    return argparse.Namespace(name=name, out=str(out), steps=kw.get("steps", ROLL), seed=11,
                              rollout_steps=ROLL, ent_coef=None, lr=None, stage_budget=None,
                              resume=kw.get("resume"), fork_from=kw.get("fork_from"),
                              operation=kw.get("operation"), stages=kw.get("stages"), register=None)


def test_cli_fresh_resume_fork_transfer_resume_child(tmp_path, exp):
    cli = _cli()
    fresh = tmp_path / "cli_fresh"
    cli.cmd_train(_ns("cli_fresh", fresh, stages=ZERO_TARGET_LADDER_ID))
    _assert_identity(fresh / "ckpt_final.json")

    cli.cmd_train(_ns("cli_fresh", fresh, operation="resume", resume=str(fresh / "ckpt_final.json"),
                      steps=2 * ROLL))
    meta = json.loads((fresh / "ckpt_final.json").read_text(encoding="utf-8"))["meta"]
    assert meta["operation"] == "resume" and meta["training_steps"] == 2 * ROLL
    _assert_identity(fresh / "ckpt_final.json")

    fork = tmp_path / "cli_fork"
    cli.cmd_train(_ns("cli_fork", fork, operation="continue_fork", fork_from=str(fresh / "ckpt_final.json"),
                      steps=3 * ROLL))
    _assert_identity(fork / "ckpt_final.json")

    v3_parent = _fresh(exp, _env3(), "cli_v3_parent")          # the CLI trains only on the live v4 contract
    child = tmp_path / "cli_child"
    cli.cmd_train(_ns("cli_child", child, operation="transfer_fork", fork_from=str(v3_parent)))
    meta = json.loads((child / "ckpt_final.json").read_text(encoding="utf-8"))["meta"]
    assert meta["operation"] == "transfer_fork" and meta["run_parent"]["round_trip"]["passed"]
    _assert_identity(child / "ckpt_final.json")

    cli.cmd_train(_ns("cli_child", child, operation="resume", resume=str(child / "ckpt_final.json"),
                      steps=4 * ROLL))
    _assert_identity(child / "ckpt_final.json")
    assert json.loads((child / "ckpt_final.json").read_text(encoding="utf-8"))["meta"]["operation"] == "resume"


# ===================================================================== 3. the dashboard (dry run, then real)
@pytest.fixture
def client(cfg, db, exp):
    cfg["database"] = str(exp / "playground.db")
    return TestClient(create_app(cfg, db))


def _dry_then_real(client, exp, url, body):
    """The dry run must predict acceptance, write nothing, and the real call must then succeed."""
    before = tree_snapshot(exp)
    dry = client.post(url, json={**body, "dry_run": True})
    assert dry.status_code == 200, dry.text
    assert dry.json()["status"] == "accepted" and dry.json()["written"] == []
    assert tree_snapshot(exp) == before
    real = client.post(url, json={**body, "dry_run": False})
    assert real.status_code == 200, real.text
    return real.json()["result"]


def test_dashboard_fresh_resume_fork_transfer_resume_child(client, exp, root):
    uid0 = _register(root, exp, _fresh(exp, _env4(), "ui_fresh"), "ui_fresh")
    resumed = _dry_then_real(client, exp, f"/api/brains/{uid0}/resume", {
        "additional_steps": ROLL, "new_brain_id": "ui_resumed", "out_dir": str(exp / "rl" / "ui_resumed")})
    assert resumed["status"] == "resumed"
    _assert_identity(resumed["checkpoint"])
    forked = _dry_then_real(client, exp, f"/api/brains/{resumed['brain_uid']}/fork", {
        "additional_steps": ROLL, "new_brain_id": "ui_forked", "out_dir": str(exp / "rl" / "ui_forked")})
    assert forked["status"] == "forked"
    _assert_identity(forked["checkpoint"])

    # the dashboard's only transfer target is the live v4 humanoid: the source lineage is contract v3
    uid3 = _register(root, exp, _fresh(exp, _env3(), "ui_v3"), "ui_v3")
    child = _dry_then_real(client, exp, f"/api/brains/{uid3}/transfer", {
        "target_agent": "humanoid", "new_brain_id": "ui_child", "out_dir": str(exp / "rl" / "ui_child")})
    assert child["status"] == "transferred"
    _assert_identity(exp / "rl" / "ui_child" / "ckpt_transferred.json")
    child_resumed = _dry_then_real(client, exp, f"/api/brains/{child['brain_uid']}/resume", {
        "additional_steps": ROLL, "new_brain_id": "ui_child_resumed",
        "out_dir": str(exp / "rl" / "ui_child_resumed")})
    assert child_resumed["status"] == "resumed"
    _assert_identity(child_resumed["checkpoint"])


# ===================================================================== 4. refusals at every entry point, no side effects
DAMAGE = {
    "legacy": (lambda p: write_legacy_checkpoint(p), cp.R_LEGACY_UNSUPPORTED),
    "version": (lambda p: rewrite_identity(p, ladder_fingerprint="0" * 64), cp.R_CURRICULUM_VERSION),
    "stage": (lambda p: rewrite_identity(p, stage_id="not_a_stage"), cp.R_STAGE_MISMATCH),
}


@pytest.mark.parametrize("damage", sorted(DAMAGE))
def test_a_damaged_source_is_refused_at_every_entry_point_with_no_side_effects(damage, tmp_path, client, exp, root):
    apply, rule = DAMAGE[damage]
    env4 = _env4()
    src = _fresh(exp, env4, "damaged_src")
    apply(src)
    uid = _register(root, exp, src, "damaged_src")
    cli = _cli()
    before_exp, before_tmp = tree_snapshot(exp), sorted(p.name for p in tmp_path.iterdir())

    # Python lifecycle
    for res in (
        resume_rl_brain(root, uid, env=env4, out_dir=exp / "rl" / "o1", additional_steps=ROLL, new_brain_id="o1"),
        continue_fork_rl_brain(root, uid, env=env4, out_dir=exp / "rl" / "o2", additional_steps=ROLL,
                               new_brain_id="o2"),
        transfer_rl_brain(root, uid, target_env=env4, target_agent="humanoid", out_dir=exp / "rl" / "o3",
                          new_brain_id="o3"),
    ):
        assert res["status"] == "refused" and res["rule"] == rule, res
        assert res["written"] == []
    # dashboard: dry run and real call alike
    for route, body in (("resume", {"additional_steps": ROLL}), ("fork", {"additional_steps": ROLL}),
                        ("transfer", {"target_agent": "humanoid"})):
        for dry in (True, False):
            resp = client.post(f"/api/brains/{uid}/{route}", json={
                **body, "dry_run": dry, "new_brain_id": "o4", "out_dir": str(exp / "rl" / "o4")})
            assert resp.status_code == 409 and resp.json()["detail"]["rule"] == rule, (route, dry, resp.text)
    # CLI: resume (same run), continue_fork and transfer_fork
    for ns in (_ns("damaged_src", src.parent, operation="resume", resume=str(src), steps=2 * ROLL),
               _ns("c2", tmp_path / "c2", operation="continue_fork", fork_from=str(src), steps=2 * ROLL),
               _ns("c3", tmp_path / "c3", operation="transfer_fork", fork_from=str(src))):
        with pytest.raises(PPOError, match=rule):
            cli.cmd_train(ns)

    assert tree_snapshot(exp) == before_exp                  # no folder, file, registration or lineage entry
    assert sorted(p.name for p in tmp_path.iterdir()) == before_tmp
