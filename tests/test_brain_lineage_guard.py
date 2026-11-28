"""Gated lineages: the pure helper, then the complete Python-lifecycle and CLI behaviour (Phase A).

Gate, curriculum and retention state is carried in the trainer state (the checkpoint's `rng` section) and,
since Phase A, in the checkpoint's curriculum identity. Continuing it through a route that cannot attach
capability gates would drop that state silently, so the continuation policy refuses it (R_GATED_LINEAGE)
before any training, output folder or write.

Three layers are tested separately, as the Phase A spec requires:
  1. `gated_lineage_reason`   the pure helper over (meta, trainer state) dicts; it decides nothing alone
  2. the Python lifecycle     resume_rl_brain / continue_fork_rl_brain, real registered checkpoints
  3. the complete CLI         scripts/rl_ppo.py cmd_train, real checkpoints, real argument namespaces
Synthetic tmp_path artefacts only; the source is on the test-only zero-target ladder, so the gated-lineage
rule is the only rule that can fire.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from playground.brains import BrainRegistry, register_brain
from playground.brains.resume import (GATED_ORIGIN, continue_fork_rl_brain, gated_lineage_reason,
                                      resume_rl_brain)
from playground.rl import continuation_policy as cp
from playground.rl.checkpoint import save_checkpoint
from playground.rl.curriculum import Curriculum, M7_S1_STAGES
from playground.rl.ppo import Critic, PPOConfig, PPOError, PPOTrainer, TanhGaussianActor

from _curriculum_testing import ZERO_TARGET_LADDER_ID, identity
from test_brain_load import _env

pytestmark = pytest.mark.usefixtures("test_only_ladder")   # Phase A: explicit test-only ladder

ROLL = 128


# ----------------------------------------------------------------- the shared rule (pure dicts)
def test_ungated_checkpoint_is_not_gated():
    state = {"_gated": False, "_mastered": [], "_next_gate_at": 0, "_rehearsal": {"every": 0}}
    assert gated_lineage_reason({"curriculum": {"stage_id": "stand"}}, state) is None


def test_pre_flag_ungated_checkpoint_is_not_gated():
    # checkpoints written before the gate flag existed carry none of the gate keys
    assert gated_lineage_reason({}, {"total_valid_steps": 10}) is None
    assert gated_lineage_reason(None, None) is None


@pytest.mark.parametrize("meta,state,expect", [
    ({"curriculum": {"stage_id": "m7_s1_reach"}}, {}, "S1 limb lineage"),
    ({"stage": "m7_s1_stand"}, {}, "S1 limb lineage"),
    ({"origin": GATED_ORIGIN}, {}, "capability-gated checkpoint"),
    ({}, {"_gated": True}, "trained with a capability gate"),
    ({}, {"_mastered": [{"stage_id": "stand"}]}, "mastered stages"),
    ({}, {"_next_gate_at": 500}, "pending capability-gate decision"),
    ({}, {"_rehearsal": {"every": 4}}, "rehearsal"),
])
def test_each_gate_signal_marks_the_lineage(meta, state, expect):
    reason = gated_lineage_reason(meta, state)
    assert reason is not None and expect in reason


# ----------------------------------------------------------------- 2. the Python lifecycle
def _gated_checkpoint(exp, env, run="run_gated"):
    """A real one-iteration checkpoint on the test-only ladder whose trainer state records a
    capability-gated run (the `_gated` flag): the only refusal it can earn is R_GATED_LINEAGE."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(7)
    cfg = PPOConfig(rollout_steps=ROLL, epochs=1, minibatch=64, gamma=0.9, gae_lambda=0.9, lr=3e-4)
    actor = TanhGaussianActor(env.obs_dim, env.action_dim, seed=7)
    critic = Critic(env.obs_dim, seed=7)
    cur = Curriculum(env, stages=list(cp.resolve_ladder(ZERO_TARGET_LADDER_ID).stages))
    trainer = PPOTrainer(env, actor, critic, cfg, seed=7, total_steps=ROLL, curriculum=cur)
    trainer.train()
    state = {**trainer.rng_state(), "_gated": True}
    path = exp / "rl" / run / "ckpt_final.json"
    save_checkpoint(path, actor=actor, critic=critic, optimizer_actor=trainer.opt_a,
                    optimizer_critic=trainer.opt_c, env=env, cfg_dict=cfg.as_dict(), seed=7,
                    trainer_state=state,
                    extra_meta={"run": run, "stage": cur.stage.id,
                                "curriculum": {"index": cur.index, "stage_id": cur.stage.id},
                                "stage_ladder": ZERO_TARGET_LADDER_ID,
                                "training_steps": trainer.total_valid_steps},
                    curriculum_identity=identity(ZERO_TARGET_LADDER_ID, cur.index))
    return path


def test_the_m7_s1_ladder_refuses_an_ungated_trainer():
    """The trainer backstop: budget-only progression on the production S1 ladder is refused outright."""
    env = _env()
    cfg = PPOConfig(rollout_steps=ROLL, epochs=1, minibatch=64)
    with pytest.raises(PPOError, match="R_GATES_REQUIRED"):
        PPOTrainer(env, TanhGaussianActor(env.obs_dim, env.action_dim, seed=1), Critic(env.obs_dim, seed=1),
                   cfg, seed=1, total_steps=ROLL, curriculum=Curriculum(env, stages=list(M7_S1_STAGES)))


@pytest.fixture
def gated_parent(tmp_path):
    exp = tmp_path / "experiments"
    root = exp / "brains"
    root.mkdir(parents=True)
    env = _env()
    _gated_checkpoint(exp, env)
    res = register_brain(root, "rl/run_gated/ckpt_final.json", brain_type="rl_checkpoint", brain_id="gated_src")
    assert res["status"] == "registered", res
    return exp, root, res["brain_uid"], env


def test_resume_of_a_gated_lineage_is_refused_before_any_write(gated_parent):
    exp, root, uid, env = gated_parent
    out = exp / "rl" / "run_resume"
    res = resume_rl_brain(root, uid, env=env, out_dir=out, additional_steps=ROLL, new_brain_id="resume_gated")
    assert res["status"] == "refused" and res["rule"] == cp.R_GATED_LINEAGE, res
    assert [d["rule"] for d in res["policy"]["details"]] == [cp.R_GATED_LINEAGE]
    assert res["written"] == []
    assert not out.exists()
    assert len(BrainRegistry(root).scan()) == 1          # nothing registered


def test_fork_of_a_gated_lineage_is_refused_before_any_write(gated_parent):
    exp, root, uid, env = gated_parent
    out = exp / "rl" / "run_fork"
    res = continue_fork_rl_brain(root, uid, env=env, out_dir=out, additional_steps=ROLL,
                                 new_brain_id="fork_gated", fork_seed=5)
    assert res["status"] == "refused" and res["rule"] == cp.R_GATED_LINEAGE, res
    assert res["written"] == [] and not out.exists()
    assert len(BrainRegistry(root).scan()) == 1


def test_zero_step_fork_of_a_gated_lineage_is_also_refused(gated_parent):
    # the zero-step "source reference" path must not bypass the guard either
    exp, root, uid, env = gated_parent
    res = continue_fork_rl_brain(root, uid, env=env, out_dir=exp / "rl" / "run_ref", additional_steps=0,
                                 new_brain_id="ref_gated")
    assert res["status"] == "refused" and res["rule"] == cp.R_GATED_LINEAGE, res


# ----------------------------------------------------------------- 3. the complete CLI
def _cli():
    path = Path(__file__).resolve().parents[1] / "scripts" / "rl_ppo.py"
    spec = importlib.util.spec_from_file_location("rl_ppo_cli_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ns(name, out, **kw):
    return argparse.Namespace(name=name, out=str(out), steps=kw.get("steps", ROLL), seed=11,
                              rollout_steps=ROLL, ent_coef=None, lr=None, stage_budget=kw.get("stage_budget"),
                              resume=kw.get("resume"), fork_from=kw.get("fork_from"),
                              operation=kw.get("operation"), stages=kw.get("stages"), register=None)


def test_cli_refuses_fork_of_a_gated_checkpoint_before_creating_anything(tmp_path):
    src = _gated_checkpoint(tmp_path, _env())
    out = tmp_path / "cli_fork"
    with pytest.raises(PPOError, match="R_GATED_LINEAGE"):
        _cli().cmd_train(_ns("cli_fork", out, operation="continue_fork", fork_from=str(src)))
    assert not out.exists()


def test_cli_refuses_resume_of_a_gated_checkpoint_on_an_ungated_route(tmp_path):
    src = _gated_checkpoint(tmp_path, _env())
    before = sorted(p.name for p in src.parent.iterdir())
    with pytest.raises(PPOError, match="R_GATED_LINEAGE"):
        _cli().cmd_train(_ns("run_gated", src.parent, operation="resume", resume=str(src)))
    assert sorted(p.name for p in src.parent.iterdir()) == before      # the run folder gained nothing


def test_cli_transfer_fork_of_a_gated_checkpoint_is_refused(tmp_path):
    src = _gated_checkpoint(tmp_path, _env())
    out = tmp_path / "cli_tf"
    with pytest.raises(PPOError, match="R_GATED_LINEAGE"):
        _cli().cmd_train(_ns("cli_tf", out, operation="transfer_fork", fork_from=str(src)))
    assert not out.exists()


def test_cli_gated_resume_on_the_s1_ladder_is_blocked_only_by_the_s1_launch_flag():
    """The one gate-capable route (CLI resume on m7_s1) passes the gate and lineage rules; with S1 closed
    the launch block is its only refusal. S1 is NOT opened here."""
    meta = {cp.IDENTITY_KEY: identity("m7_s1", 1)}
    d = cp.decide("cli", "resume", source_meta=meta, source_trainer_state={"_gated": True})
    assert d.accepted is False
    assert [x["rule"] for x in d.details] == [cp.R_S1_LAUNCH_BLOCKED]
    fork = cp.decide("cli", "continue_fork", source_meta=meta, source_trainer_state={"_gated": True})
    assert [x["rule"] for x in fork.details] == [cp.R_S1_LAUNCH_BLOCKED, cp.R_GATES_REQUIRED,
                                                 cp.R_GATED_LINEAGE]


def test_cli_continues_an_ungated_test_ladder_checkpoint(tmp_path):
    """An ungated source on an ungated test ladder is accepted by the complete CLI (continue_fork)."""
    cli = _cli()
    parent = tmp_path / "parent"
    cli.cmd_train(_ns("parent", parent, stages=ZERO_TARGET_LADDER_ID))
    ck = parent / "ckpt_final.json"
    child = tmp_path / "child"
    cli.cmd_train(_ns("child", child, operation="continue_fork", fork_from=str(ck), steps=2 * ROLL))
    meta = json.loads((child / "ckpt_final.json").read_text(encoding="utf-8"))["meta"]
    assert meta[cp.IDENTITY_KEY]["ladder_id"] == ZERO_TARGET_LADDER_ID
    assert meta["operation"] == "continue_fork"


def test_the_gated_origin_constant_is_still_the_helper_signal():
    assert "capability-gated" in gated_lineage_reason({"origin": GATED_ORIGIN}, {})
