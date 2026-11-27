"""Shared fixtures. Every test works in its own temporary workspace: nothing touches experiments/."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from playground.config import load_config  # noqa: E402
from playground.interface import Environment  # noqa: E402
from playground.memory import MemoryStore  # noqa: E402
from playground.storage import Database  # noqa: E402
from playground.world.physics import PhysicsWorld  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    return load_config(overrides={"_root": str(tmp_path), "session": {"max_steps": 400}})


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "test.db")
    yield d
    d.close()


@pytest.fixture
def world(cfg):
    return PhysicsWorld(cfg)


@pytest.fixture
def make_env(cfg, db, tmp_path):
    counter = {"n": 0}

    def _make(agent_id: str = "agent_t", **kw) -> Environment:
        counter["n"] += 1
        mem = MemoryStore(tmp_path / "agents", agent_id, cfg, db=db)
        sid = db.create_session(agent_id=agent_id, mode=kw.pop("mode", "exploration"),
                                session_number=counter["n"], adapter="test")
        return Environment(cfg, db, mem, agent_id, sid, counter["n"], **kw)
    return _make


def goto(w: PhysicsWorld, x: float, y: float):
    p = w.agent_pos()
    d = np.array([x - p[0], y - p[1], 0.0])
    n = float(np.linalg.norm(d))
    if n > 0.01:
        return w.move(d / n, n)
    return None


@pytest.fixture
def walk():
    return goto


# ---- Phase A: explicitly requested test-only curriculum fixtures (no autouse) -------------------
# The production registry stays exactly {"m7_s1"} and rl.continuation_policy.TEST_LADDERS stays empty
# unless a test asks for one of these fixtures (directly, or via a module-level pytestmark). No training
# claim rests on any test ladder. See tests/_curriculum_testing.py.
from _curriculum_testing import (
    CAPABILITY_C1_TO_C5,
    LOCOMOTION_TEST_LADDER,
    TWO_STAGE_TEST_LADDER,
    ZERO_TEST_LADDER,
    register_test_ladder,
)


@pytest.fixture
def test_only_ladder(monkeypatch):
    """The single-stage zero-target test ladder 'zero_test' (no gates, no progression, not locomotion)."""
    return register_test_ladder(monkeypatch, ZERO_TEST_LADDER)


@pytest.fixture
def test_two_stage_ladder(monkeypatch):
    """Two zero-target test stages without gates: budget-driven transitions, test ladders only."""
    return register_test_ladder(monkeypatch, TWO_STAGE_TEST_LADDER)


@pytest.fixture
def test_locomotion_ladder(monkeypatch):
    """A test-only locomotion ladder: refused by the locomotion rule unless evidence is injected."""
    return register_test_ladder(monkeypatch, LOCOMOTION_TEST_LADDER)


@pytest.fixture
def injected_capability_evidence(monkeypatch):
    """Injects C1-C5 capability evidence for this test only (production evidence is always empty)."""
    from playground.rl import capability_gates
    monkeypatch.setattr(capability_gates, "capability_evidence", lambda: set(CAPABILITY_C1_TO_C5))
    return set(CAPABILITY_C1_TO_C5)


NO_TRAINING_NUDGE = 1e-3


class SimulationAttempted(AssertionError):
    """Raised by the no_training trip-wires: a test reached a real environment step or reset."""


@pytest.fixture
def no_training(monkeypatch):
    """Explicitly requested: run the REAL PPOTrainer lifecycle with no training and no simulation.

    * ppo.collect_rollout -> a synthetic, all-zero RolloutBuffer of `rollout_steps` rows; the env is never
      reset or stepped.
    * ppo.ppo_update -> recorded; no gradient step. It adds a fixed NO_TRAINING_NUDGE to the actor's first
      parameter tensor (so the real R_NO_WEIGHT_CHANGE registration rule is satisfied); the critic and the
      optimizer moments are never changed.
    * PhysicsWorld's construction-time settle (0.6 s of _step) is skipped, so building an env simulates
      nothing; the env's contract comes from the compiled model, not the settled pose.
    * Trip-wires: LocoEnv.reset / LocoEnv.step / PhysicsWorld.step / PhysicsWorld._step (outside __init__)
      raise SimulationAttempted, so any other path that would simulate fails loudly instead of running.

    Everything else stays real: trainer construction (both policy backstops), the iteration loop and step
    accounting, checkpoint writing, registration, lineage and curriculum identity. Returns a call record.
    """
    from playground.rl import env as rl_env
    from playground.rl import ppo

    calls = {"collect_rollout": 0, "ppo_update": 0}

    def fake_collect_rollout(env, actor, critic, n_steps, seed, episode_counter=None, *a, **kw):
        calls["collect_rollout"] += 1
        buf = ppo.RolloutBuffer(obs_dim=env.obs_dim, action_dim=env.action_dim)
        zo, za = np.zeros(env.obs_dim, np.float32), np.zeros(env.action_dim, np.float32)
        for _ in range(int(n_steps)):
            buf.add(zo, zo, za, za, 0.0, 0.0, 0.0, False, False)
        return buf

    def fake_ppo_update(actor, critic, buffer, cfg, **kw):
        # Not learning: no gradient, no data, no env. A fixed +NUDGE on the actor's first parameter tensor
        # only, so the lifecycle's real R_NO_WEIGHT_CHANGE rule still sees a changed brain to register.
        # Critic and optimizer state are never touched.
        calls["ppo_update"] += 1
        torch = actor.torch
        with torch.no_grad():
            next(iter(actor.parameters())).add_(NO_TRAINING_NUDGE)
        return {}

    def trip(name):
        def _raise(*a, **kw):
            raise SimulationAttempted(f"{name} called under no_training")
        return _raise

    monkeypatch.setattr(ppo, "collect_rollout", fake_collect_rollout)
    monkeypatch.setattr(ppo, "ppo_update", fake_ppo_update)
    # PhysicsWorld.__init__ runs a 0.6 s settle through _step() -> mujoco.mj_step: constructing any env is
    # itself a short simulation. Skip _step ONLY inside __init__ (no simulated time passes; mj_forward still
    # computes kinematics, which never advances time) and trip it everywhere else.
    calls["construction_settle_skipped"] = 0
    orig_init = PhysicsWorld.__init__

    def init_without_settle(self, *a, **kw):
        self._no_training_constructing = True
        try:
            orig_init(self, *a, **kw)
        finally:
            self._no_training_constructing = False

    def guarded_inner_step(self, *a, **kw):
        if getattr(self, "_no_training_constructing", False):
            calls["construction_settle_skipped"] += 1
            return
        raise SimulationAttempted("PhysicsWorld._step called under no_training")

    monkeypatch.setattr(PhysicsWorld, "__init__", init_without_settle)
    monkeypatch.setattr(PhysicsWorld, "_step", guarded_inner_step)
    monkeypatch.setattr(rl_env.LocoEnv, "reset", trip("LocoEnv.reset"))
    monkeypatch.setattr(rl_env.LocoEnv, "step", trip("LocoEnv.step"))
    monkeypatch.setattr(PhysicsWorld, "step", trip("PhysicsWorld.step"))
    return calls


@pytest.fixture
def live_test_objectives(monkeypatch, test_two_stage_ladder, test_locomotion_ladder):
    """Test-only live objectives bound to the test ladders: 'test_two_stage' (not locomotion) and
    'test_locomotion' (locomotion). They exist only inside the requesting test."""
    from playground.rl_live import session as live
    monkeypatch.setitem(live.OBJECTIVES, "test_two_stage", {
        "label": "TEST two-stage", "stage_budgets": {"standing": 30}, "env_overrides": {},
        "s1": False, "limb_stage_id": None, "ladder_id": test_two_stage_ladder.id})
    monkeypatch.setitem(live.OBJECTIVES, "test_locomotion", {
        "label": "TEST locomotion", "stage_budgets": {}, "env_overrides": {},
        "s1": False, "limb_stage_id": None, "ladder_id": test_locomotion_ladder.id})
    return ("test_two_stage", "test_locomotion")
