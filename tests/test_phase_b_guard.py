"""Self-test for the Phase B guard (tests/phase_b_guard.py). Runs only with the guard loaded:

    python -m pytest -p tests.phase_b_guard tests/test_phase_b_guard.py

Without the guard every test here is skipped, so this file can never load a model, step physics or train.
Modules are reached through sys.modules (already imported by conftest / the guard) rather than imported here.
"""
from __future__ import annotations

import sys

import pytest

guard = sys.modules.get("tests.phase_b_guard")
pytestmark = pytest.mark.skipif(guard is None or not guard.ACTIVE, reason="Phase B guard not loaded (-p tests.phase_b_guard)")


def _tripped(fn, kind):
    with pytest.raises(guard.PhaseBGuardTripped, match=kind):
        fn()


def test_model_loading_blocked():
    mj = sys.modules["mujoco"]
    _tripped(lambda: mj.MjModel.from_xml_string("<mujoco/>"), "from_xml_string")
    _tripped(lambda: mj.MjModel.from_xml_path("x.xml"), "from_xml_path")
    _tripped(lambda: mj.MjModel.from_binary_path("x.mjb"), "from_binary_path")


def test_mj_step_blocked():
    _tripped(lambda: sys.modules["mujoco"].mj_step(None, None), "mj_step")


def test_env_construction_blocked():
    _tripped(lambda: sys.modules["playground.world.physics"].PhysicsWorld({}), "PhysicsWorld")
    _tripped(lambda: sys.modules["playground.rl.env"].LocoEnv({}), "LocoEnv")


def test_backward_and_optimizer_step_blocked():
    import torch
    p = torch.zeros(2, requires_grad=True)
    _tripped(lambda: p.sum().backward(), "backward")
    _tripped(lambda: torch.autograd.backward([p.sum()]), "backward")
    for opt in (torch.optim.SGD([p], lr=0.1), torch.optim.Adam([p], lr=0.1), torch.optim.AdamW([p], lr=0.1)):
        _tripped(opt.step, "Optimizer.step")


def test_save_checkpoint_blocked_including_bound_names():
    from playground.rl import checkpoint
    from playground.rl.checkpoint import save_checkpoint
    _tripped(lambda: checkpoint.save_checkpoint("never_written.pt", actor=None, critic=None), "save_checkpoint")
    _tripped(lambda: save_checkpoint("never_written.pt", actor=None, critic=None), "save_checkpoint")
    for mod in list(sys.modules.values()):
        bound = getattr(mod, "save_checkpoint", None)
        if callable(bound) and getattr(mod, "__name__", "").startswith("playground"):
            assert getattr(bound, "__phase_b_guard__", None) == "save_checkpoint", mod.__name__


def test_trips_are_recorded():
    assert any("test_mj_step_blocked" in k for k in guard._hits)
