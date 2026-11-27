"""Phase B execution guard (ER-2): an opt-in pytest plugin for CODE-class test runs.

Load it explicitly:  python -m pytest -p tests.phase_b_guard <named test files>

It is NOT loaded by conftest, so env-dependent (SIM-class) tests elsewhere in the suite behave exactly as before.
While active, each of the following RECORDS the current test node id and then raises ``PhaseBGuardTripped``
*before* the action happens:

  * MuJoCo model loading   mujoco.MjModel.from_xml_string / from_xml_path / from_binary_path
  * physics stepping       mujoco.mj_step
  * env construction       playground.world.physics.PhysicsWorld(...) and playground.rl.env.LocoEnv(...)
  * gradient computation   torch.Tensor.backward, torch.autograd.backward
  * optimiser updates      torch.optim.Optimizer.step (and every subclass that overrides it)
  * checkpoint writing     playground.rl.checkpoint.save_checkpoint (including names already bound by
                           ``from ... import save_checkpoint``)

Recording happens before raising, so a trip that test code swallows is still recorded. Any recorded trip makes the
session fail (exit status 1). ``PHASE_B_GUARD_OUT=<path>`` writes the record as JSON.
"""
from __future__ import annotations

import json
import os
import sys
import threading

import pytest

_current = {"nodeid": "<collection/session>"}
_hits: dict[str, set] = {}
_lock = threading.Lock()
_originals: dict[str, object] = {}
ACTIVE = False


class PhaseBGuardTripped(AssertionError):
    """Raised when a CODE-class test attempts simulation, training or checkpoint writing."""


def _record(kind: str) -> None:
    with _lock:
        _hits.setdefault(_current["nodeid"], set()).add(kind)


def _wire(kind: str):
    def _blocked(*_a, **_kw):
        _record(kind)
        raise PhaseBGuardTripped(f"{kind} blocked by the Phase B guard (CODE class: no simulation, no training)")
    _blocked.__phase_b_guard__ = kind
    return _blocked


def _all_subclasses(cls):
    out, stack = [], [cls]
    while stack:
        c = stack.pop()
        for s in c.__subclasses__():
            out.append(s)
            stack.append(s)
    return out


def _patch_optimizers() -> None:
    import torch
    wire = _wire("torch.optim.Optimizer.step")
    for cls in [torch.optim.Optimizer, *_all_subclasses(torch.optim.Optimizer)]:
        if "step" in cls.__dict__ and not getattr(cls.__dict__["step"], "__phase_b_guard__", None):
            cls.step = wire


def _rebind_save_checkpoint() -> None:
    orig = _originals.get("save_checkpoint")
    if orig is None:
        return
    wire = _wire("save_checkpoint")
    for mod in list(sys.modules.values()):
        d = getattr(mod, "__dict__", None)
        if not d:
            continue
        for name, val in list(d.items()):
            if val is orig:
                setattr(mod, name, wire)


def install() -> None:
    global ACTIVE
    import mujoco
    import torch
    for name in ("from_xml_string", "from_xml_path", "from_binary_path"):
        setattr(mujoco.MjModel, name, staticmethod(_wire(f"mujoco.MjModel.{name}")))
    mujoco.mj_step = _wire("mujoco.mj_step")
    torch.Tensor.backward = _wire("torch.Tensor.backward")
    torch.autograd.backward = _wire("torch.autograd.backward")
    _patch_optimizers()
    from playground.world import physics
    physics.PhysicsWorld.__init__ = _wire("PhysicsWorld construction")
    from playground.rl import env as rl_env
    rl_env.LocoEnv.__init__ = _wire("LocoEnv construction")
    from playground.rl import checkpoint
    _originals["save_checkpoint"] = checkpoint.save_checkpoint
    _rebind_save_checkpoint()
    ACTIVE = True


def pytest_configure(config):
    install()
    config.addinivalue_line("markers", "phase_b_guard_selftest: guard self-test (needs the guard active)")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    _current["nodeid"] = item.nodeid
    _patch_optimizers()           # optimiser subclasses defined after start-up
    _rebind_save_checkpoint()     # modules imported after start-up that bound save_checkpoint by name
    yield
    _current["nodeid"] = "<between tests>"
    _flush()


def pytest_sessionfinish(session, exitstatus):
    _flush()
    if _hits and not _selftest_only():
        session.exitstatus = 1


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    rec = {k: sorted(v) for k, v in sorted(_hits.items())}
    terminalreporter.write_line(f"phase_b_guard: active={ACTIVE} trips={json.dumps(rec)}")


def _selftest_only() -> bool:
    """Trips recorded only by the guard's own self-test (which asserts them) do not fail the session."""
    return all(k.split("::")[0].endswith("test_phase_b_guard.py") for k in _hits)


def _flush() -> None:
    out = os.environ.get("PHASE_B_GUARD_OUT")
    if out:
        with _lock:
            snap = {k: sorted(v) for k, v in sorted(_hits.items())}
        with open(out, "w", encoding="utf-8") as f:
            json.dump(snap, f, indent=1)
