"""Phase B script-mode run guard (M-B6.0). For SIM-class scripts: simulation is allowed, nothing else is.

``install(allowed_root, *more_roots)`` must be called before any project import that could write. It installs:

  * a Python audit hook (``sys.addaudithook``; it cannot be removed once installed) that refuses
      - opening any file for writing / appending / creating outside ``allowed_root``,
      - os.remove / unlink / rename / replace / rmdir / mkdir / shutil.rmtree / shutil.move outside it,
      - any sqlite3 connection;
  * trip-wires that raise BEFORE the action: ``torch.Tensor.backward``, ``torch.autograd.backward``,
    ``torch.optim.Optimizer.step`` (every subclass), ``playground.rl.checkpoint.save_checkpoint``;
  * ``sys.dont_write_bytecode = True`` (no __pycache__ writes into the repository).

Every refusal is recorded in ``GUARD.trips`` before raising, so a swallowed refusal is still visible; the calibration
script writes the trip list into its run log and fails the run if it is non-empty.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


class RunGuardRefused(PermissionError):
    pass


class _Guard:
    def __init__(self):
        self.root: Path | None = None
        self.roots: list[Path] = []
        self.trips: list[str] = []
        self.installed = False

    def _inside(self, path) -> bool:
        try:
            p = Path(os.fsdecode(path)).resolve()
        except (TypeError, ValueError, OSError):
            return False
        return any(p == r or r in p.parents for r in self.roots)

    def refuse(self, what: str):
        self.trips.append(what)
        raise RunGuardRefused(f"run guard: {what}")


GUARD = _Guard()
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_PATH_EVENTS = {"os.remove", "os.rename", "os.replace", "os.rmdir", "os.mkdir", "shutil.rmtree", "shutil.move",
                "os.truncate", "os.chmod", "os.link", "os.symlink"}


def _hook(event, args):
    g = GUARD
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        if path is None or isinstance(path, int):
            return
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                  (isinstance(flags, int) and flags & _WRITE_FLAGS)
        if writing and not g._inside(path):
            g.refuse(f"write outside the allowed folder: {path} ({mode or flags})")
    elif event in _PATH_EVENTS:
        for p in args[:2]:
            if isinstance(p, (str, bytes, os.PathLike)) and not g._inside(p):
                g.refuse(f"{event} outside the allowed folder: {p}")
    elif event == "sqlite3.connect":
        g.refuse("sqlite3 connection")


def _wire(kind):
    def _blocked(*_a, **_k):
        GUARD.refuse(f"{kind} (SIM class: no training, no checkpoints)")
    _blocked.__pb_run_guard__ = kind
    return _blocked


def _patch_training():
    import torch
    torch.Tensor.backward = _wire("torch.Tensor.backward")
    torch.autograd.backward = _wire("torch.autograd.backward")
    stack = [torch.optim.Optimizer]
    while stack:
        c = stack.pop()
        stack.extend(c.__subclasses__())
        if "step" in c.__dict__:
            c.step = _wire("torch.optim.Optimizer.step")
    from playground.rl import checkpoint
    orig, wire = checkpoint.save_checkpoint, _wire("save_checkpoint")
    for mod in list(sys.modules.values()):
        d = getattr(mod, "__dict__", None) or {}
        for name, val in list(d.items()):
            if val is orig:
                setattr(mod, name, wire)


def install(allowed_root, *more_roots) -> _Guard:
    """Writes are allowed only inside ``allowed_root`` and any ``more_roots`` (each must already exist)."""
    if GUARD.installed:
        raise RuntimeError("run guard already installed")
    sys.dont_write_bytecode = True
    GUARD.root = Path(allowed_root).resolve()
    GUARD.roots = [Path(r).resolve() for r in (allowed_root, *more_roots)]
    sys.addaudithook(_hook)
    _patch_training()
    GUARD.installed = True
    return GUARD


def rebind_checkpoint_wires():
    """Re-apply the save_checkpoint wire to modules imported after install()."""
    _patch_training()
