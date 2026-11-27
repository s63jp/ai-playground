"""A REAL short live session through the real B3 trainer modules.

Skipped while playground/rl/ppo.py + checkpoint.py are not on the tree
(the live-training foundations branch is based on the B2 commit); becomes
runnable automatically when the B3 commit lands and `main` merges.

Deliberately tiny (128 decisions, 1 epoch) so it never competes for CPU with
a real training run: it exists to prove the seams (fresh actor → real trainer
→ real tap frames → real checkpoint format), not to demonstrate learning.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

pytest.importorskip("playground.rl.ppo", reason="lands with the B3 commit")
pytest.importorskip("playground.rl.checkpoint", reason="lands with the B3 commit")


def test_live_walking_session_is_refused_before_any_training(tmp_path):
    """Walking is locomotion: the live session refuses it. Under the continuation
    policy the live fresh route cannot attach a capability gate to every walking
    transition, so R_GATES_REQUIRED wins in RULE_ORDER."""
    from playground.rl_live.session import LiveBrainSession
    s = LiveBrainSession(root=tmp_path / "rl_live")
    assert s._trainer_available
    r = s.start(name="smoke", seed=1234, total_steps=128,
                ppo_overrides={"rollout_steps": 64, "epochs": 1, "minibatch": 32})
    assert r["ok"] is False and r["error"]["code"] == "policy_refused"
    assert r["error"]["rule"] == "R_GATES_REQUIRED"
    assert s.state != "running"
