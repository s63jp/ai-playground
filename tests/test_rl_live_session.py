"""The live session state machine, driven by injected fakes (torch-free).

The fakes exercise the session's contract with the trainer: pause/stop ride a
`should_stop` callback exactly like the real PPOTrainer's; checkpoints go
through an injected saver exactly like the real B3 saver.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from playground.rl_live import interop
from playground.rl_live.session import LiveBrainSession, trainer_steps


# ------------------------------------------------------------------- fakes
class FakeTrainer:
    def __init__(self, target, on_iteration, should_stop):
        self.total_valid_steps = 0
        self.iteration = 0
        self._target = target
        self.on_iteration = on_iteration
        self.should_stop = should_stop
        self.train_calls = 0

    def train(self):
        self.train_calls += 1
        while self.total_valid_steps < self._target:
            if self.should_stop():
                return {"stopped": True, "reason": "should_stop"}
            time.sleep(0.01)
            self.iteration += 1
            self.total_valid_steps += 10
            stage = "standing" if self.total_valid_steps <= 30 else "controlled"
            self.on_iteration({
                "iteration": self.iteration,
                "total_valid_steps": self.total_valid_steps,
                "stage": stage,
                "stage_transition_to": ("controlled" if stage == "controlled"
                                        and self.iteration == 4 else None),
                "sigma": 0.99, "mean_reward": 1.5,
                "roll_net_displacement_mean": 0.5,
                "roll_upright_fraction_mean": 1.0,
            })
        return {"stopped": False}

    def rng_state(self):
        return {"total_valid_steps": self.total_valid_steps}


def fake_saver(path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fake": True, "kwargs": str(sorted(kwargs))}),
                    encoding="utf-8")
    return {"path": str(path), "content_sha256": "x" * 64,
            "bytes": path.stat().st_size}


def make_session(tmp_path, events=None):
    def factory(env, curriculum, *, name, seed, total_steps, stage_budgets,
                ppo_overrides, on_iteration, should_stop):
        return {"trainer": FakeTrainer(total_steps, on_iteration, should_stop),
                "actor": None, "critic": None,
                "ppo_cfg_dict": {"lr": 3e-4}}

    session = LiveBrainSession(
        trainer_factory=factory, saver=fake_saver,
        broadcaster=(events.append if events is not None else None),
        root=tmp_path / "rl_live")
    return session


def wait_state(sess, want, timeout=8.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if sess.state == want:
            return True
        time.sleep(0.02)
    return False


def wait_until(pred, timeout=8.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


# ------------------------------------------------------------------ tests
def test_unavailable_tree_surfaces_clearly(tmp_path, monkeypatch):
    """Post-B3-merge the modules exist, so unavailability is FORCED through
    the availability probe (still a real production state when torch is
    missing); the honest error-surfacing contract stays covered."""
    monkeypatch.setattr("playground.rl_live.interop.trainer_available",
                        lambda: False)
    s = LiveBrainSession(root=tmp_path / "rl_live")
    assert s.state == "error"
    st = s.status()["session"]
    assert "B3" in st["error"]
    r = s.start()
    assert r["ok"] is False and r["error"]["code"] == "trainer_unavailable"
    assert s.status()["trainer_available"] is False


def test_full_state_machine(tmp_path, live_test_objectives):
    """The original lifecycle proof, restored on the fixture-registered TEST objective (Phase A): S1 stays
    closed and no production ladder trains; the state machine, save, resume and stop are exercised as before."""
    s = make_session(tmp_path)
    assert s.state == "idle"
    r = s.start(name="walk_a", objective="test_two_stage", seed=5, total_steps=10_000)
    assert r["ok"] is True
    assert wait_state(s, "running")
    assert wait_until(lambda: len(_iter_recs(s)) >= 3)
    # running: save refused, double start refused
    assert s.save("during")["error"]["code"] == "save_requires_paused"
    r2 = s.start(name="other", objective="test_two_stage")
    assert r2["ok"] is False and r2["error"]["code"] == "busy"
    # pause applies at the boundary (fake: immediately)
    assert s.pause()["ok"] is True
    assert wait_state(s, "paused")
    n_when_paused = trainer_steps({"trainer": s._bundle["trainer"]})
    # save while paused succeeds and lands in the run dir
    r = s.save(tag="peek")
    assert r["ok"] is True
    ck = Path(r["checkpoint"]["path"])
    assert ck.exists() and ck.name == "ckpt_peek.json"
    assert ck.parent == Path(s._run_dir)
    # resume continues from the same counter
    assert s.resume()["ok"] is True
    assert wait_state(s, "running")
    assert wait_until(lambda: trainer_steps(
        {"trainer": s._bundle["trainer"]}) > n_when_paused)
    # stop → final checkpoint + stopped
    assert s.stop()["ok"] is True
    assert wait_state(s, "stopped")
    assert (Path(s._run_dir) / "ckpt_final.json").exists()
    # progress.jsonl + run_config.json written
    prog = (Path(s._run_dir) / "progress.jsonl").read_text(encoding="utf-8")
    lines = [json.loads(l) for l in prog.splitlines() if l.strip()]
    assert len(lines) >= 3
    assert lines[0]["stage"] == "standing"
    assert "controlled" in {l["stage"] for l in lines}
    rcfg = json.loads((Path(s._run_dir) / "run_config.json").read_text())
    assert rcfg["name"] == "walk_a" and rcfg["objective"] == "test_two_stage"
    assert rcfg["ladder_id"] == "test_two_stage"
    # a finished session can start a NEW session
    r = s.start(name="walk_b", objective="test_two_stage", seed=6, total_steps=5_000)
    assert r["ok"] is True
    assert wait_state(s, "running")
    s.stop()
    assert wait_state(s, "stopped")


def _iter_recs(s):
    return s.recent_iterations(50)


def test_start_validation(tmp_path):
    s = make_session(tmp_path)
    assert s.start(objective="climbing")["error"]["code"] == "unknown_objective"
    assert s.start(seed=-1)["error"]["code"] == "invalid_config"
    assert s.start(total_steps=0)["error"]["code"] == "invalid_config"
    assert s.start(name="a/b")["error"]["code"] == "invalid_config"
    assert s.start(ppo_overrides={"mystery": 1})["error"]["code"] == \
        "invalid_config"
    assert s.state == "idle"                    # nothing was launched


def test_save_without_session_and_bad_tag(tmp_path, live_test_objectives):
    s = make_session(tmp_path)
    assert s.save()["error"]["code"] == "nothing_to_save"
    s.start(name="walk_c", objective="test_two_stage", total_steps=5_000)
    assert wait_state(s, "running")
    s.pause()
    assert wait_state(s, "paused")
    assert s.save(tag="x/y")["error"]["code"] == "invalid_config"
    s.stop()
    assert wait_state(s, "stopped")


def test_env_override_allow_list_refuses_everything_else(tmp_path, live_test_objectives):
    """Only agent_body.visual may be overridden per session; physics, the RL
    contract and nested keys are refused before anything launches."""
    s = make_session(tmp_path)
    for key in ("agent_body.type", "agent_body.mass", "rl.gamma",
                "agent_body.visual.extra", "world.timestep"):
        r = s.start(name="ov", objective="test_two_stage", total_steps=5_000, env_overrides={key: "x"})
        assert r["ok"] is False and r["error"]["code"] == "invalid_config", key
    assert s.state == "idle"
    assert s.status()["session"]["config"] is None


def test_visual_override_is_recorded_and_merged_with_the_preset(tmp_path, live_test_objectives):
    s = make_session(tmp_path)
    r = s.start(name="vis_a", objective="test_two_stage", total_steps=5_000,
                env_overrides={"agent_body.visual": "humanoid_v2"})
    assert r["ok"] is True
    assert s.config.env_overrides == {"agent_body": {"visual": "humanoid_v2"}}
    assert wait_state(s, "running")
    s.stop()
    assert wait_state(s, "stopped")


# ----------------------------------------------------------- Phase A: policy and capability evidence (C1)
def test_a_locomotion_objective_is_refused_without_evidence_and_writes_nothing(tmp_path, live_test_objectives):
    s = make_session(tmp_path)
    r = s.start(name="loco_a", objective="test_locomotion", total_steps=5_000)
    assert r["ok"] is False and r["error"]["code"] == "policy_refused"
    assert r["error"]["rule"] == "R_LOCOMOTION_REFUSED"
    assert s.state == "idle" and not (tmp_path / "rl_live").exists()


def test_a_live_lifecycle_runs_on_injected_capability_evidence(tmp_path, live_test_objectives,
                                                              injected_capability_evidence):
    """The approved C1 test: injected C1-C5 evidence lets the TEST locomotion objective start and complete
    a full session lifecycle (run, pause, save, stop with a final checkpoint). S1 is never opened."""
    s = make_session(tmp_path)
    r = s.start(name="loco_b", objective="test_locomotion", seed=3, total_steps=10_000)
    assert r["ok"] is True, r
    assert wait_state(s, "running")
    assert s.pause()["ok"] is True and wait_state(s, "paused")
    assert s.save(tag="mid")["ok"] is True
    assert s.resume()["ok"] is True and wait_state(s, "running")
    assert s.stop()["ok"] is True and wait_state(s, "stopped")
    assert (Path(s._run_dir) / "ckpt_final.json").exists()
    assert json.loads((Path(s._run_dir) / "run_config.json").read_text())["ladder_id"] == "test_locomotion"


def test_production_walking_stays_refused_even_with_injected_evidence(tmp_path, injected_capability_evidence):
    """Strict gating: the evidence satisfies the locomotion rule, but walking has no gait gate."""
    s = make_session(tmp_path)
    r = s.start(name="walk_x", objective="walking", total_steps=5_000)
    assert r["ok"] is False and r["error"]["rule"] == "R_GATES_REQUIRED"
    assert [d["rule"] for d in r["error"]["details"]] == ["R_GATES_REQUIRED"]
    assert not (tmp_path / "rl_live").exists()


def test_every_production_objective_reports_its_real_block_reason():
    """No fixture: production holds no test objective, and every production objective is blocked with a
    rule and a reason (S1 closed, gates required, locomotion refused)."""
    from playground.rl_live.session import OBJECTIVES, objective_status
    assert not [k for k in OBJECTIVES if k.startswith("test_")]
    for oid in OBJECTIVES:
        st = objective_status(oid)
        assert st["available"] is False and st["rule"] and st["reason"], oid
    assert objective_status("walking")["rule"] == "R_GATES_REQUIRED"
    assert objective_status("m7_s1_left_arm")["rule"] == "R_S1_LAUNCH_BLOCKED"
