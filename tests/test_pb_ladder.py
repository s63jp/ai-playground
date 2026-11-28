"""M-B7.4: pure tests for the m7_pb ladder, PB launch control (D1), the pb_eval evaluator registry, the trainer's
stop-at-dev_passed mode (D10, DEF-9) and CLI consumption order. No env construction, no MuJoCo model, no training.
Run under the Phase B guard:  python -m pytest -p tests.phase_b_guard tests/test_pb_ladder.py
"""
from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from playground.rl import continuation_policy as cp
from playground.rl import curriculum as cur
from playground.rl import launch_authorisation as la
from playground.rl import pb_eval as pe

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)


# ------------------------------------------------------------------ ladder and flags (un-fixtured)

def test_flags_are_false_in_production():
    assert cur.M7_PB_LAUNCH_AUTHORISED is False
    assert cur.M7_S1_LAUNCH_AUTHORISED is False


def test_m7_pb_ladder_matches_the_sealed_protocols():
    L = cp.resolve_ladder("m7_pb")
    assert L.pb_family and L.gates_required and not L.s1_family
    assert [(s.id, s.env_ready) for s in L.stages] == [("pb1_left_arm", True), ("pb1_right_arm", True),
                                                       ("pb1_left_leg", False), ("pb1_right_leg", False)]
    for s in L.stages[:2]:
        gate = cur.PB_STAGE_GATES[s.id]
        proto = json.loads((ROOT / f"pb_sealed/protocols/{gate}.protocol.json").read_text(encoding="utf-8"))
        ph, sch = s.phase, s.phase["command_schedule"]
        assert ph["upright_assist"] == proto["env"]["upright_assist"] == 0.6
        assert "assist_exempt" not in ph and proto["env"]["assist_exempt"] == []
        assert sch["shuffle"] is True and sch["hold_windows"] == 120 and sch["transition_windows"] == 30
        assert sch["group"] == proto["limb_group"]
        assert ph["reset_perturbation"]["joint_offsets"]["left_elbow"] == [-0.05, 0.05]
    legs = {s.id: s.phase for s in L.stages[2:]}
    assert legs["pb1_left_leg"]["assist_exempt"] == ["left_hip", "left_knee"]                 # D4 option (a)
    assert legs["pb1_left_leg"]["command_schedule"]["targets_rad"]["left_hip"] == (-0.35, 0.35)
    assert cp.resolve_ladder("m7_s1").s1_family                                               # m7_s1 unchanged


# ------------------------------------------------------------------ decide() and the launch record

def _record(tmp_path, **over):
    rec = la.make_record(operation="fresh", run_name="pb_pb1_left_arm_1", max_decisions=1_000_000,
                         issued_at=NOW - timedelta(hours=1), expires_at=NOW + timedelta(hours=23),
                         approval_ref="synthetic test")
    rec.update(over)
    p = tmp_path / "rec.json"
    p.write_text(json.dumps(rec), encoding="utf-8")
    return la.load(p)


def _rules(d):
    return [x["rule"] for x in d.details]


def test_decide_refuses_m7_pb_while_the_flag_is_false(tmp_path):
    launch = _record(tmp_path)
    d = cp.decide("cli", "fresh", ladder_id="m7_pb", launch=launch, run_name="pb_pb1_left_arm_1", now=NOW)
    assert not d.accepted and d.rule == cp.R_S1_LAUNCH_BLOCKED and "False" in d.message
    for route in ("live", "lifecycle"):
        assert not cp.decide(route, "fresh", ladder_id="m7_pb").accepted


def test_record_rules_when_the_flag_would_be_true(tmp_path, monkeypatch):
    monkeypatch.setattr(cur, "M7_PB_LAUNCH_AUTHORISED", True)            # test-only; production stays False
    ok = _record(tmp_path)

    def dec(launch, **kw):
        args = {"launch": launch, "run_name": "pb_pb1_left_arm_1", "now": NOW, **kw}
        return cp.decide("cli", "fresh", ladder_id="m7_pb", **args)
    assert dec(ok).accepted
    assert _rules(dec(None)) == [cp.R_S1_LAUNCH_BLOCKED]
    assert not dec(ok, run_name="other").accepted
    assert not dec(ok, now=NOW + timedelta(days=2)).accepted                                # expired
    assert not dec(ok, now=NOW - timedelta(days=2)).accepted                                # not yet valid
    la.consume(ok)
    assert "consumed" in dec(la.load(Path(ok["path"]))).message
    with pytest.raises(FileExistsError):
        la.consume(ok)                                                                      # single use
    bad = _record(tmp_path, ladder_id="m7_s1")
    assert "invalid" in dec(bad).message


def test_record_schema():
    assert la.validate_record({"format": "x"})
    rec = la.make_record(operation="resume", run_name="r1", max_decisions=5, issued_at=NOW,
                         expires_at=NOW + timedelta(hours=1), approval_ref="t", source_checkpoint_sha256="a" * 64)
    assert la.validate_record(rec) == []
    with pytest.raises(ValueError):
        la.make_record(operation="resume", run_name="r1", max_decisions=5, issued_at=NOW,
                       expires_at=NOW + timedelta(hours=1), approval_ref="t")


# ------------------------------------------------------------------ evaluator registry and pure verdicts

def test_sealed_inputs_load_and_tampering_is_refused(tmp_path):
    s = pe.load_sealed("G-PB1-LA")
    assert len(s["dev"]) == 24 and s["protocol"]["episodes"] == 24
    assert s["bands"]["lower_is_better"]["M5f_action_at_limit_fraction"] == 0.01
    with pytest.raises(pe.EvaluatorError):
        pe.load_sealed("G-PB1-LL")                                                          # blocked gate
    copy = tmp_path / "sealed"
    shutil.copytree(ROOT / "pb_sealed", copy)
    b = copy / "bands/G-PB1-LA.bands.json"
    b.write_bytes(b.read_bytes().replace(b"0.01", b"0.02", 1))
    with pytest.raises(pe.EvaluatorError):
        pe.load_sealed("G-PB1-LA", root=copy)


def _trace(k=400, err=0.0, fell=False):
    qstar = np.zeros((k, 15))
    prev = 0.0                                     # S1-style plan: 30-window linear transition, then a hold
    for s0 in range(0, k, 150):
        tgt = 0.35 if (s0 // 150) % 2 == 0 else -0.35
        n = min(150, k - s0)
        ramp = prev + (tgt - prev) * np.minimum(1.0, np.arange(1, n + 1) / 30)
        qstar[s0:s0 + n, 1] = ramp
        prev = tgt
    # A PD-tracked joint behaves like a second-order system (two cascaded first-order lags here). Tracking the
    # ramp's corners exactly would itself exceed the M5a/M5b bands (finding flagged for the M-B7.6 review).
    mid, q = np.zeros_like(qstar), np.zeros_like(qstar)
    for i in range(1, k):
        mid[i] = mid[i - 1] + 0.25 * (qstar[i] - mid[i - 1])
        q[i] = q[i - 1] + 0.25 * (mid[i] - q[i - 1])
    q = q + err
    return {"q": q, "qstar": qstar, "a": np.zeros((k, 15)), "chest_up_z": np.ones(k), "head_up_z": np.ones(k),
            "root_xy": np.zeros((k, 2)), "com_xy": np.zeros((k, 2)), "torso_angvel": np.zeros((k, 3)),
            "sat_steps": {}, "substeps": k * 10, "fell": fell}


def test_episode_verdicts():
    s = pe.load_sealed("G-PB1-LA")
    good = pe.episode_metrics(_trace(), (1, 2), np.zeros(15), s["protocol"])
    assert pe.check_episode(good, s["bands"])["passed"]
    off = pe.episode_metrics(_trace(err=0.3), (1, 2), np.zeros(15), s["protocol"])
    assert "M1_steady_abs_err_max_rad" in pe.check_episode(off, s["bands"])["failed"]
    fell = pe.episode_metrics(_trace(fell=True), (1, 2), np.zeros(15), s["protocol"])
    assert "M9_falls_or_terminations" in pe.check_episode(fell, s["bands"])["failed"]
    per = [{"passed": True, "metrics": good}, {"passed": False, "metrics": off}]
    assert not pe.gate_verdict(per, {"passed": True})["passed"]
    assert not pe.gate_verdict(per[:1], {"passed": False})["passed"]                       # SND must pass
    assert pe.gate_verdict(per[:1], {"passed": True})["passed"]


# ------------------------------------------------------------------ trainer: stop at dev_passed (U-12 stub)

class _StubEnv:
    obs_dim, action_dim = 4, 2

    def set_phase(self, phase):
        self.phase = phase


def _trainer(stop, gate):
    from playground.rl.ppo import Critic, PPOConfig, PPOTrainer, TanhGaussianActor
    stages = list(cp.resolve_ladder("m7_pb").stages)
    env = _StubEnv()
    c = cur.Curriculum(env, stages=stages)
    cfg = PPOConfig()
    return PPOTrainer(env, TanhGaussianActor(4, 2, seed=1), Critic(4, seed=1), cfg, curriculum=c,
                      stage_budgets={"pb1_left_arm": 10, "pb1_right_arm": 10}, gate=gate, gate_recheck_steps=5,
                      stop_at_dev_passed=stop)


def test_trainer_stops_at_dev_passed_including_the_final_stage():
    calls = []

    def gate(stage_id):
        calls.append(stage_id)
        return {"passed": True, "protocol_sha256": "p", "metrics": {}}
    tr = _trainer(True, gate)
    tr._stage_steps = 10
    assert tr._gated_advance() is None and tr.dev_passed["passed"] is True
    assert tr.curriculum.stage.id == "pb1_left_arm"                      # never advances on a development pass
    tr2 = _trainer(True, gate)
    tr2.curriculum.select(1)                                             # pb1_right_arm: the final env-ready stage
    tr2._stage_steps = 10
    tr2._gated_advance()
    assert calls[-1] == "pb1_right_arm" and tr2.dev_passed is not None  # the final stage IS gated (DEF-9)


def test_failed_gate_holds_and_rechecks():
    tr = _trainer(True, lambda sid: {"passed": False, "protocol_sha256": "p", "metrics": {}})
    tr._stage_steps = 10
    assert tr._gated_advance() is None and tr.dev_passed is None and tr._next_gate_at == 15


# ------------------------------------------------------------------ CLI order (static)

def test_cli_consumes_the_record_before_creating_anything():
    src = (ROOT / "scripts/rl_ppo.py").read_text(encoding="utf-8")
    i_dec = src.index("decision = policy.decide(\"cli\", op,")
    i_cons = src.index("marker = _la.consume(launch)")
    i_mkdir = src.index("out.mkdir(parents=True, exist_ok=True)")
    assert i_dec < i_cons < i_mkdir
    assert "stop_at_dev_passed=pb_run" in src and "M7_PB_LAUNCH_AUTHORISED = True" not in src
