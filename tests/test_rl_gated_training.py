"""Capability gating in the real PPO trainer, the S1 gate, its registration and its M-G records.

Fast by design: a tiny actor/critic, the real S1 ladder, and a fake evaluator where the real one would
run physics. The real evaluator's behaviour is covered by tests/test_rl_s1_pipeline.py.
"""
import json

import pytest

from playground.rl import gated_training as gt
from playground.rl.curriculum import Curriculum, M7_S1_STAGES, DEFAULT_STAGES
from playground.rl.ppo import Critic, PPOConfig, PPOError, PPOTrainer, TanhGaussianActor
from playground.rl.rewards import LIMB_GROUPS

from test_brain_load import _env, make_rl

pytestmark = pytest.mark.usefixtures("test_only_ladder")   # Phase A: explicit test-only ladder

BUDGET = 1_000
RECHECK = 500
STAGE_IDS = [s.id for s in M7_S1_STAGES]          # standing, then the S1 limb stages


def _nets():
    return (TanhGaussianActor(68, 14, hidden=(8, 8), seed=1), Critic(68, hidden=(8, 8), seed=1))


def _trainer(*, gate=None, recheck=RECHECK, budgets=None, stage="standing", stages=None):
    actor, critic = _nets()
    cur = Curriculum(None, stages=list(stages or M7_S1_STAGES))
    cur.select(stage)
    budgets = budgets if budgets is not None else {s: BUDGET for s in STAGE_IDS}
    return PPOTrainer(None, actor, critic, PPOConfig(hidden=(8, 8)), seed=0, total_steps=10 ** 9,
                      stage_budgets=budgets, curriculum=cur, gate=gate,
                      gate_recheck_steps=(recheck if gate is not None else 0))


class _Gate:
    """A scripted gate: returns the next queued answer and records each call."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, stage_id):
        self.calls.append(stage_id)
        passed = self.answers.pop(0) if self.answers else False
        return {"stage_id": stage_id, "passed": passed}


# ------------------------------------------------------------ trainer: no gate = unchanged
def test_without_a_gate_the_s1_ladder_refuses_to_build_a_trainer():
    """Phase A: budget-only progression on the production S1 ladder is refused (no silent fallback)."""
    from playground.rl.ppo import PPOError
    with pytest.raises(PPOError, match="R_GATES_REQUIRED"):
        _trainer(budgets={"standing": BUDGET})


def test_without_a_gate_the_budget_still_advances_a_test_ladder(test_two_stage_ladder):
    """The budget mechanics themselves, on the explicitly requested ungated TEST ladder."""
    t = _trainer(budgets={"standing": BUDGET}, stages=test_two_stage_ladder.stages)
    t._stage_steps = BUDGET
    assert t._maybe_advance_stage() == "test_hold"
    assert t.curriculum.stage.id == "test_hold"


def test_without_a_gate_a_budget_short_of_the_target_does_nothing(test_two_stage_ladder):
    t = _trainer(budgets={"standing": BUDGET}, stages=test_two_stage_ladder.stages)
    t._stage_steps = BUDGET - 1
    assert t._maybe_advance_stage() is None


# ------------------------------------------------------------ trainer: the gate must pass
def test_a_gated_stage_does_not_consult_the_gate_before_its_budget():
    gate = _Gate([True])
    t = _trainer(gate=gate)
    t._stage_steps = BUDGET - 1
    assert t._maybe_advance_stage() is None
    assert gate.calls == []


def test_a_failed_evaluation_prevents_progression():
    gate = _Gate([False])
    t = _trainer(gate=gate)
    t._stage_steps = BUDGET
    assert t._maybe_advance_stage() is None
    assert t.curriculum.stage.id == "standing"
    assert gate.calls == ["standing"]
    assert t.gate_events and t.gate_events[-1]["passed"] is False


def test_a_passed_evaluation_advances_and_resets_the_stage_counter():
    gate = _Gate([True])
    t = _trainer(gate=gate)
    t._stage_steps = BUDGET
    assert t._maybe_advance_stage() == "m7_s1_left_arm"
    assert t._stage_steps == 0 and t._next_gate_at == 0


def test_after_a_failure_the_next_check_waits_for_the_recheck_interval():
    gate = _Gate([False, True])
    t = _trainer(gate=gate)
    t._stage_steps = BUDGET
    assert t._maybe_advance_stage() is None                 # fail at BUDGET; next check at BUDGET+RECHECK
    t._stage_steps = BUDGET + RECHECK - 1
    assert t._maybe_advance_stage() is None                 # too early: the gate is not consulted
    assert len(gate.calls) == 1
    t._stage_steps = BUDGET + RECHECK
    assert t._maybe_advance_stage() == "m7_s1_left_arm"    # re-evaluated and passed
    assert len(gate.calls) == 2


def test_a_gated_run_never_advances_without_a_pass_however_long_it_runs():
    gate = _Gate([False] * 50)
    t = _trainer(gate=gate)
    for k in range(50):
        t._stage_steps = BUDGET + k * RECHECK
        t._maybe_advance_stage()
    assert t.curriculum.stage.id == "standing"
    assert all(e["passed"] is False for e in t.gate_events)
    assert len(t.gate_events) == len(gate.calls) > 1


def test_the_final_stage_is_never_gated():
    gate = _Gate([True])
    t = _trainer(gate=gate, stage=STAGE_IDS[-1])
    t._stage_steps = 10 ** 9
    assert t._maybe_advance_stage() is None
    assert gate.calls == []


def test_a_gated_stage_without_a_budget_is_refused_not_advanced():
    gate = _Gate([True])
    t = _trainer(gate=gate, budgets={"standing": None})
    t._stage_steps = 10 ** 9
    with pytest.raises(PPOError, match="no decision budget"):
        t._maybe_advance_stage()
    assert t.curriculum.stage.id == "standing"


def test_a_gate_exception_propagates_and_never_counts_as_a_pass():
    def boom(stage_id):
        raise RuntimeError("evaluator crashed")
    t = _trainer(gate=boom)
    t._stage_steps = BUDGET
    with pytest.raises(RuntimeError, match="evaluator crashed"):
        t._maybe_advance_stage()
    assert t.curriculum.stage.id == "standing"


@pytest.mark.parametrize("bad", [None, True, {"passed_yes": True}])
def test_a_gate_answer_without_a_passed_flag_is_refused(bad):
    t = _trainer(gate=lambda sid: bad)
    t._stage_steps = BUDGET
    with pytest.raises(PPOError, match="passed"):
        t._maybe_advance_stage()
    assert t.curriculum.stage.id == "standing"


def test_a_passed_flag_that_is_not_the_boolean_true_is_a_failure():
    t = _trainer(gate=lambda sid: {"passed": "yes"})
    t._stage_steps = BUDGET
    assert t._maybe_advance_stage() is None
    assert t.curriculum.stage.id == "standing"


def test_a_gated_trainer_needs_a_positive_recheck_interval():
    with pytest.raises(ValueError):
        _trainer(gate=_Gate([]), recheck=0)


def test_the_recheck_schedule_survives_a_checkpoint_round_trip():
    t = _trainer(gate=_Gate([False]))
    t._stage_steps = BUDGET
    t._maybe_advance_stage()
    state = t.rng_state()
    assert state["_next_gate_at"] == BUDGET + RECHECK
    t2 = _trainer(gate=_Gate([]))
    t2.load_rng_state(state)
    assert t2._next_gate_at == BUDGET + RECHECK


def test_checkpoints_without_the_gate_field_load_with_no_schedule():
    t = _trainer(gate=_Gate([]))          # the S1 ladder trains only with a gate (Phase A)
    t.load_rng_state({"total_valid_steps": 5, "iteration": 1})
    assert t._next_gate_at == 0


# ------------------------------------------------------------ S1 gate: protocol and provenance
def test_the_s1_protocol_is_fixed_and_names_its_stage():
    p1, p2 = gt.protocol_for("m7_s1_head"), gt.protocol_for("m7_s1_head")
    assert p1 == p2
    assert p1["stage_id"] == "m7_s1_head" and p1["episodes"] == gt.S1_GATE_EPISODES
    assert p1["policy_mode"] == "deterministic"
    assert gt.protocol_for("m7_s1_torso")["stage_id"] == "m7_s1_torso"


def test_the_gate_protocol_max_steps_matches_the_environment_default():
    from playground.rl.env import LocoEnv
    assert LocoEnv().max_steps == gt.S1_GATE_MAX_STEPS


def test_standing_and_unknown_stages_are_not_gate_stages():
    for bad in ("standing", "nope"):
        with pytest.raises(gt.GateError):
            gt.protocol_for(bad)


def test_gated_stages_are_standing_and_the_limb_stages_but_not_the_final_stage():
    assert gt.gated_stage_ids(M7_S1_STAGES) == STAGE_IDS[:-1]
    assert gt.gated_stage_ids(M7_S1_STAGES)[0] == "standing"      # the standing prerequisite is gated
    assert "m7_s1_all" not in gt.gated_stage_ids(M7_S1_STAGES)    # the final stage runs forever


def test_actor_hash_is_stable_and_changes_with_the_weights():
    actor, _ = _nets()
    h = gt.actor_state_sha256(actor)
    assert h == gt.actor_state_sha256(actor)
    import torch
    with torch.no_grad():
        actor.log_std.add_(0.5)
    assert gt.actor_state_sha256(actor) != h


def _verdict(mastered, stage="m7_s1_head"):
    return {"stage_id": stage, "mastered": mastered, "seeds": [97010000, 97010001],
            "joints": {"head_pitch": {"steady_abs_err_rad": 0.3, "band_rad": 0.19, "pass": False},
                       "head_yaw": {"steady_abs_err_rad": 0.1, "band_rad": 0.18, "pass": True}},
            "posture": {"chest_up_z_min": 0.75, "band": 0.9, "pass": False},
            "falls": {"count": 0, "pass": True}}


def _gate(tmp_path, *, mastered, mutate=None, checkpointer=None, recorder=None):
    actor, _ = _nets()

    def fake_eval(checkpoint, stage_id, *, policy, episodes, seed_base, **kw):
        assert policy is actor and checkpoint is None
        assert episodes == gt.S1_GATE_EPISODES and seed_base == gt.S1_GATE_SEED_BASE
        if mutate is not None:
            mutate(actor)
        return _verdict(mastered, stage_id)

    return gt.S1Gate(tmp_path / "run", actor=actor, training_steps=lambda: 4321, iteration=lambda: 9,
                     checkpointer=checkpointer, recorder=recorder, evaluate=fake_eval), actor


def test_a_failed_gate_result_is_returned_and_logged(tmp_path):
    gate, _ = _gate(tmp_path, mastered=False)
    res = gate("m7_s1_head")
    assert res["passed"] is False and res["stage_id"] == "m7_s1_head"
    assert res["training_steps"] == 4321 and res["iteration"] == 9
    assert res["metrics"]["mastered"] == 0.0
    assert res["metrics"]["head_pitch.steady_abs_err_rad"] == pytest.approx(0.3)
    logged = gt.read_gate_log(tmp_path / "run")
    assert len(logged) == 1 and logged[0]["passed"] is False


def test_passes_and_failures_are_both_logged_in_order(tmp_path):
    answers = iter([False, True])
    actor, _ = _nets()

    def fake_eval(checkpoint, stage_id, *, policy, episodes, seed_base, **kw):
        return _verdict(next(answers), stage_id)

    gate = gt.S1Gate(tmp_path / "run", actor=actor, training_steps=lambda: 1, iteration=lambda: 1,
                     evaluate=fake_eval)
    gate("m7_s1_head")
    gate("m7_s1_torso")
    assert [r["passed"] for r in gt.read_gate_log(tmp_path / "run")] == [False, True]


def test_an_evaluation_that_changes_the_policy_is_refused_and_not_logged(tmp_path):
    gate, actor = _gate(tmp_path, mastered=True, mutate=lambda a: a.log_std.data.add_(1.0))
    with pytest.raises(gt.GateError, match="changed the policy"):
        gate("m7_s1_head")
    assert gt.read_gate_log(tmp_path / "run") == []


def test_the_result_records_the_protocol_seal_and_the_policy_hash(tmp_path):
    from playground.ml.registry import _hash
    gate, actor = _gate(tmp_path, mastered=True)
    res = gate("m7_s1_head")
    assert res["protocol_sha256"] == _hash(res["protocol"])
    assert res["actor_state_sha256"] == gt.actor_state_sha256(actor)


def test_the_checkpointer_and_recorder_hooks_see_every_result(tmp_path):
    seen = {"ckpt": [], "rec": []}

    def ck(stage_id, steps):
        seen["ckpt"].append((stage_id, steps))
        return {"path": f"/x/{stage_id}_{steps}.json", "content_sha256": "0" * 64}

    def rec(result):
        seen["rec"].append(result["passed"])
        result["recorded"] = True
        return result

    gate, _ = _gate(tmp_path, mastered=False, checkpointer=ck, recorder=rec)
    res = gate("m7_s1_head")
    assert seen == {"ckpt": [("m7_s1_head", 4321)], "rec": [False]}
    assert res["checkpoint"]["path"].endswith("4321.json") and res["recorded"] is True


def test_gate_metrics_are_flat_numbers():
    m = gt.gate_metrics(_verdict(True))
    assert all(isinstance(v, float) for v in m.values())
    assert m["mastered"] == 1.0 and m["falls"] == 0.0


# ------------------------------------------------------------ registration chain and M-G records
@pytest.fixture
def exp(tmp_path):
    e = tmp_path / "experiments"
    e.mkdir()
    (e / "brains").mkdir()
    return e


def test_gate_checkpoints_register_as_a_parent_chain_and_each_gets_an_m_g_record(exp):
    from playground.brains import BrainRegistry
    from playground.brains.evaluations import list_evaluations

    env = _env()
    first = make_rl(exp, env, run="gate_a", name="gate_standing.json")
    second = make_rl(exp, env, run="gate_b", name="gate_head.json")
    reg = gt.GateRegistrar(exp, brain_prefix="s1run", run_name="runX")

    r1 = reg({"stage_id": "m7_s1_head", "passed": False, "training_steps": 200_000,
              "checkpoint": {"path": str(first)}, "protocol": gt.protocol_for("m7_s1_head"),
              "protocol_sha256": "x", "seeds": list(range(97010000, 97010012)), "metrics": {"mastered": 0.0, "falls": 0.0},
              "gate": "s1_limb"})
    assert r1["registration"]["status"] == "registered", r1
    uid1 = r1["brain_uid"]

    r2 = reg({"stage_id": "m7_s1_head", "passed": True, "training_steps": 400_000,
              "checkpoint": {"path": str(second)}, "protocol": gt.protocol_for("m7_s1_head"),
              "protocol_sha256": "x", "seeds": list(range(97010000, 97010012)), "metrics": {"mastered": 1.0, "falls": 0.0},
              "gate": "s1_limb"})
    assert r2["registration"]["status"] == "registered", r2
    uid2 = r2["brain_uid"]

    child = BrainRegistry(exp / "brains").get(f"s1run_m7_s1_head_000400000")
    assert child["status"] == "ok"
    manifest = json.loads((exp / "brains" / "manifests" / f"{uid2}.json").read_text("utf-8"))
    assert manifest["lineage"]["parent_brain_uid"] == uid1

    failed = list_evaluations(exp / "brains", uid1)
    passed = list_evaluations(exp / "brains", uid2)
    assert failed and failed[0]["status"] == "valid"
    assert failed[0]["verdict"]["passed"] is False
    assert passed and passed[0]["verdict"]["passed"] is True


def test_a_refused_gate_registration_is_kept_in_the_result_and_breaks_nothing(exp):
    reg = gt.GateRegistrar(exp, brain_prefix="s1run", run_name="runY")
    out = reg({"stage_id": "m7_s1_head", "passed": True, "training_steps": 1,
               "checkpoint": {"path": str(exp / "rl" / "missing.json")}, "protocol": gt.protocol_for("m7_s1_head"),
               "seeds": list(range(97010000, 97010012)), "metrics": {"mastered": 1.0}, "gate": "s1_limb"})
    assert out["registration"]["status"] == "refused"
    assert "brain_uid" not in out and reg.parent is None


def test_a_result_without_a_checkpoint_is_not_registered(exp):
    reg = gt.GateRegistrar(exp, brain_prefix="s1run", run_name="runZ")
    out = reg({"stage_id": "m7_s1_head", "passed": True, "training_steps": 1, "checkpoint": None})
    assert out["registration"]["rule"] == "R_GATE_NO_CHECKPOINT"


def test_recording_a_gate_result_for_an_unregistered_brain_writes_nothing(exp):
    res = gt.record_gate_result(exp / "brains", "11111111-1111-4111-8111-111111111111",
                                {"protocol": gt.protocol_for("m7_s1_head"), "seeds": list(range(97010000, 97010012)),
                                 "metrics": {"mastered": 0.0}, "gate": "s1_limb", "stage_id": "m7_s1_head",
                                 "passed": False})
    assert res["status"] == "refused"
    assert not (exp / "brains" / "evaluations").exists()


# ------------------------------------------------------------ C1 / C2 independent validation
def test_each_limb_stage_commands_exactly_its_own_joint_group():
    from playground.rl.env import LocoEnv
    names = LocoEnv().joint_names
    for st in M7_S1_STAGES[1:]:
        group = st.phase["commands"]["limb_group"]
        expected = {names[i] for i in LIMB_GROUPS[group]}
        scheduled = set(st.phase["command_schedule"]["targets_rad"])
        assert scheduled == expected, st.id


def test_the_c1_and_c2_stages_are_independent_protocols():
    from playground.ml.registry import _hash
    protos = [gt.protocol_for(s) for s in STAGE_IDS[1:]]
    assert len({_hash(p) for p in protos}) == len(protos)     # each stage has its own sealed protocol


def test_c3_to_c6_stay_blocked_even_with_every_s1_limb_mastered():
    from playground.rl import capability_gates as cg
    passed = {"limb_control", "head_trunk"}
    verdicts = {m: {"mastered": True, "stage_id": m}
                for m in cg.S1_MEMBERS["limb_control"] + cg.S1_MEMBERS["head_trunk"]}
    for sid in ("balance_shift", "coordinated_standing", "recovery", "walking"):
        assert cg.evaluate_stage(sid, passed, verdicts)["status"] == "blocked", sid
    ok, _ = cg.may_start_locomotion(passed)
    assert ok is False


# ------------------------------------------------------------ retention criteria (no physics)
def test_the_standing_base_phase_is_copied_not_mutated():
    from playground.rl import retention as rt
    before = dict(DEFAULT_STAGES[0].phase)
    phase = rt.standing_phase(0.0)
    phase["target_velocity"][0] = 99.0
    assert DEFAULT_STAGES[0].phase == before
    assert rt.standing_phase(0.0)["upright_assist"] == 0.0


def test_retention_protocol_rejects_an_out_of_range_assist():
    from playground.rl import retention as rt
    with pytest.raises(ValueError):
        rt.protocol(1.5)


def _rows(falls, net, reward):
    return [{"falls": falls, "net_displacement_m": net, "reward_total": reward}] * 3


def _fake_retention(monkeypatch, policy_rows, zero_rows):
    from playground.rl import retention as rt
    monkeypatch.setattr(rt, "run_policy_episode", lambda *a, **k: policy_rows[0])
    monkeypatch.setattr(rt, "run_zero_episode", lambda *a, **k: zero_rows[0])
    return rt


def test_a_policy_that_matches_the_zero_action_control_is_retained(monkeypatch):
    rt = _fake_retention(monkeypatch, [{"falls": 0, "net_displacement_m": 0.01, "reward_total": 998.0}],
                         [{"falls": 0, "net_displacement_m": 0.01, "reward_total": 998.0}])
    res = rt.evaluate_retention(object(), episodes=3, env=object())
    assert res["passed"] is True and all(res["criteria"].values())


def test_a_falling_policy_fails_retention_on_falls(monkeypatch):
    rt = _fake_retention(monkeypatch, [{"falls": 1, "net_displacement_m": 0.01, "reward_total": 998.0}],
                         [{"falls": 0, "net_displacement_m": 0.01, "reward_total": 998.0}])
    res = rt.evaluate_retention(object(), episodes=3, env=object())
    assert res["passed"] is False and res["criteria"]["no_falls"] is False


def test_excess_drift_fails_retention_even_without_falls(monkeypatch):
    rt = _fake_retention(monkeypatch, [{"falls": 0, "net_displacement_m": 0.176, "reward_total": 998.0}],
                         [{"falls": 0, "net_displacement_m": 0.010, "reward_total": 998.0}])
    res = rt.evaluate_retention(object(), episodes=3, env=object())
    assert res["criteria"]["drift_within_zero_action_bound"] is False and res["passed"] is False


def test_a_reward_deficit_fails_retention_even_without_falls_or_drift(monkeypatch):
    # the B4 pattern: drift is 17x the control, reward 6% below it
    rt = _fake_retention(monkeypatch, [{"falls": 0, "net_displacement_m": 0.01, "reward_total": 936.7}],
                         [{"falls": 0, "net_displacement_m": 0.01, "reward_total": 998.9}])
    res = rt.evaluate_retention(object(), episodes=3, env=object())
    assert res["criteria"]["reward_within_zero_action_bound"] is False and res["passed"] is False


def test_the_retention_protocol_is_sealed_and_reproducible(monkeypatch):
    from playground.ml.registry import _hash
    rt = _fake_retention(monkeypatch, [{"falls": 0, "net_displacement_m": 0.0, "reward_total": 1.0}],
                         [{"falls": 0, "net_displacement_m": 0.0, "reward_total": 1.0}])
    a = rt.evaluate_retention(object(), episodes=3, env=object())
    b = rt.evaluate_retention(object(), episodes=3, env=object())
    assert a["protocol_sha256"] == b["protocol_sha256"] == _hash(a["protocol"])
    assert rt.retention_metrics(a)["passed"] == 1.0


# ------------------------------------------------------------ standing gate and the dispatcher
def _retention_result(passed, actor_sha=None):
    from playground.rl import retention as rt
    proto = rt.protocol(gt.STANDING_ASSIST)
    return {"protocol": proto, "protocol_sha256": _seal_hash(proto), "seeds": list(range(97010000, 97010012)),
            "criteria": {"no_falls": passed, "drift_within_zero_action_bound": passed,
                         "reward_within_zero_action_bound": passed},
            "policy": {"net_displacement_m_mean": 0.01, "reward_total_mean": 998.0, "falls_total": 0, "episodes": 12},
            "zero_action": {"net_displacement_m_mean": 0.01, "reward_total_mean": 998.0, "falls_total": 0, "episodes": 12},
            "passed": passed}


from playground.ml.registry import _hash as _seal_hash


def test_the_standing_gate_passes_only_when_retention_passes(tmp_path):
    actor, _ = _nets()
    seen = {}

    def fake_retention(a, *, upright_assist, episodes, seed_base, max_steps):
        seen.update(assist=upright_assist, episodes=episodes, seed_base=seed_base, max_steps=max_steps)
        assert a is actor
        return _retention_result(False)

    g = gt.StandingGate(tmp_path / "run", actor=actor, training_steps=lambda: 7, iteration=lambda: 1,
                        evaluate=fake_retention)
    res = g("standing")
    assert res["passed"] is False and res["gate"] == gt.STANDING_GATE_NAME and res["stage_id"] == "standing"
    assert seen == {"assist": gt.STANDING_ASSIST, "episodes": 12, "seed_base": 97010000, "max_steps": 400}
    assert gt.read_gate_log(tmp_path / "run")[0]["passed"] is False


def test_the_standing_gate_refuses_any_other_stage(tmp_path):
    actor, _ = _nets()
    g = gt.StandingGate(tmp_path / "run", actor=actor, training_steps=lambda: 0, iteration=lambda: 0,
                        evaluate=lambda *a, **k: _retention_result(True))
    with pytest.raises(gt.GateError):
        g("m7_s1_head")


def test_the_standing_evaluation_that_changes_the_policy_is_refused(tmp_path):
    import torch
    actor, _ = _nets()

    def mutating(a, **k):
        with torch.no_grad():
            a.log_std.add_(1.0)
        return _retention_result(True)

    g = gt.StandingGate(tmp_path / "run", actor=actor, training_steps=lambda: 0, iteration=lambda: 0,
                        evaluate=mutating)
    with pytest.raises(gt.GateError, match="changed the policy"):
        g("standing")
    assert gt.read_gate_log(tmp_path / "run") == []


def test_the_dispatcher_routes_standing_and_limb_stages_and_keeps_every_result(tmp_path):
    actor, _ = _nets()
    limb_answers = iter([False])

    def fake_s1(checkpoint, stage_id, *, policy, episodes, seed_base, **kw):
        return _verdict(next(limb_answers), stage_id)

    cg = gt.CapabilityGate(tmp_path / "run", actor=actor, training_steps=lambda: 3, iteration=lambda: 2,
                           s1_evaluate=fake_s1,
                           standing_evaluate=lambda a, **k: _retention_result(True))
    r_stand = cg("standing")
    r_limb = cg("m7_s1_head")
    assert r_stand["gate"] == gt.STANDING_GATE_NAME and r_stand["passed"] is True
    assert r_limb["gate"] == "s1_limb" and r_limb["passed"] is False
    assert [r["stage_id"] for r in cg.results] == ["standing", "m7_s1_head"]
    assert [r["passed"] for r in gt.read_gate_log(tmp_path / "run")] == [True, False]


def test_the_dispatcher_refuses_an_unknown_stage(tmp_path):
    actor, _ = _nets()
    cg = gt.CapabilityGate(tmp_path / "run", actor=actor, training_steps=lambda: 0, iteration=lambda: 0)
    with pytest.raises(gt.GateError):
        cg("m7_s1_nope")


def test_a_trainer_driven_through_the_dispatcher_holds_on_a_failed_standing_gate(tmp_path):
    """End to end inside the trainer: the standing budget elapses, the standing gate fails, nothing advances."""
    actor, critic = _nets()
    cur = Curriculum(None, stages=list(M7_S1_STAGES))
    cur.select("standing")
    cg = gt.CapabilityGate(tmp_path / "run", actor=actor, training_steps=lambda: 0, iteration=lambda: 0,
                           standing_evaluate=lambda a, **k: _retention_result(False))
    t = PPOTrainer(None, actor, critic, PPOConfig(hidden=(8, 8)), seed=0, total_steps=10 ** 9,
                   stage_budgets={s: BUDGET for s in STAGE_IDS[:-1]}, curriculum=cur, gate=cg,
                   gate_recheck_steps=RECHECK)
    t._stage_steps = BUDGET
    assert t._maybe_advance_stage() is None
    assert t.curriculum.stage.id == "standing"
    assert t.gate_events[-1]["gate"] == gt.STANDING_GATE_NAME and t.gate_events[-1]["passed"] is False
