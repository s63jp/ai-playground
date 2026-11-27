"""Cumulative learning: rehearsal of mastered stages and retention gates in the real PPO trainer.

Fast by design, like tests/test_rl_gated_training.py: a tiny actor/critic, the real S1 ladder, a fake
env that records phase application, and a fake rollout collector and update. The physics is covered by
the real-evaluator tests; here the question is ordering, state and failure paths.
"""
import pytest

from playground.ml.registry import _hash as _seal_hash
from playground.rl import gated_training as gt
from playground.rl import ppo as ppo_mod
from playground.rl import retention as rt
from playground.rl.curriculum import Curriculum, M7_S1_STAGES
from playground.rl.ppo import Critic, PPOConfig, PPOError, PPOTrainer, TanhGaussianActor
from playground.rl.rehearsal import RehearsalError, RehearsalSchedule

ROLL = 100          # steps per fake rollout
STANDING = "standing"
LEFT_ARM = "m7_s1_left_arm"
RIGHT_ARM = "m7_s1_right_arm"
HEAD = "m7_s1_head"


# ----------------------------------------------------------------- fakes
class _Buf:
    def __init__(self, n):
        self.n = n
        self.episode_summaries = []

    def __len__(self):
        return self.n


class _Env:
    """Records every phase application by stage id; never touches physics."""

    def __init__(self):
        self.current = None
        self.sets = []           # stage ids in application order
        self.rollouts = []       # stage id each collected rollout ran under

    def set_phase(self, phase):
        self.current = dict(phase)
        self.sets.append(_stage_id(phase))


def _stage_id(phase):
    for s in M7_S1_STAGES:
        if s.phase == phase:
            return s.id
    raise AssertionError(f"phase matches no S1 stage: {phase}")


@pytest.fixture
def fakes(monkeypatch):
    """Replace the rollout collector and the PPO update with recorders over the fake env."""
    def fake_collect(env, actor, critic, n, seed, counter):
        env.rollouts.append(_stage_id(env.current))
        counter[0] += 1
        return _Buf(ROLL)

    monkeypatch.setattr(ppo_mod, "collect_rollout", fake_collect)
    monkeypatch.setattr(ppo_mod, "ppo_update", lambda *a, **k: {})
    return fake_collect


def _nets():
    return (TanhGaussianActor(68, 14, hidden=(8, 8), seed=1), Critic(68, hidden=(8, 8), seed=1))


def _proto(stage_id):
    return gt.protocol_for(stage_id) if stage_id != STANDING else rt.protocol(gt.STANDING_ASSIST)


def _result(stage_id, passed, *, sha=None, metrics=None, steps=0):
    proto = _proto(stage_id)
    return {"stage_id": stage_id, "passed": passed, "protocol": proto,
            "protocol_sha256": sha if sha is not None else _seal_hash(proto),
            "metrics": metrics if metrics is not None else {"falls": 0.0, "steady": 0.1},
            "training_steps": steps}


class _ScriptedGate:
    """Stage gate answers in order; retention answers per stage, in order; every call recorded."""

    def __init__(self, stage_answers=(), retention_answers=None):
        self.stage_answers = list(stage_answers)
        self.retention_answers = {k: list(v) for k, v in (retention_answers or {}).items()}
        self.calls = []
        self.retain_calls = []

    def __call__(self, stage_id):
        self.calls.append(stage_id)
        passed = self.stage_answers.pop(0) if self.stage_answers else True
        return _result(stage_id, passed)

    def retain(self, stage_ids):
        self.retain_calls.append(list(stage_ids))
        out = []
        for sid in stage_ids:
            queue = self.retention_answers.get(sid)
            passed = queue.pop(0) if queue else True
            out.append(_result(sid, passed))
        return out


def _trainer(*, gate=None, rehearsal_every=0, stage=STANDING, budgets=None, recheck=200,
             on_iteration=None, total_steps=10 ** 9, stages=None):
    actor, critic = _nets()
    stages = list(stages or M7_S1_STAGES)
    cur = Curriculum(None, stages=stages)
    cur.select(stage)
    if budgets is None:
        budgets = {s.id: 100 * ROLL for s in stages[:-1]}
    env = _Env()
    env.set_phase(dict(cur.stage.phase))    # the env starts in the curriculum's stage, as bind() would leave it
    return PPOTrainer(env, actor, critic, PPOConfig(hidden=(8, 8)), seed=0, total_steps=total_steps,
                      stage_budgets=budgets, curriculum=cur, gate=gate,
                      gate_recheck_steps=(recheck if gate is not None else 0),
                      rehearsal_every=rehearsal_every, on_iteration=on_iteration)


def _mastered_record(stage_id):
    return {"stage_id": stage_id, "protocol_sha256": _seal_hash(_proto(stage_id)),
            "metrics": {"falls": 0.0, "steady": 0.1}}


# ================================================================ schedule (pure)
def test_a_zero_cadence_never_rehearses():
    s = RehearsalSchedule(0)
    assert s.enabled is False
    assert [s.choose(i, [STANDING, LEFT_ARM], HEAD) for i in range(8)] == [None] * 8


@pytest.mark.parametrize("bad", [-1, True, 1.5, "4", None])
def test_a_bad_cadence_is_refused(bad):
    with pytest.raises((RehearsalError, TypeError, ValueError)):
        RehearsalSchedule(bad)


def test_rehearsal_runs_on_the_cadence_and_round_robins_the_mastered_stages():
    s = RehearsalSchedule(2)
    picks = [s.choose(i, [STANDING, LEFT_ARM], HEAD) for i in range(8)]
    assert picks == [STANDING, None, LEFT_ARM, None, STANDING, None, LEFT_ARM, None]
    assert s.cursor == 4


def test_the_current_stage_is_never_its_own_rehearsal():
    s = RehearsalSchedule(1)
    assert [s.choose(i, [STANDING, LEFT_ARM], LEFT_ARM) for i in range(3)] == [STANDING] * 3


def test_nothing_mastered_means_nothing_to_rehearse_and_no_cursor_movement():
    s = RehearsalSchedule(1)
    assert s.choose(0, [], HEAD) is None
    assert s.choose(1, [HEAD], HEAD) is None      # only the current stage is mastered
    assert s.cursor == 0


def test_a_resume_under_a_different_cadence_is_refused():
    s = RehearsalSchedule(2)
    with pytest.raises(RehearsalError, match="refusing to change the schedule"):
        s.load_state({"cursor": 3}, saved_config={"every": 4})


def test_schedule_state_round_trips_exactly():
    a = RehearsalSchedule(3)
    for i in range(7):
        a.choose(i, [STANDING, LEFT_ARM], HEAD)
    a.record(120)
    b = RehearsalSchedule(3)
    b.load_state(a.state(), saved_config=a.config())
    assert b.state() == a.state()
    assert [b.choose(i, [STANDING, LEFT_ARM], HEAD) for i in range(7, 12)] == \
           [a.choose(i, [STANDING, LEFT_ARM], HEAD) for i in range(7, 12)]


# ================================================================ trainer: construction refusals
def test_rehearsal_without_a_gate_is_refused(test_two_stage_ladder):
    # on the S1 ladder the Phase A backstop refuses the ungated trainer first (no budget-only progression)
    with pytest.raises(PPOError, match="R_GATES_REQUIRED"):
        _trainer(gate=None, rehearsal_every=4)
    # on an ungated TEST ladder the backstop passes and the rehearsal rule itself refuses
    with pytest.raises(PPOError, match="needs a capability gate"):
        _trainer(gate=None, rehearsal_every=4, stages=test_two_stage_ladder.stages)


def test_a_gated_trainer_without_a_curriculum_is_refused():
    actor, critic = _nets()
    with pytest.raises(PPOError, match="(needs a curriculum|locomotion training refused)"):
        PPOTrainer(_Env(), actor, critic, PPOConfig(hidden=(8, 8)), seed=0, total_steps=10,
                   stage_budgets={}, curriculum=None, gate=_ScriptedGate(), gate_recheck_steps=10)


# ================================================================ trainer: rehearsal rollouts
def test_a_rehearsal_rollout_runs_under_the_mastered_phase_and_restores_the_current_one(fakes):
    t = _trainer(gate=_ScriptedGate(), rehearsal_every=1, stage=LEFT_ARM, total_steps=ROLL)
    t._mastered = [_mastered_record(STANDING)]
    t.train()
    env = t.env
    assert env.rollouts == [STANDING]                  # the one rollout was a rehearsal of standing
    assert env.sets == [LEFT_ARM, STANDING, LEFT_ARM]  # init, rehearsal phase, then the current phase restored
    assert t.curriculum.stage.id == LEFT_ARM


def test_rehearsal_steps_count_toward_the_run_but_not_the_stage_budget(fakes):
    t = _trainer(gate=_ScriptedGate(), rehearsal_every=1, stage=LEFT_ARM, total_steps=ROLL)
    t._mastered = [_mastered_record(STANDING)]
    t.train()
    assert t.total_valid_steps == ROLL
    assert t._stage_steps == 0
    assert t.rehearsal.rehearsal_rollouts == 1 and t.rehearsal.rehearsal_steps == ROLL


def test_the_current_stage_phase_is_restored_even_when_a_rehearsal_rollout_raises(monkeypatch):
    def boom(env, actor, critic, n, seed, counter):
        raise RuntimeError("rollout crashed")

    monkeypatch.setattr(ppo_mod, "collect_rollout", boom)
    t = _trainer(gate=_ScriptedGate(), rehearsal_every=1, stage=LEFT_ARM, total_steps=ROLL)
    t._mastered = [_mastered_record(STANDING)]
    with pytest.raises(RuntimeError, match="rollout crashed"):
        t.train()
    assert t.env.sets[-1] == LEFT_ARM
    assert t.curriculum.stage.id == LEFT_ARM


def test_each_rollout_record_names_the_stage_it_rehearsed(fakes):
    recs = []
    t = _trainer(gate=_ScriptedGate(), rehearsal_every=2, stage=LEFT_ARM, total_steps=2 * ROLL,
                 on_iteration=recs.append)
    t._mastered = [_mastered_record(STANDING)]
    t.train()
    assert [r["rehearsal_stage"] for r in recs] == [STANDING, None]
    assert [r["mastered"] for r in recs] == [[STANDING], [STANDING]]


def test_an_ungated_run_records_no_mastered_list_and_never_rehearses(fakes, test_two_stage_ladder):
    # Phase A: ungated runs exist only on ungated TEST ladders (the S1 ladder refuses them)
    recs = []
    t = _trainer(gate=None, stage=STANDING, total_steps=2 * ROLL, on_iteration=recs.append,
                 stages=test_two_stage_ladder.stages)
    t.train()
    assert all(r["rehearsal_stage"] is None and r["mastered"] is None for r in recs)
    assert t.env.rollouts == [STANDING, STANDING]


# ================================================================ trainer: retention before advance
def test_a_passed_stage_that_fails_retention_does_not_advance_and_is_not_mastered():
    gate = _ScriptedGate(stage_answers=[True], retention_answers={STANDING: [False]})
    t = _trainer(gate=gate, stage=LEFT_ARM)
    t._mastered = [_mastered_record(STANDING)]
    t._stage_steps = 100 * ROLL
    assert t._maybe_advance_stage() is None
    assert t.curriculum.stage.id == LEFT_ARM
    assert [m["stage_id"] for m in t._mastered] == [STANDING]
    assert t.retention_events[-1]["stage_id"] == STANDING and t.retention_events[-1]["passed"] is False
    assert t._next_gate_at == t._stage_steps + 200       # the held stage is re-checked later


def test_a_passing_retention_advances_and_masters_the_stage_under_its_protocol():
    gate = _ScriptedGate(stage_answers=[True])
    t = _trainer(gate=gate, stage=LEFT_ARM)
    t._mastered = [_mastered_record(STANDING)]
    t._stage_steps = 100 * ROLL
    assert t._maybe_advance_stage() == RIGHT_ARM
    assert [m["stage_id"] for m in t._mastered] == [STANDING, LEFT_ARM]
    assert t._mastered[-1]["protocol_sha256"] == _seal_hash(_proto(LEFT_ARM))
    assert t._stage_steps == 0 and t._next_gate_at == 0


def test_the_first_stage_needs_no_retention_check_because_nothing_is_mastered_yet():
    gate = _ScriptedGate(stage_answers=[True])
    t = _trainer(gate=gate, stage=STANDING)
    t._stage_steps = 100 * ROLL
    assert t._maybe_advance_stage() == LEFT_ARM
    assert gate.retain_calls == []


def test_a_retention_result_under_a_different_protocol_is_a_failure_even_if_it_passes():
    class Drift(_ScriptedGate):
        def retain(self, stage_ids):
            return [_result(sid, True, sha="0" * 64) for sid in stage_ids]

    t = _trainer(gate=Drift(stage_answers=[True]), stage=LEFT_ARM)
    t._mastered = [_mastered_record(STANDING)]
    t._stage_steps = 100 * ROLL
    assert t._maybe_advance_stage() is None
    assert t.retention_events[-1]["protocol_matches"] is False
    assert t.curriculum.stage.id == LEFT_ARM


def test_retention_without_a_retain_method_is_refused_not_advanced_over():
    t = _trainer(gate=lambda sid: _result(sid, True), stage=LEFT_ARM)
    t._mastered = [_mastered_record(STANDING)]
    t._stage_steps = 100 * ROLL
    with pytest.raises(PPOError, match="no retention check"):
        t._maybe_advance_stage()
    assert t.curriculum.stage.id == LEFT_ARM


@pytest.mark.parametrize("bad", [[], "not-a-list", [{"stage_id": STANDING, "passed": True}, {}]])
def test_a_retention_answer_that_does_not_name_every_mastered_stage_is_refused(bad):
    class Bad(_ScriptedGate):
        def retain(self, stage_ids):
            return bad

    t = _trainer(gate=Bad(stage_answers=[True]), stage=LEFT_ARM)
    t._mastered = [_mastered_record(STANDING)]
    t._stage_steps = 100 * ROLL
    with pytest.raises(PPOError):
        t._maybe_advance_stage()
    assert t.curriculum.stage.id == LEFT_ARM


def test_a_retention_exception_propagates_and_never_counts_as_a_pass():
    class Crash(_ScriptedGate):
        def retain(self, stage_ids):
            raise RuntimeError("retention evaluator crashed")

    t = _trainer(gate=Crash(stage_answers=[True]), stage=LEFT_ARM)
    t._mastered = [_mastered_record(STANDING)]
    t._stage_steps = 100 * ROLL
    with pytest.raises(RuntimeError, match="retention evaluator crashed"):
        t._maybe_advance_stage()
    assert t.curriculum.stage.id == LEFT_ARM


def test_retention_deltas_are_recorded_against_the_established_record_for_audit():
    class Shifted(_ScriptedGate):
        def retain(self, stage_ids):
            out = []
            for sid in stage_ids:
                r = _result(sid, True, metrics={"falls": 0.0, "steady": 0.35})
                out.append(r)
            return out

    gate = Shifted(stage_answers=[True])
    t = _trainer(gate=gate, stage=LEFT_ARM)
    t._mastered = [_mastered_record(STANDING)]
    t._stage_steps = 100 * ROLL
    t._maybe_advance_stage()
    ev = t.retention_events[-1]
    assert ev["passed"] is True
    assert ev["established_metrics"] == {"falls": 0.0, "steady": 0.1}
    assert ev["delta"]["steady"] == pytest.approx(0.25)


# ================================================================ trainer: end to end
def test_forgetting_holds_progression_and_rehearsal_repairs_the_forgotten_stage(fakes):
    """Standing is mastered, then the left arm is learned. At the arm's first gate pass standing is found
    forgotten: the arm is HELD (no advance), standing is rehearsed on the cadence while the arm keeps
    training, the arm is re-checked later, and only a passing retention lets the trainer advance."""
    recs = []
    # standing: its own gate passes (no retention yet). Retention of standing then fails once, then passes.
    gate = _ScriptedGate(stage_answers=[True, True, True], retention_answers={STANDING: [False, True]})
    budgets = {s.id: 3 * ROLL for s in M7_S1_STAGES[:-1]}     # 300 steps per gated stage
    t = _trainer(gate=gate, rehearsal_every=2, budgets=budgets, recheck=2 * ROLL,
                 total_steps=40 * ROLL, on_iteration=recs.append, stage=STANDING)
    t.train()

    transitions = [(r["iteration"], r["stage_transition_to"]) for r in recs if r["stage_transition_to"]]
    assert [to for _, to in transitions][:2] == [LEFT_ARM, RIGHT_ARM], transitions

    # the first retention check ran at the arm's first pass and failed: the arm did not advance
    first = t.retention_events[0]
    assert first["stage_id"] == STANDING and first["passed"] is False
    to_right = next(i for i, to in transitions if to == RIGHT_ARM)
    # no advance past the arm until a retention check of standing passed
    passing = [e for e in t.retention_events if e["stage_id"] == STANDING and e["passed"]]
    assert passing, "standing was never re-verified"
    # while the arm was held, standing was rehearsed on the cadence
    held = [r for r in recs if r["stage"] == LEFT_ARM and r["iteration"] < to_right]
    assert any(r["rehearsal_stage"] == STANDING for r in held), "forgotten stage was never rehearsed while held"
    assert t.total_valid_steps == 40 * ROLL
    assert [m["stage_id"] for m in t._mastered][:2] == [STANDING, LEFT_ARM]


def test_a_retention_failure_after_mastery_advances_only_once_the_retention_passes(fakes):
    gate = _ScriptedGate(stage_answers=[True, True], retention_answers={STANDING: [False, True]})
    t = _trainer(gate=gate, rehearsal_every=0, stage=STANDING, recheck=50, total_steps=10 ** 9)
    t._stage_steps = 100 * ROLL
    assert t._maybe_advance_stage() == LEFT_ARM          # standing passes, nothing mastered yet
    t._stage_steps = 300 * ROLL
    assert t._maybe_advance_stage() is None              # left arm passes, standing forgotten: hold
    assert t.curriculum.stage.id == LEFT_ARM
    t._stage_steps = 300 * ROLL + 50
    assert t._maybe_advance_stage() == RIGHT_ARM         # re-checked: standing retained, advance
    assert [m["stage_id"] for m in t._mastered] == [STANDING, LEFT_ARM]


# ================================================================ resume
def test_the_mastered_record_and_rehearsal_position_survive_a_checkpoint_round_trip():
    t = _trainer(gate=_ScriptedGate(), rehearsal_every=3, stage=LEFT_ARM)
    t._mastered = [_mastered_record(STANDING)]
    t.rehearsal.choose(0, [STANDING], LEFT_ARM)
    t.rehearsal.record(100)
    state = t.rng_state()
    t2 = _trainer(gate=_ScriptedGate(), rehearsal_every=3, stage=LEFT_ARM)
    t2.load_rng_state(state)
    assert t2._mastered == t._mastered
    assert t2.rehearsal.state() == t.rehearsal.state()


def test_a_resumed_stage_without_a_mastered_record_is_refused_at_train(fakes):
    t = _trainer(gate=_ScriptedGate(), rehearsal_every=2, stage=LEFT_ARM, total_steps=ROLL)
    t.load_rng_state({"total_valid_steps": 500, "iteration": 5})   # pre-retention checkpoint
    with pytest.raises(PPOError, match="refusing to train over an unverified retention state"):
        t.train()
    assert t.env.rollouts == []


def test_a_mastered_record_that_disagrees_with_the_curriculum_position_is_refused(fakes):
    t = _trainer(gate=_ScriptedGate(), rehearsal_every=0, stage=LEFT_ARM, total_steps=ROLL)
    t._mastered = [_mastered_record(LEFT_ARM)]       # claims the arm is mastered while sitting on it
    with pytest.raises(PPOError, match="does not match the curriculum position"):
        t.train()


def test_a_resumed_rehearsal_sequence_continues_exactly_where_it_stopped():
    straight = RehearsalSchedule(2)
    seq = [straight.choose(i, [STANDING, LEFT_ARM], HEAD) for i in range(10)]
    first = RehearsalSchedule(2)
    part = [first.choose(i, [STANDING, LEFT_ARM], HEAD) for i in range(5)]
    resumed = RehearsalSchedule(2)
    resumed.load_state(first.state(), saved_config=first.config())
    rest = [resumed.choose(i, [STANDING, LEFT_ARM], HEAD) for i in range(5, 10)]
    assert part + rest == seq


def test_a_checkpoint_saved_under_another_cadence_is_refused_on_load():
    saved = _trainer(gate=_ScriptedGate(), rehearsal_every=4, stage=LEFT_ARM)
    state = saved.rng_state()
    other = _trainer(gate=_ScriptedGate(), rehearsal_every=2, stage=LEFT_ARM)
    with pytest.raises(PPOError, match="refusing to change the schedule"):
        other.load_rng_state(state)


# ================================================================ CapabilityGate.retain (evaluation side)
def _gate_fakes(tmp_path, *, s1_pass=True, standing_pass=True, checkpointer=None, recorder=None,
                mutate=None):
    actor, _ = _nets()

    def fake_s1(checkpoint, stage_id, *, policy, episodes, seed_base, **kw):
        if mutate is not None:
            mutate(policy)
        return {"stage_id": stage_id, "mastered": s1_pass, "seeds": list(range(seed_base, seed_base + episodes)),
                "joints": {}, "posture": {"chest_up_z_min": 0.95}, "falls": {"count": 0}}

    def fake_standing(a, **kw):
        if mutate is not None:
            mutate(a)
        proto = rt.protocol(kw["upright_assist"])
        return {"protocol": proto, "protocol_sha256": _seal_hash(proto), "seeds": [97010000 + i for i in range(12)],
                "criteria": {}, "policy": {"net_displacement_m_mean": 0.0, "reward_total_mean": 1.0,
                                           "falls_total": 0, "episodes": 12},
                "zero_action": {"net_displacement_m_mean": 0.0, "reward_total_mean": 1.0,
                                "falls_total": 0, "episodes": 12},
                "passed": standing_pass}

    cg = gt.CapabilityGate(tmp_path / "run", actor=actor, training_steps=lambda: 77, iteration=lambda: 3,
                           checkpointer=checkpointer, recorder=recorder,
                           s1_evaluate=fake_s1, standing_evaluate=fake_standing)
    return cg, actor


def test_retain_re_evaluates_without_checkpointing_registering_or_advancing_anything(tmp_path):
    saved, recorded = [], []
    cg, _ = _gate_fakes(tmp_path, checkpointer=lambda *a: saved.append(a) or {"path": "x"},
                           recorder=lambda r: recorded.append(r) or r)
    out = cg.retain([STANDING, LEFT_ARM])
    assert [r["stage_id"] for r in out] == [STANDING, LEFT_ARM]
    assert all(r["kind"] == gt.KIND_RETENTION and r["checkpoint"] is None for r in out)
    assert saved == [] and recorded == []
    assert cg.results == []                        # stage results are untouched
    assert [r["stage_id"] for r in cg.retention_results] == [STANDING, LEFT_ARM]
    logged = gt.read_gate_log(tmp_path / "run")
    assert [r["kind"] for r in logged] == [gt.KIND_RETENTION, gt.KIND_RETENTION]


def test_a_stage_gate_result_is_still_checkpointed_and_recorded_as_before(tmp_path):
    saved = []
    cg, _ = _gate_fakes(tmp_path, checkpointer=lambda sid, steps: saved.append((sid, steps)) or {"path": "p"})
    res = cg(LEFT_ARM)
    assert res["kind"] == gt.KIND_STAGE and res["checkpoint"] == {"path": "p"}
    assert saved == [(LEFT_ARM, 77)]


def test_retain_refuses_an_evaluation_that_changes_the_policy(tmp_path):
    import torch

    def mutate(a):
        with torch.no_grad():
            a.log_std.add_(1.0)

    cg, _ = _gate_fakes(tmp_path, mutate=mutate)
    with pytest.raises(gt.GateError, match="changed the policy"):
        cg.retain([LEFT_ARM])
    assert gt.read_gate_log(tmp_path / "run") == []


def test_a_failed_retention_re_check_is_logged_with_its_verdict(tmp_path):
    cg, _ = _gate_fakes(tmp_path, standing_pass=False)
    out = cg.retain([STANDING])
    assert out[0]["passed"] is False
    assert gt.read_gate_log(tmp_path / "run")[0]["passed"] is False
