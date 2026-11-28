"""Phase A: the continuation policy, the curriculum identity record and the fail-closed checkpoint writer.

Unit level. Entry-point behaviour (CLI, Python lifecycle, dashboard, live session) is proven in
tests/test_lifecycle_e2e.py, tests/test_brain_lineage_guard.py, tests/test_brains_api.py and
tests/test_rl_live_session.py. Nothing here opens the S1 launch flag.
"""
import json
from dataclasses import replace

import pytest
from _curriculum_testing import TWO_STAGE_LADDER_ID, ZERO_TARGET_LADDER_ID, identity

from playground.rl import continuation_policy as cp
from playground.rl import curriculum as cur
from playground.rl.checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from playground.rl.env import LocoEnv
from playground.rl.ppo import Critic, PPOConfig, PPOError, PPOTrainer, TanhGaussianActor

EVIDENCE = {"mastered": [{"stage_id": "standing", "protocol_sha256": "a" * 64, "metrics": {"falls": 0.0}}],
            "decisions": [{"stage_id": "standing", "gate": "standing_retention", "passed": True,
                           "protocol_sha256": "a" * 64, "training_steps": 10, "metrics": {}}]}


def _rules(d):
    return [x["rule"] for x in d.details]


# ------------------------------------------------------------------ registry (no fixtures requested)
def test_the_production_registry_is_exactly_m7_s1_and_no_test_ladder_exists():
    assert set(cur.STAGE_LADDERS) == {"m7_s1", "m7_pb"}      # m7_pb added in M-B7.4 (decision D2)
    assert cp.TEST_LADDERS == {}
    with pytest.raises(ValueError):
        cp.resolve_ladder("zero_test")


def test_production_ladders_resolve_explicitly_and_unknown_ids_are_refused():
    assert cp.resolve_ladder("walking").stages == tuple(cur.DEFAULT_STAGES)
    assert cp.resolve_ladder("default").id == "walking"
    assert cp.resolve_ladder("m7_s1").stages == tuple(cur.M7_S1_STAGES)
    live = cp.resolve_ladder(cp.live_ladder_id("m7_s1_head"))
    assert [s.id for s in live.stages] == ["standing", "m7_s1_head"] and live.s1_family
    for bad in ("", None, "nonsense", cp.live_ladder_id("standing"), cp.live_ladder_id("nope")):
        with pytest.raises(ValueError):
            cp.resolve_ladder(bad)


# ------------------------------------------------------------------ the fingerprint
def test_the_fingerprint_is_deterministic_and_covers_ids_phases_and_readiness_only():
    stages = cur.M7_S1_STAGES
    fp = cp.ladder_fingerprint(stages)
    assert fp == cp.ladder_fingerprint(tuple(stages)) and len(fp) == 64
    assert cp.ladder_version(stages) == f"v1-{fp[:12]}"
    s0 = stages[0]
    assert cp.ladder_fingerprint((replace(s0, duration_decisions=1),) + stages[1:]) == fp   # durations excluded
    assert cp.ladder_fingerprint((replace(s0, id="x"),) + stages[1:]) != fp
    assert cp.ladder_fingerprint((replace(s0, env_ready=False),) + stages[1:]) != fp
    assert cp.ladder_fingerprint((replace(s0, phase={**s0.phase, "upright_assist": 0.5}),) + stages[1:]) != fp
    assert cp.ladder_fingerprint(stages[::-1]) != fp                                          # order matters


# ------------------------------------------------------------------ the identity record
def test_an_identity_names_ladder_version_stage_and_gate_evidence():
    rec = identity("m7_s1", 2, EVIDENCE)
    assert rec["schema"] == "curriculum_identity/1"
    assert rec["ladder_id"] == "m7_s1" and rec["stage_index"] == 2 and rec["stage_id"] == "m7_s1_right_arm"
    assert rec["ladder_fingerprint"] == cp.ladder_fingerprint(cur.M7_S1_STAGES)
    assert rec["gate_evidence"]["mastered"][0]["stage_id"] == "standing"
    assert rec["gate_evidence"]["decisions"][0]["passed"] is True
    assert cp.validate_identity(rec) == [] and cp.check_identity(rec) == []


@pytest.mark.parametrize("index", [-1, 8, "1", None])
def test_an_identity_outside_its_ladder_cannot_be_built(index):
    with pytest.raises(cp.PolicyError):
        cp.make_identity(cp.resolve_ladder("m7_s1"), index)


@pytest.mark.parametrize("mutate", [
    lambda r: r.pop("schema"),
    lambda r: r.update(schema="curriculum_identity/0"),
    lambda r: r.pop("ladder_fingerprint"),
    lambda r: r.update(stage_index="2"),
    lambda r: r.update(stage_index=True),
    lambda r: r.update(gate_evidence={"mastered": []}),
])
def test_a_malformed_identity_is_reported(mutate):
    rec = identity("m7_s1", 2)
    mutate(rec)
    assert cp.validate_identity(rec)
    assert cp.check_identity(rec)[0][0] == cp.R_LEGACY_UNSUPPORTED


def test_a_changed_curriculum_and_a_wrong_stage_are_refused():
    rec = identity("m7_s1", 2)
    assert cp.check_identity({**rec, "ladder_fingerprint": "0" * 64})[0][0] == cp.R_CURRICULUM_VERSION
    assert cp.check_identity({**rec, "ladder_id": "retired"})[0][0] == cp.R_CURRICULUM_VERSION
    assert cp.check_identity({**rec, "stage_index": 3})[0][0] == cp.R_STAGE_MISMATCH
    assert cp.check_identity({**rec, "stage_index": 99})[0][0] == cp.R_STAGE_MISMATCH


# ------------------------------------------------------------------ the decision (production, S1 closed)
def test_every_production_training_route_refuses_today():
    walking = cp.decide("cli", "fresh", ladder_id="walking")
    assert _rules(walking) == [cp.R_GATES_REQUIRED, cp.R_LOCOMOTION_REFUSED]
    s1_cli = cp.decide("cli", "fresh", ladder_id="m7_s1")
    assert _rules(s1_cli) == [cp.R_S1_LAUNCH_BLOCKED]                   # the gated CLI route needs only S1
    live = cp.decide("live", "fresh", ladder_id=cp.live_ladder_id("m7_s1_left_arm"))
    assert _rules(live) == [cp.R_S1_LAUNCH_BLOCKED, cp.R_GATES_REQUIRED]
    assert _rules(cp.decide("live", "fresh", ladder_id="walking")) == [cp.R_GATES_REQUIRED,
                                                                         cp.R_LOCOMOTION_REFUSED]
    meta = {cp.IDENTITY_KEY: identity("m7_s1", 1, EVIDENCE)}
    for op in ("resume", "continue_fork", "transfer_fork"):
        d = cp.decide("lifecycle", op, source_meta=meta)
        assert _rules(d) == [cp.R_S1_LAUNCH_BLOCKED, cp.R_GATES_REQUIRED, cp.R_GATED_LINEAGE], op
    for d in (walking, s1_cli, live):
        assert d.accepted is False and d.rule == d.details[0]["rule"]


def test_a_legacy_source_is_refused_on_every_route_and_operation():
    for route in ("cli", "lifecycle"):
        for op in ("resume", "continue_fork", "transfer_fork"):
            for meta in (None, {}, {"curriculum": {"stage_id": "sustained", "index": 2}}):
                d = cp.decide(route, op, source_meta=meta)
                assert _rules(d) == [cp.R_LEGACY_UNSUPPORTED], (route, op, meta)


def test_a_source_cannot_be_continued_on_another_ladder(test_only_ladder):
    meta = {cp.IDENTITY_KEY: identity(ZERO_TARGET_LADDER_ID, 0)}
    assert cp.decide("cli", "resume", ladder_id=ZERO_TARGET_LADDER_ID, source_meta=meta).accepted
    d = cp.decide("cli", "resume", ladder_id="m7_s1", source_meta=meta)
    assert d.rule == cp.R_CURRICULUM_VERSION and "not 'm7_s1'" in d.message


def test_bad_routes_and_operations_are_refused():
    assert cp.decide("cron", "fresh", ladder_id="walking").rule == cp.R_BAD_INPUT
    assert cp.decide("cli", "reboot", ladder_id="walking").rule == cp.R_BAD_INPUT
    assert cp.decide("live", "resume", source_meta={}).rule == cp.R_BAD_INPUT
    assert cp.decide("cli", "fresh", ladder_id=None).rule == cp.R_CURRICULUM_VERSION


def test_a_test_ladder_is_accepted_everywhere_and_resumes_at_its_recorded_stage(test_two_stage_ladder):
    for route in ("cli", "lifecycle", "live"):
        assert cp.decide(route, "fresh", ladder_id=TWO_STAGE_LADDER_ID).accepted, route
    meta = {cp.IDENTITY_KEY: identity(TWO_STAGE_LADDER_ID, 1)}
    resume = cp.decide("lifecycle", "resume", source_meta=meta)
    assert resume.accepted and resume.start_index == 1 and resume.ladder.id == TWO_STAGE_LADDER_ID
    assert cp.decide("lifecycle", "transfer_fork", source_meta=meta).start_index == 0


def test_gate_state_in_the_trainer_state_alone_still_marks_a_gated_lineage(test_only_ladder):
    meta = {cp.IDENTITY_KEY: identity(ZERO_TARGET_LADDER_ID, 0)}
    for state in ({"_gated": True}, {"_mastered": [{"stage_id": "standing"}]}, {"_next_gate_at": 5},
                  {"_rehearsal": {"every": 3}}):
        assert _rules(cp.decide("lifecycle", "resume", source_meta=meta, source_trainer_state=state)) == \
            [cp.R_GATED_LINEAGE], state


def test_locomotion_on_a_test_ladder_depends_only_on_capability_evidence(test_locomotion_ladder, monkeypatch):
    from playground.rl import capability_gates as cg
    assert _rules(cp.decide("live", "fresh", ladder_id=test_locomotion_ladder.id)) == [cp.R_LOCOMOTION_REFUSED]
    from _curriculum_testing import CAPABILITY_C1_TO_C5
    monkeypatch.setattr(cg, "capability_evidence", lambda: set(CAPABILITY_C1_TO_C5))
    assert cp.decide("live", "fresh", ladder_id=test_locomotion_ladder.id).accepted


# ------------------------------------------------------------------ the trainer backstop
def test_the_backstop_refuses_ungated_multistage_production_ladders_only(test_two_stage_ladder):
    assert cp.trainer_refusal(cur.M7_S1_STAGES, gated=False).startswith(cp.R_GATES_REQUIRED)
    assert cp.trainer_refusal(cur.DEFAULT_STAGES, gated=False).startswith(cp.R_GATES_REQUIRED)
    assert cp.trainer_refusal(cur.m7_s1_limb_ladder("m7_s1_head"), gated=False).startswith(cp.R_GATES_REQUIRED)
    assert cp.trainer_refusal(cur.M7_S1_STAGES, gated=True) is None
    assert cp.trainer_refusal(cur.M7_S1_STAGES[:1], gated=False) is None                 # no progression
    assert cp.trainer_refusal(test_two_stage_ladder.stages, gated=False) is None
    assert cp.trainer_refusal(None, gated=False) is None          # the locomotion guard refuses this case


def test_an_unregistered_multistage_ladder_is_refused_by_the_backstop():
    stages = (cur.M7_S1_STAGES[0], replace(cur.M7_S1_STAGES[0], id="other"))
    with pytest.raises(PPOError, match=cp.R_GATES_REQUIRED):
        PPOTrainer(None, TanhGaussianActor(68, 14, hidden=(8, 8), seed=1), Critic(68, hidden=(8, 8), seed=1),
                   PPOConfig(hidden=(8, 8)), seed=0, total_steps=1,
                   curriculum=cur.Curriculum(None, stages=list(stages)))


# ------------------------------------------------------------------ the writer fails closed
def _nets(env):
    return TanhGaussianActor(env.obs_dim, env.action_dim, seed=3), Critic(env.obs_dim, seed=3)


@pytest.mark.usefixtures("no_training")   # builds an env for its contract: no settle, no simulation
def test_the_writer_refuses_a_checkpoint_without_identity_and_writes_nothing(tmp_path):
    env = LocoEnv()
    actor, critic = _nets(env)
    for bad in (None, {}, {"schema": "curriculum_identity/1"}):
        with pytest.raises(CheckpointError, match="curriculum identity"):
            save_checkpoint(tmp_path / "x" / "c.json", actor=actor, critic=critic, env=env, curriculum_identity=bad)
    with pytest.raises(CheckpointError, match="not inside extra_meta"):
        save_checkpoint(tmp_path / "x" / "c.json", actor=actor, critic=critic, env=env,
                        curriculum_identity=identity("m7_s1", 0),
                        extra_meta={cp.IDENTITY_KEY: identity("m7_s1", 0)})
    assert not (tmp_path / "x").exists()


@pytest.mark.usefixtures("no_training")   # builds an env for its contract: no settle, no simulation
def test_the_identity_is_sealed_into_the_checkpoint_and_survives_loading(tmp_path):
    env = LocoEnv()
    actor, critic = _nets(env)
    rec = identity("m7_s1", 3, EVIDENCE)
    save_checkpoint(tmp_path / "c.json", actor=actor, critic=critic, env=env, curriculum_identity=rec)
    body = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    assert body["meta"][cp.IDENTITY_KEY] == rec
    assert load_checkpoint(tmp_path / "c.json", env=env)["meta"][cp.IDENTITY_KEY] == rec


@pytest.mark.usefixtures("no_training")   # builds an env for its contract: no settle, no simulation
def test_a_legacy_checkpoint_still_loads_read_only(tmp_path):
    """Reading is unaffected: a checkpoint without identity verifies and loads exactly as before."""
    from _curriculum_testing import write_legacy_checkpoint
    env = LocoEnv()
    actor, critic = _nets(env)
    save_checkpoint(tmp_path / "c.json", actor=actor, critic=critic, env=env, curriculum_identity=identity("m7_s1", 0))
    write_legacy_checkpoint(tmp_path / "c.json")
    out = load_checkpoint(tmp_path / "c.json", env=env)
    assert cp.IDENTITY_KEY not in out["meta"]


# ------------------------------------------------------------------ the live writer records the identity
@pytest.mark.usefixtures("no_training")   # builds an env for its contract: no settle, no simulation
def test_the_live_session_saver_records_the_ladder_identity(tmp_path, test_two_stage_ladder):
    from playground.rl_live.interop import build_session_env, save_session_checkpoint
    env, curriculum = build_session_env(ladder_id=TWO_STAGE_LADDER_ID)
    assert [s.id for s in curriculum.stages] == ["standing", "test_hold"]
    actor, critic = _nets(env)
    trainer = PPOTrainer(env, actor, critic, PPOConfig(rollout_steps=8), seed=1, total_steps=8,
                         curriculum=curriculum)
    curriculum.select(1)
    out = save_session_checkpoint(tmp_path / "c.json", trainer=trainer, curriculum=curriculum, seed=1, name="n",
                                  total_steps=8, stage_budgets={}, ppo_cfg_dict={}, ladder_id=TWO_STAGE_LADDER_ID)
    rec = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))["meta"][cp.IDENTITY_KEY]
    assert out["bytes"] > 0 and rec["ladder_id"] == TWO_STAGE_LADDER_ID and rec["stage_index"] == 1
    with pytest.raises(CheckpointError):
        save_session_checkpoint(tmp_path / "d.json", trainer=trainer, curriculum=curriculum, seed=1, name="n",
                                total_steps=8, stage_budgets={}, ppo_cfg_dict={})        # no ladder: refused
    assert not (tmp_path / "d.json").exists()
