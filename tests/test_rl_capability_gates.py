"""Capability gates (progression plan). Pure decision logic over verdict dicts: no env, no training."""
import pytest

from playground.rl import capability_gates as cg
from playground.rl.curriculum import M7_S1_STAGES

LIMBS = cg.S1_MEMBERS["limb_control"]
HEAD_TRUNK = cg.S1_MEMBERS["head_trunk"]


def _v(mastered: bool, stage_id: str = "x") -> dict:
    return {"stage_id": stage_id, "mastered": mastered}


def _all(mastered: bool) -> dict:
    return {s: _v(mastered, s) for s in LIMBS + HEAD_TRUNK}


def test_the_ladder_has_six_stages_in_the_owners_order():
    assert [s.id for s in cg.CAPABILITY_LADDER] == [
        "limb_control", "head_trunk", "balance_shift", "coordinated_standing", "recovery", "walking"]
    assert [s.order for s in cg.CAPABILITY_LADDER] == [1, 2, 3, 4, 5, 6]


def test_every_prerequisite_is_an_earlier_stage():
    seen = []
    for st in cg.CAPABILITY_LADDER:
        assert set(st.prerequisites) <= set(seen), st.id
        seen.append(st.id)


def test_every_s1_member_is_a_real_s1_stage():
    ids = {s.id for s in M7_S1_STAGES}
    for st in cg.CAPABILITY_LADDER:
        assert set(st.members) <= ids, st.id


def test_stages_without_an_evaluator_are_blocked_and_name_their_blocker():
    for sid in ("balance_shift", "coordinated_standing", "recovery", "walking"):
        out = cg.evaluate_stage(sid, passed={"limb_control", "head_trunk"}, verdicts=_all(True))
        assert out["status"] == "blocked", sid
        assert out["reason"], sid


def test_a_blocked_stage_cannot_pass_even_with_every_verdict_mastered():
    out = cg.evaluate_stage("balance_shift", passed={"limb_control", "head_trunk"}, verdicts=_all(True))
    assert out["status"] == "blocked"


def test_limb_control_passes_only_when_every_limb_stage_is_mastered():
    verdicts = {s: _v(True, s) for s in LIMBS}
    assert cg.evaluate_stage("limb_control", set(), verdicts)["status"] == "passed"


def test_limb_control_is_pending_while_a_member_has_no_verdict():
    verdicts = {s: _v(True, s) for s in LIMBS[:-1]}
    out = cg.evaluate_stage("limb_control", set(), verdicts)
    assert out["status"] == "pending" and out["pending"] == [LIMBS[-1]]


def test_one_unmastered_member_fails_the_gate():
    verdicts = {s: _v(True, s) for s in LIMBS}
    verdicts[LIMBS[1]] = _v(False, LIMBS[1])
    out = cg.evaluate_stage("limb_control", set(), verdicts)
    assert out["status"] == "failed" and LIMBS[1] in out["reason"]


def test_a_verdict_without_an_explicit_true_is_not_a_pass():
    verdicts = {s: _v(True, s) for s in LIMBS}
    verdicts[LIMBS[0]] = {"stage_id": LIMBS[0], "mastered": "yes"}     # not the boolean True
    assert cg.evaluate_stage("limb_control", set(), verdicts)["status"] == "failed"


def test_head_trunk_is_locked_until_limb_control_has_passed():
    out = cg.evaluate_stage("head_trunk", passed=set(), verdicts=_all(True))
    assert out["status"] == "locked"
    assert "limb_control" in out["reason"]


def test_head_trunk_passes_after_its_prerequisite_is_recorded_passed():
    verdicts = {s: _v(True, s) for s in HEAD_TRUNK}
    assert cg.evaluate_stage("head_trunk", passed={"limb_control"}, verdicts=verdicts)["status"] == "passed"


def test_next_stage_points_at_the_first_unpassed_capability():
    out = cg.next_stage(passed=set(), verdicts={})
    assert out["stage"] == "limb_control" and out["status"] == "pending"
    out = cg.next_stage(passed={"limb_control"}, verdicts={})
    assert out["stage"] == "head_trunk" and out["status"] == "pending"


def test_next_stage_reports_the_blocker_once_the_passable_stages_are_done():
    out = cg.next_stage(passed={"limb_control", "head_trunk"}, verdicts={})
    assert out["stage"] == "balance_shift" and out["status"] == "blocked"


def test_locomotion_never_starts_before_c1_to_c5_are_all_passed():
    ok, why = cg.may_start_locomotion({"limb_control", "head_trunk"})
    assert ok is False and "balance_shift" in why
    ok, _ = cg.may_start_locomotion({"limb_control", "head_trunk", "balance_shift",
                                     "coordinated_standing", "recovery"})
    assert ok is True


def test_unknown_stage_is_refused_loudly():
    with pytest.raises(ValueError):
        cg.evaluate_stage("warp_drive", set(), {})


def test_no_gate_is_marked_passable_without_an_s1_verdict_for_its_members():
    for st in cg.CAPABILITY_LADDER:
        if st.gate == cg.S1_GATE:
            out = cg.evaluate_stage(st.id, passed=set(st.prerequisites), verdicts={})
            assert out["status"] == "pending", st.id
