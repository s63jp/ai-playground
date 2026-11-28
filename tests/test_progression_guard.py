"""Progression safety: locomotion is refused without recorded capability evidence, the guard is central,
read-only surfaces stay available, checkpoint curriculum identity is preserved, and environment
readiness is never reported as mastery.

Nothing here trains. Trainers are constructed only to exercise the guard, which refuses before any
environment step runs.
"""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from playground.dashboard.server import create_app
from playground.rl import capability_gates as cg
from playground.rl import curriculum as cur
from playground.rl import progression_report as pr
from playground.rl.curriculum import Curriculum, DEFAULT_STAGES, M7_S1_STAGES
from playground.rl.ppo import Critic, PPOConfig, PPOError, PPOTrainer, TanhGaussianActor

ROOT = Path(__file__).resolve().parents[1]
ALL_C1_C5 = {"limb_control", "head_trunk", "balance_shift", "coordinated_standing", "recovery"}


def _trainer(curriculum):
    actor = TanhGaussianActor(68, 14, hidden=(8, 8), seed=1)
    critic = Critic(68, hidden=(8, 8), seed=1)
    return PPOTrainer(None, actor, critic, PPOConfig(hidden=(8, 8)), seed=0, total_steps=1,
                      curriculum=curriculum)


# ----------------------------------------------------------------- 1. locomotion is refused without evidence
def test_walking_ladder_is_refused_without_evidence():
    with pytest.raises(PPOError, match="locomotion training refused"):
        _trainer(Curriculum(None, stages=list(DEFAULT_STAGES)))


def test_no_curriculum_is_refused_fail_closed():
    with pytest.raises(PPOError, match="locomotion training refused"):
        _trainer(None)


def test_the_m7_limb_ladder_is_not_locomotion_but_needs_its_gates():
    """The limb ladder passes the locomotion rule; Phase A refuses it ungated (no budget-only progression)."""
    assert cg.requests_locomotion(M7_S1_STAGES) is False
    with pytest.raises(PPOError, match="R_GATES_REQUIRED") as e:
        _trainer(Curriculum(None, stages=list(M7_S1_STAGES)))
    assert "locomotion" not in str(e.value)


def test_a_stage_without_an_explicit_target_velocity_counts_as_locomotion():
    from playground.rl.curriculum import Stage
    no_target = (Stage("x", "x", "x", 10, {"upright_assist": 0.0}, True),)
    assert cg.requests_locomotion(no_target) is True


def test_reserved_stages_do_not_count_toward_locomotion():
    from playground.rl.curriculum import Stage
    reserved_only = (Stage("r", "r", "r", 0, {"target_velocity": [0.5, 0.0, 0.0]}, False),)
    assert cg.requests_locomotion(reserved_only) is False


# ----------------------------------------------------------------- 2. allowed only with the required evidence
def test_walking_with_full_evidence_passes_the_locomotion_rule_but_still_needs_gates(monkeypatch):
    """Strict Phase A gating (rev 2, R3): C1-C5 evidence satisfies the locomotion prerequisite, but the walking
    ladder has no gait gate, so budget-only progression through it is still refused everywhere."""
    from playground.rl import continuation_policy as cp
    monkeypatch.setattr(cg, "capability_evidence", lambda: set(ALL_C1_C5))
    assert cg.locomotion_refusal(DEFAULT_STAGES) is None
    with pytest.raises(PPOError, match="R_GATES_REQUIRED"):
        _trainer(Curriculum(None, stages=list(DEFAULT_STAGES)))
    for route, op in (("cli", "fresh"), ("live", "fresh")):
        d = cp.decide(route, op, ladder_id=cp.WALKING)
        assert [x["rule"] for x in d.details] == [cp.R_GATES_REQUIRED], (route, d.details)


def test_partial_evidence_still_refuses_and_names_the_missing_capability(monkeypatch):
    monkeypatch.setattr(cg, "capability_evidence", lambda: ALL_C1_C5 - {"recovery"})
    with pytest.raises(PPOError, match="recovery"):
        _trainer(Curriculum(None, stages=list(DEFAULT_STAGES)))


def test_no_current_evidence_store_exists_and_c3_to_c5_cannot_pass():
    assert cg.capability_evidence() == set()
    for sid in ("balance_shift", "coordinated_standing", "recovery"):
        assert cg.evaluate_stage(sid, set(ALL_C1_C5), {})["status"] == "blocked"


# ----------------------------------------------------------------- 3. central enforcement, no bypass path
def test_every_training_entry_point_constructs_the_guarded_trainer():
    """A bypass would need its own rollout loop. Only ppo.py may run collect_rollout/ppo_update, and
    each launch path must construct PPOTrainer (where the guard lives)."""
    launchers = {
        "scripts/rl_ppo.py": ROOT / "scripts" / "rl_ppo.py",
        "rl_live interop (dashboard live session)": ROOT / "playground" / "rl_live" / "interop.py",
        "brain resume/fork": ROOT / "playground" / "brains" / "resume.py",
    }
    for label, path in launchers.items():
        assert "PPOTrainer(" in path.read_text(encoding="utf-8"), label
    loop_owner = ROOT / "playground" / "rl" / "ppo.py"
    for py in (ROOT / "playground").rglob("*.py"):
        if py == loop_owner or "__pycache__" in py.parts:
            continue
        text = py.read_text(encoding="utf-8", errors="ignore")
        assert "ppo_update(" not in text and "collect_rollout(" not in text, f"direct loop in {py}"


def test_the_guard_lives_in_the_trainer_constructor():
    src = (ROOT / "playground" / "rl" / "ppo.py").read_text(encoding="utf-8")
    init = src[src.index("    def __init__(self, env, actor: TanhGaussianActor"):]
    init = init[:init.index("        self.env = env")]
    assert "locomotion_refusal" in init
    assert "trainer_refusal" in init          # Phase A backstop: no budget-only progression


# ----------------------------------------------------------------- 4. read-only operations stay available
@pytest.fixture
def client(cfg, db):
    return TestClient(create_app(cfg, db))


def test_the_curriculum_report_route_answers_and_permits_nothing(client):
    res = client.get("/api/rl/curriculum")
    assert res.status_code == 200, res.text
    body = res.json()
    assert [lad["ladder"] for lad in body["ladders"]] == ["walking", "m7_s1", "capability"]
    for lad in body["ladders"]:
        for st in lad["stages"]:
            assert st["progression_permitted"] is False
            assert st["mastered"] is False
    assert body["stages_ladder"] == "walking"


def test_the_capability_read_route_still_answers(client):
    assert client.get("/api/studio/curriculum").status_code == 200


# ----------------------------------------------------------------- 5. readiness is not mastery
def test_environment_readiness_is_reported_separately_from_mastery():
    walking = pr.walking_ladder()
    standing = next(s for s in walking["stages"] if s["id"] == "standing")
    assert standing["environment_configured"] is True
    assert standing["mastered"] is False
    assert standing["gate_passed"] is None
    assert standing["progression_permitted"] is False


def test_a_gate_pass_without_retention_is_not_mastery():
    report = pr.build_report(verdicts={"m7_s1_left_arm": {"mastered": True}})
    arm = next(s for s in report["ladders"][1]["stages"] if s["id"] == "m7_s1_left_arm")
    assert arm["environment_configured"] is True
    assert arm["gate_passed"] is True
    assert arm["retention_holding"] is None
    assert arm["mastered"] is False
    assert arm["progression_permitted"] is False


def test_no_stage_is_reported_mastered_or_permitted_without_evidence():
    report = pr.build_report()
    for lad in report["ladders"]:
        for st in lad["stages"]:
            assert st["mastered"] is False and st["progression_permitted"] is False


# ----------------------------------------------------------------- 6. checkpoint curriculum identity
def _write_checkpoint(path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": "x", "meta": meta}), encoding="utf-8")
    return path


def test_a_recorded_ladder_is_the_checkpoints_identity(tmp_path):
    p = _write_checkpoint(tmp_path / "limb" / "ckpt.json",
                          {"stage_ladder": "m7_s1", "curriculum": {"stage_id": "m7_s1_left_arm"}})
    assert pr.checkpoint_ladder(p) == {"ladder": "m7_s1", "source": "recorded",
                                       "stage_id": "m7_s1_left_arm"}


def test_the_cli_walking_name_maps_to_the_walking_ladder(tmp_path):
    p = _write_checkpoint(tmp_path / "walk" / "ckpt.json",
                          {"stage_ladder": "default", "curriculum": {"stage_id": "sustained"}})
    assert pr.checkpoint_ladder(p)["ladder"] == pr.WALKING


def test_a_limb_checkpoint_is_never_mislabelled_as_walking_via_the_run_config(tmp_path):
    p = _write_checkpoint(tmp_path / "run" / "ckpt.json", {"curriculum": {"stage_id": "m7_s1_head"}})
    (tmp_path / "run" / "config.json").write_text(json.dumps({"stage_ladder": "m7_s1"}), encoding="utf-8")
    assert pr.checkpoint_ladder(p)["ladder"] == "m7_s1"


def test_a_shared_stage_id_is_never_guessed(tmp_path):
    p = _write_checkpoint(tmp_path / "old" / "ckpt.json", {"curriculum": {"stage_id": "standing"}})
    out = pr.checkpoint_ladder(p)
    assert out["ladder"] is None and out["source"] == "unrecorded"


def test_an_unreadable_checkpoint_has_no_identity(tmp_path):
    assert pr.checkpoint_ladder(tmp_path / "missing.json")["ladder"] is None


def test_checkpoint_identity_reader_writes_nothing(tmp_path):
    p = _write_checkpoint(tmp_path / "r" / "ckpt.json", {"stage_ladder": "m7_s1"})
    before = sorted(str(x.relative_to(tmp_path)) for x in tmp_path.rglob("*"))
    pr.checkpoint_ladder(p)
    assert sorted(str(x.relative_to(tmp_path)) for x in tmp_path.rglob("*")) == before


# ----------------------------------------------------------------- 7. lineage resume keeps its own ladder
def test_a_recorded_limb_lineage_resolves_to_the_limb_ladder():
    assert pr.ladder_from_meta({"stage_ladder": "m7_s1"}) == "m7_s1"
    assert [s.id for s in pr.ladder_stages("m7_s1")] == [s.id for s in M7_S1_STAGES]


def test_an_unrecorded_shared_stage_lineage_is_refused_not_guessed():
    with pytest.raises(ValueError, match="unrecorded"):
        pr.ladder_from_meta({"curriculum": {"stage_id": "standing"}})


def test_an_unknown_ladder_id_has_no_stages():
    with pytest.raises(ValueError):
        pr.ladder_stages("nonsense")


def test_the_launcher_registry_holds_only_production_ladders():
    """No fixture is requested here: the production registry is exactly {"m7_s1"}, no test ladder leaks into
    it, and the read-only reporting helper knows nothing about test ladders."""
    from playground.rl import continuation_policy as cp
    from playground.rl import curriculum as _cur
    assert set(_cur.STAGE_LADDERS) == {"m7_s1", "m7_pb"}     # m7_pb added in M-B7.4 (decision D2)
    assert cp.TEST_LADDERS == {}
    with pytest.raises(ValueError):
        pr.ladder_stages("zero_test")


# ----------------------------------------------------------------- 8. live walking session is refused early
def test_the_live_walking_objective_is_refused_before_any_thread_starts(tmp_path):
    from playground.rl_live.session import LiveBrainSession
    s = LiveBrainSession(root=tmp_path / "rl_live")
    r = s.start(name="x", objective="walking", total_steps=64)
    assert r["ok"] is False and r["error"]["code"] == "policy_refused"
    assert r["error"]["rule"] == "R_GATES_REQUIRED"
    assert [d["rule"] for d in r["error"]["details"]] == ["R_GATES_REQUIRED", "R_LOCOMOTION_REFUSED"]
    assert not s.busy() and not (tmp_path / "rl_live").exists()
