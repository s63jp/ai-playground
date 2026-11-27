"""M-G: write-once evaluation records (design §1.8, D1). Synthetic tmp_path artefacts only.

No training beyond one tiny synthetic PPO iteration per checkpoint (shared helper), no real brains,
no real baselines: every baseline here is a copy under tmp_path with its own manifest.
"""
import hashlib
import json

import pytest

from playground.brains import BrainRegistry, register_brain
from playground.brains.evaluations import (
    list_evaluations, record_evaluation, compare_evaluations, EVALUATION_FORMAT,
)
from playground.ml.registry import _hash as seal

from test_brain_load import _env, make_rl

pytestmark = pytest.mark.usefixtures("test_only_ladder")   # Phase A: explicit test-only ladder

PROTOCOL = {"stage_id": "sustained", "episodes": 3, "seed_base": 97010000, "max_steps": 400,
            "policy_mode": "deterministic", "evaluator": "rl.eval", "evaluator_version": "test-1"}
SEEDS = [97010000, 97010001, 97010002]
UID_A = "11111111-1111-4111-8111-111111111111"
UID_B = "22222222-2222-4222-8222-222222222222"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def exp(tmp_path):
    e = tmp_path / "experiments"
    e.mkdir()
    (e / "brains").mkdir()
    return e


@pytest.fixture
def root(exp):
    return exp / "brains"


@pytest.fixture
def brain(exp, root):
    """One registered RL brain, returned as (uid, manifest path)."""
    env = _env()
    make_rl(exp, env, run="run_a")
    res = register_brain(root, "rl/run_a/ckpt_final.json", brain_type="rl_checkpoint", brain_id="brain_a")
    assert res["status"] == "registered", res
    return res["brain_uid"]


def _metrics(v):
    return {"axis_displacement_m_mean": v, "upright_fraction": 1.0}


def _record(root, uid, metrics=None, protocol=None, uid_factory=None, now=lambda: 1.0):
    return record_evaluation(root, uid, protocol=protocol if protocol is not None else PROTOCOL,
                             seeds=SEEDS, metrics=metrics if metrics is not None else _metrics(3.5), now=now,
                             uid_factory=uid_factory or (lambda: "e" * 8 + "-0000-4000-8000-000000000001"))


# ----------------------------------------------------------------- recording
def test_recording_writes_one_file_and_leaves_the_manifest_byte_identical(root, brain):
    manifest = root / "manifests" / f"{brain}.json"
    before = _sha(manifest)
    res = _record(root, brain)
    assert res["status"] == "recorded", res
    target = root / "evaluations" / brain / f"{res['evaluation_uid']}.json"
    assert target.is_file()
    assert _sha(manifest) == before, "an evaluation must never edit the manifest"
    body = json.loads(target.read_text(encoding="utf-8"))
    assert body["format"] == EVALUATION_FORMAT
    assert body["subject"]["kind"] == "registered" and body["subject"]["brain_uid"] == brain
    assert body["protocol_sha256"] == seal(PROTOCOL)
    assert body["content_sha256"] == seal({k: v for k, v in body.items() if k != "content_sha256"})


def test_record_carries_identity_lineage_and_training_steps(root, exp, brain):
    manifest = json.loads((root / "manifests" / f"{brain}.json").read_text(encoding="utf-8"))
    res = _record(root, brain)
    body = json.loads((root / res["path"]).read_text(encoding="utf-8"))
    subj = body["subject"]
    assert subj["identity_sha256"] == manifest["identity_sha256"]
    assert subj["content_sha256"] == manifest["content_sha256"]
    assert subj["parent_brain_uid"] is None
    assert subj["contract_sha256"]
    assert subj["manifest_file_sha256"] == _sha(root / "manifests" / f"{brain}.json")


def test_lineage_child_records_its_parent_and_training_steps(exp, root, brain):
    env = _env()
    make_rl(exp, env, run="run_child")
    res = register_brain(root, "rl/run_child/ckpt_final.json", brain_type="rl_checkpoint",
                         brain_id="brain_child", parent_brain_uid=brain, training_run_id="run_child",
                         training_history=[{"operation": "resume", "to_training_steps": 1234}])
    assert res["status"] == "registered", res
    rec = _record(root, res["brain_uid"])
    body = json.loads((root / rec["path"]).read_text(encoding="utf-8"))
    assert body["subject"]["parent_brain_uid"] == brain
    assert body["subject"]["training_run_id"] == "run_child"
    assert body["subject"]["training_steps"] == 1234


def test_records_are_write_once_an_existing_uid_is_refused_and_intact(root, brain):
    first = _record(root, brain, metrics=_metrics(3.5), uid_factory=lambda: UID_A)
    assert first["status"] == "recorded"
    target = root / "evaluations" / brain / f"{UID_A}.json"
    original = target.read_bytes()
    second = _record(root, brain, metrics=_metrics(9.9), uid_factory=lambda: UID_A)
    assert second["status"] == "refused" and second["rule"] == "R_EVAL_EXISTS"
    assert target.read_bytes() == original


def test_each_new_evaluation_is_a_new_file(root, brain):
    _record(root, brain, uid_factory=lambda: UID_A)
    _record(root, brain, uid_factory=lambda: UID_B)
    assert {r["evaluation_uid"] for r in list_evaluations(root, brain)} == {UID_A, UID_B}


@pytest.mark.parametrize("bad", [
    {k: v for k, v in PROTOCOL.items() if k != "stage_id"},            # missing key
    {**PROTOCOL, "episodes": 0},
    {**PROTOCOL, "episodes": True},                                    # bool is not an int
    {**PROTOCOL, "seed_base": -1},
    {**PROTOCOL, "policy_mode": "greedy"},
    {**PROTOCOL, "evaluator": ""},
    {**PROTOCOL, "stage_id": ""},
    "not a protocol",
])
def test_an_incomplete_protocol_is_refused_and_nothing_is_written(root, brain, bad):
    res = _record(root, brain, protocol=bad)
    assert res["status"] == "refused" and res["rule"] == "R_EVAL_PROTOCOL"
    assert not (root / "evaluations").exists()


def test_seeds_must_match_the_episode_count(root, brain):
    res = record_evaluation(root, brain, protocol=PROTOCOL, seeds=[1, 2], metrics=_metrics(1.0))
    assert res["rule"] == "R_EVAL_PROTOCOL"


@pytest.mark.parametrize("metrics", [{}, {"x": float("nan")}, {"x": float("inf")}, {"x": "3"},
                                     {"x": True}, {1: 2.0}])
def test_metrics_must_be_finite_numbers(root, brain, metrics):
    res = _record(root, brain, metrics=metrics)
    assert res["status"] == "refused" and res["rule"] == "R_EVAL_METRICS"
    assert not (root / "evaluations").exists()


def test_an_unregistered_uid_is_refused(root, brain):
    res = _record(root, UID_B)
    assert res["status"] == "refused" and res["rule"] == "R_EVAL_UNREGISTERED"


def test_an_invalid_uid_is_refused(root, brain):
    res = _record(root, "not-a-uuid")
    assert res["status"] == "refused" and res["rule"] == "R_EVAL_BAD_INPUT"


def test_exactly_one_subject_must_be_given(root, brain):
    res = record_evaluation(root, brain, baseline="b4", protocol=PROTOCOL, seeds=SEEDS, metrics=_metrics(1.0))
    assert res["rule"] == "R_EVAL_SUBJECT"
    res = record_evaluation(root, None, protocol=PROTOCOL, seeds=SEEDS, metrics=_metrics(1.0))
    assert res["rule"] == "R_EVAL_SUBJECT"


def test_a_brain_whose_artefact_changed_is_not_evaluated(exp, root, brain):
    artefact = exp / "rl" / "run_a" / "ckpt_final.json"
    artefact.write_bytes(artefact.read_bytes() + b" ")
    res = _record(root, brain)
    assert res["status"] == "refused" and res["rule"] == "R_EVAL_UNREGISTERED"


# ----------------------------------------------------------------- reading
def test_an_edited_record_is_reported_invalid_and_never_used_for_comparison(root, brain):
    res = _record(root, brain, uid_factory=lambda: UID_A)
    path = root / res["path"]
    body = json.loads(path.read_text(encoding="utf-8"))
    body["metrics"]["axis_displacement_m_mean"] = 99.0
    path.write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    listed = list_evaluations(root, brain)
    assert listed[0]["status"] == "invalid" and "seal" in listed[0]["message"]


def test_list_is_oldest_first(root, brain):
    _record(root, brain, uid_factory=lambda: UID_B, now=lambda: 20.0)
    _record(root, brain, uid_factory=lambda: UID_A, now=lambda: 10.0)
    assert [r["evaluation_uid"] for r in list_evaluations(root, brain)] == [UID_A, UID_B]


def test_listing_an_unknown_subject_is_empty_and_writes_nothing(root, brain):
    assert list_evaluations(root, UID_B) == []
    assert not (root / "evaluations").exists()


# ----------------------------------------------------------------- comparison
def _two_brains(exp, root):
    env = _env()
    make_rl(exp, env, run="run_b")
    res = register_brain(root, "rl/run_b/ckpt_final.json", brain_type="rl_checkpoint", brain_id="brain_b")
    assert res["status"] == "registered"
    return res["brain_uid"]


SPEC = [("axis_displacement_m_mean", "higher"), ("upright_fraction", "higher")]


def test_comparison_reports_improvement_against_the_parent_under_the_same_protocol(exp, root, brain):
    child = _two_brains(exp, root)
    _record(root, brain, metrics={"axis_displacement_m_mean": 1.0, "upright_fraction": 1.0}, uid_factory=lambda: UID_A)
    _record(root, child, metrics={"axis_displacement_m_mean": 3.0, "upright_fraction": 1.0}, uid_factory=lambda: UID_B)
    out = compare_evaluations(root, {"brain_uid": child}, {"brain_uid": brain}, protocol=PROTOCOL,
                              metric_specs=SPEC)
    assert out["status"] == "compared", out
    assert out["overall"] == "improved"
    assert out["metrics"]["axis_displacement_m_mean"]["delta"] == pytest.approx(2.0)
    assert out["metrics"]["upright_fraction"]["verdict"] == "unchanged"


def test_comparison_reports_regression_and_mixed_results(exp, root, brain):
    child = _two_brains(exp, root)
    _record(root, brain, metrics={"axis_displacement_m_mean": 3.0, "upright_fraction": 1.0}, uid_factory=lambda: UID_A)
    _record(root, child, metrics={"axis_displacement_m_mean": 1.0, "upright_fraction": 0.5}, uid_factory=lambda: UID_B)
    out = compare_evaluations(root, {"brain_uid": child}, {"brain_uid": brain}, protocol=PROTOCOL,
                              metric_specs=SPEC)
    assert out["overall"] == "regressed"
    mixed = compare_evaluations(root, {"brain_uid": child}, {"brain_uid": brain}, protocol=PROTOCOL,
                                metric_specs=[("axis_displacement_m_mean", "higher"), ("upright_fraction", "lower")])
    assert mixed["overall"] == "mixed"


def test_lower_is_better_direction_is_respected(exp, root, brain):
    child = _two_brains(exp, root)
    _record(root, brain, metrics={"fall_rate": 0.4}, uid_factory=lambda: UID_A)
    _record(root, child, metrics={"fall_rate": 0.1}, uid_factory=lambda: UID_B)
    out = compare_evaluations(root, {"brain_uid": child}, {"brain_uid": brain}, protocol=PROTOCOL,
                              metric_specs=[("fall_rate", "lower")])
    assert out["metrics"]["fall_rate"]["verdict"] == "improved"


def test_tolerance_turns_small_differences_into_unchanged(exp, root, brain):
    child = _two_brains(exp, root)
    _record(root, brain, metrics={"axis_displacement_m_mean": 3.00}, uid_factory=lambda: UID_A)
    _record(root, child, metrics={"axis_displacement_m_mean": 3.01}, uid_factory=lambda: UID_B)
    out = compare_evaluations(root, {"brain_uid": child}, {"brain_uid": brain}, protocol=PROTOCOL,
                              metric_specs=[("axis_displacement_m_mean", "higher")], tolerance=0.05)
    assert out["overall"] == "unchanged"


def test_no_comparison_across_different_protocols(exp, root, brain):
    child = _two_brains(exp, root)
    _record(root, brain, uid_factory=lambda: UID_A)
    _record(root, child, uid_factory=lambda: UID_B)
    other = {**PROTOCOL, "stage_id": "standing"}
    out = compare_evaluations(root, {"brain_uid": child}, {"brain_uid": brain}, protocol=other,
                              metric_specs=SPEC)
    assert out["status"] == "no_matched_evaluation" and set(out["missing"]) == {"child", "parent"}


def test_comparison_uses_the_newest_matching_record(exp, root, brain):
    child = _two_brains(exp, root)
    _record(root, brain, metrics={"axis_displacement_m_mean": 1.0, "upright_fraction": 1.0},
            uid_factory=lambda: UID_A, now=lambda: 1.0)
    _record(root, brain, metrics={"axis_displacement_m_mean": 5.0, "upright_fraction": 1.0},
            uid_factory=lambda: UID_B, now=lambda: 2.0)
    _record(root, child, metrics={"axis_displacement_m_mean": 4.0, "upright_fraction": 1.0},
            uid_factory=lambda: "c" * 8 + "-0000-4000-8000-000000000003", now=lambda: 3.0)
    out = compare_evaluations(root, {"brain_uid": child}, {"brain_uid": brain}, protocol=PROTOCOL,
                              metric_specs=SPEC)
    assert out["metrics"]["axis_displacement_m_mean"]["parent"] == 5.0
    assert out["overall"] == "regressed"


def test_comparison_refuses_a_metric_missing_from_either_record(exp, root, brain):
    child = _two_brains(exp, root)
    _record(root, brain, metrics={"a": 1.0}, uid_factory=lambda: UID_A)
    _record(root, child, metrics={"b": 1.0}, uid_factory=lambda: UID_B)
    out = compare_evaluations(root, {"brain_uid": child}, {"brain_uid": brain}, protocol=PROTOCOL,
                              metric_specs=[("a", "higher")])
    assert out["status"] == "refused" and out["rule"] == "R_EVAL_METRICS"


def test_comparison_rejects_malformed_references(root, brain):
    out = compare_evaluations(root, {"brain_uid": "../../etc"}, {"brain_uid": brain}, protocol=PROTOCOL,
                              metric_specs=SPEC)
    assert out["status"] == "refused" and out["rule"] == "R_EVAL_SUBJECT"


# ----------------------------------------------------------------- baselines by reference
@pytest.fixture
def baselines(tmp_path, exp, brain):          # `brain` creates the run_a checkpoint it copies
    """A throwaway baselines folder shaped like the real one: manifest + one checkpoint copy."""
    b = tmp_path / "baselines"
    (b / "ref_a").mkdir(parents=True)
    src = exp / "rl" / "run_a" / "ckpt_final.json"
    dst = b / "ref_a" / "ckpt_final.json"
    dst.write_bytes(src.read_bytes())
    body = json.loads(dst.read_text(encoding="utf-8"))
    manifest = {"brains": {"ref_a": {
        "role": "test reference", "final_checkpoint": "ref_a/ckpt_final.json",
        "content_sha256": body["content_sha256"], "training_steps": 777, "contract_version": 4,
        "files": [{"path": "ref_a/ckpt_final.json", "sha256": _sha(dst)}]}}}
    (b / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return b


def test_a_baseline_is_recorded_by_reference_and_names_its_seal(root, baselines):
    res = record_evaluation(root, baseline="ref_a", baselines_root=baselines, protocol=PROTOCOL,
                            seeds=SEEDS, metrics=_metrics(2.0), uid_factory=lambda: UID_A)
    assert res["status"] == "recorded", res
    body = json.loads((root / res["path"]).read_text(encoding="utf-8"))
    assert body["subject"]["kind"] == "baseline"
    assert body["subject"]["content_sha256"] == json.loads(
        (baselines / "ref_a" / "ckpt_final.json").read_text(encoding="utf-8"))["content_sha256"]
    assert body["subject"]["training_steps"] == 777


def test_a_baseline_whose_bytes_changed_is_refused(root, baselines):
    (baselines / "ref_a" / "ckpt_final.json").write_bytes(
        (baselines / "ref_a" / "ckpt_final.json").read_bytes() + b" ")
    res = record_evaluation(root, baseline="ref_a", baselines_root=baselines, protocol=PROTOCOL,
                            seeds=SEEDS, metrics=_metrics(2.0))
    assert res["status"] == "refused" and res["rule"] == "R_EVAL_BASELINE"


def test_an_unknown_baseline_name_is_refused(root, baselines):
    res = record_evaluation(root, baseline="nope", baselines_root=baselines, protocol=PROTOCOL,
                            seeds=SEEDS, metrics=_metrics(2.0))
    assert res["status"] == "refused" and res["rule"] == "R_EVAL_BASELINE"


def test_a_child_is_compared_against_a_baseline_under_the_same_protocol(exp, root, brain, baselines):
    record_evaluation(root, baseline="ref_a", baselines_root=baselines, protocol=PROTOCOL, seeds=SEEDS,
                      metrics={"axis_displacement_m_mean": 1.0, "upright_fraction": 1.0},
                      uid_factory=lambda: UID_A)
    _record(root, brain, metrics={"axis_displacement_m_mean": 2.0, "upright_fraction": 1.0},
            uid_factory=lambda: UID_B)
    out = compare_evaluations(root, {"brain_uid": brain}, {"baseline": "ref_a"}, protocol=PROTOCOL,
                              metric_specs=SPEC, baselines_root=baselines)
    assert out["status"] == "compared" and out["overall"] == "improved"
    assert out["parent"]["subject"]["kind"] == "baseline"


def test_recording_a_baseline_never_touches_the_baselines_folder(root, baselines):
    before = {p: _sha(p) for p in baselines.rglob("*") if p.is_file()}
    record_evaluation(root, baseline="ref_a", baselines_root=baselines, protocol=PROTOCOL, seeds=SEEDS,
                      metrics=_metrics(2.0), uid_factory=lambda: UID_A)
    assert {p: _sha(p) for p in baselines.rglob("*") if p.is_file()} == before
