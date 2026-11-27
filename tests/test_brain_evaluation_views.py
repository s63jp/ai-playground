"""Part B backend: dashboard read and compare routes over the existing M-G evaluation records.

The records are written by brains/evaluations.py (record_evaluation). These tests only read and compare
them through the API, inside isolated tmp_path experiments. Nothing is trained and no baseline is touched.
"""
import json

import pytest
from fastapi.testclient import TestClient

from playground.brains import register_brain
from playground.brains.evaluations import record_evaluation
from playground.dashboard.server import create_app
from test_brain_evaluations import PROTOCOL, SPEC, _record
from test_brain_load import _env, make_rl

pytestmark = pytest.mark.usefixtures("test_only_ladder")   # Phase A: explicit test-only ladder

UID_RECORD_A = "11111111-1111-4111-8111-111111111111"
UID_RECORD_B = "22222222-2222-4222-8222-222222222222"
UID_RECORD_C = "33333333-3333-4333-8333-333333333333"


@pytest.fixture
def exp(tmp_path):
    e = tmp_path / "experiments"
    e.mkdir()
    return e


@pytest.fixture
def cfg_exp(cfg, exp):
    cfg["database"] = str(exp / "playground.db")
    return cfg


@pytest.fixture
def client(cfg_exp, db):
    return TestClient(create_app(cfg_exp, db))


def _register(exp, root, run, brain_id, parent=None):
    env = _env()
    make_rl(exp, env, run=run)
    res = register_brain(root, f"rl/{run}/ckpt_final.json", brain_type="rl_checkpoint", brain_id=brain_id,
                         parent_brain_uid=parent)
    assert res["status"] == "registered", res
    return res["brain_uid"]


@pytest.fixture
def pair(exp):
    """A parent brain and its child, each with one evaluation under the same protocol."""
    root = exp / "brains"
    root.mkdir()
    parent = _register(exp, root, "run_parent", "parent_rl")
    child = _register(exp, root, "run_child", "child_rl", parent=parent)
    _record(root, parent, metrics={"axis_displacement_m_mean": 1.0, "upright_fraction": 1.0},
            uid_factory=lambda: UID_RECORD_A)
    _record(root, child, metrics={"axis_displacement_m_mean": 3.0, "upright_fraction": 1.0},
            uid_factory=lambda: UID_RECORD_B)
    return root, parent, child


SPEC_JSON = [list(s) for s in SPEC]


# ----------------------------------------------------------------- history and detail
def test_history_lists_the_brains_records(client, pair):
    _, parent, _ = pair
    body = client.get(f"/api/brains/{parent}/evaluations").json()
    assert [e["evaluation_uid"] for e in body["evaluations"]] == [UID_RECORD_A]
    assert body["evaluations"][0]["status"] == "valid"


def test_detail_returns_protocol_seeds_and_metrics(client, pair):
    _, parent, _ = pair
    res = client.get(f"/api/brains/{parent}/evaluations/{UID_RECORD_A}")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["protocol"] == PROTOCOL
    assert body["metrics"]["axis_displacement_m_mean"] == 1.0
    assert len(body["seeds"]) == PROTOCOL["episodes"]


def test_detail_of_a_record_filed_under_another_brain_is_not_found(client, pair):
    _, _, child = pair
    parent_record_on_child = client.get(f"/api/brains/{child}/evaluations/{UID_RECORD_A}")
    assert parent_record_on_child.status_code == 404
    assert parent_record_on_child.json()["detail"]["rule"] == "R_EVAL_NOT_FOUND"


def test_malformed_uids_are_refused(client, pair):
    _, parent, _ = pair
    assert client.get("/api/brains/not-a-uid/evaluations").status_code == 400
    assert client.get(f"/api/brains/{parent}/evaluations/not-a-uid").status_code == 400


def test_unknown_brain_is_404_for_history(client):
    res = client.get("/api/brains/44444444-4444-4444-8444-444444444444/evaluations")
    assert res.status_code == 404


def test_read_routes_write_nothing(client, pair):
    root, parent, _ = pair
    before = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
    client.get(f"/api/brains/{parent}/evaluations")
    client.get(f"/api/brains/{parent}/evaluations/{UID_RECORD_A}")
    client.get(f"/api/brains/{parent}/retention")
    client.get(f"/api/brains/{parent}/regression?metrics=upright_fraction:higher")
    assert sorted(str(p.relative_to(root)) for p in root.rglob("*")) == before


# ----------------------------------------------------------------- baselines and generic compare
def test_unknown_baseline_is_an_empty_history(client, pair):
    res = client.get("/api/baselines/no_such_baseline/evaluations")
    assert res.status_code == 200 and res.json()["evaluations"] == []


def test_invalid_baseline_name_is_refused(client, pair):
    assert client.get("/api/baselines/bad%20name/evaluations").status_code == 400


def test_compare_reports_improvement_under_one_protocol(client, pair):
    _, parent, child = pair
    res = client.post("/api/evaluations/compare", json={
        "child": {"brain_uid": child}, "parent": {"brain_uid": parent},
        "protocol": PROTOCOL, "metric_specs": SPEC_JSON})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "compared"
    assert body["overall"] == "improved"
    assert body["metrics"]["axis_displacement_m_mean"]["verdict"] == "improved"


def test_compare_without_a_matching_record_says_so(client, pair):
    _, parent, child = pair
    other = {**PROTOCOL, "episodes": PROTOCOL["episodes"] + 1}
    res = client.post("/api/evaluations/compare", json={
        "child": {"brain_uid": child}, "parent": {"brain_uid": parent},
        "protocol": other, "metric_specs": SPEC_JSON})
    assert res.status_code == 200
    assert res.json()["status"] == "no_matched_evaluation"


@pytest.mark.parametrize("body", [
    {"child": {"brain_uid": "x"}, "parent": {}, "protocol": PROTOCOL, "metric_specs": SPEC_JSON},
    {"child": {}, "parent": {}, "protocol": "not-a-dict", "metric_specs": SPEC_JSON},
    {"child": {}, "parent": {}, "protocol": PROTOCOL, "metric_specs": []},
    {"child": {}, "parent": {}, "protocol": PROTOCOL, "metric_specs": [["x", "sideways"]]},
])
def test_malformed_compare_requests_are_refused(client, pair, body):
    assert client.post("/api/evaluations/compare", json=body).status_code in (400, 422)


# ----------------------------------------------------------------- regression report
def test_regression_compares_the_brain_with_its_parent(client, pair):
    _, parent, child = pair
    res = client.get(f"/api/brains/{child}/regression?metrics=axis_displacement_m_mean:higher,upright_fraction:higher")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["parent_uid"] == parent
    assert body["protocols"] == 1
    assert body["counts"] == {"improved": 1}
    assert body["regressed"] == 0


def test_regression_reports_a_regression_with_lower_is_better(client, pair):
    _, parent, child = pair
    res = client.get(f"/api/brains/{child}/regression?metrics=axis_displacement_m_mean:lower")
    assert res.json()["counts"] == {"regressed": 1}
    assert res.json()["regressed"] == 1


def test_regression_needs_a_parent(client, pair):
    _, parent, _ = pair
    res = client.get(f"/api/brains/{parent}/regression?metrics=upright_fraction:higher")
    assert res.status_code == 409 and res.json()["detail"]["rule"] == "R_NO_PARENT"


@pytest.mark.parametrize("metrics", ["", "upright_fraction", "upright_fraction:sideways"])
def test_regression_metrics_must_name_a_direction(client, pair, metrics):
    _, _, child = pair
    assert client.get(f"/api/brains/{child}/regression?metrics={metrics}").status_code == 400


# ----------------------------------------------------------------- retention evidence
def test_retention_reads_gate_verdicts_and_the_run_log(client, exp, pair):
    root, parent, child = pair
    record_evaluation(root, child, protocol=PROTOCOL, seeds=list(range(PROTOCOL["episodes"])),
                      metrics={"upright_fraction": 1.0},
                      verdict={"gate": "s1", "stage_id": "m7_s1_stand", "passed": True},
                      uid_factory=lambda: UID_RECORD_C)
    run_dir = exp / "rl" / "run_child"
    lines = [
        {"iteration": 1, "gate": {"stage_id": "m7_s1_stand", "passed": False, "training_steps": 100}},
        {"iteration": 2, "retention": [{"stage_id": "m7_s1_stand", "passed": False,
                                        "protocol_matches": True, "metrics": {"upright_fraction": 0.5}}]},
        {"iteration": 3, "retention": [{"stage_id": "m7_s1_stand", "passed": True,
                                        "protocol_matches": True, "metrics": {"upright_fraction": 1.0}}]},
    ]
    (run_dir / "progress.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    body = client.get(f"/api/brains/{child}/retention").json()
    assert body["run_log"]["status"] == "read"
    assert [g["gate"] for g in body["gate_records"]] == ["s1"]
    assert body["gate_records"][0]["passed"] is True
    assert [c["iteration"] for c in body["gate_checks"]] == [1]
    assert len(body["retention_checks"]) == 2
    assert body["retention_failures"] == 1


def test_retention_reports_a_missing_run_log_without_guessing(client, pair):
    _, parent, _ = pair
    body = client.get(f"/api/brains/{parent}/retention").json()
    assert body["run_log"]["status"] == "missing"
    assert body["retention_checks"] == [] and body["gate_records"] == []


# ----------------------------------------------------------------- dashboard markup contract
def test_every_element_the_brains_panel_uses_exists_in_the_page():
    import re
    from pathlib import Path
    static = Path(__file__).resolve().parents[1] / "playground" / "dashboard" / "static"
    js = (static / "js" / "brains_panel.js").read_text(encoding="utf-8")
    html = (static / "index.html").read_text(encoding="utf-8")
    used = set(re.findall(r"\$\('([a-z0-9-]+)'\)", js))
    assert used, "the panel should reference page elements"
    missing = sorted(i for i in used if f'id="{i}"' not in html)
    assert missing == [], f"panel references ids missing from index.html: {missing}"
