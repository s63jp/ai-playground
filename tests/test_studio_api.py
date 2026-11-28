"""Studio read surface (dashboard Stage 1): API integration tests.

Every route is exercised through the real dashboard app. Failure paths are tested as hard as success
paths: malformed identifiers, unknown brains, a gate log that is missing, and a path that tries to leave
its folder. The read routes must also create nothing on disk.
"""
import json

import pytest
from fastapi.testclient import TestClient

from playground.dashboard.server import create_app
from playground.rl.curriculum import M7_S1_LAUNCH_AUTHORISED


@pytest.fixture
def cfg_rl(cfg, tmp_path):
    """The shared test config, with the RL live experiments folder redirected into tmp_path."""
    cfg.setdefault("rl_live", {})["out_root"] = str(tmp_path / "rl_live")
    return cfg


@pytest.fixture
def client(cfg_rl, db):
    return TestClient(create_app(cfg_rl, db))


def _tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")) if root.exists() else []


# ------------------------------------------------------------------ safety
def test_safety_reports_the_launch_gate_as_closed_with_its_reason(client):
    r = client.get("/api/studio/safety")
    assert r.status_code == 200
    body = r.json()
    assert body["m7_s1_launch_authorised"] is False
    assert M7_S1_LAUNCH_AUTHORISED is False          # the value the endpoint reports is the enforced one
    assert "not authorised" in body["launch_block_reason"]


# ------------------------------------------------------------------ brains
def test_an_empty_registry_lists_no_brains_and_creates_nothing(client, cfg_rl, tmp_path):
    before = _tree(tmp_path)
    r = client.get("/api/studio/brains")
    assert r.status_code == 200
    assert r.json()["brains"] == []
    assert _tree(tmp_path) == before                 # the read created no folder


@pytest.mark.parametrize("bad", ["not-a-uuid", "1234", "00000000-0000-1000-8000-000000000000", "%2e%2e"])
def test_a_malformed_brain_uid_is_refused_before_any_path_is_built(client, bad):
    r = client.get(f"/api/studio/brains/{bad}/evaluations")
    assert r.status_code == 400
    assert "UUIDv4" in r.json()["detail"]


def test_a_well_formed_but_unregistered_brain_is_404_and_writes_nothing(client, cfg_rl, tmp_path):
    before = _tree(tmp_path)
    r = client.get("/api/studio/brains/123e4567-e89b-42d3-a456-426614174000/evaluations")
    assert r.status_code == 404
    assert _tree(tmp_path) == before


# ------------------------------------------------------------------ curriculum
def test_the_ladder_reports_each_stage_from_evidence_and_never_claims_a_pass(client):
    r = client.get("/api/studio/curriculum")
    assert r.status_code == 200
    stages = {s["id"]: s for s in r.json()["stages"]}
    assert list(stages) == ["limb_control", "head_trunk", "balance_shift",
                            "coordinated_standing", "recovery", "walking"]
    assert all(s["status"] != "passed" for s in stages.values())   # no verdict exists, so nothing passed
    assert stages["limb_control"]["status"] == "pending"           # S1 gate, verdicts not yet recorded
    assert stages["head_trunk"]["status"] == "locked"              # prerequisite not passed
    for blocked in ("balance_shift", "coordinated_standing", "recovery", "walking"):
        assert stages[blocked]["status"] == "blocked"
        assert stages[blocked]["blocker"]                          # every blocked stage names its blocker
    limb_ids = [s["id"] for s in r.json()["s1_limb_stages"]]
    assert "m7_s1_head" in limb_ids and "standing" not in limb_ids


# ------------------------------------------------------------------ gate log
def _write_log(folder, entries):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "gate_log.jsonl").write_text(
        "".join(json.dumps(e, sort_keys=True) + "\n" for e in entries), encoding="utf-8")


def test_a_run_gate_log_is_returned_verbatim_in_order(client, cfg_rl, tmp_path):
    _write_log(tmp_path / "rl_live" / "run_a", [
        {"kind": "stage", "stage_id": "standing", "passed": True},
        {"kind": "retention", "stage_id": "standing", "passed": False},
    ])
    r = client.get("/api/studio/gates/run_a")
    assert r.status_code == 200
    body = r.json()
    assert body["run"] == "run_a"
    assert [e["passed"] for e in body["entries"]] == [True, False]
    assert [e["kind"] for e in body["entries"]] == ["stage", "retention"]


def test_a_run_without_a_gate_log_is_404(client, tmp_path):
    (tmp_path / "rl_live" / "empty_run").mkdir(parents=True)
    r = client.get("/api/studio/gates/empty_run")
    assert r.status_code == 404


@pytest.mark.parametrize("bad", [".hidden", "-dash", "a" * 81, "bad name", "x;rm"])
def test_an_invalid_run_name_is_refused(client, bad):
    r = client.get(f"/api/studio/gates/{bad}")
    assert r.status_code == 400


@pytest.mark.parametrize("traversal", ["..", "%2e%2e", "..%2F..%2Fsecret"])
def test_a_traversal_run_name_never_returns_a_file_outside_the_experiments_folder(client, tmp_path, traversal):
    outside = tmp_path / "secret"
    _write_log(outside, [{"leak": True}])
    r = client.get(f"/api/studio/gates/{traversal}")
    assert r.status_code in (400, 404)
    assert "leak" not in r.text


# ------------------------------------------------------------------ dashboard page wiring
def test_the_dashboard_page_serves_the_studio_card_and_its_script(client):
    page = client.get("/")
    assert page.status_code == 200
    assert 'id="studio-card"' in page.text
    assert "/static/js/studio_panel.js" in page.text
    script = client.get("/static/js/studio_panel.js")
    assert script.status_code == 200
    assert "/api/studio/curriculum" in script.text and "textContent" in script.text
