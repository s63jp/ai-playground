"""Brain management API (dashboard Stage 2): integration tests against real lifecycle code.

Every brain here is a real checkpoint written through the native writer and registered through the
dashboard route, inside an isolated experiments folder (tmp_path). Nothing touches baselines/ or any
archived experiment. Training is never started by these tests: resume and fork are exercised only as
dry runs, as refusals, or as the zero-step source reference, which writes nothing.
"""
import json

import pytest
from fastapi.testclient import TestClient

from playground.brains import register_brain
from playground.dashboard.server import create_app
from playground.rl.checkpoint import save_checkpoint
from playground.rl.curriculum import M7_S1_STAGES, Curriculum
from playground.rl.ppo import Critic, PPOConfig, TanhGaussianActor
from test_brain_load import _env, make_rl

pytestmark = pytest.mark.usefixtures("test_only_ladder")   # Phase A: explicit test-only ladder


@pytest.fixture
def exp(tmp_path):
    e = tmp_path / "experiments"
    e.mkdir()
    return e


@pytest.fixture
def cfg_exp(cfg, exp):
    cfg["database"] = str(exp / "playground.db")      # the experiments tree the routes resolve against
    return cfg


@pytest.fixture
def client(cfg_exp, db):
    return TestClient(create_app(cfg_exp, db))


@pytest.fixture
def env():
    return _env()


def _tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")) if root.exists() else []


def _make_and_register(client, exp, env, *, run, brain_id, parent=None, stage=None):
    path = make_rl(exp, env, run=run)
    body = {"artefact_path": path.relative_to(exp).as_posix(), "brain_type": "rl_checkpoint",
            "brain_id": brain_id}
    if parent:
        body["parent_brain_uid"] = parent
    r = client.post("/api/brains/register", json=body)
    assert r.status_code == 200, r.text
    return r.json()["brain_uid"], path


@pytest.fixture
def src(client, exp, env):
    uid, _ = _make_and_register(client, exp, env, run="run_src", brain_id="src_rl")
    return uid


# ================================================================== read-only routes
def test_list_returns_registered_brains_and_filters_server_side(client, exp, env, src):
    r = client.get("/api/brains")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 1 and body["brains"][0]["brain_uid"] == src
    assert client.get("/api/brains", params={"q": "SRC_RL"}).json()["count"] == 1      # case-insensitive
    assert client.get("/api/brains", params={"q": "nothing-here"}).json()["count"] == 0
    assert client.get("/api/brains", params={"type": "ml_model"}).json()["count"] == 0
    assert client.get("/api/brains", params={"status": "ok"}).json()["count"] == 1


def test_detail_returns_manifest_record_and_children_for_a_registered_brain(client, src):
    r = client.get(f"/api/brains/{src}")
    assert r.status_code == 200
    body = r.json()
    assert body["record"]["status"] == "ok"
    assert body["manifest"]["brain_id"] == "src_rl"
    assert body["children"] == []


@pytest.mark.parametrize("bad", ["not-a-uuid", "1234", "%2e%2e"])
def test_malformed_uids_are_400_on_every_read_route(client, bad):
    for path in (f"/api/brains/{bad}", f"/api/brains/{bad}/lineage", f"/api/brains/{bad}/history",
                 f"/api/brains/{bad}/profiles"):
        r = client.get(path)
        assert r.status_code == 400, path
        assert r.json()["detail"]["rule"] == "R_INVALID_UID"


def test_an_unregistered_but_well_formed_uid_is_404(client):
    r = client.get("/api/brains/123e4567-e89b-42d3-a456-426614174000")
    assert r.status_code == 404
    assert r.json()["detail"]["rule"] == "R_UNKNOWN_UID"


def test_history_reports_the_recorded_training_history(client, src):
    r = client.get(f"/api/brains/{src}/history")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["history"], list)
    assert "training_run_id" in body


def test_profiles_report_declared_profiles_and_no_invented_checks(client, src):
    r = client.get(f"/api/brains/{src}/profiles", params={"target_agent": "humanoid", "target_contract_version": 4})
    assert r.status_code == 200
    body = r.json()
    assert body["profiles"] == [] and body["checks"] == []      # none declared, so none are checked


def test_load_verifies_the_brain_and_returns_no_weights(client, src):
    r = client.post(f"/api/brains/{src}/load")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "loaded" and body["brain_type"] == "rl_checkpoint"
    assert body["contract_check"] == "registered_contract"
    assert "native" not in body and "state_dict" not in json.dumps(body)


def test_read_routes_create_nothing_on_disk(client, exp, src):
    before = _tree(exp)
    for path in ("/api/brains", f"/api/brains/{src}", f"/api/brains/{src}/lineage",
                 f"/api/brains/{src}/history", f"/api/brains/{src}/profiles", f"/api/brains/{src}/load"):
        method = client.post if path.endswith("/load") else client.get
        assert method(path).status_code == 200, path
    assert _tree(exp) == before


# ================================================================== registration
def test_register_refuses_absolute_traversal_and_missing_artefacts(client, exp, env):
    before = _tree(exp)
    for bad in ("/etc/passwd", "../outside.json", "rl/does_not_exist.json", ""):
        r = client.post("/api/brains/register", json={"artefact_path": bad, "brain_type": "rl_checkpoint",
                                                      "brain_id": "x"})
        assert r.status_code == 400, bad
    assert _tree(exp) == before


def test_register_refuses_a_duplicate_brain_id_without_overwriting(client, exp, env, src):
    path = make_rl(exp, env, run="run_src")
    r = client.post("/api/brains/register", json={"artefact_path": path.relative_to(exp).as_posix(),
                                                  "brain_type": "rl_checkpoint", "brain_id": "src_rl"})
    assert r.status_code == 409
    assert client.get("/api/brains").json()["count"] == 1


def test_register_refuses_a_bad_brain_id(client, exp, env):
    path = make_rl(exp, env, run="run_bad")
    r = client.post("/api/brains/register", json={"artefact_path": path.relative_to(exp).as_posix(),
                                                  "brain_type": "rl_checkpoint", "brain_id": "bad id!"})
    assert r.status_code == 400


def test_a_malformed_compatibility_profile_is_refused_and_nothing_is_registered(client, exp, env):
    path = make_rl(exp, env, run="run_prof")
    r = client.post("/api/brains/register", json={
        "artefact_path": path.relative_to(exp).as_posix(), "brain_type": "rl_checkpoint",
        "brain_id": "prof_bad", "compatibility_profiles": [{"name": "x"}]})
    assert r.status_code == 400
    assert client.get("/api/brains").json()["count"] == 0


def test_lineage_shows_parent_and_child_relationships(client, exp, env, src):
    child, _ = _make_and_register(client, exp, env, run="run_child", brain_id="child_rl", parent=src)
    lineage = client.get(f"/api/brains/{child}/lineage").json()
    assert [a["brain_uid"] for a in lineage["ancestors"]] == [src]
    parent_view = client.get(f"/api/brains/{src}/lineage").json()
    assert [c["brain_uid"] for c in parent_view["children"]] == [child]
    assert client.get(f"/api/brains/{src}").json()["children"][0]["brain_uid"] == child


def test_register_with_an_unknown_parent_is_refused(client, exp, env):
    path = make_rl(exp, env, run="run_orphan")
    r = client.post("/api/brains/register", json={
        "artefact_path": path.relative_to(exp).as_posix(), "brain_type": "rl_checkpoint", "brain_id": "orphan",
        "parent_brain_uid": "123e4567-e89b-42d3-a456-426614174000"})
    assert r.status_code in (404, 409, 422)
    assert client.get("/api/brains").json()["count"] == 0


# ================================================================== export and import
def test_a_default_export_of_a_checkpoint_with_optimiser_state_is_refused_by_the_lifecycle(client, exp, src):
    r = client.post(f"/api/brains/{src}/export")
    assert r.status_code == 422
    assert r.json()["detail"]["rule"] == "R_OPTIMIZER_STATE"
    assert not (exp / "exports").exists() or not list((exp / "exports").glob("*.aipg"))


def test_export_writes_one_package_inside_the_experiments_tree_and_never_overwrites(client, exp, src):
    r = client.post(f"/api/brains/{src}/export", json={"resumable": True})
    assert r.status_code == 200, r.text
    out = exp / "exports"
    packages = list(out.glob("*.aipg"))
    assert len(packages) == 1 and packages[0].stat().st_size > 0
    again = client.post(f"/api/brains/{src}/export", json={"resumable": True})
    assert again.status_code == 409 and again.json()["detail"]["rule"] == "R_BAD_OUTPUT"
    assert len(list(out.glob("*.aipg"))) == 1


def test_export_of_an_unknown_brain_is_404(client):
    r = client.post("/api/brains/123e4567-e89b-42d3-a456-426614174000/export")
    assert r.status_code == 404


def test_an_exported_package_round_trips_through_the_import_route(client, exp, src):
    assert client.post(f"/api/brains/{src}/export", json={"resumable": True}).status_code == 200
    package = next((exp / "exports").glob("*.aipg"))
    r = client.post("/api/brains/import", content=package.read_bytes(),
                    headers={"x-filename": package.name, "content-type": "application/octet-stream"})
    assert r.status_code == 200, r.text
    assert r.json()["result"]["status"] == "unchanged"       # the same brain is already registered
    assert client.get("/api/brains").json()["count"] == 1


def test_a_corrupt_package_is_refused_and_registers_nothing(client, exp, src):
    before = client.get("/api/brains").json()["count"]
    r = client.post("/api/brains/import", content=b"not a zip at all",
                    headers={"x-filename": "bad.aipg", "content-type": "application/octet-stream"})
    assert r.status_code in (400, 422)
    assert client.get("/api/brains").json()["count"] == before
    assert not any((exp / "brains" / "incoming").glob("*.aipg"))   # the upload is removed on failure


@pytest.mark.parametrize("name", ["wrong.zip", "../evil.aipg", "dir/evil.aipg"])
def test_an_import_with_a_bad_file_name_is_refused(client, name):
    r = client.post("/api/brains/import", content=b"x", headers={"x-filename": name})
    assert r.status_code == 400


def test_an_empty_import_body_is_refused(client):
    r = client.post("/api/brains/import", content=b"", headers={"x-filename": "e.aipg"})
    assert r.status_code == 400


# ================================================================== resume / fork / transfer
def test_resume_defaults_to_a_dry_run_that_writes_nothing(client, exp, src):
    before = _tree(exp)
    r = client.post(f"/api/brains/{src}/resume", json={
        "additional_steps": 100, "new_brain_id": "next_rl", "out_dir": str(exp / "resumed_run")})
    assert r.status_code == 200
    body = r.json()
    assert body["dry_run"] is True and body["written"] == []
    assert _tree(exp) == before


def test_resume_refuses_an_output_inside_the_registry_before_anything_runs(client, exp, src):
    r = client.post(f"/api/brains/{src}/resume", json={
        "dry_run": False, "additional_steps": 100, "new_brain_id": "next_rl",
        "out_dir": str(exp / "brains" / "sneaky")})
    assert r.status_code == 400
    assert r.json()["detail"]["rule"] == "R_BAD_OUTPUT"
    assert not (exp / "brains" / "sneaky").exists()


def test_resume_and_fork_refuse_a_relative_or_missing_output_and_bad_steps(client, src):
    assert client.post(f"/api/brains/{src}/resume", json={"additional_steps": 1, "new_brain_id": "n"}).status_code == 400
    for steps in (-1, "10", True):
        r = client.post(f"/api/brains/{src}/fork", json={"additional_steps": steps, "new_brain_id": "n",
                                                          "out_dir": "/tmp/x"})
        assert r.status_code == 400, steps
    r = client.post(f"/api/brains/{src}/fork", json={"additional_steps": 5, "new_brain_id": "bad id!",
                                                      "out_dir": "/tmp/x"})
    assert r.status_code == 400


def test_a_zero_step_fork_returns_the_source_reference_and_writes_nothing(client, exp, src):
    before = _tree(exp)
    r = client.post(f"/api/brains/{src}/fork", json={
        "dry_run": False, "additional_steps": 0, "new_brain_id": "ref_rl", "out_dir": str(exp / "fork_ref")})
    assert r.status_code == 200
    assert r.json()["result"]["status"] == "source_reference" and r.json()["result"]["written"] == []
    assert _tree(exp) == before


def _gated_s1_checkpoint(exp, env, *, legacy: bool):
    """A checkpoint as the capability-gated S1 path writes it (stage m7_s1_head, gate evidence recorded).
    `legacy=True` strips its curriculum identity, as a pre-Phase-A gate checkpoint looks."""
    from _curriculum_testing import identity, write_legacy_checkpoint
    cfg = PPOConfig(rollout_steps=8, epochs=1, minibatch=8)
    actor = TanhGaussianActor(env.obs_dim, env.action_dim, seed=3)
    critic = Critic(env.obs_dim, seed=3)
    cur = Curriculum(None, stages=list(M7_S1_STAGES))
    cur.select("m7_s1_head")
    evidence = {"mastered": [{"stage_id": "standing", "protocol_sha256": "p" * 64, "metrics": {"falls": 0.0}}],
                "decisions": [{"stage_id": "standing", "gate": "standing_retention", "passed": True,
                               "protocol_sha256": "p" * 64, "training_steps": 1, "metrics": {}}]}
    path = exp / "rl" / ("run_gated_legacy" if legacy else "run_gated") / "gate_m7_s1_head_000000001.json"
    save_checkpoint(path, actor=actor, critic=critic, optimizer_actor=None, optimizer_critic=None, env=env,
                    cfg_dict=cfg.as_dict(), seed=3, trainer_state=None,
                    extra_meta={"stage": "m7_s1_head", "curriculum": {"index": cur.index, "stage_id": cur.stage.id},
                                "origin": "gated S1 evaluation", "run": "run_gated", "training_steps": 1,
                                "stage_ladder": "m7_s1"},
                    curriculum_identity=identity("m7_s1", cur.index, evidence))
    if legacy:
        write_legacy_checkpoint(path)
    return path


def test_a_gated_lineage_cannot_be_resumed_or_forked_and_names_the_s1_block(client, exp, env):
    """A checkpoint written by the capability-gated S1 path must refuse every dashboard training route,
    real run and dry run alike, before anything is written. The S1 launch block is the first rule; the
    gate requirement and the gated lineage are reported too (Phase A rule order)."""
    path = _gated_s1_checkpoint(exp, env, legacy=False)
    r = client.post("/api/brains/register", json={"artefact_path": path.relative_to(exp).as_posix(),
                                                  "brain_type": "rl_checkpoint", "brain_id": "gated_rl"})
    assert r.status_code == 200, r.text
    uid = r.json()["brain_uid"]
    before = _tree(exp)
    for dry_run in (True, False):
        resume = client.post(f"/api/brains/{uid}/resume", json={
            "dry_run": dry_run, "additional_steps": 50, "new_brain_id": "n1", "out_dir": str(exp / "out1")})
        fork = client.post(f"/api/brains/{uid}/fork", json={
            "dry_run": dry_run, "additional_steps": 50, "new_brain_id": "n2", "out_dir": str(exp / "out2")})
        for resp in (resume, fork):
            assert resp.status_code == 409, resp.text
            detail = resp.json()["detail"]
            assert detail["rule"] == "R_S1_LAUNCH_BLOCKED"
            assert "not authorised" in detail["message"]
            rules = [d["rule"] for d in detail["result"]["policy"]["details"]]
            assert rules == ["R_S1_LAUNCH_BLOCKED", "R_GATES_REQUIRED", "R_GATED_LINEAGE"]
    assert _tree(exp) == before                       # refused before any output or training


def test_a_legacy_gated_checkpoint_is_refused_as_legacy(client, exp, env):
    """The same gated checkpoint WITHOUT a curriculum identity is legacy: refused before anything else."""
    path = _gated_s1_checkpoint(exp, env, legacy=True)
    r = client.post("/api/brains/register", json={"artefact_path": path.relative_to(exp).as_posix(),
                                                  "brain_type": "rl_checkpoint", "brain_id": "gated_legacy"})
    assert r.status_code == 200, r.text
    uid = r.json()["brain_uid"]
    before = _tree(exp)
    for route in ("resume", "fork"):
        resp = client.post(f"/api/brains/{uid}/{route}", json={
            "dry_run": False, "additional_steps": 50, "new_brain_id": "n3", "out_dir": str(exp / "out3")})
        assert resp.status_code == 409 and resp.json()["detail"]["rule"] == "R_LEGACY_UNSUPPORTED"
    assert _tree(exp) == before


def test_a_transfer_dry_run_predicts_the_real_outcome_and_writes_nothing(client, exp, src):
    """Phase A: the dry run runs the lifecycle's own transfer preflight, so it returns exactly what the
    real call returns. The dashboard's only target (the humanoid) has the source's contract, which the real
    transfer refuses (R_UNSUPPORTED_OPERATION); the dry run used to answer 200 here, a false prediction."""
    before = _tree(exp)
    dry = client.post(f"/api/brains/{src}/transfer", json={
        "target_agent": "humanoid", "new_brain_id": "xfer_rl", "out_dir": str(exp / "xfer")})
    real = client.post(f"/api/brains/{src}/transfer", json={
        "dry_run": False, "target_agent": "humanoid", "new_brain_id": "xfer_rl", "out_dir": str(exp / "xfer")})
    assert dry.status_code == real.status_code == 422
    assert dry.json()["detail"]["rule"] == real.json()["detail"]["rule"] == "R_UNSUPPORTED_OPERATION"
    assert dry.json()["detail"]["result"]["compatibility"] == "exact"
    assert _tree(exp) == before


def test_a_transfer_to_an_unknown_target_agent_is_refused(client, exp, src):
    r = client.post(f"/api/brains/{src}/transfer", json={
        "target_agent": "no_such_agent", "new_brain_id": "xfer_rl", "out_dir": str(exp / "xfer")})
    assert r.status_code == 400


def test_a_transfer_to_an_identical_contract_is_refused_as_not_a_transfer_and_writes_nothing(client, exp, src):
    """The only dashboard target is the humanoid, whose contract equals the source's: the lifecycle
    refuses it (R_UNSUPPORTED_OPERATION) before any output folder is considered."""
    before = _tree(exp)
    r = client.post(f"/api/brains/{src}/transfer", json={
        "dry_run": False, "target_agent": "humanoid", "new_brain_id": "xfer_rl",
        "out_dir": str(exp / "xfer")})
    assert r.status_code == 422
    assert r.json()["detail"]["rule"] == "R_UNSUPPORTED_OPERATION"
    assert _tree(exp) == before


# ================================================================== dashboard page
def test_the_dashboard_page_serves_the_brains_tab_and_its_script(client):
    page = client.get("/")
    assert page.status_code == 200
    assert 'data-tab="brains"' in page.text and 'id="tab-brains"' in page.text
    assert "/static/js/brains_panel.js" in page.text
    script = client.get("/static/js/brains_panel.js")
    assert script.status_code == 200
    assert "/api/brains" in script.text and "textContent" in script.text
