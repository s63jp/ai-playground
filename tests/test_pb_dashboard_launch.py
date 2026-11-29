"""M-B11: pure tests for the gated Phase B Start from the dashboard (owner decision "Gated Start in dashboard").
The policy's per-process nonce rule, the launcher (with a FAKE process; nothing is spawned, no env is built) and the
REST routes. Synthetic data only. Run under the Phase B guard:
    python -m pytest -p tests.phase_b_guard tests/test_pb_dashboard_launch.py
"""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from playground.dashboard import pb_launch_api as pl
from playground.rl import continuation_policy as cp
from playground.rl import curriculum as cur
from playground.rl import launch_authorisation as la

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def _record(folder: Path, run_name="pb_test_run", **over):
    rec = la.make_record(operation="fresh", run_name=run_name, max_decisions=1_000_000,
                         issued_at=NOW - timedelta(hours=1), expires_at=NOW + timedelta(hours=23),
                         approval_ref="synthetic test")
    rec.update(over)
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{rec['nonce']}.json"
    p.write_text(json.dumps(rec), encoding="utf-8")
    return la.load(p)


# ------------------------------------------------------------------ policy: the per-process nonce

def test_flags_stay_false():
    assert cur.M7_PB_LAUNCH_AUTHORISED is False and cur.M7_S1_LAUNCH_AUTHORISED is False


def test_matching_process_nonce_authorises_exactly_that_record(tmp_path):
    launch = _record(tmp_path)
    nonce = launch["record"]["nonce"]

    def dec(**kw):
        args = {"launch": launch, "run_name": "pb_test_run", "now": NOW, **kw}
        return cp.decide("cli", "fresh", ladder_id="m7_pb", **args)
    assert not dec().accepted                                              # flag False, no nonce
    assert dec(process_launch_nonce=nonce).accepted
    assert not dec(process_launch_nonce="0" * 32).accepted                 # another nonce
    assert not dec(process_launch_nonce="").accepted
    assert not dec(process_launch_nonce=nonce, run_name="pb_other").accepted   # record check still applies
    assert not dec(process_launch_nonce=nonce, now=NOW + timedelta(days=2)).accepted
    other = _record(tmp_path / "b", run_name="pb_test_run")
    assert not cp.decide("cli", "fresh", ladder_id="m7_pb", launch=other, run_name="pb_test_run", now=NOW,
                         process_launch_nonce=nonce).accepted              # a nonce cannot authorise another record
    la.consume(launch)
    assert not dec(launch=la.load(Path(launch["path"])), process_launch_nonce=nonce).accepted


def test_nonce_never_opens_the_live_route_or_s1(tmp_path):
    launch = _record(tmp_path)
    nonce = launch["record"]["nonce"]
    for route in ("live", "lifecycle"):
        assert not cp.decide(route, "fresh", ladder_id="m7_pb", launch=launch, run_name="pb_test_run", now=NOW,
                             process_launch_nonce=nonce).accepted
    assert not cp.decide("cli", "fresh", ladder_id="m7_s1", launch=launch, run_name="pb_test_run", now=NOW,
                         process_launch_nonce=nonce).accepted


def test_cli_passes_only_the_environment_nonce():
    src = (Path(pl.ROOT) / "scripts" / "rl_ppo.py").read_text(encoding="utf-8")
    assert 'process_launch_nonce=os.environ.get("PB_LAUNCH_NONCE")' in src


# ------------------------------------------------------------------ launcher (fake process)

class FakeProc:
    pid = 4242

    def __init__(self):
        self.rc = None
        self.terminated = False

    def poll(self):
        return self.rc

    def terminate(self):
        self.terminated = True
        self.rc = 1

    def wait(self, timeout=None):
        return self.rc

    def kill(self):
        self.rc = -9


@pytest.fixture
def launcher(tmp_path):
    spawned = []

    def spawner(cmd, env, log_path):
        spawned.append({"cmd": cmd, "env": env, "log": log_path})
        Path(log_path).write_text("[launch] synthetic\n", encoding="utf-8")
        return FakeProc()
    lp = pl.PBLauncher(auth_folder=tmp_path / "auth", run_root=tmp_path / "rl", spawner=spawner,
                       python="python", now=lambda: NOW)
    lp.spawned = spawned
    return lp


def test_authorise_requires_typed_confirmation_and_valid_inputs(launcher):
    with pytest.raises(pl.PBLaunchError) as e:
        launcher.authorise("pb_run_a", "pb_run_b", 100)
    assert e.value.code == "not_confirmed"
    for name in ("bad name", "run_a", "pb_", "pb_../x"):
        with pytest.raises(pl.PBLaunchError):
            launcher.authorise(name, name, 100)
    with pytest.raises(pl.PBLaunchError):
        launcher.authorise("pb_run_a", "pb_run_a", pl.MAX_STEPS + 1)
    assert not list((launcher.auth_folder).glob("*.json")) if launcher.auth_folder.exists() else True


def test_authorise_writes_one_valid_record_and_refuses_a_reused_name(launcher):
    j = launcher.authorise("pb_run_a", "pb_run_a", 500_000, seed=7)
    loaded = la.load(j["record_path"])
    assert not loaded["problems"] and not loaded["consumed"]
    rec = loaded["record"]
    assert rec["run_name"] == "pb_run_a" and rec["max_decisions"] == 500_000 and rec["operation"] == "fresh"
    assert "dashboard owner authorisation" in rec["approval_ref"]
    with pytest.raises(pl.PBLaunchError) as e:
        launcher.authorise("pb_run_a", "pb_run_a", 500_000)
    assert e.value.code == "name_taken"
    (launcher.run_root / "pb_existing").mkdir(parents=True)
    with pytest.raises(pl.PBLaunchError):
        launcher.authorise("pb_existing", "pb_existing", 10)


def test_start_spawns_the_gated_cli_with_the_nonce_in_the_child_env_only(launcher, monkeypatch):
    monkeypatch.delenv("PB_LAUNCH_NONCE", raising=False)
    j = launcher.authorise("pb_run_a", "pb_run_a", 500_000)
    r = launcher.start(j["record_path"], seed=7)
    sp = launcher.spawned[0]
    nonce = j["record"]["nonce"]
    assert sp["env"]["PB_LAUNCH_NONCE"] == nonce
    import os
    assert "PB_LAUNCH_NONCE" not in os.environ                            # never set in the server process
    cmd = sp["cmd"]
    assert cmd[1].endswith("rl_ppo.py") and cmd[2] == "train"
    assert cmd[cmd.index("--launch-record") + 1] == j["record_path"]
    assert cmd[cmd.index("--steps") + 1] == "500000" and cmd[cmd.index("--seed") + 1] == "7"
    assert cmd[cmd.index("--stages") + 1] == "m7_pb"
    assert cmd[cmd.index("--log-std-max-schedule") + 1] == "0:0.0,1500000:-1.0"
    assert r["run"]["pid"] == 4242
    meta = json.loads((launcher.meta_root / "pb_run_a.json").read_text(encoding="utf-8"))
    assert meta["nonce"] == nonce and meta["record_path"] == j["record_path"]
    # the launcher does not consume the record: the CLI does, before it creates anything
    assert not la.load(j["record_path"])["consumed"]
    with pytest.raises(pl.PBLaunchError) as e:
        launcher.start(j["record_path"])
    assert e.value.code == "busy"


def test_start_refuses_consumed_foreign_or_out_of_folder_records(launcher, tmp_path):
    j = launcher.authorise("pb_run_a", "pb_run_a", 10)
    la.consume(la.load(j["record_path"]))
    with pytest.raises(pl.PBLaunchError) as e:
        launcher.start(j["record_path"])
    assert e.value.code == "policy_refused" and "consumed" in e.value.message
    stray = _record(tmp_path / "elsewhere", run_name="pb_stray")
    with pytest.raises(pl.PBLaunchError):
        launcher.start(stray["path"])
    assert launcher.spawned == []


def test_stop_and_status_read_the_run_folder(launcher):
    with pytest.raises(pl.PBLaunchError):
        launcher.stop()
    j = launcher.authorise("pb_run_a", "pb_run_a", 10)
    launcher.start(j["record_path"])
    folder = launcher.run_root / "pb_run_a"
    folder.mkdir(parents=True)
    (folder / "progress.jsonl").write_text(json.dumps({"iteration": 3, "total_valid_steps": 6144, "stage":
                                                       "pb1_left_arm", "sigma": 0.99}) + "\n", encoding="utf-8")
    ep = {"passed": False, "metrics": {"M1_steady_abs_err_max_rad": 0.3, "M6_uncommanded_max_abs_dev_rad": 0.1,
                                       "M7_root_xy_displacement_m": 0.02, "M5a_jerk_rms": 500.0,
                                       "M9_falls_or_terminations": 0}}
    gate = {"checkpoint_path": "x/gate_pb1_left_arm_000200704.json", "stage_id": "pb1_left_arm",
            "gate_id": "G-PB1-LA", "status": "dev_failed", "per_episode": [ep, dict(ep, passed=True)]}
    (folder / "gate_log.jsonl").write_text(json.dumps(gate) + "\n", encoding="utf-8")
    s = launcher.status()
    assert s["alive"] and s["run_name"] == "pb_run_a" and s["progress"]["total_valid_steps"] == 6144
    g = s["gates"][0]
    assert g["steps"] == 200704 and g["passed"] == 1 and g["episodes"] == 2 and g["falls"] == 0
    assert g["m1_max"] == 0.3 and s["log_tail"] == ["[launch] synthetic"]
    r = launcher.stop()
    assert r["ok"] and not launcher.status()["alive"]


# ------------------------------------------------------------------ routes

def test_routes(launcher):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI()
    pl.register_pb_launch_routes(app, None, launcher=launcher)
    c = TestClient(app)
    assert c.get("/api/pb/status").json()["alive"] is False
    assert c.get("/api/pb/status", params={"run": "../etc"}).status_code == 400
    r = c.post("/api/pb/authorise", json={"run_name": "pb_run_a", "confirm": "nope", "max_steps": 10})
    assert r.status_code == 400 and r.json()["error"]["code"] == "not_confirmed"
    r = c.post("/api/pb/authorise", json={"run_name": "pb_run_a", "confirm": "pb_run_a", "max_steps": 10})
    assert r.status_code == 200
    rp = r.json()["record_path"]
    assert c.post("/api/pb/start", json={"record_path": rp}).status_code == 200
    assert c.post("/api/pb/start", json={"record_path": rp}).status_code == 409
    assert c.post("/api/pb/stop").status_code == 200
    assert c.post("/api/pb/stop").status_code == 409


def test_a_restarted_dashboard_reattaches_to_a_live_run_and_ignores_a_stale_one(tmp_path):
    """No process handle (as after a server restart): alive only when the recorded pid runs AND the run's log was
    written recently. Uses this test process's own pid; nothing is terminated here."""
    import os
    import time
    lp = pl.PBLauncher(auth_folder=tmp_path / "auth", run_root=tmp_path / "rl", spawner=None, now=lambda: NOW)
    lp.meta_root.mkdir(parents=True)
    log = lp.meta_root / "pb_run_a.log"
    log.write_text("x\n", encoding="utf-8")
    (lp.meta_root / "pb_run_a.json").write_text(json.dumps({"run_name": "pb_run_a", "pid": os.getpid(),
                                                            "log": str(log)}), encoding="utf-8")
    assert lp.status()["alive"] and lp.status()["run_name"] == "pb_run_a"
    with pytest.raises(pl.PBLaunchError) as e:
        lp.authorise("pb_run_a", "pb_run_a", 10)
    assert e.value.code == "name_taken"
    old = time.time() - 3600
    os.utime(log, (old, old))
    assert not lp.status()["alive"]
    assert not pl._pid_running(2_000_000_000)
