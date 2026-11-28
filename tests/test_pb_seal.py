"""M-B7.2a: pure tests for scripts/pb_seal.py build() (synthetic inputs; no file writes, no env, no MuJoCo)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from playground.rl import pb_evidence as ev

ROOT = Path(__file__).resolve().parent.parent
JOINTS = ["head_pitch", "left_elbow", "left_shoulder", "right_elbow", "right_shoulder", "waist_yaw"]


def _mod():
    spec = importlib.util.spec_from_file_location("pb_seal_under_test", ROOT / "scripts/pb_seal.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _proposal():
    rows = {k: {"band_margin2": v} for k, v in {"M2": 0.3, "M3": 0.3, "M5a": 45.0, "M5b": 2.6, "M5c": 0.78,
            "M5d": 9.8, "M6": 0.2, "M7_root": 0.15, "M7_com": 0.12, "M7_waist": 0.09, "M7_angvel": 0.005,
            "M8_chest": 0.996, "M8_head": 0.993}.items()}
    return {g: {"m1band": 0.196, "rows": rows} for g in ("G-PB1-LA", "G-PB1-RA")}


def test_build_is_deterministic_and_valid():
    m = _mod()
    a = m.build(_proposal(), [{"fingerprints": [], "descriptor_file_sha256": "c" * 64}], JOINTS, "a" * 64, "t")
    b = m.build(_proposal(), [{"fingerprints": [], "descriptor_file_sha256": "c" * 64}], JOINTS, "a" * 64, "t")
    assert a == b
    descs = json.loads(a["dev/dev-pb1-arms-v1.descriptors.json"])
    assert len(descs) == 48 and all(ev.public_seed_matches(d) for d in descs)
    assert {d["command_plan"]["gate"] for d in descs[:24]} == {"G-PB1-LA"}
    commit = json.loads(a["commitments/dev-pb1-arms-v1.json"])
    assert ev.validate_commitment(commit) == []
    assert commit["descriptor_file_sha256"] == ev.sha256_bytes(a["dev/dev-pb1-arms-v1.descriptors.json"])
    bands = json.loads(a["bands/G-PB1-LA.bands.json"])
    assert bands["lower_is_better"]["M1_steady_abs_err_max_rad"] == 0.196
    assert bands["lower_is_better"]["M5f_action_at_limit_fraction"] == 0.01
    assert bands["lower_is_better"]["M9_falls_or_terminations"] == 0
    proto = json.loads(a["protocols/G-PB1-RA.protocol.json"])
    assert proto["dev_set_sha256"] == commit["descriptor_file_sha256"] and proto["episodes"] == 24


def test_collision_with_cal_refuses():
    m = _mod()
    a = m.build(_proposal(), [{"fingerprints": [], "descriptor_file_sha256": "c" * 64}], JOINTS, "a" * 64, "t")
    fp = json.loads(a["commitments/dev-pb1-arms-v1.json"])["fingerprints"][5]
    with pytest.raises(SystemExit):
        m.build(_proposal(), [{"fingerprints": [fp], "descriptor_file_sha256": "c" * 64}], JOINTS, "a" * 64, "t")
