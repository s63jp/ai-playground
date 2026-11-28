"""M-B7.3a: pure tests for scripts/pb_confirm_ceremony.py build_confirm() with fixed synthetic salts.
No store is created, nothing is written, no env, no MuJoCo."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from playground.rl import pb_evidence as ev

ROOT = Path(__file__).resolve().parent.parent
JOINTS = ["head_pitch", "left_elbow", "left_shoulder", "right_elbow", "right_shoulder", "waist_yaw"]


def _mod():
    spec = importlib.util.spec_from_file_location("pb_confirm_under_test", ROOT / "scripts/pb_confirm_ceremony.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_keyed_generation_is_deterministic_per_salt_and_unlinkable_without_it():
    m = _mod()
    s1, s2 = bytes(range(32)), bytes(32)
    a = m.build_confirm(s1, "confirm-test-v1", "G-PB1-LA", "m7_s1_left_arm", JOINTS, "a" * 64)
    b = m.build_confirm(s1, "confirm-test-v1", "G-PB1-LA", "m7_s1_left_arm", JOINTS, "a" * 64)
    c = m.build_confirm(s2, "confirm-test-v1", "G-PB1-LA", "m7_s1_left_arm", JOINTS, "a" * 64)
    assert a == b and a[0] != c[0]
    descs = json.loads(a[0])
    assert len(descs) == m.N_CONFIRM == 59
    assert all(d["family"] == "confirm" and d["seed"] == ev.K(s1, "confirm-test-v1", d["index"]) for d in descs)
    assert not any(ev.public_seed_matches(d) for d in descs)
    assert len(set(a[2])) == 59


def test_commitment_shape_carries_no_secret():
    m = _mod()
    salt = bytes(range(32))
    raw, dist, fps = m.build_confirm(salt, "confirm-test-v1", "G-PB1-RA", "m7_s1_right_arm", JOINTS, "a" * 64)
    commit = {"format": ev.COMMITMENT_FORMAT, "set_id": "confirm-test-v1", "family": "confirm", "count": 59,
              "distribution_spec_sha256": ev.sha256_bytes(dist), "generator_sha256": "a" * 64,
              "descriptor_file_sha256": ev.sha256_bytes(raw), "salt_sha256": ev.sha256_bytes(salt),
              "created_at": "t", "approval_ref": "synthetic"}
    assert ev.validate_commitment(commit) == []
    assert ev.validate_commitment({**commit, "fingerprints": fps})            # fingerprints never in the repo
    src = (ROOT / "scripts/pb_confirm_ceremony.py").read_text(encoding="utf-8")
    assert "print(salt" not in src and "print(raw" not in src and "print(fps" not in src
