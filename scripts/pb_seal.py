"""Phase B M-B7.2 sealing (SEAL class: no MuJoCo, no env, no training).

Creates, exclusively (never overwrites), under ``pb_sealed/``:
  dev/dev-pb1-arms-v1.descriptors.json      DEV set (24 per arm gate; indices 0-23 G-PB1-LA, 24-47 G-PB1-RA)
  dev/dev-pb1-arms-v1.distribution.json     its distribution spec
  commitments/dev-pb1-arms-v1.json          pb_condition_commitment/1 (fingerprints in clear: DEV is public)
  protocols/G-PB1-{LA,RA}.protocol.json     the evaluation protocol (metric windows, parameters, criteria)
  bands/G-PB1-{LA,RA}.bands.json            the ratified bands, with provenance
  SEAL_MANIFEST.json                        SHA-256 of every file above + inputs used

Inputs (read-only, SHA-checked): the ratified BAND_PROPOSAL.json and the CAL v1/v2 commitments (collision check).
Joint names come from the committed CAL distribution file, so nothing here imports the env or MuJoCo.

Usage: python scripts/pb_seal.py            (run once; refuses if pb_sealed/ already exists)
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

CAL = Path(r"C:\Users\jamie\pb_calibration\mb6_20261127")
PROPOSAL = CAL / "run_d_armfix" / "BAND_PROPOSAL.json"
DEV_SET_ID = "dev-pb1-arms-v1"
N_DEV = 24
GATES = (("G-PB1-LA", "m7_s1_left_arm", "left_arm"), ("G-PB1-RA", "m7_s1_right_arm", "right_arm"))
RATIFICATION = ("M-B7.2_BAND_RATIFICATION_REQUEST.md (owner: 'Ratify as proposed', 2026-11-28); "
                "M1 margin: M-B7.1_RECORD.md A3")
SCALE = 0.05
OUT = ROOT / "pb_sealed"


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build(proposal: dict, cal_commits: list, joints: list, gen_sha: str, created_at: str) -> dict:
    """Pure: returns {relative path: bytes} for every artefact. No file I/O, no env."""
    from playground.rl import pb_evidence as ev
    from playground.rl.conditions import sample_reset_perturbation, validate_spec

    spec = validate_spec({"joint_offsets": {j: [-SCALE, SCALE] for j in joints}}, joints)
    dist = {"reset_perturbation": {"joint_offsets": {j: list(r) for j, r in spec["joint_offsets"].items()}},
            "scale_rad": SCALE, "same_distribution_as": ["cal-pb1-v1", "cal-pb1-v2"],
            "command_plan": "S1 group schedule of the gate's group (targets +-0.35/+-0.7), shuffle=True, "
                            "plan seed = descriptor seed mod 2^32", "n_per_gate": N_DEV}
    dist_raw = ev.canonical_json(dist)
    spec_sha = ev.sha256_bytes(dist_raw)
    descs = []
    for gi, (gate, stage, _g) in enumerate(GATES):
        for i in range(N_DEV):
            idx = gi * N_DEV + i
            seed = ev.H("dev", DEV_SET_ID, idx)
            descs.append({"format": ev.DESCRIPTOR_FORMAT, "family": "dev", "set_id": DEV_SET_ID, "index": idx,
                          "seed": seed, "reset_perturbation": sample_reset_perturbation(seed, spec),
                          "command_plan": {"gate": gate, "stage": stage, "shuffle": True,
                                           "plan_seed": seed % (2 ** 32)},
                          "disturbance_schedule": [], "distribution_spec_sha256": spec_sha,
                          "generator_sha256": gen_sha})
    for d in descs:
        assert ev.validate_descriptor(d) == [] and ev.public_seed_matches(d)
    fps = [ev.fingerprint(d) for d in descs]
    cal_fps = {f for c in cal_commits for f in c["fingerprints"]}
    overlap = sorted(set(fps) & cal_fps)
    if overlap or len(set(fps)) != len(fps):
        raise SystemExit(f"collision: {len(overlap)} DEV fingerprints overlap CAL, or duplicates; nothing written")
    raw = ev.canonical_json(descs)
    commit = {"format": ev.COMMITMENT_FORMAT, "set_id": DEV_SET_ID, "family": "dev", "count": len(descs),
              "distribution_spec_sha256": spec_sha, "generator_sha256": gen_sha,
              "descriptor_file_sha256": ev.sha256_bytes(raw), "created_at": created_at,
              "approval_ref": RATIFICATION + "; proposal C", "fingerprints": fps}
    assert ev.validate_commitment(commit) == [], ev.validate_commitment(commit)
    files = {f"dev/{DEV_SET_ID}.descriptors.json": raw, f"dev/{DEV_SET_ID}.distribution.json": dist_raw,
             f"commitments/{DEV_SET_ID}.json": json.dumps(commit, indent=1).encode("utf-8")}
    for gate, stage, group in GATES:
        rows = proposal[gate]["rows"]
        m1 = proposal[gate]["m1band"]
        protocol = {
            "format": "pb_gate_protocol/1", "gate_id": gate, "stage_id": stage, "limb_group": group,
            "evaluator": "pb_eval", "evaluator_version": "1",
            "dev_set_id": DEV_SET_ID, "dev_set_sha256": commit["descriptor_file_sha256"],
            "episodes": N_DEV, "max_steps": 400, "policy_mode": "deterministic",
            "env": {"contract_version": 4, "action_repeat": 10, "timestep": 0.002, "dt": 0.02,
                    "upright_assist": 0.6, "assist_exempt": [], "target_velocity": [0.0, 0.0, 0.0],
                    "command_schedule": {"group": group, "targets_rad": [-0.7, -0.35, 0.35, 0.7],
                                         "hold_windows": 120, "transition_windows": 30, "shuffle": True}},
            "windows": {"segment": 150, "transition": 30, "hold": 120, "m1_steady_last": 30,
                        "m2_window": "transition + following hold (150)", "m2_max_lag": 60,
                        "first_segment_excluded_for_m2_m3": True},
            "parameters": {"m3_delta_min_rad": 0.1, "m4_band_rad": m1, "m4_hold_windows": 5,
                           "m5e_hysteresis_rad": m1 / 2, "m5f_epsilon": 0.02,
                           "m6_excluded_joints": ["left_ankle", "right_ankle", "waist_yaw"],
                           "m6_rest": "reference controller mean on the same condition",
                           "m7_com": "env full-body COM (mass-weighted xipos)"},
            "aggregation": "per joint; worst over commanded joints; worst case over episodes (rule R)",
            "regression_battery": "SND (standing retention) only for the first PB1 gate",
        }
        bands = {
            "format": "pb_gate_bands/1", "gate_id": gate,
            "lower_is_better": {
                "M1_steady_abs_err_max_rad": m1,
                "M2_lag_compensated_rms_rad": rows["M2"]["band_margin2"],
                "M3_overshoot_fraction": rows["M3"]["band_margin2"],
                "M5a_jerk_rms": rows["M5a"]["band_margin2"], "M5b_acc_rms": rows["M5b"]["band_margin2"],
                "M5c_action_rate_rms": rows["M5c"]["band_margin2"],
                "M5d_action_d2_rms": rows["M5d"]["band_margin2"],
                "M5e_oscillation_per_s": 1.0, "M5f_action_at_limit_fraction": 0.01,
                "M5g_torque_saturation_fraction": 0.01,
                "M6_uncommanded_max_abs_dev_rad": rows["M6"]["band_margin2"],
                "M7_root_xy_displacement_m": rows["M7_root"]["band_margin2"],
                "M7_com_excursion_m": rows["M7_com"]["band_margin2"],
                "M7_waist_yaw_abs_max_rad": rows["M7_waist"]["band_margin2"],
                "M7_torso_angvel_rms": rows["M7_angvel"]["band_margin2"],
                "M9_falls_or_terminations": 0},
            "higher_is_better": {"M8_chest_up_z_min": rows["M8_chest"]["band_margin2"],
                                 "M8_head_up_z_min": rows["M8_head"]["band_margin2"]},
            "rules": {"M4": "every target change settles within its segment (band = M1 band, H = 5); time reported",
                      "M2_lag": "reported only, not banded"},
            "noise_floor_check": {"M5a_floor": 7.3, "M5a_band_above_floor": rows["M5a"]["band_margin2"] > 7.3,
                                  "M5c_floor": 0.0, "M5d_floor": 0.0},
            "provenance": {"derived_on": "cal-pb1-v1 (reference worst x 2.0)", "validated_on": "cal-pb1-v2",
                           "proposal_file": str(PROPOSAL), "ratification": RATIFICATION,
                           "cal_commitments": [c["descriptor_file_sha256"] for c in cal_commits]},
        }
        files[f"protocols/{gate}.protocol.json"] = json.dumps(protocol, indent=1, sort_keys=True).encode("utf-8")
        files[f"bands/{gate}.bands.json"] = json.dumps(bands, indent=1, sort_keys=True).encode("utf-8")
    return files


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: sealed artefacts are never overwritten")
    prop_raw = PROPOSAL.read_bytes()
    prop_sha = sha_bytes(prop_raw)
    rec = (Path(r"C:\Users\jamie\audit_recovery_20261122\phase_b_kickoff_20261125")
           / "M-B7.2_BAND_RATIFICATION_REQUEST.md").read_text(encoding="utf-8")
    if prop_sha not in rec:
        raise SystemExit("BAND_PROPOSAL.json differs from the ratified file (SHA not in the ratification record)")
    cal_commits = [json.loads((CAL / f / f"CAL_{s}_commitment.json").read_text(encoding="utf-8"))
                   for f, s in (("run_b_probes", "cal-pb1-v1"), ("run_c_supplement", "cal-pb1-v2"))]
    joints = list(json.loads((CAL / "run_b_probes" / "CAL_cal-pb1-v1_distribution.json").read_text(
        encoding="utf-8"))["reset_perturbation"]["joint_offsets"])
    gen_sha = sha_bytes(Path(__file__).read_bytes())
    created = time.strftime("%Y-%m-%dT%H:%M:%S")
    files = build(json.loads(prop_raw), cal_commits, joints, gen_sha, created)
    OUT.mkdir()
    import pb_run_guard
    guard = pb_run_guard.install(OUT)
    for rel, data in files.items():
        p = OUT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "xb") as f:
            f.write(data)
    manifest = {"created_at": created, "generator_sha256": gen_sha, "band_proposal_sha256": prop_sha,
                "files": {rel: sha_bytes(data) for rel, data in sorted(files.items())}, "guard_trips": guard.trips}
    with open(OUT / "SEAL_MANIFEST.json", "xb") as f:
        f.write(json.dumps(manifest, indent=1).encode("utf-8"))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
