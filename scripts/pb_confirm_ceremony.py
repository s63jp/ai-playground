"""Phase B M-B7.3 CONFIRM ceremony (SEAL class: no MuJoCo, no env, no training).

For each arm gate, one CONFIRM set of N = 59 conditions (D10: p = 0.05), generated with keyed seeds
K(salt, set_id, i) from the same distribution as CAL/DEV (0.05 rad perturbation, S1 group schedule shuffled).

Writes (exclusive create; never overwrites):
  <store>/<set_id>/salt.bin            32 bytes from os.urandom          (read-only after writing)
  <store>/<set_id>/descriptors.json    canonical JSON descriptor file    (read-only after writing)
  pb_sealed/commitments/<set_id>.json  pb_condition_commitment/1 with salt SHA and descriptor-file SHA ONLY
  pb_sealed/CONFIRM_SEAL_MANIFEST.json

The salt, the seeds, the descriptors and the CONFIRM fingerprints are NEVER printed, logged or written to the
repository. Collision with any committed CAL/DEV fingerprint discards the whole set and reseals it under the next
set id (no instance swapping, so the ceremony cannot select); every attempt is recorded in the manifest.
The store folders stay writable so the confirmation runner can create its ledger there later.

Usage: python scripts/pb_confirm_ceremony.py     (run once)
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

STORE = Path(r"C:\Users\jamie\pb_confirmation_store")
CAL = Path(r"C:\Users\jamie\pb_calibration\mb6_20261127")
SEALED = ROOT / "pb_sealed"
N_CONFIRM = 59
SCALE = 0.05
GATES = (("G-PB1-LA", "m7_s1_left_arm", "confirm-pb1-la"), ("G-PB1-RA", "m7_s1_right_arm", "confirm-pb1-ra"))
APPROVAL = "M-B7.3 (owner: 'Proceed to M-B7.3', 2026-11-28); N per D10 p=0.05 (M-B7.1_RECORD.md A4)"
MAX_RESEALS = 5


def build_confirm(salt: bytes, set_id: str, gate: str, stage: str, joints: list, gen_sha: str) -> tuple:
    """Pure: (descriptor_bytes, distribution_bytes, fingerprints). Same distribution as CAL/DEV; keyed seeds."""
    from playground.rl import pb_evidence as ev
    from playground.rl.conditions import sample_reset_perturbation, validate_spec

    spec = validate_spec({"joint_offsets": {j: [-SCALE, SCALE] for j in joints}}, joints)
    dist = {"reset_perturbation": {"joint_offsets": {j: list(r) for j, r in spec["joint_offsets"].items()}},
            "scale_rad": SCALE, "same_distribution_as": ["cal-pb1-v1", "cal-pb1-v2", "dev-pb1-arms-v1"],
            "command_plan": "S1 group schedule of the gate's group (targets +-0.35/+-0.7), shuffle=True, "
                            "plan seed = descriptor seed mod 2^32", "n_per_gate": N_CONFIRM, "gate": gate}
    dist_raw = ev.canonical_json(dist)
    spec_sha = ev.sha256_bytes(dist_raw)
    descs = []
    for i in range(N_CONFIRM):
        seed = ev.K(salt, set_id, i)
        d = {"format": ev.DESCRIPTOR_FORMAT, "family": "confirm", "set_id": set_id, "index": i, "seed": seed,
             "reset_perturbation": sample_reset_perturbation(seed, spec),
             "command_plan": {"gate": gate, "stage": stage, "shuffle": True, "plan_seed": seed % (2 ** 32)},
             "disturbance_schedule": [], "distribution_spec_sha256": spec_sha, "generator_sha256": gen_sha}
        assert ev.validate_descriptor(d) == []
        descs.append(d)
    return ev.canonical_json(descs), dist_raw, [ev.fingerprint(d) for d in descs]


def public_fingerprints() -> set:
    fps = set()
    for f in (CAL / "run_b_probes" / "CAL_cal-pb1-v1_commitment.json",
              CAL / "run_c_supplement" / "CAL_cal-pb1-v2_commitment.json",
              SEALED / "commitments" / "dev-pb1-arms-v1.json"):
        fps |= set(json.loads(f.read_text(encoding="utf-8"))["fingerprints"])
    return fps


def main():
    from playground.rl import pb_evidence as ev
    joints = list(json.loads((CAL / "run_b_probes" / "CAL_cal-pb1-v1_distribution.json").read_text(
        encoding="utf-8"))["reset_perturbation"]["joint_offsets"])
    public = public_fingerprints()
    gen_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest_path = SEALED / "CONFIRM_SEAL_MANIFEST.json"
    if manifest_path.exists():
        raise SystemExit("CONFIRM already sealed: the ceremony runs once")
    STORE.mkdir(exist_ok=True)
    import pb_run_guard
    guard = pb_run_guard.install(STORE, SEALED)
    created = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest = {"created_at": created, "generator_sha256": gen_sha, "approval_ref": APPROVAL,
                "public_fingerprints_checked": len(public), "sets": [], "attempts": []}
    for gate, stage, base in GATES:
        for version in range(1, MAX_RESEALS + 1):
            set_id = f"{base}-v{version}"
            folder = STORE / set_id
            if folder.exists():
                raise SystemExit(f"{folder} exists: refusing to reuse a CONFIRM set id")
            salt = os.urandom(32)
            raw, dist_raw, fps = build_confirm(salt, set_id, gate, stage, joints, gen_sha)
            overlap = len(set(fps) & public)
            duplicates = len(fps) - len(set(fps))
            manifest["attempts"].append({"gate": gate, "set_id": set_id, "overlap_with_cal_dev": overlap,
                                         "duplicates": duplicates, "kept": overlap == 0 and duplicates == 0})
            if overlap or duplicates:
                del salt, raw, fps                  # discarded whole; nothing written; next set id
                continue
            folder.mkdir()
            for name, data in (("salt.bin", salt), ("descriptors.json", raw), ("distribution.json", dist_raw)):
                with open(folder / name, "xb") as f:
                    f.write(data)
                os.chmod(folder / name, stat.S_IREAD)          # read-only (procedural protection, spec 6.3)
            commit = {"format": ev.COMMITMENT_FORMAT, "set_id": set_id, "family": "confirm", "count": N_CONFIRM,
                      "distribution_spec_sha256": ev.sha256_bytes(dist_raw), "generator_sha256": gen_sha,
                      "descriptor_file_sha256": ev.sha256_bytes(raw), "salt_sha256": ev.sha256_bytes(salt),
                      "created_at": created, "approval_ref": APPROVAL}
            assert ev.validate_commitment(commit) == [], ev.validate_commitment(commit)
            cpath = SEALED / "commitments" / f"{set_id}.json"
            with open(cpath, "xb") as f:
                f.write(json.dumps(commit, indent=1).encode("utf-8"))
            manifest["sets"].append({"gate": gate, "set_id": set_id, "count": N_CONFIRM,
                                     "commitment_file": f"commitments/{set_id}.json",
                                     "commitment_sha256": hashlib.sha256(cpath.read_bytes()).hexdigest()})
            del salt
            break
        else:
            raise SystemExit(f"{gate}: no collision-free CONFIRM set in {MAX_RESEALS} attempts")
    manifest["guard_trips"] = list(guard.trips)
    with open(manifest_path, "xb") as f:
        f.write(json.dumps(manifest, indent=1).encode("utf-8"))
    print(json.dumps(manifest, indent=1))               # contains no salt, seed, descriptor or CONFIRM fingerprint


if __name__ == "__main__":
    main()
