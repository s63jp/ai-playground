"""Phase B M-B7.5 smoke test (SIM class: env construction and stepping; no training, no checkpoints).

1. The validity triad on the SEALED DEV set through the production evaluator path (pb_eval.evaluate_dev + snd_check):
   reference controller (expected dev_passed), zero action and the untrained policy (expected dev_failed).
2. The confirmation path (confirmation.run_confirmation + pb_eval.confirm_condition_fn) on a THROWAWAY store built
   from 2 DEV conditions inside the output folder. The real CONFIRM store is never opened.

Usage: python scripts/pb_smoke.py --out <new folder>      (the folder must not exist)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
GATE = "G-PB1-LA"
POLICY_SEED = 20_261_118


class ReferenceActor:
    """The calibration reference controller as an 'actor': each joint's action maps to its commanded target for the
    window about to run (0 rad when no schedule is active), through the env's own action mapping."""

    def __init__(self, env):
        self.env = env

    def deterministic_action(self, _obs):
        e = self.env
        q = e._schedule_value_at(e._cmd_window + 1) if e._cmd_plan is not None else np.zeros(e.action_dim)
        return np.array([(float(q[i]) - e.joint_range[j][0]) / (e.joint_range[j][1] - e.joint_range[j][0]) * 2 - 1
                         for i, j in enumerate(e.joint_names)], dtype=np.float32)


class ZeroActor:
    def __init__(self, n):
        self.n = n

    def deterministic_action(self, _obs):
        return np.zeros(self.n, dtype=np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True,
                           check=True).stdout.strip()
    import pb_run_guard
    guard = pb_run_guard.install(out)
    from playground.rl import confirmation as cf
    from playground.rl import continuation_policy as cp
    from playground.rl import pb_evidence as ev
    from playground.rl.curriculum import M7_PB_STAGES
    from playground.rl.env import LocoEnv
    from playground.rl.pb_eval import (
        confirm_condition_fn,
        evaluate_dev,
        load_sealed,
        snd_check,
    )
    from playground.rl.ppo import TanhGaussianActor
    pb_run_guard.rebind_checkpoint_wires()
    log = {"head": head, "worktree_dirty": dirty, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "triad": {}}
    phase = dict(M7_PB_STAGES[0].phase)
    ladder = cp.resolve_ladder("m7_pb")
    fp = cp.ladder_fingerprint(ladder.stages)
    env = LocoEnv()
    actors = {"reference": ReferenceActor(env), "zero": ZeroActor(env.action_dim),
              "untrained": TanhGaussianActor(len(env._get_obs()), env.action_dim, hidden=(256, 256),
                                             seed=POLICY_SEED)}
    try:
        for name, actor in actors.items():
            t0 = time.perf_counter()
            snd = snd_check(actor, env=env)
            rec = evaluate_dev(GATE, actor, env=env, phase=phase, brain_uid=f"smoke-{name}", ladder_id="m7_pb",
                               curriculum_fingerprint=fp, actor_sha256="0" * 64,
                               checkpoint_content_sha256="0" * 64, created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                               snd=snd)
            errs = ev.validate_gate_result({k: v for k, v in rec.items() if k != "protocol"})
            fails = {}
            for e in rec["per_episode"]:
                for f in e["failed"]:
                    fails[f] = fails.get(f, 0) + 1
            log["triad"][name] = {"status": rec["status"], "episodes": len(rec["per_episode"]),
                                  "episodes_passed": sum(e["passed"] for e in rec["per_episode"]),
                                  "failures_by_metric": fails, "snd": snd, "schema_errors": errs,
                                  "worst_M1": rec["worst_case"]["M1_steady_abs_err_max_rad"],
                                  "seconds": round(time.perf_counter() - t0, 1)}
            with open(out / f"gate_result_{name}.json", "x", encoding="utf-8") as f:
                json.dump(rec, f, indent=1, default=float)
            print(name, {k: v for k, v in log["triad"][name].items() if k != "snd"}, flush=True)
        # ---- confirmation path on a throwaway store (2 DEV conditions), never the real store
        sealed = load_sealed(GATE)
        store = out / "throwaway_store"
        store.mkdir()
        descs = sealed["dev"][:2]
        raw, salt = ev.canonical_json(descs), os.urandom(32)
        (store / "descriptors.json").write_bytes(raw)
        (store / "salt.bin").write_bytes(salt)
        commit = {"format": ev.COMMITMENT_FORMAT, "set_id": "smoke-throwaway", "family": "confirm", "count": 2,
                  "distribution_spec_sha256": "0" * 64, "generator_sha256": "0" * 64,
                  "descriptor_file_sha256": ev.sha256_bytes(raw), "salt_sha256": ev.sha256_bytes(salt),
                  "created_at": "smoke", "approval_ref": "M-B7.5 smoke (throwaway store)"}
        conf = cf.run_confirmation(store_root=store, commitment=commit, public_commitments=[], gate_id=GATE,
                                   brain_uid="smoke-reference", checkpoint_content_sha256="1" * 64,
                                   protocol_sha256=sealed["protocol_seal"], bands_sha256=sealed["bands_sha256"],
                                   dev_set_sha256=sealed["dev_set_sha256"], max_failed_attempts=2, ledger_mirror={},
                                   evaluate_condition=confirm_condition_fn(GATE, actors["reference"], phase=phase,
                                                                           env=env), created_at="smoke")
        log["confirmation_path"] = conf
        print("confirmation path", conf, flush=True)
    finally:
        log["guard_trips"] = list(guard.trips)
        log["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(out / "SMOKE_LOG.json", "w", encoding="utf-8") as f:
            json.dump(log, f, indent=1, default=str)
    if guard.trips:
        raise SystemExit(f"run guard trips: {guard.trips}")


if __name__ == "__main__":
    main()
