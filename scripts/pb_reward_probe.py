"""Phase B M-B9.2 reward calibration probe (SIM class: env construction and stepping; no training, no checkpoint
writes, no DEV/CONFIRM access).

Measures the per-episode magnitude of every reward component, including the M-B9.1 isolation terms at UNIT
coefficients, for five controllers on the left-arm CAL v2 conditions (cal-pb1-v2, outside the repository) under the
pb1_left_arm training phase. The output is evidence for the coefficient proposal; no coefficient is chosen here.

Controllers: reference (the calibration reference: commanded target for the arm, 0 rad elsewhere), zero action,
untrained (TanhGaussianActor 256x256, seed 20261118), run-1 final and run-1 best-M1 (loaded read-only, deterministic).

Usage: python scripts/pb_reward_probe.py --out <new folder> --cal <CAL_cal-pb1-v2_descriptors.json>
       --run1-final <ckpt_final.json> --run1-best <gate checkpoint .json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
GATE = "G-PB1-LA"
UNTRAINED_SEED = 20_261_118
UNIT = {"posture_hold": 1.0, "root_anchor": 1.0, "action_d2": 1.0}


class ReferenceActor:
    """Each joint's action maps to its commanded target for the window about to run (0 rad when no schedule is
    active) through the env's own action mapping (identical to scripts/pb_smoke.py)."""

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


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_episode(env, actor, phase, desc):
    env.set_phase(dict(phase))
    env.set_condition(desc)
    obs = env.reset(seed=desc["command_plan"]["plan_seed"])
    comp, steps, fell, faulted = {}, 0, False, 0
    for _ in range(int(phase.get("max_steps", 400))):
        a = np.asarray(actor.deterministic_action(obs), dtype=np.float32)
        obs, _r, term, trunc, info = env.step(a)
        steps += 1
        faulted += int(bool(info.get("faulted")))
        for k, v in info["components"].items():
            comp[k] = comp.get(k, 0.0) + float(v)
        if term:
            fell = not bool(info.get("faulted"))
            break
        if trunc:
            break
    return {"index": desc["index"], "steps": steps, "fell": fell, "faulted_windows": faulted, "components": comp}


def summarise(rows):
    keys = sorted({k for r in rows for k in r["components"]})
    out = {}
    for k in keys:
        v = np.array([r["components"].get(k, 0.0) for r in rows])
        per_dec = np.array([r["components"].get(k, 0.0) / max(r["steps"], 1) for r in rows])
        out[k] = {"episode_mean": float(v.mean()), "episode_std": float(v.std()), "episode_min": float(v.min()),
                  "episode_max": float(v.max()), "per_decision_mean": float(per_dec.mean())}
    return {"episodes": len(rows), "falls": int(sum(r["fell"] for r in rows)),
            "faulted_windows": int(sum(r["faulted_windows"] for r in rows)),
            "mean_steps": float(np.mean([r["steps"] for r in rows])), "components": out}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--run1-final", dest="run1_final", required=True)
    ap.add_argument("--run1-best", dest="run1_best", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, check=True).stdout.strip()
    import pb_run_guard
    guard = pb_run_guard.install(out)
    from playground.rl.checkpoint import load_checkpoint
    from playground.rl.curriculum import M7_PB_STAGES
    from playground.rl.env import LocoEnv
    from playground.rl.ppo import TanhGaussianActor
    pb_run_guard.rebind_checkpoint_wires()

    cal = [d for d in json.loads(Path(a.cal).read_text(encoding="utf-8")) if d["command_plan"]["gate"] == GATE]
    base = M7_PB_STAGES[0]
    phase = dict(base.phase)
    phase["reward_coeffs"] = {**dict(base.phase.get("reward_coeffs", {})), **UNIT}
    env = LocoEnv()
    env.set_phase(dict(phase))
    obs_dim = len(env._get_obs())
    actors = {"reference": ReferenceActor(env), "zero": ZeroActor(env.action_dim),
              "untrained": TanhGaussianActor(obs_dim, env.action_dim, hidden=(256, 256), seed=UNTRAINED_SEED)}
    for name, p in (("run1_final", a.run1_final), ("run1_best", a.run1_best)):
        actors[name] = load_checkpoint(p, env=env)["actor"]
    log = {"format": "pb_reward_probe/1", "head": head, "worktree_dirty_tracked": dirty,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": base.id, "phase_reward_coeffs":
           phase["reward_coeffs"], "cal_file": str(a.cal), "cal_sha256": sha_file(a.cal), "cal_episodes": len(cal),
           "checkpoints": {"run1_final": {"path": a.run1_final, "sha256": sha_file(a.run1_final)},
                           "run1_best": {"path": a.run1_best, "sha256": sha_file(a.run1_best)}},
           "controllers": {}}
    try:
        for name, actor in actors.items():
            t0 = time.perf_counter()
            rows = [run_episode(env, actor, phase, d) for d in cal]
            with open(out / f"episodes_{name}.json", "x", encoding="utf-8") as f:
                json.dump(rows, f, indent=1)
            log["controllers"][name] = {**summarise(rows), "seconds": round(time.perf_counter() - t0, 1)}
            s = log["controllers"][name]
            print(name, "falls", s["falls"], {k: round(v["episode_mean"], 3)
                                              for k, v in s["components"].items() if v["episode_mean"]}, flush=True)
        env.set_condition(None)
    finally:
        log["guard_trips"] = list(guard.trips)
        log["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(out / "PROBE_LOG.json", "w", encoding="utf-8") as f:
            json.dump(log, f, indent=1, default=str)
    if guard.trips:
        raise SystemExit(f"run guard trips: {guard.trips}")


if __name__ == "__main__":
    main()
