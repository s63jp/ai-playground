"""Phase B M-B10.2 reward probe with exploration (SIM class: env construction and stepping; no training, no
checkpoint writes, no DEV/CONFIRM access).

Owner decision on M-B9.6 ("R1, as recommended"): the probe must include exploration. The M-B9.2 probe
(scripts/pb_reward_probe.py, kept unchanged for provenance) ran deterministic controllers only, and so missed that
action_d2 on SAMPLED actions made the per-step reward negative.

This probe runs the pb1_left_arm phase on the CAL v2 left-arm conditions (cal-pb1-v2, outside the repository) for
deterministic AND stochastic controllers, and logs, PER DECISION, every reward component with the three isolation
quadratics at unit coefficients. Since a unit quadratic is exactly −x, the log holds each raw quantity x
(posture_sq, root_sq, action_d2_sq) per decision. Any kernel coefficient w and scale s can then be evaluated offline,
w·exp(−x/s) per decision, without new simulation. No coefficient is chosen here.

Stochastic controllers sample exactly as the PPO trainer does: z = atanh(a_det) + sigma·eps, a = tanh(z), with eps
from a seeded numpy generator per (controller, episode).

Usage: python scripts/pb_kernel_probe.py --out <new folder> --cal <CAL_cal-pb1-v2_descriptors.json>
       --run1-final <ckpt_final.json> --run2-last <gate checkpoint .json>
"""
from __future__ import annotations

import argparse
import hashlib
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
UNTRAINED_SEED = 20_261_118
NOISE_SEED = 20_261_129
UNIT = {"posture_hold": 1.0, "root_anchor": 1.0, "action_d2": 1.0}
LOGGED = ("alive", "upright", "velocity_tracking", "fall", "limb_tracking", "smoothness", "effort", "stability",
          "posture_hold", "root_anchor", "action_d2")
A_CLIP = 0.999999


class ReferenceActor:
    """The calibration reference (identical to scripts/pb_reward_probe.py)."""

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


class Noisy:
    """Wraps a deterministic controller with the trainer's tanh-Gaussian sampling at a fixed sigma."""

    def __init__(self, base, sigma):
        self.base, self.sigma, self.rng = base, float(sigma), None

    def reseed(self, key):
        self.rng = np.random.default_rng(key)

    def deterministic_action(self, obs):
        a = np.clip(np.asarray(self.base.deterministic_action(obs), dtype=np.float64), -A_CLIP, A_CLIP)
        z = np.arctanh(a) + self.sigma * self.rng.standard_normal(a.shape)
        return np.tanh(z).astype(np.float32)


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_episode(env, actor, phase, desc):
    env.set_phase(dict(phase))
    env.set_condition(desc)
    obs = env.reset(seed=desc["command_plan"]["plan_seed"])
    per = {k: [] for k in LOGGED}
    steps, fell, faulted = 0, False, 0
    for _ in range(int(phase.get("max_steps", 400))):
        a = np.asarray(actor.deterministic_action(obs), dtype=np.float32)
        obs, _r, term, trunc, info = env.step(a)
        steps += 1
        faulted += int(bool(info.get("faulted")))
        for k in LOGGED:
            per[k].append(float(info["components"].get(k, 0.0)))
        if term:
            fell = not bool(info.get("faulted"))
            break
        if trunc:
            break
    return {"index": desc["index"], "steps": steps, "fell": fell, "faulted_windows": faulted, "per_decision": per}


def summarise(rows):
    out = {}
    for k in LOGGED:
        ep = np.array([sum(r["per_decision"][k]) for r in rows])
        pd = np.array([np.mean(r["per_decision"][k]) if r["steps"] else 0.0 for r in rows])
        out[k] = {"episode_mean": float(ep.mean()), "per_decision_mean": float(pd.mean())}
    return {"episodes": len(rows), "falls": int(sum(r["fell"] for r in rows)),
            "faulted_windows": int(sum(r["faulted_windows"] for r in rows)),
            "mean_steps": float(np.mean([r["steps"] for r in rows])), "components": out}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--run1-final", dest="run1_final", required=True)
    ap.add_argument("--run2-last", dest="run2_last", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    # keep torch's compile cache inside the output folder (the M-B9.2 probe tripped the guard on it)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(out / "_torch_cache")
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
    coeffs = {k: v for k, v in dict(base.phase.get("reward_coeffs", {})).items() if k == "limb_tracking"}
    phase["reward_coeffs"] = {**coeffs, **UNIT}
    env = LocoEnv()
    env.set_phase(dict(phase))
    obs_dim = len(env._get_obs())
    ref, zero = ReferenceActor(env), ZeroActor(env.action_dim)
    untrained = TanhGaussianActor(obs_dim, env.action_dim, hidden=(256, 256), seed=UNTRAINED_SEED)
    run1 = load_checkpoint(a.run1_final, env=env)["actor"]
    run2 = load_checkpoint(a.run2_last, env=env)["actor"]
    actors = {
        "reference": ref, "reference_s1.00": Noisy(ref, 1.0), "reference_s0.44": Noisy(ref, 0.44),
        "zero": zero,
        "untrained": untrained, "untrained_s1.00": Noisy(untrained, 1.0),
        "run1_final": run1, "run1_final_s0.55": Noisy(run1, 0.55),
        "run2_last": run2,
    }
    log = {"format": "pb_kernel_probe/1", "head": head, "worktree_dirty_tracked": dirty,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": base.id, "phase_reward_coeffs":
           phase["reward_coeffs"], "noise_seed": NOISE_SEED, "cal_file": str(a.cal), "cal_sha256": sha_file(a.cal),
           "cal_episodes": len(cal),
           "checkpoints": {"run1_final": {"path": a.run1_final, "sha256": sha_file(a.run1_final)},
                           "run2_last": {"path": a.run2_last, "sha256": sha_file(a.run2_last)}},
           "controllers": {}}
    try:
        for ci, (name, actor) in enumerate(actors.items()):
            t0 = time.perf_counter()
            rows = []
            for d in cal:
                if isinstance(actor, Noisy):
                    actor.reseed([NOISE_SEED, ci, int(d["index"])])
                rows.append(run_episode(env, actor, phase, d))
            with open(out / f"episodes_{name}.json", "x", encoding="utf-8") as f:
                json.dump(rows, f)
            log["controllers"][name] = {**summarise(rows), "seconds": round(time.perf_counter() - t0, 1)}
            s = log["controllers"][name]
            print(name, "falls", s["falls"], f"steps {s['mean_steps']:.0f}",
                  {k: round(v["per_decision_mean"], 4) for k, v in s["components"].items() if v["per_decision_mean"]},
                  flush=True)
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
