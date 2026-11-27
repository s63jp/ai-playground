"""C4 calibration probe (READ-ONLY): unassisted standing vs the 0.6 reference, under the sealed retention protocol.

    .venv/Scripts/python.exe reports/c4_readonly_calibration.py <checkpoint.json> <out.json>

Loads one checkpoint, runs deterministic evaluations on the standing seeds, and writes ONLY to <out.json>.
It never trains and never writes into experiments/ or baselines/. Each row names its protocol seal, so two
rows are comparable only when the seal matches.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from playground.rl import retention as rt  # noqa: E402
from playground.rl.checkpoint import load_checkpoint  # noqa: E402
from playground.rl.env import LocoEnv  # noqa: E402
from playground.rl.eval import run_zero_episode  # noqa: E402


def _summarize(rows):
    return {
        "falls": int(sum(int(r.get("falls", 0) or 0) for r in rows)),
        "episodes_fell": int(sum(1 for r in rows if int(r.get("falls", 0) or 0) > 0)),
        "net_displacement_m_mean": float(np.mean([r["net_displacement_m"] for r in rows])),
        "net_displacement_m_max": float(np.max([r["net_displacement_m"] for r in rows])),
        "reward_total_mean": float(np.mean([r["reward_total"] for r in rows])),
        "reward_total_min": float(np.min([r["reward_total"] for r in rows])),
    }


def main(ckpt_path: str, out_path: str) -> dict:
    env = LocoEnv()
    seeds = [rt.RETENTION_SEED_BASE + i for i in range(rt.RETENTION_EPISODES)]
    report = {"checkpoint": str(ckpt_path), "seed_base": rt.RETENTION_SEED_BASE,
              "episodes": rt.RETENTION_EPISODES, "max_steps": rt.RETENTION_MAX_STEPS, "rows": {}}

    for assist in (0.0, 0.6):                                    # zero-action reference, both assists
        t0 = time.perf_counter()
        phase = rt.standing_phase(assist)
        rows = [run_zero_episode(env, seed=s, phase=phase, max_steps=rt.RETENTION_MAX_STEPS) for s in seeds]
        report["rows"][f"zero_action_assist_{assist}"] = {
            **_summarize(rows), "wall_s": round(time.perf_counter() - t0, 1)}

    actor = load_checkpoint(str(ckpt_path), env=env)["actor"]   # read-only load
    for assist in (0.0, 0.6):                                    # the policy under the sealed protocol
        t0 = time.perf_counter()
        res = rt.evaluate_retention(actor, upright_assist=assist, episodes=rt.RETENTION_EPISODES,
                                    seed_base=rt.RETENTION_SEED_BASE, max_steps=rt.RETENTION_MAX_STEPS, env=env)
        report["rows"][f"policy_assist_{assist}"] = {
            "passed": res["passed"], "criteria": res["criteria"], "protocol_sha256": res["protocol_sha256"],
            "policy": res["policy"], "zero_action": res["zero_action"], "wall_s": round(time.perf_counter() - t0, 1)}

    Path(out_path).write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
    print("wrote", sys.argv[2])
