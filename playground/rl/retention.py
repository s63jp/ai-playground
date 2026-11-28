"""Retention test: does a policy still STAND after it has learned something else?

It answers the forgetting question with a matched comparison rather than a fixed number. The policy
and a zero-action control are run on the SAME seeds, the SAME standing phase and the SAME horizon,
so the reference moves with the physics instead of being hard-coded:

    no fall in any episode
    mean net drift      <=  DISPLACEMENT_FACTOR x zero-action mean drift
    mean reward         >=  REWARD_FRACTION     x zero-action mean reward

A failing retention result is a regression, not a warning: it is recorded in M-G with the same
protocol as the policy's other evaluations, and a training run that gates on it must not advance.

The `upright_assist` term matters. The env blends the policy's trunk, hip and knee targets toward
neutral by that weight, so standing WITH assist measures the assist as well as the policy. The
protocol records the weight explicitly; unassisted standing (weight 0) is the balance-only test.
"""
from __future__ import annotations

import copy

import numpy as np

from ..ml.registry import _hash as _seal_hash
from .curriculum import DEFAULT_STAGES
from .env import LocoEnv
from .eval import run_policy_episode, run_zero_episode

RETENTION_FORMAT = "standing_retention/1"
RETENTION_EVALUATOR = "rl.retention.standing"
RETENTION_EVALUATOR_VERSION = "retention/1"
RETENTION_EPISODES = 12
RETENTION_SEED_BASE = 97_010_000
RETENTION_MAX_STEPS = 400
DISPLACEMENT_FACTOR = 3.0        # drift allowed as a multiple of the zero-action drift
REWARD_FRACTION = 0.95           # reward required as a fraction of the zero-action reward


def protocol(upright_assist: float) -> dict:
    w = float(upright_assist)
    if not 0.0 <= w <= 1.0:
        raise ValueError("upright_assist must be in [0, 1]")
    return {"stage_id": "standing", "upright_assist": w, "episodes": RETENTION_EPISODES,
            "seed_base": RETENTION_SEED_BASE, "max_steps": RETENTION_MAX_STEPS,
            "policy_mode": "deterministic", "evaluator": RETENTION_EVALUATOR,
            "evaluator_version": RETENTION_EVALUATOR_VERSION,
            "displacement_factor": DISPLACEMENT_FACTOR, "reward_fraction": REWARD_FRACTION}


def standing_phase(upright_assist: float) -> dict:
    phase = copy.deepcopy(DEFAULT_STAGES[0].phase)     # the shared standing base, unchanged
    phase["upright_assist"] = float(upright_assist)
    return phase


def _mean(rows, key) -> float:
    return float(np.mean([float(r.get(key) or 0.0) for r in rows]))


def _summary(rows) -> dict:
    return {"net_displacement_m_mean": _mean(rows, "net_displacement_m"),
            "reward_total_mean": _mean(rows, "reward_total"),
            "falls_total": int(sum(int(r.get("falls", 0) or 0) for r in rows)),
            "episodes": len(rows)}


def evaluate_retention(actor, *, upright_assist: float = 0.6, episodes: int = RETENTION_EPISODES,
                       seed_base: int = RETENTION_SEED_BASE, max_steps: int = RETENTION_MAX_STEPS,
                       env=None) -> dict:
    """Run the policy and the zero-action control under the identical standing protocol.

    Never mutates the policy. Returns the protocol, its seal, both summaries, the three criteria
    and `passed`. `actor` needs only `deterministic_action`."""
    proto = protocol(upright_assist)
    proto["episodes"] = int(episodes)
    proto["seed_base"] = int(seed_base)
    proto["max_steps"] = int(max_steps)
    env = env if env is not None else LocoEnv()
    phase = standing_phase(upright_assist)
    seeds = [int(seed_base) + i for i in range(int(episodes))]
    pol_rows = [run_policy_episode(actor, env, seed=s, phase=phase, max_steps=int(max_steps)) for s in seeds]
    zero_rows = [run_zero_episode(env, seed=s, phase=phase, max_steps=int(max_steps)) for s in seeds]
    pol, zero = _summary(pol_rows), _summary(zero_rows)

    criteria = {
        "no_falls": pol["falls_total"] == 0,
        "drift_within_zero_action_bound": pol["net_displacement_m_mean"]
            <= DISPLACEMENT_FACTOR * zero["net_displacement_m_mean"],
        "reward_within_zero_action_bound": pol["reward_total_mean"]
            >= REWARD_FRACTION * zero["reward_total_mean"],
    }
    return {"format": RETENTION_FORMAT, "protocol": proto, "protocol_sha256": _seal_hash(proto),
            "seeds": seeds, "policy": pol, "zero_action": zero, "criteria": criteria,
            "passed": all(criteria.values())}


def retention_metrics(result: dict) -> dict:
    """Flat numeric metrics for M-G records."""
    p, z = result["policy"], result["zero_action"]
    return {"passed": 1.0 if result["passed"] else 0.0,
            "policy_falls": float(p["falls_total"]),
            "policy_net_displacement_m": p["net_displacement_m_mean"],
            "zero_net_displacement_m": z["net_displacement_m_mean"],
            "policy_reward_total": p["reward_total_mean"],
            "zero_reward_total": z["reward_total_mean"]}


