"""Capability-gated training: the held-out gates the PPO trainer consults before advancing.

The trainer (rl/ppo.py PPOTrainer, gate=...) calls the gate with the stage being LEFT when that
stage's decision budget has elapsed. A pass is the only thing that advances it. Two gates:

  standing          StandingGate  - the retention test (rl/retention.py): the policy must stand as well
                                    as the zero-action control under the same seeds and assist. This is
                                    the prerequisite for limb training, so the S1 ladder cannot start a
                                    limb stage before it stands.
  m7_s1_* limb      S1Gate        - the existing held-out S1 evaluator (rl/s1_eval.py): each limb must be
                                    mastered on its own commanded schedule, with posture and falls.

`CapabilityGate` routes by stage id. Shared by both: a fixed protocol (sealed; changing it changes
every protocol_sha256), a check that the evaluation did not change the policy's parameters, a result
for passes AND failures appended to <run>/gate_log.jsonl, and optional hooks for checkpointing and
registration / M-G recording. A gate exception is never a pass; the trainer propagates it.

No new evaluator and no new threshold live here: the S1 bands are the calibration evidence in
reports/M7_1A_S1_PROBE.json, and the standing bounds are the zero-action control measured at run time.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..ml.registry import _hash as _seal_hash
from .curriculum import M7_S1_STAGES
from .retention import (RETENTION_EPISODES, RETENTION_MAX_STEPS, RETENTION_SEED_BASE,
                        evaluate_retention, retention_metrics)
from .s1_eval import _PROBE_JSON, evaluate_s1_limb

GATE_FORMAT = "capability_gate_result/1"
GATE_LOG = "gate_log.jsonl"
KIND_STAGE = "stage"             # a gate decision: may advance the curriculum, is checkpointed/registered
KIND_RETENTION = "retention"     # a re-check of a mastered stage: measured and logged, never advances anything
S1_EVALUATOR = "rl.s1_eval.evaluate_s1_limb"
S1_EVALUATOR_VERSION = "s1_eval/1"
STANDING = "standing"
STANDING_GATE_NAME = "standing_retention"
STANDING_ASSIST = 0.6                # the standing base phase's own assist: the gate tests training's condition

# The S1 protocol. Changing any field changes every protocol_sha256.
S1_GATE_EPISODES = 12
S1_GATE_SEED_BASE = 97_010_000
S1_GATE_MAX_STEPS = 400              # equals LocoEnv's default episode length (tested)


class GateError(RuntimeError):
    pass


def gated_stage_ids(ladder=M7_S1_STAGES) -> list:
    """Stages that must pass a gate before the next begins: every env-ready stage EXCEPT the final one,
    which runs forever (the trainer never gates into or out of it)."""
    return [s.id for s in ladder[:-1] if s.env_ready]


def _s1_stage(stage_id: str):
    if stage_id == STANDING:
        raise GateError("standing is gated by the retention test, not the S1 evaluator")
    for s in M7_S1_STAGES[1:]:
        if s.id == stage_id:
            return s
    raise GateError(f"{stage_id!r} is not an S1 limb stage")


def protocol_for(stage_id: str) -> dict:
    """The sealed S1 protocol for one limb stage."""
    _s1_stage(stage_id)
    probe = Path(_PROBE_JSON)
    return {"stage_id": stage_id, "episodes": S1_GATE_EPISODES, "seed_base": S1_GATE_SEED_BASE,
            "max_steps": S1_GATE_MAX_STEPS, "policy_mode": "deterministic",
            "evaluator": S1_EVALUATOR, "evaluator_version": S1_EVALUATOR_VERSION,
            "bands_sha256": (hashlib.sha256(probe.read_bytes()).hexdigest() if probe.is_file() else None)}


def actor_state_sha256(actor) -> str:
    """SHA-256 over the actor's parameters, in key order. Identical weights give identical hashes."""
    h = hashlib.sha256()
    sd = actor.state_dict()
    for k in sorted(sd):
        h.update(k.encode("utf-8"))
        h.update(sd[k].numpy().tobytes())
    return h.hexdigest()


def gate_metrics(verdict: dict) -> dict:
    """Flat numeric metrics for M-G records: pass flag, falls, posture and per-joint steady error."""
    out = {"mastered": 1.0 if verdict.get("mastered") is True else 0.0,
           "falls": float(verdict["falls"]["count"]),
           "chest_up_z_min": float(verdict["posture"]["chest_up_z_min"])}
    for joint, row in verdict["joints"].items():
        out[f"{joint}.steady_abs_err_rad"] = float(row["steady_abs_err_rad"])
    return out


class _GateBase:
    def __init__(self, run_dir, *, actor, training_steps, iteration, checkpointer=None, recorder=None):
        self.run_dir = Path(run_dir)
        self.actor = actor
        self.training_steps = training_steps   # zero-argument callables: always the trainer's counters
        self.iteration = iteration
        self.checkpointer = checkpointer       # (stage_id, steps) -> {"path", "content_sha256"}
        self.recorder = recorder               # result -> result (registration / M-G); may add fields
        self.results: list = []

    def _sealed_result(self, *, stage_id, gate, protocol, passed, seeds, metrics, verdict, sha_before,
                       kind=KIND_STAGE):
        steps = int(self.training_steps())
        retention = kind == KIND_RETENTION
        result = {
            "format": GATE_FORMAT, "kind": kind, "gate": gate, "stage_id": stage_id, "passed": passed is True,
            "iteration": int(self.iteration()), "training_steps": steps,
            "protocol": protocol, "protocol_sha256": _seal_hash(protocol),
            "actor_state_sha256": sha_before, "seeds": list(seeds),
            "metrics": metrics, "verdict": verdict,
            # A retention re-check measures the current policy; it saves no checkpoint and registers
            # nothing (its evidence is the log line below).
            "checkpoint": (None if retention or not self.checkpointer else self.checkpointer(stage_id, steps)),
            "brain_uid": None,
        }
        if self.recorder is not None and not retention:
            result = self.recorder(result) or result
        if not retention:
            self.results.append(result)
        self._log(result)
        return result

    def _log(self, result: dict) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with open(self.run_dir / GATE_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(result, sort_keys=True) + "\n")

    def _check_unchanged(self, sha_before: str) -> None:
        if actor_state_sha256(self.actor) != sha_before:
            raise GateError("the held-out evaluation changed the policy's parameters; result refused")


class S1Gate(_GateBase):
    """Gate for one S1 limb stage: the sealed S1 protocol, scored by the existing evaluator."""

    def __init__(self, run_dir, *, actor, training_steps, iteration, checkpointer=None, recorder=None,
                 evaluate=evaluate_s1_limb):
        super().__init__(run_dir, actor=actor, training_steps=training_steps, iteration=iteration,
                         checkpointer=checkpointer, recorder=recorder)
        self._evaluate = evaluate

    def __call__(self, stage_id: str) -> dict:
        return self._run(stage_id, KIND_STAGE)

    def retain(self, stage_id: str) -> dict:
        """Re-evaluate an already-mastered limb under the same sealed protocol (retention check)."""
        return self._run(stage_id, KIND_RETENTION)

    def _run(self, stage_id: str, kind: str) -> dict:
        protocol = protocol_for(stage_id)           # validates the stage id
        sha_before = actor_state_sha256(self.actor)
        verdict = self._evaluate(None, stage_id, policy=self.actor,
                                 episodes=protocol["episodes"], seed_base=protocol["seed_base"])
        self._check_unchanged(sha_before)
        return self._sealed_result(stage_id=stage_id, gate="s1_limb", protocol=protocol,
                                   passed=verdict.get("mastered") is True, seeds=verdict["seeds"],
                                   metrics=gate_metrics(verdict), verdict=verdict, sha_before=sha_before,
                                   kind=kind)


class StandingGate(_GateBase):
    """Gate for the standing base: the retention test under the training condition (assist 0.6)."""

    def __init__(self, run_dir, *, actor, training_steps, iteration, checkpointer=None, recorder=None,
                 evaluate=evaluate_retention):
        super().__init__(run_dir, actor=actor, training_steps=training_steps, iteration=iteration,
                         checkpointer=checkpointer, recorder=recorder)
        self._evaluate = evaluate

    def __call__(self, stage_id: str) -> dict:
        return self._run(stage_id, KIND_STAGE)

    def retain(self, stage_id: str) -> dict:
        return self._run(stage_id, KIND_RETENTION)

    def _run(self, stage_id: str, kind: str) -> dict:
        if stage_id != STANDING:
            raise GateError(f"StandingGate only gates {STANDING!r}, not {stage_id!r}")
        sha_before = actor_state_sha256(self.actor)
        res = self._evaluate(self.actor, upright_assist=STANDING_ASSIST, episodes=RETENTION_EPISODES,
                             seed_base=RETENTION_SEED_BASE, max_steps=RETENTION_MAX_STEPS)
        self._check_unchanged(sha_before)
        verdict = {"criteria": res["criteria"], "policy": res["policy"], "zero_action": res["zero_action"]}
        return self._sealed_result(stage_id=STANDING, gate=STANDING_GATE_NAME, protocol=res["protocol"],
                                   passed=res["passed"], seeds=res["seeds"], metrics=retention_metrics(res),
                                   verdict=verdict, sha_before=sha_before, kind=kind)


class CapabilityGate:
    """The one gate the trainer is given. Routes 'standing' to StandingGate and each S1 limb stage to
    S1Gate. Every stage result, pass or fail, is kept in `results` in the order it was produced.

    `retain(stage_ids)` re-evaluates mastered stages under the protocol each was gated with. Its results
    go to `retention_results` and gate_log.jsonl (kind 'retention'), never to the checkpointer or the
    registrar."""

    def __init__(self, run_dir, *, actor, training_steps, iteration, checkpointer=None, recorder=None,
                 s1_evaluate=evaluate_s1_limb, standing_evaluate=evaluate_retention):
        common = dict(actor=actor, training_steps=training_steps, iteration=iteration,
                      checkpointer=checkpointer, recorder=recorder)
        self.standing = StandingGate(run_dir, evaluate=standing_evaluate, **common)
        self.s1 = S1Gate(run_dir, evaluate=s1_evaluate, **common)
        self.results: list = []
        self.retention_results: list = []

    def _gate_for(self, stage_id: str):
        return self.standing if stage_id == STANDING else self.s1

    def __call__(self, stage_id: str) -> dict:
        result = self._gate_for(stage_id)(stage_id)
        self.results.append(result)
        return result

    def retain(self, stage_ids) -> list:
        out = [self._gate_for(sid).retain(sid) for sid in stage_ids]
        self.retention_results.extend(out)
        return out


def read_gate_log(run_dir) -> list:
    path = Path(run_dir) / GATE_LOG
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class GateRegistrar:
    """Recorder for a --register run: each gate checkpoint becomes a registered brain, chained to the
    previous gate checkpoint of the SAME fresh run, and every gate result (pass or fail) is written to
    M-G against that brain. A refusal is kept in the result; it never raises."""

    def __init__(self, experiments_root, *, brain_prefix: str, run_name: str):
        self.exp = Path(experiments_root)
        self.prefix = brain_prefix
        self.run = run_name
        self.parent = None           # brain_uid of the last registered gate checkpoint

    def __call__(self, result: dict) -> dict:
        from ..brains.hook import register_saved_rl_run
        ckpt = result.get("checkpoint")
        if not ckpt:
            result["registration"] = {"status": "refused", "rule": "R_GATE_NO_CHECKPOINT"}
            return result
        brain_id = f"{self.prefix}_{result['stage_id']}_{result['training_steps']:09d}"
        reg = register_saved_rl_run(self.exp, ckpt["path"], brain_id=brain_id, training_run_id=self.run,
                                    training_steps=result["training_steps"], parent_brain_uid=self.parent)
        result["registration"] = {k: reg.get(k) for k in ("status", "brain_uid", "rule", "message")
                                  if reg.get(k) is not None}
        if reg.get("status") == "registered":
            uid = reg["brain_uid"]
            self.parent = uid
            result["brain_uid"] = uid
            mg = record_gate_result(self.exp / "brains", uid, result)
            result["mg"] = {k: mg.get(k) for k in ("status", "evaluation_uid", "rule") if mg.get(k) is not None}
        return result


def record_gate_result(brains_root, brain_uid: str, result: dict, *, now=None) -> dict:
    """Write the gate result to M-G for a registered brain: pass or fail, same protocol fields."""
    from ..brains.evaluations import record_evaluation
    kwargs = {"now": now} if now is not None else {}
    return record_evaluation(brains_root, brain_uid, protocol=result["protocol"], seeds=result["seeds"],
                             metrics=result["metrics"],
                             verdict={"gate": result["gate"], "stage_id": result["stage_id"],
                                      "passed": result["passed"]}, **kwargs)
