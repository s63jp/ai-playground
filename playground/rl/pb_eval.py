"""Phase B gate evaluator ``pb_eval/1`` and evaluator registry (M-B7.4).

Registry: gate id -> sealed protocol + sealed bands (``pb_sealed/``), each verified against ``SEAL_MANIFEST.json``
before use. A gate without sealed files is not evaluable (``blocked``).

Pure parts (unit-tested): ``episode_metrics`` (exactly the computation the bands were derived with, M-B6.6 /
``BAND_PROPOSAL.json``), ``check_episode`` and ``gate_verdict`` (rule R: every episode must pass).
Env-dependent part: ``evaluate_dev`` runs the sealed DEV conditions (reference controller for M6's rest posture,
then the policy, deterministic) and returns a ``capability_gate_result/2`` record. It never trains, never writes a
checkpoint and never reads the confirmation store.

SND (regression battery for the first PB1 gate): the standing protocol of ``rl/retention.py``. Only "no falls"
gates; its drift and reward criteria use constants that are NOT ratified (D7 / DEF-13) and are reported only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import capability_metrics as cm
from .pb_evidence import GATE_RESULT_FORMAT, canonical_json, sha256_bytes

EVALUATOR, EVALUATOR_VERSION = "pb_eval", "1"
SEALED = Path(__file__).resolve().parents[2] / "pb_sealed"
REGISTRY = {
    "G-PB1-LA": {"stage_id": "pb1_left_arm", "group": "left_arm", "commanded": (1, 2)},
    "G-PB1-RA": {"stage_id": "pb1_right_arm", "group": "right_arm", "commanded": (3, 4)},
}
EXCLUDED_FROM_M6 = (10, 13, 14)        # ankles pinned (D5), waist measured in M7 (D6)
WAIST = 14


class EvaluatorError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------ sealed inputs

def load_sealed(gate_id: str, root: Path = SEALED) -> dict:
    """Protocol, bands and DEV descriptors for a gate, each SHA-checked against SEAL_MANIFEST.json."""
    if gate_id not in REGISTRY:
        raise EvaluatorError(f"{gate_id}: no evaluator registered (gate blocked)")
    manifest = json.loads((root / "SEAL_MANIFEST.json").read_text(encoding="utf-8"))
    out = {}
    for key, rel in (("protocol", f"protocols/{gate_id}.protocol.json"), ("bands", f"bands/{gate_id}.bands.json")):
        raw = (root / rel).read_bytes()
        if manifest["files"].get(rel) != hashlib.sha256(raw).hexdigest():
            raise EvaluatorError(f"{rel} does not match the seal manifest")
        out[key], out[key + "_sha256"] = json.loads(raw), hashlib.sha256(raw).hexdigest()
    dev_rel = f"dev/{out['protocol']['dev_set_id']}.descriptors.json"
    raw = (root / dev_rel).read_bytes()
    if manifest["files"].get(dev_rel) != hashlib.sha256(raw).hexdigest() or \
            hashlib.sha256(raw).hexdigest() != out["protocol"]["dev_set_sha256"]:
        raise EvaluatorError(f"{dev_rel} does not match the seal manifest / protocol")
    out["dev"] = [d for d in json.loads(raw) if d["command_plan"]["gate"] == gate_id]
    out["dev_set_sha256"] = out["protocol"]["dev_set_sha256"]
    out["protocol_seal"] = sha256_bytes(canonical_json(out["protocol"]))
    return out


# ------------------------------------------------------------------------------------------- pure metrics

def episode_metrics(tr: dict, commanded, q_rest, protocol: dict) -> dict:
    """Metrics of one episode trace (rows sampled after each decision window). ``tr`` keys: q, qstar, a
    (K x 15), chest_up_z, head_up_z, root_xy, com_xy, torso_angvel, sat_steps {joint: n} or array, substeps,
    fell (bool). Mirrors M-B6.6 band derivation exactly."""
    w, par = protocol["windows"], protocol["parameters"]
    seg, trw, dt = w["segment"], w["transition"], protocol["env"]["dt"]
    q, qs, a = np.asarray(tr["q"]), np.asarray(tr["qstar"]), np.asarray(tr["a"])
    js = list(commanded)
    m1 = m2 = m3 = osc = 0.0
    settled_all = True
    for s0 in range(0, len(q), seg):
        for j in js:
            e = q[s0:s0 + seg, j] - qs[s0:s0 + seg, j]
            if len(e) >= trw + w["m1_steady_last"]:
                m1 = max(m1, float(np.abs(e[trw:])[-w["m1_steady_last"]:].max()))
                st = cm.settling_time(e, par["m4_band_rad"], par["m4_hold_windows"], dt)
                settled_all = settled_all and st.settled
                osc = max(osc, cm.oscillation_rate(e[trw:], par["m5e_hysteresis_rad"], dt))
            if s0 >= seg and len(e) == seg:
                t = cm.transition_tracking(q[s0:s0 + seg, j], qs[s0:s0 + seg, j], dt, w["m2_max_lag"])
                m2 = max(m2, t.lag_compensated_rms)
                o = cm.overshoot(q[s0:s0 + seg, j], qs[s0 - 1, j], qs[s0 + seg - 1, j], par["m3_delta_min_rad"])
                if not o.excluded:
                    m3 = max(m3, o.value)
    sm = cm.smoothness(q[:, js], a[:, js], dt)
    sat = tr["sat_steps"]
    sat = np.asarray([sat[i] for i in js] if not isinstance(sat, dict) else list(sat.values()), dtype=float)
    others = [i for i in range(q.shape[1]) if i not in js and i not in EXCLUDED_FROM_M6]
    return {
        "M1_steady_abs_err_max_rad": m1, "M2_lag_compensated_rms_rad": m2, "M3_overshoot_fraction": m3,
        "M4_all_settled": bool(settled_all), "M5e_oscillation_per_s": osc,
        "M5a_jerk_rms": float(np.nanmax(sm.jerk_rms)), "M5b_acc_rms": float(np.nanmax(sm.acceleration_rms)),
        "M5c_action_rate_rms": float(np.nanmax(sm.action_rate_rms)),
        "M5d_action_d2_rms": float(np.nanmax(sm.action_second_difference_rms)),
        "M5f_action_at_limit_fraction": cm.action_saturation(a[:, js], par["m5f_epsilon"]),
        "M5g_torque_saturation_fraction": float(sat.max() / max(1, int(tr["substeps"]))) if sat.size else 0.0,
        "M6_uncommanded_max_abs_dev_rad": float(np.max(np.abs(q[:, others] - np.asarray(q_rest)[others]))),
        "M7_root_xy_displacement_m": float(np.linalg.norm(np.asarray(tr["root_xy"])[-1] - np.asarray(tr["root_xy"])[0])),
        "M7_com_excursion_m": float(np.max(np.linalg.norm(np.asarray(tr["com_xy"]) - np.asarray(tr["com_xy"])[0],
                                                          axis=1))),
        "M7_waist_yaw_abs_max_rad": float(np.max(np.abs(q[:, WAIST]))),
        "M7_torso_angvel_rms": float(np.sqrt(np.mean(np.sum(np.asarray(tr["torso_angvel"]) ** 2, axis=1)))),
        "M8_chest_up_z_min": float(np.min(tr["chest_up_z"])), "M8_head_up_z_min": float(np.min(tr["head_up_z"])),
        "M9_falls_or_terminations": int(bool(tr["fell"])),
    }


def check_episode(m: dict, bands: dict) -> dict:
    """Per-episode verdict against the sealed bands: every band, plus the M4 rule."""
    fails = [k for k, b in bands["lower_is_better"].items() if not m[k] <= b]
    fails += [k for k, b in bands["higher_is_better"].items() if not m[k] >= b]
    if not m["M4_all_settled"]:
        fails.append("M4_all_settled")
    return {"passed": not fails, "failed": fails}


def gate_verdict(per_episode: list, snd: dict) -> dict:
    """Rule R (worst case) plus the regression battery: passes only if every episode passes and SND passes."""
    ok = bool(per_episode) and all(e["passed"] for e in per_episode) and bool(snd.get("passed"))
    worst = {}
    for e in per_episode:
        for k, v in e["metrics"].items():
            if isinstance(v, bool):
                worst[k] = worst.get(k, True) and v
            elif k in ("M8_chest_up_z_min", "M8_head_up_z_min"):
                worst[k] = min(worst.get(k, v), v)
            else:
                worst[k] = max(worst.get(k, v), v)
    return {"passed": ok, "worst_case": worst, "n_failed": sum(not e["passed"] for e in per_episode)}


# --------------------------------------------------------------------------------- env-dependent (SIM/TRAIN)

def _norm(env, joint, target):
    lo, hi = env.joint_range[joint]
    return float((target - lo) / (hi - lo) * 2.0 - 1.0)


def _head_body(env):
    names = [env.world.m.body(i).name for i in range(env.world.m.nbody)]
    for c in ("head", "Head"):
        if c in names:
            return c
    hits = [n for n in names if "head" in n.lower()]
    if not hits:
        raise EvaluatorError("no head body")
    return hits[0]


def _up_z(env, body):
    return float(np.asarray(env.world.d.xmat[int(env.world.m.body(body).id)]).reshape(3, 3)[2, 2])


def _run(env, controller, actor, head):
    m, d = env.world.m, env.world.d
    torso = int(m.body("torso").id)
    rows, fell = [], False
    obs = env._get_obs()
    for _k in range(400):
        qstar = env._schedule_value_at(env._cmd_window + 1)
        if controller == "reference":
            a = np.array([_norm(env, j, float(qstar[i])) for i, j in enumerate(env.joint_names)], dtype=np.float32)
        else:
            a = np.asarray(actor.deterministic_action(obs), dtype=np.float32)
        obs, _r, term, _t, info = env.step(a)
        rows.append((np.array([float(d.qpos[int(m.jnt_qposadr[int(m.joint(j).id)])]) for j in env.joint_names]),
                     qstar, a, _up_z(env, "spine_L2"), _up_z(env, head), np.asarray(env.world.agent_pos())[:2],
                     np.asarray(env._com_xy()), np.asarray(d.cvel[torso][:3])))
        fell = fell or bool(info.get("fallen"))
        if term:
            fell = True
            break
    sat = env.world._safety_stats.get("torque_saturation", {})
    cols = list(zip(*rows, strict=True))
    return {"q": np.array(cols[0]), "qstar": np.array(cols[1]), "a": np.array(cols[2]),
            "chest_up_z": np.array(cols[3]), "head_up_z": np.array(cols[4]), "root_xy": np.array(cols[5]),
            "com_xy": np.array(cols[6]), "torso_angvel": np.array(cols[7]), "fell": fell,
            "sat_steps": {j: int((sat.get(j) or {}).get("steps", 0)) for j in env.joint_names},
            "substeps": len(rows) * int(env.action_repeat)}


def evaluate_dev(gate_id: str, actor, *, env=None, phase: dict, brain_uid: str, ladder_id: str,
                 curriculum_fingerprint: str, actor_sha256: str, checkpoint_content_sha256: str,
                 created_at: str, snd: dict) -> dict:
    """Run the sealed DEV set for ``gate_id`` and return a capability_gate_result/2 record (status dev_passed or
    dev_failed). ``snd`` is the regression-battery result ({"passed": bool, ...})."""
    from .env import LocoEnv
    sealed = load_sealed(gate_id)
    proto, bands = sealed["protocol"], sealed["bands"]
    env = env or LocoEnv()
    head = _head_body(env)
    commanded = REGISTRY[gate_id]["commanded"]
    per = []
    for desc in sealed["dev"]:
        trs = {}
        for ctrl in ("reference", "policy"):
            env.set_phase(dict(phase))
            env.set_condition(desc)
            env.reset(seed=desc["command_plan"]["plan_seed"])
            trs[ctrl] = _run(env, ctrl, actor, head)
        q_rest = trs["reference"]["q"].mean(axis=0)
        m = episode_metrics(trs["policy"], commanded, q_rest, proto)
        per.append({"index": desc["index"], "metrics": m, **check_episode(m, bands)})
    env.set_condition(None)
    verdict = gate_verdict(per, snd)
    return {"format": GATE_RESULT_FORMAT, "gate_id": gate_id, "status": "dev_passed" if verdict["passed"]
            else "dev_failed", "kind": "stage", "brain_uid": brain_uid, "ladder_id": ladder_id,
            "curriculum_fingerprint": curriculum_fingerprint, "stage_id": REGISTRY[gate_id]["stage_id"],
            "protocol": proto, "protocol_sha256": sealed["protocol_seal"], "dev_set_id": proto["dev_set_id"],
            "dev_set_sha256": sealed["dev_set_sha256"], "bands_sha256": sealed["bands_sha256"],
            "actor_sha256": actor_sha256, "checkpoint_content_sha256": checkpoint_content_sha256,
            "evaluator": EVALUATOR, "evaluator_version": EVALUATOR_VERSION,
            "action_repeat": int(env.action_repeat), "timestep": float(env.world.m.opt.timestep),
            "dt": float(env.action_repeat) * float(env.world.m.opt.timestep),
            "per_episode": [{"index": e["index"], "passed": e["passed"], "failed": e["failed"],
                             "metrics": e["metrics"]} for e in per],
            "worst_case": verdict["worst_case"], "regression": snd, "created_at": created_at}


def snd_check(actor, env=None) -> dict:
    """Standing non-degradation (regression battery for the first PB1 gate). Only 'no falls' gates."""
    from .retention import evaluate_retention
    res = evaluate_retention(actor, env=env)
    return {"battery": "SND", "passed": bool(res["criteria"]["no_falls"]),
            "gating_criterion": "no_falls",
            "reported_unratified_criteria": {k: v for k, v in res["criteria"].items() if k != "no_falls"},
            "protocol_sha256": res.get("protocol_sha256")}


# ------------------------------------------------------------------------------- trainer gate / confirmation

class PBGate:
    """Gate callable for PPOTrainer(stop_at_dev_passed=True): gate(stage_id) -> {"passed", "protocol_sha256",
    "metrics", ...}. Each call freezes a checkpoint (via ``checkpointer``), runs SND and the sealed DEV evaluation
    on a separate env, and appends the capability_gate_result/2 record to ``<out>/gate_log.jsonl``."""
    retain = None                                     # PB runs stop at dev_passed: no mastered set to re-check

    def __init__(self, out_dir, *, actor, stage_gates: dict, stage_phases: dict, checkpointer, brain_uid: str,
                 ladder_id: str, curriculum_fingerprint: str, env_factory=None, clock=None):
        self.out = Path(out_dir)
        self.actor, self.stage_gates, self.stage_phases = actor, dict(stage_gates), dict(stage_phases)
        self.checkpointer, self.brain_uid = checkpointer, brain_uid
        self.ladder_id, self.fp = ladder_id, curriculum_fingerprint
        self.env_factory, self.clock = env_factory, clock

    def __call__(self, stage_id: str) -> dict:
        from datetime import UTC, datetime

        from .gated_training import actor_state_sha256
        gate_id = self.stage_gates.get(stage_id)
        if gate_id is None or gate_id not in REGISTRY:
            raise EvaluatorError(f"stage {stage_id!r} has no registered Phase B gate (blocked)")
        ck = self.checkpointer(stage_id)
        env = self.env_factory() if self.env_factory else None
        snd = snd_check(self.actor, env=env)
        now = (self.clock or (lambda: datetime.now(UTC).isoformat()))()
        rec = evaluate_dev(gate_id, self.actor, env=env, phase=self.stage_phases[stage_id], brain_uid=self.brain_uid,
                           ladder_id=self.ladder_id, curriculum_fingerprint=self.fp,
                           actor_sha256=actor_state_sha256(self.actor),
                           checkpoint_content_sha256=ck["content_sha256"], created_at=now, snd=snd)
        rec["checkpoint_path"] = ck["path"]
        with open(self.out / "gate_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        return {"passed": rec["status"] == "dev_passed", "stage_id": stage_id, "gate_id": gate_id,
                "status": rec["status"], "protocol_sha256": rec["protocol_sha256"],
                "checkpoint_content_sha256": rec["checkpoint_content_sha256"], "metrics": rec["worst_case"],
                # the keys the training CLI's result summary reads for every gate event (S1 and PB alike)
                "training_steps": ck.get("training_steps"), "checkpoint": {"path": ck["path"]}}


def confirm_condition_fn(gate_id: str, actor, *, phase: dict, env=None):
    """Per-condition evaluation for rl.confirmation.run_confirmation: the gate's sealed protocol and bands."""
    from .env import LocoEnv
    sealed = load_sealed(gate_id)
    env = env or LocoEnv()
    head = _head_body(env)

    def _evaluate(desc: dict) -> dict:
        trs = {}
        for ctrl in ("reference", "policy"):
            env.set_phase(dict(phase))
            env.set_condition(desc)
            env.reset(seed=desc["command_plan"]["plan_seed"])
            trs[ctrl] = _run(env, ctrl, actor, head)
        env.set_condition(None)
        m = episode_metrics(trs["policy"], REGISTRY[gate_id]["commanded"], trs["reference"]["q"].mean(axis=0),
                            sealed["protocol"])
        return {**check_episode(m, sealed["bands"]), "metrics": m}
    return _evaluate
