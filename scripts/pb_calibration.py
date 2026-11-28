"""Phase B M-B6 calibration (SIM class: simulation only; no training, no checkpoints, no DEV/CONFIRM).

Usage:
    python scripts/pb_calibration.py --out C:\\Users\\jamie\\pb_calibration\\mb6_20261127 --parts all
    parts: speed, bitid, p1, p2, p6, p5, p4   ("all" = bitid,p1,p2,p6,p5,p4; P-3/P-7..P-10 are derived)

The output folder must not exist (exclusive). The run guard (scripts/pb_run_guard.py) is installed before any project
import: writes outside the output folder, sqlite, backward, optimiser steps and checkpoint saves are refused.

Controllers:
  * reference: every policy joint's action maps to its commanded target (scheduled command for commanded joints,
    0 rad otherwise) through the env's own mapping a = (q* - lo) / (hi - lo) * 2 - 1;
  * zero: a = 0 (NOTE: maps to the middle of each joint's range, not 0 rad, for asymmetric ranges);
  * untrained: TanhGaussianActor(256x256, seed 20261118), deterministic action, in memory only.
No threshold is chosen here: probes record statistics; bands are derived and sealed later (M-B7.2).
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

P2_SEED = 20261117
P2_SETTLE, P2_HOLD, P2_MEAS = 15, 50, 30
P2_WAIST_GAINS = (50.0, 5.0)
S1_TRANS, S1_HOLD = 30, 120
POLICY_HIDDEN, POLICY_SEED = (256, 256), 20_261_118
CAL_SET_ID = "cal-pb1-v1"
N_CAL = 12
GATES = {"G-PB1-LA": "m7_s1_left_arm", "G-PB1-RA": "m7_s1_right_arm",
         "G-PB1-LL": "m7_s1_left_leg", "G-PB1-RL": "m7_s1_right_leg"}
P2_JOINTS = ("spine_L2", "left_shoulder", "left_elbow", "right_shoulder", "right_elbow", "head_pitch", "head_yaw",
             "head_roll", "left_hip", "left_knee", "right_hip", "right_knee")   # S1-commanded (ankles pinned, waist)
P2_TARGETS = (0.35, -0.35, 0.7, -0.7)
P2_ASSISTS = (0.0, 0.3, 0.6)
P4_ASSISTS = (0.6, 0.0)
P5_SCALES = (0.0, 0.02, 0.05, 0.1)
P6_TARGETS = (0.1, -0.1, 0.2, -0.2, 0.35, -0.35)
ASSISTED = ("spine_L2", "left_hip", "right_hip", "left_knee", "right_knee")


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ===================================================================================== environment helpers

def make_env():
    from playground.rl.env import LocoEnv
    return LocoEnv()


def norm_of(env, joint, target):
    lo, hi = env.joint_range[joint]
    return float((target - lo) / (hi - lo) * 2.0 - 1.0)


def ref_action(env, qstar):
    return np.array([norm_of(env, j, float(qstar[i])) for i, j in enumerate(env.joint_names)], dtype=np.float32)


def standing_phase(assist):
    return {"gravity_scale": 1.0, "upright_assist": float(assist), "max_steps": 400,
            "target_velocity": [0.0, 0.0, 0.0]}


def stage_phase(stage_id, assist, shuffle, targets=None, assist_exempt=None):
    import copy

    from playground.rl.curriculum import M7_S1_STAGES
    st = next(s for s in M7_S1_STAGES if s.id == stage_id)
    ph = copy.deepcopy(dict(st.phase))
    ph["upright_assist"] = float(assist)
    ph["command_schedule"] = {**ph["command_schedule"], "shuffle": bool(shuffle)}
    if targets is not None:                       # M-B6.4 (D4 a): per-joint target override
        ph["command_schedule"]["targets_rad"] = {**ph["command_schedule"]["targets_rad"],
                                                 **{j: tuple(v) for j, v in targets.items()}}
    if assist_exempt:
        ph["assist_exempt"] = list(assist_exempt)
    return ph


def body_up_z(env, body):
    m = env.world.m
    return float(np.asarray(env.world.d.xmat[int(m.body(body).id)]).reshape(3, 3)[2, 2])


def jq(env, name):
    m = env.world.m
    return float(env.world.d.qpos[int(m.jnt_qposadr[int(m.joint(name).id)])])


def snapshot(env, head_body):
    w = env.world
    m, d = w.m, w.d
    q = np.array([jq(env, j) for j in env.joint_names])
    torso = int(m.body("torso").id)
    return {"q": q, "chest_up_z": body_up_z(env, "spine_L2"), "head_up_z": body_up_z(env, head_body),
            "head_pitch_rel": jq(env, "head_pitch"), "root_xy": np.asarray(w.agent_pos(), dtype=float)[:2],
            # M-B6.5 fix: d.subtree_com is not refreshed on this stepping path (it stayed constant in M-B6.1/6.4
            # traces); the env's own full-body COM (mass-weighted xipos) is used instead.
            "com_xy": np.asarray(env._com_xy(), dtype=float),
            "torso_angvel": np.asarray(d.cvel[torso][:3], dtype=float)}


def find_head_body(env):
    names = [env.world.m.body(i).name for i in range(env.world.m.nbody)]
    for cand in ("head", "Head", "neck", "skull"):
        if cand in names:
            return cand
    hits = [n for n in names if "head" in n.lower()]
    if not hits:
        raise RuntimeError(f"no head body among {names}")
    return hits[0]


def run_episode(env, controller, steps, head_body, qstar_fn=None, actor=None):
    """controller in {reference, zero, untrained}. qstar_fn(env, k) gives the commanded 15-vector for window k
    (1-based, the window about to run). Returns trace arrays (one row per decision window, sampled after it)."""
    rows, acts, qstars, contacts = [], [], [], []
    fallen = terminated = False
    faulted = 0
    obs = env._get_obs()
    for k in range(1, steps + 1):
        qs = qstar_fn(env, k) if qstar_fn else np.zeros(env.action_dim)
        if controller == "reference":
            a = ref_action(env, qs)
        elif controller == "zero":
            a = np.zeros(env.action_dim, dtype=np.float32)
        elif controller == "untrained_stochastic":
            a = np.asarray(actor.sample(obs)[0], dtype=np.float32)
        else:
            a = np.asarray(actor.deterministic_action(obs), dtype=np.float32)
        obs, _r, term, _trunc, info = env.step(a)
        rows.append(snapshot(env, head_body)); acts.append(a); qstars.append(np.asarray(qs, dtype=float))
        contacts.append(info.get("contacts", (0.0, 0.0)))
        faulted += int(bool(info.get("faulted")))
        fallen = fallen or bool(info.get("fallen"))
        if term:
            terminated = True
            break
    sat = env.world._safety_stats.get("torque_saturation", {})
    tr = {k2: np.array([r[k2] for r in rows]) for k2 in rows[0]} if rows else {}
    tr.update({"a": np.array(acts), "qstar": np.array(qstars), "contacts": np.array(contacts, dtype=float),
               "fallen": fallen, "terminated": terminated, "faulted_windows": faulted,
               "sat_steps": {j: int((sat.get(j) or {}).get("steps", 0)) for j in env.joint_names},
               "substeps": len(rows) * int(env.action_repeat)})
    return tr


def schedule_qstar(env, k):
    return env._schedule_value_at(env._cmd_window + 1) if env._cmd_plan is not None else np.zeros(env.action_dim)


def ramp_hold_qstar(joint_idx, target, settle, trans):
    def f(env, k):
        q = np.zeros(env.action_dim)
        if k > settle:
            t = k - settle
            q[joint_idx] = target * min(1.0, t / trans) if trans else target
        return q
    return f


# ===================================================================================== probes

def p_speed(out, log):
    env = make_env(); env.set_phase(standing_phase(0.6)); env.reset(seed=1)
    t0 = time.perf_counter()
    for _ in range(200):
        env.step(np.zeros(env.action_dim, dtype=np.float32))
    dt = time.perf_counter() - t0
    log["speed"] = {"steps": 200, "seconds": dt, "steps_per_s": 200 / dt}
    print("speed", log["speed"])


def p_bitid(out, log):
    """M-B5 deferred check: the pre-M-B5 env (e814428) vs the current env, no new keys, bit for bit; then the
    perturbation's physical effect."""
    import importlib.util
    src = subprocess.run(["git", "-C", str(ROOT), "show", "e814428:playground/rl/env.py"], capture_output=True,
                         check=True).stdout
    old_path = out / "_pre_mb5_env.py"
    old_path.write_bytes(src)
    spec = importlib.util.spec_from_file_location("playground.rl._env_pre_mb5", old_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    from playground.rl.curriculum import M7_S1_STAGES
    from playground.rl.env import LocoEnv
    rng = np.random.default_rng(7)
    seq = rng.uniform(-1, 1, size=(120, 15)).astype(np.float32)
    results = []
    for label, phase in (("standing", dict(M7_S1_STAGES[0].phase)), ("m7_s1_left_arm", dict(M7_S1_STAGES[1].phase))):
        for seed in (1, 97_010_000, 424242):
            for ctrl in ("zero", "random"):
                envs = [mod.LocoEnv(), LocoEnv()]
                traces = []
                for e in envs:
                    e.set_phase(phase)
                    o0 = e.reset(seed=seed)
                    t = [o0.copy()]
                    for k in range(120):
                        a = np.zeros(15, dtype=np.float32) if ctrl == "zero" else seq[k]
                        o, r, term, _trunc, _ = e.step(a)
                        t.append(np.concatenate([o, [r], np.asarray(e.world.d.qpos, dtype=float)]))
                        if term:
                            break
                    traces.append(t)
                same = len(traces[0]) == len(traces[1]) and all(
                    np.array_equal(x, y) for x, y in zip(traces[0], traces[1], strict=True))
                results.append({"phase": label, "seed": seed, "controller": ctrl, "windows": len(traces[0]) - 1,
                                "bit_identical": bool(same)})
    # physical effect of the perturbation (initial conditions right after reset)
    from playground.rl import pb_evidence as ev
    e0, e1 = LocoEnv(), LocoEnv()
    for e in (e0, e1):
        e.set_phase(dict(M7_S1_STAGES[0].phase))
    inst = {"joint_offsets": {"left_elbow": 0.1, "right_knee": -0.05}, "joint_velocities": {"head_yaw": 0.3},
            "xy": [0.02, -0.01]}
    desc = {"format": ev.DESCRIPTOR_FORMAT, "family": "cal", "set_id": "bitid-effect", "index": 0,
            "seed": ev.H("cal", "bitid-effect", 0), "reset_perturbation": inst, "command_plan": {},
            "disturbance_schedule": [], "distribution_spec_sha256": "0" * 64, "generator_sha256": "0" * 64}
    e1.set_condition(desc)
    e0.reset(seed=5); e1.reset(seed=5)
    effect = {"left_elbow_delta": jq(e1, "left_elbow") - jq(e0, "left_elbow"),
              "right_knee_delta": jq(e1, "right_knee") - jq(e0, "right_knee"),
              "head_yaw_qvel": float(e1.world.d.qvel[e1._dof_of("head_yaw")]),
              "root_xy_delta": (np.asarray(e1.world.agent_pos())[:2] - np.asarray(e0.world.agent_pos())[:2]).tolist(),
              "untouched_max_abs_delta": float(max(abs(jq(e1, j) - jq(e0, j)) for j in e0.joint_names
                                                   if j not in ("left_elbow", "right_knee"))),
              "last_perturbation": e1.last_perturbation}
    log["bitid"] = {"cases": results, "all_identical": all(r["bit_identical"] for r in results), "effect": effect}
    (out / "_pre_mb5_env.py").unlink()
    print("bit-identity:", log["bitid"]["all_identical"], effect)


def p1(out, log):
    """P2 protocol reimplemented in this checkout (assist 0, as P2)."""
    env = make_env()
    head = find_head_body(env)
    def case(joint, target, seed):
        env.reset(seed=seed)
        zero = np.zeros(env.action_dim, dtype=np.float32)
        for _ in range(P2_SETTLE):
            env.step(zero)
        dof = env._dof_of(joint)
        if joint == "waist_yaw":
            env.world.set_joint_target("waist_yaw", float(target), kp=P2_WAIST_GAINS[0], kd=P2_WAIST_GAINS[1],
                                       source="m7_p2")
            act = zero
        else:
            act = zero.copy(); act[env.joint_names.index(joint)] = np.float32(norm_of(env, joint, target))
        errs, tq, fell, term = [], [], False, False
        chest = []
        for _ in range(P2_HOLD):
            _o, _r, term, _t, info = env.step(act)
            errs.append(jq(env, joint) - target)
            tq.append(abs(float(np.asarray(env.world.d.qfrc_applied)[dof])))
            chest.append(body_up_z(env, "spine_L2"))
            fell = fell or bool(info.get("fallen"))
            if term:
                break
        e = np.asarray(errs[-P2_MEAS:]); t = np.asarray(tq[-P2_MEAS:])
        return {"joint": joint, "target_rad": target, "seed": seed, "completed_hold": not term and not fell,
                "steady_abs_err_mean_rad": float(np.abs(e).mean()), "steady_abs_err_max_rad": float(np.abs(e).max()),
                "hold_err_std_rad": float(e.std()), "torque_max": float(t.max()), "chest_up_z_min": float(min(chest))}
    rows = {"cases": {}, "repeatability": {}}
    for j in env.joint_names:
        rows["cases"][j] = [case(j, t, P2_SEED) for t in (0.35, -0.35, 0.7, -0.7)]
    rows["cases"]["waist_yaw"] = [case("waist_yaw", t, P2_SEED) for t in (0.35, -0.35, 0.7, -0.7, 1.0, 2.0)]
    for j in list(env.joint_names) + ["waist_yaw"]:
        rows["repeatability"][j] = [case(j, t, s) for t in (0.35, -0.35) for s in (P2_SEED, P2_SEED + 1, P2_SEED + 2)]
    # comparison with the original P2 numbers (read-only)
    p2 = json.loads(Path(r"C:\Users\jamie\ai-playground-audit\m7_p2_pd_reference.json").read_text(encoding="utf-8"))
    diffs = []
    for part in ("cases", "repeatability"):
        for j, rs in rows[part].items():
            for r, o in zip(rs, p2[part].get(j, []), strict=False):
                diffs.append({"part": part, "joint": j, "target": r["target_rad"], "seed": r["seed"],
                              "d_abs_err_max": r["steady_abs_err_max_rad"] - o["steady_abs_err_max_rad"],
                              "d_abs_err_mean": r["steady_abs_err_mean_rad"] - o["steady_abs_err_mean_rad"],
                              "completed_same": r["completed_hold"] == o["completed_hold"]})
    rows["comparison_with_original_p2"] = {
        "n": len(diffs), "max_abs_d_err_max": max(abs(d["d_abs_err_max"]) for d in diffs),
        "max_abs_d_err_mean": max(abs(d["d_abs_err_mean"]) for d in diffs),
        "completed_mismatches": sum(not d["completed_same"] for d in diffs), "rows": diffs}
    rows["head_body"] = head
    (out / "P1_p2_reproduction.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    log["p1"] = {k: v for k, v in rows["comparison_with_original_p2"].items() if k != "rows"}
    print("P-1", log["p1"])


def _hold_summary(tr, idx, settle):
    q, qs = tr["q"][:, idx], tr["qstar"][:, idx]
    e = q - qs
    hold = e[settle + S1_TRANS:]
    last = hold[-30:]
    return {"windows": len(e), "hold_abs_err_mean": float(np.abs(hold).mean()) if hold.size else None,
            "last30_abs_err_mean": float(np.abs(last).mean()) if last.size else None,
            "last30_abs_err_max": float(np.abs(last).max()) if last.size else None,
            "last30_q_mean": float(q[settle + S1_TRANS:][-30:].mean()) if hold.size else None}


def p2(out, log):
    env = make_env()
    head = find_head_body(env)
    rows = []
    for w in P2_ASSISTS:
        for j in P2_JOINTS:
            for tgt in P2_TARGETS:
                env.set_phase(standing_phase(w)); env.reset(seed=P2_SEED)
                idx = env.joint_names.index(j)
                tr = run_episode(env, "reference", P2_SETTLE + S1_TRANS + S1_HOLD, head,
                                 ramp_hold_qstar(idx, tgt, P2_SETTLE, S1_TRANS))
                dof = env._dof_of(j)
                pd_target = (1 - w) * tgt if j in ASSISTED else tgt
                s = _hold_summary(tr, idx, P2_SETTLE)
                rows.append({"joint": j, "target_rad": tgt, "assist": w, "pd_target_rad": pd_target,
                             "assist_shortfall_rad": abs(tgt) - abs(pd_target), **s,
                             "achieved_fraction": (s["last30_q_mean"] / tgt) if s["last30_q_mean"] is not None else None,
                             "fallen": tr["fallen"], "terminated": tr["terminated"],
                             "sat_steps": tr["sat_steps"][j], "substeps": tr["substeps"],
                             "torque_abs_at_end": abs(float(np.asarray(env.world.d.qfrc_applied)[dof])),
                             "chest_up_z_min": float(tr["chest_up_z"].min())})
    (out / "P2_reference_hold_table.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    p3 = [{"joint": r["joint"], "target_rad": r["target_rad"], "assist": r["assist"],
           "pd_target_rad": r["pd_target_rad"], "assist_shortfall_rad": r["assist_shortfall_rad"],
           "achieved_fraction": r["achieved_fraction"], "last30_abs_err_mean": r["last30_abs_err_mean"],
           "completed": not (r["fallen"] or r["terminated"])} for r in rows]
    (out / "P3_reachability.json").write_text(json.dumps(p3, indent=1), encoding="utf-8")
    log["p2"] = {"rows": len(rows), "falls": sum(r["fallen"] for r in rows)}
    print("P-2/P-3", log["p2"])


def p6(out, log):
    env = make_env()
    head = find_head_body(env)
    rows = []
    for w in (0.0, 0.6):
        for j in ("left_ankle", "right_ankle"):
            for tgt in P6_TARGETS:
                env.set_phase(standing_phase(w)); env.reset(seed=P2_SEED)
                idx = env.joint_names.index(j)
                tr = run_episode(env, "reference", P2_SETTLE + S1_TRANS + S1_HOLD, head,
                                 ramp_hold_qstar(idx, tgt, P2_SETTLE, S1_TRANS))
                s = _hold_summary(tr, idx, P2_SETTLE)
                rows.append({"joint": j, "target_rad": tgt, "assist": w, **s,
                             "achieved_fraction": (s["last30_q_mean"] / tgt), "fallen": tr["fallen"],
                             "sat_steps": tr["sat_steps"][j], "substeps": tr["substeps"]})
    (out / "P6_ankle_authority.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    log["p6"] = {"rows": len(rows), "falls": sum(r["fallen"] for r in rows)}
    print("P-6", log["p6"])


def p5_spec(scale, joints):
    from playground.rl.conditions import validate_spec
    if scale == 0.0:
        return {}
    return validate_spec({"joint_offsets": {j: [-scale, scale] for j in joints}}, joints)


def p5(out, log):
    """Diversity and zero-action stability per candidate scale. Selection rule (fixed in the authorisation):
    the largest scale at which zero action never falls (both assists)."""
    from playground.rl import pb_evidence as ev
    from playground.rl.conditions import sample_reset_perturbation
    env = make_env()
    head = find_head_body(env)
    res = []
    for s in P5_SCALES:
        spec = p5_spec(s, env.joint_names)
        falls = {}
        for w in P4_ASSISTS:
            n = 0
            for i in range(N_CAL):
                env.set_phase(standing_phase(w))
                seed = ev.H("cal", f"p5-scale-{s}", i)
                if spec:
                    env.set_condition(_desc(ev, f"p5-scale-{s}", i, seed, sample_reset_perturbation(seed, spec), {}))
                else:
                    env.set_condition(None)
                env.reset(seed=seed % (2 ** 32))
                tr = run_episode(env, "zero", 400, head)
                n += int(tr["fallen"] or tr["terminated"])
            falls[str(w)] = n
        # diversity: reference neutral hold at assist 0.6, pairwise trajectory distance
        trajs = []
        for i in range(N_CAL):
            env.set_phase(standing_phase(0.6))
            seed = ev.H("cal", f"p5-scale-{s}", i)
            env.set_condition(_desc(ev, f"p5-scale-{s}", i, seed, sample_reset_perturbation(seed, spec), {})
                              if spec else None)
            env.reset(seed=seed % (2 ** 32))
            tr = run_episode(env, "reference", 100, head)
            trajs.append(tr["q"].ravel())
        d = [float(np.linalg.norm(trajs[a] - trajs[b])) for a in range(N_CAL) for b in range(a + 1, N_CAL)]
        res.append({"scale_rad": s, "zero_action_falls": falls, "pairwise_min_dist": min(d),
                    "pairwise_median_dist": float(np.median(d)), "n_distinct": int(sum(x > 0 for x in d) == len(d))})
        print("P-5 scale", res[-1])
    env.set_condition(None)
    ok = [r["scale_rad"] for r in res if all(v == 0 for v in r["zero_action_falls"].values())]
    chosen = max(ok) if ok else None
    (out / "P5_diversity.json").write_text(json.dumps({"candidates": res, "selection_rule":
        "largest scale at which zero action never falls (both assists)", "chosen_scale_rad": chosen}, indent=1),
        encoding="utf-8")
    log["p5"] = {"chosen_scale_rad": chosen, "candidates": res}


def _desc(ev, set_id, i, seed, inst, plan, spec_sha="0" * 64, gen_sha="0" * 64):
    return {"format": ev.DESCRIPTOR_FORMAT, "family": "cal", "set_id": set_id, "index": i, "seed": int(seed),
            "reset_perturbation": inst, "command_plan": plan, "disturbance_schedule": [],
            "distribution_spec_sha256": spec_sha, "generator_sha256": gen_sha}


def generate_cal(out, log, scale, env):
    """CAL set cal-pb1-v1: N_CAL descriptors per gate (the only generation permitted in M-B6)."""
    from playground.rl import pb_evidence as ev
    from playground.rl.conditions import sample_reset_perturbation
    spec = p5_spec(scale, env.joint_names)
    dist = {"reset_perturbation": {k: {j: list(r) for j, r in v.items()} if isinstance(v, dict) else list(v)
                                   for k, v in spec.items()},
            "scale_rad": scale, "command_plan": "S1 stage schedule of the gate's group, shuffle=True, plan seed = "
            "descriptor seed mod 2^32", "n_per_gate": N_CAL}
    spec_sha = ev.sha256_bytes(ev.canonical_json(dist))
    gen_sha = sha_file(__file__)
    descs = []
    for gi, (gate, stage) in enumerate(GATES.items()):
        for i in range(N_CAL):
            idx = gi * N_CAL + i
            seed = ev.H("cal", CAL_SET_ID, idx)
            inst = sample_reset_perturbation(seed, spec) if spec else {}
            descs.append(_desc(ev, CAL_SET_ID, idx, seed, inst, {"gate": gate, "stage": stage, "shuffle": True,
                               "plan_seed": seed % (2 ** 32)}, spec_sha, gen_sha))
    raw = ev.canonical_json(descs)
    (out / "CAL_cal-pb1-v1_descriptors.json").write_bytes(raw)
    (out / "CAL_cal-pb1-v1_distribution.json").write_bytes(ev.canonical_json(dist))
    commit = {"format": ev.COMMITMENT_FORMAT, "set_id": CAL_SET_ID, "family": "cal", "count": len(descs),
              "distribution_spec_sha256": spec_sha, "generator_sha256": gen_sha,
              "descriptor_file_sha256": ev.sha256_bytes(raw), "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "approval_ref": "M-B6_AUTHORISATION.md (owner: 'Start M-B6', 2026-11-27)",
              "fingerprints": [ev.fingerprint(d) for d in descs]}
    assert ev.validate_commitment(commit) == [], ev.validate_commitment(commit)
    (out / "CAL_cal-pb1-v1_commitment.json").write_text(json.dumps(commit, indent=1), encoding="utf-8")
    log["cal"] = {"set_id": CAL_SET_ID, "count": len(descs), "descriptor_file_sha256": commit["descriptor_file_sha256"],
                  "distribution_spec_sha256": spec_sha, "scale_rad": scale}
    return descs


def episode_metrics(tr, idxs, dt, env, q_rest=None, max_lag=10):
    from playground.rl import capability_metrics as cm
    q, qs, a = tr["q"], tr["qstar"], tr["a"]
    out = {"windows": len(q), "fallen": tr["fallen"], "terminated": tr["terminated"],
           "faulted_windows": tr["faulted_windows"]}
    per = {}
    for i in idxs:
        j = env.joint_names[i]
        e = q[:, i] - qs[:, i]
        seg = S1_TRANS + S1_HOLD
        holds, trans, osh = [], [], []
        for s0 in range(0, len(e), seg):
            tw = slice(s0, min(s0 + S1_TRANS, len(e)))
            hw = slice(s0 + S1_TRANS, min(s0 + seg, len(e)))
            if hw.stop - hw.start >= 30:
                he = np.abs(e[hw])
                holds.append({"last30_mean": float(he[-30:].mean()), "last30_max": float(he[-30:].max()),
                              "last30_p95": float(np.percentile(he[-30:], 95)), "full_mean": float(he.mean())})
            if tw.stop - tw.start >= 5:
                t = cm.transition_tracking(q[tw, i], qs[tw, i], dt, max_lag=max_lag)
                trans.append({"rms": t.rms, "lag_windows": t.lag_windows, "lag_comp_rms": t.lag_compensated_rms})
                old, new = qs[max(s0 - 1, 0), i], qs[min(s0 + seg - 1, len(e) - 1), i]
                o = cm.overshoot(q[s0:min(s0 + seg, len(e)), i], old, new, delta_min=1e-6)
                if not o.excluded:
                    osh.append(o.value)
        sm = cm.smoothness(q[:, [i]], a[:, [i]], dt)
        per[j] = {"holds": holds, "transitions": trans, "overshoot": osh,
                  "M5a_jerk_rms": float(sm.jerk_rms[0]), "M5b_acc_rms": float(sm.acceleration_rms[0]),
                  "M5c_action_rate_rms": float(sm.action_rate_rms[0]),
                  "M5d_action_d2_rms": float(sm.action_second_difference_rms[0]),
                  "M5f_action_at_limit_fraction": cm.action_saturation(a[:, [i]], 1e-9),
                  "M5g_torque_sat_fraction": tr["sat_steps"][j] / max(1, tr["substeps"])}
    out["commanded"] = per
    others = [i for i in range(len(env.joint_names)) if i not in idxs]
    if q_rest is not None:
        u = cm.uncommanded_movement(q[:, others], q_rest[others], dt)
        out["M6"] = {env.joint_names[i]: {"max_abs_dev": float(u.max_abs_dev[k]), "rms_dev": float(u.rms_dev[k]),
                                          "rms_vel": float(u.rms_velocity[k])} for k, i in enumerate(others)}
    c = cm.compensation(tr["root_xy"], np.zeros(len(q)), tr["torso_angvel"], tr["com_xy"], tr["com_xy"][0],
                        np.arccos(np.clip(tr["chest_up_z"], -1, 1)))
    out["M7"] = {"root_xy_displacement": c.root_xy_displacement, "torso_angvel_rms": c.torso_angvel_rms,
                 "com_excursion": c.com_excursion, "chest_tilt_change": c.chest_tilt_change,
                 "waist_yaw_abs_max": float(np.abs(q[:, env.joint_names.index("waist_yaw")]).max()),
                 "waist_yaw_rms": float(np.sqrt(np.mean(q[:, env.joint_names.index("waist_yaw")] ** 2)))}
    p = cm.posture(tr["chest_up_z"], tr["head_up_z"], tr["head_pitch_rel"])
    out["M8"] = {"chest_up_z_min": p.chest_up_z_min, "head_up_z_min": p.head_up_z_min,
                 "head_pitch_rel_max_abs": p.head_pitch_rel_chest_max_abs}
    # steady-hold noise inputs (P-10): M5a-d over hold windows only, every policy joint
    hold_mask = np.zeros(len(q), dtype=bool)
    for s0 in range(0, len(q), S1_TRANS + S1_HOLD):
        hold_mask[s0 + S1_TRANS + 10: s0 + S1_TRANS + S1_HOLD] = True
    if hold_mask.any():
        sm = cm.smoothness(q, a, dt, valid=hold_mask)
        out["steady_M5"] = {"jerk_rms": sm.jerk_rms.tolist(), "acc_rms": sm.acceleration_rms.tolist(),
                            "action_rate_rms": sm.action_rate_rms.tolist(),
                            "action_d2_rms": sm.action_second_difference_rms.tolist()}
    return out


def p4(out, log):
    from playground.rl.ppo import TanhGaussianActor
    from playground.rl.rewards import LIMB_GROUPS
    p5res = json.loads((out / "P5_diversity.json").read_text(encoding="utf-8"))
    scale = p5res["chosen_scale_rad"]
    if scale is None:
        raise RuntimeError("P-5 selected no scale: CAL generation blocked")
    env = make_env()
    head = find_head_body(env)
    dt = float(env.action_repeat) * float(env.world.m.opt.timestep)
    descs = generate_cal(out, log, scale, env)
    actor = TanhGaussianActor(len(env._get_obs()), env.action_dim, hidden=POLICY_HIDDEN, seed=POLICY_SEED)
    tdir = out / "traces"; tdir.mkdir()
    records = []
    for d in descs:
        gate, stage = d["command_plan"]["gate"], d["command_plan"]["stage"]
        group = stage.replace("m7_s1_", "")
        idxs = [i for i in LIMB_GROUPS[group] if env.joint_names[i] not in ("left_ankle", "right_ankle")]
        for w in P4_ASSISTS:
            q_rest = None
            for ctrl in ("reference", "zero", "untrained"):
                env.set_phase(stage_phase(stage, w, True))
                env.set_condition(d if d["reset_perturbation"] else None)
                env.reset(seed=d["command_plan"]["plan_seed"])
                tr = run_episode(env, ctrl, 400, head, schedule_qstar, actor)
                if ctrl == "reference":
                    q_rest = tr["q"].mean(axis=0)
                m = episode_metrics(tr, idxs, dt, env, q_rest)
                records.append({"gate": gate, "index": d["index"], "assist": w, "controller": ctrl, **m})
                np.savez_compressed(tdir / f"{gate}_{d['index']:03d}_w{w}_{ctrl}.npz",
                                    **{k: v for k, v in tr.items() if isinstance(v, np.ndarray)})
        print("P-4", gate, d["index"], "done")
    env.set_condition(None)
    (out / "P4_band_inputs.json").write_text(json.dumps({"dt": dt, "records": records}, indent=1), encoding="utf-8")
    log["p4"] = {"episodes": len(records), "dt": dt}


# ===================================================================================== M-B6.4 supplement

CAL2_SET_ID = "cal-pb1-v2"
SUPP_LAG = 29                                   # widened lag search (< the 30-window transition)
LEG_TARGETS = {"left_leg": {"left_hip": (-0.35, 0.35), "left_knee": (-0.7, -0.35, 0.35, 0.7)},
               "right_leg": {"right_hip": (-0.35, 0.35), "right_knee": (-0.7, -0.35, 0.35, 0.7)}}


def p_supp_bitid(out, log):
    """assist_exempt absent: current env vs de69976 env, bit for bit; then the exemption's physical effect."""
    import importlib.util
    src = subprocess.run(["git", "-C", str(ROOT), "show", "de69976:playground/rl/env.py"], capture_output=True,
                         check=True).stdout
    old_path = out / "_pre_mb63_env.py"
    old_path.write_bytes(src)
    spec = importlib.util.spec_from_file_location("playground.rl._env_pre_mb63", old_path)
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    from playground.rl.curriculum import M7_S1_STAGES
    from playground.rl.env import LocoEnv
    seq = np.random.default_rng(11).uniform(-1, 1, size=(120, 15)).astype(np.float32)
    cases = []
    for label, phase in (("standing", dict(M7_S1_STAGES[0].phase)), ("m7_s1_left_leg", dict(M7_S1_STAGES[5].phase))):
        for seed in (1, 424242):
            tr = []
            for e in (mod.LocoEnv(), LocoEnv()):
                e.set_phase(phase); t = [e.reset(seed=seed).copy()]
                for k in range(120):
                    o, r, term, _tr, _ = e.step(seq[k])
                    t.append(np.concatenate([o, [r], np.asarray(e.world.d.qpos, dtype=float)]))
                    if term:
                        break
                tr.append(t)
            cases.append({"phase": label, "seed": seed, "bit_identical": len(tr[0]) == len(tr[1]) and all(
                np.array_equal(x, y) for x, y in zip(tr[0], tr[1], strict=True))})
    old_path.unlink()
    env = make_env(); head = find_head_body(env)
    eff = {}
    for ex in (None, ["left_hip"]):
        ph = standing_phase(0.6)
        if ex:
            ph["assist_exempt"] = ex
        env.set_phase(ph); env.reset(seed=P2_SEED)
        idx = env.joint_names.index("left_hip")
        tr = run_episode(env, "reference", P2_SETTLE + S1_TRANS + S1_HOLD, head,
                         ramp_hold_qstar(idx, 0.35, P2_SETTLE, S1_TRANS))
        eff["exempt" if ex else "assisted"] = _hold_summary(tr, idx, P2_SETTLE)["last30_q_mean"] / 0.35
    log["supp_bitid"] = {"cases": cases, "all_identical": all(c["bit_identical"] for c in cases),
                         "left_hip_achieved_fraction_at_w0.6": eff}
    print("supp bit-identity", log["supp_bitid"])


def p_supp(out, log):
    """cal-pb1-v2 (fresh draw, same distribution as v1): arm triad re-check on separate data, leg reference under
    D4 option (a), widened lag search, stochastic-policy M5 floor."""
    import torch

    from playground.rl import pb_evidence as ev
    from playground.rl.conditions import sample_reset_perturbation
    from playground.rl.ppo import TanhGaussianActor
    from playground.rl.rewards import LIMB_GROUPS
    torch.manual_seed(POLICY_SEED)
    env = make_env(); head = find_head_body(env)
    dt = float(env.action_repeat) * float(env.world.m.opt.timestep)
    scale = 0.05
    spec = p5_spec(scale, env.joint_names)
    dist = {"reset_perturbation": {k: {j: list(r) for j, r in v.items()} for k, v in spec.items()},
            "scale_rad": scale, "command_plan": "S1 group schedule, shuffle=True; legs per D4 (a): hips +-0.35, "
            "knees +-0.35/+-0.7, commanded leg joints assist-exempt", "n_per_gate": N_CAL}
    spec_sha, gen_sha = ev.sha256_bytes(ev.canonical_json(dist)), sha_file(__file__)
    descs = []
    for gi, (gate, stage) in enumerate(GATES.items()):
        for i in range(N_CAL):
            idx = gi * N_CAL + i
            seed = ev.H("cal", CAL2_SET_ID, idx)
            descs.append(_desc(ev, CAL2_SET_ID, idx, seed, sample_reset_perturbation(seed, spec),
                               {"gate": gate, "stage": stage, "shuffle": True, "plan_seed": seed % (2 ** 32)},
                               spec_sha, gen_sha))
    raw = ev.canonical_json(descs)
    (out / "CAL_cal-pb1-v2_descriptors.json").write_bytes(raw)
    (out / "CAL_cal-pb1-v2_distribution.json").write_bytes(ev.canonical_json(dist))
    commit = {"format": ev.COMMITMENT_FORMAT, "set_id": CAL2_SET_ID, "family": "cal", "count": len(descs),
              "distribution_spec_sha256": spec_sha, "generator_sha256": gen_sha,
              "descriptor_file_sha256": ev.sha256_bytes(raw), "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "approval_ref": "M-B7.1_RECORD.md A6 (owner: 'Accept all', 2026-11-28)",
              "fingerprints": [ev.fingerprint(d) for d in descs]}
    assert ev.validate_commitment(commit) == []
    (out / "CAL_cal-pb1-v2_commitment.json").write_text(json.dumps(commit, indent=1), encoding="utf-8")
    v1 = json.loads(Path(r"C:\Users\jamie\pb_calibration\mb6_20261127\run_b_probes\CAL_cal-pb1-v1_commitment.json")
                    .read_text(encoding="utf-8"))
    overlap = len(set(commit["fingerprints"]) & set(v1["fingerprints"]))
    actor = TanhGaussianActor(len(env._get_obs()), env.action_dim, hidden=POLICY_HIDDEN, seed=POLICY_SEED)
    tdir = out / "traces"; tdir.mkdir()
    records = []
    for d in descs:
        gate, stage = d["command_plan"]["gate"], d["command_plan"]["stage"]
        group = stage.replace("m7_s1_", "")
        idxs = [i for i in LIMB_GROUPS[group] if env.joint_names[i] not in ("left_ankle", "right_ankle")]
        is_leg = group in LEG_TARGETS
        ctrls = ("reference", "zero", "untrained") + (() if is_leg else ("untrained_stochastic",))
        q_rest = None
        for ctrl in ctrls:
            env.set_phase(stage_phase(stage, 0.6, True, LEG_TARGETS.get(group),
                                      list(LEG_TARGETS[group]) if is_leg else None))
            env.set_condition(d)
            env.reset(seed=d["command_plan"]["plan_seed"])
            tr = run_episode(env, ctrl, 400, head, schedule_qstar, actor)
            if ctrl == "reference":
                q_rest = tr["q"].mean(axis=0)
            m = episode_metrics(tr, idxs, dt, env, q_rest, max_lag=SUPP_LAG)
            records.append({"gate": gate, "index": d["index"], "assist": 0.6, "controller": ctrl,
                            "assist_exempt": list(LEG_TARGETS[group]) if is_leg else [], **m})
            np.savez_compressed(tdir / f"{gate}_{d['index']:03d}_{ctrl}.npz",
                                **{k: v for k, v in tr.items() if isinstance(v, np.ndarray)})
        print("supp", gate, d["index"], "done")
    env.set_condition(None)
    (out / "SUPP_band_inputs.json").write_text(json.dumps({"dt": dt, "max_lag": SUPP_LAG, "records": records},
                                                          indent=1), encoding="utf-8")
    log["supp"] = {"episodes": len(records), "cal_v2_sha": commit["descriptor_file_sha256"],
                   "fingerprint_overlap_with_v1": overlap}


def p_armfix(out, log):
    """M-B6.6: re-measure the arm gates on cal-pb1-v1 and cal-pb1-v2 with the corrected COM (assist 0.6; reference,
    zero, untrained deterministic and stochastic). Descriptors are read from the committed CAL files, not regenerated."""
    import torch

    from playground.rl import pb_evidence as ev
    from playground.rl.ppo import TanhGaussianActor
    from playground.rl.rewards import LIMB_GROUPS
    torch.manual_seed(POLICY_SEED)
    env = make_env(); head = find_head_body(env)
    dt = float(env.action_repeat) * float(env.world.m.opt.timestep)
    base = Path(r"C:\Users\jamie\pb_calibration\mb6_20261127")
    sets = {"cal-pb1-v1": base / "run_b_probes", "cal-pb1-v2": base / "run_c_supplement"}
    actor = TanhGaussianActor(len(env._get_obs()), env.action_dim, hidden=POLICY_HIDDEN, seed=POLICY_SEED)
    tdir = out / "traces"; tdir.mkdir()
    records, verified = [], {}
    for set_id, folder in sets.items():
        raw = (folder / f"CAL_{set_id}_descriptors.json").read_bytes()
        commit = json.loads((folder / f"CAL_{set_id}_commitment.json").read_text(encoding="utf-8"))
        assert ev.sha256_bytes(raw) == commit["descriptor_file_sha256"], set_id
        verified[set_id] = commit["descriptor_file_sha256"]
        for d in json.loads(raw):
            gate, stage = d["command_plan"]["gate"], d["command_plan"]["stage"]
            if gate not in ("G-PB1-LA", "G-PB1-RA"):
                continue
            idxs = list(LIMB_GROUPS[stage.replace("m7_s1_", "")])
            q_rest = None
            for ctrl in ("reference", "zero", "untrained", "untrained_stochastic"):
                env.set_phase(stage_phase(stage, 0.6, True))
                env.set_condition(d)
                env.reset(seed=d["command_plan"]["plan_seed"])
                tr = run_episode(env, ctrl, 400, head, schedule_qstar, actor)
                if ctrl == "reference":
                    q_rest = tr["q"].mean(axis=0)
                m = episode_metrics(tr, idxs, dt, env, q_rest, max_lag=SUPP_LAG)
                records.append({"set_id": set_id, "gate": gate, "index": d["index"], "assist": 0.6,
                                "controller": ctrl, **m})
                np.savez_compressed(tdir / f"{set_id}_{gate}_{d['index']:03d}_{ctrl}.npz",
                                    **{k: v for k, v in tr.items() if isinstance(v, np.ndarray)})
    env.set_condition(None)
    (out / "ARMFIX_band_inputs.json").write_text(json.dumps({"dt": dt, "records": records}, indent=1),
                                                 encoding="utf-8")
    log["armfix"] = {"episodes": len(records), "cal_sets_verified": verified}
    print("armfix", log["armfix"])


# ===================================================================================== main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="all")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)                 # exclusive: never reuse an evidence folder
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True,
                           check=True).stdout.strip()
    import pb_run_guard
    guard = pb_run_guard.install(out)
    from playground.config import config_hash, load_config
    pb_run_guard.rebind_checkpoint_wires()
    parts = ["bitid", "p1", "p2", "p6", "p5", "p4"] if args.parts == "all" else args.parts.split(",")
    log = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "head": head, "worktree_dirty": dirty,
           "files": {p: sha_file(ROOT / p) for p in ("playground/rl/env.py", "playground/rl/conditions.py",
                                                     "playground/rl/capability_metrics.py", "scripts/pb_calibration.py",
                                                     "scripts/pb_run_guard.py", "playground/world/physics.py")},
           "config_sha": config_hash(load_config()), "parts": parts, "python": sys.version}
    funcs = {"armfix": p_armfix, "supp_bitid": p_supp_bitid, "supp": p_supp, "speed": p_speed, "bitid": p_bitid, "p1": p1, "p2": p2, "p6": p6, "p5": p5, "p4": p4}
    try:
        for p in parts:
            t0 = time.perf_counter()
            funcs[p](out, log)
            log.setdefault("timing_s", {})[p] = round(time.perf_counter() - t0, 1)
            (out / "RUN_LOG.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    finally:
        log["guard_trips"] = list(guard.trips)
        log["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        (out / "RUN_LOG.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    if guard.trips:
        raise SystemExit(f"run guard trips: {guard.trips}")


if __name__ == "__main__":
    main()
