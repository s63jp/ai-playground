"""M-D part 2 and M-E: continuing training from a registered RL checkpoint.

    resume_rl_brain(...)        same training run: the next checkpoint of that run      (design §2.3)
    continue_fork_rl_brain(...) an independent lineage that starts from the source's weights (§2.4)

Both share one path, `_continue_rl`, so there is one trainer and one save/register sequence.
The source brain is never written: its artefact bytes and manifest are compared before and after.
The continuation uses the existing B3 mechanisms (PPOTrainer, save_checkpoint, Curriculum) and is
registered through `register_brain`, which records the source as the parent.

Identity (design rev 3, §1.1a):
  resume        keeps the source's training_run_id and lineage_id; new brain_uid; parent = source;
                history gains a resume entry with the new output location.
  continue_fork new training_run_id, new lineage_id, new brain_uid; parent = source; a fresh RNG seed
                (recorded); fresh trainer counters; optimiser state copied from the source; history
                starts with one fork entry that records the source identity.

A zero-step continue-fork is a source reference: nothing is written and nothing is registered.

Refused, before any training, when:
  - the source is not an RL checkpoint (ML models have no supported training-resume or fork mechanism)
  - the source fails the load checks, or the live environment does not match its contract
  - `out_dir` is not a new, empty folder inside the experiments tree, or is the source run's folder
    (or inside it), inside the brains registry (which includes staging), or inside `baselines/`
  - the continued run leaves the weights unchanged (no new brain would exist)
  - the continued checkpoint's contract differs from the parent's (no silent contract change)
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import secrets
import uuid
from pathlib import Path

from .load import load_brain
from .registry import BRAIN_ID_RE, _seal_hash
from .writer import RULE_BAD_INPUT, TRAINING_RUN_RE, _EXTRACTORS, register_brain

RULE_UNSUPPORTED_FOR_RESUME = "R_UNSUPPORTED_FOR_RESUME"
RULE_UNSUPPORTED_FOR_FORK = "R_UNSUPPORTED_FOR_FORK"
RULE_NO_TRAINING_RUN = "R_NO_TRAINING_RUN"
RULE_BAD_OUTPUT = "R_BAD_OUTPUT"
RULE_NO_CHANGE = "R_NO_WEIGHT_CHANGE"
RULE_SOURCE_CHANGED = "R_SOURCE_CHANGED"
RULE_REGISTER = "R_REGISTER"
RULE_CONTRACT = "R_CONTRACT"

CHECKPOINT_NAME = "ckpt_resumed.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINES_DIR_NAME = "baselines"          # protected: out_dir must not sit inside it
PROTECTED_BASELINES = REPO_ROOT / BASELINES_DIR_NAME

RULE_GATED_LINEAGE = "R_GATED_LINEAGE"
GATED_ORIGIN = "gated S1 evaluation"      # origin tag written by scripts/rl_ppo.py gate checkpoints
S1_STAGE_PREFIX = "m7_s1"                 # the S1 limb ladder's stage ids


def gated_lineage_reason(meta: dict | None, trainer_state: dict | None) -> str | None:
    """Why a checkpoint's lineage must not be resumed or forked by the shared lifecycle, or None.

    Gate, curriculum and retention state live in the trainer state (`trainer_state`, the checkpoint's
    `rng` section) and in the checkpoint metadata. The lifecycle does not run the capability-gated
    trainer, so continuing any such lineage would silently drop its gates and mastered record.
    Every gate-related field is checked, because a checkpoint saved before any stage passed carries
    no mastered record, only the `_gated` flag. Pre-flag checkpoints are caught by the other fields.
    """
    meta = meta or {}
    st = trainer_state or {}
    stage = (meta.get("curriculum") or {}).get("stage_id")
    for value in (stage, meta.get("stage")):
        if isinstance(value, str) and value.startswith(S1_STAGE_PREFIX):
            return f"the source is an S1 limb lineage (stage {value})"
    if meta.get("origin") == GATED_ORIGIN:
        return "the source is a capability-gated checkpoint"
    if st.get("_gated") is True:
        return "the source was trained with a capability gate"
    if st.get("_mastered"):
        return "the source records mastered stages (retention state)"
    if int(st.get("_next_gate_at") or 0) > 0:
        return "the source has a pending capability-gate decision"
    if int((st.get("_rehearsal") or {}).get("every") or 0) > 0:
        return "the source was trained with rehearsal of mastered stages"
    return None


def _refused(rule: str, message: str, **extra) -> dict:
    return {"status": "refused", "rule": rule, "message": message, "written": [], **extra}


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ppo_config_from(saved: dict | None):
    """Rebuild the saved PPOConfig exactly (the checkpoint records it as a dict)."""
    from ..rl.ppo import PPOConfig
    if not saved:
        return PPOConfig(), "defaults"
    names = {f.name for f in dataclasses.fields(PPOConfig)}
    kwargs = {k: v for k, v in saved.items() if k in names}
    if "hidden" in kwargs:
        kwargs["hidden"] = tuple(int(h) for h in kwargs["hidden"])
    return PPOConfig(**kwargs), "saved"


def _check_output_folder(out_dir: Path, root: Path, source_dir: Path) -> str | None:
    """None when `out_dir` is acceptable; otherwise the reason it is refused."""
    experiments = root.parent.resolve()
    if not out_dir.is_absolute() or ".." in out_dir.parts:
        return "out_dir must be an absolute path without '..'"
    target = out_dir.resolve()
    if target == experiments or not target.is_relative_to(experiments):
        return "out_dir must be a new folder inside the experiments tree"
    if target.is_relative_to(root.resolve()):
        return "out_dir must not be inside the brains registry (manifests, staging or index)"
    if target.is_relative_to(PROTECTED_BASELINES.resolve()):
        return "out_dir must not be inside the protected baselines folder"
    if target == source_dir.resolve() or target.is_relative_to(source_dir.resolve()):
        return "out_dir must not be the source run's folder or inside it"
    if target.exists() and any(target.iterdir()):
        return "out_dir already exists and is not empty"
    return None


def preflight_continue(brains_root, brain_uid, *, env, out_dir, additional_steps: int, new_brain_id: str,
                       fork: bool, fork_seed=None) -> dict:
    """Every check a resume / continue-fork makes BEFORE it trains or writes, and nothing else.

    The real call (`_continue_rl`) runs exactly this first, so an "accepted" preflight (the dashboard's
    dry run) means the real operation passes the same checks: input validation, the verified source load
    against the live environment, the Phase A continuation policy, the training-run identity, and the
    output-folder rules. Returns {"status": "accepted", ...}, a refusal, or a zero-step source reference.
    Writes nothing."""
    result, _ = _preflight(brains_root, brain_uid, env=env, out_dir=out_dir, additional_steps=additional_steps,
                           new_brain_id=new_brain_id, fork=fork, fork_seed=fork_seed)
    return result


def _preflight(brains_root, brain_uid, *, env, out_dir, additional_steps, new_brain_id, fork, fork_seed):
    """(public result, private context or None). Context is returned only when the request is accepted."""
    from ..rl.continuation_policy import decide

    root = Path(brains_root)
    operation = "continue_fork" if fork else "resume"
    unsupported = RULE_UNSUPPORTED_FOR_FORK if fork else RULE_UNSUPPORTED_FOR_RESUME
    if not isinstance(additional_steps, int) or isinstance(additional_steps, bool) or additional_steps < 0 \
            or (additional_steps == 0 and not fork):
        return _refused(RULE_BAD_INPUT, "additional_steps must be a positive integer"
                        + ("" if not fork else " (zero is allowed only for a continue-fork source reference)")), None
    if not isinstance(new_brain_id, str) or not BRAIN_ID_RE.match(new_brain_id):
        return _refused(RULE_BAD_INPUT, "new_brain_id must be 1-60 letters, digits, '_' or '-'"), None
    if env is None:
        return _refused(RULE_BAD_INPUT, "continuing needs the live environment the run will train in"), None

    # 1. the source must load, through the native checks, against the live environment -----------
    src = load_brain(root, brain_uid, env=env)
    if src["status"] != "loaded":
        return src, None
    if src["brain_type"] != "rl_checkpoint":
        return _refused(unsupported,
                        "ML models have no supported training-resume or fork mechanism; they can be loaded only"), None
    source_path = Path(src["artefact_full"])
    training = src.get("training") or {}

    # 1b. Phase A continuation policy (rl/continuation_policy.py): legacy sources, curriculum version and
    #     stage mismatches, the S1 launch block, ladders that need capability gates (the lifecycle cannot
    #     attach them), gated lineages and locomotion are all refused here, before any training, output
    #     folder or write. The decision also fixes the ladder and start stage: nothing is guessed.
    decision = decide("lifecycle", operation, source_meta=src["native"].get("meta"),
                      source_trainer_state=src["native"].get("rng"))
    if not decision.accepted:
        return _refused(decision.rule, decision.message, policy=decision.as_dict()), None

    # 2. identity of the continuation -------------------------------------------------------------
    if fork:
        run_id = str(uuid.uuid4())                       # a new training run for a new lineage
        lineage_id = str(uuid.uuid4())
        seed = int(fork_seed) if fork_seed is not None else secrets.randbelow(2**31)
    else:
        run_id = training.get("training_run_id") or training.get("run")
        if not isinstance(run_id, str) or not TRAINING_RUN_RE.match(run_id):
            return _refused(RULE_NO_TRAINING_RUN, "the source records no training run id to continue"), None
        lineage_id = None                                # inherited from the parent by the writer
        seed = None                                      # the source's own seed is used below

    # 3. a zero-step fork is a reference to the source: nothing is written, nothing registered -----
    if fork and additional_steps == 0:
        return {"status": "source_reference", "brain_uid": brain_uid,
                "identity_sha256": src["identity_sha256"], "written": [],
                "message": "zero-step fork: the source brain is the starting point; no new brain"}, None

    # 4. the output folder --------------------------------------------------------------------------
    out_dir = Path(out_dir)
    reason = _check_output_folder(out_dir, root, source_path.parent)
    if reason is not None:
        return _refused(RULE_BAD_OUTPUT, reason), None

    accepted = {"status": "accepted", "operation": operation, "brain_uid": brain_uid,
                "brain_id": src.get("brain_id"), "new_brain_id": new_brain_id,
                "additional_steps": additional_steps, "out_dir": str(out_dir),
                "policy": decision.as_dict(), "written": []}
    ctx = {"root": root, "src": src, "decision": decision, "source_path": source_path, "training": training,
           "run_id": run_id, "lineage_id": lineage_id, "seed": seed, "out_dir": out_dir, "operation": operation}
    return accepted, ctx


def _continue_rl(brains_root, brain_uid, *, env, out_dir, additional_steps: int, new_brain_id: str,
                 stage_budgets, fork: bool, fork_seed) -> dict:
    import torch

    from ..rl.checkpoint import apply_rng, save_checkpoint
    from ..rl.continuation_policy import gate_evidence_from_trainer, make_identity
    from ..rl.curriculum import Curriculum
    from ..rl.ppo import PPOTrainer

    # 0-4. the SAME preflight the dashboard dry run calls: nothing below runs unless it accepts --------
    result, ctx = _preflight(brains_root, brain_uid, env=env, out_dir=out_dir, additional_steps=additional_steps,
                             new_brain_id=new_brain_id, fork=fork, fork_seed=fork_seed)
    if ctx is None:
        return result
    root, src, decision = ctx["root"], ctx["src"], ctx["decision"]
    source_path, training, out_dir, operation = ctx["source_path"], ctx["training"], ctx["out_dir"], ctx["operation"]
    run_id, lineage_id, seed = ctx["run_id"], ctx["lineage_id"], ctx["seed"]
    source_bytes_before = _file_sha(source_path)
    parent_contract = src["contract_sha256"]

    # 5. restore the source state ----------------------------------------------------------------
    ck = src["native"]
    meta = ck["meta"]
    cfg, cfg_source = _ppo_config_from(meta.get("ppo_config"))
    if seed is None:
        seed = int(meta.get("seed", 0))
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    actor, critic = ck["actor"], ck["critic"]
    before = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    # The source's OWN verified curriculum identity decides the ladder and the stage (never a guess).
    ladder = decision.ladder
    ladder_id = ladder.id
    cur = Curriculum(env, stages=list(ladder.stages))
    cur.select(decision.start_index)
    trainer = PPOTrainer(env, actor, critic, cfg, seed=seed, total_steps=0,
                         stage_budgets=stage_budgets, curriculum=cur)
    if ck.get("optimizer_actor") is not None:
        trainer.opt_a = ck["optimizer_actor"]
        trainer.opt_c = ck["optimizer_critic"]
    if not fork:
        # resume continues the run's RNG and counters; a fork keeps the fresh seed and counters
        apply_rng(ck["rng"])
        trainer.load_rng_state(ck["rng"])
    start_steps = trainer.total_valid_steps
    trainer.total_steps = start_steps + additional_steps

    # 6. continue training (the one PPO trainer) --------------------------------------------------
    run = trainer.train()

    # 7. weights must have changed; otherwise there is no new brain -----------------------------
    changed = any(not torch.equal(before[k], v.detach()) for k, v in actor.state_dict().items())
    if not changed:
        return _refused(RULE_NO_CHANGE, "the continued run left every weight unchanged; nothing to register")

    # 8. save into the new folder, via the existing checkpoint writer ---------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / CHECKPOINT_NAME
    origin = {"resumed_from_brain_uid": brain_uid} if not fork else {"forked_from_brain_uid": brain_uid}
    saved = save_checkpoint(
        out_file, actor=actor, critic=critic, optimizer_actor=trainer.opt_a,
        optimizer_critic=trainer.opt_c, env=env, cfg_dict=cfg.as_dict(), seed=seed,
        trainer_state=trainer.rng_state(),
        extra_meta={"run": run_id, "operation": operation, **origin,
                    "run_total_steps": int(trainer.total_steps),
                    "training_steps": int(trainer.total_valid_steps),
                    "stage": cur.stage.id,
                    "curriculum": {"index": cur.index, "stage_id": cur.stage.id},
                    "stage_ladder": ladder_id,
                    "origin": f"brains/M-D {operation}", "ppo_config_source": cfg_source},
        curriculum_identity=make_identity(ladder, cur.index, gate_evidence_from_trainer(trainer)))

    # 9. the new file must keep the parent's contract ------------------------------------------
    new_body = json.loads(out_file.read_text(encoding="utf-8"))
    new_contract = _EXTRACTORS["rl_checkpoint"](new_body)["contract"]
    if _seal_hash(new_contract) != parent_contract:
        return _refused(RULE_CONTRACT, "the continued checkpoint's contract differs from the parent's",
                        written=[str(out_file)])

    # 10. the source must be untouched --------------------------------------------------------
    if _file_sha(source_path) != source_bytes_before:
        return _refused(RULE_SOURCE_CHANGED, "the source artefact changed during training", written=[str(out_file)])

    # 11. register, with the parent, the training run, the history and (for a fork) the new lineage
    rel = out_file.resolve().relative_to(root.parent.resolve()).as_posix()
    location = rel.rsplit("/", 1)[0]
    entry = {"operation": operation, "from_brain_uid": brain_uid, "training_run_id": run_id,
             "from_training_steps": start_steps, "to_training_steps": int(trainer.total_valid_steps),
             "iteration": int(trainer.iteration), "output_location": location, "seed": seed}
    if fork:
        entry["source_identity_sha256"] = src["identity_sha256"]
        history = [entry]                                # a new lineage starts its own history
    else:
        prior = training.get("history") if isinstance(training.get("history"), list) else []
        history = prior + [entry]
    reg = register_brain(root, rel, brain_type="rl_checkpoint", brain_id=new_brain_id,
                         parent_brain_uid=brain_uid, training_run_id=run_id,
                         training_history=history, lineage_id=lineage_id)
    if reg["status"] != "registered":
        return {"status": "refused", "rule": RULE_REGISTER, "message": reg.get("message", ""),
                "register_rule": reg.get("rule"), "written": [str(out_file)]}
    return {"status": "forked" if fork else "resumed", "parent_brain_uid": brain_uid,
            "brain_uid": reg["brain_uid"], "brain_id": reg["brain_id"],
            "identity_sha256": reg["identity_sha256"], "lineage_id": reg["lineage_id"],
            "training_run_id": run_id, "seed": seed, "checkpoint": str(out_file),
            "start_steps": start_steps, "total_valid_steps": trainer.total_valid_steps,
            "iteration": trainer.iteration, "ppo_config_source": cfg_source,
            "checkpoint_content_sha256": saved["content_sha256"],
            "written": [str(out_file)] + reg.get("written", [])}


def resume_rl_brain(brains_root, brain_uid, *, env, out_dir, additional_steps: int,
                    new_brain_id: str, stage_budgets: dict | None = None) -> dict:
    """Design §2.3: the next checkpoint of the source's own training run."""
    return _continue_rl(brains_root, brain_uid, env=env, out_dir=out_dir, additional_steps=additional_steps,
                        new_brain_id=new_brain_id, stage_budgets=stage_budgets, fork=False, fork_seed=None)


def continue_fork_rl_brain(brains_root, brain_uid, *, env, out_dir, additional_steps: int,
                           new_brain_id: str, stage_budgets: dict | None = None,
                           fork_seed: int | None = None) -> dict:
    """Design §2.4: an independent lineage starting from the source's weights. `additional_steps`
    of zero returns a source reference and writes nothing."""
    return _continue_rl(brains_root, brain_uid, env=env, out_dir=out_dir, additional_steps=additional_steps,
                        new_brain_id=new_brain_id, stage_budgets=stage_budgets, fork=True, fork_seed=fork_seed)
