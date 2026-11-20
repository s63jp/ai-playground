"""M-D part 2: resume training from a registered RL checkpoint into a NEW run folder.

    resume_rl_brain(root, brain_uid, env=..., out_dir=..., additional_steps=..., new_brain_id=...)

The source brain is never written: its artefact bytes and its manifest are compared before and
after. The continuation follows the existing B3 resume recipe (weights, optimiser, torch RNG,
trainer counters, curriculum stage), so nothing is re-implemented. The result is saved through the
existing checkpoint writer into `out_dir`, and registered with `register_brain`.

Identity (design rev 3, §1 and §2.3): resume keeps the source's `training_run_id` and `lineage_id`,
gives the new checkpoint a new `brain_uid` (its weights changed), sets `parent_brain_uid` to the
source, and appends the resumed activity and its new output location to `training.history`.
(A continue-fork, which is not part of M-D, is the operation that gets a new training run and lineage.)

Refused, before any training, when:
  - the source is not an RL checkpoint (ML models have no supported training-resume mechanism)
  - the source fails the load checks, or the live environment does not match its contract
  - `out_dir` is not a new, empty folder inside the experiments tree, or is the source run's folder
    (or inside it), inside the brains registry, or inside the protected baselines folder
  - the continuation leaves the weights unchanged (no new brain would exist)
  - the continued checkpoint's contract differs from the parent's (no silent contract change)
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

from .load import RULE_CONTRACT, load_brain
from .registry import BRAIN_ID_RE, _seal_hash
from .writer import RULE_BAD_INPUT, TRAINING_RUN_RE, _EXTRACTORS, register_brain

RULE_UNSUPPORTED_FOR_RESUME = "R_UNSUPPORTED_FOR_RESUME"
RULE_NO_TRAINING_RUN = "R_NO_TRAINING_RUN"
RULE_BAD_OUTPUT = "R_BAD_OUTPUT"
RULE_NO_CHANGE = "R_NO_WEIGHT_CHANGE"
RULE_SOURCE_CHANGED = "R_SOURCE_CHANGED"
RULE_REGISTER = "R_REGISTER"

CHECKPOINT_NAME = "ckpt_resumed.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
PROTECTED_BASELINES = REPO_ROOT / "baselines"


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
        return "out_dir must not be inside the brains registry"
    if target.is_relative_to(PROTECTED_BASELINES.resolve()):
        return "out_dir must not be inside the protected baselines folder"
    if target == source_dir.resolve() or target.is_relative_to(source_dir.resolve()):
        return "out_dir must not be the source run's folder or inside it"
    if target.exists() and any(target.iterdir()):
        return "out_dir already exists and is not empty"
    return None


def resume_rl_brain(brains_root, brain_uid, *, env, out_dir, additional_steps: int,
                    new_brain_id: str, stage_budgets: dict | None = None) -> dict:
    import torch

    from ..rl.checkpoint import apply_rng, save_checkpoint
    from ..rl.curriculum import Curriculum
    from ..rl.ppo import Critic, PPOTrainer, TanhGaussianActor

    root = Path(brains_root)
    if not isinstance(additional_steps, int) or additional_steps < 1:
        return _refused(RULE_BAD_INPUT, "additional_steps must be a positive integer")
    if not isinstance(new_brain_id, str) or not BRAIN_ID_RE.match(new_brain_id):
        return _refused(RULE_BAD_INPUT, "new_brain_id must be 1-60 letters, digits, '_' or '-'")
    if env is None:
        return _refused(RULE_BAD_INPUT, "resuming needs the live environment the run will train in")

    # 1. the source must load, through the native checks, against the live environment -----------
    src = load_brain(root, brain_uid, env=env)
    if src["status"] != "loaded":
        return src
    if src["brain_type"] != "rl_checkpoint":
        return _refused(RULE_UNSUPPORTED_FOR_RESUME,
                        "ML models have no supported training-resume mechanism; they can be loaded only")
    source_path = Path(src["artefact_full"])
    source_dir = source_path.parent
    source_bytes_before = _file_sha(source_path)
    parent_contract = src["contract_sha256"]

    # 2. the output folder ---------------------------------------------------------------------
    out_dir = Path(out_dir)
    reason = _check_output_folder(out_dir, root, source_dir)
    if reason is not None:
        return _refused(RULE_BAD_OUTPUT, reason)
    # Resume continues the SAME training run (design rev 3 §1, §2.3): the training_run_id and
    # lineage_id are retained; only the brain_uid is new. Legacy sources record the run folder as
    # `run`, which is the run record they came from.
    training = src.get("training") or {}
    run_id = training.get("training_run_id") or training.get("run")
    if not isinstance(run_id, str) or not TRAINING_RUN_RE.match(run_id):
        return _refused(RULE_NO_TRAINING_RUN, "the source records no training run id to continue")

    # 3. restore everything the B3 resume recipe restores -------------------------------------
    ck = src["native"]
    meta = ck["meta"]
    cfg, cfg_source = _ppo_config_from(meta.get("ppo_config"))
    seed = int(meta.get("seed", 0))
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    actor, critic = ck["actor"], ck["critic"]
    before = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    cur = Curriculum(env)
    idx = (meta.get("curriculum") or {}).get("index")
    if idx is not None:
        cur.select(int(idx))
    trainer = PPOTrainer(env, actor, critic, cfg, seed=seed, total_steps=0,
                         stage_budgets=stage_budgets, curriculum=cur)
    if ck.get("optimizer_actor") is not None:
        trainer.opt_a = ck["optimizer_actor"]
        trainer.opt_c = ck["optimizer_critic"]
    apply_rng(ck["rng"])
    trainer.load_rng_state(ck["rng"])
    start_steps = trainer.total_valid_steps
    trainer.total_steps = start_steps + additional_steps

    # 4. continue training ----------------------------------------------------------------------
    run = trainer.train()

    # 5. weights must have changed; otherwise there is no new brain -----------------------------
    changed = any(not torch.equal(before[k], v.detach()) for k, v in actor.state_dict().items())
    if not changed:
        return _refused(RULE_NO_CHANGE, "the continued run left every weight unchanged; nothing to register")

    # 6. save into the new folder, via the existing checkpoint writer ---------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / CHECKPOINT_NAME
    saved = save_checkpoint(
        out_file, actor=actor, critic=critic, optimizer_actor=trainer.opt_a,
        optimizer_critic=trainer.opt_c, env=env, cfg_dict=cfg.as_dict(), seed=seed,
        trainer_state=trainer.rng_state(),
        extra_meta={"run": run_id, "operation": "resume",
                    "resumed_from_brain_uid": brain_uid, "run_total_steps": int(trainer.total_steps),
                    "training_steps": int(trainer.total_valid_steps),
                    "stage": cur.stage.id,
                    "curriculum": {"index": cur.index, "stage_id": cur.stage.id},
                    "origin": "brains/M-D resume", "ppo_config_source": cfg_source})

    # 7. the new file must keep the parent's contract ------------------------------------------
    new_body = json.loads(out_file.read_text(encoding="utf-8"))
    new_contract = _EXTRACTORS["rl_checkpoint"](new_body)["contract"]
    if _seal_hash(new_contract) != parent_contract:
        return _refused(RULE_CONTRACT, "the continued checkpoint's contract differs from the parent's",
                        written=[str(out_file)])

    # 8. the source must be untouched --------------------------------------------------------
    if _file_sha(source_path) != source_bytes_before:
        return _refused(RULE_SOURCE_CHANGED, "the source artefact changed during resume", written=[str(out_file)])

    # 9. register, recording the parent and the training run -----------------------------------
    rel = out_file.resolve().relative_to(root.parent.resolve()).as_posix()
    prior = training.get("history") if isinstance(training.get("history"), list) else []
    history = prior + [{"operation": "resume", "from_brain_uid": brain_uid,
                        "training_run_id": run_id, "from_training_steps": start_steps,
                        "to_training_steps": int(trainer.total_valid_steps),
                        "iteration": int(trainer.iteration),
                        "output_location": rel.rsplit("/", 1)[0]}]
    reg = register_brain(root, rel, brain_type="rl_checkpoint", brain_id=new_brain_id,
                         parent_brain_uid=brain_uid, training_run_id=run_id,
                         training_history=history)
    if reg["status"] != "registered":
        return {"status": "refused", "rule": RULE_REGISTER, "message": reg.get("message", ""),
                "register_rule": reg.get("rule"), "written": [str(out_file)]}
    return {"status": "resumed", "parent_brain_uid": brain_uid, "brain_uid": reg["brain_uid"],
            "brain_id": reg["brain_id"], "identity_sha256": reg["identity_sha256"],
            "training_run_id": run_id, "checkpoint": str(out_file),
            "start_steps": start_steps, "total_valid_steps": trainer.total_valid_steps,
            "iteration": trainer.iteration, "ppo_config_source": cfg_source,
            "checkpoint_content_sha256": saved["content_sha256"],
            "written": [str(out_file)] + reg.get("written", [])}
