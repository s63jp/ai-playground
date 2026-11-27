"""M-D post-save hook for the training CLI: register a freshly saved RL checkpoint.

Called AFTER `save_checkpoint` has returned. The checkpoint file is never touched here; a refusal
leaves it exactly as saved. Registration is exclusive (write-once manifest, see writer.py).

Scope: fresh runs only. A resumed or forked CLI run has its parent recorded by path, and there is
no reliable path-to-uid mapping, so those are registered by uid through resume_rl_brain /
continue_fork_rl_brain instead. The hook refuses them rather than guessing a parent.
"""
from __future__ import annotations

from pathlib import Path

from .writer import register_brain

RULE_OUTSIDE_EXPERIMENTS = "R_HOOK_OUTSIDE_EXPERIMENTS"
RULE_NOT_FRESH = "R_HOOK_NOT_FRESH"


def register_saved_rl_run(experiments_root, checkpoint_path, *, brain_id: str, training_run_id: str,
                          training_steps: int, operation: str = "fresh",
                          parent_brain_uid: str | None = None) -> dict:
    """Register `checkpoint_path` (inside `experiments_root`) as an rl_checkpoint brain.

    `parent_brain_uid` links a checkpoint to the previous checkpoint of the SAME fresh run (the
    gate chain); the writer verifies that parent is registered and usable. Returns the writer's
    'registered' or 'rejected' dict, or a 'refused' dict from this hook."""
    if operation != "fresh":
        return {"status": "refused", "rule": RULE_NOT_FRESH,
                "message": "CLI registration covers fresh runs only; register resumed or forked "
                           "brains by uid through resume_rl_brain / continue_fork_rl_brain"}
    exp = Path(experiments_root).resolve()
    ckpt = Path(checkpoint_path).resolve()
    if not ckpt.is_file() or not ckpt.is_relative_to(exp):
        return {"status": "refused", "rule": RULE_OUTSIDE_EXPERIMENTS,
                "message": f"checkpoint must be a saved file inside {exp}; nothing registered"}
    rel = ckpt.relative_to(exp).as_posix()
    return register_brain(exp / "brains", rel, brain_type="rl_checkpoint", brain_id=brain_id,
                          training_run_id=training_run_id, parent_brain_uid=parent_brain_uid,
                          training_history=[{"operation": "fresh", "training_run_id": training_run_id,
                                             "to_training_steps": int(training_steps)}])
