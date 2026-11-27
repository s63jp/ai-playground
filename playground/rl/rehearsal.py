"""Rehearsal schedule: periodically revisit MASTERED capabilities while a new one is trained.

Catastrophic-forgetting mitigation for the gated curriculum (rl/gated_training.py). The PPO
trainer runs one stage at a time. A stage's limb-tracking reward scores only its own joint group,
so without rehearsal nothing in the update asks an earlier group to keep tracking. Rehearsal fixes
that with genuine neural control: on a scheduled rollout the trainer switches the env to a
previously mastered stage's own phase (the same reward, command schedule and assist that earned its
gate pass), collects ordinary PPO rollouts from the policy, and updates the SAME actor on them.
Nothing is scripted, nothing is frozen, and the new stage keeps its own rollouts on the schedule.

The schedule is deterministic: rollout index % every == 0 selects the next mastered stage in
round-robin order. Its position (cursor) and counters are persisted in the trainer state, so an
exact resume continues the same sequence.

`every` = 0 disables rehearsal. Rehearsal needs a gate, because the mastered set comes only from
passed gate evaluations. A trainer with rehearsal and no gate is refused.
"""
from __future__ import annotations

REHEARSAL_FORMAT = "rehearsal_schedule/1"
DEFAULT_REHEARSE_EVERY = 4   # rollouts between rehearsal rollouts (owner-tunable; recorded per run)


class RehearsalError(ValueError):
    pass


class RehearsalSchedule:
    def __init__(self, every: int = 0):
        if isinstance(every, bool) or not isinstance(every, int) or every < 0:
            raise RehearsalError("rehearsal 'every' must be a non-negative integer (0 disables)")
        self.every = int(every)
        self.cursor = 0                   # round-robin position over the mastered stages
        self.rehearsal_rollouts = 0
        self.rehearsal_steps = 0

    @property
    def enabled(self) -> bool:
        return self.every > 0

    def choose(self, rollout_index: int, mastered_ids: list, current_id: str | None) -> str | None:
        """The mastered stage to rehearse on this rollout, or None for an ordinary rollout.

        Only stages other than the current one are rehearsed. The cursor advances exactly when a
        rehearsal is chosen, so the sequence depends only on the schedule and the mastered list."""
        if not self.enabled or int(rollout_index) % self.every != 0:
            return None
        candidates = [s for s in mastered_ids if s != current_id]
        if not candidates:
            return None
        chosen = candidates[self.cursor % len(candidates)]
        self.cursor += 1
        return chosen

    def record(self, steps: int) -> None:
        self.rehearsal_rollouts += 1
        self.rehearsal_steps += int(steps)

    def config(self) -> dict:
        return {"format": REHEARSAL_FORMAT, "every": self.every}

    def state(self) -> dict:
        return {"cursor": self.cursor, "rehearsal_rollouts": self.rehearsal_rollouts,
                "rehearsal_steps": self.rehearsal_steps}

    def load_state(self, st: dict, *, saved_config: dict | None) -> None:
        """Restore the position. A saved schedule with a different cadence is refused: resuming under
        other rules would silently change which capabilities are revisited."""
        if saved_config is not None and int(saved_config.get("every", -1)) != self.every:
            raise RehearsalError(f"checkpoint was trained with rehearsal every={saved_config.get('every')}; "
                                 f"this run asks for every={self.every}: refusing to change the schedule")
        self.cursor = int(st.get("cursor", 0))
        self.rehearsal_rollouts = int(st.get("rehearsal_rollouts", 0))
        self.rehearsal_steps = int(st.get("rehearsal_steps", 0))
