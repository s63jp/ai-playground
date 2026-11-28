"""M-F: transfer a registered RL brain into another compatible agent (design §2.5, §3).

    transfer_rl_brain(brains_root, brain_uid, *, target_env, target_agent, out_dir, new_brain_id)

This is a thin wrapper. The transfer itself is `playground.rl.transfer.surgery_transfer`, unchanged:
it checks the declared prefix-subset law (`subset_check`) before any port, copies the overlap,
zero-initialises the rest, and runs the round-trip proof. The wrapper adds the registry steps:

  1. load and verify the source through `load_brain` (its own contract, not the target's)
  2. establish compatibility BEFORE anything is created: exact contracts are not a transfer
     (use continue-fork); otherwise `subset_check` decides
  3. run the surgery in memory; the round-trip proof must pass
  4. save the child through the existing `save_checkpoint` into a new folder
  5. register it with `register_brain`: new brain_uid, new training_run_id, new lineage_id,
     parent = source, history and transfer block recorded, evaluations empty

Nothing is written before step 4, and step 4 is undone if registration fails, so a failed
transfer leaves no partial result. The source artefact and manifest are never written.

The child has no optimiser state and no training steps; it is a port, not a trained brain. The
architecture is the parent's widths (the surgery never resizes hidden layers).

Refusal codes (same shape as the other brain operations):
  R_BAD_INPUT            missing or malformed target, uid or output argument
  R_INVALID_UID / R_UNKNOWN_UID / R_MANIFEST / R_CONTRACT   from the source load (unregistered or corrupt)
  R_UNSUPPORTED_TYPE     the source is not an RL checkpoint (ML models have no transfer here)
  R_UNSUPPORTED_OPERATION  exact contracts (use continue-fork instead)
  R_INCOMPATIBLE_TARGET  the target contract is not a declared prefix-subset extension of the source's
  R_PROFILE_UNKNOWN      a profile was named that the source brain does not declare
  R_PROFILE_MALFORMED    the declared profile list is damaged
  R_PROFILE_INCOMPATIBLE the target fails a condition of the named profile (version or target agent)
  R_BAD_OUTPUT           invalid output location
  R_TRANSFER_FAILED      the surgery refused, or its round-trip proof did not pass
  R_REGISTER             the registration writer rejected the result (the file is removed)
"""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from .load import load_brain
from .profiles import AGENT_RE, ProfileError, check_profile, select_profile
from .registry import BRAIN_ID_RE, _seal_hash
from .resume import _check_output_folder, _file_sha
from .writer import RULE_BAD_INPUT, _EXTRACTORS, register_brain

RULE_UNSUPPORTED_TYPE = "R_UNSUPPORTED_TYPE"
RULE_UNSUPPORTED_OPERATION = "R_UNSUPPORTED_OPERATION"
RULE_INCOMPATIBLE_TARGET = "R_INCOMPATIBLE_TARGET"
RULE_BAD_OUTPUT = "R_BAD_OUTPUT"
RULE_TRANSFER_FAILED = "R_TRANSFER_FAILED"
RULE_REGISTER = "R_REGISTER"

CHECKPOINT_NAME = "ckpt_transferred.json"


def _refused(rule: str, message: str, **extra) -> dict:
    return {"status": "refused", "rule": rule, "message": message, "written": [], **extra}


def assess_compatibility(source_contract: dict, target_fingerprint: dict) -> dict:
    """The compatibility outcome for one source and one target contract. Pure: reads nothing,
    writes nothing. Uses the existing transfer law (`subset_check`); no profiles are involved."""
    from ..rl.transfer import TransferError, subset_check
    if _seal_hash(source_contract) == _seal_hash(target_fingerprint):
        return {"outcome": "exact", "rule": RULE_UNSUPPORTED_OPERATION,
                "message": "the target contract equals the source's: this is not a transfer; "
                           "use continue-fork"}
    try:
        subset = subset_check(source_contract, target_fingerprint)
    except TransferError as exc:
        return {"outcome": "incompatible", "rule": RULE_INCOMPATIBLE_TARGET, "message": str(exc)}
    return {"outcome": "prefix_subset", "rule": None,
            "contract_pair": list(subset["contract_pair"]),
            "obs_parent": subset["obs_parent"], "obs_child": subset["obs_child"],
            "act_parent": subset["act_parent"], "act_child": subset["act_child"]}


def preflight_transfer(brains_root, brain_uid, *, target_env, target_agent: str, out_dir,
                       new_brain_id: str, log_std_init: float = 0.0, profile: str | None = None) -> dict:
    """Every check a transfer makes BEFORE it writes, and nothing else: inputs, the verified source load,
    the Phase A continuation policy, compatibility, the named profile, the output folder and the in-memory
    surgery with its round-trip proof. The real call runs exactly this first, so an "accepted" preflight
    (the dashboard's dry run) means the transfer passes the same checks. Writes nothing."""
    result, _ = _transfer_preflight(brains_root, brain_uid, target_env=target_env, target_agent=target_agent,
                                    out_dir=out_dir, new_brain_id=new_brain_id, log_std_init=log_std_init,
                                    profile=profile)
    return result


def _transfer_preflight(brains_root, brain_uid, *, target_env, target_agent, out_dir, new_brain_id,
                        log_std_init, profile):
    from ..rl.checkpoint import _contract_fingerprint
    from ..rl.continuation_policy import decide
    from ..rl.transfer import TransferError, surgery_transfer

    root = Path(brains_root)
    if target_env is None:
        return _refused(RULE_BAD_INPUT, "a transfer needs the target agent's live environment"), None
    if not isinstance(target_agent, str) or not AGENT_RE.match(target_agent):
        return _refused(RULE_BAD_INPUT, "target_agent must be 1-60 letters, digits, '_' or '-'"), None
    if not isinstance(new_brain_id, str) or not BRAIN_ID_RE.match(new_brain_id):
        return _refused(RULE_BAD_INPUT, "new_brain_id must be 1-60 letters, digits, '_' or '-'"), None

    # 1. the source: verified, loaded against ITS OWN contract (the target may differ) ----------
    src = load_brain(root, brain_uid)
    if src["status"] != "loaded":
        return src, None
    if src["brain_type"] != "rl_checkpoint":
        return _refused(RULE_UNSUPPORTED_TYPE,
                        "only RL checkpoints have a transfer mechanism; ML models can be loaded only"), None
    source_path = Path(src["artefact_full"])
    source_body = json.loads(source_path.read_text(encoding="utf-8"))
    source_contract = source_body["meta"]["contract"]

    # 1b. Phase A continuation policy: a transfer is a fork. Legacy sources, curriculum version and stage
    #     mismatches, the S1 block, gate-requiring ladders, gated lineages and locomotion are refused here.
    #     The child starts at stage 0 of the source's recorded ladder.
    decision = decide("lifecycle", "transfer_fork", source_meta=source_body.get("meta"),
                      source_trainer_state=source_body.get("rng"))
    if not decision.accepted:
        return _refused(decision.rule, decision.message, policy=decision.as_dict()), None

    # 2. compatibility, before anything is created ---------------------------------------------
    target_fp = _contract_fingerprint(target_env)
    compat = assess_compatibility(source_contract, target_fp)
    if compat["outcome"] != "prefix_subset":
        return _refused(compat["rule"], compat["message"], compatibility=compat["outcome"]), None

    # 2b. a declared profile, if one was named: it can only add conditions to the law above ----
    profile_record = None
    if profile is not None:
        try:
            chosen = select_profile((src.get("compatibility") or {}).get("profiles"), profile)
            profile_record = check_profile(chosen, target_contract_version=int(target_fp["contract_version"]),
                                           target_agent=target_agent)
        except ProfileError as exc:
            return _refused(exc.rule, exc.message, compatibility=compat["outcome"]), None

    # 3. the output folder ----------------------------------------------------------------------
    out_dir = Path(out_dir)
    reason = _check_output_folder(out_dir, root, source_path.parent)
    if reason is not None:
        return _refused(RULE_BAD_OUTPUT, reason), None

    # 4. the existing surgery, in memory (it refuses anything outside the prefix-subset law) ---
    try:
        result = surgery_transfer(source_path, target_fp, log_std_init=log_std_init)
    except TransferError as exc:
        return _refused(RULE_TRANSFER_FAILED, str(exc), compatibility=compat["outcome"]), None
    proof = result["round_trip"]
    if not proof.get("passed"):
        return _refused(RULE_TRANSFER_FAILED, "the round-trip proof did not pass; nothing was written",
                        round_trip=proof), None

    accepted = {"status": "accepted", "operation": "transfer_fork", "brain_uid": brain_uid,
                "new_brain_id": new_brain_id, "target_agent": target_agent, "out_dir": str(out_dir),
                "assessment": compat, "profile": profile_record, "policy": decision.as_dict(),
                "round_trip": proof, "written": []}
    ctx = {"root": root, "src": src, "decision": decision, "source_path": source_path,
           "source_body": source_body, "target_fp": target_fp, "compat": compat,
           "profile_record": profile_record, "out_dir": out_dir, "surgery": result}
    return accepted, ctx


def transfer_rl_brain(brains_root, brain_uid, *, target_env, target_agent: str, out_dir,
                      new_brain_id: str, log_std_init: float = 0.0, profile: str | None = None) -> dict:
    """`profile` names one of the SOURCE brain's declared compatibility profiles (design §1.6). With no
    profile the transfer behaves exactly as before (the existing subset_check law alone)."""
    from ..rl.checkpoint import save_checkpoint
    from ..rl.continuation_policy import make_identity
    from ..rl.transfer import TransferError

    # 1-4. the SAME preflight the dashboard dry run calls: nothing is written unless it accepts ------
    accepted, ctx = _transfer_preflight(brains_root, brain_uid, target_env=target_env, target_agent=target_agent,
                                        out_dir=out_dir, new_brain_id=new_brain_id, log_std_init=log_std_init,
                                        profile=profile)
    if ctx is None:
        return accepted
    root, src, decision, source_path = ctx["root"], ctx["src"], ctx["decision"], ctx["source_path"]
    source_body, target_fp, compat = ctx["source_body"], ctx["target_fp"], ctx["compat"]
    profile_record, out_dir, result = ctx["profile_record"], ctx["out_dir"], ctx["surgery"]
    proof = result["round_trip"]
    source_bytes_before = _file_sha(source_path)
    seed = int(source_body["meta"].get("seed", 0))

    # 5. save the child, through the existing checkpoint writer ----------------------------------
    run_id = str(uuid.uuid4())
    lineage_id = str(uuid.uuid4())
    out_existed = out_dir.exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / CHECKPOINT_NAME
    try:
        saved = save_checkpoint(
            out_file, actor=result["actor"], critic=result["critic"], env=target_env,
            cfg_dict=source_body["meta"].get("ppo_config"), seed=seed,
            extra_meta={"run": run_id, "operation": "transfer_fork",
                        "transferred_from_brain_uid": brain_uid, "transfer_target_agent": target_agent,
                        "run_total_steps": 0, "training_steps": 0,
                        "stage_ladder": decision.ladder.id,
                        "curriculum": {"index": 0, "stage_id": decision.ladder.stages[0].id},
                        "origin": "brains/M-F transfer"},
            # a port is untrained: stage 0 of the source's ladder, and no gate evidence carries over
            curriculum_identity=make_identity(decision.ladder, 0, None))

        # 6. the written file must carry exactly the target's contract -------------------------
        written_body = json.loads(out_file.read_text(encoding="utf-8"))
        written_contract = _EXTRACTORS["rl_checkpoint"](written_body)["contract"]
        if _seal_hash(written_contract) != _seal_hash(target_fp):
            raise TransferError("the transferred checkpoint's contract is not the target's")

        # 7. the source must be untouched --------------------------------------------------------
        if _file_sha(source_path) != source_bytes_before:
            raise TransferError("the source artefact changed during the transfer")

        # 8. register -------------------------------------------------------------------------------
        rel = out_file.resolve().relative_to(root.parent.resolve()).as_posix()
        entry = {"operation": "transfer_fork", "from_brain_uid": brain_uid,
                 "source_identity_sha256": src["identity_sha256"], "target_agent": target_agent,
                 "training_run_id": run_id, "compatibility": compat["outcome"],
                 "output_location": rel.rsplit("/", 1)[0], "seed": seed, "profile": profile}
        transfer_block = {"target_agent": target_agent, "compatibility": compat, "profile": profile_record,
                          "source_identity_sha256": src["identity_sha256"],
                          "source_contract_sha256": src["contract_sha256"],
                          "subset_check": "passed", "zero_init": result["zero_init"],
                          "log_std_appended": result["log_std_appended"],
                          "round_trip": proof}
        reg = register_brain(root, rel, brain_type="rl_checkpoint", brain_id=new_brain_id,
                             parent_brain_uid=brain_uid, training_run_id=run_id,
                             training_history=[entry], training_transfer=transfer_block,
                             lineage_id=lineage_id)
        if reg["status"] != "registered":
            raise _RegisterRefused(reg)
    except _RegisterRefused as exc:
        _undo_output(out_dir, out_existed)
        r = exc.reg
        return {"status": "refused", "rule": RULE_REGISTER, "message": r.get("message", ""),
                "register_rule": r.get("rule"), "written": []}
    except TransferError as exc:
        _undo_output(out_dir, out_existed)
        return _refused(RULE_TRANSFER_FAILED, str(exc))
    except Exception as exc:                       # any failure after the folder was created
        _undo_output(out_dir, out_existed)
        return _refused(RULE_TRANSFER_FAILED, f"transfer failed while saving or registering: {exc}")

    return {"status": "transferred", "parent_brain_uid": brain_uid, "brain_uid": reg["brain_uid"],
            "brain_id": reg["brain_id"], "identity_sha256": reg["identity_sha256"],
            "lineage_id": reg["lineage_id"], "training_run_id": run_id, "target_agent": target_agent,
            "compatibility": compat["outcome"], "contract_pair": compat["contract_pair"],
            "profile": profile_record,
            "zero_init": result["zero_init"], "round_trip": proof,
            "checkpoint_content_sha256": saved["content_sha256"],
            "written": [str(out_file)] + reg.get("written", [])}


class _RegisterRefused(Exception):
    def __init__(self, reg: dict):
        super().__init__(reg.get("message", ""))
        self.reg = reg


def _undo_output(out_dir: Path, existed: bool) -> None:
    """Remove what this transfer created, and nothing else."""
    f = out_dir / CHECKPOINT_NAME
    if f.exists():
        f.unlink()
    if not existed and out_dir.exists() and not any(out_dir.iterdir()):
        shutil.rmtree(out_dir, ignore_errors=True)
