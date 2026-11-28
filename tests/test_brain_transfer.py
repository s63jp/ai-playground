"""M-F: transfer of a registered RL brain into a compatible target agent. Synthetic tmp_path artefacts
and a synthetic target agent only (a declared prefix-subset extension of the source's contract)."""
import copy
import json
import uuid

import pytest

from playground.brains import BrainRegistry, load_brain, register_brain
from playground.brains import transfer_fork as tf
from playground.brains.transfer_fork import assess_compatibility, transfer_rl_brain
from playground.ml.registry import _hash as seal
from playground.rl.checkpoint import _contract_fingerprint

from test_brain_load import _env, make_ml, make_rl

pytestmark = pytest.mark.usefixtures("test_only_ladder")   # Phase A: explicit test-only ladder


class TargetAgent:
    """A live-environment stand-in: exposes the same layout and dimension attributes as LocoEnv."""

    def __init__(self, fp):
        self._fp = fp
        self.contract_version = fp["contract_version"]
        self.obs_dim = fp["obs_dim"]
        self.action_dim = fp["action_dim"]

    def observation_layout(self):
        return copy.deepcopy(self._fp["observation"])

    def action_layout(self):
        return copy.deepcopy(self._fp["action"])


def extended_fingerprint(src_contract, *, version_bump=1):
    """A target contract that strictly extends the source: one more observation section, one more
    action joint, a higher contract_version. The shared control mechanics stay identical."""
    fp = copy.deepcopy(src_contract)
    obs, act = fp["observation"], fp["action"]
    od, ad = fp["obs_dim"], fp["action_dim"]
    new_version = int(src_contract["contract_version"]) + version_bump
    obs["sections"].append({"name": "probe_extra", "slice": [od, od + 2], "unit": "raw",
                            "note": "synthetic target-only input"})
    obs["dim"] = od + 2
    obs["layout_version"] = new_version
    act["joints"].append({"name": "probe_joint", "range_rad": [-1.0, 1.0], "kp": 10.0, "kd": 1.0})
    act["action_dim"] = ad + 1
    act["layout_version"] = new_version
    fp.update({"obs_dim": od + 2, "action_dim": ad + 1, "contract_version": new_version})
    return fp


@pytest.fixture
def exp(tmp_path):
    e = tmp_path / "experiments"
    e.mkdir()
    (e / "brains").mkdir()
    return e


@pytest.fixture
def root(exp):
    return exp / "brains"


@pytest.fixture
def source(exp, root):
    env = _env()
    make_rl(exp, env)
    res = register_brain(root, "rl/run_src/ckpt_final.json", brain_type="rl_checkpoint", brain_id="src_rl")
    assert res["status"] == "registered", res
    contract = json.loads((exp / "rl" / "run_src" / "ckpt_final.json").read_text(encoding="utf-8"))["meta"]["contract"]
    return res["brain_uid"], contract


def _target(contract, **kw):
    return TargetAgent(extended_fingerprint(contract, **kw))


def _manifest(root, uid):
    return json.loads((root / "manifests" / f"{uid}.json").read_text(encoding="utf-8"))


def _is_uuid4(s):
    return str(uuid.UUID(s, version=4)) == s


# ------------------------------------------------------------------ success
def test_transfer_creates_and_registers_a_new_brain(exp, root, source):
    uid, contract = source
    target = _target(contract)
    res = transfer_rl_brain(root, uid, target_env=target, target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["status"] == "transferred", res
    assert (exp / "rl" / "to_b" / "ckpt_transferred.json").is_file()
    assert res["brain_uid"] != uid and _is_uuid4(res["brain_uid"])
    assert res["compatibility"] == "prefix_subset"
    child = BrainRegistry(root).get(res["brain_uid"])
    assert child["status"] == "ok" and child["usable"] is True


def test_new_training_run_and_lineage_identities(exp, root, source):
    uid, contract = source
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    man = _manifest(root, res["brain_uid"])
    assert res["training_run_id"] != "run_src" and _is_uuid4(res["training_run_id"])
    assert man["training"]["training_run_id"] == res["training_run_id"]
    assert _is_uuid4(res["lineage_id"]) and res["lineage_id"] != uid
    assert man["lineage"]["lineage_id"] == res["lineage_id"]


def test_parent_relationship_and_transfer_operation(exp, root, source):
    uid, contract = source
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    man = _manifest(root, res["brain_uid"])
    assert man["lineage"]["parent_brain_uid"] == uid
    assert man["lineage"]["operation"] == "transfer_fork"


def test_transfer_history_records_operation_source_target_and_outcome(exp, root, source):
    uid, contract = source
    src_man = _manifest(root, uid)
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    man = _manifest(root, res["brain_uid"])
    entry = man["training"]["history"][-1]
    assert entry["operation"] == "transfer_fork" and entry["from_brain_uid"] == uid
    assert entry["source_identity_sha256"] == src_man["identity_sha256"]
    assert entry["target_agent"] == "agent_b" and entry["compatibility"] == "prefix_subset"
    block = man["training"]["transfer"]
    assert block["target_agent"] == "agent_b"
    assert block["source_contract_sha256"] == src_man["contract_sha256"]
    assert block["round_trip"]["passed"] is True
    assert len(block["zero_init"]) > 0                 # the appended inputs and actions are zero-initialised


def test_transferred_brain_carries_the_target_contract(exp, root, source):
    uid, contract = source
    target = _target(contract)
    res = transfer_rl_brain(root, uid, target_env=target, target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    man = _manifest(root, res["brain_uid"])
    assert man["contract_sha256"] == seal(_contract_fingerprint(target))
    assert man["contract_sha256"] != _manifest(root, uid)["contract_sha256"]
    loaded = load_brain(root, res["brain_uid"], env=target)   # the child loads with its own agent
    assert loaded["status"] == "loaded" and loaded["contract_check"] == "live_env"


def test_transferred_brain_has_an_empty_evaluation_history(exp, root, source):
    uid, contract = source
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert _manifest(root, res["brain_uid"])["evaluations"] == []


def test_architecture_is_the_parents_widths(exp, root, source):
    uid, contract = source
    src_man = _manifest(root, uid)
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert _manifest(root, res["brain_uid"])["architecture"]["hidden"] == src_man["architecture"]["hidden"]


# ------------------------------------------------------------------ immutability
def test_source_artefact_and_manifest_are_byte_identical(exp, root, source):
    uid, contract = source
    art = exp / "rl" / "run_src" / "ckpt_final.json"
    man = root / "manifests" / f"{uid}.json"
    a0, m0 = art.read_bytes(), man.read_bytes()
    assert transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                             out_dir=exp / "rl" / "to_b", new_brain_id="child_b")["status"] == "transferred"
    assert art.read_bytes() == a0 and man.read_bytes() == m0
    assert sorted(p.name for p in (exp / "rl" / "run_src").iterdir()) == ["ckpt_final.json"]


# ------------------------------------------------------------------ compatibility
def test_exact_contract_is_not_a_transfer(exp, root, source):
    uid, contract = source
    same = TargetAgent(json.loads(json.dumps(contract)))
    res = transfer_rl_brain(root, uid, target_env=same, target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["status"] == "refused" and res["rule"] == "R_UNSUPPORTED_OPERATION"
    assert not (exp / "rl" / "to_b").exists()


def test_incompatible_target_is_refused_before_anything_is_created(exp, root, source):
    uid, contract = source
    fp = extended_fingerprint(contract)
    fp["observation"]["sections"][0]["slice"] = [0, 13]          # an existing section moves: not a prefix
    res = transfer_rl_brain(root, uid, target_env=TargetAgent(fp), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["status"] == "refused" and res["rule"] == "R_INCOMPATIBLE_TARGET"
    assert not (exp / "rl" / "to_b").exists()


def test_target_with_the_same_or_lower_version_is_refused(exp, root, source):
    uid, contract = source
    fp = extended_fingerprint(contract)
    fp["contract_version"] = int(contract["contract_version"])
    res = transfer_rl_brain(root, uid, target_env=TargetAgent(fp), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["rule"] == "R_INCOMPATIBLE_TARGET"


def test_changed_control_mechanics_are_refused(exp, root, source):
    uid, contract = source
    fp = extended_fingerprint(contract)
    fp["action"]["joints"][0]["kp"] = 999.0                      # same joint, different gain
    res = transfer_rl_brain(root, uid, target_env=TargetAgent(fp), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["rule"] == "R_INCOMPATIBLE_TARGET"


def test_assess_compatibility_is_pure_and_names_the_outcome(source):
    _, contract = source
    assert assess_compatibility(contract, extended_fingerprint(contract))["outcome"] == "prefix_subset"
    assert assess_compatibility(contract, json.loads(json.dumps(contract)))["outcome"] == "exact"


# ------------------------------------------------------------------ source and input refusals
def test_unregistered_source_is_refused(exp, root, source):
    _, contract = source
    res = transfer_rl_brain(root, "00000000-0000-4000-8000-000000000000", target_env=_target(contract),
                            target_agent="agent_b", out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["rule"] == "R_UNKNOWN_UID"


def test_corrupt_source_is_refused(exp, root, source):
    uid, contract = source
    art = exp / "rl" / "run_src" / "ckpt_final.json"
    art.write_bytes(art.read_bytes() + b" ")
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["rule"] == "R_MANIFEST"
    assert not (exp / "rl" / "to_b").exists()


def test_invalid_uid_is_refused(exp, root, source):
    _, contract = source
    res = transfer_rl_brain(root, "not-a-uid", target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["rule"] == "R_INVALID_UID"


def test_ml_brain_has_no_transfer_mechanism(exp, root):
    make_ml(exp)
    ml = register_brain(root, "ml/models/researcher/net/v1.json", brain_type="ml_model", brain_id="net_ml")
    res = transfer_rl_brain(root, ml["brain_uid"], target_env=object(),
                            target_agent="agent_b", out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["rule"] == "R_UNSUPPORTED_TYPE"


def test_missing_target_or_bad_agent_name_is_refused(exp, root, source):
    uid, contract = source
    assert transfer_rl_brain(root, uid, target_env=None, target_agent="agent_b", out_dir=exp / "rl" / "x",
                             new_brain_id="c")["rule"] == "R_BAD_INPUT"
    assert transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="bad agent!",
                             out_dir=exp / "rl" / "x", new_brain_id="c")["rule"] == "R_BAD_INPUT"
    assert transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                             out_dir=exp / "rl" / "x", new_brain_id="bad id!")["rule"] == "R_BAD_INPUT"


# ------------------------------------------------------------------ output location
def test_output_inside_source_run_or_registry_is_refused(exp, root, source):
    uid, contract = source
    t = _target(contract)
    assert transfer_rl_brain(root, uid, target_env=t, target_agent="agent_b", out_dir=exp / "rl" / "run_src",
                             new_brain_id="c")["rule"] == "R_BAD_OUTPUT"
    assert transfer_rl_brain(root, uid, target_env=t, target_agent="agent_b", out_dir=root / "staging" / "x",
                             new_brain_id="c")["rule"] == "R_BAD_OUTPUT"
    assert not (root / "staging").exists()


def test_output_under_baselines_is_refused(exp, root, source):
    uid, contract = source
    from playground.brains import resume as resume_mod
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=resume_mod.PROTECTED_BASELINES / "to_b", new_brain_id="c")
    assert res["rule"] == "R_BAD_OUTPUT"
    assert not (resume_mod.PROTECTED_BASELINES / "to_b").exists()


def test_output_outside_the_experiments_tree_is_refused(exp, root, source, tmp_path):
    uid, contract = source
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=tmp_path / "elsewhere", new_brain_id="c")
    assert res["rule"] == "R_BAD_OUTPUT"


# ------------------------------------------------------------------ failure without partial result
def test_surgery_refusal_leaves_no_output_and_no_registration(exp, root, source, monkeypatch):
    from playground.rl import transfer as rl_transfer
    uid, contract = source
    before = sorted(p.name for p in (root / "manifests").iterdir())

    def refuse(*a, **k):
        raise rl_transfer.TransferError("synthetic surgery refusal")
    monkeypatch.setattr(rl_transfer, "surgery_transfer", refuse)
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["rule"] == "R_TRANSFER_FAILED" and "synthetic" in res["message"]
    assert not (exp / "rl" / "to_b").exists()
    assert sorted(p.name for p in (root / "manifests").iterdir()) == before


def test_failed_round_trip_proof_writes_nothing(exp, root, source, monkeypatch):
    from playground.rl import transfer as rl_transfer
    uid, contract = source
    real = rl_transfer.surgery_transfer

    def failing_proof(*a, **k):
        out = real(*a, **k)
        out["round_trip"] = dict(out["round_trip"], passed=False)
        return out
    monkeypatch.setattr(rl_transfer, "surgery_transfer", failing_proof)
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["rule"] == "R_TRANSFER_FAILED"
    assert not (exp / "rl" / "to_b").exists()
    assert len(BrainRegistry(root).scan()) == 1


def test_registration_refusal_removes_the_written_file(exp, root, source, monkeypatch):
    uid, contract = source
    monkeypatch.setattr(tf, "register_brain",
                        lambda *a, **k: {"status": "rejected", "rule": "R_LOCK", "message": "lock busy"})
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["status"] == "refused" and res["rule"] == "R_REGISTER" and res["register_rule"] == "R_LOCK"
    assert not (exp / "rl" / "to_b").exists()                  # no partial result left behind
    assert len(BrainRegistry(root).scan()) == 1                  # only the source is registered
    assert (exp / "rl" / "run_src" / "ckpt_final.json").is_file()


def test_no_writes_outside_the_new_output_and_the_registry(exp, root, source):
    uid, contract = source
    before = {p.relative_to(exp).as_posix() for p in exp.rglob("*")}
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["status"] == "transferred"
    after = {p.relative_to(exp).as_posix() for p in exp.rglob("*")}
    new = after - before
    assert all(n.startswith(("rl/to_b", "brains/")) for n in new), new
