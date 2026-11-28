"""Compatibility profiles (design §1.6, §3): validation, decisions, registration and transfer integration.
Temporary artefacts and a synthetic target agent only."""
import json

import pytest

from playground.brains import BrainRegistry, register_brain
from playground.brains.profiles import (ProfileError, check_profile, select_profile, validate_profile,
                                        validate_profiles)
from playground.brains.transfer_fork import transfer_rl_brain

from test_brain_load import _env, make_rl

pytestmark = pytest.mark.usefixtures("test_only_ladder")   # Phase A: explicit test-only ladder
from test_brain_transfer import TargetAgent, extended_fingerprint

PROFILE = {"name": "prefix_v4", "accepts": "contract_prefix", "min_contract_version": 4,
           "target_agents": ["agent_b"]}


@pytest.fixture
def exp(tmp_path):
    e = tmp_path / "experiments"
    e.mkdir()
    (e / "brains").mkdir()
    return e


@pytest.fixture
def root(exp):
    return exp / "brains"


def _register(exp, root, run, profiles, brain_id):
    make_rl(exp, _env(), run=run)
    res = register_brain(root, f"rl/{run}/ckpt_final.json", brain_type="rl_checkpoint", brain_id=brain_id,
                         compatibility_profiles=profiles)
    assert res["status"] == "registered", res
    contract = json.loads((exp / "rl" / run / "ckpt_final.json").read_text(encoding="utf-8"))["meta"]["contract"]
    return res["brain_uid"], contract


@pytest.fixture
def source(exp, root):
    return _register(exp, root, "run_src", [PROFILE], "src_rl")


def _manifest(root, uid):
    return json.loads((root / "manifests" / f"{uid}.json").read_text(encoding="utf-8"))


def _manifests(root):
    return sorted(p.name for p in (root / "manifests").iterdir())


# ------------------------------------------------------------------ valid profiles
def test_a_valid_profile_is_normalised():
    p = validate_profile(PROFILE)
    assert p == PROFILE


def test_minimal_profile_needs_only_name_and_accepts():
    assert validate_profile({"name": "p", "accepts": "contract_prefix"}) == {"name": "p", "accepts": "contract_prefix"}


def test_no_declared_profiles_is_an_empty_list():
    assert validate_profiles(None) == []
    assert validate_profiles([]) == []


# ------------------------------------------------------------------ invalid profiles
@pytest.mark.parametrize("bad", [
    "not an object",
    {"name": "p", "accepts": "contract_prefix", "extra": 1},          # unknown field
    {"name": "bad name!", "accepts": "contract_prefix"},               # name pattern
    {"name": "", "accepts": "contract_prefix"},
    {"name": "p", "accepts": "morphology"},                           # not a supported rule
    {"name": "p"},                                                    # accepts missing
    {"name": "p", "accepts": "contract_prefix", "min_contract_version": -1},
    {"name": "p", "accepts": "contract_prefix", "min_contract_version": True},   # a bool is not a version
    {"name": "p", "accepts": "contract_prefix", "min_contract_version": "4"},
    {"name": "p", "accepts": "contract_prefix", "target_agents": []},
    {"name": "p", "accepts": "contract_prefix", "target_agents": "agent_b"},
    {"name": "p", "accepts": "contract_prefix", "target_agents": ["agent b"]},
    {"name": "p", "accepts": "contract_prefix", "target_agents": ["a", "a"]},
])
def test_malformed_profiles_are_refused_with_one_code(bad):
    with pytest.raises(ProfileError) as exc:
        validate_profile(bad)
    assert exc.value.rule == "R_PROFILE_MALFORMED"


def test_a_repeated_profile_name_is_malformed():
    with pytest.raises(ProfileError) as exc:
        validate_profiles([PROFILE, dict(PROFILE)])
    assert exc.value.rule == "R_PROFILE_MALFORMED"


def test_a_profile_list_that_is_not_a_list_is_malformed():
    with pytest.raises(ProfileError) as exc:
        validate_profiles({"name": "p", "accepts": "contract_prefix"})
    assert exc.value.rule == "R_PROFILE_MALFORMED"


def test_registration_refuses_malformed_profiles_and_writes_nothing(exp, root):
    make_rl(exp, _env(), run="run_bad")
    before = _manifests(root) if (root / "manifests").exists() else []
    res = register_brain(root, "rl/run_bad/ckpt_final.json", brain_type="rl_checkpoint", brain_id="bad_rl",
                         compatibility_profiles=[{"name": "p", "accepts": "magic"}])
    assert res["status"] == "rejected" and res["rule"] == "R_PROFILE_MALFORMED"
    assert (_manifests(root) if (root / "manifests").exists() else []) == before
    assert not (root / "index.json").exists()


# ------------------------------------------------------------------ selection and decisions
def test_selecting_an_unknown_profile_is_refused():
    with pytest.raises(ProfileError) as exc:
        select_profile([PROFILE], "no_such_profile")
    assert exc.value.rule == "R_PROFILE_UNKNOWN"


def test_selecting_from_nothing_declared_is_unknown():
    with pytest.raises(ProfileError) as exc:
        select_profile(None, "prefix_v4")
    assert exc.value.rule == "R_PROFILE_UNKNOWN"


def test_a_damaged_declared_list_is_malformed_not_silently_used():
    with pytest.raises(ProfileError) as exc:
        select_profile([{"name": "prefix_v4", "accepts": "contract_prefix", "junk": 1}], "prefix_v4")
    assert exc.value.rule == "R_PROFILE_MALFORMED"


def test_check_profile_accepts_when_every_declared_condition_holds():
    rec = check_profile(validate_profile(PROFILE), target_contract_version=5, target_agent="agent_b")
    assert rec["decision"] == "accepted"
    assert rec["checks"]["min_contract_version"]["passed"] is True
    assert rec["checks"]["target_agents"]["passed"] is True


def test_check_profile_refuses_a_target_below_the_minimum_version():
    with pytest.raises(ProfileError) as exc:
        check_profile(validate_profile(PROFILE), target_contract_version=3, target_agent="agent_b")
    assert exc.value.rule == "R_PROFILE_INCOMPATIBLE" and "contract_version" in exc.value.message


def test_check_profile_refuses_an_agent_not_in_the_list():
    with pytest.raises(ProfileError) as exc:
        check_profile(validate_profile(PROFILE), target_contract_version=5, target_agent="agent_c")
    assert exc.value.rule == "R_PROFILE_INCOMPATIBLE" and "agent_c" in exc.value.message


def test_a_profile_without_conditions_accepts_any_target():
    rec = check_profile(validate_profile({"name": "open", "accepts": "contract_prefix"}),
                        target_contract_version=1, target_agent="anyone")
    assert rec["decision"] == "accepted" and rec["checks"] == {}


# ------------------------------------------------------------------ registration records the profiles
def test_declared_profiles_are_recorded_in_the_manifest(root, source):
    uid, _ = source
    assert _manifest(root, uid)["compatibility"]["profiles"] == [PROFILE]


def test_a_brain_with_no_declared_profiles_records_an_empty_list(exp, root):
    uid, _ = _register(exp, root, "run_plain", None, "plain_rl")
    assert _manifest(root, uid)["compatibility"]["profiles"] == []


# ------------------------------------------------------------------ transfer integration
def _target(contract, **kw):
    return TargetAgent(extended_fingerprint(contract, **kw))


def test_transfer_without_a_profile_is_unchanged(exp, root, source):
    uid, contract = source
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b")
    assert res["status"] == "transferred", res
    assert res["profile"] is None
    man = _manifest(root, res["brain_uid"])
    assert man["training"]["transfer"]["profile"] is None
    assert man["training"]["history"][-1]["profile"] is None


def test_transfer_with_a_valid_profile_records_the_profile_and_decision(exp, root, source):
    uid, contract = source
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b", profile="prefix_v4")
    assert res["status"] == "transferred", res
    assert res["profile"]["name"] == "prefix_v4" and res["profile"]["decision"] == "accepted"
    man = _manifest(root, res["brain_uid"])
    block = man["training"]["transfer"]
    assert block["profile"]["name"] == "prefix_v4"
    assert block["profile"]["accepts"] == "contract_prefix"
    assert block["profile"]["checks"]["target_agents"]["target"] == "agent_b"
    assert block["compatibility"]["outcome"] == "prefix_subset"
    assert man["training"]["history"][-1]["profile"] == "prefix_v4"


def test_an_unknown_profile_name_is_refused_with_no_output(exp, root, source):
    uid, contract = source
    before = _manifests(root)
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b", profile="nope")
    assert res["status"] == "refused" and res["rule"] == "R_PROFILE_UNKNOWN"
    assert not (exp / "rl" / "to_b").exists()
    assert _manifests(root) == before


def test_a_profile_on_a_brain_that_declares_none_is_unknown(exp, root):
    uid, contract = _register(exp, root, "run_plain", None, "plain_rl")
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b", profile="prefix_v4")
    assert res["rule"] == "R_PROFILE_UNKNOWN"


def test_a_target_below_the_profile_minimum_is_refused(exp, root):
    strict = dict(PROFILE, min_contract_version=9)
    uid, contract = _register(exp, root, "run_strict", [strict], "strict_rl")
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b", profile="prefix_v4")
    assert res["status"] == "refused" and res["rule"] == "R_PROFILE_INCOMPATIBLE"
    assert not (exp / "rl" / "to_b").exists()


def test_a_target_agent_outside_the_profile_is_refused(exp, root, source):
    uid, contract = source
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_c",
                            out_dir=exp / "rl" / "to_c", new_brain_id="child_c", profile="prefix_v4")
    assert res["rule"] == "R_PROFILE_INCOMPATIBLE"
    assert not (exp / "rl" / "to_c").exists()


def test_a_profile_never_relaxes_the_exact_contract_rule(exp, root, source):
    uid, contract = source
    same = TargetAgent(json.loads(json.dumps(contract)))
    res = transfer_rl_brain(root, uid, target_env=same, target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b", profile="prefix_v4")
    assert res["rule"] == "R_UNSUPPORTED_OPERATION"
    assert not (exp / "rl" / "to_b").exists()


def test_a_profile_never_relaxes_the_prefix_law(exp, root, source):
    uid, contract = source
    fp = extended_fingerprint(contract)
    fp["observation"]["sections"][0]["slice"] = [0, 13]          # an existing section moved
    res = transfer_rl_brain(root, uid, target_env=TargetAgent(fp), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b", profile="prefix_v4")
    assert res["rule"] == "R_INCOMPATIBLE_TARGET"
    assert not (exp / "rl" / "to_b").exists()


def test_a_profile_never_relaxes_control_mechanics(exp, root, source):
    uid, contract = source
    fp = extended_fingerprint(contract)
    fp["action"]["joints"][0]["kp"] = 999.0
    res = transfer_rl_brain(root, uid, target_env=TargetAgent(fp), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b", profile="prefix_v4")
    assert res["rule"] == "R_INCOMPATIBLE_TARGET"


# ------------------------------------------------------------------ source immutability
def test_profiles_and_transfer_leave_the_source_byte_identical(exp, root, source):
    uid, contract = source
    art = exp / "rl" / "run_src" / "ckpt_final.json"
    man = root / "manifests" / f"{uid}.json"
    a0, m0 = art.read_bytes(), man.read_bytes()
    res = transfer_rl_brain(root, uid, target_env=_target(contract), target_agent="agent_b",
                            out_dir=exp / "rl" / "to_b", new_brain_id="child_b", profile="prefix_v4")
    assert res["status"] == "transferred"
    assert art.read_bytes() == a0 and man.read_bytes() == m0


def test_the_registry_reads_the_declared_profiles_back(root, source):
    uid, _ = source
    rec = BrainRegistry(root).get(uid)
    assert rec["status"] == "ok"
    assert rec["compatibility"]["profiles"] == [PROFILE]
