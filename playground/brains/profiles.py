"""Compatibility profiles (design §1.6, §3): explicit, declared, validated and inspectable.

A profile is declared by the brain's owner when the brain is registered, and stored in the
manifest's `compatibility.profiles` (the manifest is write-once, so a profile cannot be added later).
Nothing is inferred from names or contracts: a profile is only ever what its owner wrote.

A profile is a plain object with these keys, and no others:

    {"name": "prefix_v4",                 # 1-60 letters, digits, '_' or '-'; unique per brain
     "accepts": "contract_prefix",        # the rule it permits (the only kind so far)
     "min_contract_version": 4,           # optional: the TARGET contract_version must be >= this
     "target_agents": ["agent_b"]}        # optional: only these target agent ids may receive it

`accepts: "contract_prefix"` means the existing transfer law (`rl.transfer.subset_check`: strict
prefix subset, no downgrade, identical control mechanics). A profile can only ADD conditions on top of
that law. It never relaxes it, and it never makes an exact-contract or a non-prefix target acceptable.

Refusal codes (stable, the same `R_` convention as the rest of the brain code):
  R_PROFILE_MALFORMED     a profile, or a profile list, does not match the schema
  R_PROFILE_UNKNOWN       the requested profile name is not declared by the source brain
  R_PROFILE_INCOMPATIBLE  the target fails one of the profile's declared conditions
"""
from __future__ import annotations

import re

RULE_PROFILE_MALFORMED = "R_PROFILE_MALFORMED"
RULE_PROFILE_UNKNOWN = "R_PROFILE_UNKNOWN"
RULE_PROFILE_INCOMPATIBLE = "R_PROFILE_INCOMPATIBLE"

ACCEPTS = ("contract_prefix",)
PROFILE_KEYS = frozenset({"name", "accepts", "min_contract_version", "target_agents"})
NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,60}$")
AGENT_RE = re.compile(r"^[A-Za-z0-9_\-]{1,60}$")


class ProfileError(Exception):
    """A profile is malformed, unknown, or not satisfied by the target. `rule` is the stable code."""

    def __init__(self, rule: str, message: str):
        super().__init__(message)
        self.rule = rule
        self.message = message


def _malformed(message: str):
    raise ProfileError(RULE_PROFILE_MALFORMED, message)


def validate_profile(profile) -> dict:
    """Return a normalised copy of one profile, or raise ProfileError(R_PROFILE_MALFORMED)."""
    if not isinstance(profile, dict):
        _malformed("a profile must be an object")
    unknown = set(profile) - PROFILE_KEYS
    if unknown:
        _malformed(f"unknown profile field(s): {sorted(unknown)}")
    name = profile.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        _malformed("profile name must be 1-60 letters, digits, '_' or '-'")
    if profile.get("accepts") not in ACCEPTS:
        _malformed(f"profile 'accepts' must be one of {list(ACCEPTS)}")
    out = {"name": name, "accepts": profile["accepts"]}
    if "min_contract_version" in profile:
        v = profile["min_contract_version"]
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            _malformed("min_contract_version must be a non-negative integer")
        out["min_contract_version"] = v
    if "target_agents" in profile:
        agents = profile["target_agents"]
        if not isinstance(agents, list) or not agents:
            _malformed("target_agents must be a non-empty list of agent ids")
        if not all(isinstance(a, str) and AGENT_RE.match(a) for a in agents):
            _malformed("each target_agents entry must be 1-60 letters, digits, '_' or '-'")
        if len(set(agents)) != len(agents):
            _malformed("target_agents must not repeat an agent id")
        out["target_agents"] = list(agents)
    return out


def validate_profiles(profiles) -> list:
    """Validate a declared list: every profile valid and every name unique."""
    if profiles is None:
        return []
    if not isinstance(profiles, list):
        _malformed("compatibility profiles must be a list")
    out = [validate_profile(p) for p in profiles]
    names = [p["name"] for p in out]
    if len(set(names)) != len(names):
        _malformed("profile names must be unique within a brain")
    return out


def select_profile(declared, name: str) -> dict:
    """The declared profile called `name`. Unknown names are refused; a malformed declared list is
    refused as malformed, so a damaged declaration is never used silently."""
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ProfileError(RULE_PROFILE_UNKNOWN, "profile name must be 1-60 letters, digits, '_' or '-'")
    valid = validate_profiles(declared if declared is not None else [])
    chosen = next((p for p in valid if p["name"] == name), None)
    if chosen is None:
        raise ProfileError(RULE_PROFILE_UNKNOWN, f"the source brain declares no profile named {name!r}")
    return chosen


def check_profile(profile: dict, *, target_contract_version: int, target_agent: str) -> dict:
    """Evaluate a validated profile against one target. Returns the decision record; raises
    ProfileError(R_PROFILE_INCOMPATIBLE) naming the first condition that fails. This only adds
    conditions: the caller must already have passed the transfer law for the same target."""
    checks = {}
    if "min_contract_version" in profile:
        need = profile["min_contract_version"]
        ok = int(target_contract_version) >= need
        checks["min_contract_version"] = {"required": need, "target": int(target_contract_version), "passed": ok}
        if not ok:
            raise ProfileError(RULE_PROFILE_INCOMPATIBLE,
                               f"profile {profile['name']!r} needs a target contract_version >= {need}; "
                               f"the target has {int(target_contract_version)}")
    if "target_agents" in profile:
        ok = target_agent in profile["target_agents"]
        checks["target_agents"] = {"allowed": list(profile["target_agents"]), "target": target_agent, "passed": ok}
        if not ok:
            raise ProfileError(RULE_PROFILE_INCOMPATIBLE,
                               f"profile {profile['name']!r} does not allow target agent {target_agent!r}")
    return {"name": profile["name"], "accepts": profile["accepts"], "decision": "accepted", "checks": checks}
