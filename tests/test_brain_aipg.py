"""M-I / M-J: .aipg export and import. Synthetic tmp_path fixtures only; no training, no playback."""
import hashlib
from pathlib import Path
import json
import struct
import uuid
import zipfile

import pytest

import playground.brains.aipg as aipg_mod
from playground.brains import BrainRegistry, export_brain, import_brain, load_brain, register_brain
from playground.brains.aipg import (ENVELOPE, MEMBER_ORDER, SUMS, _assemble, _canon)
from playground.ml.registry import _hash as seal
from playground.rl.checkpoint import save_checkpoint
from playground.rl.ppo import Critic, PPOConfig, TanhGaussianActor
from test_brain_load import ROLL, _env, make_ml, make_rl
from _curriculum_testing import identity

pytestmark = pytest.mark.usefixtures("test_only_ladder")   # Phase A: explicit test-only ladder

MANIFEST = "manifest.json"
PAYLOAD = "payload/ckpt.json"


# ------------------------------------------------------------------ helpers
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_plain_rl(exp, env, *, run, name, seed):
    """A real checkpoint WITHOUT optimiser state (as a transfer or continue-fork writes it)."""
    import torch
    torch.set_num_threads(1)
    cfg = PPOConfig(rollout_steps=ROLL, epochs=1, minibatch=64, gamma=0.9, gae_lambda=0.9, lr=3e-4)
    actor = TanhGaussianActor(env.obs_dim, env.action_dim, seed=seed)
    critic = Critic(env.obs_dim, seed=seed)
    path = exp / "rl" / run / name
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(path, actor=actor, critic=critic, env=env, cfg_dict=cfg.as_dict(), seed=seed,
                    extra_meta={"run": run, "training_steps": 0}, curriculum_identity=identity())
    return path


def _register_plain(exp, root, *, seed=7, run="run_plain", brain_id="plain_rl"):
    make_plain_rl(exp, _env(), run=run, name=f"ckpt_{run}.json", seed=seed)
    res = register_brain(root, f"rl/{run}/ckpt_{run}.json", brain_type="rl_checkpoint", brain_id=brain_id)
    assert res["status"] == "registered", res
    return res["brain_uid"]


def _unpack(path) -> dict:
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist()}


def _zip_raw(members: dict) -> bytes:
    """A package exactly as given: no sums are recomputed (used to plant corruption)."""
    import io
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


def _reseal(members: dict) -> bytes:
    """Rebuild a well-formed package from `members` (envelope and SUMS recomputed)."""
    env = json.loads(members[ENVELOPE])
    env.pop("sums_sha256", None)
    body = {k: v for k, v in members.items() if k not in (ENVELOPE, SUMS)}
    return _assemble(body, env)


def _seal_manifest(man: dict) -> bytes:
    man.pop("content_sha256", None)
    man["content_sha256"] = seal(man)
    return _canon(man)


def _env_of(members: dict) -> dict:
    return json.loads(members[ENVELOPE])


def _require(name):
    """Envelope names `name` as required, and the member is supplied."""
    def build(m):
        m[name] = b"x"
        env = _env_of(m)
        env["required_members"] = [name]
        m[ENVELOPE] = _canon(env)
        return _reseal(m)
    return build


def _require_absent(name):
    """Envelope names `name` as required but the member is not in the package."""
    def build(m):
        env = _env_of(m)
        env["required_members"] = [name]
        m[ENVELOPE] = _canon(env)
        return _reseal(m)
    return build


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
def dest(tmp_path):
    """A second, empty registry: the target of every import."""
    e = tmp_path / "other" / "experiments"
    e.mkdir(parents=True)
    (e / "brains").mkdir()
    return e / "brains"


@pytest.fixture
def pkg_path(tmp_path):
    return tmp_path / "packages"


@pytest.fixture
def good(exp, root, tmp_path):
    """A registered loadable brain, exported. Returns (uid, package path)."""
    uid = _register_plain(exp, root)
    pkg = tmp_path / "good.aipg"
    res = export_brain(root, uid, pkg)
    assert res["status"] == "exported", res
    return uid, pkg


# ------------------------------------------------------------------ round trip and identity
def test_round_trip_export_then_import(exp, root, dest, tmp_path):
    uid = _register_plain(exp, root)
    art_path = exp / "rl" / "run_plain" / "ckpt_run_plain.json"
    man_path = root / "manifests" / f"{uid}.json"
    src_art, src_man = art_path.read_bytes(), man_path.read_bytes()
    pkg = tmp_path / "brain.aipg"

    ex = export_brain(root, uid, pkg)
    assert ex["status"] == "exported", ex
    pkg_sha = _sha(pkg.read_bytes())

    res = import_brain(dest, pkg)
    assert res["status"] == "imported", res
    assert res["brain_uid"] == uid and res["identity_sha256"] == ex["identity_sha256"]

    imp_man = json.loads((dest / "manifests" / f"{uid}.json").read_text(encoding="utf-8"))
    src = json.loads(src_man)
    assert imp_man["lineage"] == src["lineage"]                      # provenance preserved
    assert imp_man["identity_sha256"] == src["identity_sha256"]
    assert imp_man["contract"] == src["contract"]
    assert imp_man["imported_from"]["package_sha256"] == pkg_sha
    assert imp_man["imported_from"]["original_artefact_path"] == "rl/run_plain/ckpt_run_plain.json"
    assert imp_man["imported_from"]["original_manifest_sha256"] == src["content_sha256"]

    # the payload is the original bytes, byte for byte
    assert (dest.parent / "brains" / "imported" / uid / "ckpt.json").read_bytes() == src_art
    rec = next(r for r in BrainRegistry(dest).scan() if r["brain_uid"] == uid)
    assert rec["status"] == "ok"
    loaded = load_brain(dest, uid)
    assert loaded["status"] == "loaded" and loaded["contract_check"] == "registered_contract"

    # source immutability: the original registry and the package are untouched
    assert art_path.read_bytes() == src_art
    assert man_path.read_bytes() == src_man
    assert _sha(pkg.read_bytes()) == pkg_sha


def test_export_is_deterministic(exp, root, tmp_path):
    uid = _register_plain(exp, root)
    a, b = tmp_path / "a.aipg", tmp_path / "b.aipg"
    assert export_brain(root, uid, a)["status"] == "exported"
    assert export_brain(root, uid, b)["status"] == "exported"
    assert a.read_bytes() == b.read_bytes()


def test_package_layout_and_envelope(good):
    uid, pkg = good
    with zipfile.ZipFile(pkg) as z:
        assert z.namelist() == [n for n in MEMBER_ORDER if n in z.namelist()]
        assert set(z.namelist()) == {"aipg.json", "SHA256SUMS", "manifest.json", "contract.json",
                                     "compatibility.json", "lineage.json", "training.json", PAYLOAD}
    members = _unpack(pkg)
    env = _env_of(members)
    assert env["format"] == "aipg/1" and env["brain_uid"] == uid
    assert env["brain_type"] == "rl_checkpoint" and env["payload_kind"] == "rl_checkpoint/1"
    assert env["optimizer_state"] == "absent" and env["export_mode"] == "loadable"
    assert env["required_members"] == ["manifest.json", "contract.json", "compatibility.json",
                                       "lineage.json", "training.json", "payload/ckpt.json"]
    listed = dict(line.split("  ", 1)[::-1] for line in members[SUMS].decode().splitlines())
    assert set(listed) == set(members) - {ENVELOPE, SUMS}
    assert env["sums_sha256"] == _sha(members[SUMS])


# ------------------------------------------------------------------ optimiser state (design §4.6, D4)
def test_default_export_refuses_optimiser_state_and_resumable_includes_it(exp, root, dest, tmp_path):
    make_rl(exp, _env(), run="run_src")                       # carries optimiser state
    uid = register_brain(root, "rl/run_src/ckpt_final.json", brain_type="rl_checkpoint",
                         brain_id="src_rl")["brain_uid"]
    pkg = tmp_path / "loadable.aipg"
    res = export_brain(root, uid, pkg)
    assert res["status"] == "refused" and res["rule"] == "R_OPTIMIZER_STATE"
    assert not pkg.exists()

    rpkg = tmp_path / "resumable.aipg"
    res = export_brain(root, uid, rpkg, resumable=True)
    assert res["status"] == "exported" and res["optimizer_state"] == "included"
    assert _env_of(_unpack(rpkg))["export_mode"] == "resumable"
    imp = import_brain(dest, rpkg)
    assert imp["status"] == "imported", imp


# ------------------------------------------------------------------ UID and identity handling
def test_import_is_idempotent_and_refuses_nothing_on_repeat(exp, root, dest, good):
    uid, pkg = good
    first = import_brain(dest, pkg)
    assert first["status"] == "imported", first
    second = import_brain(dest, pkg)
    assert second["status"] == "unchanged" and second["written"] == []
    assert len(list((dest / "manifests").glob("*.json"))) == 1


def test_import_into_the_source_registry_is_a_no_op(root, good):
    uid, pkg = good
    before = sorted(p.name for p in root.rglob("*"))
    res = import_brain(root, pkg)
    assert res["status"] == "unchanged", res
    assert sorted(p.name for p in root.rglob("*")) == before


def test_same_uid_with_different_content_is_refused(exp, root, dest, tmp_path):
    uid_a = _register_plain(exp, root, seed=7, run="run_a", brain_id="brain_a")
    assert import_brain(dest, _export(root, uid_a, tmp_path / "a.aipg"))["status"] == "imported"
    before = (dest / "manifests" / f"{uid_a}.json").read_bytes()

    uid_b = _register_plain(exp, root, seed=8, run="run_b", brain_id="brain_b")
    members = _unpack(_export(root, uid_b, tmp_path / "b.aipg"))
    man = json.loads(members[MANIFEST])
    man["brain_uid"] = uid_a
    members[MANIFEST] = _seal_manifest(man)
    env = _env_of(members)
    env["brain_uid"] = uid_a
    members[ENVELOPE] = _canon(env)
    forged = tmp_path / "forged.aipg"
    forged.write_bytes(_reseal(members))

    res = import_brain(dest, forged)
    assert res["status"] == "refused" and res["rule"] == "R_UID_CONFLICT", res
    assert (dest / "manifests" / f"{uid_a}.json").read_bytes() == before


def test_same_identity_under_another_uid_is_refused(exp, root, dest, tmp_path):
    uid_a = _register_plain(exp, root)
    assert import_brain(dest, _export(root, uid_a, tmp_path / "a.aipg"))["status"] == "imported"

    members = _unpack(_export(root, uid_a, tmp_path / "again.aipg"))
    other = str(uuid.uuid4())
    man = json.loads(members[MANIFEST])
    man["brain_uid"] = other
    members[MANIFEST] = _seal_manifest(man)
    env = _env_of(members)
    env["brain_uid"] = other
    members[ENVELOPE] = _canon(env)
    forged = tmp_path / "dup.aipg"
    forged.write_bytes(_reseal(members))

    res = import_brain(dest, forged)
    assert res["status"] == "refused" and res["rule"] == "R_DUPLICATE_IDENTITY", res
    assert res["existing_brain_uid"] == uid_a
    assert not (dest / "manifests" / f"{other}.json").exists()


# ------------------------------------------------------------------ malformed packages
def _set_env(key, value):
    def build(m):
        env = _env_of(m)
        env[key] = value
        m[ENVELOPE] = _canon(env)
        return _reseal(m)
    return build


def _drop_env(key):
    def build(m):
        env = _env_of(m)
        env.pop(key)
        m[ENVELOPE] = _canon(env)
        return _reseal(m)
    return build


def _drop_member(name):
    def build(m):
        m.pop(name)
        return _reseal(m)
    return build


def _add_member(name, data):
    def build(m):
        m[name] = data
        return _reseal(m)
    return build


MALFORMED = [
    ("not_a_zip", lambda m: b"this is not a zip file", "R_PACKAGE_UNREADABLE"),
    ("missing_manifest", _drop_member(MANIFEST), "R_PACKAGE_STRUCTURE"),
    ("missing_payload", _drop_member(PAYLOAD), "R_PACKAGE_STRUCTURE"),
    ("unknown_required_member", _require("extras/notes.txt"), "R_UNKNOWN_REQUIRED_MEMBER"),
    ("required_member_absent", _require_absent("payload/model.json"), "R_PACKAGE_STRUCTURE"),
    ("stray_payload_member", _add_member("payload/extra.bin", b"x"), "R_PACKAGE_STRUCTURE"),
    ("unsafe_optional_name", _add_member("bad name.txt", b"x"), "R_PACKAGE_STRUCTURE"),
    ("required_not_a_list", _set_env("required_members", "training.json"), "R_PACKAGE_METADATA"),
    ("wrong_major_version", _set_env("format", "aipg/2"), "R_PACKAGE_VERSION"),
    ("unknown_brain_type", _set_env("brain_type", "widget"), "R_UNSUPPORTED_TYPE"),
    ("ml_brain_type", _set_env("brain_type", "ml_model"), "R_UNSUPPORTED_TYPE"),
    ("missing_envelope_key", _drop_env("brain_uid"), "R_PACKAGE_METADATA"),
    ("bad_optimizer_value", _set_env("optimizer_state", "maybe"), "R_PACKAGE_METADATA"),
    ("bad_uid", _set_env("brain_uid", "not-a-uuid"), "R_PACKAGE_METADATA"),
]


@pytest.mark.parametrize("label,build,rule", MALFORMED, ids=[m[0] for m in MALFORMED])
def test_malformed_packages_are_refused_before_any_write(good, dest, pkg_path, label, build, rule):
    _, pkg = good
    data = build(_unpack(pkg)) if label != "not_a_zip" else build(None)
    bad = pkg_path / f"{label}.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(data)
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == rule, res
    assert res["written"] == []
    assert not (dest / "manifests").exists() or not any((dest / "manifests").iterdir())
    assert not (dest / "imported").exists()


def test_envelope_that_is_not_json_is_refused(good, dest, pkg_path):
    _, pkg = good
    members = _unpack(pkg)
    members[ENVELOPE] = b"{not json"
    bad = pkg_path / "badjson.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(_zip_raw(members))
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == "R_PACKAGE_METADATA", res


def test_ml_brain_cannot_be_imported_and_nothing_is_written(exp, root, dest, tmp_path):
    make_ml(exp)
    uid = register_brain(root, "ml/models/researcher/net/v1.json", brain_type="ml_model",
                         brain_id="net_ml")["brain_uid"]
    pkg = tmp_path / "ml.aipg"
    assert export_brain(root, uid, pkg)["status"] == "exported"
    res = import_brain(dest, pkg)
    assert res["status"] == "refused" and res["rule"] == "R_UNSUPPORTED_TYPE", res
    assert not (dest / "manifests").exists() or not any((dest / "manifests").iterdir())


# ------------------------------------------------------------------ integrity
def test_payload_changed_without_resealing_fails_the_sums(good, dest, pkg_path):
    _, pkg = good
    members = _unpack(pkg)
    members[PAYLOAD] = members[PAYLOAD] + b" "
    bad = pkg_path / "tampered.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(_zip_raw(members))
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == "R_PACKAGE_INTEGRITY", res


def test_envelope_sums_hash_mismatch_is_refused(good, dest, pkg_path):
    _, pkg = good
    members = _unpack(pkg)
    env = _env_of(members)
    env["sums_sha256"] = "0" * 64
    members[ENVELOPE] = _canon(env)
    bad = pkg_path / "sums.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(_zip_raw(members))
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == "R_PACKAGE_INTEGRITY", res


def test_manifest_seal_broken_is_refused(good, dest, pkg_path):
    _, pkg = good
    members = _unpack(pkg)
    man = json.loads(members[MANIFEST])
    man["brain_id"] = "renamed"                       # content_sha256 left stale
    members[MANIFEST] = _canon(man)
    bad = pkg_path / "seal.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(_reseal(members))
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == "R_PACKAGE_INTEGRITY", res


def test_sidecar_that_differs_from_the_manifest_is_refused(good, dest, pkg_path):
    _, pkg = good
    members = _unpack(pkg)
    members["contract.json"] = _canon({"observation": {}, "action": {}, "obs_dim": 1, "action_dim": 1})
    bad = pkg_path / "sidecar.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(_reseal(members))
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == "R_PACKAGE_INTEGRITY", res


def test_internally_tampered_payload_with_consistent_outer_hashes_is_refused(good, dest, pkg_path):
    """The outer hashes all agree with the altered payload, so only the native seal can catch it."""
    _, pkg = good
    members = _unpack(pkg)
    body = json.loads(members[PAYLOAD])
    body["meta"]["seed"] = 999                        # content_sha256 inside the payload is now stale
    new = (json.dumps(body, indent=2, sort_keys=True) + "\n").encode("utf-8")
    members[PAYLOAD] = new
    man = json.loads(members[MANIFEST])
    man["artefact"]["file_sha256"] = _sha(new)
    man["identity_sha256"] = seal({"brain_type": "rl_checkpoint", "artefact_sha256": _sha(new),
                                   "contract_sha256": man["contract_sha256"]})
    members[MANIFEST] = _seal_manifest(man)
    env = _env_of(members)
    env["identity_sha256"] = man["identity_sha256"]
    members[ENVELOPE] = _canon(env)
    bad = pkg_path / "inner.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(_reseal(members))
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == "R_PACKAGE_INTEGRITY", res
    assert "internal content" in res["message"]
    assert not (dest / "imported").exists()


# ------------------------------------------------------------------ path safety
def _zip_entries(entries) -> bytes:
    """Entries as (name, data, external_attr). Used to plant unsafe names and link entries."""
    import io
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data, attr in entries:
            info = zipfile.ZipInfo(name)
            info.external_attr = attr
            z.writestr(info, data)
    return buf.getvalue()


UNSAFE = [
    ("parent_traversal", "../evil.json", b"{}", 0o100644 << 16),
    ("deep_traversal", "payload/../../evil.json", b"{}", 0o100644 << 16),
    ("absolute", "/evil.json", b"{}", 0o100644 << 16),
    ("symlink_member", "payload/link.json", b"../../secret", 0o120777 << 16),
    ("directory_entry", "payload/", b"", 0o040755 << 16),
]


@pytest.mark.parametrize("label,name,data,attr", UNSAFE, ids=[u[0] for u in UNSAFE])
def test_unsafe_member_paths_are_refused_and_nothing_is_extracted(good, dest, tmp_path, label, name, data, attr):
    _, pkg = good
    members = _unpack(pkg)
    entries = [(n, d, 0o100644 << 16) for n, d in members.items()] + [(name, data, attr)]
    bad = tmp_path / f"{label}.aipg"
    bad.write_bytes(_zip_entries(entries))
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == "R_PACKAGE_STRUCTURE", res
    assert not (tmp_path / "evil.json").exists()
    assert not (dest.parent / "evil.json").exists()
    assert not (dest / "imported").exists()


# ------------------------------------------------------------------ failure cleanup and conflicts
def test_brain_id_taken_writes_nothing(exp, root, dest, good):
    uid, pkg = good
    make_plain_rl(dest.parent, _env(), run="run_x", name="ckpt_x.json", seed=9)
    register_brain(dest, "rl/run_x/ckpt_x.json", brain_type="rl_checkpoint", brain_id="plain_rl")
    before = sorted(p.name for p in dest.rglob("*"))
    res = import_brain(dest, pkg)
    assert res["status"] == "refused" and res["rule"] == "R_BRAIN_ID_TAKEN", res
    assert sorted(p.name for p in dest.rglob("*")) == before
    assert not (dest / f"{uid}.json").exists()
    assert not (dest / "imported").exists()


def test_existing_artefact_with_other_bytes_is_never_overwritten(dest, good):
    uid, pkg = good
    target = dest / "imported" / uid / "ckpt.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"someone else's file")
    res = import_brain(dest, pkg)
    assert res["status"] == "refused" and res["rule"] == "R_ARTEFACT_CONFLICT", res
    assert target.read_bytes() == b"someone else's file"
    assert not (dest / "manifests" / f"{uid}.json").exists()


def test_no_staging_debris_after_import_or_refusal(good, dest, pkg_path):
    uid, pkg = good
    assert import_brain(dest, pkg)["status"] == "imported"
    staging = dest / "staging"
    assert not staging.exists() or not any(staging.glob("import-*"))
    bad = pkg_path / "junk.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"junk")
    assert import_brain(dest, bad)["status"] == "refused"
    assert not staging.exists() or not any(staging.glob("import-*"))


def test_missing_package_is_refused(dest, tmp_path):
    res = import_brain(dest, tmp_path / "nope.aipg")
    assert res["status"] == "refused" and res["rule"] == "R_BAD_INPUT"


# ------------------------------------------------------------------ export refusals
def _export(root, uid, out, **kw):
    res = export_brain(root, uid, out, **kw)
    assert res["status"] == "exported", res
    return out


def test_export_refusals(exp, root, tmp_path):
    uid = _register_plain(exp, root)
    assert export_brain(root, "not-a-uuid", tmp_path / "x.aipg")["rule"] == "R_INVALID_UID"
    assert export_brain(root, str(uuid.uuid4()), tmp_path / "x.aipg")["rule"] == "R_UNKNOWN_UID"
    assert export_brain(root, uid, root / "inside.aipg")["rule"] == "R_BAD_OUTPUT"
    assert not (root / "inside.aipg").exists()
    assert export_brain(root, uid, tmp_path / "x.zip")["rule"] == "R_BAD_OUTPUT"
    existing = tmp_path / "exists.aipg"
    existing.write_bytes(b"keep me")
    res = export_brain(root, uid, existing)
    assert res["rule"] == "R_BAD_OUTPUT" and existing.read_bytes() == b"keep me"


# ------------------------------------------------------------------ optional members (design Part 4.4)
def test_unknown_optional_members_are_accepted_and_reported(good, dest):
    uid, pkg = good
    members = _unpack(pkg)
    members["notes/readme.txt"] = b"a note from the exporter"
    members["evaluations/e1.json"] = b'{"score": 1}'
    ok = pkg.with_name("optional.aipg")
    ok.write_bytes(_reseal(members))
    res = import_brain(dest, ok)
    assert res["status"] == "imported", res
    assert res["ignored_optional_members"] == ["evaluations/e1.json", "notes/readme.txt"]
    assert not (dest / "notes").exists()                 # reported, never stored


def test_unlisted_optional_member_is_refused_by_the_sums(good, dest, pkg_path):
    _, pkg = good
    members = _unpack(pkg)
    members["notes/readme.txt"] = b"x"                    # added without updating SHA256SUMS
    bad = pkg_path / "unlisted.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(_zip_raw(members))
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == "R_PACKAGE_INTEGRITY", res


def test_case_insensitive_duplicate_names_are_refused(good, dest, pkg_path):
    _, pkg = good
    members = _unpack(pkg)
    members["MANIFEST.json"] = members["manifest.json"]
    bad = pkg_path / "casedup.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(_zip_raw(members))
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == "R_PACKAGE_STRUCTURE", res


# ------------------------------------------------------------------ size limits on decompressed data
def _lie_about_size(data: bytes, name: str, declared: int) -> bytes:
    """Rewrite the central-directory uncompressed size of `name` to `declared`. The bytes that
    actually decompress are unchanged, so the header now lies."""
    buf = bytearray(data)
    idx = buf.find(b"PK\x01\x02")
    hit = 0
    while idx != -1:
        name_len = struct.unpack("<H", buf[idx + 28:idx + 30])[0]
        if bytes(buf[idx + 46:idx + 46 + name_len]).decode("utf-8") == name:
            buf[idx + 24:idx + 28] = struct.pack("<I", declared)
            hit += 1
        idx = buf.find(b"PK\x01\x02", idx + 1)
    assert hit == 1
    return bytes(buf)


def test_header_that_lies_about_size_cannot_exceed_the_member_limit(good, dest, pkg_path, monkeypatch):
    _, pkg = good
    members = _unpack(pkg)
    members["notes/big.bin"] = b"\0" * (2 * 2 ** 20)     # 2 MiB of real data, compresses to almost nothing
    raw = _reseal(members)
    lying = _lie_about_size(raw, "notes/big.bin", 16)    # the header claims 16 bytes
    with zipfile.ZipFile(__import__("io").BytesIO(lying)) as z:
        assert z.getinfo("notes/big.bin").file_size == 16
    monkeypatch.setattr(aipg_mod, "MAX_MEMBER_BYTES", 512 * 2 ** 10)
    bad = pkg_path / "lying.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(lying)
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == "R_PACKAGE_INTEGRITY", res
    assert not (dest / "staging").exists() or not any((dest / "staging").iterdir())
    assert not (dest / "manifests").exists() or not any((dest / "manifests").iterdir())


def test_total_decompressed_size_limit_applies_to_the_whole_package(good, dest, pkg_path, monkeypatch):
    _, pkg = good
    members = _unpack(pkg)
    total = sum(len(v) for v in members.values())
    members["notes/bulk.bin"] = b"\0" * 5000             # honest header, small compressed size
    bad = pkg_path / "bulk.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(_reseal(members))
    monkeypatch.setattr(aipg_mod, "MAX_PACKAGE_BYTES", total + 1000)
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == "R_PACKAGE_STRUCTURE", res
    assert "permitted size" in res["message"]


def test_package_within_the_limits_still_imports(good, dest, monkeypatch):
    _, pkg = good
    members = _unpack(pkg)
    total = sum(len(v) for v in members.values())
    monkeypatch.setattr(aipg_mod, "MAX_PACKAGE_BYTES", total + 10_000)
    assert import_brain(dest, pkg)["status"] == "imported"


def test_header_that_understates_a_member_within_the_limit_is_refused(good, dest, pkg_path):
    _, pkg = good
    members = _unpack(pkg)
    members["notes/small.bin"] = b"\1" * 1000
    lying = _lie_about_size(_reseal(members), "notes/small.bin", 16)
    bad = pkg_path / "understated.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(lying)
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == "R_PACKAGE_INTEGRITY", res


# ------------------------------------------------------------------ streaming destinations and memory
def test_each_member_streams_to_the_right_destination(good, dest, monkeypatch):
    """Metadata is buffered (bounded), the payload goes to the staging file, optional members are
    hashed and discarded. Nothing else is held."""
    _, pkg = good
    members = _unpack(pkg)
    members["notes/bulk.bin"] = b"\2" * (2 * 2 ** 20)
    p = pkg.with_name("streamed.aipg")
    p.write_bytes(_reseal(members))
    seen = {}
    original = aipg_mod._copy_bounded

    def spy(z, info, limit, dest_fh, what):
        seen[info.filename] = dest_fh
        return original(z, info, limit, dest_fh, what)

    monkeypatch.setattr(aipg_mod, "_copy_bounded", spy)
    res = import_brain(dest, p)
    assert res["status"] == "imported", res
    assert seen["notes/bulk.bin"] is None                             # discarded
    assert hasattr(seen["payload/ckpt.json"], "write")                # staged to disk
    assert hasattr(seen["manifest.json"], "getvalue")                 # buffered, bounded
    assert res["ignored_optional_members"] == ["notes/bulk.bin"]


def test_payload_is_staged_during_registration_and_removed_afterwards(good, dest, monkeypatch):
    _, pkg = good
    seen = {}
    original = aipg_mod._register_import

    def spy(root, staged, parts, verified, package_sha):
        seen["path"] = staged
        seen["existed"] = staged.exists()
        return original(root, staged, parts, verified, package_sha)

    monkeypatch.setattr(aipg_mod, "_register_import", spy)
    assert import_brain(dest, pkg)["status"] == "imported"
    assert seen["existed"] is True
    assert not seen["path"].exists()
    assert not (dest / "staging").exists()


def test_metadata_member_size_limit_is_enforced(good, dest, monkeypatch):
    _, pkg = good
    monkeypatch.setattr(aipg_mod, "MAX_META_BYTES", 64)
    res = import_brain(dest, pkg)
    assert res["status"] == "refused" and res["rule"] == "R_PACKAGE_STRUCTURE", res
    assert "exceeds the permitted size" in res["message"]
    assert not (dest / "staging").exists()


# ------------------------------------------------------------------ cleanup on failure
def test_failed_verification_leaves_no_staging(good, dest, pkg_path):
    _, pkg = good
    members = _unpack(pkg)
    members[aipg_mod.PAYLOAD_MEMBER["rl_checkpoint"]] += b" "
    bad = pkg_path / "cleanup.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(_zip_raw(members))
    assert import_brain(dest, bad)["status"] == "refused"
    assert not (dest / "staging").exists()
    assert not (dest / "imported").exists()


def test_failed_native_check_leaves_no_staging(good, dest, monkeypatch):
    _, pkg = good

    def refuse(parts, staged):
        raise aipg_mod._Refuse("R_NATIVE_LOAD", "simulated native refusal")

    monkeypatch.setattr(aipg_mod, "_verify_payload", refuse)
    res = import_brain(dest, pkg)
    assert res["status"] == "refused" and res["rule"] == "R_NATIVE_LOAD", res
    assert not (dest / "staging").exists()
    assert not (dest / "manifests").exists() or not any((dest / "manifests").iterdir())


def test_artefact_conflict_leaves_no_staging_and_keeps_the_other_file(good, dest):
    uid, pkg = good
    target = dest / "imported" / uid / "ckpt.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"other")
    assert import_brain(dest, pkg)["rule"] == "R_ARTEFACT_CONFLICT"
    assert target.read_bytes() == b"other"
    assert not (dest / "staging").exists()


def test_exception_during_registration_is_cleaned_up(good, dest, monkeypatch):
    uid, pkg = good

    def explode(*args, **kwargs):
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(aipg_mod, "_publish", explode)
    res = import_brain(dest, pkg)
    assert res["status"] == "refused" and res["rule"] == "R_IMPORT_FAILED", res
    assert not (dest / "imported" / uid).exists()
    assert not (dest / "staging").exists()


# ------------------------------------------------------------------ required members
def test_required_members_declared_for_an_ml_model(exp, root, tmp_path):
    make_ml(exp)
    uid = register_brain(root, "ml/models/researcher/net/v1.json", brain_type="ml_model",
                         brain_id="net_ml")["brain_uid"]
    pkg = tmp_path / "ml.aipg"
    assert export_brain(root, uid, pkg)["status"] == "exported"
    env = _env_of(_unpack(pkg))
    assert env["required_members"] == ["manifest.json", "contract.json", "compatibility.json",
                                       "lineage.json", "training.json", "payload/model.json"]


def test_legacy_package_without_required_members_still_imports(good, dest, pkg_path):
    _, pkg = good
    members = _unpack(pkg)
    env = _env_of(members)
    env.pop("required_members")
    members[ENVELOPE] = _canon(env)
    legacy = pkg_path / "legacy.aipg"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_bytes(_reseal(members))
    res = import_brain(dest, legacy)
    assert res["status"] == "imported", res


def test_a_required_member_must_be_understood_even_when_optional_ones_are_allowed(good, dest, pkg_path):
    _, pkg = good
    members = _unpack(pkg)
    members["notes/readme.txt"] = b"optional, understood as optional"   # tolerated
    env = _env_of(members)
    env["required_members"] = ["notes/readme.txt"]                       # but now required: refused
    members[ENVELOPE] = _canon(env)
    bad = pkg_path / "requires_optional.aipg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(_reseal(members))
    res = import_brain(dest, bad)
    assert res["status"] == "refused" and res["rule"] == "R_UNKNOWN_REQUIRED_MEMBER", res


# ------------------------------------------------------------------ round-trip compatibility
def test_export_import_export_keeps_the_payload_and_identity(good, dest, tmp_path):
    uid, pkg = good
    original = _unpack(pkg)
    assert import_brain(dest, pkg)["status"] == "imported"
    again = tmp_path / "again.aipg"
    res = export_brain(dest, uid, again)
    assert res["status"] == "exported", res
    rebuilt = _unpack(again)
    payload = aipg_mod.PAYLOAD_MEMBER["rl_checkpoint"]
    assert rebuilt[payload] == original[payload]
    assert _env_of(rebuilt)["identity_sha256"] == _env_of(original)["identity_sha256"]
    assert _env_of(rebuilt)["required_members"] == _env_of(original)["required_members"]
    assert json.loads(rebuilt["lineage.json"]) == json.loads(original["lineage.json"])


def test_zipinfo_file_size_is_never_assigned_by_the_reader():
    import re
    source = Path(aipg_mod.__file__).read_text(encoding="utf-8")
    assert not re.search(r"\.file_size\s*=[^=]", source)
