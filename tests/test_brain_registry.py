"""Read-only brain registry (milestone 1). Synthetic fixtures in tmp_path only:
no real experiments, checkpoints, baselines or databases are read or written."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from playground.brains import (BrainRegistry, default_root, INDEX_FORMAT, MANIFEST_FORMAT,
                               STATUS_OK, STATUS_MISSING, STATUS_MISMATCH, STATUS_INVALID,
                               STATUS_UNSUPPORTED, STATUS_UNKNOWN_TYPE)
from playground.ml.registry import _hash as ml_hash
from playground.rl.checkpoint import FORMAT as RL_FORMAT, _hash as rl_hash


# ----------------------------------------------------------------- fixtures
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding="utf-8")


@pytest.fixture
def exp(tmp_path):
    """A synthetic <experiments>/ tree: brains/ plus an rl/ and ml/ store with one brain each."""
    root = tmp_path / "experiments"
    (root / "brains").mkdir(parents=True)
    # RL checkpoint in its native format
    rl_body = {"format": RL_FORMAT, "meta": {"seed": 1}, "actor": {"w": [1.0, 2.0]}}
    rl_body["content_sha256"] = rl_hash(rl_body)
    _write_json(root / "rl" / "run_a" / "ckpt_final.json", rl_body)
    # ML model in its native format
    ml_body = {"owner": "researcher", "version": 1, "spec": {"name": "net"}, "metrics": {"x": 1}}
    ml_body["content_sha256"] = ml_hash(ml_body)
    _write_json(root / "ml" / "models" / "researcher" / "net" / "v1.json", ml_body)
    return root


def _manifest(exp: Path, brain_id: str, brain_type: str, rel: str, *, file_sha: str | None = None,
              **extra) -> dict:
    body = {"format": MANIFEST_FORMAT, "brain_id": brain_id, "brain_type": brain_type,
            "version": 1, "created_at": 1.0,
            "artefact": {"path": rel, "file_sha256": file_sha or _sha(exp / rel)}, **extra}
    body["content_sha256"] = rl_hash(body)
    return body


def _register(exp: Path, body: dict) -> Path:
    p = exp / "brains" / "manifests" / f"{body['brain_id']}.json"
    _write_json(p, body)
    return p


@pytest.fixture
def reg(exp):
    _register(exp, _manifest(exp, "rl_a", "rl_checkpoint", "rl/run_a/ckpt_final.json"))
    _register(exp, _manifest(exp, "ml_net", "ml_model", "ml/models/researcher/net/v1.json"))
    return BrainRegistry(exp / "brains")


def _by_id(records):
    return {r["brain_id"]: r for r in records}


# ----------------------------------------------------------------- discovery and verification
def test_discovers_and_verifies_valid_rl_and_ml_brains(reg):
    got = _by_id(reg.scan())
    assert got["rl_a"]["status"] == STATUS_OK and got["rl_a"]["usable"] is True
    assert got["ml_net"]["status"] == STATUS_OK and got["ml_net"]["usable"] is True
    assert got["rl_a"]["brain_type"] == "rl_checkpoint"
    assert got["ml_net"]["artefact_exists"] is True


def test_missing_artefact_is_reported_not_raised(exp):
    body = _manifest(exp, "gone", "rl_checkpoint", "rl/run_a/ckpt_final.json")
    body["artefact"]["path"] = "rl/run_a/does_not_exist.json"
    body["content_sha256"] = rl_hash({k: v for k, v in body.items() if k != "content_sha256"})
    _register(exp, body)
    rec = BrainRegistry(exp / "brains").get("gone")
    assert rec["status"] == STATUS_MISSING
    assert rec["artefact_exists"] is False and rec["usable"] is False


def test_tampered_artefact_bytes_are_a_mismatch(reg, exp):
    art = exp / "rl" / "run_a" / "ckpt_final.json"
    art.write_text(art.read_text(encoding="utf-8").replace("1.0", "9.0"), encoding="utf-8")
    rec = reg.get("rl_a")
    assert rec["status"] == STATUS_MISMATCH and "file bytes differ" in rec["message"]


def test_internal_hash_break_with_matching_file_hash_is_a_mismatch(exp):
    # the file hash in the manifest matches the file, but the checkpoint's own seal is broken
    bad = {"format": RL_FORMAT, "actor": {"w": [1.0]}, "content_sha256": "0" * 64}
    _write_json(exp / "rl" / "run_b" / "ckpt.json", bad)
    _register(exp, _manifest(exp, "rl_bad_seal", "rl_checkpoint", "rl/run_b/ckpt.json"))
    rec = BrainRegistry(exp / "brains").get("rl_bad_seal")
    assert rec["status"] == STATUS_MISMATCH and "internal content hash" in rec["message"]


def test_edited_manifest_fails_its_own_seal(reg, exp):
    p = exp / "brains" / "manifests" / "rl_a.json"
    body = json.loads(p.read_text(encoding="utf-8"))
    body["brain_type"] = "ml_model"          # edit without re-sealing
    _write_json(p, body)
    rec = reg.get("rl_a")
    assert rec["status"] == STATUS_INVALID and "content hash differs" in rec["message"]


def test_unreadable_and_non_object_manifests_are_invalid(exp):
    d = exp / "brains" / "manifests"
    d.mkdir(parents=True)
    (d / "broken.json").write_text("{not json", encoding="utf-8")
    (d / "listy.json").write_text("[1, 2]", encoding="utf-8")
    recs = _by_id(BrainRegistry(exp / "brains").scan())
    assert recs["broken"]["status"] == STATUS_INVALID
    assert recs["listy"]["status"] == STATUS_INVALID


def test_brain_id_must_match_file_name(exp):
    body = _manifest(exp, "other_name", "rl_checkpoint", "rl/run_a/ckpt_final.json")
    _write_json(exp / "brains" / "manifests" / "renamed.json", body)
    rec = BrainRegistry(exp / "brains").get("renamed")
    assert rec["status"] == STATUS_INVALID and "does not match file name" in rec["message"]


@pytest.mark.parametrize("rel", ["../secret.json", "/etc/passwd", "C:/x/y.json",
                                 "rl\\run_a\\ckpt_final.json", "rl/../../secret.json", ""])
def test_artefact_paths_cannot_escape_the_experiments_tree(exp, rel):
    body = _manifest(exp, "escape", "rl_checkpoint", "rl/run_a/ckpt_final.json")
    body["artefact"]["path"] = rel
    body["content_sha256"] = rl_hash({k: v for k, v in body.items() if k != "content_sha256"})
    _register(exp, body)
    rec = BrainRegistry(exp / "brains").get("escape")
    assert rec["status"] == STATUS_INVALID


def test_ml_artefact_must_live_in_the_ml_store(exp):
    _register(exp, _manifest(exp, "ml_wrong_place", "ml_model", "rl/run_a/ckpt_final.json"))
    rec = BrainRegistry(exp / "brains").get("ml_wrong_place")
    assert rec["status"] == STATUS_INVALID and "ml/models" in rec["message"]


def test_unknown_brain_type_is_preserved_not_corrupted(exp):
    art = exp / "aipg" / "future.aipg"
    art.parent.mkdir(parents=True)
    art.write_bytes(b"opaque future bytes")
    p = _register(exp, _manifest(exp, "future_brain", "aipg", "aipg/future.aipg"))
    before = p.read_bytes()
    rec = BrainRegistry(exp / "brains").get("future_brain")
    assert rec["status"] == STATUS_UNKNOWN_TYPE and rec["usable"] is False
    assert rec["artefact_exists"] is True
    assert p.read_bytes() == before              # manifest untouched


def test_future_manifest_format_is_preserved_unread(exp):
    body = {"format": "brain_manifest/2", "brain_id": "from_the_future", "brain_type": "rl_checkpoint",
            "novel_field": {"x": 1}}
    p = exp / "brains" / "manifests" / "from_the_future.json"
    _write_json(p, body)
    before = p.read_bytes()
    rec = BrainRegistry(exp / "brains").get("from_the_future")
    assert rec["status"] == STATUS_UNSUPPORTED and rec["usable"] is False
    assert p.read_bytes() == before


def test_list_filters_by_status_and_type(reg, exp):
    assert {r["brain_id"] for r in reg.list_brains(brain_type="ml_model")} == {"ml_net"}
    assert {r["brain_id"] for r in reg.list_brains(status=STATUS_OK)} == {"rl_a", "ml_net"}
    assert reg.list_brains(status=STATUS_MISSING) == []


# ----------------------------------------------------------------- read-only guarantees
def _snapshot(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_rebuilding_index_writes_only_index_json(reg, exp):
    before = _snapshot(exp)
    reg.write_index()
    after = _snapshot(exp)
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    assert changed == {"brains/index.json"}, changed


def test_index_is_derived_and_deterministic(reg):
    reg.write_index()
    first = reg.index_path.read_bytes()
    reg.index_path.unlink()                      # the index is disposable: rebuild from manifests
    reg.write_index()
    assert reg.index_path.read_bytes() == first
    idx = json.loads(first)
    assert idx["format"] == INDEX_FORMAT and idx["derived"] is True
    assert idx["counts"] == {STATUS_OK: 2}
    assert [b["brain_id"] for b in idx["brains"]] == ["ml_net", "rl_a"]


def test_index_reports_problems_alongside_healthy_brains(reg, exp):
    (exp / "rl" / "run_a" / "ckpt_final.json").unlink()
    idx = reg.build_index()
    by = {b["brain_id"]: b for b in idx["brains"]}
    assert by["rl_a"]["status"] == STATUS_MISSING
    assert by["ml_net"]["status"] == STATUS_OK
    assert idx["counts"] == {STATUS_MISSING: 1, STATUS_OK: 1}


def test_read_only_never_creates_directories(tmp_path):
    missing = tmp_path / "no_such_experiments" / "brains"
    reg = BrainRegistry(missing)
    assert reg.scan() == [] and reg.get("anything") is None
    assert not missing.exists()


@pytest.mark.parametrize("tag", [None, "rl_checkpoint/2", "rl_checkpoint"])
def test_rl_checkpoint_requires_the_exact_format_tag(exp, tag):
    # sealed correctly, so ONLY the format tag can be what fails
    body = {"actor": {"w": [1.0]}}
    if tag is not None:
        body["format"] = tag
    body["content_sha256"] = rl_hash(body)
    _write_json(exp / "rl" / "run_tag" / "ckpt.json", body)
    _register(exp, _manifest(exp, "rl_tag", "rl_checkpoint", "rl/run_tag/ckpt.json"))
    rec = BrainRegistry(exp / "brains").get("rl_tag")
    assert rec["status"] == STATUS_MISMATCH and rec["usable"] is False
    assert "format" in rec["message"]


def test_rl_checkpoint_with_exact_tag_is_accepted(reg):
    assert reg.get("rl_a")["status"] == STATUS_OK


def test_default_root_is_derived_from_playground_home(tmp_path, monkeypatch):
    """PLAYGROUND_HOME is respected: the root is <home>/experiments/brains, beside the ML store,
    and resolving it creates nothing on disk."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PLAYGROUND_HOME", str(home))
    root = default_root({"database": "experiments/playground.db"})
    assert root == home / "experiments" / "brains"
    assert root.parent / "playground.db" == home / "experiments" / "playground.db"
    assert not root.exists() and not (home / "experiments").exists()


def test_default_root_cfg_root_overrides_environment(tmp_path, monkeypatch):
    env_home, cfg_home = tmp_path / "env", tmp_path / "cfg"
    monkeypatch.setenv("PLAYGROUND_HOME", str(env_home))
    root = default_root({"_root": str(cfg_home), "database": "experiments/playground.db"})
    assert root == cfg_home / "experiments" / "brains"


def test_default_root_falls_back_to_project_root_without_home(monkeypatch):
    from playground.config import PROJECT_ROOT
    monkeypatch.delenv("PLAYGROUND_HOME", raising=False)
    root = default_root({"database": "experiments/playground.db"})
    assert root == PROJECT_ROOT / "experiments" / "brains"


# ----------------------------------------------------------------- review follow-ups
def test_unknown_type_with_missing_artefact_is_missing(exp):
    # the artefact is absent, so the status is missing_artefact even though the type is unknown
    body = _manifest(exp, "future_gone", "aipg", "aipg/absent.aipg", file_sha="0" * 64)
    _register(exp, body)
    rec = BrainRegistry(exp / "brains").get("future_gone")
    assert rec["status"] == STATUS_MISSING and rec["artefact_exists"] is False
    assert rec["usable"] is False


def test_tampered_ml_artefact_is_a_mismatch(reg, exp):
    art = exp / "ml" / "models" / "researcher" / "net" / "v1.json"
    art.write_text(art.read_text(encoding="utf-8").replace('"x": 1', '"x": 2'), encoding="utf-8")
    rec = reg.get("ml_net")
    assert rec["status"] == STATUS_MISMATCH and "file bytes differ" in rec["message"]


def test_broken_ml_internal_hash_is_a_mismatch(exp):
    body = {"owner": "researcher", "version": 1, "spec": {"name": "bad"}, "metrics": {}}
    body["content_sha256"] = "0" * 64                     # sealed wrongly, file hash will match
    rel = "ml/models/researcher/bad/v1.json"
    _write_json(exp / rel, body)
    _register(exp, _manifest(exp, "ml_bad_seal", "ml_model", rel))
    rec = BrainRegistry(exp / "brains").get("ml_bad_seal")
    assert rec["status"] == STATUS_MISMATCH and "internal content hash" in rec["message"]


def test_non_json_rl_artefact_is_a_mismatch(exp):
    (exp / "rl" / "run_text").mkdir(parents=True)
    (exp / "rl" / "run_text" / "ckpt.json").write_text("this is not json", encoding="utf-8")
    _register(exp, _manifest(exp, "rl_text", "rl_checkpoint", "rl/run_text/ckpt.json"))
    rec = BrainRegistry(exp / "brains").get("rl_text")
    assert rec["status"] == STATUS_MISMATCH and "unreadable" in rec["message"]


def test_metadata_is_preserved_in_records_and_index(exp):
    lineage = {"parent_brain_id": "rl_a", "operation": "continue_fork"}
    contract = {"obs_dim": 68, "action_dim": 15, "contract_version": 4}
    compat = {"accepts": ["rl_checkpoint/1"]}
    history = {"total_valid_steps": 1000, "stage": "m7_s1_head"}
    evals = [{"name": "s1_sustained", "mastered": False}]
    _register(exp, _manifest(exp, "rl_full", "rl_checkpoint", "rl/run_a/ckpt_final.json",
                             version=3, created_at=123.5, lineage=lineage, contract=contract,
                             compatibility=compat, training_history=history, evaluations=evals))
    reg = BrainRegistry(exp / "brains")
    rec = reg.get("rl_full")
    assert rec["status"] == STATUS_OK
    assert rec["version"] == 3 and rec["created_at"] == 123.5
    assert rec["lineage"] == lineage
    assert rec["format"] == MANIFEST_FORMAT
    assert rec["contract"] == contract and rec["compatibility"] == compat
    assert rec["training_history"] == history and rec["evaluations"] == evals
    assert rec["manifest_sha256"] == json.loads(
        (exp / "brains" / "manifests" / "rl_full.json").read_text(encoding="utf-8"))["content_sha256"]
    # the same metadata reaches the derived index
    entry = {b["brain_id"]: b for b in reg.build_index()["brains"]}["rl_full"]
    assert entry["lineage"] == lineage and entry["version"] == 3 and entry["evaluations"] == evals


def test_absent_optional_metadata_is_null_not_invented(reg):
    rec = reg.get("rl_a")                      # the plain fixture manifest has no optional fields
    assert rec["version"] == 1 and rec["created_at"] == 1.0
    for k in ("lineage", "contract", "compatibility", "training_history", "evaluations"):
        assert rec[k] is None, k
    assert rec["manifest_sha256"] is not None


def test_registry_import_does_not_need_numpy():
    import subprocess
    import sys
    code = ("import sys; sys.modules['numpy'] = None; "
            "import playground.brains; print('imported-without-numpy')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(Path(__file__).resolve().parent.parent))
    assert out.returncode == 0, out.stderr
    assert "imported-without-numpy" in out.stdout


def test_seal_helpers_share_one_formula():
    from playground.ml.registry import _hash as ml_seal
    sample = {"b": [1, 2], "a": {"z": 1.5}}
    assert ml_seal(sample) == rl_hash(sample)


def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation unavailable on this host: {exc}")


def _dir_link_or_skip(link: Path, target: Path) -> None:
    """A directory link. Tries a symlink first; on Windows without the symlink privilege it
    falls back to a directory junction (`mklink /J`), which needs no special privilege and is
    resolved the same way by Path.resolve()."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        import subprocess
        out = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                             capture_output=True, text=True)
        if out.returncode == 0:
            return
        pytest.skip(f"directory links unavailable on this host: {out.stdout} {out.stderr}".strip())
    pytest.skip("directory symlinks unavailable on this host")


def test_directory_link_inside_the_root_is_allowed(reg, exp):
    _dir_link_or_skip(exp / "rl" / "alias", exp / "rl" / "run_a")   # stays inside experiments/
    _register(exp, _manifest(exp, "rl_alias", "rl_checkpoint", "rl/alias/ckpt_final.json"))
    rec = BrainRegistry(exp / "brains").get("rl_alias")
    assert rec["status"] == STATUS_OK, rec["message"]


def test_directory_symlink_escaping_the_root_is_rejected(exp, tmp_path):
    outside = tmp_path / "outside_root"
    outside.mkdir()
    (outside / "ckpt.json").write_bytes((exp / "rl" / "run_a" / "ckpt_final.json").read_bytes())
    _dir_link_or_skip(exp / "rl" / "escape_dir", outside)
    _register(exp, _manifest(exp, "rl_dir_escape", "rl_checkpoint", "rl/escape_dir/ckpt.json",
                             file_sha=_sha(outside / "ckpt.json")))
    rec = BrainRegistry(exp / "brains").get("rl_dir_escape")
    assert rec["status"] == STATUS_INVALID and "escapes the registry root" in rec["message"]


def test_file_symlink_escaping_the_root_is_rejected(exp, tmp_path):
    outside_file = tmp_path / "secret_checkpoint.json"
    outside_file.write_bytes((exp / "rl" / "run_a" / "ckpt_final.json").read_bytes())
    before = outside_file.read_bytes()
    _symlink_or_skip(exp / "rl" / "run_a" / "link.json", outside_file)
    _register(exp, _manifest(exp, "rl_file_escape", "rl_checkpoint", "rl/run_a/link.json",
                             file_sha=_sha(outside_file)))
    rec = BrainRegistry(exp / "brains").get("rl_file_escape")
    assert rec["status"] == STATUS_INVALID and "escapes the registry root" in rec["message"]
    assert outside_file.read_bytes() == before            # the target was never touched
