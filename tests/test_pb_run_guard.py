"""M-B6.0: the script-mode run guard (scripts/pb_run_guard.py), exercised in a SEPARATE Python process because an
audit hook cannot be removed once installed. No env, no MuJoCo model, no training."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CHILD = r'''
import json, sqlite3, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + "/scripts")
import pb_run_guard
g = pb_run_guard.install(sys.argv[2])
res = {}
def attempt(name, fn):
    try:
        fn(); res[name] = "allowed"
    except PermissionError:
        res[name] = "refused"
allowed, outside = Path(sys.argv[2]), Path(sys.argv[3])
attempt("write_inside", lambda: (allowed / "ok.txt").write_text("x"))
attempt("mkdir_inside", lambda: (allowed / "sub").mkdir())
attempt("write_outside", lambda: (outside / "bad.txt").write_text("x"))
attempt("append_outside", lambda: open(outside / "bad2.txt", "a").close())
attempt("read_outside", lambda: open(sys.argv[4]).read())
attempt("mkdir_outside", lambda: (outside / "badsub").mkdir())
attempt("sqlite", lambda: sqlite3.connect(":memory:"))
import torch
p = torch.zeros(2, requires_grad=True)
attempt("backward", lambda: p.sum().backward())
attempt("optimizer_step", lambda: torch.optim.Adam([p]).step())
from playground.rl.checkpoint import save_checkpoint
attempt("save_checkpoint", lambda: save_checkpoint(str(allowed / "c.json"), actor=None, critic=None))
res["dont_write_bytecode"] = sys.dont_write_bytecode
res["trips"] = len(g.trips); res["trip_list"] = g.trips
print(json.dumps(res))
'''


def test_run_guard_in_child_process(tmp_path):
    allowed, outside = tmp_path / "allowed", tmp_path / "outside"
    allowed.mkdir(); outside.mkdir()
    readable = outside / "readable.txt"
    readable.write_text("r")
    proc = subprocess.run([sys.executable, "-c", CHILD, str(ROOT), str(allowed), str(outside), str(readable)],
                          check=False, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["write_inside"] == "allowed" and res["mkdir_inside"] == "allowed" and res["read_outside"] == "allowed"
    for k in ("write_outside", "append_outside", "mkdir_outside", "sqlite", "backward", "optimizer_step",
              "save_checkpoint"):
        assert res[k] == "refused", k
    assert res["dont_write_bytecode"] is True
    # Every refusal is recorded, including ones library code swallows: building a torch optimiser tries to create
    # torch's compiler cache folder outside the allowed root, which is refused too (a recorded trip fails a run).
    assert res["trips"] >= 7 and all(t.startswith(("write outside", "os.mkdir outside", "sqlite3", "torch.",
                                                    "save_checkpoint")) for t in res["trip_list"])
    assert not (outside / "bad.txt").exists() and not (allowed / "c.json").exists()
