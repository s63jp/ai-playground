"""M-B11: gated Phase B Start from the dashboard (owner decision "Gated Start in dashboard", D11 revised for Phase B
only; design: M-B11_DASHBOARD_PB_LAUNCH_DESIGN.md in the Phase B kickoff folder).

The dashboard never trains Phase B in-process. It LAUNCHES the gated CLI route (``scripts/rl_ppo.py train --stages
m7_pb --launch-record <record>``) as a child process: the CLI's own continuation policy accepts the run, consumes
the single-use record before anything is created, and trains with the DEV capability gate.

* ``authorise``: the owner's per-run approval. Writes a fresh single-use launch record (the existing schema and
  folder) after the owner types the run name to confirm. Nothing starts.
* ``start``: checks the record, then spawns the CLI with the ratified M-B10 settings and ``PB_LAUNCH_NONCE`` set to
  the record's nonce in that child's environment ONLY (the flag condition for exactly that run). The code flag
  ``M7_PB_LAUNCH_AUTHORISED`` stays False.
* ``status`` / ``stop``: read the run folder; stop terminates the child (no final checkpoint; every checkpoint and
  gate record stays).

Endpoints: POST /api/pb/authorise, POST /api/pb/start, GET /api/pb/status, POST /api/pb/stop.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = ROOT / "experiments" / "rl"
MAX_STEPS = 2_000_000
RECORD_TTL = timedelta(hours=48)
_NAME = re.compile(r"^pb_[A-Za-z0-9][A-Za-z0-9_.\-]{0,60}$")

# The ratified M-B10 training settings (M-B10.2 ratification, ladder m7_pb v3). The dashboard exposes only the run
# name, the seed and the step cap.
FIXED_ARGS = ("--stages", "m7_pb",
              "--stage-budget", "pb1_left_arm=200000,pb1_right_arm=200000",
              "--gate-recheck", "100000",
              "--hidden", "256,256",
              "--log-std-init", "0.0",
              "--log-std-max-schedule", "0:0.0,1500000:-1.0")


class PBLaunchError(Exception):
    def __init__(self, code: str, message: str, status: int = 409):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def build_command(python: str, run_name: str, record_path: str, steps: int, seed: int | None) -> list[str]:
    cmd = [python, str(ROOT / "scripts" / "rl_ppo.py"), "train", "--name", run_name,
           "--launch-record", str(record_path), "--steps", str(int(steps)), *FIXED_ARGS]
    if seed is not None:
        cmd += ["--seed", str(int(seed))]
    return cmd


class PBLauncher:
    """One dashboard-launched Phase B run at a time. Dependencies are injectable for tests."""

    def __init__(self, *, auth_folder: Path | None = None, run_root: Path | None = None, spawner=None,
                 python: str | None = None, now=None):
        from playground.rl import launch_authorisation as la
        self._la = la
        self.auth_folder = Path(auth_folder or la.DEFAULT_FOLDER)
        self.run_root = Path(run_root or RUN_ROOT)
        self.meta_root = self.run_root / "_pb_dashboard"
        self._spawn = spawner or self._default_spawn
        self._python = python or sys.executable
        self._now = now or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()
        self._proc = None
        self._run: dict | None = None

    # ------------------------------------------------------------------ authorise
    def authorise(self, run_name: str, confirm: str, max_steps: int, seed: int | None = None) -> dict:
        run_name = str(run_name or "").strip()
        if not _NAME.match(run_name):
            raise PBLaunchError("invalid_config", "run name must start with 'pb_' and use letters, digits, _ . -",
                                400)
        if str(confirm or "").strip() != run_name:
            raise PBLaunchError("not_confirmed", "type the run name exactly to confirm the authorisation", 400)
        try:
            steps = int(max_steps)
        except (TypeError, ValueError):
            raise PBLaunchError("invalid_config", "steps must be an integer", 400) from None
        if not 1 <= steps <= MAX_STEPS:
            raise PBLaunchError("invalid_config", f"steps must be between 1 and {MAX_STEPS:,}", 400)
        if (self.run_root / run_name).exists() or (self.meta_root / f"{run_name}.json").exists():
            raise PBLaunchError("name_taken", f"a run named {run_name!r} already exists; choose a new name")
        for p in self.auth_folder.glob("*.json"):
            try:
                if json.loads(p.read_text(encoding="utf-8")).get("run_name") == run_name:
                    raise PBLaunchError("name_taken", f"a launch record for {run_name!r} already exists ({p.name})")
            except (OSError, ValueError):
                continue
        now = self._now().replace(microsecond=0)
        rec = self._la.make_record(
            operation="fresh", run_name=run_name, max_decisions=steps, issued_at=now, expires_at=now + RECORD_TTL,
            approval_ref=(f"M-B11 dashboard owner authorisation {now.isoformat()}: run name typed to confirm; "
                          f"ladder m7_pb, ratified M-B10 settings; seed {seed}"))
        self.auth_folder.mkdir(parents=True, exist_ok=True)
        path = self.auth_folder / f"{rec['nonce']}.json"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0))
        with os.fdopen(fd, "wb") as f:
            f.write(json.dumps(rec, indent=1).encode("utf-8"))
        return {"ok": True, "record_path": str(path), "record": rec}

    # ------------------------------------------------------------------ start
    def start(self, record_path: str, seed: int | None = None) -> dict:
        with self._lock:
            if self._alive():
                raise PBLaunchError("busy", f"run {self._run['run_name']!r} is still training; stop it first")
            p = Path(str(record_path or ""))
            if p.parent.resolve() != self.auth_folder.resolve() or p.suffix != ".json":
                raise PBLaunchError("invalid_config", "the record must be a .json in the authorisation folder", 400)
            launch = self._la.load(p)
            rec = launch.get("record") or {}
            why = self._la.check(launch, ladder_id="m7_pb", operation="fresh", run_name=rec.get("run_name"),
                                 source_checkpoint_sha256=None, now=self._now())
            if why:
                raise PBLaunchError("policy_refused", why)
            run_name = rec["run_name"]
            if (self.run_root / run_name).exists():
                raise PBLaunchError("name_taken", f"a run folder for {run_name!r} already exists")
            cmd = build_command(self._python, run_name, str(p), rec["max_decisions"], seed)
            self.meta_root.mkdir(parents=True, exist_ok=True)
            log_path = self.meta_root / f"{run_name}.log"
            env = dict(os.environ, PB_LAUNCH_NONCE=rec["nonce"], PYTHONIOENCODING="utf-8")
            proc = self._spawn(cmd, env, log_path)
            self._proc = proc
            self._run = {"run_name": run_name, "pid": getattr(proc, "pid", None), "command": cmd,
                         "record_path": str(p), "nonce": rec["nonce"], "max_steps": rec["max_decisions"],
                         "seed": seed, "started_at": self._now().isoformat(), "log": str(log_path)}
            meta = self.meta_root / f"{run_name}.json"
            fd = os.open(meta, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0))
            with os.fdopen(fd, "wb") as f:
                f.write(json.dumps(self._run, indent=1).encode("utf-8"))
            return {"ok": True, "run": dict(self._run)}

    @staticmethod
    def _default_spawn(cmd, env, log_path):
        log = open(log_path, "xb")      # noqa: SIM115 — handed to the child; closed when the parent object goes
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        return subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, creationflags=flags)

    def _alive(self) -> bool:
        if self._proc is not None:
            return self._proc.poll() is None
        return self._reattached_pid() is not None

    def _reattached_pid(self):
        """After a dashboard restart the child keeps training but the handle is gone: treat the latest launch as
        alive when its pid still runs AND its log was written in the last 15 minutes (guards against pid reuse)."""
        name = self._latest_meta_name()
        meta = self._read_meta(name) if name else None
        if not meta or not meta.get("pid"):
            return None
        log = Path(meta.get("log", ""))
        import time as _t
        if not log.exists() or _t.time() - log.stat().st_mtime > 900:
            return None
        return int(meta["pid"]) if _pid_running(int(meta["pid"])) else None

    # ------------------------------------------------------------------ stop
    def stop(self) -> dict:
        with self._lock:
            if not self._alive():
                raise PBLaunchError("not_running", "no dashboard-launched Phase B run is training")
            if self._proc is None:                         # re-attached after a dashboard restart
                pid = self._reattached_pid()
                _pid_terminate(pid)
                return {"ok": True, "run_name": self._latest_meta_name(), "returncode": None, "pid": pid}
            self._proc.terminate()
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            return {"ok": True, "run_name": self._run["run_name"], "returncode": self._proc.poll()}

    # ------------------------------------------------------------------ status
    def status(self, run_name: str | None = None) -> dict:
        run = dict(self._run or {})
        name = run_name or run.get("run_name") or self._latest_meta_name()
        out = {"ok": True, "alive": self._alive(), "returncode": None if self._proc is None else self._proc.poll(),
               "run": run if run.get("run_name") == name else self._read_meta(name), "run_name": name,
               "progress": None, "gates": []}
        if not name:
            return out
        folder = self.run_root / name
        prog = folder / "progress.jsonl"
        if prog.exists():
            last = _last_line(prog)
            if last:
                r = json.loads(last)
                out["progress"] = {k: r.get(k) for k in ("iteration", "total_valid_steps", "stage", "sigma",
                                                         "log_std_ceiling", "mean_return", "roll_falls",
                                                         "roll_episodes", "steps_per_s")}
        gl = folder / "gate_log.jsonl"
        if gl.exists():
            for line in gl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out["gates"].append(_gate_summary(json.loads(line)))
        out["log_tail"] = _tail_text(self.meta_root / f"{name}.log", 8)
        return out

    def _read_meta(self, name):
        p = self.meta_root / f"{name}.json" if name else None
        if p and p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def _latest_meta_name(self):
        if not self.meta_root.exists():
            return None
        metas = sorted(self.meta_root.glob("*.json"), key=lambda p: p.stat().st_mtime)
        return metas[-1].stem if metas else None


def _pid_running(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259   # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def _pid_terminate(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True, check=False)
    else:
        import signal
        os.kill(int(pid), signal.SIGTERM)


def _last_line(p: Path) -> str | None:
    with open(p, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 65536))
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
    return lines[-1].decode("utf-8") if lines else None


def _tail_text(p: Path, n: int) -> list[str]:
    if not p.exists():
        return []
    return p.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]


def _gate_summary(r: dict) -> dict:
    pe = r.get("per_episode") or []

    def med(k):
        vals = sorted(e["metrics"].get(k) for e in pe if e.get("metrics", {}).get(k) is not None)
        return vals[len(vals) // 2] if vals else None

    steps = re.search(r"_(\d{9})\.json$", str(r.get("checkpoint_path", "")))
    return {"steps": int(steps.group(1)) if steps else None, "stage_id": r.get("stage_id"),
            "gate_id": r.get("gate_id"), "status": r.get("status"),
            "passed": sum(bool(e.get("passed")) for e in pe), "episodes": len(pe),
            "falls": sum((e.get("metrics", {}).get("M9_falls_or_terminations") or 0) > 0 for e in pe),
            "m1_max": max((e["metrics"].get("M1_steady_abs_err_max_rad") or 0.0 for e in pe), default=None),
            "m6_median": med("M6_uncommanded_max_abs_dev_rad"),
            "root_median": med("M7_root_xy_displacement_m"),
            "jerk_median": med("M5a_jerk_rms")}


def register_pb_launch_routes(app, cfg: dict | None = None, launcher: PBLauncher | None = None):
    from fastapi.responses import JSONResponse
    pb = launcher or PBLauncher()

    def _call(fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except PBLaunchError as e:
            return JSONResponse(status_code=e.status, content={"ok": False, "error": {"code": e.code,
                                                                                   "message": e.message}})

    @app.post("/api/pb/authorise")
    def pb_authorise(body: dict | None = None):
        b = body or {}
        return _call(pb.authorise, b.get("run_name"), b.get("confirm"), b.get("max_steps", MAX_STEPS),
                     b.get("seed"))

    @app.post("/api/pb/start")
    def pb_start(body: dict | None = None):
        b = body or {}
        return _call(pb.start, b.get("record_path"), b.get("seed"))

    @app.get("/api/pb/status")
    def pb_status(run: str | None = None):
        if run is not None and not _NAME.match(run):
            return JSONResponse(status_code=400, content={"ok": False, "error": {"code": "invalid_config",
                                                                               "message": "bad run name"}})
        return pb.status(run)

    @app.post("/api/pb/stop")
    def pb_stop():
        return _call(pb.stop)

    return pb
