"""Exclusive registry lock with safe stale-lock handling (design §2.8, Q3).

The lock is `experiments/brains/.lock`, created with exclusive-create. It records who holds it.
A lock is STALE only when BOTH hold:
  - its heartbeat is older than STALE_AFTER_S, and
  - its holder runs on this host and its pid is no longer alive.
A lock from another host is never stale automatically. A stale lock is reported and the
operation is refused; the lock file is NEVER removed by this module except by the holder on
a clean release (and only if it still names the holder). Removal of a stale lock is a
separate, owner-run action (`brain unlock --confirm`, not implemented in M-C).
"""
from __future__ import annotations

import json
import os
import socket
import time
import uuid
from pathlib import Path

LOCK_NAME = ".lock"
STALE_AFTER_S = 600.0


class RegistryLockError(Exception):
    """The lock cannot be acquired. `code` is 'lock_held' or 'lock_stale'."""

    def __init__(self, code: str, message: str, details: dict):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


def _pid_alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            # access denied means the process exists but is not ours to query
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def is_stale(held: dict, *, now: float, this_host: str) -> bool:
    """True only under the §2.8 rule. Unreadable or incomplete lock data is never stale."""
    heartbeat = held.get("heartbeat_at")
    if not isinstance(heartbeat, (int, float)):
        return False
    if now - heartbeat <= STALE_AFTER_S:
        return False
    if held.get("hostname") != this_host:
        return False
    return not _pid_alive(held.get("pid"))


class RegistryLock:
    """Context manager: holds `<root>/.lock` for the duration of a publish."""

    def __init__(self, root: Path | str, operation: str, *, now=time.time,
                 hostname: str | None = None, pid: int | None = None):
        self.root = Path(root)
        self.path = self.root / LOCK_NAME
        self.operation = operation
        self._now = now
        self._host = hostname or socket.gethostname()
        self._pid = pid or os.getpid()
        self.owner_id: str | None = None

    def _record(self) -> dict:
        t = self._now()
        return {"owner_id": self.owner_id, "hostname": self._host, "pid": self._pid,
                "operation": self.operation, "started_at": t, "heartbeat_at": t}

    def __enter__(self) -> "RegistryLock":
        self.root.mkdir(parents=True, exist_ok=True)
        self.owner_id = str(uuid.uuid4())
        body = json.dumps(self._record(), sort_keys=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            held = self._read_held()
            if is_stale(held, now=self._now(), this_host=self._host):
                raise RegistryLockError(
                    "lock_stale",
                    "registry lock is stale (holder not running); refusing. Review it, then "
                    "remove it with the owner-run unlock command. It is not removed automatically.",
                    held)
            raise RegistryLockError("lock_held", "registry lock is held by another operation.", held)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
        return self

    def refresh(self) -> None:
        """Rewrite the heartbeat. Only the holder may do this."""
        if self._read_held().get("owner_id") != self.owner_id:
            raise RegistryLockError("lock_lost", "lock no longer belongs to this operation", {})
        self.path.write_text(json.dumps(self._record(), sort_keys=True), encoding="utf-8")

    def _read_held(self) -> dict:
        try:
            body = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return body if isinstance(body, dict) else {}

    def __exit__(self, exc_type, exc, tb) -> None:
        # release only our own lock; never remove someone else's
        if self._read_held().get("owner_id") == self.owner_id:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
