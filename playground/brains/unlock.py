"""Owner-run recovery of the registry lock: `brain unlock` (design §2.8).

Never automatic. Two steps, each on its own:

  1. `inspect` shows the lock and prints a TOKEN: the SHA-256 of the lock file's exact bytes.
  2. `unlock --confirm --token <token>` removes the lock only if ALL of these hold at the moment
     of removal:
       - the lock still has exactly the bytes the token was taken from (it was not replaced);
       - its holder is on this host, and that process is NOT running (a live process is never
         removed; a holder on another host cannot be checked, so it is never removed here);
       - the holder details are readable (an unreadable or empty lock is never removed).

Removal is done in two moves so the bytes that get deleted are the bytes that were checked:
the lock is renamed aside atomically, re-checked, and only then deleted. If the quarantined
bytes no longer match the token, or the holder is now live, the lock is put back and the
operation is refused.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import uuid
from pathlib import Path

from .lock import LOCK_NAME, _pid_alive


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def assess(held: dict, *, this_host: str) -> tuple[bool, str]:
    """(removable, reason). Conservative: anything not clearly dead is kept."""
    if not held:
        return False, "the lock is empty or unreadable, so its holder cannot be identified"
    host = held.get("hostname")
    pid = held.get("pid")
    if host != this_host:
        return False, (f"the holder is on another host ({host!r}); this machine cannot confirm "
                       "it is dead, so the lock is kept")
    if not isinstance(pid, int):
        return False, "the lock records no usable process id"
    if _pid_alive(pid):
        return False, f"the holder process {pid} is still running; a live lock is never removed"
    return True, f"the holder process {pid} on this host is not running"


def _read_held(data: bytes) -> dict:
    try:
        body = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {}
    return body if isinstance(body, dict) else {}


def inspect(root, *, this_host: str | None = None) -> dict:
    """Show the lock and the token needed to remove exactly this lock. Changes nothing."""
    path = Path(root) / LOCK_NAME
    if not path.exists():
        return {"status": "no_lock", "lock_path": str(path)}
    data = path.read_bytes()
    held = _read_held(data)
    removable, reason = assess(held, this_host=this_host or socket.gethostname())
    return {"status": "present", "lock_path": str(path), "token": _sha256(data),
            "details": held, "removable": removable, "reason": reason}


def unlock(root, *, token: str | None, confirm: bool, this_host: str | None = None) -> dict:
    """Remove the lock only with explicit confirmation and a matching token. See module doc."""
    host = this_host or socket.gethostname()
    path = Path(root) / LOCK_NAME
    if not path.exists():
        return {"status": "no_lock", "removed": False}
    if not confirm:
        return {"status": "refused", "removed": False,
                "reason": "confirmation required: pass --confirm with the token shown by inspect"}
    if not token:
        return {"status": "refused", "removed": False, "reason": "a token from inspect is required"}

    # recheck 1: the lock is still the one that was displayed
    current = path.read_bytes()
    if _sha256(current) != token:
        return {"status": "refused", "removed": False,
                "reason": "the lock changed since it was displayed; inspect again"}
    removable, reason = assess(_read_held(current), this_host=host)
    if not removable:
        return {"status": "refused", "removed": False, "reason": reason}

    # move the lock aside atomically, then re-check exactly the bytes we move
    quarantine = path.with_name(f".lock.unlocking-{uuid.uuid4()}")
    try:
        os.replace(path, quarantine)
    except FileNotFoundError:
        return {"status": "no_lock", "removed": False}
    moved = quarantine.read_bytes()
    moved_ok, moved_reason = (
        (False, "the lock changed between the check and the move")
        if _sha256(moved) != token else assess(_read_held(moved), this_host=host))
    if not moved_ok:
        # put it back without overwriting anything that appeared meanwhile
        try:
            os.link(quarantine, path)
            quarantine.unlink()
            restored = True
        except FileExistsError:
            restored = False
        return {"status": "refused", "removed": False, "reason": moved_reason,
                "restored": restored, "quarantine": None if restored else str(quarantine)}
    quarantine.unlink()
    return {"status": "removed", "removed": True, "lock_path": str(path),
            "details": _read_held(moved), "reason": reason}
