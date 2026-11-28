"""Command line for the brain registry.

    python -m playground.brains unlock                       show the lock and its token (changes nothing)
    python -m playground.brains unlock --confirm --token T   remove that exact lock, if it is not live

Removal is never automatic: it needs --confirm AND the token shown by the inspection run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..config import load_config
from .registry import default_root
from .unlock import inspect, unlock


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m playground.brains")
    sub = parser.add_subparsers(dest="command", required=True)
    u = sub.add_parser("unlock", help="inspect or remove the registry lock (owner action)")
    u.add_argument("--root", help="the brains folder (default: derived from the config)")
    u.add_argument("--confirm", action="store_true", help="actually remove the lock")
    u.add_argument("--token", help="the token printed by an inspection run")
    args = parser.parse_args(argv)

    root = Path(args.root) if args.root else default_root(load_config())
    if not args.confirm:
        info = inspect(root)
        print(json.dumps(info, indent=2, sort_keys=True))
        if info["status"] == "present":
            print("\nNothing was removed. To remove this exact lock, run:")
            print(f"  python -m playground.brains unlock --confirm --token {info['token']}")
            if not info["removable"]:
                print("This lock is NOT removable: " + info["reason"])
        return 0

    result = unlock(root, token=args.token, confirm=True)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] in ("removed", "no_lock") else 1


if __name__ == "__main__":
    sys.exit(main())
