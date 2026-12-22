#!/usr/bin/env python3
"""Show, take and free the Glimmer work locks that all threads share.

The locks are in locks.json on the `locks` branch of origin. A change is one commit
on top of the commit that was read, so Git rejects the slower of two pushes.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta

REF = "refs/heads/locks"
FILE = "locks.json"
MAX_MINUTES = 240


def git(*args, stdin=None, check=True):
    result = subprocess.run(
        ["git", "-C", os.path.dirname(os.path.abspath(__file__)), *args],
        check=False,
        input=stdin,
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    if check and result.returncode:
        sys.exit(f"git {args[0]} failed: {result.stderr.strip()}")
    return result


def remote_head():
    line = git("ls-remote", "origin", REF).stdout.split()
    return line[0] if line else None


def read():
    head = remote_head()
    if not head:
        return None, {}
    git("fetch", "--quiet", "--no-tags", "--no-write-fetch-head", "origin", head)
    return head, json.loads(git("show", f"{head}:{FILE}").stdout)


def write(head, locks, message):
    """Return False when another thread changed the locks first."""
    blob = git("hash-object", "-w", "--stdin", stdin=json.dumps(locks, indent=2, sort_keys=True) + "\n").stdout.strip()
    tree = git("mktree", stdin=f"100644 blob {blob}\t{FILE}\n").stdout.strip()
    commit = git(
        "-c",
        "user.name=glimmer-lock",
        "-c",
        "user.email=glimmer-lock@localhost",
        "commit-tree",
        tree,
        *(["-p", head] if head else []),
        "-m",
        message,
    ).stdout.strip()
    push = git("push", "--quiet", "--no-verify", "origin", f"{commit}:{REF}", check=False)
    if push.returncode == 0:
        return True
    if remote_head() == head:
        sys.exit(f"git push failed: {push.stderr.strip()}")
    return False


def now():
    return datetime.now(UTC).replace(microsecond=0)


def expired(lock):
    return datetime.fromisoformat(lock["expires"]) <= now()


def describe(area, lock):
    state = "EXPIRED" if expired(lock) else "LOCKED"
    return f"{area}: {state} by {lock['owner']}\n  doing: {lock['doing']}\n  since {lock['since']}, until {lock['expires']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", help="your name, when you do not run in an Amp thread")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="show all locks")
    take = commands.add_parser("take", help="take a lock, or renew your own")
    take.add_argument("area")
    take.add_argument("doing", help="one sentence that explains the work")
    take.add_argument("--minutes", type=int, default=60, help=f"time until the lock expires, 1 to {MAX_MINUTES} (default 60)")
    take.add_argument("--wait", type=int, default=0, metavar="MINUTES", help="wait this long for another holder")
    for name, text in (("free", "free your lock"), ("check", "exit 0 only if you hold the lock")):
        commands.add_parser(name, help=text).add_argument("area")
    args = parser.parse_args()

    if args.command == "status":
        locks = read()[1]
        print("\n".join(describe(a, l) for a, l in sorted(locks.items())) or "No locks.")
        return

    thread = os.environ.get("AMP_THREAD_ID") or os.environ.get("AGENT_THREAD_ID")
    owner = args.agent or (thread and f"https://ampcode.com/threads/{thread}")
    if not owner:
        parser.error("no Amp thread found: pass --agent NAME before the command")
    if args.command == "take" and not 1 <= args.minutes <= MAX_MINUTES:
        parser.error(f"--minutes must be 1 to {MAX_MINUTES}")

    area = args.area
    deadline = time.monotonic() + getattr(args, "wait", 0) * 60
    while True:
        head, locks = read()
        lock = locks.get(area)
        mine = lock and lock["owner"] == owner

        if args.command == "check":
            if mine and not expired(lock):
                return
            sys.exit(f"You do not hold the {area} lock.\n" + (describe(area, lock) if lock else f"{area}: free"))

        if args.command == "free":
            if not lock:
                print(f"{area}: already free")
                return
            if not mine:
                sys.exit("This lock is not yours.\n" + describe(area, lock))
            del locks[area]
            if write(head, locks, f"free {area}\n\n{owner}"):
                print(f"{area}: free")
                return
            continue

        if lock and not mine and not expired(lock):
            if time.monotonic() < deadline:
                time.sleep(15)
                continue
            sys.exit(describe(area, lock))
        start = now()
        locks[area] = {
            "owner": owner,
            "doing": args.doing,
            "since": lock["since"] if mine else start.isoformat(),
            "expires": (start + timedelta(minutes=args.minutes)).isoformat(),
        }
        if write(head, locks, f"take {area}: {args.doing}\n\n{owner}"):
            if lock and not mine:
                print("Replaced an expired lock. Make sure that its work stopped:\n" + describe(area, lock))
            print(describe(area, locks[area]))
            return


if __name__ == "__main__":
    main()
