#!/usr/bin/env python
"""
join.py - Terminal CLI to launch ZBot into a Zoom meeting.

Usage:
    .venv/Scripts/python join.py <meeting_id> [passcode] [--name NAME]

Examples:
    .venv/Scripts/python join.py 7473372696
    .venv/Scripts/python join.py 747-337-2696 abc123
    .venv/Scripts/python join.py 7473372696 --name MyBot
    .venv/Scripts/python join.py 7473372696 abc123 --name MyBot

The server must be running first:
    .venv/Scripts/python run.py
"""

import argparse
import sys
import urllib.error
import urllib.parse
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch ZBot into a Zoom meeting from the terminal."
    )
    parser.add_argument("meeting_id", help="Zoom meeting ID (spaces/dashes stripped)")
    parser.add_argument(
        "passcode", nargs="?", default="", help="Meeting passcode (optional)"
    )
    parser.add_argument(
        "--name", default="ZBot", help="Bot display name (default: ZBot)"
    )
    parser.add_argument(
        "--host", default="http://127.0.0.1:8765", help="ZBot server URL"
    )
    args = parser.parse_args()

    payload = urllib.parse.urlencode({
        "meeting_id": args.meeting_id,
        "passcode": args.passcode,
        "bot_name": args.name,
    }).encode()

    url = f"{args.host.rstrip('/')}/api/meetings/join"
    req = urllib.request.Request(url, data=payload)
    req.add_header("Content-Type", "application/x-www-form-urlencoded")

    print(f"\nLaunching ZBot into meeting {args.meeting_id!r} as '{args.name}'...")
    try:
        resp = urllib.request.urlopen(req, timeout=15)
        meeting_url = resp.url
        print(f"[OK] Bot launched! Track it at: {meeting_url}")
        print(f"     Or open: {args.host}/")
    except urllib.error.URLError as exc:
        print(f"[ERR] Could not reach ZBot server at {url}")
        print(f"      Make sure 'run.py' is running first.")
        print(f"      Error: {exc.reason}")
        sys.exit(1)


if __name__ == "__main__":
    main()
