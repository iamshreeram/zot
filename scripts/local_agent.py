"""
local_agent.py - Run the ZBot on YOUR machine.

This script connects to a ZBot server, joins the specified Zoom meeting
locally (browser + audio run here, not on the server), and streams
transcripts back to the server in real time.

Usage
-----
    python local_agent.py \\
        --server http://SERVER_IP:8765 \\
        --meeting 17 \\
        --token  <token shown on the meeting page>

Requirements
------------
- Same Python environment as the server (uv venv + uv pip install -e .)
- Playwright browsers: playwright install chromium
- A working audio loopback / virtual audio device for capture
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time

import httpx

# app.bot imports work when run from the project root (same as join.py)
try:
    from app.bot.adapters import get_adapter
    from app.bot.audio import AudioTranscriber
except ImportError:
    sys.exit(
        "ERROR: Could not import app.bot — run this script from the ZBot project "
        "root with the project venv active.\n"
        "  cd /path/to/zbot && python local_agent.py ..."
    )

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("local_agent")


async def run(server: str, meeting_db_id: int, token: str) -> None:
    server = server.rstrip("/")
    base_url = f"{server}/api/agent/{meeting_db_id}"
    params = {"token": token}

    async with httpx.AsyncClient(timeout=15) as http:

        # 1. Fetch meeting config from the server
        log.info("Fetching meeting config from %s ...", server)
        resp = await http.get(f"{base_url}/setup", params=params)
        resp.raise_for_status()
        cfg = resp.json()
        meeting_id  = cfg["meeting_id"]
        passcode    = cfg.get("passcode")
        bot_name    = cfg.get("bot_name", "ZBot")
        host_key    = cfg.get("host_key")
        log.info(
            "Meeting %s | bot name: %s | passcode: %s",
            meeting_id, bot_name, "yes" if passcode else "none",
        )

        # 2. Join Zoom (opens a browser window on THIS machine)
        adapter = get_adapter()
        log.info("Opening browser and joining Zoom meeting %s ...", meeting_id)
        page = await adapter.join(meeting_id, passcode, bot_name, host_key)
        log.info("Joined! Starting audio capture ...")

        # 3. Set up transcript queue + speaker tracker
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()
        current_speaker: list[str | None] = [None]  # mutable via list trick

        def get_speaker() -> str | None:
            return current_speaker[0]

        transcriber = AudioTranscriber(queue, loop, get_speaker_fn=get_speaker)
        transcriber.start()

        # 4. Register with the server (marks meeting ACTIVE)
        resp = await http.post(f"{base_url}/connect", params=params)
        resp.raise_for_status()
        log.info("Registered with server. Streaming transcripts ...")

        stop_event = asyncio.Event()

        # ── Task: push transcripts to server ────────────────────────────────
        async def push_transcripts() -> None:
            async with httpx.AsyncClient(timeout=10) as push_http:
                while not stop_event.is_set():
                    try:
                        speaker, text = await asyncio.wait_for(
                            queue.get(), timeout=1.0
                        )
                        payload = {"speaker": speaker, "text": text}
                        try:
                            r = await push_http.post(
                                f"{base_url}/ingest",
                                params=params,
                                json=payload,
                            )
                            r.raise_for_status()
                            log.info("[%s] %s", speaker or "?", text)
                        except Exception as exc:
                            log.warning("Ingest failed (%s) — retrying next cycle", exc)
                            # Put it back so it's not lost
                            await queue.put((speaker, text))
                    except asyncio.TimeoutError:
                        pass  # empty queue — loop around
                    except asyncio.CancelledError:
                        break

        # ── Task: poll active speaker ────────────────────────────────────────
        STALE_AFTER = 30.0
        speaker_last_changed = time.monotonic()

        async def poll_speaker() -> None:
            nonlocal speaker_last_changed
            while not stop_event.is_set():
                await asyncio.sleep(1)
                try:
                    name = await adapter.get_active_speaker(page)
                    if name and name.lower() != bot_name.lower():
                        if name != current_speaker[0]:
                            log.info("Active speaker: %s", name)
                            speaker_last_changed = time.monotonic()
                        current_speaker[0] = name
                    else:
                        elapsed = time.monotonic() - speaker_last_changed
                        if elapsed > STALE_AFTER:
                            current_speaker[0] = None
                except Exception:
                    pass

        # ── Task: watch for meeting end ─────────────────────────────────────
        async def watch_end() -> None:
            while not stop_event.is_set():
                await asyncio.sleep(5)
                try:
                    if await adapter.is_meeting_ended(page):
                        log.info("Meeting ended. Stopping local agent.")
                        stop_event.set()
                except Exception:
                    stop_event.set()

        # 5. Run all tasks concurrently
        tasks = [
            asyncio.create_task(push_transcripts(), name="push"),
            asyncio.create_task(poll_speaker(),     name="speaker"),
            asyncio.create_task(watch_end(),         name="watcher"),
        ]
        try:
            await stop_event.wait()
        except (KeyboardInterrupt, asyncio.CancelledError):
            log.info("Interrupted by user.")
        finally:
            stop_event.set()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

            # 6. Leave Zoom + notify server
            log.info("Leaving Zoom ...")
            transcriber.stop()
            try:
                await adapter.leave(page)
            except Exception:
                pass

            log.info("Notifying server of disconnect ...")
            try:
                async with httpx.AsyncClient(timeout=5) as disc_http:
                    await disc_http.post(f"{base_url}/disconnect", params=params)
            except Exception as exc:
                log.warning("Disconnect notification failed: %s", exc)

            log.info("Local agent stopped. Bye!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ZBot local agent — runs the Zoom bot on this machine."
    )
    parser.add_argument(
        "--server", required=True,
        help="Base URL of the ZBot server, e.g. http://192.168.1.100:8765",
    )
    parser.add_argument(
        "--meeting", required=True, type=int,
        help="The ZBot meeting DB id (shown on the meeting page URL).",
    )
    parser.add_argument(
        "--token", required=True,
        help="Agent token shown on the meeting page.",
    )
    args = parser.parse_args()

    try:
        asyncio.run(run(args.server, args.meeting, args.token))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
