#!/usr/bin/env python3
"""
Download all TTS assets required by zbot's kyutai TTS engine.

Run this OFF a corporate VPN (home wifi / mobile hotspot).
HuggingFace is blocked on corporate networks.

Usage:
    python scripts/download_tts_assets.py

What gets downloaded:
    kyutai/pocket-tts-without-voice-cloning  ~8.9 GB  base TTS model
    kyutai/tts-voices                         ~50 MB   voice WAV clips (alba, anna, vera …)
    kyutai/pocket-tts                         ~few MB  extra voice clips (giovanni, lola …)

Already-cached repos are skipped automatically (resume-safe).
"""

import os
import shutil
import sys
from pathlib import Path

# ── Strip any corporate proxy that would redirect/block HuggingFace ──────────
for _var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
             "ALL_PROXY", "all_proxy"):
    os.environ.pop(_var, None)

# Silence noisy SSL warnings from HF hub (cert pinning on some networks)
os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"

HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"

REPOS = [
    {
        "repo_id": "kyutai/pocket-tts-without-voice-cloning",
        "desc": "Base TTS model weights (~8.9 GB)",
        "cache_dir_name": "models--kyutai--pocket-tts-without-voice-cloning",
    },
    {
        "repo_id": "kyutai/tts-voices",
        "desc": "Voice WAV clips — alba, anna, vera, cosette … (~50 MB)",
        "cache_dir_name": "models--kyutai--tts-voices",
    },
    {
        "repo_id": "kyutai/pocket-tts",
        "desc": "Extra voice clips — giovanni, lola, juergen, rafael … (~few MB)",
        "cache_dir_name": "models--kyutai--pocket-tts",
    },
]


def _cached_size(cache_dir_name: str) -> int:
    """Total bytes in a HF cache dir, 0 if not present."""
    d = HF_CACHE / cache_dir_name / "blobs"
    if not d.exists():
        return 0
    return sum(f.stat().st_size for f in d.iterdir() if f.is_file())


def _human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def main() -> None:
    print("=" * 62)
    print("  zbot TTS Asset Downloader")
    print("=" * 62)
    print()
    print("    Run this OFF a corporate VPN (home wifi / mobile hotspot)")
    print(f"  Cache dir: {HF_CACHE}")
    print()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit(
            "huggingface_hub not installed.\n"
            "Run:  uv pip install huggingface-hub "
            "--python <path-to-your-venv>/bin/python3"
        )

    free = shutil.disk_usage(HF_CACHE.parent).free
    print(f"  Disk free: {_human(free)}")
    if free < 12 * 1024 ** 3:
        print("    Less than 12 GB free — may not be enough for a fresh download.")
    print()

    for repo in REPOS:
        repo_id = repo["repo_id"]
        desc    = repo["desc"]
        cached  = _cached_size(repo["cache_dir_name"])

        print(f"── {repo_id}")
        print(f"   {desc}")
        if cached:
            print(f"   Already cached: {_human(cached)} — resuming/verifying …")
        else:
            print("   Not cached yet — downloading …")

        try:
            path = snapshot_download(
                repo_id,
                resume_download=True,
                local_files_only=False,
            )
            final = _cached_size(repo["cache_dir_name"])
            print(f"     Done — {_human(final)} at {path}")
        except Exception as exc:
            print(f"     Failed: {exc}")
            print()
            print("   Troubleshooting:")
            print("     1. Confirm you are OFF the corporate VPN")
            print("     2. Check internet connectivity")
            print("     3. Re-run — partial downloads resume automatically")
            print()
            sys.exit(1)
        print()

    print("=" * 62)
    print("  All assets downloaded. You can now re-enable VPN and")
    print("  start zbot — TTS will work fully offline.")
    print("=" * 62)


if __name__ == "__main__":
    main()
