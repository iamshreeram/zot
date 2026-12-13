#!/usr/bin/env python3
"""
Download Kyutai TTS model from HuggingFace.

Run this OUTSIDE VPN (on home wifi / hotspot) if your corporate network blocks HF:

    python scripts/download_kyutai_model.py

The model is cached in ~/.cache/huggingface/hub/ and will be used automatically
by zbot when tts_provider=kyutai.

Models downloaded:
  - kyutai/pocket-tts-without-voice-cloning (~2.5 GB, 379 files)

Resume support:
  - Automatically resumes interrupted downloads
  - Safe to Ctrl+C and restart anytime
"""

import os
import sys
from pathlib import Path


def clean_stale_incomplete_files(cache_dir: Path) -> int:
    """Remove stale .incomplete files that might block resume."""
    cleaned = 0
    blobs_dir = cache_dir / "blobs"
    if blobs_dir.exists():
        for f in blobs_dir.glob("*.incomplete"):
            # Only remove if file is empty or very small (failed start)
            if f.stat().st_size < 1024:
                f.unlink()
                cleaned += 1
    return cleaned


def main():
    print("=" * 60)
    print("Kyutai TTS Model Downloader")
    print("=" * 60)
    print()
    print("  Run this OUTSIDE the corporate VPN (home wifi / mobile hotspot)")
    print("  HuggingFace is often blocked or slow on corporate networks.")
    print()
    print("  Safe to Ctrl+C and restart - downloads resume automatically.")
    print()
    
    # Clear proxy env vars to bypass corporate proxy
    for var in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"]:
        os.environ.pop(var, None)
    
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub not installed. Run:")
        print("  uv pip install huggingface-hub --python .venv/bin/python")
        sys.exit(1)
    
    model_id = "kyutai/pocket-tts-without-voice-cloning"
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}"
    
    # Clean up stale incomplete files that might block resume
    if cache_dir.exists():
        cleaned = clean_stale_incomplete_files(cache_dir)
        if cleaned:
            print(f"  Cleaned {cleaned} stale incomplete files")
    
    print(f"  Model:     {model_id}")
    print(f"  Cache dir: {cache_dir}")
    print()
    print("Downloading (this may take 5-15 minutes)...")
    print()
    
    try:
        path = snapshot_download(
            model_id,
            local_files_only=False,
            # Note: resume_download is deprecated in huggingface_hub 1.x
            # Resume is now automatic and enabled by default
        )
        print()
        print("=" * 60)
        print("Success! Model cached at:")
        print(f"  {path}")
        print()
        print("You can now run zbot with tts_provider=kyutai on VPN.")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print()
        print("=" * 60)
        print("Download interrupted (Ctrl+C)")
        print()
        print("Progress is saved! Just run this script again to resume.")
        print("=" * 60)
        sys.exit(0)
        
    except Exception as e:
        print()
        print("=" * 60)
        print(f"Download failed: {e}")
        print()
        print("Troubleshooting:")
        print("  1. Make sure you're OFF VPN")
        print("  2. Check your internet connection")
        print("  3. Run again - partial downloads resume automatically")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()
