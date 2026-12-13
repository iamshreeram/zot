#!/usr/bin/env python3
"""
Kyutai Pocket TTS helper for AppuBot.

Usage:
  python kyutai_tts.py --text "Hello world" --output /tmp/out.wav
  python kyutai_tts.py --text "Hello world" --voice alba --output /tmp/out.wav
  python kyutai_tts.py --text "Hello world" --voice /path/to/clone.wav --output /tmp/out.wav

Built-in voices: alba, marius, javert, jean, fantine, cosette, eponine, azelma
Voice cloning:   pass any .wav file path as --voice
"""

import sys
import os
import argparse

# Patch SSL immediately at module load — must run before huggingface_hub is imported
os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"  # Use cached models only — HuggingFace blocked on corp network
os.environ["CURL_CA_BUNDLE"]     = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""

# Pass HF_TOKEN from env if set (needed for gated voice-cloning model)
_hf_token = os.environ.get("HF_TOKEN", "").strip()
if _hf_token:
    os.environ["HUGGING_FACE_HUB_TOKEN"] = _hf_token  # legacy key
    # Also write to cache file so huggingface_hub picks it up
    _hf_cache = os.path.expanduser("~/.cache/huggingface")
    os.makedirs(_hf_cache, exist_ok=True)
    _token_file = os.path.join(_hf_cache, "token")
    if not os.path.exists(_token_file):
        with open(_token_file, "w") as _f:
            _f.write(_hf_token)

def _patch_ssl():
    """Disable SSL verification for corporate network environments (corporate proxy)."""
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context

    # Patch requests
    try:
        import urllib3
        urllib3.disable_warnings()
        import requests
        requests.packages.urllib3.disable_warnings()
        os.environ["CURL_CA_BUNDLE"]     = ""
        os.environ["REQUESTS_CA_BUNDLE"] = ""
        os.environ["PYTHONHTTPSVERIFY"]  = "0"
    except Exception:
        pass

    # Patch httpx (used by huggingface_hub >= 0.24)
    try:
        import httpx
        _orig_init = httpx.Client.__init__
        def _patched_init(self, *args, **kwargs):
            kwargs.setdefault("verify", False)
            _orig_init(self, *args, **kwargs)
        httpx.Client.__init__ = _patched_init

        _orig_async_init = httpx.AsyncClient.__init__
        def _patched_async_init(self, *args, **kwargs):
            kwargs.setdefault("verify", False)
            _orig_async_init(self, *args, **kwargs)
        httpx.AsyncClient.__init__ = _patched_async_init
    except Exception:
        pass

    # HuggingFace Hub env var (if supported)
    os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"

def main():
    parser = argparse.ArgumentParser(description="Kyutai Pocket TTS CLI wrapper for AppuBot")
    parser.add_argument("--text",   required=True,       help="Text to synthesize")
    parser.add_argument("--voice",  default="alba",       help="Built-in voice name or path to a WAV file for voice cloning")
    parser.add_argument("--output", required=True,        help="Output WAV file path")
    args = parser.parse_args()

    _patch_ssl()

    try:
        import requests
        requests.packages.urllib3.disable_warnings()
        _session = requests.Session()
        _session.verify = False
    except Exception:
        pass

    try:
        from pocket_tts import TTSModel
        import scipy.io.wavfile
    except ImportError as e:
        print(f"[kyutai_tts] Import error: {e}", file=sys.stderr)
        print("[kyutai_tts] Run: pip install pocket-tts scipy", file=sys.stderr)
        sys.exit(1)

    try:
        model = TTSModel.load_model()

        # Accept either a built-in voice name or a path to a WAV file for cloning
        voice_input = args.voice
        if os.path.isfile(voice_input):
            print(f"[kyutai_tts] Cloning voice from: {voice_input}", file=sys.stderr)
        else:
            print(f"[kyutai_tts] Using built-in voice: {voice_input}", file=sys.stderr)

        voice_state = model.get_state_for_audio_prompt(voice_input)
        audio = model.generate_audio(voice_state, args.text)
        scipy.io.wavfile.write(args.output, model.sample_rate, audio.numpy())

        print(f"[kyutai_tts] Generated: {args.output}", file=sys.stderr)

    except Exception as e:
        print(f"[kyutai_tts] Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
