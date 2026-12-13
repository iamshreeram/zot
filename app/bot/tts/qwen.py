#!/usr/bin/env python3
"""
Qwen3-TTS helper for ZBot.

Three modes (pick one via args):

  1. Built-in speaker  (default — no reference audio needed)
     python qwen_tts.py --text "Hello" --output /tmp/out.wav --speaker Ryan

  2. Voice cloning  (best quality, needs a reference clip)
     python qwen_tts.py --text "Hello" --output /tmp/out.wav \
         --ref_audio /path/to/sample.wav \
         --ref_text  "Exact words spoken in that audio clip"

  3. Voice design  (describe the voice in plain English)
     python qwen_tts.py --text "Hello" --output /tmp/out.wav \
         --voice_instruct "A calm British male voice, slightly warm"

Install:
  pip install qwen-tts soundfile
"""

import sys
import os
import argparse

# Disable SSL at module load — must run before huggingface_hub is imported
os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"
os.environ["CURL_CA_BUNDLE"]     = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""

# Pass HF_TOKEN into the HuggingFace cache so gated models can be downloaded
_hf_token = os.environ.get("HF_TOKEN", "").strip()
if _hf_token:
    os.environ["HUGGING_FACE_HUB_TOKEN"] = _hf_token
    _hf_cache = os.path.expanduser("~/.cache/huggingface")
    os.makedirs(_hf_cache, exist_ok=True)
    _token_file = os.path.join(_hf_cache, "token")
    if not os.path.exists(_token_file):
        with open(_token_file, "w") as _f:
            _f.write(_hf_token)


def _patch_ssl() -> None:
    """Disable SSL verification for corporate network environments (corporate proxy)."""
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context

    try:
        import urllib3
        urllib3.disable_warnings()
        import requests
        requests.packages.urllib3.disable_warnings()
        os.environ["PYTHONHTTPSVERIFY"] = "0"
    except Exception:
        pass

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

    os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"


# Patch SSL at module load — must run before qwen_tts / huggingface_hub are imported
_patch_ssl()


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-TTS CLI wrapper for ZBot")
    parser.add_argument("--text",           required=True,  help="Text to synthesize")
    parser.add_argument("--output",         required=True,  help="Output WAV file path")
    parser.add_argument("--language",       default="English", help="Language (English, Chinese, etc.)")
    parser.add_argument("--device",         default="cpu",  help="cpu | mps | cuda:0")
    parser.add_argument("--model_path",     default="",     help="Local model directory (skips HF download)")

    # Mode A — built-in speaker (CustomVoice model)
    parser.add_argument("--speaker",        default="Ryan", help="Built-in speaker name (e.g. Ryan, Aria)")

    # Mode B — voice cloning (Base model)
    parser.add_argument("--ref_audio",      default="",     help="Path to reference WAV for voice cloning")
    parser.add_argument("--ref_text",       default="",     help="Transcript of the reference audio clip")

    # Mode C — voice design (VoiceDesign model)
    parser.add_argument("--voice_instruct", default="",     help="Natural language voice description")

    args = parser.parse_args()

    # If a local model path is provided, force offline mode — no HF network calls
    if args.model_path:
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"]  = "1"

    try:
        import torch
        from qwen_tts import Qwen3TTSModel
        import soundfile as sf
    except ImportError as e:
        print(f"[qwen_tts] Import error: {e}", file=sys.stderr)
        print("[qwen_tts] Run: pip install qwen-tts soundfile", file=sys.stderr)
        sys.exit(1)

    # Use bfloat16 for mps/cuda — halves memory + speeds up inference significantly
    dtype_kwarg = {}
    if args.device in ("mps",) or args.device.startswith("cuda"):
        dtype_kwarg["dtype"] = torch.bfloat16

    try:
        if args.ref_audio:
            # ── Mode B: Voice Cloning ──────────────────────────────────────
            # Uses Base model. model_path overrides HF hub download.
            model_id = args.model_path or "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
            ref_label = " + transcript" if args.ref_text else " (no transcript — will infer)"
            print(f"[qwen_tts] Mode: voice cloning from {args.ref_audio}{ref_label}", file=sys.stderr)
            print(f"[qwen_tts] Model: {model_id} | device: {args.device}", file=sys.stderr)
            model = Qwen3TTSModel.from_pretrained(model_id, device_map=args.device, **dtype_kwarg)
            clone_kwargs = dict(text=args.text, language=args.language, ref_audio=args.ref_audio)
            if args.ref_text:
                clone_kwargs["ref_text"] = args.ref_text
            wavs, sr = model.generate_voice_clone(**clone_kwargs)

        elif args.voice_instruct:
            # ── Mode C: Voice Design ───────────────────────────────────────
            model_id = args.model_path or "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
            print(f"[qwen_tts] Mode: voice design — {args.voice_instruct[:60]}", file=sys.stderr)
            model = Qwen3TTSModel.from_pretrained(model_id, device_map=args.device, **dtype_kwarg)
            wavs, sr = model.generate_voice_design(
                text=args.text, language=args.language, instruct=args.voice_instruct,
            )

        else:
            # ── Mode A: Built-in Speaker ───────────────────────────────────
            model_id = args.model_path or "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
            print(f"[qwen_tts] Mode: built-in speaker '{args.speaker}'", file=sys.stderr)
            model = Qwen3TTSModel.from_pretrained(model_id, device_map=args.device, **dtype_kwarg)
            wavs, sr = model.generate_custom_voice(
                text=args.text, language=args.language, speaker=args.speaker,
            )

        # Qwen returns wavs as list[ndarray] — extract first element for soundfile
        import numpy as np
        audio = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        audio = np.array(audio, dtype=np.float32)
        sf.write(args.output, audio, sr)
        print(f"[qwen_tts] Generated: {args.output} ({len(audio)/sr:.1f}s @ {sr}Hz)", file=sys.stderr)

    except Exception as e:
        print(f"[qwen_tts] Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
