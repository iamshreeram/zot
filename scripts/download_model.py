"""
Download Whisper base model into hf_cache/ for baking into the Docker image.

Run from the project root OUTSIDE the corporate VPN (HuggingFace may be blocked on corp networks):

    python scripts/download_model.py

Output lands in ./hf_cache/ which is COPYed into the Docker image at build time.
This means the K8s pod never needs to reach huggingface.co at runtime.
"""
import os
import sys
import hashlib
import httpx
import pathlib
import shutil

os.environ["HF_HUB_DISABLE_XET"] = "1"

MODEL_ID = "Systran/faster-whisper-base"
REVISION = "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"
BASE_URL = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}"

FILES = ["config.json", "tokenizer.json", "vocabulary.txt", "model.bin"]

# Write into the project's hf_cache/ dir so it gets baked into the Docker image.
# Falls back to ~/.cache if running outside the project root.
_project_root = pathlib.Path(__file__).parent.parent
_hf_cache_dir = _project_root / "hf_cache"
HF_CACHE = _hf_cache_dir if _project_root.exists() else pathlib.Path.home() / ".cache" / "huggingface" / "hub"
MODEL_CACHE = HF_CACHE / "models--Systran--faster-whisper-base"
BLOBS_DIR = MODEL_CACHE / "blobs"
SNAPSHOT_DIR = MODEL_CACHE / "snapshots" / REVISION
REFS_DIR = MODEL_CACHE / "refs"

for d in [BLOBS_DIR, SNAPSHOT_DIR, REFS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
(REFS_DIR / "main").write_text(REVISION)

print(f"Downloading faster-whisper-base model files...")
print(f"Cache: {MODEL_CACHE}\n")

with httpx.Client(verify=False, follow_redirects=True, timeout=600) as client:
    for filename in FILES:
        snapshot_path = SNAPSHOT_DIR / filename
        if snapshot_path.exists() and snapshot_path.stat().st_size > 100:
            print(f"  [SKIP] {filename} ({snapshot_path.stat().st_size:,} bytes already)")
            continue

        url = f"{BASE_URL}/{filename}"
        blob_tmp = BLOBS_DIR / f"_{filename}.tmp"

        # Check if partial download exists for resume
        resume_from = 0
        if blob_tmp.exists():
            resume_from = blob_tmp.stat().st_size

        headers = {}
        if resume_from > 0:
            headers["Range"] = f"bytes={resume_from}-"
            print(f"  [RESUME] {filename} from {resume_from:,} bytes")
        else:
            print(f"  [GET  ] {filename}")
        sys.stdout.flush()

        with client.stream("GET", url, headers=headers) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0)) + resume_from
            downloaded = resume_from
            hasher = hashlib.sha256()

            # Seed hasher with already-downloaded bytes if resuming
            if resume_from > 0 and blob_tmp.exists():
                with open(blob_tmp, "rb") as existing:
                    for chunk in iter(lambda: existing.read(65536), b""):
                        hasher.update(chunk)

            mode = "ab" if resume_from > 0 else "wb"
            with open(blob_tmp, mode) as f:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    f.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded / total * 100
                        print(
                            f"\r    {pct:.1f}% ({downloaded:,}/{total:,} bytes)",
                            end="", flush=True,
                        )

        blob_hash = hasher.hexdigest()
        blob_path = BLOBS_DIR / blob_hash
        shutil.copy2(blob_tmp, blob_path)
        shutil.copy2(blob_path, snapshot_path)
        blob_tmp.unlink(missing_ok=True)

        print(f"\n    Saved: {downloaded:,} bytes")
        sys.stdout.flush()

print("\nAll files downloaded! Verifying...")
from faster_whisper import WhisperModel
m = WhisperModel(str(SNAPSHOT_DIR), device="cpu", compute_type="int8")
print("Model loaded successfully.")
print(f"\nWhisper model is in {MODEL_CACHE}")
print("You can now build the Docker image — the model will be baked in.")
