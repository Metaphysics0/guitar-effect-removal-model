"""
Data preparation for distortion recovery training.

Steps:
  1. download_egdb    — Download EGDB rendered dataset from Zenodo (paired distorted + DI)
  2. augment_goat     — Load GOAT DI from yourmt3-data volume, apply synthetic distortion
  3. create_splits    — Slice all pairs into 4-second clips, write train/val/test JSONL

Run individually:
    modal run modal_apps/prepare_data.py::download_egdb
    modal run modal_apps/prepare_data.py::augment_goat
    modal run modal_apps/prepare_data.py::create_splits

Zenodo record: https://zenodo.org/records/12674910
"""

import io
import json
import os
import random
import zipfile
from pathlib import Path

import modal

# ── Modal Volume ──────────────────────────────────────────────────────────────
# Separate volume from yourmt3-data to keep training data isolated
volume = modal.Volume.from_name("distortion-recovery-data", create_if_missing=True)
VOLUME_PATH = "/data"

# yourmt3-data volume (read-only access to GOAT DI recordings)
yourmt3_volume = modal.Volume.from_name("yourmt3-data")
YOURMT3_PATH = "/yourmt3-data"

# ── Image ─────────────────────────────────────────────────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "torch>=2.2",
        "torchaudio>=2.2",
        "librosa>=0.10",
        "soundfile>=0.12",
        "numpy>=1.26",
        "httpx>=0.27",
        "pedalboard>=0.9",
        "tqdm>=4.66",
    )
    .add_local_python_source("src")
)

app = modal.App("distortion-recovery-data-prep")

# ── Constants ─────────────────────────────────────────────────────────────────
# EGDB Zenodo record — 240 tracks paired distorted + DI at 44.1kHz
EGDB_ZENODO_URL = "https://zenodo.org/records/12674910/files/EGDB_rendered.zip?download=1"

# Train/val/test split indices (paper's fixed split: 8/1/1)
# EGDB has 240 tracks numbered 000–239
EGDB_TOTAL = 240
EGDB_VAL_TRACKS = list(range(192, 216))   # 24 tracks (10%)
EGDB_TEST_TRACKS = list(range(216, 240))  # 24 tracks (10%)
# train = everything else (192 tracks, 80%)


# ── Download EGDB ─────────────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes={VOLUME_PATH: volume},
    timeout=3600,  # 1 hour for large download
    cpu=4,
)
def download_egdb():
    """
    Download EGDB rendered dataset from Zenodo and extract to volume.

    Output structure on volume:
        /data/egdb/
            distorted/  ← distorted guitar wavs (44.1kHz, mono)
            clean/      ← DI (direct input) wavs (44.1kHz, mono)
            metadata.json
    """
    import httpx
    import soundfile as sf

    egdb_dir = Path(VOLUME_PATH) / "egdb"
    distorted_dir = egdb_dir / "distorted"
    clean_dir = egdb_dir / "clean"

    if (egdb_dir / "metadata.json").exists():
        print("[EGDB] Already downloaded, skipping.")
        return

    distorted_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    print(f"[EGDB] Downloading from Zenodo...")
    with httpx.Client(timeout=3600.0, follow_redirects=True) as client:
        response = client.get(EGDB_ZENODO_URL)
        response.raise_for_status()
        zip_bytes = response.content

    print(f"[EGDB] Download complete ({len(zip_bytes) / 1e9:.2f} GB). Extracting...")

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        print(f"[EGDB] Archive contains {len(names)} files")

        extracted = []
        for name in names:
            if not name.endswith(".wav"):
                continue

            # Expected naming: EGDB_rendered/distorted/XXXX.wav or .../clean/XXXX.wav
            parts = Path(name).parts
            if len(parts) < 3:
                continue

            stem_type = parts[-2].lower()  # "distorted" or "clean" / "DI"
            if stem_type in ("distorted",):
                dest = distorted_dir / parts[-1]
            elif stem_type in ("clean", "di", "direct_input"):
                dest = clean_dir / parts[-1]
            else:
                continue

            data = zf.read(name)
            dest.write_bytes(data)
            extracted.append({"file": parts[-1], "type": stem_type})

    # Write metadata
    metadata = {
        "total_tracks": len([e for e in extracted if e["type"] == "distorted"]),
        "val_tracks": EGDB_VAL_TRACKS,
        "test_tracks": EGDB_TEST_TRACKS,
        "sample_rate": 44100,
        "zenodo_url": EGDB_ZENODO_URL,
    }
    (egdb_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print(f"[EGDB] Extracted {len(extracted)} files")
    volume.commit()
    print("[EGDB] Volume committed.")


# ── GOAT Augmentation ─────────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes={
        VOLUME_PATH: volume,
        YOURMT3_PATH: yourmt3_volume,
    },
    timeout=7200,  # 2 hours
    cpu=4,
)
def augment_goat():
    """
    Load GOAT DI recordings from yourmt3-data volume, apply synthetic distortion
    via Pedalboard, and save paired (distorted, clean) wavs to distortion-recovery-data.

    Distortion parameters (per paper):
        - Distortion(drive_db=γ) where γ ~ Uniform(20, 50) dB
        - Clipping(threshold_db=τ) where τ ~ Uniform(-50, -20) dB

    One clean DI file → N_AUGMENTS paired clips with random distortion params.
    """
    import librosa
    import soundfile as sf
    import numpy as np
    from pedalboard import Pedalboard, Distortion, Clipping
    from tqdm import tqdm

    goat_dir = Path(YOURMT3_PATH) / "GOAT"
    output_distorted = Path(VOLUME_PATH) / "goat_augmented" / "distorted"
    output_clean = Path(VOLUME_PATH) / "goat_augmented" / "clean"
    output_distorted.mkdir(parents=True, exist_ok=True)
    output_clean.mkdir(parents=True, exist_ok=True)

    # Find all DI wav files in GOAT dataset
    goat_wavs = list(goat_dir.rglob("*.wav"))
    if not goat_wavs:
        # Try common alternative paths
        for candidate in [
            Path(YOURMT3_PATH) / "data" / "GOAT",
            Path(YOURMT3_PATH) / "goat",
        ]:
            goat_wavs = list(candidate.rglob("*.wav")) if candidate.exists() else []
            if goat_wavs:
                break

    if not goat_wavs:
        print("[GOAT] No GOAT wav files found. Listing yourmt3-data structure:")
        for p in Path(YOURMT3_PATH).iterdir():
            print(f"  {p}")
        return

    print(f"[GOAT] Found {len(goat_wavs)} GOAT wav files")

    N_AUGMENTS = 3  # augmentations per file (3× dataset)
    rng = random.Random(42)

    processed = 0
    for wav_path in tqdm(goat_wavs):
        try:
            audio, sr = librosa.load(str(wav_path), sr=44100, mono=True)
        except Exception as e:
            print(f"[GOAT] Skipping {wav_path}: {e}")
            continue

        for aug_idx in range(N_AUGMENTS):
            # Random distortion parameters
            drive_db = rng.uniform(20, 50)
            threshold_db = rng.uniform(-50, -20)

            # Apply distortion chain
            board = Pedalboard([
                Distortion(drive_db=drive_db),
                Clipping(threshold_db=threshold_db),
            ])
            distorted = board(audio, sr)

            stem = wav_path.stem
            out_name = f"{stem}_aug{aug_idx:02d}.wav"

            sf.write(
                str(output_distorted / out_name),
                distorted,
                samplerate=44100,
                subtype="PCM_16",
            )
            sf.write(
                str(output_clean / out_name),
                audio,
                samplerate=44100,
                subtype="PCM_16",
            )
            processed += 1

    print(f"[GOAT] Created {processed} augmented pairs")
    volume.commit()
    print("[GOAT] Volume committed.")


# ── Create splits ─────────────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes={VOLUME_PATH: volume},
    timeout=3600,
    cpu=4,
)
def create_splits():
    """
    Slice all paired (distorted, clean) wavs into 4-second clips.
    Write train.jsonl / val.jsonl / test.jsonl to /data/splits/.

    Each JSONL line:
        {"distorted": "/data/clips/distorted/xxx.wav",
         "clean": "/data/clips/clean/xxx.wav",
         "split": "train"}
    """
    import librosa
    import soundfile as sf
    import numpy as np
    from tqdm import tqdm
    from src.mel_denoiser.audio_utils import CLIP_SAMPLES, SAMPLE_RATE

    clips_distorted = Path(VOLUME_PATH) / "clips" / "distorted"
    clips_clean = Path(VOLUME_PATH) / "clips" / "clean"
    splits_dir = Path(VOLUME_PATH) / "splits"

    clips_distorted.mkdir(parents=True, exist_ok=True)
    clips_clean.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    all_pairs: list[dict] = []

    def slice_pair(distorted_path: Path, clean_path: Path, prefix: str, split: str):
        """Load both wavs, slice into CLIP_SAMPLES chunks, save, add to all_pairs."""
        try:
            dist_audio, _ = librosa.load(str(distorted_path), sr=SAMPLE_RATE, mono=True)
            clean_audio, _ = librosa.load(str(clean_path), sr=SAMPLE_RATE, mono=True)
        except Exception as e:
            print(f"[SPLIT] Skipping {prefix}: {e}")
            return

        # Align lengths
        min_len = min(len(dist_audio), len(clean_audio))
        dist_audio = dist_audio[:min_len]
        clean_audio = clean_audio[:min_len]

        n_clips = min_len // CLIP_SAMPLES
        for i in range(n_clips):
            start = i * CLIP_SAMPLES
            end = start + CLIP_SAMPLES

            d_clip = dist_audio[start:end]
            c_clip = clean_audio[start:end]

            clip_name = f"{prefix}_clip{i:04d}.wav"
            d_out = clips_distorted / clip_name
            c_out = clips_clean / clip_name

            sf.write(str(d_out), d_clip, samplerate=SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(c_out), c_clip, samplerate=SAMPLE_RATE, subtype="PCM_16")

            all_pairs.append({
                "distorted": str(d_out),
                "clean": str(c_out),
                "split": split,
            })

    # --- EGDB pairs ---
    egdb_distorted = Path(VOLUME_PATH) / "egdb" / "distorted"
    egdb_clean = Path(VOLUME_PATH) / "egdb" / "clean"

    if egdb_distorted.exists():
        distorted_wavs = sorted(egdb_distorted.glob("*.wav"))
        for idx, d_wav in enumerate(tqdm(distorted_wavs, desc="EGDB")):
            c_wav = egdb_clean / d_wav.name
            if not c_wav.exists():
                print(f"[SPLIT] No clean counterpart for {d_wav.name}, skipping")
                continue

            if idx in EGDB_TEST_TRACKS:
                split = "test"
            elif idx in EGDB_VAL_TRACKS:
                split = "val"
            else:
                split = "train"

            slice_pair(d_wav, c_wav, prefix=f"egdb_{idx:03d}", split=split)
    else:
        print("[SPLIT] EGDB not found — run download_egdb first")

    # --- GOAT augmented pairs ---
    goat_distorted = Path(VOLUME_PATH) / "goat_augmented" / "distorted"
    goat_clean = Path(VOLUME_PATH) / "goat_augmented" / "clean"

    if goat_distorted.exists():
        goat_wavs = sorted(goat_distorted.glob("*.wav"))
        for d_wav in tqdm(goat_wavs, desc="GOAT"):
            c_wav = goat_clean / d_wav.name
            if not c_wav.exists():
                continue
            slice_pair(d_wav, c_wav, prefix=f"goat_{d_wav.stem}", split="train")
    else:
        print("[SPLIT] GOAT augmented not found — run augment_goat first")

    # Write JSONL splits
    splits: dict[str, list] = {"train": [], "val": [], "test": []}
    for pair in all_pairs:
        splits[pair["split"]].append(pair)

    for split_name, pairs in splits.items():
        out_path = splits_dir / f"{split_name}.jsonl"
        with open(out_path, "w") as f:
            for pair in pairs:
                f.write(json.dumps(pair) + "\n")
        print(f"[SPLIT] {split_name}: {len(pairs)} clips → {out_path}")

    volume.commit()
    print("[SPLIT] Volume committed.")
