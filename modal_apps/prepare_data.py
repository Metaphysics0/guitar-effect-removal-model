"""
Data preparation for distortion recovery training.

Steps:
  1. download_egdb    — Download EGDB distorted wavs from Zenodo (wet tracks only)
  2. augment_goat     — Load GOAT DI from yourmt3-data volume, apply synthetic distortion
  3. create_splits    — Slice all pairs into 4-second clips, write train/val/test JSONL

NOTE on EGDB pairing:
  The Zenodo record (12674910) contains ONLY the wet/distorted EGDB tracks.
  The dry/DI recordings are from the original EGDB dataset on Google Drive:
    https://ss12f32v.github.io/Guitar-Transcription/
  To use EGDB for training, manually upload the DI wavs to the volume at:
    /data/egdb/clean/<track_number>.wav
  If clean wavs are absent, create_splits falls back to GOAT-only training.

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
# EGDB BIAS FX2 rendered dataset (wet/distorted only)
# Structure inside zip: EGDB_BIAS_FX2_random/{train,valid,test}/<track_id>.wav
EGDB_ZENODO_URL = "https://zenodo.org/records/12674910/files/EGDB_BIAS_FX2_random.zip?download=1"


# ── Download EGDB ─────────────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes={VOLUME_PATH: volume},
    timeout=3600,  # 1 hour for large download
    cpu=4,
)
def download_egdb():
    """
    Download EGDB rendered dataset from Zenodo.

    The zip contains ONLY the distorted (wet) tracks, pre-split:
        EGDB_BIAS_FX2_random/train/<id>.wav  (192 tracks)
        EGDB_BIAS_FX2_random/valid/<id>.wav  (24 tracks)
        EGDB_BIAS_FX2_random/test/<id>.wav   (24 tracks)

    Extracted to volume as:
        /data/egdb/distorted/train/<id>.wav
        /data/egdb/distorted/valid/<id>.wav
        /data/egdb/distorted/test/<id>.wav

    To enable EGDB in training, manually upload DI wavs to:
        /data/egdb/clean/<id>.wav
    (source: https://ss12f32v.github.io/Guitar-Transcription/)
    """
    import httpx

    egdb_dir = Path(VOLUME_PATH) / "egdb"
    distorted_base = egdb_dir / "distorted"

    if (egdb_dir / "metadata.json").exists():
        print("[EGDB] Already downloaded, skipping.")
        return

    for split in ("train", "valid", "test"):
        (distorted_base / split).mkdir(parents=True, exist_ok=True)

    print(f"[EGDB] Downloading from Zenodo: {EGDB_ZENODO_URL}")
    with httpx.Client(timeout=3600.0, follow_redirects=True) as client:
        response = client.get(EGDB_ZENODO_URL)
        response.raise_for_status()
        zip_bytes = response.content

    print(f"[EGDB] Download complete ({len(zip_bytes) / 1e9:.2f} GB). Extracting...")

    # Known split folder names in this zip
    SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}

    counts: dict[str, int] = {"train": 0, "valid": 0, "test": 0}
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        wav_names = [n for n in zf.namelist() if n.endswith(".wav")]
        print(f"[EGDB] {len(wav_names)} wav files in archive")

        for name in wav_names:
            parts = Path(name).parts
            if len(parts) < 3:
                continue

            # parts[-2] is the split folder: "train" / "valid" / "test"
            folder = parts[-2].lower()
            if folder not in SPLIT_MAP:
                print(f"[EGDB] Unexpected folder: {folder} in {name}")
                continue

            filename = parts[-1]  # e.g. "16.wav"
            dest = distorted_base / folder / filename
            dest.write_bytes(zf.read(name))
            counts[folder] += 1

    print(f"[EGDB] Extracted: train={counts['train']}, valid={counts['valid']}, test={counts['test']}")

    metadata = {
        "counts": counts,
        "has_clean_di": False,  # updated manually when DI is uploaded
        "note": "Clean DI required from https://ss12f32v.github.io/Guitar-Transcription/",
        "zenodo_url": EGDB_ZENODO_URL,
    }
    (egdb_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    volume.commit()
    print("[EGDB] Done. Distorted tracks saved.")
    print("[EGDB] To use EGDB for training, upload DI wavs to /data/egdb/clean/<id>.wav")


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

    output_distorted = Path(VOLUME_PATH) / "goat_augmented" / "distorted"
    output_clean = Path(VOLUME_PATH) / "goat_augmented" / "clean"
    output_distorted.mkdir(parents=True, exist_ok=True)
    output_clean.mkdir(parents=True, exist_ok=True)

    # GOAT DI files are at yourmt3-data/audio/item_NNN_di.wav
    audio_dir = Path(YOURMT3_PATH) / "audio"
    goat_wavs = sorted(audio_dir.glob("*_di.wav")) if audio_dir.exists() else []

    if not goat_wavs:
        print("[GOAT] No DI wav files found at yourmt3-data/audio/*_di.wav")
        print("[GOAT] Top-level dirs in yourmt3-data:")
        for p in sorted(Path(YOURMT3_PATH).iterdir()):
            print(f"  {p.name}/")
        return

    print(f"[GOAT] Found {len(goat_wavs)} DI files in {audio_dir}")

    N_AUGMENTS = 3  # 3 augmentations per file → 3× the dataset
    rng = random.Random(42)

    processed = 0
    for wav_path in tqdm(goat_wavs):
        try:
            audio, sr = librosa.load(str(wav_path), sr=44100, mono=True)
        except Exception as e:
            print(f"[GOAT] Skipping {wav_path}: {e}")
            continue

        for aug_idx in range(N_AUGMENTS):
            drive_db = rng.uniform(20, 50)
            threshold_db = rng.uniform(-50, -20)

            board = Pedalboard([
                Distortion(drive_db=drive_db),
                Clipping(threshold_db=threshold_db),
            ])
            distorted = board(audio, sr)

            out_name = f"{wav_path.stem}_aug{aug_idx:02d}.wav"

            sf.write(str(output_distorted / out_name), distorted, samplerate=44100, subtype="PCM_16")
            sf.write(str(output_clean / out_name), audio, samplerate=44100, subtype="PCM_16")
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
    Slice all available paired (distorted, clean) wavs into 4-second clips.
    Write train.jsonl / val.jsonl / test.jsonl to /data/splits/.

    Data sources used (whichever are available):
      - GOAT augmented: always used for train (primary training set)
      - EGDB: used for train/val/test only if /data/egdb/clean/ exists
              (requires manually uploading DI wavs — see download_egdb docstring)

    Each JSONL line:
        {"distorted": "/data/clips/distorted/xxx.wav",
         "clean": "/data/clips/clean/xxx.wav",
         "split": "train"}
    """
    import librosa
    import soundfile as sf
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
        try:
            dist_audio, _ = librosa.load(str(distorted_path), sr=SAMPLE_RATE, mono=True)
            clean_audio, _ = librosa.load(str(clean_path), sr=SAMPLE_RATE, mono=True)
        except Exception as e:
            print(f"[SPLIT] Skipping {prefix}: {e}")
            return

        min_len = min(len(dist_audio), len(clean_audio))
        n_clips = min_len // CLIP_SAMPLES
        for i in range(n_clips):
            start = i * CLIP_SAMPLES
            clip_name = f"{prefix}_clip{i:04d}.wav"
            d_out = clips_distorted / clip_name
            c_out = clips_clean / clip_name
            sf.write(str(d_out), dist_audio[start:start + CLIP_SAMPLES], samplerate=SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(c_out), clean_audio[start:start + CLIP_SAMPLES], samplerate=SAMPLE_RATE, subtype="PCM_16")
            all_pairs.append({"distorted": str(d_out), "clean": str(c_out), "split": split})

    # --- EGDB (train/val/test) — only if clean DI is present ---
    egdb_clean_dir = Path(VOLUME_PATH) / "egdb" / "clean"
    egdb_distorted_base = Path(VOLUME_PATH) / "egdb" / "distorted"
    EGDB_SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}

    if egdb_clean_dir.exists() and any(egdb_clean_dir.glob("*.wav")):
        print("[SPLIT] EGDB clean DI found — including EGDB pairs")
        for folder, split_name in EGDB_SPLIT_MAP.items():
            dist_dir = egdb_distorted_base / folder
            if not dist_dir.exists():
                continue
            for d_wav in tqdm(sorted(dist_dir.glob("*.wav")), desc=f"EGDB/{folder}"):
                c_wav = egdb_clean_dir / d_wav.name
                if not c_wav.exists():
                    continue
                slice_pair(d_wav, c_wav, prefix=f"egdb_{folder}_{d_wav.stem}", split=split_name)
    else:
        print("[SPLIT] EGDB clean DI not found — using GOAT-only training")
        print("[SPLIT] To add EGDB: upload DI wavs to /data/egdb/clean/<id>.wav")

    # --- GOAT augmented (always train) ---
    goat_distorted = Path(VOLUME_PATH) / "goat_augmented" / "distorted"
    goat_clean = Path(VOLUME_PATH) / "goat_augmented" / "clean"

    if goat_distorted.exists() and any(goat_distorted.glob("*.wav")):
        goat_wavs = sorted(goat_distorted.glob("*.wav"))
        for d_wav in tqdm(goat_wavs, desc="GOAT"):
            c_wav = goat_clean / d_wav.name
            if c_wav.exists():
                slice_pair(d_wav, c_wav, prefix=f"goat_{d_wav.stem}", split="train")
    else:
        print("[SPLIT] GOAT augmented not found — run augment_goat first")

    if not all_pairs:
        print("[SPLIT] ERROR: No pairs found. Run augment_goat (and optionally provide EGDB DI).")
        return

    # Write JSONL splits — if no explicit val/test from EGDB, carve 5% from train
    splits: dict[str, list] = {"train": [], "val": [], "test": []}
    for pair in all_pairs:
        splits[pair["split"]].append(pair)

    if not splits["val"] or not splits["test"]:
        print("[SPLIT] No EGDB val/test — carving 5% of train for val, 5% for test")
        rng = random.Random(42)
        all_train = splits["train"]
        rng.shuffle(all_train)
        n = len(all_train)
        n_val = max(1, n // 20)
        n_test = max(1, n // 20)
        splits["val"] = all_train[:n_val]
        splits["test"] = all_train[n_val:n_val + n_test]
        splits["train"] = all_train[n_val + n_test:]

    for split_name, pairs in splits.items():
        out_path = splits_dir / f"{split_name}.jsonl"
        with open(out_path, "w") as f:
            for pair in pairs:
                f.write(json.dumps(pair) + "\n")
        print(f"[SPLIT] {split_name}: {len(pairs)} clips → {out_path}")

    volume.commit()
    print("[SPLIT] Volume committed.")
