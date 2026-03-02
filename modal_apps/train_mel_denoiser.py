"""
Stage 1 training: Mel Denoiser Transformer on A10G.

Usage:
    # Smoke test (5 min, T4)
    modal run modal_apps/train_mel_denoiser.py::smoke_test

    # Full training run (8 hours, A10G)
    modal run modal_apps/train_mel_denoiser.py::train

    # Resume from latest checkpoint
    modal run modal_apps/train_mel_denoiser.py::train --resume

Checkpoints saved to /data/checkpoints/mel_denoiser/ every 500 steps.
Target: ~65K–72K steps in 24 GPU-hours across 3 × 8-hour runs.
"""

import json
import os
from pathlib import Path

import modal

# ── Volume ────────────────────────────────────────────────────────────────────
volume = modal.Volume.from_name("distortion-recovery-data", create_if_missing=True)
VOLUME_PATH = "/data"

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
        "tqdm>=4.66",
    )
    .add_local_python_source("src")
)

app = modal.App("distortion-recovery-train-stage1")

# ── Hyperparameters ───────────────────────────────────────────────────────────
BATCH_SIZE = 64
LR = 1e-5
LR_DECAY = 0.999999  # per step
CHECKPOINT_EVERY = 500
MAX_STEPS = 72000  # ~8h on A10G


# ── Dataset ───────────────────────────────────────────────────────────────────

def load_split(split: str) -> list[dict]:
    path = Path(VOLUME_PATH) / "splits" / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}. Run prepare_data first.")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


class MelPairDataset:
    """Loads paired (distorted, clean) 4-second clips as log-Mel tensors."""

    def __init__(self, pairs: list[dict]):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        import torch
        from src.mel_denoiser.audio_utils import compute_mel, CLIP_FRAMES, N_MELS

        pair = self.pairs[idx]

        import soundfile as sf
        import numpy as np

        d_audio, sr = sf.read(pair["distorted"], dtype="float32", always_2d=False)
        c_audio, sr = sf.read(pair["clean"], dtype="float32", always_2d=False)

        d_t = torch.from_numpy(d_audio)
        c_t = torch.from_numpy(c_audio)

        d_mel = compute_mel(d_t)  # (N_MELS, T_frames)
        c_mel = compute_mel(c_t)  # (N_MELS, T_frames)

        # Ensure fixed length (pad/trim to CLIP_FRAMES)
        def fix_len(mel, n_frames=CLIP_FRAMES):
            if mel.shape[1] < n_frames:
                mel = torch.nn.functional.pad(mel, (0, n_frames - mel.shape[1]))
            else:
                mel = mel[:, :n_frames]
            return mel

        d_mel = fix_len(d_mel).T  # (CLIP_FRAMES, N_MELS)
        c_mel = fix_len(c_mel).T  # (CLIP_FRAMES, N_MELS)

        return d_mel, c_mel


def build_dataloader(pairs: list[dict], batch_size: int, shuffle: bool = True):
    import torch
    from torch.utils.data import DataLoader

    dataset = MelPairDataset(pairs)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )


# ── Training function ─────────────────────────────────────────────────────────

def run_training(resume: bool, max_steps: int):
    """Core training loop — runs inside the Modal container."""
    import torch
    from torch import nn
    from tqdm import tqdm
    from src.mel_denoiser.model import MelDenoiser

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] Device: {device}")

    # Load data
    train_pairs = load_split("train")
    val_pairs = load_split("val")
    print(f"[TRAIN] Train clips: {len(train_pairs)}, Val clips: {len(val_pairs)}")

    train_loader = build_dataloader(train_pairs, BATCH_SIZE, shuffle=True)
    val_loader = build_dataloader(val_pairs, BATCH_SIZE, shuffle=False)

    # Model
    model = MelDenoiser().to(device)
    print(f"[TRAIN] Parameters: {model.count_parameters():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=LR_DECAY)
    criterion = nn.L1Loss()
    scaler = torch.cuda.amp.GradScaler()

    # Checkpoint dir
    ckpt_dir = Path(VOLUME_PATH) / "checkpoints" / "mel_denoiser"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    start_step = 0
    best_val_loss = float("inf")

    if resume:
        # Find latest checkpoint
        ckpts = sorted(ckpt_dir.glob("step_*.pt"))
        if ckpts:
            latest = ckpts[-1]
            print(f"[TRAIN] Resuming from {latest}")
            state = torch.load(latest, map_location=device)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start_step = state["step"]
            best_val_loss = state.get("best_val_loss", float("inf"))
            print(f"[TRAIN] Resumed at step {start_step}")
        else:
            print("[TRAIN] No checkpoint found, starting fresh")

    # Training loop
    step = start_step
    epoch = 0
    running_loss = 0.0

    while step < max_steps:
        epoch += 1
        model.train()

        for d_mel, c_mel in train_loader:
            if step >= max_steps:
                break

            d_mel = d_mel.to(device)
            c_mel = c_mel.to(device)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                pred = model(d_mel)
                loss = criterion(pred, c_mel)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()
            step += 1

            if step % 100 == 0:
                avg_loss = running_loss / 100
                running_loss = 0.0
                lr_now = scheduler.get_last_lr()[0]
                print(f"[TRAIN] step={step} loss={avg_loss:.4f} lr={lr_now:.2e}")

            # Checkpoint + validation
            if step % CHECKPOINT_EVERY == 0:
                # Validation
                model.eval()
                val_loss = 0.0
                val_batches = 0
                with torch.no_grad():
                    for d_mel_v, c_mel_v in val_loader:
                        d_mel_v = d_mel_v.to(device)
                        c_mel_v = c_mel_v.to(device)
                        with torch.cuda.amp.autocast():
                            pred_v = model(d_mel_v)
                            val_loss += criterion(pred_v, c_mel_v).item()
                        val_batches += 1
                        if val_batches >= 50:  # fast validation
                            break

                val_loss /= max(val_batches, 1)
                print(f"[TRAIN] step={step} VAL loss={val_loss:.4f}")
                model.train()

                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss

                # Save checkpoint
                ckpt_path = ckpt_dir / f"step_{step:07d}.pt"
                torch.save({
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "val_loss": val_loss,
                    "best_val_loss": best_val_loss,
                }, ckpt_path)

                if is_best:
                    best_path = ckpt_dir / "best.pt"
                    torch.save(model.state_dict(), best_path)
                    print(f"[TRAIN] New best val loss: {val_loss:.4f} → saved to best.pt")

                # Keep only last 3 checkpoints to save space
                all_ckpts = sorted(ckpt_dir.glob("step_*.pt"))
                for old in all_ckpts[:-3]:
                    old.unlink()

                volume.commit()
                print(f"[TRAIN] Checkpoint saved + volume committed at step {step}")

    print(f"[TRAIN] Training complete. Final step: {step}")
    volume.commit()


# ── Modal functions ───────────────────────────────────────────────────────────

@app.function(
    image=image,
    gpu="A10G",
    volumes={VOLUME_PATH: volume},
    timeout=8 * 3600,  # 8 hours
)
def train(resume: bool = True):
    """Full training run on A10G (8-hour session). Resume from checkpoint by default."""
    run_training(resume=resume, max_steps=MAX_STEPS)


@app.function(
    image=image,
    gpu="T4",
    volumes={VOLUME_PATH: volume},
    timeout=600,  # 10 minutes
)
def smoke_test():
    """
    Quick smoke test on T4 — 20 steps to verify the model builds and trains.
    Run this before the first 8-hour A10G run to catch any issues cheaply.
    """
    import torch
    from src.mel_denoiser.model import MelDenoiser
    from src.mel_denoiser.audio_utils import CLIP_FRAMES, N_MELS

    print("[SMOKE] Building model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MelDenoiser().to(device)
    print(f"[SMOKE] Parameters: {model.count_parameters():,}")

    # Synthetic batch
    B, T, C = 4, CLIP_FRAMES, N_MELS
    x = torch.randn(B, T, C).to(device)
    y = torch.randn(B, T, C).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = torch.nn.L1Loss()

    losses = []
    for step in range(20):
        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            pred = model(x)
            loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    print(f"[SMOKE] Loss at step 0: {losses[0]:.4f}")
    print(f"[SMOKE] Loss at step 19: {losses[-1]:.4f}")

    # Attempt to load real data if splits exist
    splits_path = Path(VOLUME_PATH) / "splits" / "train.jsonl"
    if splits_path.exists():
        with open(splits_path) as f:
            n_train = sum(1 for _ in f)
        print(f"[SMOKE] Training clips available: {n_train}")
    else:
        print("[SMOKE] No splits found — run prepare_data first")

    print("[SMOKE] Smoke test passed!")
