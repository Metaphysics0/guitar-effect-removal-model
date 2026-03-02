"""
Stage 1 training: Mel Denoiser Transformer on A10G.

Usage:
    # Smoke test (5 min, T4)
    modal run modal_apps/train_mel_denoiser.py::smoke_test

    # Full training run (8 hours, A10G) — with W&B
    modal run modal_apps/train_mel_denoiser.py::train --use-wandb

    # Without W&B (or if wandb-secret not set)
    modal run modal_apps/train_mel_denoiser.py::train

    # Resume from latest checkpoint (default)
    modal run modal_apps/train_mel_denoiser.py::train --resume

W&B setup (one-time):
    modal secret create wandb-secret WANDB_API_KEY=<your-key>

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

# ── W&B secret (optional — training works fine without it) ───────────────────
def get_wandb_secret():
    try:
        return modal.Secret.from_name("wandb-secret")
    except Exception:
        return None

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
        "wandb",
        "matplotlib",  # for mel spectrogram image logging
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

WANDB_PROJECT = "distortion-recovery"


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
        import soundfile as sf
        from src.mel_denoiser.audio_utils import compute_mel, CLIP_FRAMES

        pair = self.pairs[idx]
        d_audio, _ = sf.read(pair["distorted"], dtype="float32", always_2d=False)
        c_audio, _ = sf.read(pair["clean"], dtype="float32", always_2d=False)

        d_mel = compute_mel(torch.from_numpy(d_audio))  # (N_MELS, T)
        c_mel = compute_mel(torch.from_numpy(c_audio))

        def fix_len(mel, n_frames=CLIP_FRAMES):
            if mel.shape[1] < n_frames:
                mel = torch.nn.functional.pad(mel, (0, n_frames - mel.shape[1]))
            return mel[:, :n_frames]

        return fix_len(d_mel).T, fix_len(c_mel).T  # (CLIP_FRAMES, N_MELS)


def build_dataloader(pairs: list[dict], batch_size: int, shuffle: bool = True):
    from torch.utils.data import DataLoader
    return DataLoader(
        MelPairDataset(pairs),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )


# ── W&B helpers ───────────────────────────────────────────────────────────────

def mel_to_image(mel: "torch.Tensor") -> "wandb.Image":
    """
    Convert a single log-Mel tensor (T, N_MELS) to a W&B Image.
    Flips vertically so low frequencies are at the bottom (standard convention).
    """
    import wandb
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6, 2), dpi=80)
    ax.imshow(
        mel.cpu().numpy().T,  # (N_MELS, T)
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="magma",
    )
    ax.set_xlabel("Time frames")
    ax.set_ylabel("Mel bins")
    ax.axis("off")
    plt.tight_layout(pad=0)
    img = wandb.Image(fig)
    plt.close(fig)
    return img


def log_mel_comparison(wandb_run, step: int, d_mel, pred_mel, c_mel):
    """
    Log a side-by-side mel comparison: distorted / predicted / target.
    Uses the first item in the batch.
    """
    try:
        wandb_run.log({
            "mel/distorted": mel_to_image(d_mel[0]),
            "mel/predicted": mel_to_image(pred_mel[0]),
            "mel/target_clean": mel_to_image(c_mel[0]),
        }, step=step)
    except Exception as e:
        print(f"[W&B] Image log failed: {e}")


# ── Training function ─────────────────────────────────────────────────────────

def run_training(resume: bool, max_steps: int, use_wandb: bool):
    """Core training loop — runs inside the Modal container."""
    import torch
    from torch import nn
    from src.mel_denoiser.model import MelDenoiser

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] Device: {device}")

    train_pairs = load_split("train")
    val_pairs = load_split("val")
    print(f"[TRAIN] Train clips: {len(train_pairs)}, Val clips: {len(val_pairs)}")

    train_loader = build_dataloader(train_pairs, BATCH_SIZE, shuffle=True)
    val_loader = build_dataloader(val_pairs, BATCH_SIZE, shuffle=False)

    model = MelDenoiser().to(device)
    print(f"[TRAIN] Parameters: {model.count_parameters():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=LR_DECAY)
    criterion = nn.L1Loss()
    scaler = torch.amp.GradScaler("cuda")

    ckpt_dir = Path(VOLUME_PATH) / "checkpoints" / "mel_denoiser"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    start_step = 0
    best_val_loss = float("inf")

    if resume:
        ckpts = sorted(ckpt_dir.glob("step_*.pt"))
        if ckpts:
            latest = ckpts[-1]
            print(f"[TRAIN] Resuming from {latest}")
            state = torch.load(latest, map_location=device, weights_only=True)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start_step = state["step"]
            best_val_loss = state.get("best_val_loss", float("inf"))
            print(f"[TRAIN] Resumed at step {start_step}")
        else:
            print("[TRAIN] No checkpoint found, starting fresh")

    # ── W&B init ──────────────────────────────────────────────────────────────
    wandb_run = None
    if use_wandb:
        wandb_key = os.environ.get("WANDB_API_KEY")
        if wandb_key:
            import wandb
            wandb_run = wandb.init(
                project=WANDB_PROJECT,
                name=f"mel-denoiser-base-step{start_step}",
                resume="allow",
                config={
                    "model": "MelDenoiser-Base",
                    "n_mels": 128,
                    "d_model": 256,
                    "n_heads": 8,
                    "n_blocks": 8,
                    "d_ff": 1024,
                    "kernel": 9,
                    "batch_size": BATCH_SIZE,
                    "lr": LR,
                    "lr_decay_per_step": LR_DECAY,
                    "max_steps": max_steps,
                    "train_clips": len(train_pairs),
                    "val_clips": len(val_pairs),
                    "params": model.count_parameters(),
                },
            )
            print(f"[W&B] Run: {wandb_run.url}")
        else:
            print("[W&B] WANDB_API_KEY not set — logging to console only")
            print("[W&B] To enable: modal secret create wandb-secret WANDB_API_KEY=<key>")

    # ── Training loop ─────────────────────────────────────────────────────────
    step = start_step
    running_loss = 0.0

    while step < max_steps:
        model.train()

        for d_mel, c_mel in train_loader:
            if step >= max_steps:
                break

            d_mel = d_mel.to(device)
            c_mel = c_mel.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                pred = model(d_mel)
                loss = criterion(pred, c_mel)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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

                if wandb_run:
                    wandb_run.log({
                        "train/loss": avg_loss,
                        "train/lr": lr_now,
                        "train/grad_norm": grad_norm.item(),
                    }, step=step)

            # ── Checkpoint + validation ────────────────────────────────────
            if step % CHECKPOINT_EVERY == 0:
                model.eval()
                val_loss = 0.0
                val_batches = 0
                last_batch = None

                with torch.no_grad():
                    for d_mel_v, c_mel_v in val_loader:
                        d_mel_v = d_mel_v.to(device)
                        c_mel_v = c_mel_v.to(device)
                        with torch.amp.autocast("cuda"):
                            pred_v = model(d_mel_v)
                            val_loss += criterion(pred_v, c_mel_v).item()
                        val_batches += 1
                        if val_batches == 1:
                            last_batch = (d_mel_v, pred_v.detach(), c_mel_v)
                        if val_batches >= 50:
                            break

                val_loss /= max(val_batches, 1)
                print(f"[TRAIN] step={step} VAL loss={val_loss:.4f}")
                model.train()

                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss

                if wandb_run:
                    log_data = {
                        "val/loss": val_loss,
                        "val/best_loss": best_val_loss,
                    }
                    # Log mel spectrograms every 2500 steps (5 images per 8h run)
                    if last_batch is not None and step % 2500 == 0:
                        d_b, p_b, c_b = last_batch
                        log_mel_comparison(wandb_run, step, d_b, p_b, c_b)
                    wandb_run.log(log_data, step=step)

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
                    torch.save(model.state_dict(), ckpt_dir / "best.pt")
                    print(f"[TRAIN] New best: {val_loss:.4f} → best.pt")

                # Keep only last 3 checkpoints
                for old in sorted(ckpt_dir.glob("step_*.pt"))[:-3]:
                    old.unlink()

                volume.commit()
                print(f"[TRAIN] Checkpoint + volume committed at step {step}")

    print(f"[TRAIN] Training complete. Final step: {step}")
    if wandb_run:
        wandb_run.finish()
    volume.commit()


# ── Modal functions ───────────────────────────────────────────────────────────

_secrets = [s for s in [get_wandb_secret()] if s is not None]

@app.function(
    image=image,
    gpu="A10G",
    volumes={VOLUME_PATH: volume},
    secrets=_secrets,
    timeout=8 * 3600,
)
def train(resume: bool = True, use_wandb: bool = False):
    """
    Full training run on A10G (8-hour session).

    Args:
        resume:    Resume from latest checkpoint (default True).
        use_wandb: Enable Weights & Biases logging.
                   Requires: modal secret create wandb-secret WANDB_API_KEY=<key>
    """
    run_training(resume=resume, max_steps=MAX_STEPS, use_wandb=use_wandb)


@app.function(
    image=image,
    gpu="T4",
    volumes={VOLUME_PATH: volume},
    timeout=600,
)
def smoke_test():
    """Quick smoke test on T4 — 20 steps to verify model builds and trains."""
    import torch
    from src.mel_denoiser.model import MelDenoiser
    from src.mel_denoiser.audio_utils import CLIP_FRAMES, N_MELS

    print("[SMOKE] Building model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MelDenoiser().to(device)
    print(f"[SMOKE] Parameters: {model.count_parameters():,}")

    B, T, C = 4, CLIP_FRAMES, N_MELS
    x = torch.randn(B, T, C).to(device)
    y = torch.randn(B, T, C).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = torch.nn.L1Loss()

    losses = []
    for _ in range(20):
        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):
            pred = model(x)
            loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    print(f"[SMOKE] Loss at step 0: {losses[0]:.4f}")
    print(f"[SMOKE] Loss at step 19: {losses[-1]:.4f}")

    splits_path = Path(VOLUME_PATH) / "splits" / "train.jsonl"
    if splits_path.exists():
        with open(splits_path) as f:
            n_train = sum(1 for _ in f)
        print(f"[SMOKE] Training clips available: {n_train}")
    else:
        print("[SMOKE] No splits found — run prepare_data first")

    print("[SMOKE] Smoke test passed!")
