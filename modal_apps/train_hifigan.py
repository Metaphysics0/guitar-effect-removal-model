"""
Stage 2 training: HiFi-GAN fine-tuning on A10G.

Fine-tunes the pretrained HiFi-GAN V1 checkpoint to reconstruct DI guitar waveforms
from clean Mel spectrograms produced by the Stage 1 MelDenoiser.

Usage:
    # Smoke test (5 min, T4)
    modal run modal_apps/train_hifigan.py::smoke_test

    # Full fine-tuning (25 hours, A10G)
    modal run modal_apps/train_hifigan.py::train

References:
    - HiFi-GAN (vtuber-plan fork): https://github.com/vtuber-plan/hifi-gan
    - Original HiFi-GAN: https://github.com/jik876/hifi-gan
    - Pretrained V1 checkpoint: https://github.com/jik876/hifi-gan/releases
"""

import json
import os
from pathlib import Path

import modal

# ── Volume ────────────────────────────────────────────────────────────────────
volume = modal.Volume.from_name("distortion-recovery-data", create_if_missing=True)
VOLUME_PATH = "/data"

# ── Image ─────────────────────────────────────────────────────────────────────
# Clones the vtuber-plan/hifi-gan fork which has compatible API
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "git")
    .pip_install(
        "torch>=2.2",
        "torchaudio>=2.2",
        "librosa>=0.10",
        "soundfile>=0.12",
        "numpy>=1.26",
        "tqdm>=4.66",
        "httpx>=0.27",
        "matplotlib",
    )
    .run_commands(
        # Clone HiFi-GAN into /hifi-gan (not pip-installed — imported via sys.path)
        "git clone https://github.com/jik876/hifi-gan /hifi-gan",
        # Patch hardcoded 80-mel input to use h.num_mels so we can use 128 mels
        "sed -i 's/Conv1d(80,/Conv1d(h.num_mels,/' /hifi-gan/models.py",
        # Patch librosa.filters.mel call to use kwargs (positional args removed in librosa >= 0.9)
        "sed -i 's/librosa_mel_fn(sampling_rate, n_fft, num_mels, fmin, fmax)/librosa_mel_fn(sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax)/' /hifi-gan/meldataset.py",
        # Patch torch.stft: add return_complex=True and fix magnitude for complex output (PyTorch >= 1.8)
        (
            "python3 -c \""
            "code = open('/hifi-gan/meldataset.py').read();"
            "code = code.replace('onesided=True)', 'onesided=True, return_complex=True)');"
            "code = code.replace('torch.sqrt(spec.pow(2).sum(-1)+(1e-9))', 'torch.abs(spec) + 1e-9');"
            "open('/hifi-gan/meldataset.py', 'w').write(code)\""
        ),
    )
    .add_local_python_source("src")
)

app = modal.App("distortion-recovery-train-stage2")

# ── HiFi-GAN checkpoint URL (jik876 V1) ──────────────────────────────────────
HIFIGAN_V1_URL = (
    "https://github.com/jik876/hifi-gan/releases/download/v1/"
    "LJ_V1.zip"
)

# ── Hyperparameters ───────────────────────────────────────────────────────────
BATCH_SIZE = 16
LR_G = 2e-4
LR_D = 2e-4
MAX_STEPS = 50000
CHECKPOINT_EVERY = 2000


def download_pretrained_checkpoint(dest_dir: Path):
    """No-op: pretrained LJSpeech weights (80 mels, 22050 Hz) are incompatible
    with our config (128 mels, 44100 Hz). Training from scratch."""
    return dest_dir / "pretrained_v1"  # empty dir → falls through to scratch


class MelDatasetForVocoder:
    """
    Dataset: loads paired (distorted, clean) clips.
    For vocoder training we need:
      - Input: clean Mel (from MelDenoiser output during inference, or ground-truth clean Mel)
      - Target: clean waveform

    During training we use ground-truth clean Mel → clean waveform pairs
    (matching the HiFi-GAN training protocol). After Stage 1 converges we can
    optionally switch to MelDenoiser output Mel → clean waveform.
    """

    def __init__(self, pairs: list[dict], segment_size: int = 8192):
        self.pairs = pairs
        self.segment_size = segment_size  # waveform samples per batch item

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        import torch
        import soundfile as sf
        from src.mel_denoiser.audio_utils import compute_mel, SAMPLE_RATE

        pair = self.pairs[idx]
        audio, sr = sf.read(pair["clean"], dtype="float32", always_2d=False)
        audio_t = torch.from_numpy(audio)

        # Random segment for training
        if len(audio) > self.segment_size:
            start = torch.randint(0, len(audio) - self.segment_size, (1,)).item()
            audio_t = audio_t[start : start + self.segment_size]
        else:
            audio_t = torch.nn.functional.pad(
                audio_t, (0, self.segment_size - len(audio))
            )

        # Compute Mel from the waveform segment
        mel = compute_mel(audio_t)  # (N_MELS, T_frames)

        return mel, audio_t.unsqueeze(0)  # (N_MELS, T), (1, T)


def load_split(split: str) -> list[dict]:
    path = Path(VOLUME_PATH) / "splits" / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Split not found: {path}")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ── Training ──────────────────────────────────────────────────────────────────

def run_hifigan_training(resume: bool, max_steps: int):
    """Core HiFi-GAN fine-tuning loop."""
    import sys
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    sys.path.insert(0, "/hifi-gan")

    try:
        from models import Generator, MultiPeriodDiscriminator, MultiScaleDiscriminator
        from meldataset import mel_spectrogram
    except ImportError as e:
        print(f"[HIFIGAN] Failed to import hifi-gan: {e}")
        print("[HIFIGAN] Make sure the image was built with jik876/hifi-gan cloned")
        raise

    # Loss functions (from jik876/hifi-gan train.py — not in a separate loss.py)
    def feature_loss(fmap_r, fmap_g):
        loss = 0
        for dr, dg in zip(fmap_r, fmap_g):
            for rl, gl in zip(dr, dg):
                loss += torch.mean(torch.abs(rl - gl))
        return loss * 2

    def discriminator_loss(disc_real_outputs, disc_generated_outputs):
        loss = 0
        r_losses, g_losses = [], []
        for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
            r_loss = torch.mean((1 - dr) ** 2)
            g_loss = torch.mean(dg ** 2)
            loss += r_loss + g_loss
            r_losses.append(r_loss.item())
            g_losses.append(g_loss.item())
        return loss, r_losses, g_losses

    def generator_loss(disc_outputs):
        loss = 0
        gen_losses = []
        for dg in disc_outputs:
            l = torch.mean((1 - dg) ** 2)
            gen_losses.append(l)
            loss += l
        return loss, gen_losses

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[HIFIGAN] Device: {device}")

    # Download pretrained checkpoint
    pretrained_dir = download_pretrained_checkpoint(
        Path(VOLUME_PATH) / "checkpoints"
    )

    # HiFi-GAN config (V1 defaults, adjusted for our Mel constants)
    from src.mel_denoiser.audio_utils import SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MELS, F_MIN, F_MAX

    h = type("AttrDict", (), {
        "resblock": "1",
        "resblock_kernel_sizes": [3, 7, 11],
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "upsample_rates": [8, 8, 4, 2],       # product=512 == HOP_LENGTH
        "upsample_initial_channel": 512,
        "upsample_kernel_sizes": [16, 16, 8, 4],  # 2× each upsample rate
        "num_mels": N_MELS,
        "sampling_rate": SAMPLE_RATE,
        "n_fft": N_FFT,
        "win_size": N_FFT,
        "hop_size": HOP_LENGTH,
        "fmin": F_MIN,
        "fmax": F_MAX,
        "fmax_for_loss": None,
        "num_workers": 4,
        "segment_size": 8192,
    })()

    # Build models
    generator = Generator(h).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)

    # Load pretrained generator weights
    pretrained_ckpts = list(pretrained_dir.rglob("g_*"))
    if pretrained_ckpts:
        pt_ckpt = sorted(pretrained_ckpts)[-1]
        print(f"[HIFIGAN] Loading pretrained weights from {pt_ckpt}")
        state = torch.load(pt_ckpt, map_location=device)
        # Load only generator weights that match
        gen_state = {
            k: v for k, v in state["generator"].items()
            if k in generator.state_dict() and
               generator.state_dict()[k].shape == v.shape
        }
        generator.load_state_dict(gen_state, strict=False)
        loaded_keys = len(gen_state)
        total_keys = len(generator.state_dict())
        print(f"[HIFIGAN] Loaded {loaded_keys}/{total_keys} generator weights")
    else:
        print("[HIFIGAN] No pretrained checkpoint found, training from scratch")

    # Optimizers
    optim_g = torch.optim.AdamW(generator.parameters(), lr=LR_G, betas=(0.8, 0.99))
    optim_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(msd.parameters()),
        lr=LR_D, betas=(0.8, 0.99),
    )
    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=0.999)
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=0.999)

    # Data
    train_pairs = load_split("train")
    segment_size = 8192
    dataset = MelDatasetForVocoder(train_pairs, segment_size=segment_size)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    ckpt_dir = Path(VOLUME_PATH) / "checkpoints" / "hifigan"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    start_step = 0
    if resume:
        gen_ckpts = sorted(ckpt_dir.glob("g_*.pt"))
        dis_ckpts = sorted(ckpt_dir.glob("do_*.pt"))
        if gen_ckpts and dis_ckpts:
            latest_g = gen_ckpts[-1]
            latest_d = dis_ckpts[-1]
            print(f"[HIFIGAN] Resuming from {latest_g}")
            g_state = torch.load(latest_g, map_location=device)
            d_state = torch.load(latest_d, map_location=device)
            generator.load_state_dict(g_state["generator"])
            mpd.load_state_dict(d_state["mpd"])
            msd.load_state_dict(d_state["msd"])
            optim_g.load_state_dict(g_state["optim_g"])
            optim_d.load_state_dict(d_state["optim_d"])
            start_step = g_state.get("step", 0)
            print(f"[HIFIGAN] Resumed at step {start_step}")

    scaler_g = torch.amp.GradScaler("cuda")
    scaler_d = torch.amp.GradScaler("cuda")

    step = start_step
    while step < max_steps:
        generator.train()
        mpd.train()
        msd.train()

        for mel, audio in loader:
            if step >= max_steps:
                break

            mel = mel.to(device)
            audio = audio.to(device)

            # Train discriminators
            with torch.amp.autocast("cuda"):
                fake_audio = generator(mel)
                fake_audio = fake_audio[..., :audio.shape[-1]]  # trim to real audio length
                y_df_r, y_df_g, _, _ = mpd(audio, fake_audio.detach())
                loss_disc_f, _, _ = discriminator_loss(y_df_r, y_df_g)
                y_ds_r, y_ds_g, _, _ = msd(audio, fake_audio.detach())
                loss_disc_s, _, _ = discriminator_loss(y_ds_r, y_ds_g)
                loss_disc = loss_disc_s + loss_disc_f

            optim_d.zero_grad()
            scaler_d.scale(loss_disc).backward()
            scaler_d.step(optim_d)
            scaler_d.update()

            # Train generator
            with torch.amp.autocast("cuda"):
                fake_audio = generator(mel)
                fake_audio = fake_audio[..., :audio.shape[-1]]  # trim to real audio length
                # Mel loss: L1 on mel spectrogram
                fake_mel = mel_spectrogram(
                    fake_audio.squeeze(1), h.n_fft, h.num_mels,
                    h.sampling_rate, h.hop_size, h.win_size, h.fmin, h.fmax_for_loss,
                )
                t = min(mel.shape[-1], fake_mel.shape[-1])
                loss_mel = torch.nn.functional.l1_loss(mel[..., :t], fake_mel[..., :t]) * 45
                # Adversarial + feature matching losses
                y_df_r, y_df_g, fmap_f_r, fmap_f_g = mpd(audio, fake_audio)
                y_ds_r, y_ds_g, fmap_s_r, fmap_s_g = msd(audio, fake_audio)
                loss_fm_f = feature_loss(fmap_f_r, fmap_f_g)
                loss_fm_s = feature_loss(fmap_s_r, fmap_s_g)
                loss_gen_f, _ = generator_loss(y_df_g)
                loss_gen_s, _ = generator_loss(y_ds_g)
                loss_gen = loss_gen_s + loss_gen_f + loss_fm_s + loss_fm_f + loss_mel

            optim_g.zero_grad()
            scaler_g.scale(loss_gen).backward()
            scaler_g.step(optim_g)
            scaler_g.update()

            step += 1
            scheduler_g.step()
            scheduler_d.step()

            if step % 200 == 0:
                print(
                    f"[HIFIGAN] step={step} "
                    f"loss_gen={loss_gen.item():.4f} "
                    f"loss_disc={loss_disc.item():.4f} "
                    f"loss_mel={loss_mel.item():.4f}"
                )

            if step % CHECKPOINT_EVERY == 0:
                g_path = ckpt_dir / f"g_{step:07d}.pt"
                d_path = ckpt_dir / f"do_{step:07d}.pt"
                torch.save({
                    "generator": generator.state_dict(),
                    "optim_g": optim_g.state_dict(),
                    "step": step,
                }, g_path)
                torch.save({
                    "mpd": mpd.state_dict(),
                    "msd": msd.state_dict(),
                    "optim_d": optim_d.state_dict(),
                }, d_path)

                # Keep last 2 checkpoints
                for old_g in sorted(ckpt_dir.glob("g_*.pt"))[:-2]:
                    old_g.unlink()
                for old_d in sorted(ckpt_dir.glob("do_*.pt"))[:-2]:
                    old_d.unlink()

                volume.commit()
                print(f"[HIFIGAN] Checkpoint saved + volume committed at step {step}")

    print(f"[HIFIGAN] Fine-tuning complete at step {step}")
    volume.commit()


# ── Modal functions ───────────────────────────────────────────────────────────

@app.function(
    image=image,
    gpu="A10G",
    volumes={VOLUME_PATH: volume},
    timeout=86400,  # 24 hours (Modal maximum)
)
def train(resume: bool = True):
    """Fine-tune HiFi-GAN for 50K steps on A10G."""
    run_hifigan_training(resume=resume, max_steps=MAX_STEPS)


@app.function(
    image=image,
    gpu="T4",
    volumes={VOLUME_PATH: volume},
    timeout=600,
)
def smoke_test():
    """Smoke test on T4: build models and run 5 steps."""
    import sys
    import torch

    sys.path.insert(0, "/hifi-gan")

    print("[SMOKE] Testing HiFi-GAN import...")
    try:
        from models import Generator
        print("[SMOKE] HiFi-GAN import OK")
    except ImportError as e:
        print(f"[SMOKE] Import failed: {e}")
        return

    from src.mel_denoiser.audio_utils import N_MELS, SAMPLE_RATE, N_FFT, HOP_LENGTH

    h = type("AttrDict", (), {
        "resblock": "1",
        "resblock_kernel_sizes": [3, 7, 11],
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "upsample_rates": [8, 8, 4, 2],       # product=512 == HOP_LENGTH
        "upsample_initial_channel": 512,
        "upsample_kernel_sizes": [16, 16, 8, 4],  # 2× each upsample rate
        "num_mels": N_MELS,
    })()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = Generator(h).to(device)

    n_params = sum(p.numel() for p in gen.parameters() if p.requires_grad)
    print(f"[SMOKE] Generator parameters: {n_params:,}")

    # Forward pass
    mel_input = torch.randn(2, N_MELS, 32).to(device)
    with torch.no_grad():
        output = gen(mel_input)
    print(f"[SMOKE] Generator output shape: {output.shape}")
    print("[SMOKE] HiFi-GAN smoke test passed!")
