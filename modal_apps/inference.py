"""
Deployed inference endpoint: DistortionRecoveryModel.

Converts distorted guitar audio → pseudo-DI (clean) audio using:
  Stage 1: MelDenoiser transformer (distorted mel → clean mel)
  Stage 2: BigVGAN-v2 vocoder (clean mel → waveform, pre-trained NVIDIA weights)

Called from fretwise-inference orchestrator as an optional preprocessing step.

Deploy:
    modal deploy modal_apps/inference.py

Local smoke test (requires deployed checkpoints on volume):
    modal run modal_apps/inference.py::recover_local --audio-path distorted.wav

Usage from orchestrator (after deploy):
    DistortionRecoveryModel = modal.Cls.from_name(
        "distortion-recovery", "DistortionRecoveryModel"
    )
    clean_audio_bytes = DistortionRecoveryModel().recover.remote(distorted_audio_bytes)
"""

import io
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
        "bigvgan",
    )
    .add_local_python_source("src")
)

app = modal.App("distortion-recovery")

# ── Inference class ───────────────────────────────────────────────────────────

@app.cls(
    image=image,
    gpu="T4",
    volumes={VOLUME_PATH: volume},
    scaledown_window=120,  # Keep warm for 2 minutes
    timeout=300,
)
class DistortionRecoveryModel:
    """
    Distortion recovery inference model.

    Stage 1: MelDenoiser transformer (distorted mel → clean mel)
    Stage 2: HiFi-GAN vocoder (clean mel → waveform)

    Processes arbitrary-length audio using overlapping 4-second windows (50% overlap)
    with Hanning window cross-fade for seamless reconstruction.
    """

    @modal.enter()
    def load_models(self):
        """Load checkpoints on container startup (cached across calls)."""
        import torch

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[DR] Device: {self.device}")

        # Load Stage 1: MelDenoiser
        self._load_mel_denoiser()

        # Load Stage 2: BigVGAN-v2 pre-trained vocoder
        self._load_bigvgan()

        print("[DR] Models loaded successfully")

    def _load_mel_denoiser(self):
        import torch
        from src.mel_denoiser.model import MelDenoiser

        ckpt_dir = Path(VOLUME_PATH) / "checkpoints" / "mel_denoiser"
        best_ckpt = ckpt_dir / "best.pt"
        latest_ckpts = sorted(ckpt_dir.glob("step_*.pt"))

        if best_ckpt.exists():
            print(f"[DR] Loading MelDenoiser from best.pt")
            state_dict = torch.load(best_ckpt, map_location=self.device)
        elif latest_ckpts:
            latest = latest_ckpts[-1]
            print(f"[DR] Loading MelDenoiser from {latest.name}")
            state = torch.load(latest, map_location=self.device)
            state_dict = state["model"]
        else:
            raise FileNotFoundError(
                "No MelDenoiser checkpoint found. "
                "Run train_mel_denoiser.py first."
            )

        self.mel_denoiser = MelDenoiser().to(self.device)
        self.mel_denoiser.load_state_dict(state_dict)
        self.mel_denoiser.eval()

        n_params = self.mel_denoiser.count_parameters()
        print(f"[DR] MelDenoiser loaded ({n_params:,} params)")

    def _load_bigvgan(self):
        """
        Load BigVGAN-v2 pre-trained vocoder (nvidia/bigvgan_v2_44khz_128mel_512hop).

        Matches our mel config exactly:
          sample_rate=44100, n_fft=2048, hop=512, n_mels=128, fmax=22050, ln compression
        No training required — uses NVIDIA's publicly released weights.
        """
        import bigvgan

        self.bigvgan = bigvgan.BigVGAN.from_pretrained(
            "nvidia/bigvgan_v2_44khz_128mel_512hop",
            use_cuda_kernel=False,
        )
        self.bigvgan.remove_weight_norm()
        self.bigvgan.eval()
        self.bigvgan = self.bigvgan.to(self.device)

        n_params = sum(p.numel() for p in self.bigvgan.parameters())
        print(f"[DR] BigVGAN-v2 loaded ({n_params:,} params)")

    @modal.method()
    def recover(self, audio_bytes: bytes) -> bytes:
        """
        Convert distorted guitar audio to pseudo-DI (clean) audio.

        Args:
            audio_bytes: Raw audio file bytes (WAV, MP3, FLAC, etc.)

        Returns:
            WAV bytes of the recovered (pseudo-DI) audio at 44.1kHz mono.
        """
        import torch
        import librosa
        import soundfile as sf
        import numpy as np

        from src.mel_denoiser.audio_utils import (
            compute_mel,
            SAMPLE_RATE,
            CLIP_SAMPLES,
            CLIP_FRAMES,
            N_MELS,
        )

        # Load audio — librosa handles MP3/WAV/FLAC via ffmpeg, no torchcodec needed
        audio_np, sr = librosa.load(io.BytesIO(audio_bytes), sr=SAMPLE_RATE, mono=True)
        audio = torch.from_numpy(audio_np)  # (T,)
        total_samples = len(audio)
        print(f"[DR] Input: {total_samples / SAMPLE_RATE:.1f}s at {SAMPLE_RATE}Hz")

        # Overlap-add parameters (50% overlap, Hanning window)
        hop_samples = CLIP_SAMPLES // 2
        window = torch.hann_window(CLIP_SAMPLES)

        # Output accumulation buffer
        output = torch.zeros(total_samples + CLIP_SAMPLES)
        weight = torch.zeros(total_samples + CLIP_SAMPLES)

        # Process in overlapping windows
        starts = list(range(0, total_samples, hop_samples))
        for i, start in enumerate(starts):
            # Extract and pad chunk to CLIP_SAMPLES
            end = start + CLIP_SAMPLES
            chunk = audio[start:end]
            if len(chunk) < CLIP_SAMPLES:
                chunk = torch.nn.functional.pad(chunk, (0, CLIP_SAMPLES - len(chunk)))

            # Stage 1: Compute mel → denoise
            mel = compute_mel(chunk).T  # (CLIP_FRAMES, N_MELS)
            mel = mel.unsqueeze(0).to(self.device)  # (1, CLIP_FRAMES, N_MELS)

            with torch.no_grad():
                clean_mel = self.mel_denoiser(mel)  # (1, CLIP_FRAMES, N_MELS)
                # Stage 2: BigVGAN-v2 reconstruction
                # BigVGAN expects (B, N_MELS, T_frames) in natural log scale
                clean_mel_t = clean_mel.squeeze(0).T.unsqueeze(0)  # (1, N_MELS, T_frames)
                recovered = self.bigvgan(clean_mel_t)               # (1, 1, T_audio)
                recovered = recovered.squeeze().cpu()               # (T_audio,)

            # Apply Hanning window and overlap-add
            recovered_len = min(len(recovered), CLIP_SAMPLES)
            recovered = recovered[:recovered_len]
            if len(recovered) < CLIP_SAMPLES:
                recovered = torch.nn.functional.pad(
                    recovered, (0, CLIP_SAMPLES - len(recovered))
                )

            windowed = recovered * window
            output[start : start + CLIP_SAMPLES] += windowed
            weight[start : start + CLIP_SAMPLES] += window

        # Normalize by accumulated window weights (avoid div by zero)
        mask = weight > 1e-8
        output[mask] /= weight[mask]

        # Trim to original length
        output = output[:total_samples]

        # Peak-normalize to prevent clipping
        peak = output.abs().max()
        if peak > 1.0:
            output = output / peak

        # Encode as WAV bytes
        out_buf = io.BytesIO()
        sf.write(out_buf, output.numpy(), SAMPLE_RATE, format="WAV", subtype="PCM_16")
        out_buf.seek(0)
        wav_bytes = out_buf.read()

        print(f"[DR] Recovery complete: {len(wav_bytes) / 1024:.1f} KB WAV")
        return wav_bytes


# ── Local smoke test ──────────────────────────────────────────────────────────

@app.local_entrypoint()
def recover_local(audio_path: str):
    """
    Local smoke test for the deployed endpoint.

    Usage:
        modal run modal_apps/inference.py::recover_local --audio-path distorted.wav

    Output saved as: <audio_path>_recovered.wav
    """
    audio_path_obj = Path(audio_path)
    if not audio_path_obj.exists():
        print(f"Error: File not found: {audio_path}")
        return

    audio_bytes = audio_path_obj.read_bytes()
    print(f"[LOCAL] Processing: {audio_path} ({len(audio_bytes) / 1024:.1f} KB)")

    model = DistortionRecoveryModel()
    recovered_bytes = model.recover.remote(audio_bytes)

    out_path = audio_path_obj.with_stem(audio_path_obj.stem + "_recovered")
    out_path.write_bytes(recovered_bytes)
    print(f"[LOCAL] Saved recovered audio to: {out_path}")
    print(f"[LOCAL] Output size: {len(recovered_bytes) / 1024:.1f} KB")
