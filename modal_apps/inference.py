"""
Deployed inference endpoint: DistortionRecoveryModel.

Converts distorted guitar audio → pseudo-DI (clean) audio using:
  Stage 1: MelDenoiser transformer (distorted mel → clean mel)
  Stage 2: HiFi-GAN vocoder (clean mel → waveform)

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
import sys
from pathlib import Path

import modal

# ── Volume ────────────────────────────────────────────────────────────────────
volume = modal.Volume.from_name("distortion-recovery-data", create_if_missing=True)
VOLUME_PATH = "/data"

# ── Image ─────────────────────────────────────────────────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "git")
    .pip_install(
        "torch>=2.2",
        "torchaudio>=2.2",
        "librosa>=0.10",
        "soundfile>=0.12",
        "numpy>=1.26",
        "matplotlib",
    )
    .run_commands(
        "git clone https://github.com/jik876/hifi-gan /hifi-gan",
        # Patch hardcoded 80-mel input to use h.num_mels
        "sed -i 's/Conv1d(80,/Conv1d(h.num_mels,/' /hifi-gan/models.py",
        # Patch librosa.filters.mel to use kwargs (positional args removed in librosa >= 0.9)
        "sed -i 's/librosa_mel_fn(sampling_rate, n_fft, num_mels, fmin, fmax)/librosa_mel_fn(sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax)/' /hifi-gan/meldataset.py",
        # Patch torch.stft: add return_complex=True and fix magnitude for complex output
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
        sys.path.insert(0, "/hifi-gan")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[DR] Device: {self.device}")

        # Load Stage 1: MelDenoiser
        self._load_mel_denoiser()

        # Load Stage 2: HiFi-GAN
        self._load_hifigan()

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

    def _load_hifigan(self):
        import torch
        from models import Generator

        from src.mel_denoiser.audio_utils import N_MELS, SAMPLE_RATE, N_FFT, HOP_LENGTH, F_MIN, F_MAX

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
        })()

        ckpt_dir = Path(VOLUME_PATH) / "checkpoints" / "hifigan"
        gen_ckpts = sorted(ckpt_dir.glob("g_*.pt"))

        if not gen_ckpts:
            raise FileNotFoundError(
                "No HiFi-GAN checkpoint found. "
                "Run train_hifigan.py first."
            )

        latest_g = gen_ckpts[-1]
        print(f"[DR] Loading HiFi-GAN from {latest_g.name}")
        state = torch.load(latest_g, map_location=self.device)

        self.hifigan = Generator(h).to(self.device)
        self.hifigan.load_state_dict(state["generator"])
        self.hifigan.eval()

        n_params = sum(p.numel() for p in self.hifigan.parameters() if p.requires_grad)
        print(f"[DR] HiFi-GAN loaded ({n_params:,} params)")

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
        import torchaudio
        import soundfile as sf
        import numpy as np

        from src.mel_denoiser.audio_utils import (
            compute_mel,
            SAMPLE_RATE,
            CLIP_SAMPLES,
            CLIP_FRAMES,
            N_MELS,
        )

        # Load audio
        audio_buf = io.BytesIO(audio_bytes)
        waveform, sr = torchaudio.load(audio_buf)

        # Convert to mono, resample to 44.1kHz
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
            waveform = resampler(waveform)

        audio = waveform.squeeze(0)  # (T,)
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
                # Stage 2: HiFi-GAN reconstruction
                # HiFi-GAN expects (B, N_MELS, T_frames)
                clean_mel_t = clean_mel.squeeze(0).T.unsqueeze(0)  # (1, N_MELS, T_frames)
                recovered = self.hifigan(clean_mel_t)  # (1, 1, T_audio)
                recovered = recovered.squeeze().cpu()  # (T_audio,)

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
