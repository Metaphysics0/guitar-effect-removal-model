"""
Mel spectrogram constants and utilities.

All constants here are the single source of truth — import from here everywhere.
Must match HiFi-GAN vocoder config exactly.
"""

import numpy as np
import torch
import torchaudio

# === Audio / Mel constants ===
SAMPLE_RATE = 44100
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
F_MIN = 0.0
F_MAX = 22050.0  # Nyquist — matches BigVGAN-v2 44kHz/128mel/512hop config
CLIP_SECONDS = 4.0
CLIP_SAMPLES = int(CLIP_SECONDS * SAMPLE_RATE)  # 176400

# Frames per 4-second clip: ceil(CLIP_SAMPLES / HOP_LENGTH)
CLIP_FRAMES = (CLIP_SAMPLES + HOP_LENGTH - 1) // HOP_LENGTH  # 345


def compute_mel(
    waveform: torch.Tensor,
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    n_mels: int = N_MELS,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
) -> torch.Tensor:
    """
    Compute log-Mel spectrogram from a waveform tensor.

    Args:
        waveform: Shape (1, T) or (T,), float32, in range [-1, 1].
                  Must already be at `sample_rate` Hz.
        sample_rate: Sample rate (default 44100).
        n_fft: FFT window size (default 2048).
        hop_length: Hop size (default 512).
        n_mels: Number of Mel bins (default 128).
        f_min: Minimum frequency (default 0.0).
        f_max: Maximum frequency (default 8000.0).

    Returns:
        log_mel: Shape (n_mels, T_frames), float32.
                 ln(max(mel, 1e-5)) — natural log, matches BigVGAN-v2 convention.
    """
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    # Resample if needed
    if sample_rate != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(
            orig_freq=sample_rate, new_freq=SAMPLE_RATE
        )
        waveform = resampler(waveform)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=f_min,
        f_max=f_max,
        power=1.0,  # amplitude spectrogram (not power)
        norm="slaney",
        mel_scale="slaney",
    ).to(waveform.device)

    mel = mel_transform(waveform)  # (1, n_mels, T_frames)
    mel = mel.squeeze(0)           # (n_mels, T_frames)
    log_mel = torch.log(torch.clamp(mel, min=1e-5))
    return log_mel


def mel_to_batch(
    waveform: torch.Tensor,
    clip_frames: int = CLIP_FRAMES,
) -> tuple[torch.Tensor, int]:
    """
    Compute Mel and reshape into fixed-length clips for batch inference.

    Args:
        waveform: Shape (T,) or (1, T).
        clip_frames: Number of frames per clip.

    Returns:
        batch: Shape (B, clip_frames, N_MELS)
        n_frames: Total number of frames (for reconstruction)
    """
    log_mel = compute_mel(waveform)  # (N_MELS, T_frames)
    n_frames = log_mel.shape[1]

    # Pad to multiple of clip_frames
    pad_frames = (clip_frames - n_frames % clip_frames) % clip_frames
    if pad_frames > 0:
        log_mel = torch.nn.functional.pad(log_mel, (0, pad_frames))

    # Reshape: (N_MELS, padded_T) → (B, clip_frames, N_MELS)
    log_mel = log_mel.T  # (padded_T, N_MELS)
    n_clips = log_mel.shape[0] // clip_frames
    batch = log_mel.reshape(n_clips, clip_frames, N_MELS)
    return batch, n_frames
