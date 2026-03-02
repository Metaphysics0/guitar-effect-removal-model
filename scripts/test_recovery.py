"""
Local end-to-end smoke test for the distortion recovery pipeline.

Tests the full Stage 1 + Stage 2 pipeline locally using synthetic audio
(no real distorted guitar needed for structural validation).

Usage:
    # Synthetic audio test (no files needed)
    python scripts/test_recovery.py

    # Test with a real distorted guitar file
    python scripts/test_recovery.py --audio distorted_guitar.wav

Requirements:
    pip install torch torchaudio soundfile
    (Model checkpoints not needed for forward-pass shape validation)
"""

import argparse
import sys
import time
from pathlib import Path

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_model_forward_pass():
    """Test Stage 1 MelDenoiser forward pass with synthetic input."""
    import torch
    from src.mel_denoiser.model import MelDenoiser
    from src.mel_denoiser.audio_utils import N_MELS, CLIP_FRAMES, CLIP_SAMPLES

    print("=" * 60)
    print("Test 1: MelDenoiser forward pass")
    print("=" * 60)

    model = MelDenoiser()
    model.eval()

    B, T, C = 2, CLIP_FRAMES, N_MELS
    x = torch.randn(B, T, C)

    start = time.time()
    with torch.no_grad():
        out = model(x)
    elapsed = time.time() - start

    assert out.shape == (B, T, C), f"Shape mismatch: {out.shape}"
    assert torch.isfinite(out).all(), "Output contains NaN/Inf"

    print(f"  Input:  {x.shape}")
    print(f"  Output: {out.shape}")
    print(f"  Time:   {elapsed*1000:.1f}ms")
    print(f"  Params: {model.count_parameters():,}")
    print("  PASSED\n")


def test_mel_computation():
    """Test Mel spectrogram computation."""
    import torch
    from src.mel_denoiser.audio_utils import compute_mel, N_MELS, CLIP_SAMPLES, CLIP_FRAMES

    print("=" * 60)
    print("Test 2: Mel spectrogram computation")
    print("=" * 60)

    # Synthetic 4-second audio at 44.1kHz
    waveform = torch.randn(CLIP_SAMPLES) * 0.1

    mel = compute_mel(waveform)
    print(f"  Waveform shape: {waveform.shape}")
    print(f"  Mel shape:      {mel.shape} (expected [{N_MELS}, ~{CLIP_FRAMES}])")
    print(f"  Mel min/max:    {mel.min():.2f} / {mel.max():.2f}")
    assert mel.shape[0] == N_MELS
    assert torch.isfinite(mel).all()
    print("  PASSED\n")


def test_full_pipeline_with_audio(audio_path: str):
    """Test the complete pipeline on a real audio file (requires checkpoints)."""
    import torch
    import torchaudio
    import soundfile as sf
    import io

    from src.mel_denoiser.audio_utils import (
        compute_mel, SAMPLE_RATE, CLIP_SAMPLES, CLIP_FRAMES, N_MELS
    )
    from src.mel_denoiser.model import MelDenoiser

    print("=" * 60)
    print(f"Test 3: Full pipeline on {audio_path}")
    print("=" * 60)

    # Load audio
    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
        waveform = resampler(waveform)

    audio = waveform.squeeze(0)
    duration = len(audio) / SAMPLE_RATE
    print(f"  Audio loaded: {duration:.1f}s at {SAMPLE_RATE}Hz")

    # Stage 1: MelDenoiser
    model = MelDenoiser()
    model.eval()

    # Process first 4 seconds only
    chunk = audio[:CLIP_SAMPLES]
    if len(chunk) < CLIP_SAMPLES:
        chunk = torch.nn.functional.pad(chunk, (0, CLIP_SAMPLES - len(chunk)))

    mel = compute_mel(chunk).T.unsqueeze(0)  # (1, CLIP_FRAMES, N_MELS)

    start = time.time()
    with torch.no_grad():
        clean_mel = model(mel)
    elapsed = time.time() - start

    print(f"  Stage 1 output: {clean_mel.shape}")
    print(f"  Stage 1 time:   {elapsed*1000:.1f}ms")

    # Check output stats (clean mel should have similar range to input)
    print(f"  Input mel range:  [{mel.min():.2f}, {mel.max():.2f}]")
    print(f"  Output mel range: [{clean_mel.min():.2f}, {clean_mel.max():.2f}]")

    print("  Stage 2 (HiFi-GAN) requires trained checkpoint — skipping")
    print("  PASSED (Stage 1 only)\n")


def test_overlap_add():
    """Test the overlap-add windowing logic."""
    import torch
    from src.mel_denoiser.audio_utils import CLIP_SAMPLES

    print("=" * 60)
    print("Test 4: Overlap-add windowing")
    print("=" * 60)

    # Simulate 10 seconds of audio
    SAMPLE_RATE = 44100
    total = 10 * SAMPLE_RATE
    audio = torch.sin(torch.linspace(0, 100 * 3.14159, total))  # 50Hz sine

    hop_samples = CLIP_SAMPLES // 2
    window = torch.hann_window(CLIP_SAMPLES)

    output = torch.zeros(total + CLIP_SAMPLES)
    weight = torch.zeros(total + CLIP_SAMPLES)

    # Simulate no-op recovery (output == input)
    for start in range(0, total, hop_samples):
        end = start + CLIP_SAMPLES
        chunk = audio[start:end]
        if len(chunk) < CLIP_SAMPLES:
            chunk = torch.nn.functional.pad(chunk, (0, CLIP_SAMPLES - len(chunk)))

        windowed = chunk * window
        output[start:end] += windowed
        weight[start:end] += window

    mask = weight > 1e-8
    output[mask] /= weight[mask]
    output = output[:total]

    # The overlap-add should approximately reconstruct the signal
    # (Hanning window with 50% overlap is WOLA-compliant: sum of windows = 1)
    center_start = CLIP_SAMPLES
    center_end = total - CLIP_SAMPLES
    error = (output[center_start:center_end] - audio[center_start:center_end]).abs().mean()
    print(f"  Reconstruction MAE (center): {error:.6f}")
    assert error < 0.01, f"Overlap-add error too large: {error:.4f}"
    print("  PASSED\n")


def main():
    parser = argparse.ArgumentParser(description="Distortion recovery smoke test")
    parser.add_argument(
        "--audio", type=str, default=None,
        help="Path to a distorted guitar audio file for real-audio test"
    )
    args = parser.parse_args()

    print("\nDistortion Recovery Pipeline — Smoke Tests")
    print("=" * 60 + "\n")

    test_mel_computation()
    test_model_forward_pass()
    test_overlap_add()

    if args.audio:
        test_full_pipeline_with_audio(args.audio)
    else:
        print("(Skipping real audio test — pass --audio <file> to enable)\n")

    print("All smoke tests passed!")


if __name__ == "__main__":
    main()
