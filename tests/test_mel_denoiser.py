"""
CPU unit tests for the MelDenoiser model.

Run:
    pytest tests/test_mel_denoiser.py -v

Tests:
    - Output shape matches input
    - Parameter count is ~45.9M (Base config)
    - L1 loss decreases over 10 gradient steps
    - Mel computation produces correct shape
"""

import math
import pytest
import torch
import torch.nn as nn


# ── Model tests ───────────────────────────────────────────────────────────────

class TestMelDenoiserShape:
    def setup_method(self):
        from src.mel_denoiser.model import MelDenoiser
        from src.mel_denoiser.audio_utils import N_MELS, CLIP_FRAMES
        self.model = MelDenoiser()
        self.n_mels = N_MELS
        self.clip_frames = CLIP_FRAMES

    def test_output_shape_matches_input(self):
        """Output shape (B, T, N_MELS) must match input shape."""
        B, T, C = 2, self.clip_frames, self.n_mels
        x = torch.randn(B, T, C)
        with torch.no_grad():
            out = self.model(x)
        assert out.shape == (B, T, C), f"Expected {(B, T, C)}, got {out.shape}"

    def test_batch_size_1(self):
        """Single-item batch inference."""
        x = torch.randn(1, self.clip_frames, self.n_mels)
        with torch.no_grad():
            out = self.model(x)
        assert out.shape == (1, self.clip_frames, self.n_mels)

    def test_different_sequence_lengths(self):
        """Model handles variable sequence lengths (up to max_len=4096)."""
        for T in [128, 256, 345, 512]:
            x = torch.randn(1, T, self.n_mels)
            with torch.no_grad():
                out = self.model(x)
            assert out.shape == (1, T, self.n_mels), f"Failed at T={T}"

    def test_output_is_float32(self):
        """Output dtype should match input (float32)."""
        x = torch.randn(2, self.clip_frames, self.n_mels)
        with torch.no_grad():
            out = self.model(x)
        assert out.dtype == torch.float32


class TestMelDenoiserParameters:
    def setup_method(self):
        from src.mel_denoiser.model import MelDenoiser
        self.model = MelDenoiser()

    def test_parameter_count_base(self):
        """Base config should be in the ~35M–50M parameter range."""
        n_params = self.model.count_parameters()
        print(f"\nParameter count: {n_params:,}")
        assert 35_000_000 <= n_params <= 50_000_000, (
            f"Expected ~35–50M params, got {n_params:,}"
        )

    def test_all_params_require_grad(self):
        """All parameters should have requires_grad=True by default."""
        for name, param in self.model.named_parameters():
            assert param.requires_grad, f"Parameter {name} does not require grad"

    def test_n_blocks(self):
        """Base config should have 8 transformer blocks."""
        assert len(self.model.blocks) == 8

    def test_d_model(self):
        """Base config d_model = 256."""
        assert self.model.d_model == 256


class TestMelDenoiserTraining:
    def setup_method(self):
        from src.mel_denoiser.model import MelDenoiser
        from src.mel_denoiser.audio_utils import N_MELS, CLIP_FRAMES
        self.model = MelDenoiser()
        self.n_mels = N_MELS
        self.clip_frames = CLIP_FRAMES

    def test_loss_decreases_over_10_steps(self):
        """L1 loss should decrease when training on a fixed batch."""
        B, T, C = 2, self.clip_frames, self.n_mels
        x = torch.randn(B, T, C)
        y = torch.randn(B, T, C)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        criterion = nn.L1Loss()

        losses = []
        self.model.train()
        for _ in range(10):
            optimizer.zero_grad()
            pred = self.model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Loss should decrease from first to last step
        assert losses[-1] < losses[0], (
            f"Loss did not decrease: {losses[0]:.4f} → {losses[-1]:.4f}"
        )

    def test_gradient_flow(self):
        """All parameters should receive gradients after a backward pass."""
        x = torch.randn(1, self.clip_frames, self.n_mels)
        y = torch.randn(1, self.clip_frames, self.n_mels)

        criterion = nn.L1Loss()
        pred = self.model(x)
        loss = criterion(pred, y)
        loss.backward()

        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"

    def test_loss_is_scalar(self):
        """L1 loss should produce a scalar tensor."""
        x = torch.randn(2, self.clip_frames, self.n_mels)
        y = torch.randn(2, self.clip_frames, self.n_mels)
        criterion = nn.L1Loss()
        pred = self.model(x)
        loss = criterion(pred, y)
        assert loss.dim() == 0, f"Expected scalar loss, got shape {loss.shape}"


# ── Audio utils tests ─────────────────────────────────────────────────────────

class TestAudioUtils:
    def test_compute_mel_shape(self):
        """compute_mel returns (N_MELS, T_frames)."""
        from src.mel_denoiser.audio_utils import compute_mel, N_MELS, CLIP_SAMPLES

        waveform = torch.randn(CLIP_SAMPLES)
        mel = compute_mel(waveform)
        assert mel.shape[0] == N_MELS
        assert mel.shape[1] > 0

    def test_compute_mel_2d_input(self):
        """compute_mel handles (1, T) input as well."""
        from src.mel_denoiser.audio_utils import compute_mel, N_MELS, CLIP_SAMPLES

        waveform = torch.randn(1, CLIP_SAMPLES)
        mel = compute_mel(waveform)
        assert mel.shape[0] == N_MELS

    def test_compute_mel_output_range(self):
        """log-Mel values should be finite and bounded below (log10(1e-5) ≈ -5)."""
        from src.mel_denoiser.audio_utils import compute_mel, CLIP_SAMPLES

        waveform = torch.randn(CLIP_SAMPLES)
        mel = compute_mel(waveform)
        assert torch.isfinite(mel).all(), "Mel contains non-finite values"
        assert mel.min() >= math.log10(1e-5) - 0.01, "Mel values below expected floor"

    def test_clip_frames_constant(self):
        """CLIP_FRAMES should be consistent with CLIP_SAMPLES and HOP_LENGTH."""
        from src.mel_denoiser.audio_utils import (
            CLIP_FRAMES, CLIP_SAMPLES, HOP_LENGTH, compute_mel
        )

        waveform = torch.randn(CLIP_SAMPLES)
        mel = compute_mel(waveform)
        # Allow off by 1 due to padding/windowing
        assert abs(mel.shape[1] - CLIP_FRAMES) <= 1, (
            f"CLIP_FRAMES={CLIP_FRAMES} but mel has {mel.shape[1]} frames"
        )

    def test_mel_to_batch(self):
        """mel_to_batch correctly reshapes mel into clips."""
        from src.mel_denoiser.audio_utils import (
            mel_to_batch, CLIP_FRAMES, N_MELS, CLIP_SAMPLES
        )

        # 8 seconds = 2 clips
        waveform = torch.randn(2 * CLIP_SAMPLES)
        batch, n_frames = mel_to_batch(waveform, clip_frames=CLIP_FRAMES)
        assert batch.shape[1] == CLIP_FRAMES
        assert batch.shape[2] == N_MELS
        assert batch.shape[0] >= 2  # at least 2 clips


# ── ConvFFN & Block tests ─────────────────────────────────────────────────────

class TestConvFFN:
    def test_output_shape(self):
        """ConvFFN preserves (B, T, d_model) shape."""
        from src.mel_denoiser.model import ConvFFN
        B, T, d_model = 2, 50, 256
        ffn = ConvFFN(d_model=d_model, d_ff=1024)
        x = torch.randn(B, T, d_model)
        out = ffn(x)
        assert out.shape == (B, T, d_model)

    def test_residual_connection(self):
        """With zero weights, output should equal input (residual path)."""
        from src.mel_denoiser.model import ConvFFN
        B, T, d_model = 1, 10, 64
        ffn = ConvFFN(d_model=d_model, d_ff=256, dropout=0.0)
        # Zero out all conv weights so only residual passes
        with torch.no_grad():
            ffn.conv1.weight.zero_()
            ffn.conv2.weight.zero_()
            if ffn.conv1.bias is not None:
                ffn.conv1.bias.zero_()
            if ffn.conv2.bias is not None:
                ffn.conv2.bias.zero_()
        x = torch.randn(B, T, d_model)
        out = ffn(x)
        assert torch.allclose(out, x, atol=1e-6), "Residual connection broken"


class TestMelDenoiserBlock:
    def test_output_shape(self):
        """MelDenoiserBlock preserves (B, T, d_model) shape."""
        from src.mel_denoiser.model import MelDenoiserBlock
        B, T, d_model = 2, 50, 256
        block = MelDenoiserBlock(d_model=d_model, n_heads=8, d_ff=1024)
        x = torch.randn(B, T, d_model)
        out = block(x)
        assert out.shape == (B, T, d_model)
