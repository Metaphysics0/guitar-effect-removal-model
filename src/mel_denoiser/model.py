"""
Mel Denoiser Transformer — Stage 1 of the distortion recovery pipeline.

Architecture from Lee et al. (DAFx 2024) "Distortion Recovery":
  - Transformer encoder with ConvFFN replacing the standard linear FFN
  - Input/output: 128-bin log-Mel spectrogram, shape (B, T, 128)
  - Base config: d_model=256, n_heads=8, n_blocks=8, d_ff=1024, kernel=9
  - ~45.9M parameters
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvFFN(nn.Module):
    """
    1D Conv feed-forward network replacing the standard linear FFN.

    Two Conv1d layers with kernel_size=9 (same padding), GELU activation,
    and a pre-norm LayerNorm on the residual path.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        # Conv1d operates on (B, C, L) — we permute before/after
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=9, padding=4)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=9, padding=4)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, d_model)
        Returns:
            (B, T, d_model)
        """
        residual = x
        x = self.norm(x)
        x = x.transpose(1, 2)       # (B, d_model, T)
        x = self.conv1(x)            # (B, d_ff, T)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.conv2(x)            # (B, d_model, T)
        x = x.transpose(1, 2)       # (B, T, d_model)
        return residual + self.dropout(x)


class MelDenoiserBlock(nn.Module):
    """
    Single transformer block: pre-norm self-attention + ConvFFN.

    Uses pre-LN (LayerNorm before attention) for training stability.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.conv_ffn = ConvFFN(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, d_model)
        Returns:
            (B, T, d_model)
        """
        # Pre-norm self-attention with residual
        normed = self.norm1(x)
        attn_out, _ = self.self_attn(normed, normed, normed)
        x = x + self.dropout(attn_out)

        # ConvFFN (has its own pre-norm and residual internally)
        x = self.conv_ffn(x)
        return x


class SinusoidalPositionalEmbedding(nn.Module):
    """Sinusoidal positional embeddings (non-learnable)."""

    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional embeddings. x: (B, T, d_model)"""
        return x + self.pe[:, : x.size(1)]


class MelDenoiser(nn.Module):
    """
    Mel Denoiser Transformer (Base config, ~45.9M parameters).

    Input:  distorted log-Mel spectrogram, shape (B, T, n_mels=128)
    Output: clean log-Mel spectrogram,    shape (B, T, n_mels=128)

    Architecture:
        input_proj  → 128 → 256
        pos_embed   → sinusoidal
        blocks      → 8 × MelDenoiserBlock
        output_proj → 256 → 128

    Loss during training: L1(output, clean_mel)
    """

    def __init__(
        self,
        n_mels: int = 128,
        d_model: int = 256,
        n_heads: int = 8,
        n_blocks: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_len: int = 4096,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.d_model = d_model

        self.input_proj = nn.Linear(n_mels, d_model)
        self.pos_embed = SinusoidalPositionalEmbedding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [MelDenoiserBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_blocks)]
        )

        self.output_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, n_mels)

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform init for linear layers, zero bias."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Distorted log-Mel spectrogram, shape (B, T, n_mels).
        Returns:
            Clean log-Mel spectrogram, shape (B, T, n_mels).
        """
        x = self.input_proj(x)      # (B, T, d_model)
        x = self.pos_embed(x)
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.output_norm(x)
        x = self.output_proj(x)     # (B, T, n_mels)
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
