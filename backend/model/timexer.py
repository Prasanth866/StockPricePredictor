"""
TimeXer — Time-Series Mixer with Exogenous Variables
=====================================================

Faithful implementation of the NeurIPS 2024 paper:
"TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables"
Wang et al., 2024

Architecture:
  1. Endogenous Embedding (EnEmbedding): Patches the target series into tokens,
     adds positional encoding, and prepends a learnable global token.
  2. Exogenous Embedding (ExEmbedding): Maps each exogenous variate across the full
     sequence into a single d_model-dimensional token (inverted embedding).
  3. Encoder: Stack of TimeXerEncoderLayers, each containing:
     - Self-attention on endogenous patch tokens (captures temporal dependencies)
     - Cross-attention where the global token queries exogenous tokens
       (captures exogenous-to-endogenous causal information)
     - Feed-forward network with residual connections
  4. FlattenHead: Flattens patch dimension → linear projection to pred_len.

Key design decisions for quant application:
  - Targets are LOG-RETURNS (not raw prices) for stationarity
  - RevIN (Reversible Instance Normalization) handles non-stationarity
  - Support for both MS (multi-variate input, single target) and M (multi-target) modes
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ════════════════════════════════════════════════════════════════════════
# Configuration
# ════════════════════════════════════════════════════════════════════════

@dataclass
class TimeXerConfig:
    """Hyperparameters for the TimeXer model."""

    # Sequence dimensions
    seq_len: int = 96          # Input sequence length (lookback window)
    pred_len: int = 5          # Forecast horizon (N-day ahead)
    patch_len: int = 16        # Patch size for endogenous tokenization
    n_endo_vars: int = 1       # Number of endogenous variables (target)
    n_exo_vars: int = 6        # Number of exogenous variables (macro factors)

    # Transformer dimensions
    d_model: int = 512         # Model embedding dimension
    n_heads: int = 8           # Number of attention heads
    e_layers: int = 2          # Number of encoder layers
    d_ff: int = 2048           # Feed-forward hidden dimension
    dropout: float = 0.1       # Dropout rate
    activation: str = "gelu"   # Activation function ("relu" or "gelu")

    # Normalization
    use_norm: bool = True      # RevIN (reversible instance normalization)

    # Attention
    attention_factor: int = 1  # Attention scaling factor

    @property
    def patch_num(self) -> int:
        """Number of patches (integer division)."""
        return self.seq_len // self.patch_len

    @property
    def head_nf(self) -> int:
        """Head input features = d_model × (patch_num + 1 for global token)."""
        return self.d_model * (self.patch_num + 1)


# ════════════════════════════════════════════════════════════════════════
# Positional Encoding
# ════════════════════════════════════════════════════════════════════════

class PositionalEmbedding(nn.Module):
    """Fixed sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input. x: [B, L, D]."""
        return self.pe[:, : x.size(1)]


# ════════════════════════════════════════════════════════════════════════
# Endogenous Embedding (Patch-wise)
# ════════════════════════════════════════════════════════════════════════

class EnEmbedding(nn.Module):
    """
    Endogenous variable embedding with patching.

    Splits the endogenous time series into fixed-size patches,
    projects each patch to d_model via a linear layer, adds
    positional encoding, and appends a learnable global token
    that bridges endogenous and exogenous representations.
    """

    def __init__(self, n_vars: int, d_model: int, patch_len: int, dropout: float):
        super().__init__()
        self.patch_len = patch_len

        # Project each patch [patch_len] → [d_model]
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)

        # Learnable global token: bridges endo ↔ exo information
        # Shape: [1, n_vars, 1, d_model] — one per variate
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))

        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        """
        Args:
            x: Endogenous input [B, n_vars, seq_len]

        Returns:
            embedded: [B*n_vars, patch_num+1, d_model] (includes global token)
            n_vars: number of endogenous variables
        """
        B, n_vars, _ = x.shape

        # Expand global token for batch
        glb = self.glb_token.repeat(B, 1, 1, 1)  # [B, n_vars, 1, d_model]

        # Patching: unfold last dimension into patches
        # [B, n_vars, seq_len] → [B, n_vars, patch_num, patch_len]
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)

        # Reshape for linear: [B*n_vars, patch_num, patch_len]
        x = x.reshape(B * n_vars, x.shape[2], x.shape[3])

        # Embed patches + add positional encoding
        x = self.value_embedding(x) + self.position_embedding(x)

        # Restore variate dim: [B, n_vars, patch_num, d_model]
        x = x.reshape(B, n_vars, x.shape[-2], x.shape[-1])

        # Append global token: [B, n_vars, patch_num+1, d_model]
        x = torch.cat([x, glb], dim=2)

        # Flatten batch × vars for encoder: [B*n_vars, patch_num+1, d_model]
        x = x.reshape(B * n_vars, x.shape[2], x.shape[3])

        return self.dropout(x), n_vars


# ════════════════════════════════════════════════════════════════════════
# Exogenous Embedding (Variate-wise / Inverted)
# ════════════════════════════════════════════════════════════════════════

class ExEmbedding(nn.Module):
    """
    Exogenous variable embedding (inverted / variate-level).

    Each exogenous variate is represented as a SINGLE token by projecting
    its entire sequence [seq_len] → [d_model]. This captures the full
    temporal profile of each macro factor as one embedding.
    """

    def __init__(self, seq_len: int, d_model: int, dropout: float):
        super().__init__()
        self.value_embedding = nn.Linear(seq_len, d_model, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_exo: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_exo: Exogenous input [B, seq_len, n_exo_vars]

        Returns:
            embedded: [B, n_exo_vars, d_model]
        """
        # Transpose to [B, n_exo_vars, seq_len] then project to d_model
        x = x_exo.permute(0, 2, 1)
        x = self.value_embedding(x)
        return self.dropout(x)


# ════════════════════════════════════════════════════════════════════════
# Multi-Head Attention
# ════════════════════════════════════════════════════════════════════════

class MultiHeadAttention(nn.Module):
    """Standard multi-head attention with optional masking."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            query:  [B, L_q, d_model]
            key:    [B, L_k, d_model]
            value:  [B, L_k, d_model]
            mask:   Optional attention mask

        Returns:
            output: [B, L_q, d_model]
        """
        B, L_q, _ = query.shape

        # Project and reshape to [B, n_heads, L, d_k]
        Q = self.W_q(query).view(B, L_q, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention (use PyTorch SDPA for efficiency)
        attn_out = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        )

        # Concatenate heads: [B, L_q, d_model]
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L_q, self.d_model)

        return self.W_o(attn_out)


# ════════════════════════════════════════════════════════════════════════
# Encoder Layer
# ════════════════════════════════════════════════════════════════════════

class TimeXerEncoderLayer(nn.Module):
    """
    Single TimeXer encoder layer.

    Flow:
      1. Self-attention on endogenous patch tokens (temporal dependencies)
      2. Extract global token → cross-attend with exogenous tokens
      3. Merge updated global token back
      4. Feed-forward network with residual connection

    The global token acts as a bridge: it aggregates exogenous information
    via cross-attention, then propagates it to endogenous patches through
    subsequent self-attention layers.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, n_heads, dropout)

        # Position-wise feed-forward (Conv1d as in original impl)
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.gelu if activation == "gelu" else F.relu

    def forward(
        self,
        x: torch.Tensor,
        cross: torch.Tensor,
        n_vars: int,
    ) -> torch.Tensor:
        """
        Args:
            x:       Endogenous tokens [B*n_vars, patch_num+1, d_model]
                     (last token is the global token)
            cross:   Exogenous tokens [B, n_exo_vars, d_model]
            n_vars:  Number of endogenous variables

        Returns:
            x:       Updated endogenous tokens [B*n_vars, patch_num+1, d_model]
        """
        B_nv, L, D = x.shape
        B = B_nv // n_vars

        # ── Step 1: Self-attention on endogenous patches ──────────────
        x = x + self.dropout(self.self_attention(x, x, x))
        x = self.norm1(x)

        # ── Step 2: Cross-attention (global token ← exogenous) ───────
        # Extract global token (last position): [B*n_vars, 1, D]
        x_glb_ori = x[:, -1:, :]

        # Reshape to [B, n_vars, D] for cross-attention with exogenous
        x_glb = x_glb_ori.squeeze(1).reshape(B, n_vars, D)

        # Cross-attention: global tokens query exogenous tokens
        # Q: [B, n_vars, D], K/V: [B, n_exo_vars, D]
        x_glb_attn = self.dropout(
            self.cross_attention(x_glb, cross, cross)
        )

        # Reshape back to [B*n_vars, 1, D]
        x_glb_attn = x_glb_attn.reshape(B * n_vars, 1, D)

        # Residual on global token
        x_glb = x_glb_ori + x_glb_attn
        x_glb = self.norm2(x_glb)

        # Merge updated global token back into sequence
        x = torch.cat([x[:, :-1, :], x_glb], dim=1)

        # ── Step 3: Feed-forward network ─────────────────────────────
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


# ════════════════════════════════════════════════════════════════════════
# Encoder Stack
# ════════════════════════════════════════════════════════════════════════

class TimeXerEncoder(nn.Module):
    """Stack of TimeXerEncoderLayers with final LayerNorm."""

    def __init__(self, layers: list[TimeXerEncoderLayer], d_model: int):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        cross: torch.Tensor,
        n_vars: int,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, cross, n_vars)
        return self.norm(x)


# ════════════════════════════════════════════════════════════════════════
# Output Head
# ════════════════════════════════════════════════════════════════════════

class FlattenHead(nn.Module):
    """
    Flatten patch tokens → linear projection to prediction length.

    Takes [B, n_vars, d_model, patch_num+1] and outputs [B, n_vars, pred_len].
    """

    def __init__(self, n_vars: int, nf: int, pred_len: int, dropout: float = 0.0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, pred_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, n_vars, d_model, patch_num+1] → [B, n_vars, pred_len]."""
        x = self.flatten(x)        # [B, n_vars, d_model*(patch_num+1)]
        x = self.linear(x)         # [B, n_vars, pred_len]
        return self.dropout(x)


# ════════════════════════════════════════════════════════════════════════
# Full TimeXer Model
# ════════════════════════════════════════════════════════════════════════

class TimeXer(nn.Module):
    """
    TimeXer: Time-Series Mixer with Exogenous Variables.

    Combines:
      - Patch-wise self-attention for endogenous temporal patterns
      - Variate-wise cross-attention for exogenous macro factors
      - Global endogenous token as information bridge

    Input:
      x_endo: [B, seq_len, n_endo_vars]  — endogenous series (log-returns)
      x_exo:  [B, seq_len, n_exo_vars]   — exogenous series (macro features)

    Output:
      forecast: [B, pred_len, n_endo_vars] — predicted log-returns
    """

    def __init__(self, config: TimeXerConfig):
        super().__init__()
        self.config = config
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.n_endo_vars = config.n_endo_vars
        self.use_norm = config.use_norm

        # ── Embeddings ────────────────────────────────────────────────
        self.en_embedding = EnEmbedding(
            n_vars=config.n_endo_vars,
            d_model=config.d_model,
            patch_len=config.patch_len,
            dropout=config.dropout,
        )
        self.ex_embedding = ExEmbedding(
            seq_len=config.seq_len,
            d_model=config.d_model,
            dropout=config.dropout,
        )

        # ── Encoder ──────────────────────────────────────────────────
        self.encoder = TimeXerEncoder(
            layers=[
                TimeXerEncoderLayer(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    activation=config.activation,
                )
                for _ in range(config.e_layers)
            ],
            d_model=config.d_model,
        )

        # ── Output Head ──────────────────────────────────────────────
        self.head = FlattenHead(
            n_vars=config.n_endo_vars,
            nf=config.head_nf,
            pred_len=config.pred_len,
            dropout=config.dropout,
        )

    def _rev_in_normalize(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reversible Instance Normalization (from Non-stationary Transformer)."""
        means = x.mean(dim=1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = x / stdev
        return x, means, stdev

    def _rev_in_denormalize(
        self,
        x: torch.Tensor,
        means: torch.Tensor,
        stdev: torch.Tensor,
    ) -> torch.Tensor:
        """Reverse the instance normalization on predictions."""
        x = x * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        x = x + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        return x

    def forward(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x_endo: [B, seq_len, n_endo_vars]  — endogenous time series
            x_exo:  [B, seq_len, n_exo_vars]   — exogenous time series

        Returns:
            forecast: [B, pred_len, n_endo_vars] — multi-horizon predictions
        """
        # ── RevIN Normalization ───────────────────────────────────────
        if self.use_norm:
            x_endo, means, stdev = self._rev_in_normalize(x_endo)

        # ── Endogenous Embedding ──────────────────────────────────────
        # Permute to [B, n_endo_vars, seq_len] for patching
        en_embed, n_vars = self.en_embedding(x_endo.permute(0, 2, 1))
        # en_embed: [B*n_endo_vars, patch_num+1, d_model]

        # ── Exogenous Embedding ───────────────────────────────────────
        ex_embed = self.ex_embedding(x_exo)
        # ex_embed: [B, n_exo_vars, d_model]

        # ── Encoder ──────────────────────────────────────────────────
        enc_out = self.encoder(en_embed, ex_embed, n_vars)
        # enc_out: [B*n_vars, patch_num+1, d_model]

        # ── Reshape for head ─────────────────────────────────────────
        # [B*n_vars, patch_num+1, d_model] → [B, n_vars, patch_num+1, d_model]
        enc_out = enc_out.reshape(-1, n_vars, enc_out.shape[-2], enc_out.shape[-1])
        # → [B, n_vars, d_model, patch_num+1] for FlattenHead
        enc_out = enc_out.permute(0, 1, 3, 2)

        # ── Prediction Head ──────────────────────────────────────────
        dec_out = self.head(enc_out)  # [B, n_vars, pred_len]
        dec_out = dec_out.permute(0, 2, 1)  # [B, pred_len, n_vars]

        # ── RevIN De-normalization ────────────────────────────────────
        if self.use_norm:
            dec_out = self._rev_in_denormalize(dec_out, means, stdev)

        return dec_out

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
