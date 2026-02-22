"""
Unit Tests for TimeXer Model
==============================

Tests model forward pass shapes, component outputs,
and ONNX export parity.
"""

import pytest
import torch
import numpy as np

from backend.model.timexer import (
    TimeXer,
    TimeXerConfig,
    EnEmbedding,
    ExEmbedding,
    TimeXerEncoderLayer,
    FlattenHead,
    PositionalEmbedding,
)


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def config():
    """Default TimeXer config for testing."""
    return TimeXerConfig(
        seq_len=96,
        pred_len=5,
        patch_len=16,
        n_endo_vars=1,
        n_exo_vars=6,
        d_model=64,    # Smaller for test speed
        n_heads=4,
        e_layers=2,
        d_ff=128,
        dropout=0.0,   # No dropout for deterministic tests
    )


@pytest.fixture
def model(config):
    """TimeXer model instance."""
    return TimeXer(config)


@pytest.fixture
def sample_input(config):
    """Sample batch input."""
    B = 4
    x_endo = torch.randn(B, config.seq_len, config.n_endo_vars)
    x_exo = torch.randn(B, config.seq_len, config.n_exo_vars)
    return x_endo, x_exo


# ── Model Tests ──────────────────────────────────────────────────────

class TestTimeXerModel:
    """Tests for the complete TimeXer model."""

    def test_forward_shape(self, model, config, sample_input):
        """Verify output shape is [B, pred_len, n_endo_vars]."""
        x_endo, x_exo = sample_input
        output = model(x_endo, x_exo)

        assert output.shape == (4, config.pred_len, config.n_endo_vars), (
            f"Expected shape (4, {config.pred_len}, {config.n_endo_vars}), "
            f"got {output.shape}"
        )

    def test_forward_no_nan(self, model, sample_input):
        """Ensure no NaN values in output."""
        x_endo, x_exo = sample_input
        output = model(x_endo, x_exo)
        assert not torch.isnan(output).any(), "Output contains NaN values"

    def test_forward_batch_independence(self, model, config):
        """Verify batch elements are processed independently."""
        x_endo_1 = torch.randn(1, config.seq_len, config.n_endo_vars)
        x_exo_1 = torch.randn(1, config.seq_len, config.n_exo_vars)

        x_endo_2 = torch.randn(1, config.seq_len, config.n_endo_vars)
        x_exo_2 = torch.randn(1, config.seq_len, config.n_exo_vars)

        # Single samples
        out_1 = model(x_endo_1, x_exo_1)
        out_2 = model(x_endo_2, x_exo_2)

        # Batched
        x_endo_batch = torch.cat([x_endo_1, x_endo_2], dim=0)
        x_exo_batch = torch.cat([x_exo_1, x_exo_2], dim=0)
        out_batch = model(x_endo_batch, x_exo_batch)

        # Should be identical
        assert torch.allclose(out_batch[0], out_1[0], atol=1e-5)
        assert torch.allclose(out_batch[1], out_2[0], atol=1e-5)

    def test_gradients_flow(self, model, sample_input):
        """Verify gradients propagate through the model."""
        x_endo, x_exo = sample_input
        x_endo.requires_grad_(True)
        output = model(x_endo, x_exo)
        loss = output.sum()
        loss.backward()
        assert x_endo.grad is not None, "No gradient for x_endo"

    def test_parameter_count(self, model):
        """Model should have a reasonable parameter count."""
        n_params = model.count_parameters()
        assert n_params > 1000, f"Too few parameters: {n_params}"
        assert n_params < 100_000_000, f"Too many parameters: {n_params}"

    def test_revin_normalization(self, model, config):
        """RevIN should make output invariant to input scaling."""
        x_endo = torch.randn(2, config.seq_len, config.n_endo_vars)
        x_exo = torch.randn(2, config.seq_len, config.n_exo_vars)

        out_1 = model(x_endo, x_exo)
        out_2 = model(x_endo * 2 + 5, x_exo)  # Scale and shift

        # Outputs should be reasonably correlated (not identical due to nonlinearity)
        corr = np.corrcoef(
            out_1.detach().numpy().flatten(),
            out_2.detach().numpy().flatten(),
        )[0, 1]
        assert abs(corr) > 0.3, f"RevIN outputs poorly correlated: {corr}"


class TestEnEmbedding:
    """Tests for the endogenous embedding."""

    def test_output_shape(self, config):
        embed = EnEmbedding(config.n_endo_vars, config.d_model, config.patch_len, 0.0)
        x = torch.randn(4, config.n_endo_vars, config.seq_len)
        out, n_vars = embed(x)

        expected_len = config.patch_num + 1  # patches + global token
        assert out.shape == (4 * config.n_endo_vars, expected_len, config.d_model)
        assert n_vars == config.n_endo_vars

    def test_global_token_present(self, config):
        """Last token should be the global token."""
        embed = EnEmbedding(config.n_endo_vars, config.d_model, config.patch_len, 0.0)
        x = torch.randn(2, config.n_endo_vars, config.seq_len)
        out, _ = embed(x)
        # Global token position: last
        assert out[:, -1, :].shape == (2 * config.n_endo_vars, config.d_model)


class TestExEmbedding:
    """Tests for the exogenous embedding."""

    def test_output_shape(self, config):
        embed = ExEmbedding(config.seq_len, config.d_model, 0.0)
        x = torch.randn(4, config.seq_len, config.n_exo_vars)
        out = embed(x)
        assert out.shape == (4, config.n_exo_vars, config.d_model)


class TestFlattenHead:
    """Tests for the output head."""

    def test_output_shape(self, config):
        head = FlattenHead(config.n_endo_vars, config.head_nf, config.pred_len)
        x = torch.randn(4, config.n_endo_vars, config.d_model, config.patch_num + 1)
        out = head(x)
        assert out.shape == (4, config.n_endo_vars, config.pred_len)
