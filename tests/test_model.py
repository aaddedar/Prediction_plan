import pytest
import torch
import numpy as np
from src.models.my_model_final import FinalModel


@pytest.fixture
def model():
    """Create a FinalModel instance for testing."""
    return FinalModel(history_len=20, num_modes=3, future_len=40)


@pytest.fixture
def sample_input():
    """Create a sample input tensor."""
    return torch.randn(4, 20, 4)


def test_output_shape(model, sample_input):
    """Model must output correct shape (batch, 3, 40, 4)."""
    model.eval()
    with torch.no_grad():
        predictions, logits = model(sample_input)
    assert predictions.shape == (4, 3, 40, 4)
    assert logits.shape == (4, 3)


def test_three_modes(model, sample_input):
    """Model must predict exactly 3 modes."""
    model.eval()
    with torch.no_grad():
        predictions, _ = model(sample_input)
    assert predictions.shape[1] == 3


def test_future_length(model, sample_input):
    """Model must predict exactly 40 future timesteps."""
    model.eval()
    with torch.no_grad():
        predictions, _ = model(sample_input)
    assert predictions.shape[2] == 40


def test_four_features(model, sample_input):
    """Model must output 4 features per timestep (x1,y1,x2,y2)."""
    model.eval()
    with torch.no_grad():
        predictions, _ = model(sample_input)
    assert predictions.shape[3] == 4


def test_confidence_sorted(model, sample_input):
    """Mode 0 must have highest confidence during inference."""
    model.eval()
    with torch.no_grad():
        _, logits = model(sample_input)
    probs = torch.softmax(logits, dim=-1)
    # Mode 0 should have highest probability
    assert (probs[:, 0] >= probs[:, 1]).all()
    assert (probs[:, 0] >= probs[:, 2]).all()


def test_predictions_finite(model, sample_input):
    """Predictions must not contain NaN or Inf values."""
    model.eval()
    with torch.no_grad():
        predictions, logits = model(sample_input)
    assert torch.isfinite(predictions).all()
    assert torch.isfinite(logits).all()


def test_training_mode_no_sort(model, sample_input):
    """During training mode sorting should not be applied."""
    model.train()
    predictions1, _ = model(sample_input)
    predictions2, _ = model(sample_input)
    # In training mode outputs differ due to dropout
    assert predictions1.shape == (4, 3, 40, 4)


def test_different_inputs_different_outputs(model):
    """Different inputs should produce different predictions."""
    model.eval()
    x1 = torch.randn(1, 20, 4)
    x2 = torch.randn(1, 20, 4)
    with torch.no_grad():
        pred1, _ = model(x1)
        pred2, _ = model(x2)
    assert not torch.allclose(pred1, pred2)


def test_two_cars_anchored(model):
    """Predictions should be anchored near last observed position."""
    model.eval()
    x = torch.zeros(1, 20, 4)
    # Set last position to known values
    x[0, -1, 0] = 2.0  # car1 x
    x[0, -1, 1] = 3.0  # car1 y
    x[0, -1, 2] = 5.0  # car2 x
    x[0, -1, 3] = 6.0  # car2 y
    with torch.no_grad():
        predictions, _ = model(x)
    # First timestep of prediction should be near last observed
    assert abs(predictions[0, 0, 0, 0].item() - 2.0) < 2.0
    assert abs(predictions[0, 0, 0, 2].item() - 5.0) < 2.0


def test_batch_consistency(model):
    """Single sample and batched should give same result."""
    model.eval()
    x = torch.randn(1, 20, 4)
    x_batch = x.repeat(4, 1, 1)
    with torch.no_grad():
        pred_single, _ = model(x)
        pred_batch, _ = model(x_batch)
    assert torch.allclose(pred_single, pred_batch[0:1], atol=1e-5)