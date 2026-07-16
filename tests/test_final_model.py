import pytest
import torch
from src.models.my_model_final import FinalModel


@pytest.fixture
def model():
    return FinalModel(history_len=20, num_modes=3, future_len=40)


@pytest.fixture
def sample_input():
    return torch.randn(4, 20, 4)


def test_output_shape(model, sample_input):
    model.eval()
    with torch.no_grad():
        predictions, logits = model(sample_input)
    assert predictions.shape == (4, 3, 40, 4)
    assert logits.shape == (4, 3)


def test_three_modes(model, sample_input):
    model.eval()
    with torch.no_grad():
        predictions, _ = model(sample_input)
    assert predictions.shape[1] == 3


def test_future_length(model, sample_input):
    model.eval()
    with torch.no_grad():
        predictions, _ = model(sample_input)
    assert predictions.shape[2] == 40


def test_four_features(model, sample_input):
    model.eval()
    with torch.no_grad():
        predictions, _ = model(sample_input)
    assert predictions.shape[3] == 4


def test_predictions_finite(model, sample_input):
    model.eval()
    with torch.no_grad():
        predictions, logits = model(sample_input)
    assert torch.isfinite(predictions).all()
    assert torch.isfinite(logits).all()


def test_confidence_sorted(model):
    """During inference predictions are sorted by confidence."""
    import numpy as np
    X = np.load('data/pos_train_X.npy').astype('float32')
    x = torch.tensor(X[:4])
    model.eval()
    with torch.no_grad():
        predictions, logits = model(x)
    probs = torch.softmax(logits, dim=-1)
    assert (probs[:, 0] >= probs[:, 1]).all()
    assert (probs[:, 0] >= probs[:, 2]).all()


def test_different_inputs_different_outputs(model):
    model.eval()
    x1 = torch.randn(1, 20, 4)
    x2 = torch.randn(1, 20, 4)
    with torch.no_grad():
        pred1, _ = model(x1)
        pred2, _ = model(x2)
    assert not torch.allclose(pred1, pred2)


def test_two_cars_anchored(model):
    model.eval()
    x = torch.zeros(1, 20, 4)
    x[0, -1, 0] = 2.0
    x[0, -1, 1] = 3.0
    x[0, -1, 2] = 5.0
    x[0, -1, 3] = 6.0
    with torch.no_grad():
        predictions, _ = model(x)
    assert abs(predictions[0, 0, 0, 0].item() - 2.0) < 2.0
    assert abs(predictions[0, 0, 0, 2].item() - 5.0) < 2.0


def test_batch_consistency(model):
    model.eval()
    x = torch.randn(1, 20, 4)
    x_batch = x.repeat(4, 1, 1)
    with torch.no_grad():
        pred_single, _ = model(x)
        pred_batch, _ = model(x_batch)
    assert torch.allclose(pred_single, pred_batch[0:1], atol=1e-5)
