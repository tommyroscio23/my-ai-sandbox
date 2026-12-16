import pytest
import random
import torch
from models.spatial_cnn import SpatialCNN

# Test that backward() works and that gradients aren't None

random.seed(42)


def single_connx_batch():
    return (torch.randn(1, 2, 6, 7), 7)


def multi_connx_batch():
    return (torch.randn(64, 2, 6, 7), 7)


def single_hg_batch():
    return (torch.randn(1, 5, 7, 11), 4)


def multi_hg_batch():
    return (torch.randn(64, 5, 7, 11), 4)


@pytest.mark.parametrize(
    "batches",
    [single_connx_batch(), multi_connx_batch(), single_hg_batch(), multi_hg_batch()],
    ids=[
        "single_connx_batch",
        "multi_connx_batch",
        "single_hg_batch",
        "multi_hg_batch",
    ],
)
def test_output(batches):
    batch, actions = batches
    batch_shape = batch.shape
    model = SpatialCNN(
        in_channels=batch_shape[1],
        height=batch_shape[2],
        width=batch_shape[3],
        num_actions=actions,
    )
    out = model(batch)
    assert out.shape == (batch_shape[0], actions)
    assert out.dtype == torch.float32


@pytest.mark.parametrize(
    "batches",
    [single_connx_batch(), multi_connx_batch(), single_hg_batch(), multi_hg_batch()],
    ids=[
        "single_connx_batch",
        "multi_connx_batch",
        "single_hg_batch",
        "multi_hg_batch",
    ],
)
def test_gradients(batches):
    batch, actions = batches
    batch_shape = batch.shape
    model = SpatialCNN(
        in_channels=batch_shape[1],
        height=batch_shape[2],
        width=batch_shape[3],
        num_actions=actions,
    )
    assert all([p.grad is None for p in model.parameters()])
    logits = model(batch)
    logits.sum().backward()  # backpropagation
    assert all([p.grad is not None for p in model.parameters()])
