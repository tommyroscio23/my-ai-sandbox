import torch
from torch import nn
from torch.utils.data import DataLoader


def fuel_eval(dataloader: DataLoader, model: nn.Module, loss_fn):
    model.eval()
    batches = len(dataloader)
    test_loss = 0

    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()

    test_loss /= batches
    print(f"Avg loss: {test_loss: >6.1f}\n")
