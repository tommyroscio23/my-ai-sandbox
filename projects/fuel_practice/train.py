import torch
from torch import nn


def fuel_training_loop(
    dataloader: torch.utils.data.DataLoader, model: nn.Module, loss_fn, optimizer
):
    model.train()
    loss_sum = 0
    batch_count = 0

    for batch, (X, y) in enumerate(dataloader):
        batch_count = batch + 1

        # forward step
        pred = model(X)

        # get loss
        loss = loss_fn(pred, y)
        loss_sum += loss.item()

        # backpropagation
        optimizer.zero_grad()
        loss.backward()

        # weight adjustment
        optimizer.step()

    print(f"Average Loss for epoch: {round(loss_sum/batch_count, 2)}")
