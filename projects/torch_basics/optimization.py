from pathlib import Path
import torch
from torch import nn
from projects.torch_basics.dataloaders import train_dataloader, test_dataloader
from projects.torch_basics.build_model import NeuralNetwork

"""
Optimisation loop happens in three steps:

- Call to optimizer.zero_grad() to reset the gradients of the model's parameters.
- Backpropagate the prediction loss by call loss.backward(), to get the updated gradients.
- Call optimizer.step() to adjust the parameters.

"""


def train_loop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()  # set model to training mode
    for batch, (X, y) in enumerate(dataloader):

        # Compute prediction and loss
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss, current = loss.item(), batch * dataloader.batch_size + len(X)
            print(f"loss: {loss:>7f} [{current: >5d}/{size:>5d}]")


def test_loop(dataloader, model, loss_fn):
    model.eval()  # set model to evaluation mode
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    """
    Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    It also serves to reduce unnecessary gradient computations and memory usage for tensors 
    with requires_grad=True.
    """

    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    print(
        f"Test Error: \n Accuracy: {(100*correct):>0.1f}, Avg loss: {test_loss:>8f} \n"
    )


if __name__ == "__main__":

    # test run to understand optimization loop
    run_optimization_example = False

    if run_optimization_example:
        for lr in [0.01, 0.02, 0.05, 0.1, 0.12]:
            w = torch.tensor(2.0, requires_grad=True)
            opt = torch.optim.SGD([w], lr=lr)
            for _ in range(20):
                opt.zero_grad()
                loss = (w * 3 - 10) ** 2
                loss.backward()
                opt.step()
            print(f"Last error at learning rate {lr}: {(w * 3 - 10) ** 2}")

    # model initiation
    model = NeuralNetwork()

    # initialize the loss function
    loss_fn = nn.CrossEntropyLoss()

    # select optimizer
    learning_rate = 1e-3  # how much to adjust the paramters at each batch/epoch
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    # run optimization
    epochs = 10
    for t in range(epochs):
        print(f"Epoch {t+1}\n--------------------------")
        train_loop(train_dataloader, model, loss_fn, optimizer)
        test_loop(test_dataloader, model, loss_fn)
    print("Done!")

    # save model weights
    models_dir = Path("projects/torch_basics/models")
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), models_dir / "model_weigths.pth")

    # save model
    torch.save(model, models_dir / "model.pth")
