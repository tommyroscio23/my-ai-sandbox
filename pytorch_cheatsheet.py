import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from utils.device import get_device

# 1 - device setup
device = get_device()

# 2 - tensors creations
board = torch.zeros(
    (1, 2, 6, 7), dtype=torch.float32, device=device
)  # e.g. connectx board
rand_batch = torch.randn((32, 2, 6, 7), device=device)
from_list = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)

# 3 - essential inspection
print(board.shape, board.dtype, board.device)

# 4 - indexing, slicing and action masking
board[0, 0, 5, 3] = (
    1.0  # set value of single cell for batch 1, channel 1, col row 6, col 4
)
logits = torch.randn((1, 7), device=device)
logits[0, [0, 2, 3]] = -1e9  # mask col 1, 3 and 4

# 5 - combining
stacked = torch.cat([board, board], dim=0)  # concatenate along batch dim

# 6 - extracting scalars from tensor
loss_val = logits.mean().item()


# 7 - create custom dataset class
class SimpleDataset(Dataset):
    def __init__(self, X, y):
        # Store tensors
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)  # used for column index

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# 8 - load into custom datasets
X_train = torch.randn((32000, 2, 6, 7), dtype=torch.float32, device=device)
y_train = torch.randint(0, 7, (32000,), dtype=torch.long, device=device)
X_test = torch.randn((8000, 2, 6, 7), dtype=torch.float32, device=device)
y_test = torch.randint(0, 7, (8000,), dtype=torch.long, device=device)
train_dataset = SimpleDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_dataset = SimpleDataset(X_test, y_test)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=True)

# 9 - verify the integrity and shape of the dataset
x_batch, y_batch = next(iter(train_loader))
print(x_batch.shape, y_batch.shape)


# 10 - create NN class
class SimpleNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=2 * 6 * 7, out_features=128),
            nn.BatchNorm1d(num_features=128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(in_features=128, out_features=7),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# 11 - run training loop (forward -> loss -> backpropagation -> optimisation -> zero_grad)

model = SimpleNN().to(device=device)  # initialze model
loss_fn = nn.CrossEntropyLoss()  # initialize the loss function
learning_rate = 1e-3  # how much to adjust the paramters at each batch/epoch
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)  # select optimizer
epochs = 10

for _ in range(1, epochs + 1):
    model.train()  # set model to training mode
    for X, y in train_loader:
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()  # backpropagation
        optimizer.step()
        optimizer.zero_grad()

# 12 - run eval loop
model.eval()
size = len(test_dataset)
num_batches = len(test_loader)
test_loss, correct = 0, 0
with torch.no_grad():  # avoid updating gradients in eval mode
    for X, y in test_loader:
        pred = model(X)
        test_loss += loss_fn(pred, y).item()
        correct += (
            (pred.argmax(1) == y).type(torch.float).sum().item()
        )  # get all correct predictions

test_loss /= num_batches
correct /= size
print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}, Avg loss: {test_loss:>8f} \n")

# 13 - save and load weights
weights_path = "models/weights/example_weights.pt"
torch.save(model.state_dict(), weights_path)
model.load_state_dict(torch.load(weights_path, map_location=device))
