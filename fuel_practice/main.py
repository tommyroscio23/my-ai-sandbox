import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
from utils.data_retrieval import get_kaggle_data
from fuel_practice.config import NUMERIC_COLS, Y_COL
from fuel_practice.model import FuelNet
from fuel_practice.train import fuel_training_loop
from fuel_practice.eval import fuel_eval

if __name__ == "__main__":

    handle = "ryanholbrook/dl-course-data"
    file = "fuel.csv"
    out_dir = "data/fuel/"
    path = get_kaggle_data(handle, file, out_dir)
    df = pd.read_csv(path)
    print(df.head())

    # split data
    df_train, df_test = train_test_split(
        df[NUMERIC_COLS + Y_COL], test_size=0.2, random_state=0
    )

    # scale data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_train[NUMERIC_COLS])
    X_test = scaler.transform(df_test[NUMERIC_COLS])

    # create tensors
    X_train_ts = torch.tensor(X_train, dtype=torch.float32)
    y_train_ts = torch.tensor(df_train[Y_COL].values, dtype=torch.float32)
    X_test_ts = torch.tensor(X_test, dtype=torch.float32)
    y_test_ts = torch.tensor(df_test[Y_COL].values, dtype=torch.float32)

    # load tensors into Datasets
    train_ds = TensorDataset(X_train_ts, y_train_ts)
    test_ds = TensorDataset(X_test_ts, y_test_ts)

    # create Dataloaders
    batch_size = 128
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # initialise model
    torch.manual_seed(0)
    model = FuelNet(in_features=len(NUMERIC_COLS))

    # training loop
    epoch = 200
    learning_rate = 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    training_losses = []
    eval_losses = []
    epochs = []

    for _ in range(epoch):
        training_losses.append(fuel_training_loop(train_dl, model, loss_fn, optimizer))
        eval_losses.append(fuel_eval(test_dl, model, loss_fn))
        epochs.append(_ + 1)

    fig, ax = plt.subplots()
    ax.plot(epochs[10:], training_losses[10:], label="Train")
    ax.plot(epochs[10:], eval_losses[10:], label="Eval")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    plt.show()
