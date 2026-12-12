import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
from projects.fuel_practice.pipeline import download_tracks
from projects.fuel_practice.config import NUMERIC_COLS, Y_COL
from projects.fuel_practice.model import FuelNet

if __name__ == "__main__":

    path = download_tracks()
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
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # initialise model
    model = FuelNet(in_features=len(NUMERIC_COLS))

    # training loop
    model.train()
    epoch = 200
    learning_rate = 2e-2
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    for _ in range(epoch):

        loss_sum = 0
        batch_count = 0

        for batch, (X, y) in enumerate(train_dl):
            batch_count = batch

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

        print(f"Average Loss for epoch {_}: {round(loss_sum/batch_count, 2)}")
