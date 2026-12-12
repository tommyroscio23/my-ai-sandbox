import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset
from projects.fuel_practice.pipeline import download_tracks
from projects.fuel_practice.config import NUMERIC_COLS, Y_COL

path = download_tracks()
df = pd.read_csv(path)
print(df.head())

# split data
df_train, df_test = train_test_split(df, test_size=0.2, random_state=0)

# create tensors
X_train = torch.tensor(df_train[NUMERIC_COLS].values, dtype=torch.float32)
y_train = torch.tensor(df_train[Y_COL].values, dtype=torch.float32)
X_test = torch.tensor(df_train[NUMERIC_COLS].values, dtype=torch.float32)
y_test = torch.tensor(df_train[Y_COL].values, dtype=torch.float32)
