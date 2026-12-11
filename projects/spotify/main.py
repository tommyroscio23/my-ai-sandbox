import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import TensorDataset
from projects.spotify.pipeline import download_tracks, load_tracks
from projects.spotify.config import NUMERIC_COLS, Y_COL

path = download_tracks()
df = load_tracks(path)
print(df.head())

# split data
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_idx, test_idx = next(gss.split(df, groups=df["track_id"]))
train_df = df.iloc[train_idx]
test_df = df.iloc[test_idx]

# create datasets
X_train = torch.tensor(train_df[NUMERIC_COLS].values, dtype=torch.float32)
y_train = torch.tensor(train_df[Y_COL], dtype=torch.float32)
