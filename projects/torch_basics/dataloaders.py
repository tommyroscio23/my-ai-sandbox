import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from projects.torch_basics.load_datasets import training_data, test_data

"""
Dataloader is an iterable abstracts that makes batching, shuffling and retrieval process 
speeding up easier
"""

train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=64, shuffle=True)

if __name__ == "__main__":

    # display image and label
    train_features, train_labels = next(iter(train_dataloader))
    print(f"Features batch shape: {train_features.size()}")
    print(f"Labels batch shape: {train_labels.size()}")
    img = train_features[0].squeeze()
    label = train_labels[0]
    plt.imshow(img, cmap="gray")
    plt.show()
    print(f"Label: {label}")
