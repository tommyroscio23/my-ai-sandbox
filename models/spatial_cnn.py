import torch
from torch import nn


class SpatialCNN(nn.Module):

    def __init__(
        self,
        in_channels: int,
        height: int,
        width: int,
        num_actions: int,
        conv_channels: int = 16,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=conv_channels,  # num of kernels/filters
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.Flatten(start_dim=1),  # flatten at the channel level
            nn.Linear(
                in_features=height * width * conv_channels, out_features=num_actions
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


if __name__ == "__main__":
    single_board = torch.randn(
        1,
        2,
        6,
        7,
    )
    batch_boards = torch.randn(64, 2, 6, 7)
    model = SpatialCNN(
        in_channels=2, height=6, width=7, num_actions=7, conv_channels=16
    )
    print("Single output:", model(single_board).shape)  # Expected: torch.Size([1, 7])
    print("Batch output: ", model(batch_boards).shape)  # Expected: torch.Size([64, 7])
