import torch
from connectx.board_utils import encode_board, get_valid_columns
from utils.device import get_device

test_board = [
    0,
    1,
    1,
    1,
    1,
    2,
    0,
    0,
    2,
    1,
    2,
    1,
    2,
    0,
    0,
    1,
    1,
    2,
    1,
    2,
    1,
    0,
    2,
    1,
    1,
    1,
    2,
    1,
    0,
    2,
    2,
    2,
    1,
    2,
    2,
    0,
    1,
    1,
    2,
    1,
    2,
    1,
]

player_board = [0 if x == 2 else x for x in test_board]
device = get_device()
board = encode_board(test_board, 1, device)

# test correct output shape return
size_test = board.shape == torch.Size([1, 2, 6, 7])
print(f"Size Test: {size_test}")

# test correct player switching
player_1_test = board
player_2_test = encode_board(test_board, 2, device)
player_inversing_test = (player_1_test[0][0] == player_2_test[0][1]).sum().item() == 42
print(f"Player inversing test: {player_inversing_test}")

# test correct valid columns
valid_columns_test = (
    get_valid_columns(board)
    == torch.tensor([True, False, False, False, False, False, True], device=device)
).sum().item() == 7
print(f"Valid columns test: {valid_columns_test}")
