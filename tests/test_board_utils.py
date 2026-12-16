import pytest
import random
import torch
from connectx.board_utils import encode_board, get_valid_columns

random.seed(42)


def zero_board():
    return [0] * 42


def full_board():
    return [random.randint(1, 2) for _ in range(0, 42)]


def three_full_columns_board():
    return [random.randint(1, 2) if i < 3 else 0 for i in range(0, 7)] * 6


@pytest.mark.parametrize(
    "board",
    [zero_board(), full_board(), three_full_columns_board()],
    ids=["zero", "full", "three_full"],
)
def test_board_encoding(device, board):
    encoded = encode_board(board=board, player_mark=1, device=device)
    assert encoded.shape == torch.Size([1, 2, 6, 7])
    assert encoded.dtype == torch.float32
    assert encoded.sum().item() == sum([1 if i >= 1 else 0 for i in board])


@pytest.mark.parametrize(
    "board",
    [zero_board(), full_board(), three_full_columns_board()],
    ids=["zero", "full", "three_full"],
)
def test_player_switching(device, board):
    encoded_p1 = encode_board(board=board, player_mark=1, device=device)
    encoded_p2 = encode_board(board=board, player_mark=2, device=device)
    assert torch.equal(encoded_p1[0][0], encoded_p2[0][1])
    assert torch.equal(encoded_p1[0][1], encoded_p2[0][0])


@pytest.mark.parametrize(
    "board",
    [zero_board(), full_board(), three_full_columns_board()],
    ids=["zero", "full", "three_full"],
)
def test_valid_columns(device, board):
    encoded = encode_board(board=board, player_mark=1, device=device)
    batch = torch.cat([encoded, encoded], dim=0)
    valid_columns = get_valid_columns(batch)
    top_row = board[0:7]
    top_row_valid = torch.tensor(top_row, dtype=torch.float32, device=device) == 0
    assert torch.equal(valid_columns, top_row_valid)
