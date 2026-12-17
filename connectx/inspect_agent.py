import torch
from connectx.board_utils import get_valid_columns, encode_board


def to_tensor(grid: list, player_mark: int, device: torch.device) -> torch.Tensor:
    flat = [cell for row in grid for cell in row]
    return encode_board(flat, player_mark, device)


def render_board(board: torch.Tensor, logits: torch.Tensor):
    valid_mask = get_valid_columns(board)
    masked_logits = logits.masked_fill(~valid_mask, -1e9)
    probs = torch.softmax(masked_logits, dim=1)
    print("\n------ Probabilities per column -----\n")
    print(" ".join([str(round(i, 2)) for i in probs[0].tolist()]))
    print("\n-------------- Board --------------\n")
    symbols = {0: ".", 1: "X", 2: "O"}
    occupied = board[0, 0] + board[0, 1] * 2  # switch to (6,7) of 0/1/2 values
    occupied = occupied.int()
    for row in occupied.tolist():
        print("    ".join(symbols[cell] for cell in row))
    print("\n")


if __name__ == "__main__":

    from models.spatial_cnn import SpatialCNN
    from utils.device import get_device

    device = get_device()

    # create test boards
    empty_board = torch.zeros(1, 2, 6, 7, device=device)

    h_win = [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [2, 2, 2, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0],
    ]
    h_win_board = to_tensor(h_win, 1, device)

    v_block = [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0],
        [2, 1, 1, 0, 0, 0, 0],
    ]
    v_block_board = to_tensor(v_block, 1, device)

    full_col = [
        [2, 0, 0, 0, 0, 0, 0],
        [2, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0],
        [2, 1, 1, 0, 0, 0, 0],
    ]
    full_col_board = to_tensor(full_col, 1, device)

    # get logits & render
    model = SpatialCNN(2, 6, 7, 7).to(device)
    model.eval()
    with torch.no_grad():
        for board in [empty_board, h_win_board, v_block_board, full_col_board]:
            logits = model(board)
            render_board(board, logits)
