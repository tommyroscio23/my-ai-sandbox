import torch


def encode_board(
    board: list[int], player_mark: int, device: torch.device
) -> torch.Tensor:
    """
    Takes a flat 42-elements obs.board list and returns a (1,2,6,7) float32 tensor.
    """
    grid = torch.tensor(board, dtype=torch.long, device=device).view(6, 7)
    player_t = (grid == player_mark).float()
    opp_t = ((grid != 0) & (grid != player_mark)).float()
    board_t = torch.stack([player_t, opp_t], dim=0)
    return board_t.unsqueeze(0)


def get_valid_columns(boards: torch.Tensor) -> torch.Tensor:
    """
    Returns a (B, 7) tensor signalling which columns are valid for the next move
    True = valid
    """
    boards_sum = boards.sum(dim=1)
    return (boards_sum[:, 0, :] == 0)[0]


if __name__ == "__main__":

    import kaggle_environments as ke
    from utils.device import get_device

    env = ke.make("connectx", debug=True)
    steps = env.run([env.agents["random"], env.agents["random"]])
    if "board" in steps[-1][1]["observation"]:
        final_board = steps[-1][1]["observation"]["board"]
    else:
        final_board = steps[-1][0]["observation"]["board"]
    device = get_device()
    board = encode_board(board=final_board, player_mark=1, device=device)
    for row in board.sum(dim=1):
        print(f"{row}")
    print(board.shape, board.dtype, board.device)
    full_cols = get_valid_columns(board)
    print(f"Valid columns: {full_cols}")
