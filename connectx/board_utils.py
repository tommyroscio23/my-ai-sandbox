import kaggle_environments as ke


def get_rows(board: list) -> list[list]:
    """
    Takes a flat 42 elements long list and returns a 6 x 7 list with ix 0 as top
    row
    """
    return [board[i : i + 7] for i in range(0, 42, 7)]


if __name__ == "__main__":

    env = ke.make("connectx", debug=True)
    steps = env.run([env.agents["random"], env.agents["random"]])
    if "board" in steps[-1][1]["observation"]:
        final_board = steps[-1][1]["observation"]["board"]
    else:
        final_board = steps[-1][0]["observation"]["board"]
    for row in get_rows(final_board):
        print(f"{row}")
