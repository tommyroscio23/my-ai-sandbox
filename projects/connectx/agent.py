import random


def random_agent(obs, config) -> int:
    """
    Returns the index of a random valid column
    """

    valid_columns = []

    for c in range(0, config.columns):
        if obs.board[c] == 0:
            valid_columns.append(c)
    return random.choice(valid_columns)


def leftmost_agent(obs, config) -> int:
    """
    Returns the index of the leftmost valid column
    """

    for c in range(0, config.columns):
        if obs.board[c] == 0:
            return c
    raise IndexError("No valid moves left!")
