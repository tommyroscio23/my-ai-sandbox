import random
import kaggle_environments as ke
from connectx.agents import random_agent, leftmost_agent, n_step_lookahead

if __name__ == "__main__":

    random.seed(0)  # Seed for reproductibility

    # Simulating a match between two agents
    env = ke.make("connectx", debug=True)
    env.run(["negamax", n_step_lookahead])
    print(env.render(mode="ansi"))
    statuses = [player["status"] for player in env.state]
    rewards = [player["reward"] for player in env.state]
    print("Statuses [P1, P2]:", statuses)
    print("Rewards [P1, P2]:", rewards)
