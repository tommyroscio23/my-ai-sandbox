import random
import kaggle_environments as ke
from connectx.agent import random_agent, leftmost_agent

if __name__ == "__main__":

    random.seed(0)  # Seed for reproductibility

    # Simulating a match between two agents
    env = ke.make("connectx", debug=True)
    env.run([random_agent, leftmost_agent])
    print(env.render(mode="ansi"))
    statuses = [player["status"] for player in env.state]
    rewards = [player["reward"] for player in env.state]
    print("Statuses [P1, P2]:", statuses)
    print("Rewards [P1, P2]:", rewards)
