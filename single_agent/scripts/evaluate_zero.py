"""Seed-42 evaluation with a zero action: pilot, route and filter only, no learned policy."""
import numpy as np
import scripts.evaluate_leaderboard_fast as fast


def zero_policy(kind):
    return lambda obs, agent_id: np.zeros(2, dtype=np.float32)


fast.load_policy = zero_policy       # every worker uses this instead of loading the PPO model

if __name__ == "__main__":
    fast.main()