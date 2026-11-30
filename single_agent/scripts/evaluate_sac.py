"""Seed-42 evaluation of a saved SAC model (default submission/sac_sa.zip; another one: SAC_MODEL=path)."""
import os
import scripts.evaluate_leaderboard_fast as fast

MODEL = os.environ.get("SAC_MODEL", "submission/sac_sa.zip")


def sac_policy(kind):
    from stable_baselines3 import SAC
    model = SAC.load(MODEL, device="cpu")
    return lambda obs, agent_id: model.predict(obs, deterministic=True)[0]


fast.load_policy = sac_policy        # every worker loads the SAC model instead of the PPO one

if __name__ == "__main__":
    fast.main()