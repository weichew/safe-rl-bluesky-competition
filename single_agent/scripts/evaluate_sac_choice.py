"""Seed-42 evaluation of a SAC model with the learned choice: the policy's two numbers are used only when every
critic rates them above the zero action (the route at full speed); otherwise the zero action is flown."""
import os
import numpy as np
import scripts.evaluate_leaderboard_fast as fast

MODEL = os.environ.get("SAC_MODEL", "submission/sac_sa.zip")


def choice_policy(kind):
    import torch
    from stable_baselines3 import SAC
    model = SAC.load(MODEL, device="cpu")
    model.policy.set_training_mode(False)
    zero = np.zeros(2, dtype=np.float32)

    def values(obs_t, u):
        """One value per critic for the two numbers u."""
        with torch.no_grad():
            return torch.cat(model.critic(obs_t, torch.as_tensor(u).reshape(1, -1)), dim=1)[0]

    def act(obs, agent_id):
        u = model.predict(obs, deterministic=True)[0]
        obs_t, _ = model.policy.obs_to_tensor(obs)
        gain = values(obs_t, u) - values(obs_t, zero)      # per critic: the policy's numbers minus the route
        return u if bool((gain > 0).all()) else zero.copy()
    return act


fast.load_policy = choice_policy

if __name__ == "__main__":
    fast.main()