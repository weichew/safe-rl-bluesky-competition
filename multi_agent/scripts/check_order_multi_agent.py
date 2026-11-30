"""Check of the order of precedence the critics read (other_order) and of the start from a kept model, before the
training. Run from the repo root:  python -m scripts.check_order_multi_agent KEPT_MODEL.zip
1. Second 0 of the first training episode (seed 1000): in every aircraft's observation the +1 entries of
   other_order count the aircraft before it in the order of precedence, and each row says +1 exactly when that
   aircraft is before it. After env.draw_order with chance 1 the same holds for the drawn order.
2. A new model with the keys of the kept model plus other_order, started from the kept model (start_from): its
   actor gives the same numbers, and its critics and their target the same values, as the kept model's on those
   observations, for the policy's numbers and for random numbers.
3. That model saved, and its critics choosing the order (load_order): with the new column at zero they cannot
   tell two orders apart, so every summed gain is zero and the order stays the longest route first."""
import os
import sys
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from safe_rl.params import Params
from safe_rl.rl.critic_multi_agent import OthersCriticPolicy
from safe_rl.rl.encoder_multi_agent import AircraftExtractor
from safe_rl.rl.wrapper_multi_agent import SafeCompetitionZooEnv
from scripts.train_sac_multi_agent import Spaces, start_from
from scripts.evaluate_leaderboard_multi_agent import load_order


def wrong_entries(env):
    """Every aircraft's observation at this second, and the number of entries of other_order that do not fit
    env.precedence (all aircraft are still flying at second 0)."""
    bad, obs = 0, {}
    for a in env.agents:
        c = env.craft[a]
        obs[a] = c.observe()
        flags = obs[a]["other_order"][:, 0]
        for k, name in enumerate(c.row_names()):
            want = 0.0 if name is None else (1.0 if env.precedence[name] < env.precedence[a] else -1.0)
            bad += int(flags[k] != want)
        bad += int(int((flags > 0).sum()) != env.precedence[a])   # as many +1 as aircraft before it
    return bad, obs


if __name__ == "__main__":
    p = Params()
    env = SafeCompetitionZooEnv()
    env.reset(seed=1000)
    bad, obs = wrong_entries(env)
    print(f"1. longest route first: {bad} wrong entries of other_order (must be 0)")
    rule = dict(env.precedence)
    env.draw_order(1.0, np.random.default_rng(0))
    bad2, _ = wrong_entries(env)
    print(f"   drawn order: {'differs from' if env.precedence != rule else 'equals'} the longest route first, "
          f"{bad2} wrong entries (must be 0)")
    env.precedence = rule                                # back to the order the observations obs were built with

    old = SAC.load(sys.argv[1], device="cpu")
    keys = list(old.observation_space.spaces) + ["other_order"]
    first = env.possible_agents[0]
    space = gym.spaces.Dict({k: env.observation_space(first)[k] for k in keys})
    venv = VecNormalize(DummyVecEnv([lambda: Spaces(space, env.action_space(first))]), norm_obs=False, norm_reward=True)
    model = SAC(OthersCriticPolicy, venv, buffer_size=1000, batch_size=p.batch_size, learning_rate=p.learning_rate,
                ent_coef=f"auto_{p.ent_start}", target_entropy=p.target_entropy, seed=0, device="cpu",
                policy_kwargs=dict(n_critics=p.n_critics, features_extractor_class=AircraftExtractor,
                                   features_extractor_kwargs=dict(set_dim=64)))
    start_from(model, old)
    for m in (old, model):
        m.policy.set_training_mode(False)
        m.critic_target.n_target = 0                     # every critic of the target, not two drawn at random
    worst, rng = 0.0, np.random.default_rng(1)
    for a, o in obs.items():
        o_old, o_new = {k: o[k] for k in old.observation_space.spaces}, {k: o[k] for k in keys}
        u_old, u_new = old.predict(o_old, deterministic=True)[0], model.predict(o_new, deterministic=True)[0]
        worst = max(worst, float(np.abs(u_old - u_new).max()))
        t_old, _ = old.policy.obs_to_tensor(o_old)
        t_new, _ = model.policy.obs_to_tensor(o_new)
        for u in (u_old, rng.uniform(-1.0, 1.0, 2).astype(np.float32)):
            ut = torch.as_tensor(u).reshape(1, -1)
            with torch.no_grad():
                for net_old, net_new in ((old.critic, model.critic), (old.critic_target, model.critic_target)):
                    v_old, v_new = torch.cat(net_old(t_old, ut), dim=1), torch.cat(net_new(t_new, ut), dim=1)
                    worst = max(worst, float((v_old - v_new).abs().max()))
    same_ent = bool(torch.allclose(old.log_ent_coef.exp(), model.log_ent_coef.exp()))
    print(f"2. started from the kept model: largest difference in numbers or critic values {worst:.1e} (must be below 1e-5), "
          f"weight on acting randomly the same: {same_ent}")

    os.makedirs("results/checkpoints", exist_ok=True)
    model.critic_target.n_target = 2                     # as the training leaves it
    model.save("results/checkpoints/check_order_start")
    choose = load_order("results/checkpoints/check_order_start.zip")
    _, swapped = choose(env)
    largest = max(abs(v) for v in choose.score.values())
    print(f"3. order chosen by the critics with the new column at zero: largest summed gain {largest:.1e} (must be below 1e-4), "
          f"order {'unchanged' if env.precedence == rule else 'CHANGED'}, swapped {sum(swapped.values())}")
    ok = bad == 0 and bad2 == 0 and worst < 1e-5 and same_ent and largest < 1e-4 and env.precedence == rule
    print("all checks passed" if ok else "A CHECK FAILED")
    sys.exit(0 if ok else 1)
