"""SAC training of the same policy without the safety layer, for the comparison in the report:

    python -m scripts.train_sac_no_layer [decisions] [processes]

Everything is as in scripts/train_sac.py with the word zero: network, reward, restart list, seeds, first actions
near zero. The only difference is the environment (scripts/no_layer_env.py), which flies the pilot's input with the
policy's two numbers as it is. The model is saved as results/sac_no_layer.zip."""
import sys
import torch
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
from safe_rl.params import Params
from safe_rl.rl.encoder import SetExtractor
from safe_rl.rl.critic import NormCriticPolicy
from scripts.train_sac import SafetyLogger, ZeroStartSAC
from scripts.no_layer_env import make_env

if __name__ == "__main__":
    p = Params()
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000    # decisions (30 s each)
    n_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 8         # one BlueSky per process
    env = VecNormalize(VecMonitor(SubprocVecEnv([make_env for _ in range(n_envs)])),
                       norm_obs=False, norm_reward=True)
    env.seed(0)                                                   # training scenarios: not seed 42 (evaluation)
    model = ZeroStartSAC(NormCriticPolicy, env,
                         buffer_size=p.buffer_size, learning_starts=p.learning_starts, batch_size=p.batch_size,
                         learning_rate=p.learning_rate, train_freq=p.train_freq, gradient_steps=p.gradient_steps,
                         ent_coef=f"auto_{p.ent_start}", target_entropy=p.target_entropy, verbose=1, seed=0,
                         policy_kwargs=dict(n_critics=p.n_critics, features_extractor_class=SetExtractor,
                                            features_extractor_kwargs=dict(set_dim=64)))
    with torch.no_grad():                                         # mean action about 0, spread exp(-2) = 0.14
        model.actor.mu.weight.mul_(0.01)
        model.actor.mu.bias.zero_()
        model.actor.log_std.weight.zero_()
        model.actor.log_std.bias.fill_(-2.0)
    saver = CheckpointCallback(save_freq=20_000 // n_envs, save_path="results/checkpoints", name_prefix="sac_no_layer")
    model.learn(total_timesteps=total, callback=[SafetyLogger(), saver])
    model.save("results/sac_no_layer")
