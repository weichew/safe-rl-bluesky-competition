"""SAC training through the gatekeeper:  python -m scripts.train_sac [decisions] [processes] [zero|random]"""
import sys
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
from safe_rl.params import Params
from safe_rl.rl.encoder import SetExtractor
from safe_rl.rl.wrapper import SafeCompetitionEnv, ActionHold
from safe_rl.rl.critic import NormCriticPolicy


def make_env():
    return ActionHold(SafeCompetitionEnv(residual=True, use_route=True, replay=0.5, timeout_terminal=True))


class SafetyLogger(BaseCallback):
    """Averages over the episodes that ended since the last printout."""
    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.logger.record_mean("episode/reached", float(info["waypoint_reached"]))
                self.logger.record_mean("episode/flight_time", info["flight_time"])
                self.logger.record_mean("episode/los_events", info["intrusion_events"])
                self.logger.record_mean("episode/entries", info["restricted_area_events"])
                self.logger.record_mean("episode/exits", info["sector_exit_events"])
        return True



class ZeroStartSAC(SAC):
    """SAC whose first decisions come from its own policy (set near the zero action below), not from random actions."""
    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        return super()._sample_action(0, action_noise, n_envs)



if __name__ == "__main__":
    p = Params()
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 30_000     # decisions (30 s each)
    n_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 8         # one BlueSky per process
    start = sys.argv[3] if len(sys.argv) > 3 else "zero"          # "zero": first actions near zero; "random": the usual start
    env = VecNormalize(VecMonitor(SubprocVecEnv([make_env for _ in range(n_envs)])),
                       norm_obs=False, norm_reward=True)
    env.seed(0)                                                   # training scenarios: not seed 42 (evaluation)
    Learner = ZeroStartSAC if start == "zero" else SAC
    model = Learner(NormCriticPolicy, env,
                    buffer_size=p.buffer_size, learning_starts=p.learning_starts, batch_size=p.batch_size,
                    learning_rate=p.learning_rate, train_freq=p.train_freq, gradient_steps=p.gradient_steps,
                    ent_coef=f"auto_{p.ent_start}", target_entropy=p.target_entropy, verbose=1, seed=0,
                    policy_kwargs=dict(n_critics=p.n_critics, features_extractor_class=SetExtractor,
                                       features_extractor_kwargs=dict(set_dim=64)))
    if start == "zero":
        with torch.no_grad():                                     # mean action about 0, spread exp(-2) = 0.14
            model.actor.mu.weight.mul_(0.01)
            model.actor.mu.bias.zero_()
            model.actor.log_std.weight.zero_()
            model.actor.log_std.bias.fill_(-2.0)

    saver = CheckpointCallback(save_freq=20_000 // n_envs, save_path="results/checkpoints", name_prefix=f"sac_{start}")
    model.learn(total_timesteps=total, callback=[SafetyLogger(), saver])
    model.save(f"results/sac_{start}")