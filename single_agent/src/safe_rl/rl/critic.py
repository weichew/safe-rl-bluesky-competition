import torch
import torch.nn as nn
from stable_baselines3.common.policies import ContinuousCritic
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.torch_layers import create_mlp
from stable_baselines3.sac.policies import MultiInputPolicy


class NormCritic(ContinuousCritic):
    """SAC critics with layer normalisation after each hidden layer."""
    n_target = 0                                           # the target copy returns this many critics, drawn at random (0: all)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        net_arch, features_dim = kwargs["net_arch"], kwargs["features_dim"]
        activation_fn = kwargs.get("activation_fn", nn.ReLU)
        n_in = features_dim + get_action_dim(self.action_space)
        self.q_networks = []
        for i in range(self.n_critics):                    # same networks as the library's, plus the normalisation
            q_net = nn.Sequential(*create_mlp(n_in, 1, net_arch, activation_fn, post_linear_modules=[nn.LayerNorm]))
            self.add_module(f"qf{i}", q_net)
            self.q_networks.append(q_net)

    def forward(self, obs, actions):
        values = super().forward(obs, actions)             # one value per critic
        if self.n_target:                                  # the learning target: critics drawn at random
            return tuple(values[i] for i in torch.randperm(len(values))[:self.n_target])
        return values


class NormCriticPolicy(MultiInputPolicy):
    """The library's SAC policy for dictionary observations, with NormCritic as critic."""

    def make_critic(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        return NormCritic(**kwargs).to(self.device)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.critic_target.n_target = 2                    # the library takes the smallest of the values it gets back