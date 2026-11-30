"""SAC policy for the multi-agent track: the critics also read the other aircraft's numbers, the actor does not."""
from safe_rl.rl.critic import NormCritic, NormCriticPolicy
from safe_rl.rl.encoder_multi_agent import AircraftExtractor


class OthersCriticPolicy(NormCriticPolicy):
    """NormCriticPolicy for AircraftExtractor. The actor's copy of the module is built by the library as usual
    (numbers=False). The critics' copy and the copy of their target are built here with numbers=True, so they
    read the key other_numbers of the observation."""

    def make_critic(self, features_extractor=None):
        if features_extractor is None:
            features_extractor = AircraftExtractor(self.observation_space, numbers=True, **self.features_extractor_kwargs)
        kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        return NormCritic(**kwargs).to(self.device)