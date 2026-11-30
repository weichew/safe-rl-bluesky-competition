"""The single-agent environment without the safety layer: the pilot's input with the policy's two numbers is flown
as it is. No check, no stored plan, no escape. The margins are still computed, because the observation shows them
to the policy and the reward charges a low margin."""
import numpy as np
from safe_rl.rl import wrapper as w


class NoLayerEnv(w.SafeCompetitionEnv):
    def _gatekeeper(self, u):
        """The first input of the path that follows the route with the two numbers u; nothing is refused."""
        p = self.p
        loc = self._local()
        points, n = self._route_local()
        geo = (loc["N"], loc["b"], loc["J"], loc["S"], loc["b_S"], loc["P"], loc["V1"], loc["Tw"], loc["V2"], self.d_sep)
        xs, us = w.route_follow_fast(loc["x"], w.jnp.array(u), w.jnp.array(points), n, 0.0, 1, p=p)
        ms, mi, loss, now = (np.asarray(z) for z in w.candidate_fast(xs, *geo, p=p))
        self.path_margin = float(mi[-1, 0])
        k = len(ms) - 1
        path = self._cand(k, int(np.argmax(mi[k])), np.asarray(us), ms, mi, loss, now)
        omega, a = path["us"][0]
        return float(omega), float(a), "accept", path["margin"]


def make_env():
    """As make_env in scripts/train_sac.py, with the environment above."""
    return w.ActionHold(NoLayerEnv(residual=True, use_route=True, replay=0.5, timeout_terminal=True))
