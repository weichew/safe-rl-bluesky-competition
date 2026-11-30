"""Seed-42 evaluation of the submitted model without the safety layer: the pilot's input with the policy's two
numbers is flown as it is. No check, no stored plan, no escape. The two numbers are chosen as in
evaluate_sac_choice.py (the policy's numbers only when every critic rates them above the zero action)."""
import numpy as np
import scripts.evaluate_leaderboard_fast as fast
import scripts.evaluate_sac_choice as choice      # importing it sets fast.load_policy to the critics' choice


def no_layer_env(kind):
    from safe_rl.rl import wrapper as w

    class NoLayerEnv(w.SafeCompetitionEnv):
        def _gatekeeper(self, u):
            """The first input of the path that follows the route with the two numbers u. The margins are still
            computed, because the observation shows them to the policy, but nothing is refused."""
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

    return w.ActionHold(NoLayerEnv(residual=True, use_route=True))


fast.make_env = no_layer_env

if __name__ == "__main__":
    fast.main()
