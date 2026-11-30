"""The second policy of the multi-agent track, for held-up aircraft: which model decides at a decision second, and
how the second policy's two numbers reach the environment. Used by scripts/train_second_policy_multi_agent.py and
by scripts/evaluate_leaderboard_multi_agent.py (--second), so that training and evaluation switch in the same way."""
import numpy as np

HELD_DECISIONS = 1                                           # decision seconds in a row with the aircraft held up before the second policy takes over (1: at the first)


def to_env(u):
    """The second policy's two numbers as the environment reads them. The direction number is passed on as it is.
    The speed number is taken from its whole range onto the half the environment uses: -1 stays the lowest speed,
    +1 becomes 0 = full speed. (The environment reads only the negative half of a speed number.)"""
    u = np.clip(np.asarray(u, dtype=np.float32), -1.0, 1.0)
    return np.array([u[0], (u[1] - 1.0) / 2.0], dtype=np.float32)


def follow_seconds(c, u):
    """Seconds for which the aircraft c can follow the path with the two numbers u from its present state before
    the layer's check fails: the number the observation also gives for the nine fixed pairs (Aircraft.observe).
    Called in a decision second, after the observation of that second was built; it changes nothing."""
    env = c.env
    if env.shared:
        env.refresh_table()                                  # every row of the table from the present states, as observe() does
    loc = c._local()
    points, n = c._route_local()
    geo = (loc["N"], loc["b"], loc["J"], loc["S"], loc["b_S"], loc["P"], loc["V1"], loc["Tw"], loc["V2"], c.d_sep)
    return c._path_numbers(np.asarray(u, dtype=np.float32), loc, points, n, geo)[1]


class Switch:
    """Which model decides for each aircraft of one episode. One object per episode."""

    def __init__(self):
        self.on = set()                                      # aircraft for which the second policy decides at present
        self.row = {}                                        # aircraft -> held-up decision seconds in a row

    def second(self, c, u_kept):
        """Asked in a decision second of the aircraft c, with the two numbers the kept model gives there.
        True: the second policy decides in this decision second. False: the kept model's numbers are flown.
        The kept model decides whenever the path with its numbers can be followed for the whole look-ahead (T_h):
        the layer then stores a plan with which the aircraft is not held up. Otherwise the second policy decides
        if it decided at this aircraft's last decision second, or if the aircraft is held up now
        (Aircraft.held_up) for the HELD_DECISIONS-th decision second in a row."""
        a, p = c.agent, c.p
        if follow_seconds(c, u_kept) >= int(p.T_h / p.dt):
            self.on.discard(a)                               # handed back to the kept model
            self.row[a] = 0
            return False
        if a not in self.on:
            self.row[a] = self.row.get(a, 0) + 1 if c.held_up() else 0
            if self.row[a] >= HELD_DECISIONS:
                self.on.add(a)                               # taken over
        return a in self.on
