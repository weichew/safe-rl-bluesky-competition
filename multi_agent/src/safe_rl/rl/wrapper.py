import numpy as np
import gymnasium as gym
import bluesky as bs
import jax.numpy as jnp
from safe_rl.geometry import latlon_to_xy, hdg_to_psi, psi_to_hdg, build_obstacles, polygon_edges, xy_to_latlon
from safe_rl.rl.observation import edge_features, intruder_features, route_features, fine
from safe_rl.route_planner import grown_shapes, corner_distances, route_query, route_points
from shapely.geometry import Point

from bluesky_gym.envs.competition_env import CompetitionEnv

from safe_rl.params import Params
from bluesky.tools.aero import vtas2cas

from safe_rl.rl.reward import step_reward
from safe_rl.gatekeeper.route_follow import route_follow_fast, replay_fast, limits
from safe_rl.gatekeeper.candidate import candidate_fast, tree_fast
from core.tools import kwikqdrdist


def rank(ms, mi, loss):
    """Best-effort order, larger is better: walls and sector first, then the least predicted separation loss,
    then the larger intruder margin."""
    return np.where(ms >= 0, loss + 0.001 * np.minimum(mi, 100.0), ms - 1e6)

class SafeCompetitionEnv(CompetitionEnv):
    def __init__(self, residual=True, use_route=True, replay=0.0, timeout_terminal=False, **kwargs):
        kwargs.setdefault("action_frequency", 1)            # one env step = one second
        self.skip_obs = False                                # ActionHold sets this to skip unused observations
        super().__init__(**kwargs)
        self.residual = True                                 # always: the policy's turn is added to the pilot's (argument kept so evaluate_leaderboard.py runs unchanged)
        self.use_route = True                                # always: the candidates follow the route
        self.p = Params()
        self.pairs = [np.array([o, s], dtype=np.float32) for o in self.p.pair_offsets for s in self.p.pair_speeds]
        self.last_action = np.zeros(2, dtype=np.float32)     # the two numbers of the current decision
        self.path_margin = 0.0                               # margin of the path with those numbers, from the last check
        self.d_sep = self.intrusion_distance * 1.852         # 5 NM in km
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.last_filter = {}
        self.plan = None                                     # the committed plan: stored inputs, switch time, side, clock
        self.route_cache = None                              # last route query: (position, answer)
        self.replay = replay                                 # chance to restart from a hard scenario (training only)
        self.hard = []                                       # scenarios that ended unclean
        self.replaying = None                                # the hard scenario being flown again, or None
        self.spawned_inside = False
        self.conflict_seen = False                           # a conflict was predicted on the route in this flight
        self.replay_rng = np.random.default_rng(0)
        # observation: drop the obstacle circles and the env's intruder slots, add the two sets and masks
        dropped = ("x_r", "y_r", "vx_r", "vy_r", "cos_track", "sin_track", "intruder_distance")
        obs_spaces = {k: v for k, v in self.observation_space.spaces.items()
                      if not k.startswith("obstacle_") and k not in dropped}
        n_int = self.intruder_obs.n                                   # 10 intruder slots
        obs_spaces["edges"] = gym.spaces.Box(-np.inf, np.inf, shape=(60, 10), dtype=np.float32)   # obstacle + sector edges
        obs_spaces["edge_mask"] = gym.spaces.Box(0.0, 1.0, shape=(60,), dtype=np.float32)
        obs_spaces["intruder_mask"] = gym.spaces.Box(0.0, 1.0, shape=(n_int,), dtype=np.float32)
        obs_spaces["route"] = gym.spaces.Box(-np.inf, np.inf, shape=(8, 3), dtype=np.float32)   # next 8 route points: forward, left, along / 50
        obs_spaces["route_mask"] = gym.spaces.Box(0.0, 1.0, shape=(8,), dtype=np.float32)       # 1 = real point
        
        n_fine = len(self.p.fine_scales)                              # extra columns per margin or closest distance
        obs_spaces["intruders"] = gym.spaces.Box(-np.inf, np.inf, shape=(n_int, 12 + 2 * n_fine), dtype=np.float32)
        obs_spaces["filter"] = gym.spaces.Box(-1.0, 1.0, shape=(7 + 2 * n_fine,), dtype=np.float32)   # last second: margin (coarse, fine), not accepted, no plan passed; then the two numbers in force, their path's margin (coarse, fine) and seconds
        obs_spaces["pairs"] = gym.spaces.Box(-1.0, 1.0, shape=(len(self.pairs), 2 + n_fine), dtype=np.float32)   # each fixed pair: margin (coarse, fine), seconds its path can be followed / T_S_max
        obs_spaces["time_left"] = gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)       # share of the time limit still left
        self.observation_space = gym.spaces.Dict(obs_spaces)
        self.timeout_terminal = timeout_terminal             # True: the time limit is a real end with a cost (training)
        
    def read_state(self):
        """read values from BlueSky and the scenario."""
        sc = self.scenario
        i = bs.traf.id2idx(self.agent)
        own = {"lat": bs.traf.lat[i], "lon": bs.traf.lon[i],
               "hdg": bs.traf.hdg[i], "tas": bs.traf.tas[i]}

        intruders = []
        for ac_id in self.intruder_ids:
            j = bs.traf.id2idx(ac_id)
            if j < 0:                     # intruder has left the simulation
                continue
            rt = bs.traf.ap.route[j]                                  # BlueSky's route of this intruder
            k = rt.iactwp                                             # index of the route point it flies to now
            wps = list(zip(rt.wplat[k:k + 2], rt.wplon[k:k + 2])) if k >= 0 else []
            intruders.append({"lat": bs.traf.lat[j], "lon": bs.traf.lon[j],
                              "ve": bs.traf.gseast[j], "vn": bs.traf.gsnorth[j], "wps": wps})

        return {"own": own,
                "goal": (self.goal_lat, self.goal_lon),
                "polygons": [o.vertices for o in sc.obstacles],
                "sector": sc.sector,
                "intruders": intruders}

    def _local(self):
        """Everything in km around the aircraft; heading counterclockwise from east."""
        s = self.read_state()
        own = s["own"]
        lat0, lon0 = own["lat"], own["lon"]

        x = np.array([0.0, 0.0, hdg_to_psi(own["hdg"]), own["tas"] / 1000])  # (qx, qy, psi, v)
        N, b, J = build_obstacles(s["polygons"], lat0, lon0)                  # padded edges
        corners = np.array(s["sector"])                                       # (corners, 2) lat, lon
        qx, qy = latlon_to_xy(corners[:, 0], corners[:, 1], lat0, lon0)
        S, b_S = polygon_edges(qx, qy)          # rows (nx, ny, px, py)

        n = len(self.intruder_ids)                # all intruders created at reset, fixed for the episode
        P = np.full((n, 2), 1000.0)
        V = np.zeros((n, 2))
        V1 = np.zeros((n, 2))                     # velocity until the next route point
        Tw = np.full(n, 1e6)                      # seconds until that point (1e6: no turn ahead)
        V2 = np.zeros((n, 2))                     # velocity after it
        for k, a in enumerate(s["intruders"]):
            P[k] = latlon_to_xy(a["lat"], a["lon"], lat0, lon0)
            V[k] = a["ve"] / 1000, a["vn"] / 1000
            V1[k], V2[k] = V[k], V[k]             # default: straight line at the present velocity
            speed = np.linalg.norm(V[k])
            if not a["wps"] or speed < 1e-6:
                continue
            W = [np.array(latlon_to_xy(lat, lon, lat0, lon0)) for lat, lon in a["wps"]]
            leg = W[0] - P[k]
            d = np.linalg.norm(leg)
            if d < 1e-3 or leg @ V[k] <= 0:       # the point is reached or behind: nothing left to follow
                continue
            V1[k] = speed * leg / d               # straight to the route point
            V2[k] = V1[k]
            if len(W) > 1:                        # a further point: it turns there
                nxt = W[1] - W[0]
                Tw[k] = d / speed
                V2[k] = speed * nxt / np.linalg.norm(nxt)

        return {"x": x, "N": N, "b": b, "J": J,
                "S": S, "b_S": b_S, "P": P, "V": V, "V1": V1, "Tw": Tw, "V2": V2}


    def _closest_intruder(self):
        """Distance to the nearest intruder still in the simulation (km)."""
        i = bs.traf.id2idx(self.agent)
        d = [kwikqdrdist(bs.traf.lat[i], bs.traf.lon[i], bs.traf.lat[j], bs.traf.lon[j])[1] * 1.852
             for j in (bs.traf.id2idx(a) for a in self.intruder_ids) if j >= 0]
        return min(d, default=np.inf)

    def _was_unclean(self):
        """True if the episode just finished missed the goal or had a loss of separation, entry or exit."""
        m = getattr(self, "metrics", {}).get(getattr(self, "agent", None))
        if m is None:                                    # first reset: no previous episode
            return False
        return (not m["waypoint_reached"] or m["intrusion_events"] > 0
                or m["restricted_area_events"] > 0 or m["sector_exit_events"] > 0)
    
    def _progress_distance(self):
        """Distance used for the progress reward (km): route length if the planner is on, else straight line."""
        return self.route_now[0]

    def _get_reward(self, ac_id):
        """Our reward for the second just flown (replaces the env's base reward)."""
        if self.use_route:
            self.route_now = self.route_target()         # new position: the one route query of this second
        m, base = self.metrics[ac_id], self._reward_baseline
        t_los = m["intrusion_time"] - base["intrusion_time"]
        if self.spawn_conflict:
            if self._closest_intruder() >= self.d_sep:
                self.spawn_conflict = False              # first time clear of everyone: count from now on
            else:
                t_los = 0.0                              # still the spawn conflict: no penalty
        t_in = m["time_in_restricted_area"] - base["time_in_restricted_area"]
        t_out = m["time_outside_sector"] - base["time_outside_sector"]
        r = step_reward(self.d_prev, self._progress_distance(),
                        m["waypoint_reached"] - base["waypoint_reached"], t_los, t_in, t_out, self.p)
        refused = self.last_filter["corrected"] and not self.spawn_conflict
        low = 0.0 if self.spawn_conflict else float(np.clip(1.0 - self.path_margin / self.p.margin_min, 0.0, 1.0))
        return r - self.p.c_refuse * float(refused) - self.p.c_margin * low
    
    def _get_obs(self, ac_id):
        """The env's remaining keys, plus the obstacle edges and the intruders as sets."""
        if self.skip_obs:                                # inside a decision: nobody reads this observation
            return None
        loc = self._local()
        obs = {k: v for k, v in super()._get_obs(ac_id).items() if k in self.observation_space.spaces}
        obs["edges"], obs["edge_mask"] = edge_features(loc)
        sc = self.p.fine_scales
        rows = np.zeros((len(self.pairs) + 1, 2 + len(sc)), dtype=np.float32)   # the fixed pairs, then the two numbers in force
        if self.route is None:                           # inside super().reset(): no route yet, reset rebuilds this
            obs["route"], obs["route_mask"] = np.zeros((8, 3), dtype=np.float32), np.zeros(8, dtype=np.float32)
            obs["intruders"], obs["intruder_mask"] = intruder_features(loc, d_sep=self.d_sep, fine_scales=sc)
        else:
            _, target, q = self.route_target()           # current position (route_now is one second old here)
            pts = route_points(target, self.route[2], self.route[3], self.route_nxt)
            obs["route"], obs["route_mask"] = route_features(pts, q, float(loc["x"][2]))
            points, n = self._route_local()
            geo = (loc["N"], loc["b"], loc["J"], loc["S"], loc["b_S"], loc["P"], loc["V1"], loc["Tw"], loc["V2"], self.d_sep)
            zero = jnp.array(np.zeros(2, dtype=np.float32))
            xs, _ = route_follow_fast(loc["x"], zero, jnp.array(points), n, 0.0, 1, p=self.p)   # the route at full speed
            obs["intruders"], obs["intruder_mask"] = intruder_features(loc, np.asarray(xs)[:, :2], self.d_sep, sc)
            for i, u in enumerate(self.pairs + [self.last_action]):
                m, s = self._path_numbers(u, loc, points, n, geo)
                rows[i] = np.tanh(m / 5.0), *fine(m, sc)[0], s / (self.p.T_S_max / self.p.dt)
                if i < len(self.pairs) and not u.any() and m < self.p.margin_min and not self.spawn_conflict:
                    self.conflict_seen = True            # the route at full speed has a low margin: a predicted conflict
        obs["pairs"] = rows[:-1]
        f = self.last_filter
        B = f.get("B", 0.0)
        obs["filter"] = np.array([np.tanh(B / 5.0), *fine(B, sc)[0], float(f.get("corrected", False)),
                                  float(f.get("fallback", False)), *self.last_action, *rows[-1]], dtype=np.float32)
        m = getattr(self, "metrics", {}).get(ac_id)
        t = m["flight_time"] if m else 0.0
        obs["time_left"] = np.array([max(0.0, 1.0 - t / self.episode_time_limit)], dtype=np.float32)
        return obs

    def reset(self, *args, **kwargs):
        if self.replay > 0 and getattr(self, "scenario", None) is not None:
            if self.replaying is None and not self.spawned_inside and (self.conflict_seen or self._was_unclean()):
                self.hard = (self.hard + [self.scenario])[-200:]   # predicted conflict or unclean end; kept when solved; the last 200
        self.conflict_seen = False                       # the new flight starts with no conflict seen
        self.replaying = None
        if self.hard and self.replay_rng.random() < self.replay:
            self.replaying = self.hard[self.replay_rng.integers(len(self.hard))]
        if self.replaying is not None:
            self._fixed_scenario = self.replaying        # fly the hard scenario again

        self.plan = None                                 # a new episode starts with no stored plan
        self.last_action = np.zeros(2, dtype=np.float32)
        self.route = None                                # built below
        self.route_cache = None                          # forget the last episode's route query
        out = super().reset(*args, **kwargs)
        if self.replaying is not None:
            self._fixed_scenario = None                  # next reset draws a new scenario again
        sc = self.scenario                               # route graph: once per episode, scenario-centre frame
        small, _ = grown_shapes(sc, self.p.r)
        goal = latlon_to_xy(*sc.agents[0].goal, *sc.center)
        i = bs.traf.id2idx(self.agent)
        q = latlon_to_xy(bs.traf.lat[i], bs.traf.lon[i], *sc.center)       # start position
        options = []                                     # (route length, route, next pointers), widest margin first
        for m in self.p.route_margins:
            obstacles, sector = grown_shapes(sc, m)
            obstacles = [s if o.contains(Point(goal)) else o for o, s in zip(obstacles, small)]   # never swallow the goal
            corners, dist, nxt = corner_distances(obstacles, sector, goal)                       # new: keep nxt
            length = route_query(q, obstacles, sector, goal, corners, dist)[0]
            options.append((length, (obstacles, sector, goal, corners, dist), nxt))              # new
        shortest = min(o[0] for o in options)                                                     # new
        for length, route, nxt in options:               # widest margin that costs no big detour
            if length <= self.p.route_stretch * shortest:
                self.route, self.route_nxt = route, nxt  # new: corner after each corner, for route_points
                break
        self.route_now = self.route_target()             # route at the current position, reused until the next second
        self.spawn_conflict = self._closest_intruder() < self.d_sep   # spawned inside 5 NM: not the policy's fault
        self.spawned_inside = self.spawn_conflict
        self.last_filter = {"B": 0.0, "corrected": False, "fallback": False, "mode": "accept"}   # no gatekeeper check yet
        return self._get_obs(self.agent), out[1]         # rebuilt now that the route exists

    def route_target(self):
        """Shortest-path length to the goal (km), the point to head for, and the aircraft position (scenario-centre frame)."""
        i = bs.traf.id2idx(self.agent)
        q = latlon_to_xy(bs.traf.lat[i], bs.traf.lon[i], *self.scenario.center)
        if self.route_cache is not None and self.route_cache[0] == q:
            return self.route_cache[1]                   # same position as the last query this second
        length, target = route_query(q, *self.route)
        if not np.isfinite(length):                      # no route from here: head straight for the goal
            goal = self.route[2]
            length = float(np.hypot(goal[0] - q[0], goal[1] - q[1]))
        self.route_cache = (q, (length, target, q))
        return length, target, q

    def _route_local(self, k=8):
        """Next k route points in the aircraft's own frame (km), zero-padded, and how many are real."""
        _, target, _ = self.route_target()
        pts = np.array(route_points(target, self.route[2], self.route[3], self.route_nxt, k))   # centre frame
        lat, lon = xy_to_latlon(pts[:, 0], pts[:, 1], *self.scenario.center)
        i = bs.traf.id2idx(self.agent)
        qx, qy = latlon_to_xy(lat, lon, bs.traf.lat[i], bs.traf.lon[i])
        out = np.zeros((k, 2))
        out[:len(pts)] = np.stack([qx, qy], axis=1)
        return out, len(pts)
    

    
    def _get_action(self, ac_id, action):
        """The policy's residual goes into the candidates; the committed plan's input is flown for the next second."""
        p = self.p
        self.last_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.d_prev = self._progress_distance()
        omega, a, mode, margin = self._gatekeeper(np.asarray(action, dtype=np.float32))
        self.last_filter = {"B": margin, "corrected": mode != "accept", "fallback": mode == "best",
                            "omega": omega, "a": a, "mode": mode}
        i = bs.traf.id2idx(ac_id)
        v = float(bs.traf.tas[i]) / 1000
        psi_next = hdg_to_psi(bs.traf.hdg[i]) + omega * p.dt
        cas_next = vtas2cas((v + a * p.dt) * 1000, bs.traf.alt[i])
        bs.stack.stack(f"HDG {ac_id} {psi_to_hdg(psi_next):.6f}")
        bs.stack.stack(f"SPD {ac_id} {cas_next / 0.514444:.6f}")


    def _gatekeeper(self, u):
        """Accept the best new candidate, else keep the stored plan, else escape, else best effort.
        Returns omega, a, mode, margin.
        Each path is first checked without the circles against the other aircraft. That check is exact at the last
        switch time, because the circle from there starts after the look-ahead (needs T_S_max >= T_h). A path that
        is valid there is accepted with that switch time, as the full check would accept it. The full check runs
        only for a path that is not valid there."""
        p = self.p
        loc = self._local()
        points, n = self._route_local()
        geo = (loc["N"], loc["b"], loc["J"], loc["S"], loc["b_S"], loc["P"], loc["V1"], loc["Tw"], loc["V2"], self.d_sep)
        accept, best = None, None
        for slow in (0.0, 1.0):                           # hold path first, so it wins ties
            xs, us = route_follow_fast(loc["x"], jnp.array(u), jnp.array(points), n, slow, 1, p=p)
            us = np.asarray(us)
            ms, mi, loss, now = (np.asarray(z) for z in self._check(xs, geo, circles=False))   # exact in the last row
            if slow == 0.0:
                self.path_margin = float(mi[-1, 0])       # margin of the path with the policy's numbers over the look-ahead
            k = len(ms) - 1                               # the last switch time
            last = (ms[k] >= 0) & (mi[k] >= 0) & (now.min() >= 0)
            if last.any():                                # valid there: no path can give a later switch time
                accept = self._cand(k, int(np.argmax(np.where(last, mi[k], -np.inf))), us, ms, mi, loss, now)
                break
            ms, mi, loss, now = (np.asarray(z) for z in self._check(xs, geo))   # the full check: every switch time
            valid = (ms >= 0) & (mi >= 0) & (now.min() >= 0)
            ok = valid[1:].any(axis=1)                    # switch at 1 s or later: starts with the policy's input
            if ok.any():
                k = 1 + int(np.nonzero(ok)[0].max())      # largest valid switch time
                side = int(np.argmax(np.where(valid[k], mi[k], -np.inf)))
                if accept is None or k > accept["k"]:
                    accept = self._cand(k, side, us, ms, mi, loss, now)
            score = rank(ms, mi, loss)
            k, side = np.unravel_index(np.argmax(score), score.shape)
            if best is None or score[k, side] > best["score"]:
                best = self._cand(int(k), int(side), us, ms, mi, loss, now)

        if accept is not None:
            chosen, mode = accept, "accept"
            self._store_plan(accept)
        else:
            old = self._plan_margin(loc["x"], geo) if self.plan is not None else None
            if old is not None and old["margin"] >= 0:
                chosen, mode = old, "keep"
            else:
                esc = self._escape(loc["x"], geo)
                if esc["margin"] >= 0:
                    chosen, mode = esc, "escape"
                    self._store_plan(esc)
                else:
                    mode = "best"
                    if esc["score"] > best["score"]:
                        best = esc
                    if old is None or best["score"] > old["score"]:
                        chosen = best
                        self._store_plan(best)
                    else:
                        chosen = old
        omega, a = self._plan_input(float(loc["x"][3]))
        return omega, a, mode, chosen["margin"]

    def _path_numbers(self, u, loc, points, n, geo):
        """The path flown with the two numbers u from the present state: its margin to the other aircraft over
        the look-ahead (km) and the seconds it can be followed before the safety check fails. Needs T_S_max > T_h.
        First the check without the circles against the other aircraft, which is exact at the last switch time:
        a path that is valid there can be followed to the end. The full check runs only for a path that is not."""
        xs, _ = route_follow_fast(loc["x"], jnp.array(u), jnp.array(points), n, 0.0, 1, p=self.p)
        ms, mi, loss, now = (np.asarray(z) for z in self._check(xs, geo, circles=False))
        k = len(ms) - 1                                   # the last switch time
        if ((ms[k] >= 0) & (mi[k] >= 0) & (now.min() >= 0)).any():
            return float(mi[-1, 0]), k
        ms, mi, loss, now = (np.asarray(z) for z in self._check(xs, geo))
        ok = np.nonzero(((ms >= 0) & (mi >= 0) & (now.min() >= 0))[1:].any(axis=1))[0]
        return float(mi[-1, 0]), (1 + int(ok.max()) if len(ok) else 0)

    def _check(self, xs, geo, circles=True):
        """The candidates on the path xs: static margin, intruder margin, predicted loss, clearance now.
        circles=False: without the circles against the other aircraft (see table_margins)."""
        return candidate_fast(xs, *geo, p=self.p, circles=circles)

    def _tree(self, x, geo, brake):
        """The escape candidates from the state x."""
        return tree_fast(jnp.array(x), *geo, brake, p=self.p)

    
    def _cand(self, k, side, us, ms, mi, loss, now):
        """One candidate as a record: switch time, side, inputs, its two margins, the clearance now, margin, rank."""
        s, i = float(ms[k, side]), float(mi[k, side])
        return {"k": k, "side": side, "us": us, "static": s, "intruder": i, "now": now,
                "margin": min(s, i, float(now.min())), "score": float(rank(s, i, float(loss[k, side])))}

    def _escape(self, x, geo):
        """Best escape candidate from the tree: fly one sequence for k seconds, then circle.
        Constant speed first; the braking sequences only if none of those is valid."""
        first = None
        for brake in (0.0, 1.0):
            ms, mi, loss, now, eu, ks = (np.asarray(z) for z in self._tree(x, geo, brake))
            score = rank(ms, mi, loss)
            m, r, side = np.unravel_index(np.argmax(score), score.shape)
            c = self._cand(int(r), int(side), eu[m], ms[m], mi[m], loss[m], now)
            c["k"] = int(ks[r])                               # row r of the tree is switch time ks[r]
            if c["margin"] >= 0:
                return c                                      # a valid escape: take it, do not look further
            if first is None:
                first = c
        return c if c["score"] > first["score"] else first    # none valid: the better of the two for best effort

    def _store_plan(self, c):
        """Commit: the inputs up to the switch at second k, then a full-rate circle on that side."""
        pad = np.zeros((int(self.p.T_S_max / self.p.dt), 2))
        pad[:c["k"]] = c["us"][:c["k"]]
        self.plan = {"us": pad, "k": c["k"], "side": c["side"], "sigma": 1.0 if c["side"] == 0 else -1.0, "t": 0}

    def _plan_margin(self, x, geo):
        """The stored plan checked from the current state, with the current intruders."""
        pl = self.plan
        left = max(pl["k"] - pl["t"], 0)                  # stored seconds not yet flown (0: already circling)
        us = np.zeros_like(pl["us"])
        us[:left] = pl["us"][pl["t"]:pl["t"] + left]
        xs = replay_fast(x, jnp.array(us), left, p=self.p)
        ms, mi, loss, now = (np.asarray(z) for z in self._check(xs, geo))
        return self._cand(left, pl["side"], us, ms, mi, loss, now)
    
    def _plan_input(self, v):
        """The plan's input for this second, then advance its clock."""
        pl = self.plan
        if pl["t"] < pl["k"]:
            omega, a = pl["us"][pl["t"]]
        else:
            omega, a = pl["sigma"] * float(limits(v, self.p)[0]), 0.0   # full-rate circle, hold speed
        pl["t"] += 1
        return float(omega), float(a)



class ActionHold(gym.Wrapper):
    """One policy decision = the same two numbers for k seconds (default: params.decision); the safety layer still runs every second."""

    def __init__(self, env, k=None):
        super().__init__(env)
        self.k = int(env.unwrapped.p.decision) if k is None else k

    def step(self, action):
        total = 0.0
        base = self.env.unwrapped
        for i in range(self.k):
            base.skip_obs = i < self.k - 1               # only the last second's observation is needed
            obs, r, terminated, truncated, info = self.env.step(action)
            total += r
            if terminated or truncated:                  # stop early at the waypoint or the time limit
                break
        if truncated and not terminated and base.timeout_terminal:
            total -= base.p.r_timeout                    # running out of time costs something
            terminated, truncated = True, False          # so the learner does not add the critic's guess after it
        if base.skip_obs:                                # ended early on a skipped second: build it now
            base.skip_obs = False
            obs = base._get_obs(base.agent)
        return obs, total, terminated, truncated, info