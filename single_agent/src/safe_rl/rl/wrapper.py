import numpy as np
from dataclasses import replace
import gymnasium as gym
import bluesky as bs
import jax.numpy as jnp
from safe_rl.geometry import latlon_to_xy, hdg_to_psi, psi_to_hdg, build_obstacles, polygon_edges, xy_to_latlon
from safe_rl.rl.observation import edge_features, intruder_features, route_features, fine
from safe_rl.route_planner import grown_shapes, corner_distances, route_query, route_points, narrowest_width
from shapely.geometry import Point

from bluesky_gym.envs.competition_env import CompetitionEnv

from safe_rl.params import Params
from bluesky.tools.aero import vtas2cas

from safe_rl.rl.reward import step_reward
from safe_rl.gatekeeper.route_follow import route_follow_fast, replay_fast, limits
from safe_rl.gatekeeper.candidate import candidate_fast, tree_fast, candidate_events_fast, tree_events_fast
from core.tools import kwikqdrdist


def rank(ms, mi, loss, mo=None, events=None):
    """Best-effort order, larger is better: walls and sector first, then the least predicted separation loss,
    then the larger intruder margin. With mo (the margin to the aircraft that are not inside 5 NM at the present
    second): a candidate that keeps the walls, the sector and all those aircraft comes before every candidate
    that does not; inside each of the two groups the order is the one above.
    With events (the events the environment would count on the candidate, see candidate_events): among the
    candidates that keep the walls and the sector, fewer events come before everything above."""
    score = np.where(ms >= 0, loss + 0.001 * np.minimum(mi, 100.0), ms - 1e6)
    if mo is not None:
        score = np.where((ms >= 0) & (mo >= 0), np.asarray(score, dtype=np.float64) + 1e5, score)   # 1e5: larger than any loss
    if events is None:
        return score
    score = np.asarray(score, dtype=np.float64)
    return np.where(ms >= 0, score - 1e6 * np.minimum(events, 100), score - 1e9)   # 1e6 per event: more than 1e5 plus any loss

class SafeCompetitionEnv(CompetitionEnv):
    def __init__(self, residual=True, use_route=True, replay=0.0, timeout_terminal=False, **kwargs):
        kwargs.setdefault("action_frequency", 1)            # one env step = one second
        self.skip_obs = False                                # ActionHold sets this to skip unused observations
        super().__init__(**kwargs)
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
        self.spawn_set = None                                # the aircraft inside 5 NM in the first second of the flight
        self.spawn_entry = False                             # an aircraft came inside 5 NM during this flight's spawn conflict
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
        """Everything in km around the aircraft; heading counterclockwise from east.
        An obstacle that holds the goal (self.passable, set in reset) gets zero edges: the layer's check and the
        rows of the walls in the observation then leave it out."""
        s = self.read_state()
        own = s["own"]
        lat0, lon0 = own["lat"], own["lon"]

        x = np.array([0.0, 0.0, hdg_to_psi(own["hdg"]), own["tas"] / 1000])  # (qx, qy, psi, v)
        N, b, J = build_obstacles(s["polygons"], lat0, lon0)                  # padded edges
        if self.passable is not None:                                         # None only inside super().reset()
            J = np.where(self.passable, 0, J)                                 # no edges: the distance to this obstacle is then always large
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


    def _get_reward(self, ac_id):
        """Our reward for the second just flown (replaces the env's base reward).
        A second inside an obstacle that holds the goal is not charged: the layer lets the aircraft pass there.
        While a flight that started inside 5 NM is not yet clear of everyone, only aircraft that were not inside in its first second are charged."""
        self.route_now = self.route_target()             # new position: the one route query of this second
        m, base = self.metrics[ac_id], self._reward_baseline
        t_los = m["intrusion_time"] - base["intrusion_time"]
        if self.spawn_set is None:
            self.spawn_set = set(self._intruders_in_intrusion)   # the aircraft inside 5 NM in the first second: not the policy's fault
        if self.spawn_conflict:
            if self._closest_intruder() >= self.d_sep:
                self.spawn_conflict = False              # first time clear of everyone: count from now on
            else:
                new = self._intruders_in_intrusion - self.spawn_set   # aircraft that came inside 5 NM during the spawn conflict
                t_los = len(new) * self.p.dt             # only those are charged
                self.spawn_entry = self.spawn_entry or bool(new)
        t_in = m["time_in_restricted_area"] - base["time_in_restricted_area"]
        if t_in > 0 and self.passable.any():             # rare: inside an obstacle in a flight whose goal lies in an obstacle
            exact = grown_shapes(self.scenario, 0.0)[0]  # the true obstacles, scenario-centre frame
            here = Point(self.route_now[2])              # our position in that frame
            if any(o.contains(here) for o, gone in zip(exact, self.passable) if gone):
                t_in = 0.0                               # inside the obstacle that holds the goal: no penalty
        t_out = m["time_outside_sector"] - base["time_outside_sector"]
        r = step_reward(self.d_prev, self.route_now[0],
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
            if self.replaying is None and (self.spawn_entry or not self.spawned_inside) and (self.conflict_seen or self._was_unclean()):
                self.hard = (self.hard + [self.scenario])[-200:]   # predicted conflict or unclean end; kept when solved; the last 200
                if self.spawn_entry:
                    print("restart list: a flight with an aircraft inside 5 NM during the start conflict", flush=True)
        self.conflict_seen = False                       # the new flight starts with no conflict seen
        self.spawn_entry = False
        self.replaying = None
        if self.hard and self.replay_rng.random() < self.replay:
            self.replaying = self.hard[self.replay_rng.integers(len(self.hard))]
        if self.replaying is not None:
            self._fixed_scenario = self.replaying        # fly the hard scenario again

        self.plan = None                                 # a new episode starts with no stored plan
        self.last_action = np.zeros(2, dtype=np.float32)
        self.route = None                                # built below
        self.route_cache = None                          # forget the last episode's route query
        self.passable = None                             # which obstacles hold the goal: set below, not known inside super().reset()
        out = super().reset(*args, **kwargs)
        if self.replaying is not None:
            self._fixed_scenario = None                  # next reset draws a new scenario again
        sc, p = self.scenario, self.p                    # route graph: once per episode, scenario-centre frame
        goal = latlon_to_xy(*sc.agents[0].goal, *sc.center)
        exact, edge = grown_shapes(sc, 0.0)              # the true obstacles and sector
        self.passable = np.array([o.contains(Point(goal)) for o in exact], dtype=bool)   # True: this obstacle holds the goal

        def others(shapes):
            """The shapes of the obstacles that do not hold the goal."""
            return [s for s, gone in zip(shapes, self.passable) if not gone]

        exact = others(exact)                            # for the free width
        small = others(grown_shapes(sc, p.r)[0])
        i = bs.traf.id2idx(self.agent)
        q = latlon_to_xy(bs.traf.lat[i], bs.traf.lon[i], *sc.center)       # start position
        options = []                                     # (route length, route, next pointers, first point), widest margin first
        for m in p.route_margins:
            obstacles, sector = grown_shapes(sc, m)
            obstacles = [s if o.contains(Point(goal)) else o for o, s in zip(others(obstacles), small)]   # never swallow the goal
            corners, dist, nxt = corner_distances(obstacles, sector, goal)
            length, target = route_query(q, obstacles, sector, goal, corners, dist)
            options.append((length, (obstacles, sector, goal, corners, dist), nxt, target))

        def width(j):
            """Narrowest free width of candidate j along its whole route (km); infinite if there is no route."""
            length, route, nxt, target = options[j]
            if not np.isfinite(length):
                return np.inf
            points = [q] + route_points(target, goal, route[3], nxt, k=len(route[3]) + 2)   # the whole route
            return narrowest_width(points, exact, edge)

        def rule(places):
            """Among the candidates at these places: the widest margin that costs no big detour."""
            shortest = min(options[j][0] for j in places)
            return next(j for j in places if options[j][0] <= p.route_stretch * shortest)

        pick = rule(range(len(options)))
        # a route too narrow for the aircraft's smallest circle with the safety margin on both sides is replaced by
        # one wide enough, if there is one whose time at full speed leaves a reserve before the time limit
        radius = p.v_min ** 2 / (p.g0 * np.tan(np.deg2rad(p.phi_max)))    # km, the smallest circle the aircraft can fly
        width_min = 2.0 * (radius + p.r)                                  # km
        if width(pick) < width_min:
            in_time = self.episode_time_limit / p.route_stretch           # s
            wide = [j for j in range(len(options))
                    if options[j][0] / p.v_max <= in_time and width(j) >= width_min]
            if wide:
                pick = rule(wide)
        self.route, self.route_nxt = options[pick][1], options[pick][2]   # route_nxt: corner after each corner, for route_points
        self.route_now = self.route_target()             # route at the current position, reused until the next second
        self.spawn_conflict = self._closest_intruder() < self.d_sep   # spawned inside 5 NM: not the policy's fault
        self.spawned_inside = self.spawn_conflict
        self.spawn_set = None                            # set in the first second (see _get_reward)
        self.last_filter = {"B": 0.0, "corrected": False, "fallback": False, "mode": "accept"}   # no gatekeeper check yet
        return self._get_obs(self.agent), out[1]         # rebuilt now that the route exists

    
    def route_target(self):
        """Shortest-path length to the goal (km), the point to head for, and the aircraft position (scenario-centre frame).
        In a second in which the planner finds no route from the position, the point stays the last one found in this
        flight and the length is measured through it. Before any was found: the goal and the straight line to it."""
        i = bs.traf.id2idx(self.agent)
        q = latlon_to_xy(bs.traf.lat[i], bs.traf.lon[i], *self.scenario.center)
        if self.route_cache is None:
            self.route_last = None                       # first query of a flight: no route point found yet
        elif self.route_cache[0] == q:
            return self.route_cache[1]                   # same position as the last query this second
        length, target = route_query(q, *self.route)
        if np.isfinite(length):                          # a route: remember its first point and the length from there
            self.route_last = (target, length - float(np.hypot(target[0] - q[0], target[1] - q[1])))
        elif self.route_last is not None:                # no route from here: keep the last route point found
            target, rest = self.route_last
            length = float(np.hypot(target[0] - q[0], target[1] - q[1])) + rest
        else:                                            # no route found yet in this flight: straight for the goal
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
        self.d_prev = self.route_now[0]
        omega, a, mode, margin = self._gatekeeper(np.asarray(action, dtype=np.float32))
        self.last_filter = {"B": margin, "corrected": mode != "accept", "fallback": mode == "best",
                            "omega": omega, "a": a, "mode": mode}
        i = bs.traf.id2idx(ac_id)
        v = float(bs.traf.tas[i]) / 1000
        psi_next = hdg_to_psi(bs.traf.hdg[i]) + omega * p.dt
        cas_next = vtas2cas((v + a * p.dt) * 1000, bs.traf.alt[i])
        bs.stack.stack(f"HDG {ac_id} {psi_to_hdg(psi_next):.6f}")
        bs.stack.stack(f"SPD {ac_id} {cas_next / 0.514444:.6f}")

    def _others(self, loc, geo):
        """The layer's inputs without the aircraft whose loss of separation is already counted, or None if there
        is none: the aircraft the environment holds as inside 5 NM at the present second
        (self._intruders_in_intrusion, the set its event count uses). They are placed far away, so they play no part."""
        present = [a for a in self.intruder_ids if bs.traf.id2idx(a) >= 0]   # the rows of P, in this order (read_state)
        rows = [k for k, a in enumerate(present) if a in self._intruders_in_intrusion]
        if not rows:
            return None
        P = loc["P"].copy()
        P[rows] = 1e4                                     # km
        return geo[:5] + (P,) + geo[6:]
    

    def _count_inputs(self, loc):
        """The inputs of the event count (candidate_events): the other aircraft's predicted motion, the separation
        distance, and for every row of P whether the environment holds that aircraft as inside 5 NM at the present
        second (self._intruders_in_intrusion, the set its event count uses)."""
        present = [a for a in self.intruder_ids if bs.traf.id2idx(a) >= 0]   # the rows of P, in this order (read_state)
        inside = np.zeros(len(loc["P"]), dtype=bool)
        inside[:len(present)] = [a in self._intruders_in_intrusion for a in present]
        return loc["P"], loc["V1"], loc["Tw"], loc["V2"], self.d_sep, inside



    def _gatekeeper(self, u):
        """Accept the best new candidate, else keep the stored plan, else escape, else best effort.
        Best effort (no candidate is valid; always so while an aircraft is inside 5 NM): first the candidates that
        keep the walls and the sector, then those on which the environment would count fewer events
        (candidate_events; counted only while an aircraft is inside 5 NM), then the order of rank with others (see _others).
        Returns omega, a, mode, margin."""
        p = self.p
        loc = self._local()
        points, n = self._route_local()
        geo = (loc["N"], loc["b"], loc["J"], loc["S"], loc["b_S"], loc["P"], loc["V1"], loc["Tw"], loc["V2"], self.d_sep)
        others = self._others(loc, geo)                   # None unless an aircraft is inside 5 NM now
        accept, paths = None, []
        for slow in (0.0, 1.0):                           # hold path first, so it wins ties
            xs, us = route_follow_fast(loc["x"], jnp.array(u), jnp.array(points), n, slow, 1, p=p)
            ms, mi, loss, now = (np.asarray(z) for z in candidate_fast(xs, *geo, p=p))
            mo = None if others is None else np.asarray(candidate_fast(xs, *others, p=p)[1])
            if slow == 0.0:
                self.path_margin = float(mi[-1, 0])       # margin of the path with the policy's numbers over the look-ahead
            us = np.asarray(us)
            paths.append((xs, us, ms, mi, loss, now, mo))  # kept for the best effort
            valid = (ms >= 0) & (mi >= 0) & (now.min() >= 0)
            ok = valid[1:].any(axis=1)                    # switch at 1 s or later: starts with the policy's input
            if ok.any():
                k = 1 + int(np.nonzero(ok)[0].max())      # largest valid switch time
                side = int(np.argmax(np.where(valid[k], mi[k], -np.inf)))
                if accept is None or k > accept["k"]:
                    accept = self._cand(k, side, us, ms, mi, loss, now, mo)
            if accept is not None and accept["k"] == len(ms) - 1:
                break                                     # valid up to the last switch time: the braking path cannot replace it

        if accept is not None:
            chosen, mode = accept, "accept"
            self._store_plan(accept)
        else:
            old = self._plan_margin(loc["x"], geo, others) if self.plan is not None else None
            if old is not None and old["margin"] >= 0:
                chosen, mode = old, "keep"
            else:
                count = self._count_inputs(loc) if others is not None else None   # the count acts only while an aircraft is inside 5 NM
                esc = self._escape(loc["x"], geo, others, count)
                if esc["margin"] >= 0:
                    chosen, mode = esc, "escape"
                    self._store_plan(esc)
                else:
                    mode = "best"                         # nothing valid: every rank from here on has the event count
                    best = None
                    for xs, us, ms, mi, loss, now, mo in paths:
                        ev = None if count is None else np.asarray(candidate_events_fast(xs, *count, p=p))
                        score = rank(ms, mi, loss, mo, ev)
                        k, side = np.unravel_index(np.argmax(score), score.shape)
                        if best is None or score[k, side] > best["score"]:
                            best = self._cand(int(k), int(side), us, ms, mi, loss, now, mo, ev)
                    if esc["score"] > best["score"]:
                        best = esc
                    if old is not None:
                        old = self._plan_margin(loc["x"], geo, others, count)
                    if old is None or best["score"] > old["score"]:
                        chosen = best
                        self._store_plan(best)
                    else:
                        chosen = old
        omega, a = self._plan_input(float(loc["x"][3]))
        return omega, a, mode, chosen["margin"]
    
    def _path_numbers(self, u, loc, points, n, geo):
        """The path flown with the two numbers u from the present state: its margin to the other aircraft over
        the look-ahead (km) and the seconds it can be followed before the safety check fails. Needs T_S_max > T_h."""
        xs, _ = route_follow_fast(loc["x"], jnp.array(u), jnp.array(points), n, 0.0, 1, p=self.p)
        ms, mi, loss, now = (np.asarray(z) for z in candidate_fast(xs, *geo, p=self.p))
        ok = np.nonzero(((ms >= 0) & (mi >= 0) & (now.min() >= 0))[1:].any(axis=1))[0]
        return float(mi[-1, 0]), (1 + int(ok.max()) if len(ok) else 0)

    def _cand(self, k, side, us, ms, mi, loss, now, mo=None, ev=None):
        """One candidate as a record: switch time, side, inputs, its two margins, the clearance now, margin, rank.
        mo: see rank; given only while an aircraft is inside 5 NM. ev: see rank; given only in the best effort."""
        s, i = float(ms[k, side]), float(mi[k, side])
        o = None if mo is None else float(mo[k, side])
        e = None if ev is None else float(ev[k, side])
        return {"k": k, "side": side, "us": us, "static": s, "intruder": i, "now": now,
                "margin": min(s, i, float(now.min())), "score": float(rank(s, i, float(loss[k, side]), o, e))}

    def _escape(self, x, geo, others=None, count=None):
        """Best escape candidate from the tree: fly one sequence for k seconds, then circle.
        First the sequences that keep the speed or brake: block lengths in the order of tree_blocks; for each,
        constant speed first, then the braking sequences. Only if none of these is valid: the sequences that
        speed up, block lengths in the same order. The first valid one is taken. None valid: the better of
        the two (constant speed, braking) with the first block length, as before.
        others: see _others; given only while an aircraft is inside 5 NM, for the best-effort order.
        count: see _count_inputs; with it the two candidates of the first block length are the best of their
        trees in the order with the event count (rank)."""
        first = None
        for speeds in ((0.0, 1.0), (-1.0,)):                  # values of brake: keep and brake first, speeding up last
            for block in self.p.tree_blocks:
                p = replace(self.p, tree_block=block)         # the same tree with this block length
                for brake in speeds:
                    ms, mi, loss, now, eu, ks = (np.asarray(z) for z in tree_fast(jnp.array(x), *geo, brake, p=p))
                    mo = None if others is None else np.asarray(tree_fast(jnp.array(x), *others, brake, p=p)[1])
                    score = rank(ms, mi, loss, mo)
                    m, r, side = np.unravel_index(np.argmax(score), score.shape)
                    c = self._cand(int(r), int(side), eu[m], ms[m], mi[m], loss[m], now, None if mo is None else mo[m])
                    c["k"] = int(ks[r])                       # row r of the tree is switch time ks[r]
                    if c["margin"] >= 0:
                        return c                              # a valid escape: take it, do not look further
                    if brake >= 0 and block == self.p.tree_blocks[0]:
                        if count is not None:                 # this tree has no valid one: its best in the order with the event count
                            ev = np.asarray(tree_events_fast(jnp.array(x), *count, brake, p=p))
                            score = rank(ms, mi, loss, mo, ev)
                            m, r, side = np.unravel_index(np.argmax(score), score.shape)
                            c = self._cand(int(r), int(side), eu[m], ms[m], mi[m], loss[m], now,
                                           None if mo is None else mo[m], ev[m])
                            c["k"] = int(ks[r])
                        if first is None or c["score"] > first["score"]:
                            first = c                         # none valid: best effort stays the one of the first block length
                if now.min() < 0:
                    return first                              # inside a wall or inside 5 NM right now: no sequence can be valid
        return first

    def _store_plan(self, c):
        """Commit: the inputs up to the switch at second k, then a full-rate circle on that side."""
        pad = np.zeros((int(self.p.T_S_max / self.p.dt), 2))
        pad[:c["k"]] = c["us"][:c["k"]]
        self.plan = {"us": pad, "k": c["k"], "side": c["side"], "sigma": 1.0 if c["side"] == 0 else -1.0, "t": 0}

    def _plan_margin(self, x, geo, others=None, count=None):
        """The stored plan checked from the current state, with the current intruders.
        others: see _others; given only while an aircraft is inside 5 NM, for the best-effort order.
        count: see _count_inputs; given only in the best effort, so that the plan's rank has the event count."""
        pl = self.plan
        left = max(pl["k"] - pl["t"], 0)                  # stored seconds not yet flown (0: already circling)
        us = np.zeros_like(pl["us"])
        us[:left] = pl["us"][pl["t"]:pl["t"] + left]
        xs = replay_fast(x, jnp.array(us), left, p=self.p)
        ms, mi, loss, now = (np.asarray(z) for z in candidate_fast(xs, *geo, p=self.p))
        mo = None if others is None else np.asarray(candidate_fast(xs, *others, p=self.p)[1])
        ev = None if count is None else np.asarray(candidate_events_fast(xs, *count, p=self.p))
        return self._cand(left, pl["side"], us, ms, mi, loss, now, mo, ev)
    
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