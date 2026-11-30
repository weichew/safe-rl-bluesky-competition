"""Multi-agent environment: CompetitionZooEnv in one-second steps, with our route and pilot for every aircraft."""
import numpy as np
import gymnasium as gym
import bluesky as bs
import jax.numpy as jnp
from shapely.geometry import Point
from shapely.ops import unary_union, polylabel
from bluesky.tools.aero import vtas2cas
from bluesky_zoo.competition.competition import CompetitionZooEnv

from safe_rl.params import Params
from safe_rl.geometry import latlon_to_xy, xy_to_latlon, hdg_to_psi, psi_to_hdg
from safe_rl.route_planner import grown_shapes, corner_distances, route_query, route_points, width_profile
from safe_rl.gatekeeper.route_follow import route_follow_fast, plan_path_fast
from safe_rl.gatekeeper.candidate import table_fast, tree_table_fast
from safe_rl.rl.wrapper import SafeCompetitionEnv
from safe_rl.rl.observation import edge_features, intruder_features, route_features, aircraft_rows, fine
from safe_rl.rl.reward import step_reward


def goal_outside(goal, obstacles, sector, p):
    """For a goal inside an obstacle: the point to fly to outside the obstacles from which the goal counts as
    reached, or None if there is none. The environment takes the aircraft out anywhere within p.d_goal of its
    goal. Of that disc, the part outside every obstacle and inside the sector is taken (its largest piece), and
    in it the centre of the largest circle that fits. The point is given only if that circle has at least the
    radius p.goal_outside_radius. `obstacles` and `sector` are the true shapes; everything in the frame of `goal`."""
    free = Point(goal).buffer(p.d_goal, quad_segs=32).difference(unary_union(obstacles)).intersection(sector)
    pieces = [s for s in getattr(free, "geoms", [free]) if s.geom_type == "Polygon" and s.area > 0.0]
    if not pieces:
        return None
    piece = max(pieces, key=lambda s: s.area)
    centre = polylabel(piece, tolerance=0.01)
    if piece.boundary.distance(centre) < p.goal_outside_radius:
        return None
    return (float(centre.x), float(centre.y))


class Aircraft:
    """What the single-agent wrapper keeps on `self`, for one aircraft of the multi-agent environment."""

    from_outside = False                                     # set by build_route
    route_target = SafeCompetitionEnv.route_target           # the single-agent code, used unchanged
    _progress_distance = SafeCompetitionEnv._progress_distance
    _get_action = SafeCompetitionEnv._get_action             # the safety layer and the command to BlueSky
    _cand = SafeCompetitionEnv._cand
    _escape = SafeCompetitionEnv._escape
    _store_plan = SafeCompetitionEnv._store_plan
    _plan_margin = SafeCompetitionEnv._plan_margin
    _plan_input = SafeCompetitionEnv._plan_input
    _path_numbers = SafeCompetitionEnv._path_numbers         # margin and seconds of the path with two given numbers
    _closest_intruder = SafeCompetitionEnv._closest_intruder   # distance to the nearest other aircraft

    def __init__(self, ac_id, env):
        self.agent = ac_id                                   # the name the single-agent code uses for its own callsign
        self.env = env                                       # to reach the other aircraft's objects
        self.intruder_ids = [a for a in env.possible_agents if a != ac_id]   # the other aircraft, fixed for the episode
        self.p = env.p
        self.d_sep = env.d_sep
        self.plan = None                                     # the stored plan: inputs, switch second, side, clock
        self.path_margin = 0.0                               # margin of the path with the two numbers, from the last check
        self.wide = False                                    # True while the layer looks for a plan that also gives way (see _gatekeeper)
        self.give_way = []                                   # the aircraft this one gives way to in the present second
        self.passes = (0, "")                                # the layer's passes in the present second, and the first pass's answer
        self.last_filter = {"B": 0.0, "corrected": False, "fallback": False, "mode": "accept"}   # no check yet
        self.scenario = env.scenario
        self.goal = env._goal[ac_id]                         # (lat, lon)
        self.last_action = np.zeros(2, dtype=np.float32)     # the two numbers of the current decision
        self.route_cache = None                              # last route query: (position, answer)
        self.intent = None                                   # last path with the two numbers in force: (second, positions)
        self.charged = []                                    # other aircraft refused in this second because of this aircraft's stored plan
        self.lost_second = (None, 0.0)                       # (second, the share of it this aircraft has lost), set by lost()
        self.build_route()
        self.route_now = self.route_target()                 # route at the current position
        self.d_prev = self.route_now[0]                      # route length before the second, for the progress reward
        self.spawn_conflict = self._closest_intruder() < self.d_sep   # spawned inside 5 NM: not the policy's fault

    def build_route(self):
        """The candidate routes to this aircraft's goal, once per episode (scenario-centre frame): one per route
        margin, widest margin first, kept in self.routes with their length and their free width.
        A goal inside an obstacle: if goal_outside() finds a point outside the obstacles from which the goal counts
        as reached, and a route to that point can be flown in time, the routes end at that point and every obstacle
        stays an obstacle (self.from_outside). Otherwise the obstacle that holds the goal is left out: for this
        aircraft it is no obstacle (self.passable; _local leaves it out of the layer's check too, and reward() does
        not charge the seconds inside it).
        The rule's choice (self.rule) is put in force. A route is usable if it exists and its narrowest free width
        holds the aircraft's smallest circle with the safety margin on both sides. A route is in time if at full
        speed it takes at most the time limit divided by route_stretch. The tightest margin is the smallest of
        route_margins: its route passes a corner closer than the layer's check lets the pilot's path pass it at
        full speed, so it comes after every other route in time. The rule takes the first of these groups that has
        a route:
            1. the usable routes that are in time;
            2. the routes in time that the layer can pass (choosable()), without the tightest margin: a narrow
               gap, when every usable route is a detour that cannot be finished inside the time limit;
            3. the route with the tightest margin, if it is in time and the layer can pass it;
            4. the usable routes, and if there is none all routes: the rule as it was before the time limit.
        Inside the group: the widest margin whose route is at most route_stretch times the group's shortest.
        set_route() puts another candidate in force."""
        sc, p = self.scenario, self.p
        goal = latlon_to_xy(*self.goal, *sc.center)
        true_shapes, edge = grown_shapes(sc, 0.0)            # the true obstacles and sector
        holds = np.array([o.contains(Point(goal)) for o in true_shapes])   # True: this obstacle holds our goal
        i = bs.traf.id2idx(self.agent)
        q = latlon_to_xy(bs.traf.lat[i], bs.traf.lon[i], *sc.center)       # start position
        radius = p.v_min ** 2 / (p.g0 * np.tan(np.deg2rad(p.phi_max)))    # km, the smallest circle the aircraft can fly
        width_min = 2.0 * (radius + p.r)                     # km, that circle with the safety margin on both sides
        limit = self.env.episode_time_limit / p.route_stretch   # s at full speed: a longer route is not in time
        # where the routes end, and which obstacles are left out: first the point outside the obstacles from which
        # the goal counts as reached, with every obstacle kept; then the goal itself, without the obstacles that hold it
        outside = goal_outside(goal, true_shapes, edge, p) if holds.any() else None
        ends = ([(outside, np.zeros_like(holds))] if outside is not None else []) + [(goal, holds)]
        for end, passable in ends:
            self.passable = passable

            def others(shapes):
                """The shapes of the obstacles that are obstacles for this aircraft."""
                return [s for s, gone in zip(shapes, self.passable) if not gone]

            exact = others(true_shapes)                      # for the free width
            small = others(grown_shapes(sc, p.r)[0])
            self.routes = []                                 # one candidate per margin, widest margin first
            for m in p.route_margins:
                obstacles, sector = grown_shapes(sc, m)
                obstacles = [s if o.contains(Point(end)) else o for o, s in zip(others(obstacles), small)]   # never swallow the end
                corners, dist, nxt = corner_distances(obstacles, sector, end)
                length, target = route_query(q, obstacles, sector, end, corners, dist)
                left, free = np.zeros(0), np.zeros(0)        # no route: no free width to measure
                if np.isfinite(length):                      # a route exists: its free width, point by point
                    points = [q] + route_points(target, end, corners, nxt, k=len(corners) + 2)   # the whole route
                    left, free = width_profile(points, exact, edge)
                width = float(free.min()) if len(free) else np.inf   # its narrowest free width
                self.routes.append({"margin": m, "km": float(length), "width": width, "left": left, "free": free,
                                    "usable": bool(np.isfinite(length) and width >= width_min),
                                    "route": (obstacles, sector, end, corners, dist), "nxt": nxt})
            if any(self.routes[k]["km"] / p.v_max <= limit for k in self.choosable()):
                break                                        # a route to this end can be flown in time
        self.from_outside = self.passable is not holds       # True: the routes end at the point outside
        self.goal_shapes = [o for o, gone in zip(true_shapes, self.passable) if gone]   # obstacles left out, for the reward
        in_time = [o["km"] / p.v_max <= limit for o in self.routes]
        usable = [k for k, o in enumerate(self.routes) if o["usable"]]
        passable = [k for k in self.choosable() if in_time[k]]   # in time, and the layer can pass
        tight = min(p.route_margins)                         # the tightest margin
        group = ([k for k in usable if in_time[k]]               # 1
                 or [k for k in passable if self.routes[k]["margin"] > tight]   # 2
                 or passable                                     # 3
                 or usable or list(range(len(self.routes))))     # 4
        shortest = min(self.routes[k]["km"] for k in group)
        self.rule = next(k for k in group if self.routes[k]["km"] <= p.route_stretch * shortest)   # the candidate the rule chooses
        self.set_route(self.rule)

    def set_route(self, k):
        """Put candidate k of self.routes in force. Meant for second 0, before anything is flown: the stored route
        query, the route length for the reward and the rows of the table are renewed. The order of the decision
        seconds (env.place) was computed with the routes before; whoever calls this computes it again."""
        o = self.routes[k]
        self.choice = k                                      # the candidate in force
        self.route, self.route_nxt, self.route_margin = o["route"], o["nxt"], o["margin"]
        self.route_cache, self.intent = None, None           # answers computed with the route before
        self.route_now = self.route_target()                 # route at the current position
        self.d_prev = self.route_now[0]                      # route length before the second, for the progress reward
        self.env.table_time = None                           # every row of the table is written again when next read


    def choosable(self):
        """The candidates that can be put in force, as places in self.routes: the route exists, its time at full
        speed is within the time limit, and its narrowest free width lets the layer pass at the lowest speed
        (the safety margin and half a step on both sides)."""
        p = self.p
        gap = 2.0 * (p.r + p.v_min * p.dt / 2)               # km
        return [k for k, o in enumerate(self.routes)
                if o["km"] / p.v_max <= self.env.episode_time_limit and o["width"] >= gap]

    def _route_local(self, k=8):
        """The single-agent _route_local. If the routes end at the point outside the obstacle that holds the goal
        (self.from_outside), the goal itself is put after that point while there is a place left: the pilot's
        limit on the last leg then belongs to the goal's own disc, and the layer's check ends where a path
        reaches that disc."""
        points, n = SafeCompetitionEnv._route_local(self, k)
        if self.from_outside and n < k:
            i = bs.traf.id2idx(self.agent)
            points[n] = latlon_to_xy(*self.goal, bs.traf.lat[i], bs.traf.lon[i])
            n += 1
        return points, n

    def next_points(self, k=2):
        """The next k points of this aircraft's route as (lat, lon): what the others use to predict it."""
        _, target, _ = self.route_target()
        pts = np.array(route_points(target, self.route[2], self.route[3], self.route_nxt, k))   # centre frame
        lat, lon = xy_to_latlon(pts[:, 0], pts[:, 1], *self.scenario.center)
        return list(zip(lat, lon))

    def read_state(self):
        """Own aircraft, obstacles, sector, and the other aircraft with the next points of their routes."""
        sc = self.scenario
        i = bs.traf.id2idx(self.agent)
        own = {"lat": bs.traf.lat[i], "lon": bs.traf.lon[i], "hdg": bs.traf.hdg[i], "tas": bs.traf.tas[i]}
        others = []
        for ac_id in self.intruder_ids:
            j = bs.traf.id2idx(ac_id)
            if j < 0:                                        # it has reached its goal and left the simulation
                continue
            others.append({"lat": bs.traf.lat[j], "lon": bs.traf.lon[j],
                           "ve": bs.traf.gseast[j], "vn": bs.traf.gsnorth[j],
                           "wps": [] if self.env.shared else self.env.craft[ac_id].next_points()})
        return {"own": own, "goal": self.goal, "polygons": [o.vertices for o in sc.obstacles],
                "sector": sc.sector, "intruders": others}


    def write_row(self, back=0):
        """This aircraft's row of the table: where it is at each of the next T_S_max seconds if it flies its stored
        plan, as (lat, lon), and its speed now. back=1 right after the layer's answer, when the input of this second
        is commanded but not flown yet. Before the first answer there is no stored plan and the route at full speed
        stands in. From the second after it reaches its goal the aircraft is gone (nan)."""
        p = self.p
        x = self.state()
        if self.plan is None:
            points, n = self._route_local()
            xs, _ = route_follow_fast(x, jnp.zeros(2), jnp.array(points), n, 0.0, 1, p=p)
        else:
            pl = self.plan
            t = pl["t"] - back                               # first stored input not flown yet
            left = max(pl["k"] - t, 0)                       # stored seconds not yet flown (0: already circling)
            us = np.zeros_like(pl["us"])
            us[:left] = pl["us"][t:t + left]
            xs = plan_path_fast(x, jnp.array(us), left, pl["sigma"], p=p)
        q = np.array(xs)[:, :2]                              # own frame, km; T_S_max + 1 rows
        i = bs.traf.id2idx(self.agent)
        lat0, lon0 = bs.traf.lat[i], bs.traf.lon[i]
        goal = np.array(latlon_to_xy(*self.goal, lat0, lon0))
        reached = np.nonzero(np.linalg.norm(q - goal, axis=1) < self.env.distance_margin)[0]
        if len(reached):
            q[reached[0] + 1:] = np.nan                      # deleted by the environment once it is at its goal
        lat, lon = xy_to_latlon(q[:, 0], q[:, 1], lat0, lon0)
        self.env.table[self.agent] = (np.stack([lat, lon], axis=1), float(x[3]))


    def intended(self):
        """Where this aircraft flies if nothing changes: its pilot's path along its route with the two numbers in
        force, as (lat, lon) at each second. From the second after it reaches its goal: nan.
        Computed once per second and then reused by every aircraft that looks at this one."""
        if self.intent is not None and self.intent[0] == self.env.sim_time:
            return self.intent[1]
        x = self.state()
        points, n = self._route_local()
        xs, _ = route_follow_fast(x, jnp.array(self.last_action), jnp.array(points), n, 0.0, 1, p=self.p)
        q = np.array(xs)[:, :2]                              # own frame, km
        i = bs.traf.id2idx(self.agent)
        lat0, lon0 = bs.traf.lat[i], bs.traf.lon[i]
        goal = np.array(latlon_to_xy(*self.goal, lat0, lon0))
        reached = np.nonzero(np.linalg.norm(q - goal, axis=1) < self.env.distance_margin)[0]
        if len(reached):
            q[reached[0] + 1:] = np.nan                      # deleted by the environment once it is at its goal
        lat, lon = xy_to_latlon(q[:, 0], q[:, 1], lat0, lon0)
        self.intent = (self.env.sim_time, np.stack([lat, lon], axis=1))
        return self.intent[1]
    
    def observe(self):
        """This aircraft's observation: its own keys, the walls, its route, one row per other aircraft, the
        distances between the other aircraft, the nine fixed pairs and the layer's last answer. For the critics
        only: each other aircraft's numbers (other_numbers) and whether it is before or after this one in the
        order of precedence (other_order)."""
        env, p = self.env, self.p
        sc = p.fine_scales
        if env.shared:
            env.refresh_table()                              # every row of the table from the present states
        loc = self._local()                                  # with shared plans this also sets self.tab and self.tab_long
        x = loc["x"]
        i = bs.traf.id2idx(self.agent)
        lat0, lon0 = bs.traf.lat[i], bs.traf.lon[i]
        obs = {**env.waypoint_obs.observe(self.agent, [self.goal[0]], [self.goal[1]]),
               **env.airspeed_obs.observe(self.agent),
               **env.sector_obs.observe(self.agent, self.scenario.sector, not env._outside_sector[self.agent])}
        obs["edges"], obs["edge_mask"] = edge_features(loc)
        left_km, target, q = self.route_target()             # the km of route left, the point to head for, our position
        pts = route_points(target, self.route[2], self.route[3], self.route_nxt)
        obs["route"], obs["route_mask"] = route_features(pts, q, float(x[2]))
        # the route in force in a few numbers: its time left at full speed as a share of the time limit, and the
        # narrowest free width still ahead at the scales p.width_scales. The widths were measured along the route at
        # second 0; a point is ahead while its km of route left are not more than ours (plus one step of 0.5 km).
        cand = self.routes[self.choice]
        ahead = cand["free"][cand["left"] <= left_km + 0.5]
        width = float(ahead.min()) if len(ahead) else np.inf # nothing measured ahead: nothing narrow
        obs["route_summary"] = np.array([left_km / (p.v_max * env.episode_time_limit),
                                         *np.tanh(width / np.asarray(p.width_scales))], dtype=np.float32)
        points, n = self._route_local()
        xs, _ = route_follow_fast(x, jnp.zeros(2), jnp.array(points), n, 0.0, 1, p=p)
        path = np.asarray(xs)[:, :2]                         # our route at full speed, a position per second

        if env.shared:                                       # rows from the table, one fixed row per callsign
            n_o = len(self.intruder_ids)
            P = np.full((n_o, 2), 1000.0)                    # 1000 km: not there
            V, G, wait, nxt = np.zeros((n_o, 2)), np.zeros((n_o, 2)), np.zeros(n_o), np.zeros(n_o)
            intent = np.full((len(path), n_o, 2), 1000.0)
            for k, ac_id in enumerate(self.intruder_ids):
                j = bs.traf.id2idx(ac_id)
                if j < 0:                                    # it has reached its goal and left the simulation
                    continue
                c = env.craft[ac_id]
                P[k] = latlon_to_xy(bs.traf.lat[j], bs.traf.lon[j], lat0, lon0)
                V[k] = bs.traf.gseast[j] / 1000, bs.traf.gsnorth[j] / 1000
                G[k] = latlon_to_xy(*c.goal, lat0, lon0)
                wait[k] = p.T_S_max / p.dt if c.plan is None else max(c.plan["k"] - c.plan["t"], 0)
                nxt[k] = env.until_decision(ac_id) / p.decision
                ll = c.intended()
                qx, qy = latlon_to_xy(ll[:, 0], ll[:, 1], lat0, lon0)
                intent[:, k] = np.nan_to_num(np.stack([qx, qy], axis=1), nan=1000.0)
            ll, _ = env.table[self.agent]                    # our own row of the table: where we are if we fly our stored plan
            mx, my = latlon_to_xy(ll[:, 0], ll[:, 1], lat0, lon0)
            mine = np.nan_to_num(np.stack([mx, my], axis=1), nan=-1000.0)   # after our goal: far from every other row
            obs["intruders"], obs["intruder_mask"] = aircraft_rows(P, V, G, wait, nxt, self.tab_long, intent, path, mine,
                                                                   x, self.d_sep, sc)
        else:                                                # no table: the single-agent rows, the others on two straight legs
            P = loc["P"]
            obs["intruders"], obs["intruder_mask"] = intruder_features(loc, path, self.d_sep, sc)
        there = obs["intruder_mask"] > 0.5
        D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2) / 50.0     # distance between two other aircraft
        obs["pair_distance"] = np.where(there[:, None] & there[None, :], D, 0.0).astype(np.float32)
        # for the critics only: each other aircraft's two numbers in force, written twice. The second pair stands
        # for its next decision; the training loop writes the real one over it.
        obs["other_numbers"] = np.zeros((len(self.intruder_ids), 4), dtype=np.float32)
        for k, name in enumerate(self.row_names()):
            if name is not None:
                obs["other_numbers"][k] = np.tile(env.craft[name].last_action, 2)
        # for the critics only: +1 if the aircraft of the row is before this one in the order of precedence, -1 if
        # it is after this one, 0 for an empty row
        obs["other_order"] = np.zeros((len(self.intruder_ids), 1), dtype=np.float32)
        for k, name in enumerate(self.row_names()):
            if name is not None:
                obs["other_order"][k, 0] = 1.0 if env.precedence[name] < env.precedence[self.agent] else -1.0

        geo = (loc["N"], loc["b"], loc["J"], loc["S"], loc["b_S"], loc["P"], loc["V1"], loc["Tw"], loc["V2"], self.d_sep)
        rows = np.zeros((len(env.pairs) + 1, 2 + len(sc)), dtype=np.float32)   # the fixed pairs, then the two numbers in force
        for r, u in enumerate(env.pairs + [self.last_action]):
            m, s = self._path_numbers(u, loc, points, n, geo)
            rows[r] = np.tanh(m / 5.0), *fine(m, sc)[0], s / (p.T_S_max / p.dt)
        obs["pairs"] = rows[:-1]
        f = self.last_filter
        obs["filter"] = np.array([np.tanh(f["B"] / 5.0), *fine(f["B"], sc)[0], float(f["corrected"]),
                                  float(f["fallback"]), *self.last_action, *rows[-1]], dtype=np.float32)
        t = env.metrics[self.agent]["flight_time"]
        obs["time_left"] = np.array([max(0.0, 1.0 - t / env.episode_time_limit)], dtype=np.float32)
        return obs

    def row_names(self):
        """The callsign behind each row of the other aircraft in the observation; None for an empty row."""
        here = [a if bs.traf.id2idx(a) >= 0 else None for a in self.intruder_ids]
        if self.env.shared:
            return here                                      # one fixed row per callsign
        live = [a for a in here if a is not None]            # without shared plans: the live aircraft first
        return live + [None] * (len(here) - len(live))


    def blocker(self):
        """The aircraft that pays when this aircraft's path with its two numbers was refused: the one whose stored
        plan comes closest to that path within the look-ahead, if closer than the separation distance, and only if
        its stored plan is also that close to this aircraft's path with the numbers at zero. Otherwise the refusal
        is this aircraft's own doing, or comes from walls, and nobody pays: None.
        Read right after the layer's answer, while self.tab still holds the rows the layer has checked against."""
        points, n = self._route_local()
        x = self.state()

        def clearance(u):
            """Smallest clearance to each other aircraft's stored plan along our path with the two numbers u."""
            xs, _ = route_follow_fast(x, jnp.array(u), jnp.array(points), n, 0.0, 1, p=self.p)
            q = np.asarray(xs)[:len(self.tab)]               # our path over the look-ahead
            d = np.linalg.norm(q[:, None, :2] - self.tab, axis=2) - self.d_sep   # (seconds, aircraft)
            d = d - (q[:, 3:4] + self.tab_speed[None]) * self.p.dt / 2           # as in the layer's check
            return d[1:].min(axis=0)                         # from second 1 on

        d = clearance(self.last_action)
        k = int(d.argmin())
        if d[k] >= 0 or clearance(np.zeros(2, dtype=np.float32))[k] >= 0:
            return None
        return self.intruder_ids[k]

    def lost(self):
        """The share of the second just flown that this aircraft has lost: the route progress that is missing
        against the route at full speed. 0 on the route at full speed, 1 with no progress, 2 flying straight away
        from the goal. Computed once per second, then reused by the aircraft that pay for it and by the scripts."""
        if self.lost_second[0] != self.env.sim_time:
            self.route_now = self.route_target()             # new position: the one route query of this second
            gained = self.d_prev - self._progress_distance() # km of route flown off in this second
            self.lost_second = (self.env.sim_time, 1.0 - gained / (self.p.v_max * self.p.dt))
        return self.lost_second[1]

    def reward(self):
        """Our reward for the second just flown.
        With shared plans: minus c_step for every second lost (see lost()). This aircraft pays for its own lost
        seconds and for those of each other aircraft whose path was refused in this second because of this
        aircraft's stored plan. Minus one per second in loss of separation, inside an obstacle or outside the
        sector. A second inside the obstacle that holds this aircraft's goal is not charged: the layer lets it
        pass there. No goal bonus, no refusal term and no margin term.
        Without shared plans: the single-agent reward of this aircraft."""
        env, p = self.env, self.p
        lost = self.lost()                                   # also the one route query of this second
        m, base = env.metrics[self.agent], env._reward_baseline[self.agent]
        t_los = m["intrusion_time"] - base["intrusion_time"]
        if self.spawn_conflict:
            if self._closest_intruder() >= self.d_sep:
                self.spawn_conflict = False                  # first time clear of everyone: count from now on
            else:
                t_los = 0.0                                  # still the spawn conflict: no penalty
        t_in = m["time_in_restricted_area"] - base["time_in_restricted_area"]
        if any(o.contains(Point(self.route_now[2])) for o in self.goal_shapes):
            t_in = 0.0                                       # inside the obstacle that holds our goal: no penalty
        t_out = m["time_outside_sector"] - base["time_outside_sector"]
        charged, self.charged = self.charged, []
        if env.shared:
            # a share outside 0 to 2 can only come from a jump of the other aircraft's route length: not our doing
            others = sum(float(np.clip(env.craft[a].lost(), 0.0, 2.0)) for a in charged)
            return -p.c_step * (lost + others) - t_los - t_in - t_out
        r = step_reward(self.d_prev, self._progress_distance(),
                        m["waypoint_reached"] - base["waypoint_reached"], t_los, t_in, t_out, p)
        judged = env.layer and not self.spawn_conflict       # the layer's answer counts in the reward
        refused = judged and self.last_filter["corrected"]
        low = float(np.clip(1.0 - self.path_margin / p.margin_min, 0.0, 1.0)) if judged else 0.0
        return r - p.c_refuse * float(refused) - p.c_margin * low



    def _local(self):
        """The single-agent _local, without the obstacles that hold this aircraft's goal: their number of edges is
        set to zero, so the layer's check and the rows of the walls in the observation leave them out.
        With shared plans it also puts the other aircraft's rows of the table into this aircraft's frame:
        self.tab_long (T_S_max+1, n, 2) in km for the observation, its first T_h+1 seconds self.tab for the layer's
        check, and self.tab_speed (n,). The goal is put into this aircraft's frame too (self.goal_own): the layer's
        check ends where a path reaches the goal's disc.
        While self.wide is set (the layer's first pass, see _gatekeeper) it also builds self.tab_wide (T_h+1, 2n, 2):
        the same rows, and beside them the intended path of every aircraft this one gives way to (self.give_way);
        the other places of the second half hold 1000 km."""
        loc = SafeCompetitionEnv._local(self)
        loc["J"] = np.where(self.passable, 0, loc["J"])      # no edges: the distance to this obstacle is then always large
        i = bs.traf.id2idx(self.agent)
        self.goal_own = np.array(latlon_to_xy(*self.goal, bs.traf.lat[i], bs.traf.lon[i]))   # km, the goal seen from the aircraft
        if self.env.shared:
            p = self.p
            self.tab_long = np.full((int(p.T_S_max / p.dt) + 1, len(self.intruder_ids), 2), 1000.0)   # 1000 km: not there
            self.tab_speed = np.zeros(len(self.intruder_ids))
            for k, ac_id in enumerate(self.intruder_ids):
                if bs.traf.id2idx(ac_id) < 0:                # it has reached its goal and left the simulation
                    continue
                ll, self.tab_speed[k] = self.env.table[ac_id]
                x, y = latlon_to_xy(ll[:, 0], ll[:, 1], bs.traf.lat[i], bs.traf.lon[i])
                self.tab_long[:, k] = np.nan_to_num(np.stack([x, y], axis=1), nan=1000.0)
            self.tab = self.tab_long[:int(p.T_h / p.dt) + 1]   # the layer checks the look-ahead only
            if self.wide:
                above = np.full_like(self.tab, 1000.0)       # 1000 km: nobody to give way to in this place
                for k, ac_id in enumerate(self.intruder_ids):
                    if ac_id in self.give_way:
                        ll = self.env.craft[ac_id].intended()[:len(above)]
                        x, y = latlon_to_xy(ll[:, 0], ll[:, 1], bs.traf.lat[i], bs.traf.lon[i])
                        above[:, k] = np.nan_to_num(np.stack([x, y], axis=1), nan=1000.0)
                self.tab_wide = np.concatenate([self.tab, above], axis=1)
        return loc

    def held_up(self):
        """True if this aircraft's row of the table does not hold its intended path over the look-ahead: the layer's
        last answer was not to accept its path, or the stored plan goes onto its circle before T_h. Before its
        first answer the row is its route at full speed, which is its intended path: False."""
        pl = self.plan
        return pl is not None and (self.last_filter["corrected"] or pl["k"] - pl["t"] < int(self.p.T_h / self.p.dt))

    def _gatekeeper(self, u):
        """The single-agent layer, with the order of precedence of the environment (env.precedence, fixed for the
        episode). This aircraft gives way to every aircraft before it in that order that is held up (held_up()).
        First pass: the layer looks for a plan that is clear of the stored plans of all other aircraft and also of
        the intended paths of the aircraft it gives way to. If that pass finds a valid plan (accept, keep or
        escape), that is the answer. If it finds none, the stored plan is put back and the layer answers as it did
        before, against the stored plans only: the second pass. With nobody to give way to there is one pass, as
        before. Without shared plans: the single-agent layer unchanged."""
        env = self.env
        if not env.shared:
            return SafeCompetitionEnv._gatekeeper(self, u)
        mine = env.precedence[self.agent]
        self.give_way = [a for a in self.intruder_ids if bs.traf.id2idx(a) >= 0
                         and env.precedence[a] < mine and env.craft[a].held_up()]
        self.passes = (0, "")                                # passes of this second, and the first pass's answer
        if self.give_way:
            stored = None if self.plan is None else dict(self.plan)   # a pass advances the plan's clock
            self.wide = True
            out = SafeCompetitionEnv._gatekeeper(self, u)
            self.wide = False
            self.passes = (1, out[2])
            if out[2] != "best":
                return out                                   # a valid plan that also gives way
            self.plan = stored                               # none: the layer as before
            self.passes = (2, out[2])
        return SafeCompetitionEnv._gatekeeper(self, u)

    def _check(self, xs, geo, circles=True):
        """The candidates on the path xs: against the table of stored plans, or without shared plans against the predicted legs.
        circles=False: without the circles against the other aircraft (see table_margins).
        With shared plans the check ends where the path reaches the goal's disc (see table_margins)."""
        if not self.env.shared:
            return SafeCompetitionEnv._check(self, xs, geo, circles)
        tab, speed = (self.tab_wide, np.tile(self.tab_speed, 2)) if self.wide else (self.tab, self.tab_speed)
        return table_fast(xs, *geo[:5], tab, speed, self.d_sep, p=self.p, circles=circles, goal=self.goal_own)

    def _tree(self, x, geo, brake):
        """The escape candidates from the state x, checked in the same way."""
        if not self.env.shared:
            return SafeCompetitionEnv._tree(self, x, geo, brake)
        tab, speed = (self.tab_wide, np.tile(self.tab_speed, 2)) if self.wide else (self.tab, self.tab_speed)
        return tree_table_fast(jnp.array(x), *geo[:5], tab, speed, self.d_sep, brake, p=self.p, goal=self.goal_own)

    
    def state(self):
        """Own state (0, 0, heading, speed) in km and km/s; heading counterclockwise from east."""
        i = bs.traf.id2idx(self.agent)
        return np.array([0.0, 0.0, hdg_to_psi(bs.traf.hdg[i]), bs.traf.tas[i] / 1000])

    def command(self, action):
        """Send the pilot's input for the next second, with the policy's two numbers. No safety layer yet."""
        p = self.p
        self.last_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        x = self.state()
        points, n = self._route_local()
        _, us = route_follow_fast(x, jnp.array(self.last_action), jnp.array(points), n, 0.0, 1, p=p)
        omega, a = float(us[0, 0]), float(us[0, 1])          # first second of the path with these two numbers
        i = bs.traf.id2idx(self.agent)
        psi_next = x[2] + omega * p.dt
        cas_next = vtas2cas((x[3] + a * p.dt) * 1000, bs.traf.alt[i])
        bs.stack.stack(f"HDG {self.agent} {psi_to_hdg(psi_next):.6f}")
        bs.stack.stack(f"SPD {self.agent} {cas_next / 0.514444:.6f}")


class SafeCompetitionZooEnv(CompetitionZooEnv):
    """CompetitionZooEnv with one Aircraft object per callsign."""

    def __init__(self, layer=True, shared=True, **kwargs):
        kwargs.setdefault("action_frequency", 1)             # one env step = one second
        super().__init__(**kwargs)
        self.layer = layer                                   # False: route and pilot only
        self.shared = shared                                 # True: the layer checks against the table of stored plans
        self.skip_obs = False                                # True: no observation is built (for a second nobody reads)
        self.table = {}                                      # callsign -> (positions (T_S_max+1, 2) as lat, lon; speed)
        self.table_time = None                               # the second in which every row was last rewritten
        self.p = Params()
        self.d_sep = self.intrusion_distance * 1.852         # 5 NM in km
        self.pairs = [np.array([o, s], dtype=np.float32) for o in self.p.pair_offsets for s in self.p.pair_speeds]
        self.craft = {}                                      # callsign -> Aircraft, rebuilt at every reset
        two = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.action_spaces = {a: two for a in self.possible_agents}
        # observation: the base keys about the own aircraft and the sector, then ours
        base = self.observation_spaces[self.possible_agents[0]].spaces
        dropped = ("x_r", "y_r", "vx_r", "vy_r", "cos_track", "sin_track", "intruder_distance")
        sp = {k: v for k, v in base.items() if not k.startswith("obstacle_") and k not in dropped}
        n_o, n_fine = len(self.possible_agents) - 1, len(self.p.fine_scales)
        box = lambda lo, hi, *shape: gym.spaces.Box(lo, hi, shape=shape, dtype=np.float32)
        sp["edges"], sp["edge_mask"] = box(-np.inf, np.inf, 60, 10), box(0.0, 1.0, 60)        # obstacle + sector edges
        sp["route"], sp["route_mask"] = box(-np.inf, np.inf, 8, 3), box(0.0, 1.0, 8)          # next 8 route points
        sp["route_summary"] = box(0.0, np.inf, 1 + len(self.p.width_scales))                  # route time left / time limit; narrowest free width ahead at each scale
        sp["intruders"] = box(-np.inf, np.inf, n_o, 12 + 2 * n_fine + int(shared) * (3 + n_fine))   # one row per other aircraft
        sp["intruder_mask"] = box(0.0, 1.0, n_o)                                              # 1 = still in the simulation
        sp["pair_distance"] = box(0.0, np.inf, n_o, n_o)                                      # distance between two other aircraft / 50 km
        sp["other_numbers"] = box(-1.0, 1.0, n_o, 4)                                          # each other aircraft's numbers in force, and its next ones
        sp["other_order"] = box(-1.0, 1.0, n_o, 1)                                            # +1: that aircraft is before this one in the order of precedence; -1: after it
        sp["pairs"] = box(-1.0, 1.0, len(self.pairs), 2 + n_fine)                             # each fixed pair: margin, seconds
        sp["filter"] = box(-1.0, 1.0, 7 + 2 * n_fine)                                         # the layer's last answer
        sp["time_left"] = box(0.0, 1.0, 1)                                                    # share of the time limit still left
        space = gym.spaces.Dict(sp)
        self.observation_spaces = {a: space for a in self.possible_agents}

    def reset(self, seed=None, options=None):
        self.craft = {}                                      # no aircraft objects while the base reset runs
        out = super().reset(seed=seed, options=options)
        self.craft = {a: Aircraft(a, self) for a in self.agents}
        self.table, self.table_time = {}, None
        self.place = self.decision_order()                   # callsign -> place in the sequence of decision seconds
        self.precedence = self.precedence_order()            # callsign -> place in the order of precedence
        self.blocked = 0                                     # aircraft-seconds in which a path was refused because of another's stored plan
        return {a: self._get_obs(a) for a in self.agents}, out[1]


    def renew_routes(self):
        """After routes were put in force at second 0: every row of the table, the order of the decision seconds
        and the first observations again."""
        self.table, self.table_time = {}, None
        self.place = self.decision_order()
        self.precedence = self.precedence_order()
        return {a: self._get_obs(a) for a in self.agents}

    def draw_routes(self, share, rng):
        """Training: at second 0 each aircraft with more than one candidate it can fly is put, with chance `share`,
        on one of them drawn at random. An aircraft whose rule's route cannot be flown while another one can is
        always put on a drawn one. Returns the first observations again."""
        for a in self.agents:
            c = self.craft[a]
            options = c.choosable()
            forced = bool(options) and c.choice not in options   # the rule's route cannot be flown, another one can
            if forced or (len(options) > 1 and rng.random() < share):
                c.set_route(int(rng.choice(options)))
        return self.renew_routes()

    def draw_order(self, share, rng):
        """Training: at second 0, with chance `share`, the order of precedence is drawn at random instead of the
        longest route first, so that the critics also learn what other orders cost. Either way it stays fixed for
        the episode. Returns the first observations again."""
        if rng.random() < share:
            names = list(self.agents)
            self.precedence = {names[k]: place for place, k in enumerate(rng.permutation(len(names)))}
        return {a: self._get_obs(a) for a in self.agents}

    def refresh_table(self):
        """Every live aircraft writes its row from its present state, once per second."""
        if self.table_time != self.sim_time:
            for a in self.agents:
                self.craft[a].write_row()
            self.table_time = self.sim_time

    def precedence_order(self):
        """The order of precedence, fixed for the episode: callsign -> place, the aircraft with the longest route
        first (it has the least time to spare before the time limit); equal lengths in list order."""
        names = list(self.agents)
        order = sorted(range(len(names)), key=lambda k: (-self.craft[names[k]].route_now[0], k))
        return {names[k]: place for place, k in enumerate(order)}

    def decision_order(self):
        """The place of each aircraft in the sequence of decision seconds, fixed for the episode. First comes the
        aircraft whose route at full speed gets within the separation distance of another aircraft's route at the
        earliest second; aircraft with no such second follow in list order. A pair that is already within the
        separation distance at second 0 does not count: that loss of separation exists before any decision."""
        self.refresh_table()                                 # no stored plans yet: every row is the route at full speed
        names = list(self.agents)
        n = len(names)
        Q = np.stack([np.stack(latlon_to_xy(self.table[a][0][:, 0], self.table[a][0][:, 1], *self.scenario.center), axis=1)
                      for a in names], axis=1)               # (seconds, n, 2) km, scenario-centre frame
        D = np.linalg.norm(Q[:, :, None, :] - Q[:, None, :, :], axis=-1)        # (seconds, n, n) distance of each pair
        D = np.nan_to_num(D, nan=np.inf)                     # after its goal an aircraft is gone
        D[:, np.arange(n), np.arange(n)] = np.inf            # not with itself
        D[:, D[0] < self.d_sep] = np.inf                     # pairs already too close at second 0
        close = (D < self.d_sep).any(axis=2)                 # (seconds, n): too close to someone in this second
        first = np.where(close.any(axis=0), close.argmax(axis=0), np.inf)       # its earliest such second
        order = sorted(range(n), key=lambda k: (first[k], k))
        self.first_conflict = dict(zip(names, first))        # kept for checks
        return {names[k]: place for place, k in enumerate(order)}

    def offset(self, ac_id):
        """This aircraft's first decision second: the aircraft are spread evenly over one decision, in the order of self.place."""
        return int(self.place[ac_id] * self.p.decision / len(self.possible_agents))

    def due(self, ac_id):
        """True if the present second is a decision second of this aircraft."""
        t = self.sim_time - self.offset(ac_id)
        return t >= 0 and t % self.p.decision == 0

    def until_decision(self, ac_id):
        """Seconds from now to this aircraft's next decision second (0: it decides now)."""
        return (self.offset(ac_id) - self.sim_time) % self.p.decision

    def _get_obs(self, ac_id):
        """An aircraft gets an observation in its decision seconds, and a last one at its goal or at the time limit.
        None in every other second, while the base reset runs, and when skip_obs is set."""
        if ac_id not in self.craft:
            return None
        if self._waypoint_reached[ac_id] or self.sim_time >= self.episode_time_limit:
            return self.craft[ac_id].observe()
        if self.skip_obs or not self.due(ac_id):
            return None
        return self.craft[ac_id].observe()

    def _get_action(self, ac_id, action):
        """Called for one aircraft after another in the order of self.agents: that is the order in which they decide.
        A new pair of numbers counts only in a decision second of this aircraft; in between its last pair is held."""
        c = self.craft[ac_id]
        if action is None or not self.due(ac_id):
            action = c.last_action                           # held; zero before its first decision second
        c.d_prev = c._progress_distance()                    # route length before this second, for the progress reward
        if not self.layer:
            c.command(action)
            return
        if self.shared:
            self.refresh_table()                             # first aircraft of this second: every row from the present states
        c._get_action(ac_id, action)                         # the layer's answer, checked against the others' rows
        if self.shared:
            c.write_row(back=1)                              # its row now holds the plan it has just stored or kept
            if c.last_filter["corrected"] and not c.spawn_conflict:
                other = c.blocker()                          # its path was refused: whose stored plan lies across it?
                if other is not None:
                    self.craft[other].charged.append(ac_id)  # that aircraft pays for what this one loses in this second
                    self.blocked += 1

    def _get_reward(self, ac_id):
        """Our reward for the second just flown (replaces the base reward)."""
        return self.craft[ac_id].reward()