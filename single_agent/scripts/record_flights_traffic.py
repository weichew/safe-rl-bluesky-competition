"""Per-second record of chosen seed-42 flights together with the other aircraft, flown with the choice by reward critics:

    SAC_MODEL=submission/sac_sa.zip python -m scripts.record_flights_traffic 827

Writes three files in results/, NAME = the flight numbers joined by "_":
record_NAME_own.csv     one row per second, the same columns as scripts/record_flights.py
record_NAME_others.csv  one row per second and other aircraft: position (km, scenario-centre frame), ground velocity (m/s)
record_NAME_static.csv  once per flight: the goal, the sector corners and the obstacle corners (km, same frame)"""
import csv
import os
import sys
import numpy as np
import torch
import bluesky as bs
from stable_baselines3 import SAC
from scripts.evaluate_leaderboard_fast import draw_scenarios
from safe_rl.rl.wrapper import SafeCompetitionEnv, ActionHold
from safe_rl.geometry import latlon_to_xy

MODEL = os.environ.get("SAC_MODEL", "submission/sac_sa.zip")
COLUMNS = ["flight", "t", "mode", "plan_k", "plan_t", "side", "margin", "path_margin", "route_left", "tas", "omega", "a",
           "sep", "x", "y", "u0", "u1", "used", "policy0", "policy1", "gain"]
OTHERS = ["flight", "t", "id", "x", "y", "v_east", "v_north"]
STATIC = ["flight", "what", "number", "x", "y"]


class Recorded(SafeCompetitionEnv):
    """Adds one row per second: what the safety layer chose and what was flown, and where the other aircraft are."""
    def _get_action(self, ac_id, action):
        super()._get_action(ac_id, action)
        f, pl = self.last_filter, self.plan
        i = bs.traf.id2idx(ac_id)
        c = self.scenario.center
        t = int(self.metrics[ac_id]["flight_time"])
        x, y = latlon_to_xy(bs.traf.lat[i], bs.traf.lon[i], *c)
        self.rec.append([self.flight, t, f["mode"], pl["k"], pl["t"], pl["side"],
                         round(float(f["B"]), 3), round(float(self.path_margin), 3), round(float(self.d_prev), 2),
                         round(float(bs.traf.tas[i]), 1), round(float(f["omega"]), 4), round(float(f["a"]) * 1000, 3),
                         round(float(self._closest_intruder()), 2), round(float(x), 2), round(float(y), 2),
                         *np.round(self.last_action, 3), self.used, *np.round(self.policy_numbers, 3), round(self.gain, 4)])
        for name in self.intruder_ids:
            j = bs.traf.id2idx(name)
            if j < 0:                                        # this aircraft has left the simulation
                continue
            xj, yj = latlon_to_xy(bs.traf.lat[j], bs.traf.lon[j], *c)
            self.others.append([self.flight, t, name, round(float(xj), 2), round(float(yj), 2),
                                round(float(bs.traf.gseast[j]), 1), round(float(bs.traf.gsnorth[j]), 1)])
        if self.flight not in self.static_done:              # once per flight
            self.static_done.add(self.flight)
            s = self.read_state()
            gx, gy = latlon_to_xy(s["goal"][0], s["goal"][1], *c)
            self.static.append([self.flight, "goal", 0, round(float(gx), 2), round(float(gy), 2)])
            for lat, lon in np.array(s["sector"]):
                sx, sy = latlon_to_xy(lat, lon, *c)
                self.static.append([self.flight, "sector", 0, round(float(sx), 2), round(float(sy), 2)])
            for m, poly in enumerate(s["polygons"]):
                for lat, lon in np.array(poly):
                    ox, oy = latlon_to_xy(lat, lon, *c)
                    self.static.append([self.flight, "obstacle", m, round(float(ox), 2), round(float(oy), 2)])


def write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    flights = [int(a) for a in sys.argv[1:]]
    scen = draw_scenarios(max(flights) + 1)                  # before the env is created
    env = ActionHold(Recorded(residual=True, use_route=True))
    base = env.unwrapped
    base.rec, base.others, base.static, base.static_done = [], [], [], set()
    model = SAC.load(MODEL, device="cpu")
    model.policy.set_training_mode(False)
    zero = np.zeros(2, dtype=np.float32)

    def values(obs_t, u):
        """One value per critic for the two numbers u."""
        with torch.no_grad():
            return torch.cat(model.critic(obs_t, torch.as_tensor(u).reshape(1, -1)), dim=1)[0]

    for ep in flights:
        base._fixed_scenario = scen[ep]
        base.flight = ep
        obs, _ = env.reset()
        done = False
        while not done:
            u = model.predict(obs, deterministic=True)[0]
            obs_t, _ = model.policy.obs_to_tensor(obs)
            gain = float((values(obs_t, u) - values(obs_t, zero)).min())   # the smallest gain over the critics
            base.used, base.gain, base.policy_numbers = int(gain > 0), gain, u
            obs, _, term, trunc, info = env.step(u if gain > 0 else zero.copy())
            done = term or trunc
        print(f"flight {ep}: reached {info['waypoint_reached']}, {info['flight_time']:.0f} s, "
              f"{info['intrusion_events']} events, {info['intrusion_time']:.0f} s lost separation", flush=True)

    name = "_".join(str(a) for a in flights)
    write(f"results/record_{name}_own.csv", COLUMNS, base.rec)
    write(f"results/record_{name}_others.csv", OTHERS, base.others)
    write(f"results/record_{name}_static.csv", STATIC, base.static)
