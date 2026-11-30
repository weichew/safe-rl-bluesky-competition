"""Per-second record of one aircraft of one seed-42 episode.
Run from the repo root:
    python -m scripts.record_flight_multi_agent 46 KL005                                      (zero numbers)
    python -m scripts.record_flight_multi_agent 46 KL005 results/multi/sac_multi_agent.zip    (the policy decides)
Writes results/multi/record_46_KL005_zero.csv or ..._policy.csv and prints one line every 100 seconds."""
import csv
import os
import sys
import numpy as np
import bluesky as bs
from scripts.evaluate_leaderboard_multi_agent import draw_scenarios, make_env, load_policy

KM = 111.32                                              # km per degree of latitude
MODES = ("accept", "keep", "escape", "best")

if __name__ == "__main__":
    ep, name = int(sys.argv[1]), sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else None
    scenario = draw_scenarios(ep + 1)[ep]                # before the env below is created
    env = make_env(observe=model is not None)            # the policy needs the observations
    act = load_policy(model)
    env._fixed_scenario = scenario
    observations, _ = env.reset()
    g_lat, g_lon = env._goal[name]
    scale = KM * np.cos(np.radians(g_lat))
    rows = []
    while name in env.agents:
        numbers = {a: act(observations.get(a), a) for a in env.agents}   # None: the env holds the last numbers
        observations, _, _, _, _ = env.step(numbers)
        i = bs.traf.id2idx(name)
        if i < 0:                                        # it reached its goal in this second
            break
        c = env.craft[name]
        lat, lon = float(bs.traf.lat[i]), float(bs.traf.lon[i])
        near, d_near = "", float("inf")                  # the closest other aircraft still flying
        for a in env.agents:
            j = bs.traf.id2idx(a)
            if a != name and j >= 0:
                d = float(np.hypot((bs.traf.lon[j] - lon) * scale, (bs.traf.lat[j] - lat) * KM))
                if d < d_near:
                    near, d_near = a, d
        rows.append({
            "second": int(env.sim_time), "lat": round(lat, 5), "lon": round(lon, 5),
            "heading": round(float(bs.traf.hdg[i]), 1), "speed": round(float(bs.traf.tas[i]), 1),
            "goal_straight_km": round(float(np.hypot((g_lon - lon) * scale, (g_lat - lat) * KM)), 2),
            "goal_route_km": round(float(c.route_now[0]), 2),
            "number_1": round(float(c.last_action[0]), 3), "number_2": round(float(c.last_action[1]), 3),
            "mode": c.last_filter["mode"], "margin": round(float(c.last_filter["B"]), 3),
            "path_margin": round(float(c.path_margin), 3),
            "plan_second": c.plan["t"], "plan_switch": c.plan["k"], "plan_side": c.plan["side"],
            "on_circle": int(c.plan["t"] > c.plan["k"]),
            "aircraft_left": len(env.agents), "closest": near, "closest_km": round(d_near, 1)})
        if int(env.sim_time) % 100 == 0:
            r = rows[-1]
            print(f"{r['second']:5d} s  goal by route {r['goal_route_km']:7.2f} km  speed {r['speed']:6.1f}  "
                  f"numbers {r['number_1']:6.2f} {r['number_2']:6.2f}  {r['mode']:6s}  path margin {r['path_margin']:7.2f}  "
                  f"closest {r['closest']} {r['closest_km']:.1f} km", flush=True)

    out = f"results/multi/record_{ep}_{name}_{'zero' if model is None else 'policy'}.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    speed = np.array([r["speed"] for r in rows])
    mode = np.array([r["mode"] for r in rows])
    n1 = np.array([r["number_1"] for r in rows])
    n2 = np.array([r["number_2"] for r in rows])
    print(f"wrote {len(rows)} seconds to {out}")
    print("seconds by answer: " + ", ".join(f"{m} {int((mode == m).sum())}" for m in MODES))
    print(f"speed: mean {speed.mean():.1f} m/s, below 150 m/s in {int((speed < 150).sum())} seconds, "
          f"below 100 m/s in {int((speed < 100).sum())} seconds")
    print(f"second number (speed): mean {n2.mean():.2f}, below -0.1 in {int((n2 < -0.1).sum())} seconds")
    print(f"first number (direction): mean size {np.abs(n1).mean():.2f}")