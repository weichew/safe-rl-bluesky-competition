"""Plots for a seed-42 evaluation: counts from leaderboard CSVs, and maps of chosen clean and failed flights.

Summary (reads the CSVs only, takes seconds):
    python -m scripts.plot_evaluation summary results/bismarck/leaderboard_zero_routes.csv results/leaderboard_sac_routes.csv --labels "no policy" SAC
    -> results/eval_summary.png

Tracks (flies the chosen flights again with the present code, so use the commit the CSV was made with):
    python -m scripts.plot_evaluation tracks results/bismarck/leaderboard_zero_routes.csv --clean 2 --failed 4
    python -m scripts.plot_evaluation tracks results/leaderboard_sac_routes.csv --model results/sac_zero.zip --flights 0 174 565
    -> results/eval_tracks.png
"""
import argparse
import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

KINDS = ["los", "entry", "exit", "timeout"]                       # the four ways a flight is not clean
NAMES = {"clean": "clean", "los": "loss of separation", "entry": "no-fly area entry",
         "exit": "sector exit", "timeout": "goal not reached"}
KIND_COLOR = {"clean": "#2a9d8f", "los": "#d1495b", "entry": "#e9a03b", "exit": "#7b5ea7", "timeout": "#5b7db1"}
FILE_COLOR = ["#264653", "#e76f51", "#2a9d8f", "#8a94a6"]
MODE_COLOR = {"escape": "#e9a03b", "best": "#7b5ea7"}             # escape plan flown / no safe plan found


# ---------------------------------------------------------------- reading a leaderboard CSV
def read(path):
    rows = list(csv.DictReader(open(path)))
    num = lambda v: float(v == "True") if v in ("True", "False") else float(v)
    col = lambda k: np.array([num(r[k]) for r in rows])
    d = {"episode": np.array([int(r["episode"]) for r in rows]), "time": col("flight_time"),
         "los": col("intrusion_events") > 0, "entry": col("restricted_area_events") > 0,
         "exit": col("sector_exit_events") > 0, "timeout": col("waypoint_reached") == 0}
    d["clean"] = ~(d["los"] | d["entry"] | d["exit"] | d["timeout"])
    return d


# ---------------------------------------------------------------- summary figure
def summary(paths, labels, out):
    data = [read(p) for p in paths]
    n = len(data)
    fig, axes = plt.subplots(1, 3 if n > 1 else 2, figsize=(18 if n > 1 else 12, 4.8))

    # 1. how many flights fail in each way (one flight can fail in several ways)
    ax = axes[0]
    w = 0.8 / n
    for j, (d, lab) in enumerate(zip(data, labels)):
        y = np.arange(len(KINDS)) + (j - (n - 1) / 2) * w
        bars = ax.barh(y, [d[k].sum() for k in KINDS], height=w, color=FILE_COLOR[j % 4],
                       label=f"{lab}: {d['clean'].sum()} of {len(d['clean'])} clean")
        ax.bar_label(bars, padding=2, fontsize=8)
    ax.set_yticks(range(len(KINDS)), [NAMES[k] for k in KINDS])
    ax.invert_yaxis()
    ax.set_xlabel("flights")
    ax.set_title("Flights that are not clean, by cause")
    ax.legend(fontsize=8, loc="lower right")

    # 2. flight time of the clean flights
    ax = axes[1]
    times = np.concatenate([d["time"][d["clean"]] for d in data])
    bins = np.linspace(times.min(), np.percentile(times, 99.5), 40)
    for j, (d, lab) in enumerate(zip(data, labels)):
        t = d["time"][d["clean"]]
        ax.hist(t, bins=bins, histtype="step", lw=1.8, color=FILE_COLOR[j % 4], label=f"{lab}: median {np.median(t):.0f} s")
        ax.axvline(np.median(t), color=FILE_COLOR[j % 4], ls="--", lw=1)
    ax.set_xlabel("flight time (s)")
    ax.set_ylabel("clean flights")
    ax.set_title("Flight time of the clean flights")
    ax.legend(fontsize=8)

    # 3. flight by flight against the first file: clean only here, clean only there
    if n > 1:
        ax = axes[2]
        base = dict(zip(data[0]["episode"], data[0]["clean"]))
        for j, (d, lab) in enumerate(zip(data[1:], labels[1:]), start=1):
            other = dict(zip(d["episode"], d["clean"]))
            common = sorted(set(base) & set(other))
            gained = [e for e in common if other[e] and not base[e]]
            lost = [e for e in common if base[e] and not other[e]]
            bars = ax.bar([2 * j - 0.2, 2 * j + 0.2], [len(gained), len(lost)], width=0.4,
                          color=[KIND_COLOR["clean"], KIND_COLOR["los"]])
            ax.bar_label(bars, padding=2, fontsize=9)
            print(f"{lab} against {labels[0]} ({len(common)} common flights): "
                  f"gained {len(gained)} {gained} | lost {len(lost)} {lost}")
        ax.set_xticks([2 * j for j in range(1, n)], labels[1:])
        ax.legend(handles=[Patch(color=KIND_COLOR["clean"], label=f"clean here, not in {labels[0]}"),
                           Patch(color=KIND_COLOR["los"], label=f"clean in {labels[0]}, not here")], fontsize=8)
        ax.set_ylabel("flights")
        ax.set_title(f"Flight by flight, against {labels[0]}")

    for d, lab in zip(data, labels):
        print(f"{lab}: {d['clean'].sum()} of {len(d['clean'])} clean | "
              + " | ".join(f"{NAMES[k]} {d[k].sum()}" for k in KINDS))
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print("saved", out)


# ---------------------------------------------------------------- choosing flights to draw
def pick(d, n_clean, n_failed, seed=0):
    """n_clean random clean flights, and n_failed failed ones taken in turn from each cause, so every cause shows."""
    rng = np.random.default_rng(seed)
    pools = [list(rng.permutation(d["episode"][d[k]])) for k in ("timeout", "entry", "exit", "los")]
    failed = []
    while len(failed) < n_failed and any(pools):
        for pool in pools:
            while pool and pool[0] in failed:
                pool.pop(0)
            if pool and len(failed) < n_failed:
                failed.append(int(pool.pop(0)))
    clean = d["episode"][d["clean"]]
    clean = [int(e) for e in rng.choice(clean, size=min(n_clean, len(clean)), replace=False)]
    return sorted(clean) + sorted(failed)


def causes(info):
    k = []
    if not info["waypoint_reached"]:
        k.append("timeout")
    if info["intrusion_events"] > 0:
        k.append("los")
    if info["restricted_area_events"] > 0:
        k.append("entry")
    if info["sector_exit_events"] > 0:
        k.append("exit")
    return k or ["clean"]


# ---------------------------------------------------------------- flying the chosen flights again
def fly(flights, model_path):
    import bluesky as bs
    from scripts.evaluate_leaderboard_fast import draw_scenarios
    from safe_rl.rl.wrapper import SafeCompetitionEnv, ActionHold
    from safe_rl.geometry import latlon_to_xy
    from safe_rl.route_planner import route_query

    class Recorded(SafeCompetitionEnv):
        """Records every second: own position, the other aircraft, the safety layer's mode, closest distance."""
        def _get_action(self, ac_id, action):
            super()._get_action(ac_id, action)
            c = self.scenario.center
            i = bs.traf.id2idx(ac_id)
            others = {}
            for a in self.intruder_ids:
                j = bs.traf.id2idx(a)
                if j >= 0:
                    others[a] = latlon_to_xy(bs.traf.lat[j], bs.traf.lon[j], *c)
            self.rec.append({"t": self.metrics[ac_id]["flight_time"], "mode": self.last_filter["mode"],
                             "xy": latlon_to_xy(bs.traf.lat[i], bs.traf.lon[i], *c),
                             "sep": self._closest_intruder(), "others": others})

    scen = draw_scenarios(max(flights) + 1)                  # before the env is created
    env = ActionHold(Recorded(residual=True, use_route=True))
    base = env.unwrapped
    if model_path:
        from stable_baselines3 import SAC
        model = SAC.load(model_path, device="cpu")
        act = lambda obs: model.predict(obs, deterministic=True)[0]
    else:
        act = lambda obs: np.zeros(2, dtype=np.float32)      # no policy: pilot, route and safety layer only

    flown = []
    for ep in flights:
        s = scen[ep]
        base._fixed_scenario = s
        base.rec = []
        obs, _ = env.reset()
        c = s.center
        xy = lambda la, lo: np.array(latlon_to_xy(la, lo, *c))   # km east, north of the scenario centre
        i = bs.traf.id2idx(base.agent)
        start = xy(bs.traf.lat[i], bs.traf.lon[i])

        # the planned route from the start: first route point, then the corner after each corner
        goal = np.array(base.route[2])
        corners = np.array(base.route[3])
        _, target = route_query(tuple(start), *base.route)
        path = [start, np.array(target)]
        for _ in range(50):
            if np.allclose(path[-1], goal):
                break
            k = int(np.argmin(np.hypot(*(corners - path[-1]).T)))
            path.append(corners[base.route_nxt[k]] if base.route_nxt[k] >= 0 else goal)

        done = False
        while not done:
            obs, _, term, trunc, info = env.step(act(obs))
            done = term or trunc
        flown.append({"ep": ep, "info": dict(info), "rec": base.rec, "start": start, "goal": goal,
                      "route": np.array(path), "d_sep": base.d_sep,
                      "obstacles": [np.array([xy(la, lo) for la, lo in o.vertices]) for o in s.obstacles],
                      "sector": np.array([xy(la, lo) for la, lo in list(s.sector) + [s.sector[0]]])})
        print(f"flight {ep}: {', '.join(NAMES[k] for k in causes(info))}, {info['flight_time']:.0f} s", flush=True)
    return flown


# ---------------------------------------------------------------- drawing one flight
def draw_map(ax, f):
    rec = f["rec"]
    own = np.array([r["xy"] for r in rec])
    t = np.array([r["t"] for r in rec])
    sep = np.array([r["sep"] if np.isfinite(r["sep"]) else np.nan for r in rec])
    mode = np.array([r["mode"] for r in rec])

    ax.plot(*f["sector"].T, color="#8a94a6", lw=1)
    for o in f["obstacles"]:
        ax.fill(*o.T, color="#c9d6ea", ec="#5b7db1", lw=1)
    ax.plot(*f["route"].T, "--", color="#8a94a6", lw=1.5)

    tracks = {}                                               # the other aircraft, one track each
    for r in rec:
        for a, q in r["others"].items():
            tracks.setdefault(a, []).append(q)
    for q in tracks.values():
        q = np.array(q)
        ax.plot(*q.T, color="#adb5bd", lw=0.8)
        ax.plot(*q[-1], ">", color="#adb5bd", ms=4)

    ax.plot(*own.T, color="#264653", lw=1.6)
    for m, col in MODE_COLOR.items():
        sel = mode == m
        ax.plot(own[sel, 0], own[sel, 1], ".", color=col, ms=3)
    los = sep < f["d_sep"]
    ax.plot(own[los, 0], own[los, 1], ".", color=KIND_COLOR["los"], ms=5)

    if np.isfinite(sep).any():                                # the closest moment of the flight
        k = int(np.nanargmin(sep))
        p = own[k]
        ax.add_patch(plt.Circle(p, f["d_sep"], fill=False, ls=":", color=KIND_COLOR["los"], lw=1))
        near = min(rec[k]["others"].values(), key=lambda q: np.hypot(q[0] - p[0], q[1] - p[1]))
        ax.plot([p[0], near[0]], [p[1], near[1]], color=KIND_COLOR["los"], lw=1)
        ax.plot(*near, "^", color=KIND_COLOR["los"], ms=6)

    ax.plot(*f["start"], "o", color="#2a9d8f", ms=8)
    ax.plot(*f["goal"], "*", color="#d1495b", ms=14)
    kinds = causes(f["info"])
    ax.set_title(f"flight {f['ep']}: {', '.join(NAMES[k] for k in kinds)}, {t[-1]:.0f} s, "
                 f"closest {np.nanmin(sep):.1f} km", color=KIND_COLOR[kinds[0]], fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlabel("km east")
    ax.set_ylabel("km north")


def draw_distance(ax, f):
    rec = f["rec"]
    t = np.array([r["t"] for r in rec])
    sep = np.array([r["sep"] if np.isfinite(r["sep"]) else np.nan for r in rec])
    mode = np.array([r["mode"] for r in rec])
    for m, col in MODE_COLOR.items():
        ax.fill_between(t, 0, 1, where=mode == m, color=col, alpha=0.3, lw=0, transform=ax.get_xaxis_transform())
    ax.plot(t, sep, color="#264653", lw=1.2)
    ax.axhline(f["d_sep"], color=KIND_COLOR["los"], ls="--", lw=1)
    ax.set_ylim(0, 40)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("closest aircraft (km)")


def tracks(csv_path, flights, n_clean, n_failed, model_path, out):
    d = read(csv_path)
    if not flights:
        flights = pick(d, n_clean, n_failed)
    flown = fly(flights, model_path)

    csv_clean = dict(zip(d["episode"], d["clean"]))           # same result as in the CSV?
    for f in flown:
        now = causes(f["info"]) == ["clean"]
        if f["ep"] in csv_clean and now != csv_clean[f["ep"]]:
            print(f"NOTE: flight {f['ep']} is {'clean' if now else 'not clean'} now but not in the CSV "
                  f"(other commit or other model?)")

    cols = min(3, len(flown))
    rows = int(np.ceil(len(flown) / cols))
    fig = plt.figure(figsize=(6 * cols, 8 * rows))
    gs = fig.add_gridspec(2 * rows, cols, height_ratios=[3, 1] * rows)
    for n, f in enumerate(flown):
        r, c = divmod(n, cols)
        draw_map(fig.add_subplot(gs[2 * r, c]), f)
        draw_distance(fig.add_subplot(gs[2 * r + 1, c]), f)

    legend = [Line2D([], [], color="#264653", lw=1.6, label="own aircraft"),
              Line2D([], [], color="#8a94a6", ls="--", label="planned route"),
              Line2D([], [], color="#adb5bd", label="other aircraft (arrow: last position)"),
              Patch(color="#c9d6ea", ec="#5b7db1", label="no-fly area"),
              Line2D([], [], marker=".", ls="", color=MODE_COLOR["escape"], label="escape plan flown"),
              Line2D([], [], marker=".", ls="", color=MODE_COLOR["best"], label="no safe plan found"),
              Line2D([], [], marker=".", ls="", color=KIND_COLOR["los"], label="closer than 5 NM"),
              Line2D([], [], marker="^", ls="", color=KIND_COLOR["los"], label="closest aircraft at the closest moment"),
              Line2D([], [], marker="o", ls="", color="#2a9d8f", label="start"),
              Line2D([], [], marker="*", ls="", color="#d1495b", ms=10, label="goal")]
    fig.legend(handles=legend, loc="upper center", ncol=5, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (8 * rows)))
    plt.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="what", required=True)
    s = sub.add_parser("summary")
    s.add_argument("csv", nargs="+")
    s.add_argument("--labels", nargs="+", default=None)
    s.add_argument("--out", default="results/eval_summary.png")
    t = sub.add_parser("tracks")
    t.add_argument("csv")
    t.add_argument("--flights", nargs="+", type=int, default=None)   # these flights; otherwise chosen from the CSV
    t.add_argument("--clean", type=int, default=2)
    t.add_argument("--failed", type=int, default=4)
    t.add_argument("--model", default=None)                          # SAC model; none = no policy
    t.add_argument("--out", default="results/eval_tracks.png")
    a = p.parse_args()
    if a.what == "summary":
        summary(a.csv, a.labels or [pathlib.Path(x).stem for x in a.csv], a.out)
    else:
        tracks(a.csv, a.flights, a.clean, a.failed, a.model, a.out)
