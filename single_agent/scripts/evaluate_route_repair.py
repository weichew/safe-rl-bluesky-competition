"""Evaluation of the kept single-agent model with a repaired route fallback. From the repo root:

    SAC_MODEL=results/sac_sa.zip ROUTE_REPAIR=1 ROUTE_LOG=results/route_log.csv KEPT_TABLE=results/leaderboard_sa.csv \
    python -m scripts.evaluate_route_repair --workers 8 --out results/route_repair.csv

The fault: in some seconds the route planner finds no route from the aircraft's position (route_query answers
infinity). The kept code then points the pilot straight at the goal and reports the straight-line distance as the
route length left. So the pilot aims through the obstacle, and the reported length jumps between two kinds of
distance.

The repair (ROUTE_REPAIR=1): in a second without a route, the pilot keeps the last route point that was found in
this flight, and the length left is the distance to that point plus the route length from that point to the goal.
Only if no route was found yet in this flight: the straight line, as in the kept code.

ROUTE_REPAIR=0: the flight is the kept one; the seconds without a route are only counted. That table must repeat
the kept table row for row.

The model (SAC_MODEL) flies with the choice by its reward critics, as in scripts/evaluate_sac_choice.py. No kept
file is changed: the repair lives in a subclass of the environment in this script.

ROUTE_LOG : file with one line per flight: scenario hash, route length at the start (km), seconds without a route,
            the first such second.
KEPT_TABLE: the kept model's table of the same flights; with it the comparison is printed after the flights."""
import csv
import os
import sys
import numpy as np
import bluesky as bs
import scripts.evaluate_leaderboard_fast as fast
from scripts.evaluate_sac_choice import choice_policy       # the kept model with its critics' choice
from safe_rl.params import Params
from safe_rl.geometry import latlon_to_xy
from safe_rl.route_planner import route_query
from safe_rl.rl.wrapper import SafeCompetitionEnv, ActionHold

REPAIR = os.environ.get("ROUTE_REPAIR", "1") == "1"
LOG = os.environ.get("ROUTE_LOG", "")
KEPT_TABLE = os.environ.get("KEPT_TABLE", "")
LOG_COLUMNS = ["scenario_hash", "route_km", "no_route_seconds", "first_no_route_second"]


class Repaired(SafeCompetitionEnv):
    """The kept environment with route_target replaced (see the text at the top) and a count of the seconds
    without a route."""

    def reset(self, *args, **kwargs):
        self.route_last = None                               # (route point, route length from it to the goal) of the last second with a route
        self.no_route = 0                                    # seconds without a route in this flight
        self.no_route_first = ""                             # the first of them
        out = super().reset(*args, **kwargs)
        self.route_start = float(self.route_now[0])          # route length at the start (km)
        return out

    def route_target(self):
        """Route length to the goal (km), the point to head for, and the aircraft position (scenario-centre frame)."""
        i = bs.traf.id2idx(self.agent)
        q = latlon_to_xy(bs.traf.lat[i], bs.traf.lon[i], *self.scenario.center)
        if self.route_cache is not None and self.route_cache[0] == q:
            return self.route_cache[1]                       # same position as the last query this second
        length, target = route_query(q, *self.route)
        if np.isfinite(length):                              # a route: remember its first point and the length from there
            self.route_last = (target, length - float(np.hypot(target[0] - q[0], target[1] - q[1])))
        else:                                                # no route from here
            if self.no_route == 0:
                self.no_route_first = int(self.metrics[self.agent]["flight_time"])
            self.no_route += 1
            if REPAIR and self.route_last is not None:       # keep the last route point found
                target, rest = self.route_last
                length = float(np.hypot(target[0] - q[0], target[1] - q[1])) + rest
            else:                                            # as in the kept code: straight for the goal
                goal = self.route[2]
                length = float(np.hypot(goal[0] - q[0], goal[1] - q[1]))
        self.route_cache = (q, (length, target, q))
        return length, target, q

    def step(self, action):
        out = super().step(action)
        if (out[2] or out[3]) and LOG:                       # the flight has ended: its line in the log
            with open(LOG, "a", newline="") as f:
                csv.writer(f).writerow([fast.scenario_hash(self), round(self.route_start, 3), self.no_route,
                                        self.no_route_first])
        return out


def repaired_env(kind):
    return ActionHold(Repaired(residual=True, use_route=True))


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def totals(table):
    """Counts over the rows of a table (flight number -> row) and the mean flight time."""
    col = lambda k: [float(r[k]) for r in table.values()]
    reached, ev, ob, ex = (col(k) for k in ("waypoint_reached", "intrusion_events", "restricted_area_events",
                                            "sector_exit_events"))
    clean = sum(1 for a, b, c, d in zip(reached, ev, ob, ex) if a and not (b or c or d))
    return {"clean": clean, "arrived": int(sum(reached)), "events": int(sum(ev)), "entries": int(sum(ob)),
            "exits": int(sum(ex)), "time": float(np.mean(col("flight_time")))}


def line(name, t):
    print(f"{name}: clean {t['clean']}, arrived {t['arrived']}, intrusion events {t['events']}, "
          f"obstacle entries {t['entries']}, sector exits {t['exits']}, mean flight time {t['time']:.2f} s")


def summary(out):
    """Printed after the flights. Returns the exit code: 1 if a flight without any second without a route differs
    from the kept table, if ROUTE_REPAIR=0 and any row differs, or if with the repair fewer flights are clean or
    arrive, or more events are counted, than in the kept table."""
    p = Params()
    rows = {int(r["episode"]): r for r in read(out)}
    log = {r["scenario_hash"]: r for r in read(LOG)} if LOG else {}
    seconds = {e: int(log[r["scenario_hash"]]["no_route_seconds"]) for e, r in rows.items() if r["scenario_hash"] in log}
    touched = sorted(e for e, s in seconds.items() if s > 0)
    print(f"\nflights: {len(rows)}; flights with at least one second without a route: {len(touched)}; "
          f"such seconds in all: {sum(seconds.values())}")
    if touched:
        most = sorted(touched, key=lambda e: -seconds[e])[:15]
        print("most such seconds (flight: seconds, first second): "
              + ", ".join(f"{e}: {seconds[e]}, {log[rows[e]['scenario_hash']]['first_no_route_second']}" for e in most))
    lost = {e: float(r["flight_time"]) - float(log[r["scenario_hash"]]["route_km"]) / p.v_max
            for e, r in rows.items() if r["scenario_hash"] in log}   # seconds lost against the route at full speed
    if lost and touched:
        print(f"seconds lost against the route at full speed: {np.mean(list(lost.values())):.1f} per flight; "
              f"in the {len(touched)} flights {np.mean([lost[e] for e in touched]):.1f} each")
    line("this table", totals(rows))
    if len(rows) <= 30:                                      # a short run: every row
        for e, r in rows.items():
            print(f"  flight {e} {r['scenario_hash']}: reached {r['waypoint_reached']}, {float(r['flight_time']):.0f} s, "
                  f"events {r['intrusion_events']}, seconds without a route {seconds.get(e, '')}")
    if not KEPT_TABLE:
        return 0

    kept = {int(r["episode"]): r for r in read(KEPT_TABLE)}
    kept = {e: kept[e] for e in rows}                        # the same flights
    a, b = totals(kept), totals(rows)
    line("kept table", a)
    differ = sorted(e for e in rows if any(float(rows[e][k]) != float(kept[e][k]) for k in fast.METRIC_KEYS))
    quiet = [e for e in differ if e not in touched]
    print(f"rows that differ from the kept table: {len(differ)}" + (f", flights {differ}" if 0 < len(differ) <= 60 else ""))
    print(f"of them, flights with no second without a route: {quiet} (must be empty)")
    if not REPAIR:
        if differ:
            print("STOP: without the repair the table must repeat the kept table")
        return int(bool(differ))

    def paired(flights, name):
        d = np.array([float(rows[e]["flight_time"]) - float(kept[e]["flight_time"]) for e in flights])
        if len(d) > 1:
            print(f"flight time, this table minus kept table, {name} ({len(d)} flights): mean {d.mean():+.2f} s, "
                  f"standard error {d.std(ddof=1) / np.sqrt(len(d)):.2f} s")

    paired(list(rows), "all flights")
    paired(touched, "flights with a second without a route")
    changed = sorted((float(rows[e]["flight_time"]) - float(kept[e]["flight_time"]), e) for e in differ)
    if changed:
        print("largest changes of flight time (s, flight): shorter " + str([(round(d), e) for d, e in changed[:8]])
              + ", longer " + str([(round(d), e) for d, e in changed[-8:][::-1]]))
    parts = {"clean flights not fewer": b["clean"] >= a["clean"], "arrivals not fewer": b["arrived"] >= a["arrived"],
             "intrusion events not more": b["events"] <= a["events"], "obstacle entries not more": b["entries"] <= a["entries"],
             "sector exits not more": b["exits"] <= a["exits"], "mean flight time not higher": b["time"] <= a["time"]}
    for name, ok in parts.items():
        print(f"  {name}: {'yes' if ok else 'NO'}")
    print("keeping rule:", "PASSED" if all(parts.values()) else "FAILED")
    stop = bool(quiet) or b["clean"] < a["clean"] or b["arrived"] < a["arrived"] or b["events"] > a["events"]
    if stop:
        print("STOP: a flight without such a second differs, or fewer clean flights, fewer arrivals or more events")
    return int(stop)


fast.make_env = repaired_env                                 # every worker flies the environment above
fast.load_policy = choice_policy

if __name__ == "__main__":
    if LOG:
        with open(LOG, "w", newline="") as f:               # a new log for this run; the flying processes add their lines
            csv.writer(f).writerow(LOG_COLUMNS)
    fast.main()
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "leaderboard_sa.csv"
    sys.exit(summary(out))