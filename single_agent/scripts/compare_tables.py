"""Comparison of two leaderboard tables, flight by flight:

    python -m scripts.compare_tables results/kept.csv results/new.csv [same]

Only the flights that are in both tables are compared. Printed: the totals of both tables, the rows that differ,
the flights that are clean in one table only, the flight-time difference (new minus kept) with its standard error,
the largest changes, and the keeping rule. The keeping rule: the new table has no fewer clean flights and
arrivals, no more intrusion events, obstacle entries and sector exits, and no higher mean flight time.

With the word same, the two tables must be the same flights row for row: the exit code is 1 if any row differs."""
import csv
import sys
import numpy as np

KEYS = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time", "restricted_area_events",
        "time_in_restricted_area", "sector_exit_events", "time_outside_sector", "total_reward"]


def read(path):
    with open(path, newline="") as f:
        return {int(r["episode"]): r for r in csv.DictReader(f)}


def clean(r):
    """True if the flight arrived without intrusion event, obstacle entry or sector exit."""
    return bool(float(r["waypoint_reached"])) and not (float(r["intrusion_events"]) or float(r["restricted_area_events"])
                                                       or float(r["sector_exit_events"]))


def totals(table):
    """Counts over the rows of a table (flight number -> row) and the mean flight time."""
    col = lambda k: [float(r[k]) for r in table.values()]
    return {"clean": sum(clean(r) for r in table.values()), "arrived": int(sum(col("waypoint_reached"))),
            "events": int(sum(col("intrusion_events"))), "entries": int(sum(col("restricted_area_events"))),
            "exits": int(sum(col("sector_exit_events"))), "time": float(np.mean(col("flight_time")))}


def line(name, t):
    print(f"{name}: clean {t['clean']}, arrived {t['arrived']}, intrusion events {t['events']}, "
          f"obstacle entries {t['entries']}, sector exits {t['exits']}, mean flight time {t['time']:.2f} s")


if __name__ == "__main__":
    kept, new = read(sys.argv[1]), read(sys.argv[2])
    flights = sorted(set(kept) & set(new))
    print(f"kept table {sys.argv[1]} ({len(kept)} flights), new table {sys.argv[2]} ({len(new)} flights), "
          f"in both: {len(flights)}")
    kept, new = {e: kept[e] for e in flights}, {e: new[e] for e in flights}
    a, b = totals(kept), totals(new)
    line("kept table", a)
    line("new table ", b)
    differ = [e for e in flights if any(float(new[e][k]) != float(kept[e][k]) for k in KEYS)]
    print(f"rows that differ: {len(differ)}" + (f", flights {differ}" if 0 < len(differ) <= 60 else ""))
    if "same" in sys.argv[3:]:
        print("STOP: the two tables must be the same row for row" if differ else "the two tables are the same row for row")
        sys.exit(int(bool(differ)))
    print("clean only in the new table:", [e for e in flights if clean(new[e]) and not clean(kept[e])])
    print("clean only in the kept table:", [e for e in flights if clean(kept[e]) and not clean(new[e])])
    print("not arrived, kept table:", [e for e in flights if not float(kept[e]["waypoint_reached"])],
          "| new table:", [e for e in flights if not float(new[e]["waypoint_reached"])])
    d = np.array([float(new[e]["flight_time"]) - float(kept[e]["flight_time"]) for e in flights])
    if len(d) > 1:
        print(f"flight time, new minus kept ({len(d)} flights): mean {d.mean():+.2f} s, "
              f"standard error {d.std(ddof=1) / np.sqrt(len(d)):.2f} s; shorter by more than 100 s: "
              f"{int((d < -100).sum())} flights, longer by more than 100 s: {int((d > 100).sum())} flights")
    order = sorted(zip(d, flights))
    print("largest changes of flight time (s, flight): shorter " + str([(round(x), e) for x, e in order[:8]])
          + ", longer " + str([(round(x), e) for x, e in order[-8:][::-1]]))
    parts = {"clean flights not fewer": b["clean"] >= a["clean"], "arrivals not fewer": b["arrived"] >= a["arrived"],
             "intrusion events not more": b["events"] <= a["events"], "obstacle entries not more": b["entries"] <= a["entries"],
             "sector exits not more": b["exits"] <= a["exits"], "mean flight time not higher": b["time"] <= a["time"]}
    for name, ok in parts.items():
        print(f"  {name}: {'yes' if ok else 'NO'}")
    print("keeping rule:", "PASSED" if all(parts.values()) else "FAILED")