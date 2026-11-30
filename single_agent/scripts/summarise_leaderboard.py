"""Counts from a leaderboard CSV:  python -m scripts.summarise_leaderboard results/some_file.csv"""
import csv
import sys
import numpy as np

rows = list(csv.DictReader(open(sys.argv[1])))
num = lambda v: float(v == "True") if v in ("True", "False") else float(v)
col = lambda k: np.array([num(r[k]) for r in rows])
ep = np.array([int(r["episode"]) for r in rows])
reached, los = col("waypoint_reached"), col("intrusion_events")
ent, ext = col("restricted_area_events"), col("sector_exit_events")
clean = (reached == 1) & (los == 0) & (ent == 0) & (ext == 0)

print(f"{len(rows)} episodes | clean {clean.sum()} ({100 * clean.mean():.1f}%) | not reached {(reached == 0).sum()}"
      f" | LoS episodes {(los > 0).sum()} | entry episodes {(ent > 0).sum()} | exit episodes {(ext > 0).sum()}")
if "flight_time" in rows[0]:
    print(f"median flight time of the reached episodes: {np.median(col('flight_time')[reached == 1]):.0f} s")
print("LoS in:", ep[los > 0].tolist())
print("not reached:", ep[reached == 0].tolist(), "| entries:", ep[ent > 0].tolist(), "| exits:", ep[ext > 0].tolist())