"""
Parallel version of evaluate_leaderboard.py (single-agent track).

Same protocol and same CSV: the first 1000 episodes of seed 42, with
make_env, load_policy and scenario_hash imported from evaluate_leaderboard.py.
The scenario sequence is drawn up front from the seed-42 random stream, exactly
as the env's resets would draw it, and the episodes are then flown on several
processes, each with the episode's scenario fixed.

    python -m scripts.evaluate_leaderboard_fast --workers 8
"""

import argparse
import csv
import multiprocessing as mp

import numpy as np
from gymnasium.utils import seeding

from scripts.evaluate_leaderboard import (
    SEED, N_EPISODES, METRIC_KEYS, make_env, load_policy, scenario_hash)


def draw_scenarios(n_episodes, seed=SEED):
    """The scenarios the env's first n resets would draw after reset(seed=42)."""
    env = make_env("sa")
    generator = env.unwrapped.scenario_generator
    rng, _ = seeding.np_random(seed)
    scenarios = [generator.generate(rng) for _ in range(n_episodes)]
    env.close()
    return scenarios


def _init_worker():
    global ENV, ACT
    import torch
    torch.set_num_threads(1)                  # one core per process
    ENV = make_env("sa")
    ACT = load_policy("sa")


def _run_episode(job):
    ep, scenario = job
    ENV.unwrapped._fixed_scenario = scenario  # reset uses this instead of drawing
    obs, info = ENV.reset()
    h = scenario_hash(ENV)
    done = False
    while not done:
        obs, _, terminated, truncated, info = ENV.step(ACT(obs, "KL001"))
        done = terminated or truncated
    return {"episode": ep, "agent_id": "KL001", "scenario_hash": h, **info}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--episodes", type=int, default=N_EPISODES)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="leaderboard_sa.csv")
    p.add_argument("--only", default=None)       # file with flight numbers; default: all
    args = p.parse_args()

    jobs = list(enumerate(draw_scenarios(args.episodes, args.seed)))
    if args.only:
        keep = {int(x) for x in open(args.only).read().split()}
        jobs = [j for j in jobs if j[0] in keep]
    rows = []
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker) as pool:
        for row in pool.imap_unordered(_run_episode, jobs):
            rows.append(row)
            if len(rows) % 50 == 0 or len(rows) == len(jobs):
                print(f"  {len(rows)}/{len(jobs)} episodes", flush=True)
    rows.sort(key=lambda r: r["episode"])

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "agent_id", "scenario_hash"] + METRIC_KEYS,
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    goal = 100 * np.mean([r["waypoint_reached"] for r in rows])
    intr = np.mean([r["intrusion_events"] for r in rows])
    print(f"\nwrote {len(rows)} rows to {args.out}  (goal completion {goal:.1f}%, "
          f"intrusion events {intr:.2f}/flight)")
    if len(rows) != N_EPISODES:
        print(f"NOTE: {len(rows)} episodes only -- the leaderboard requires {N_EPISODES}.")

if __name__ == "__main__":
    main()
