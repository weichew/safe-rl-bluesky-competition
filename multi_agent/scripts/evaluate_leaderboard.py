"""
Community leaderboard evaluation script (unofficial).

Runs the competition protocol -- the first 1000 episodes of seed 42 -- with
YOUR environment and policy, and writes a CSV you can upload to the
community leaderboard Space.

Setup: copy this file into the `scripts/` folder of the bluesky-gym
competition branch, edit the two functions in the EDIT block, then run from
the repo root:

    python -m scripts.evaluate_leaderboard --env sa     # -> leaderboard_sa.csv
    python -m scripts.evaluate_leaderboard --env ma     # -> leaderboard_ma.csv

Expected run time on a laptop CPU: ~25-55 min (sa), ~40 min-2.5 h (ma).
Use --episodes 10 for a quick check (such a file is rejected by the Space).

Do not change anything outside the EDIT block: the CSV contains a fingerprint
of every scenario, and the Space checks it against the official sequence.
"""

import argparse
import csv
import dataclasses
import hashlib
import json
import os

import numpy as np

SEED = 42
N_EPISODES = 1000
N_AGENTS_MA = 10
METRIC_KEYS = [
    "waypoint_reached", "flight_time",
    "intrusion_events", "intrusion_time",
    "restricted_area_events", "time_in_restricted_area",
    "sector_exit_events", "time_outside_sector",
    "total_reward",
]


def make_env(kind):
    if kind == "sa":
        from safe_rl.rl.wrapper import SafeCompetitionEnv, ActionHold
        return ActionHold(SafeCompetitionEnv(residual=True, use_route=True))
    from bluesky_zoo.competition_v0 import CompetitionZooEnv
    return CompetitionZooEnv(n_agents=N_AGENTS_MA)


def load_policy(kind):
    from stable_baselines3 import PPO
    model = PPO.load("results/ppo_competition.zip", device="cpu")
    return lambda obs, agent_id: model.predict(obs, deterministic=True)[0]


def _round(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    return x


def scenario_hash(env):
    """Fingerprint of the scenario of the current episode (rounded so that it
    is stable across operating systems)."""
    scenario = env.unwrapped.scenario if hasattr(env, "unwrapped") else env.scenario
    payload = json.dumps(_round(dataclasses.asdict(scenario)), sort_keys=True, default=float)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def run_single_agent(n_episodes, act):
    env = make_env("sa")
    rows = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=SEED if ep == 0 else None)
        h = scenario_hash(env)
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(act(obs, "KL001"))
            done = terminated or truncated
        rows.append({"episode": ep, "agent_id": "KL001", "scenario_hash": h, **info})
        _progress(ep, n_episodes)
    env.close()
    return rows


def run_multi_agent(n_episodes, act):
    env = make_env("ma")
    rows = []
    for ep in range(n_episodes):
        observations, infos = env.reset(seed=SEED if ep == 0 else None)
        h = scenario_hash(env)
        while env.agents:
            actions = {a: act(observations[a], a) for a in env.agents}
            observations, _, terms, truncs, infos = env.step(actions)
            for a in infos:
                if terms[a] or truncs[a]:
                    rows.append({"episode": ep, "agent_id": a, "scenario_hash": h, **infos[a]})
        _progress(ep, n_episodes)
    env.close()
    return rows


def _progress(ep, n):
    if (ep + 1) % 50 == 0 or ep + 1 == n:
        print(f"  {ep + 1}/{n} episodes", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", choices=["sa", "ma"], default="sa")
    p.add_argument("--episodes", type=int, default=N_EPISODES)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    act = load_policy(args.env)
    run = run_single_agent if args.env == "sa" else run_multi_agent
    rows = run(args.episodes, act)

    out = args.out or f"leaderboard_{args.env}.csv"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "agent_id", "scenario_hash"] + METRIC_KEYS,
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    goal = 100 * np.mean([r["waypoint_reached"] for r in rows])
    intr = np.mean([r["intrusion_events"] for r in rows])
    print(f"\nwrote {len(rows)} rows to {out}  (goal completion {goal:.1f}%, "
          f"intrusion events {intr:.2f}/flight)")
    if args.episodes != N_EPISODES:
        print(f"NOTE: {args.episodes} episodes only -- the leaderboard requires {N_EPISODES}.")


if __name__ == "__main__":
    main()
