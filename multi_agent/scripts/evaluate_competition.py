"""
Official evaluation harness for the competition.

Runs the canonical scoring protocol — the **first 1000 episodes of seed 42** —
and prints the standard metrics table (plus a per-episode CSV you can share so
judges can reproduce the numbers). Seed 42 is set on the first reset only;
subsequent resets continue the same RNG stream, giving a deterministic,
reproducible sequence of scenarios.

Run it as a module from the repo root:

    python -m scripts.evaluate_competition --env sa                 # required track
    python -m scripts.evaluate_competition --env ma                 # stretch track
    python -m scripts.evaluate_competition --env sa --episodes 20   # quick check
    python -m scripts.evaluate_competition --env sa --model my_ppo   # your policy

The two functions in the EDIT block below are the only things a competitor
changes: point `make_env` at your env subclass / wrapper stack, and load your
trained policy in `load_policy`. Everything else — the fixed scoring params,
the scenario distribution, and the metrics — stays as-is.
"""

import argparse
import csv
import os

import numpy as np


SEED = 42            # official seed — do not change for a reported run
N_EPISODES = 1000    # official episode count
N_AGENTS_MA = 10     # fixed multi-agent competition config

# The nine scored metrics (produced by the fixed _update_metrics / _get_info).
METRIC_KEYS = [
    "waypoint_reached", "flight_time",
    "intrusion_events", "intrusion_time",
    "restricted_area_events", "time_in_restricted_area",
    "sector_exit_events", "time_outside_sector",
    "total_reward",
]


# ==================== EDIT THESE TWO FOR YOUR SUBMISSION ======================
# Multi-agent submission. Everything outside this block is the organisers' file, unchanged.
MODEL = "submission/sac_ma.zip"                  # the shared policy and its critics
SECOND = "submission/sac_ma_second.zip"          # the second policy, which decides for an aircraft that is held up
_OURS = {}                                       # what the two functions share: the environment and the critics' order


class Submission:
    """Our environment as the loop below flies it. It adds nothing to the method; it only puts two steps of our
    own evaluation loop (scripts/evaluate_leaderboard_multi_agent.py) where this script can reach them:
    - at every reset the critics of MODEL choose the order of precedence of the ten aircraft (once, at second 0);
    - every observation is handed out together with its callsign, because the choice between the two policies is
      made per aircraft and act(obs) is not told which aircraft it decides for.
    An observation is None in a second that is not a decision second of that aircraft."""

    def __init__(self, env):
        self.env, self.switch = env, None

    def __getattr__(self, name):                 # agents, close, ...: the environment's own
        return getattr(self.env, name)

    def reset(self, seed=None, options=None):
        from safe_rl.rl.second_policy import Switch
        _, infos = self.env.reset(seed=seed, options=options)
        observations, _ = _OURS["order"](self.env)       # the critics' order, and the first observations under it
        self.switch = Switch()                           # which of the two policies decides, per aircraft, in this episode
        return {a: (a, o) for a, o in observations.items()}, infos

    def step(self, actions):
        observations, rewards, terminations, truncations, infos = self.env.step(actions)
        return {a: (a, o) for a, o in observations.items()}, rewards, terminations, truncations, infos


def make_env(kind, n_agents=N_AGENTS_MA):
    """SafeCompetitionZooEnv with every constructor value at its default, except action_frequency = 1 (set in the
    class: one step is one second, and each aircraft decides every 30 seconds)."""
    if kind == "sa":
        raise SystemExit("This folder holds the multi-agent submission. The single-agent one is in the folder single_agent.")
    assert n_agents == N_AGENTS_MA, "the submitted models are trained for ten aircraft"
    from scripts.evaluate_leaderboard_multi_agent import make_env as our_env
    _OURS["env"] = Submission(our_env(observe=True))
    return _OURS["env"]


def load_policy(kind, model_path=None):
    """act((callsign, obs)) -> the two numbers, or None outside a decision second (the environment then holds the
    aircraft's last numbers). MODEL decides, and SECOND decides instead for an aircraft that is held up
    (safe_rl/rl/second_policy.py says when). --model replaces MODEL."""
    if kind == "sa":
        raise SystemExit("This folder holds the multi-agent submission. The single-agent one is in the folder single_agent.")
    from safe_rl.rl.second_policy import to_env
    from scripts.evaluate_leaderboard_multi_agent import load_policy as our_policy, load_order
    first, second = our_policy(model_path or MODEL), our_policy(SECOND)
    _OURS["order"] = load_order(model_path or MODEL)

    def act(named):
        a, obs = named
        if obs is None:
            return None
        flown = _OURS["env"]
        u = first(obs, a)
        if flown.switch.second(flown.env.craft[a], u):
            u = to_env(second(obs, a))
        return u

    return act
# =============================================================================


def run_single_agent(n_episodes, act):
    """One record (final info dict) per episode."""
    env = make_env("sa")
    records = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=SEED if ep == 0 else None)
        terminated = truncated = False
        while not (terminated or truncated):
            obs, _, terminated, truncated, info = env.step(act(obs))
        records.append(dict(info))
    env.close()
    return records


def run_multi_agent(n_episodes, act, n_agents):
    """One record per agent-episode (each agent's final info as it leaves)."""
    env = make_env("ma", n_agents=n_agents)
    records = []
    for ep in range(n_episodes):
        observations, infos = env.reset(seed=SEED if ep == 0 else None)
        while env.agents:
            actions = {a: act(observations[a]) for a in env.agents}
            observations, _, terminations, truncations, infos = env.step(actions)
            for a in infos:
                if terminations[a] or truncations[a]:
                    records.append(dict(infos[a]))
    env.close()
    return records


# Rows shown in the summary table: (label, metric key, transform).
SUMMARY_ROWS = [
    ("Goal completion rate [%]", "waypoint_reached", lambda x: 100.0 * x),
    ("Flight time [s]",          "flight_time",             None),
    ("Intrusion events",         "intrusion_events",        None),
    ("Intrusion time [s]",       "intrusion_time",          None),
    ("Restricted-area events",   "restricted_area_events",  None),
    ("Restricted-area time [s]", "time_in_restricted_area", None),
    ("Sector-exit events",       "sector_exit_events",      None),
    ("Time outside sector [s]",  "time_outside_sector",     None),
]


def summarize(records, label):
    """Print a Markdown metrics table. total_reward is reported separately
    because it comes from the competitor-defined reward, so it is not
    comparable across teams."""
    n = len(records)
    cols = {k: np.array([r[k] for r in records], dtype=float) for k in METRIC_KEYS}

    print(f"\n### {label} — mean over {n} {'episodes' if label.startswith('Single') else 'agent-episodes'} (seed {SEED})\n")
    print("| Metric | Mean | Std |")
    print("| --- | ---: | ---: |")
    for name, key, tf in SUMMARY_ROWS:
        vals = tf(cols[key]) if tf else cols[key]
        print(f"| {name} | {vals.mean():.3f} | {vals.std():.3f} |")
    print(f"\n_total_reward (own reward, not comparable across teams): "
          f"{cols['total_reward'].mean():.3f} ± {cols['total_reward'].std():.3f}_")


def write_csv(records, out_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["episode_index"] + METRIC_KEYS)
        writer.writeheader()
        for i, r in enumerate(records):
            writer.writerow({"episode_index": i, **{k: r[k] for k in METRIC_KEYS}})
    print(f"\nwrote per-episode metrics to {out_path}")


def evaluate(kind, n_episodes, n_agents, model_path, out_path):
    act = load_policy(kind, model_path)
    if kind == "sa":
        records = run_single_agent(n_episodes, act)
        label = "Single-agent"
    else:
        records = run_multi_agent(n_episodes, act, n_agents)
        label = "Multi-agent"
    summarize(records, label)
    write_csv(records, out_path or f"competition_eval_{kind}.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", choices=["sa", "ma", "both"], default="sa",
                        help="single-agent (required), multi-agent (stretch), or both")
    parser.add_argument("--episodes", type=int, default=N_EPISODES,
                        help=f"number of episodes (official: {N_EPISODES})")
    parser.add_argument("--n-agents", type=int, default=N_AGENTS_MA,
                        help=f"agents for the multi-agent env (fixed: {N_AGENTS_MA})")
    parser.add_argument("--model", default=None, help="trained model path (see load_policy)")
    parser.add_argument("--out", default=None, help="per-episode CSV output path")
    args = parser.parse_args()

    if args.episodes != N_EPISODES:
        print(f"NOTE: running {args.episodes} episodes — the official protocol is "
              f"{N_EPISODES} episodes of seed {SEED}.")

    kinds = ["sa", "ma"] if args.env == "both" else [args.env]
    for kind in kinds:
        evaluate(kind, args.episodes, args.n_agents, args.model,
                 args.out if args.env != "both" else None)


if __name__ == "__main__":
    main()
