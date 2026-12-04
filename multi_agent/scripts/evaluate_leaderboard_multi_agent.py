"""Parallel version of evaluate_leaderboard.py for the multi-agent track.

Same protocol and same CSV as evaluate_leaderboard.py --env ma: the first 1000 episodes of seed 42, with
scenario_hash and the metric columns taken from that script. The scenario sequence is drawn up front from
the seed-42 random stream, exactly as the env's resets would draw it, and each episode is then flown on
one of several processes with its scenario fixed (as in evaluate_leaderboard_fast.py).
A second file (..._layer.csv) holds, per flight, the seconds by the safety layer's answer, the decisions and
the route: the margin the rule chooses and the margin flown.

By default the submitted method is flown: --model submission/sac_ma.zip, --second submission/sac_ma_second.zip and the
critics' order of precedence. --model none flies the zero action, --second none flies without the second policy and
--no-order keeps the order "longest route first". With --nolayer or --unshared the second policy and the critics'
order are off.

With --model none the zero action is flown. Otherwise the shared policy decides, each aircraft in its own decision
seconds. With --choice its two numbers are used only when every critic rates them above the zero numbers.
With --second FILE a second policy decides for held-up aircraft and the model of --model for all others
(safe_rl/rl/second_policy.py says which of the two decides in a decision second). The second file then counts, per
flight, the decisions of the second policy in the column  second.
The critics of --model choose the order of precedence at second 0 (load_order) unless --no-order is given; the model
must have been trained with the key other_order. The second file gives each aircraft's place in the order (place,
0 = first) and the number of other aircraft whose order relative to it the critics changed against the longest route
first (swapped, 0 with --no-order).

    python -m scripts.evaluate_leaderboard_multi_agent --workers 8
    python -m scripts.evaluate_leaderboard_multi_agent --workers 8 --episodes 100 --nolayer --out results/ma_nolayer.csv
    python -m scripts.evaluate_leaderboard_multi_agent --workers 8 --model results/multi/sac_ma.zip --second results/multi/sac_ma_second.zip --out results/multi/ma_second.csv
"""
import argparse
import csv
import multiprocessing as mp
import os

import numpy as np
from gymnasium.utils import seeding

from safe_rl.rl.second_policy import Switch, to_env
from scripts.evaluate_leaderboard import SEED, N_EPISODES, METRIC_KEYS, scenario_hash

MODES = ["accept", "keep", "escape", "best", "circle", "first_pass", "second_pass"]   # seconds by the layer's answer; on the circle; answered by the first pass; by the second
COUNTS = ["decisions", "nonzero", "second"]              # decision seconds of the aircraft; those with numbers other than zero; those decided by the second policy
ROUTE_COLUMNS = ["route_rule", "route_flown"]       # margin of the rule's route and of the route flown
ORDER_COLUMNS = ["place", "swapped"]                 # place in the order of precedence; others whose order relative to it the critics changed
TIE = 1e-6                                           # summed gains closer than this count as equal: the critics' values carry float noise of about 1e-7


def make_env(layer=True, shared=True, observe=False):
    from safe_rl.rl.wrapper_multi_agent import SafeCompetitionZooEnv
    env = SafeCompetitionZooEnv(layer=layer, shared=shared)
    env.skip_obs = not observe                           # the zero action reads no observation
    return env


def load_policy(model_path=None, choice=False):
    """act(obs, agent_id) -> the two numbers, or None when the aircraft has no observation in this second (the
    environment then holds its last numbers). Without a model: the zero action.
    The model is given only the keys of the observation it was trained with, so a model file from before a key
    was added (route_summary) flies on the present code."""
    zero = np.zeros(2, dtype=np.float32)
    if model_path is None:
        return lambda obs, agent_id: zero
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1)                             # one core per process
    model = SAC.load(model_path, device="cpu")
    model.policy.set_training_mode(False)
    keys = list(model.observation_space.spaces)          # the keys of the observation this model was trained with

    def trained(obs):
        """The observation with the model's own keys only."""
        return {k: obs[k] for k in keys}

    def values(obs_t, u):
        """One value per critic for the two numbers u."""
        with torch.no_grad():
            return torch.cat(model.critic(obs_t, torch.as_tensor(u).reshape(1, -1)), dim=1)[0]

    def act(obs, agent_id):
        if obs is None:                                  # not a decision second of this aircraft
            return None
        obs = trained(obs)
        u = model.predict(obs, deterministic=True)[0]
        if choice:
            obs_t, _ = model.policy.obs_to_tensor(obs)
            if not bool((values(obs_t, u) > values(obs_t, zero)).all()):   # some critic rates the route at least as high
                return zero.copy()
        return u

    return act


def load_order(model_path):
    """choose(env) for the critics' order: at second 0 the critics of the model in model_path set the order of precedence
    (env.precedence). Returns the first observations again, under that order, and per aircraft the number of
    other aircraft whose order relative to it has changed against the longest route first.
    For each aircraft i and each other aircraft j: the mean value of i's critics for i's observation at second 0
    and the numbers i's policy gives there, once with j's row marked before i (other_order +1) and once after i
    (-1); the other rows keep the longest route first. In each row other_numbers holds that aircraft's numbers in
    force (zero) and, as its next numbers, those its policy gives at second 0, as the training loop writes them.
    The gain of putting i before j is
        g_ij = Q_i(j after i) + Q_j(i before j) - Q_i(j before i) - Q_j(i after j),
    and the aircraft are ranked by the sum of their gains over all others, highest first. Sums closer than TIE
    count as equal, because the same value computed in two rows of a batch can differ by float noise; equal sums
    keep the longest route first. The order then stays fixed for the episode, as in training."""
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1)                             # one core per process
    model = SAC.load(model_path, device="cpu")
    model.policy.set_training_mode(False)
    keys = list(model.observation_space.spaces)
    if "other_order" not in keys:
        raise ValueError(f"{model_path}: its critics do not read other_order, so they cannot choose the order")

    def value(batch, u):
        """Mean of the critics' values for each observation of the batch, all with the numbers u."""
        obs_t, _ = model.policy.obs_to_tensor(batch)
        act = torch.as_tensor(np.repeat(np.asarray(u, dtype=np.float32)[None], len(batch["other_order"]), axis=0))
        with torch.no_grad():
            return torch.cat(model.critic(obs_t, act), dim=1).mean(dim=1).numpy()

    def choose(env):
        names = list(env.agents)
        rule = dict(env.precedence)                      # the longest route first
        obs = {a: {k: np.asarray(v, dtype=np.float32) for k, v in env.craft[a].observe().items() if k in keys}
               for a in names}
        u = {a: model.predict(obs[a], deterministic=True)[0] for a in names}
        q = {}                                           # (i, j, +1 or -1) -> i's value with j's row marked before or after i
        for i in names:
            rows = env.craft[i].row_names()
            ks = [k for k, j in enumerate(rows) if j is not None]
            for k in ks:
                obs[i]["other_numbers"][k, 2:] = u[rows[k]]   # its next numbers, as the training loop writes them
            if not ks:
                continue
            batch = {key: np.repeat(v[None], 2 * len(ks), axis=0) for key, v in obs[i].items()}
            for n, k in enumerate(ks):
                batch["other_order"][2 * n, k, 0] = 1.0       # j before i
                batch["other_order"][2 * n + 1, k, 0] = -1.0  # j after i
            v = value(batch, u[i])
            for n, k in enumerate(ks):
                q[(i, rows[k], 1)], q[(i, rows[k], -1)] = float(v[2 * n]), float(v[2 * n + 1])
        score = {i: sum(q[(i, j, -1)] + q[(j, i, 1)] - q[(i, j, 1)] - q[(j, i, -1)]
                        for j in names if (i, j, 1) in q and (j, i, 1) in q) for i in names}
        order = sorted(names, key=lambda a: (-round(score[a] / TIE), rule[a]))   # sums closer than TIE: longest route first
        env.precedence = {a: place for place, a in enumerate(order)}
        p = env.precedence
        swapped = {i: sum((rule[i] < rule[j]) != (p[i] < p[j]) for j in names if j != i) for i in names}
        choose.score = score                             # kept for scripts/check_order_multi_agent.py
        return {a: env._get_obs(a) for a in names}, swapped

    return choose


def draw_scenarios(n_episodes, seed=SEED):
    """The scenarios the env's first n resets would draw after reset(seed=42)."""
    env = make_env()
    rng, _ = seeding.np_random(seed)
    scenarios = [env.scenario_generator.generate(rng) for _ in range(n_episodes)]
    env.close()
    return scenarios


def route_columns(env):
    """Per aircraft, for the second file: the margin of the rule's route and of the route in force."""
    return {a: {"route_rule": env.craft[a].routes[env.craft[a].rule]["margin"],
                "route_flown": env.craft[a].routes[env.craft[a].choice]["margin"]} for a in env.agents}


def _init_worker(layer, shared, model_path, choice, second_path=None, order=False):
    global ENV, ACT, SECOND, ORDER
    ENV = make_env(layer, shared, observe=model_path is not None)
    ACT = load_policy(model_path, choice)
    SECOND = load_policy(second_path) if second_path is not None else None   # the second policy, for held-up aircraft
    ORDER = load_order(model_path) if order else None   # the critics choose the order of precedence at second 0


def _run_episode(job):
    ep, scenario = job
    ENV._fixed_scenario = scenario                       # reset uses this instead of drawing
    observations, _ = ENV.reset()
    swapped = dict.fromkeys(ENV.agents, 0)
    if ORDER is not None:
        observations, swapped = ORDER(ENV)               # the critics' order, and the first observations under it
    route = route_columns(ENV)
    order = {a: {"place": ENV.precedence[a], "swapped": swapped[a]} for a in ENV.agents}
    h = scenario_hash(ENV)
    seconds = {a: dict.fromkeys(MODES + COUNTS, 0) for a in ENV.agents}
    switch = Switch() if SECOND is not None else None    # which of the two models decides for each aircraft
    rows = []
    while ENV.agents:
        live = list(ENV.agents)
        numbers = {a: ACT(observations.get(a), a) for a in live}
        for a in live:
            if observations.get(a) is not None:          # a decision second of this aircraft
                if switch is not None and switch.second(ENV.craft[a], numbers[a]):
                    numbers[a] = to_env(SECOND(observations[a], a))   # held up: the second policy decides
                    seconds[a]["second"] += 1
                seconds[a]["decisions"] += 1
                seconds[a]["nonzero"] += int(np.any(numbers[a] != 0))
        observations, _, terms, truncs, infos = ENV.step(numbers)
        for a in live:
            if ENV.layer:
                c = ENV.craft[a]
                seconds[a][c.last_filter["mode"]] += 1
                seconds[a]["circle"] += int(c.plan["t"] > c.plan["k"])   # the second just commanded was on the circle
                seconds[a]["first_pass"] += int(c.passes[0] == 1)        # an aircraft to give way to, and a plan that does
                seconds[a]["second_pass"] += int(c.passes[0] == 2)       # no such plan: the layer answered as before
            if terms[a] or truncs[a]:
                rows.append({"episode": ep, "agent_id": a, "scenario_hash": h, **infos[a], **seconds[a], **route[a], **order[a]})
    return rows


def _write(path, rows, fields):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--episodes", type=int, default=N_EPISODES)
    p.add_argument("--only", default=None)               # episode numbers separated by commas, e.g. 120,136; default: episodes 0 .. --episodes - 1
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--nolayer", action="store_true")     # route and pilot only
    p.add_argument("--unshared", action="store_true")    # layer without shared plans
    p.add_argument("--model", default="submission/sac_ma.zip")   # file of the shared SAC model; "none": the zero action
    p.add_argument("--choice", action="store_true")      # policy's numbers only if every critic rates them above zero numbers
    p.add_argument("--second", default="submission/sac_ma_second.zip")   # file of the second policy, which decides for held-up aircraft; "none": no second policy
    p.add_argument("--no-order", action="store_true")    # the order "longest route first" instead of the critics' order
    p.add_argument("--out", default="leaderboard_ma.csv")
    args = p.parse_args()
    # the default is the submitted method; the second policy and the critics' order need the model, the layer and shared plans
    args.model = None if args.model == "none" else args.model
    plain = args.model is None or args.nolayer or args.unshared
    args.second = None if plain or args.second == "none" else args.second
    args.order = not (plain or args.no_order)

    only = sorted({int(e) for e in args.only.split(",")}) if args.only else None
    n_draw = max(only) + 1 if only else args.episodes   # the stream is drawn from episode 0 on, so the numbers keep their scenarios
    jobs = [j for j in enumerate(draw_scenarios(n_draw, args.seed)) if only is None or j[0] in only]
    rows, done = [], 0
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker,
                                      initargs=(not args.nolayer, not args.unshared, args.model, args.choice, args.second,
                                                args.order)) as pool:
        for episode_rows in pool.imap_unordered(_run_episode, jobs):
            rows += episode_rows
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} episodes", flush=True)
    rows.sort(key=lambda r: (r["episode"], r["agent_id"]))

    _write(args.out, rows, ["episode", "agent_id", "scenario_hash"] + METRIC_KEYS)        # the leaderboard's file
    _write(args.out.replace(".csv", "_layer.csv"), rows, ["episode", "agent_id"] + MODES + COUNTS + ROUTE_COLUMNS + ORDER_COLUMNS)

    n = len(rows)
    events = lambda r: r["intrusion_events"] + r["restricted_area_events"] + r["sector_exit_events"]
    t = np.array([r["flight_time"] for r in rows])
    print(f"\nwrote {n} rows to {args.out}  (goal completion {100 * np.mean([r['waypoint_reached'] for r in rows]):.1f}%, "
          f"intrusion events {np.mean([r['intrusion_events'] for r in rows]):.2f}/flight)")
    print(f"clean {sum(r['waypoint_reached'] and not events(r) for r in rows)} of {n}, "
          f"not reached in the time limit {sum(not r['waypoint_reached'] for r in rows)}")
    print(f"flight time: mean {t.mean():.0f} s, median {np.median(t):.0f} s, longest {t.max():.0f} s")
    print(f"events: loss of separation {sum(r['intrusion_events'] for r in rows)}, "
          f"obstacle {sum(r['restricted_area_events'] for r in rows)}, sector {sum(r['sector_exit_events'] for r in rows)}")
    print("seconds per flight:", {m: round(sum(r[m] for r in rows) / n, 1) for m in MODES})
    decisions = sum(r["decisions"] for r in rows)
    if decisions:
        print(f"decisions of the policy: {decisions / n:.1f} per flight, {100 * sum(r['nonzero'] for r in rows) / decisions:.1f}% with numbers other than zero")
    if args.second is not None:
        taken = [r for r in rows if r["second"]]
        print(f"decisions of the second policy: {sum(r['second'] for r in rows) / n:.1f} per flight, in {len(taken)} flights "
              f"of {len({r['episode'] for r in taken})} episodes")
    if args.order:
        moved = [r for r in rows if r["swapped"]]
        print(f"order of precedence chosen by the critics: in {len(moved)} flights of {len({r['episode'] for r in moved})} "
              f"episodes the order relative to at least one other aircraft differs from the longest route first")
    if args.episodes != N_EPISODES or only:
        print(f"NOTE: not the {N_EPISODES} leaderboard episodes.")

    # last, the table of the organisers' script, printed from these rows by that script's own function
    from scripts import evaluate_competition as official
    official.SEED = args.seed                            # the seed named in the heading of the table
    official.summarize(rows, "Multi-agent")
    clean = sum(bool(r["waypoint_reached"]) and not events(r) for r in rows)
    print(f"\nClean flights: {clean} of {n} ({100 * clean / n:.2f}%)")

        
if __name__ == "__main__":
    main()