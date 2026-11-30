"""SAC training of the second policy of the multi-agent track: the policy for held-up aircraft.
Run from the repo root:
    python -m scripts.train_second_policy_multi_agent [entries] [processes] [entries before the first update]
(add  kept=...  for the file of the kept model,  name=...  for the file name of the new model,
 hours=...  to stop and save after that many hours,  nolist  to draw a new scenario for every episode)

The kept model flies as in the evaluation and does not learn. In a decision second of an aircraft the second
policy decides instead of it when safe_rl.rl.second_policy.Switch says so: the aircraft is held up and the path
with the kept model's numbers cannot be followed for the whole look-ahead. From then on the second policy decides
for that aircraft until the path with the kept model's numbers can be followed for the whole look-ahead again.

Each process flies its own episodes with ten aircraft and holds its own copy of the kept model. The main process
holds the second policy and its replay memory. A process sends a message only when the second policy has to decide
for one of its aircraft, or when one of its aircraft ends. One stored entry = one aircraft from one decision of
the second policy to its next decision of the second policy, or to its end, with its reward summed over all the
seconds in between, also over those in which the kept model has decided again. So what a decision leads to after
the hand-back still counts for it. The reward is the environment's reward, unchanged.

The second policy gives its speed number over the whole range (second_policy.to_env): -1 = lowest speed, +1 = full
speed. Its first decisions are spread widely over both numbers (START_SPREAD).

The kept scenarios, the reward scale and the printed table are those of scripts/train_sac_multi_agent.py. Every
aircraft flies the route the rule chooses, as in the evaluation. The scenarios come from training seeds (2000 + the
number of the process), never from seed 42."""
import os
import sys
import time
import multiprocessing as mp
from multiprocessing.connection import wait
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from safe_rl.params import Params
from safe_rl.rl.critic_multi_agent import OthersCriticPolicy
from safe_rl.rl.encoder_multi_agent import AircraftExtractor
from safe_rl.rl.second_policy import Switch, to_env
from scripts.train_sac_multi_agent import LIST_SHARE, Spaces, next_scenario, store, reward_scale, report

START_SPREAD = 0.0                                           # log of the spread of the first decisions before they are squashed into (-1, 1): 0 = spread 1 (the kept model started with -2)
SAVE_EVERY = 10_000                                          # entries between two saved copies in results/checkpoints


def in_force(env):
    """Callsign -> the two numbers in force, as the environment reads them, for every aircraft still flying."""
    return {a: env.craft[a].last_action.copy() for a in env.agents}


def worker(conn, seed, kept_path):
    """One process with one BlueSky and one copy of the kept model, flying episode after episode. Before each
    episode it sends ("episode", the scenario it has just flown with the seconds lost in it) and receives the
    scenario to fly next (None: draw a new one). It sends a list of events only when there is at least one:
    (callsign, observation, reward since the second policy last decided for this aircraft, at its goal, time
    limit, metrics, callsign behind each row of the other aircraft, the numbers in force of the aircraft still
    flying). An event is either the end of an aircraft, or a decision second in which the second policy has to
    decide; for the latter the process waits for the second policy's two numbers."""
    from safe_rl.rl.wrapper_multi_agent import SafeCompetitionZooEnv
    from scripts.evaluate_leaderboard_multi_agent import load_policy
    env = SafeCompetitionZooEnv(shared=True)
    kept = load_policy(kept_path)                            # the kept model as it flies in the evaluation
    first = env.possible_agents[0]
    conn.send((env.observation_space(first), env.action_space(first)))
    flown = None                                             # (scenario, seconds lost) of the episode just flown
    while True:
        conn.send(("episode", flown))
        env._fixed_scenario = conn.recv()                    # a kept scenario, or None: the reset draws a new one
        observations, _ = env.reset(seed=seed)
        env._fixed_scenario = None
        seed = None                                          # later episodes continue the same random stream
        switch = Switch()                                    # which model decides for each aircraft of this episode
        lost = 0.0                                           # seconds lost by all aircraft in this episode
        total = dict.fromkeys(env.agents, 0.0)               # reward of each aircraft since the second policy last decided for it
        deciding = {a: o for a, o in observations.items() if o is not None}   # the aircraft in a decision second
        events = []                                          # the ends of the second just flown; the decisions are added below
        while True:
            numbers = {}                                     # callsign -> two numbers as the environment reads them
            for a, o in deciding.items():
                c = env.craft[a]
                u = kept(o, a)
                if switch.second(c, u):                      # held up: the second policy decides
                    events.append((a, o, total[a], False, False, {}, c.row_names(), in_force(env)))
                    total[a] = 0.0
                else:
                    numbers[a] = u
            if events:
                conn.send(events)
                for a, u in conn.recv().items():             # the second policy's numbers
                    numbers[a] = to_env(u)
            if not env.agents:                               # every aircraft is at its goal or out of time
                break
            live = list(env.agents)
            observations, rewards, terms, truncs, infos = env.step({a: numbers.get(a) for a in live})
            lost += sum(env.craft[a].lost() for a in live)   # the share of this second each of them has lost
            deciding, events = {}, []
            for a in rewards:
                total[a] += rewards[a]
                if observations[a] is None:
                    continue
                if terms[a] or truncs[a]:                    # its end
                    events.append((a, observations[a], total[a], terms[a], truncs[a], infos[a],
                                   env.craft[a].row_names(), in_force(env)))
                else:                                        # its decision second
                    deciding[a] = observations[a]
        flown = (env.scenario, lost)


if __name__ == "__main__":
    p = Params()
    counts = [int(a) for a in sys.argv[1:] if a.isdigit()]
    total = counts[0] if counts else 30_000                  # stored entries (one aircraft, one decision of the second policy)
    n_proc = counts[1] if len(counts) > 1 else 8             # one BlueSky per process
    starts = counts[2] if len(counts) > 2 else p.learning_starts   # entries in the memory before the first update
    word = lambda key, default: next((a[len(key) + 1:] for a in sys.argv[1:] if a.startswith(key + "=")), default)
    kept_path = word("kept", "results/multi/sac_ma.zip")     # the kept model
    name = word("name", "sac_ma_second")                     # file name of the second policy
    hours = float(word("hours", "0"))                        # 0: no limit of time
    share = 0.0 if "nolist" in sys.argv else LIST_SHARE      # 0: every episode draws a new scenario
    if not os.path.isfile(kept_path):
        sys.exit(f"the kept model {kept_path} is not there: give its file with kept=...")
    os.makedirs("results/checkpoints", exist_ok=True)
    os.makedirs("results/multi", exist_ok=True)

    ctx = mp.get_context("spawn")
    conns = []
    for w in range(n_proc):
        here, there = ctx.Pipe()
        ctx.Process(target=worker, args=(there, 2000 + w, kept_path), daemon=True).start()   # training scenarios: not seed 42
        there.close()                                        # so a process that stops shows up as an error here
        conns.append(here)
    obs_space, act_space = [c.recv() for c in conns][0]
    number = {c: w for w, c in enumerate(conns)}             # connection -> number of its process

    # the library's SAC as learner only, built as in scripts/train_sac_multi_agent.py
    venv = VecNormalize(DummyVecEnv([lambda: Spaces(obs_space, act_space)]), norm_obs=False, norm_reward=True)
    model = SAC(OthersCriticPolicy, venv, buffer_size=p.buffer_size, batch_size=p.batch_size,
                learning_rate=p.learning_rate, ent_coef=f"auto_{p.ent_start}", target_entropy=p.target_entropy,
                verbose=1, seed=0,
                policy_kwargs=dict(n_critics=p.n_critics, features_extractor_class=AircraftExtractor,
                                   features_extractor_kwargs=dict(set_dim=64)))
    model.set_logger(configure(None, ["stdout"]))
    with torch.no_grad():                                    # first decisions around the middle of both ranges, spread exp(START_SPREAD)
        model.actor.mu.weight.mul_(0.01)
        model.actor.mu.bias.zero_()
        model.actor.log_std.weight.zero_()
        model.actor.log_std.bias.fill_(START_SPREAD)

    last = {}                                                # (process, callsign) -> (observation, numbers, row callsigns) of the second policy's last decision for it
    waiting = {}                                             # (process, callsign) -> its entry whose next observation still lacks the others' next numbers
    ret = {}                                                 # (process, callsign) -> discounted sum of its rewards, for the reward scale
    ended = []                                               # metrics of the flights that ended since the last table
    recent = []                                              # the second policy's numbers since the last table
    kept, again = [], {}                                     # the kept scenarios, and which one each process is flying again
    rng = np.random.default_rng(0)                           # chooses between a new and a kept scenario
    stored = seen = printed = saved = 0
    t0 = time.time()
    while stored < total and (hours <= 0 or time.time() - t0 < hours * 3600):
        for conn in wait(conns):                             # every process that has something to say
            w = number[conn]
            msg = conn.recv()
            if isinstance(msg, tuple):                       # ("episode", flown): it is about to start an episode
                conn.send(next_scenario(msg[1], w, kept, again, rng, share))
                continue
            ask = []                                         # (callsign, observation, row callsigns) of the aircraft the second policy decides for now
            for a, o, r, term, trunc, info, names, flying in msg:
                key, done = (w, a), term or trunc
                if key in last:                              # close its entry: from the second policy's last decision for it to this second
                    o_prev, u, names_prev = last.pop(key)
                    for k, other in enumerate(names_prev):   # the numbers each other aircraft has in force now: what it decided in between
                        if other in flying:
                            o_prev["other_numbers"][k, 2:] = flying[other]
                    if key in waiting:                       # the entry before this one: its next observation is o_prev, complete now
                        store(model, venv, ret, key, *waiting.pop(key))
                        stored += 1
                    if trunc and not term:
                        r -= p.r_timeout                     # running out of time costs something and is a real end
                    if done:                                 # after an end the critics read no next observation
                        store(model, venv, ret, key, o_prev, u, r, o, True)
                        stored += 1
                    else:
                        waiting[key] = (o_prev, u, r, o, False)
                if done:
                    ended.append(info)
                else:
                    ask.append((a, o, names))
            numbers = {}
            if ask:                                          # one call of the second policy for the aircraft of this process
                batch = {k: np.stack([np.asarray(o[k]) for _, o, _ in ask]) for k in obs_space.spaces}
                U, _ = model.predict(batch, deterministic=False)
                for (a, o, names), u in zip(ask, U):
                    last[(w, a)] = (o, u, names)
                    numbers[a] = u
                    recent.append(u)
            conn.send(numbers)

        fresh, seen = stored - seen, stored                  # entries stored in this round
        if fresh and stored >= starts:
            model.train(gradient_steps=fresh, batch_size=p.batch_size)   # one update per stored entry
        if stored // 1000 > printed:
            printed = stored // 1000
            if recent:                                       # the second policy's numbers since the last table
                U = np.array(recent)
                model.logger.record("second/decisions", len(U))
                model.logger.record("second/direction_size", float(np.abs(U[:, 0]).mean()))
                model.logger.record("second/speed_mean", float(U[:, 1].mean()))          # -1 = lowest speed, +1 = full speed
                model.logger.record("second/low_half_share", float((U[:, 1] < 0).mean()))  # share of decisions in the lower half of the speeds
            model.logger.record("second/hours", (time.time() - t0) / 3600)
            report(model, ended, stored, kept, reward_scale(venv))
            ended, recent = [], []
        if stored // SAVE_EVERY > saved:
            saved = stored // SAVE_EVERY
            model.reward_scale = reward_scale(venv)          # goes into the file with the model
            model.save(f"results/checkpoints/{name}_{saved * SAVE_EVERY}")

    if stored < total:
        print(f"stopped by the limit of {hours} hours")
    model.logger.record("second/hours", (time.time() - t0) / 3600)
    report(model, ended, stored, kept, reward_scale(venv))
    model.reward_scale = reward_scale(venv)                  # goes into the file with the model
    model.save(f"results/multi/{name}")
    back = getattr(SAC.load(f"results/multi/{name}", device="cpu"), "reward_scale", None)
    print(f"saved results/multi/{name}.zip after {stored} entries and {model._n_updates} updates in "
          f"{(time.time() - t0) / 3600:.2f} hours; reward scale {model.reward_scale:.4f}, read back {back}")
