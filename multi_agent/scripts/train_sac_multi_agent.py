"""SAC training of the one shared policy for the multi-agent track.
Run from the repo root:  python -m scripts.train_sac_multi_agent [entries] [processes] [entries before the first update]
(add  unshared  for the layer without shared plans,  nolist  to draw a new scenario for every episode,
 ruleroutes  to let every aircraft fly the rule's route,  name=...  for the file name of the model)

Each process flies its own episodes with ten aircraft. The main process holds the policy and the one replay
memory for all aircraft. An aircraft is asked for its two numbers only in its own decision seconds. One stored
entry = one aircraft from one of its decisions to its next one, or to its end, with its reward summed over the
seconds in between. The critics also read what the other aircraft decided in between (key other_numbers).

Scenarios: the main process keeps every drawn scenario with the seconds its ten aircraft lost in its latest
flight. With chance LIST_SHARE a new episode flies one of the kept scenarios that lost more than the average
kept scenario again; otherwise it draws a new scenario. All of them come from the training seeds.
longroutes: a newly drawn scenario is, with chance LONG_SHARE, one with long routes: the process draws scenarios
until the mean time of the ten routes at second 0, flown at full speed, is above LONG_SECONDS (long_scenario).
In the evaluation tables the flights that run out of time lie almost only in such scenarios, and about one
scenario in fifteen drawn at random is one, so a training on scenarios drawn at random sees almost no time-out.

Routes: at second 0 of an episode each aircraft with more than one candidate route it can fly is put, with chance
ROUTE_SHARE, on one of them drawn at random (env.draw_routes); otherwise it flies the route the rule chooses. So
the memory also holds flights on routes the rule does not choose, and the critics learn what those cost.

Order of precedence: after the routes, with chance ORDER_SHARE the order of precedence of the episode is drawn at
random instead of the longest route first (env.draw_order). The critics read the order (key other_order), so they
learn what other orders cost; scripts/evaluate_leaderboard_multi_agent.py --order lets them choose it.
ruleorder: every episode flies the longest route first.

start=FILE: the training starts from the model in FILE instead of from nothing (start_from). The new model then
reads the keys of the observation that model reads, plus other_order.

The rewards are divided by a running scale before the critics learn from them. That scale is saved inside the
model file as reward_scale: a critic's value times reward_scale is a sum of rewards in their own unit."""
import os
import sys
import multiprocessing as mp
import numpy as np
import gymnasium as gym
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from safe_rl.params import Params
from safe_rl.rl.critic_multi_agent import OthersCriticPolicy
from safe_rl.rl.encoder_multi_agent import AircraftExtractor

LIST_SHARE = 0.5                                             # share of the episodes that fly a kept scenario again (0.5 as replay in scripts/train_sac.py)
ROUTE_SHARE = 0.5                                            # chance that an aircraft with several candidate routes flies one drawn at random
ORDER_SHARE = 0.5                                            # chance that an episode flies an order of precedence drawn at random
LONG_SHARE = 0.5                                             # longroutes: chance that a newly drawn scenario is one with long routes
LONG_SECONDS = 1100.0                                        # longroutes: such a scenario's mean route time at second 0 is above this (about 1 scenario in 15)
LONG_TRIES = 200                                             # longroutes: scenarios drawn at most for one of them


def long_scenario(env, seed):
    """A newly drawn scenario with long routes: scenarios are drawn until the mean time of the ten routes at second 0,
    flown at full speed, is above LONG_SECONDS; after LONG_TRIES draws the longest of them. No observation is built
    for these draws. seed: as for the reset, given only before the process's first draw."""
    env.skip_obs, best = True, (-1.0, None)
    for n in range(1, LONG_TRIES + 1):
        env._fixed_scenario = None
        env.reset(seed=seed)
        seed = None                                          # later draws continue the same random stream
        seconds = float(np.mean([env.craft[a].route_now[0] for a in env.agents])) / env.p.v_max
        if seconds > best[0]:
            best = (seconds, env.scenario)
        if seconds > LONG_SECONDS:
            break
    env.skip_obs = False
    print(f"long-route scenario: mean route time {best[0]:.0f} s, after {n} draws", flush=True)
    return best[1]


def worker(conn, seed, shared, route_draw, order_draw=0.0, long_draw=0.0):
    """One process with one BlueSky, flying episode after episode. Before each episode it sends ("episode", the
    scenario it has just flown with the seconds lost in it) and receives the scenario to fly next (None: draw a
    new one). Whenever at least one aircraft has an observation it sends the list of (callsign, observation,
    reward since its last decision, at its goal, time limit, metrics, callsign behind each row of the other
    aircraft) and waits for the two numbers of the aircraft that decide now.
    With route_draw > 0 the routes of the episode are drawn first, and with order_draw > 0 then the order of
    precedence (see the text at the top). At an aircraft's end
    its metrics also say how many candidates it could fly (route_options) and whether it flew another one than
    the rule's (route_other).
    With long_draw > 0 a newly drawn scenario is, with that chance, one with long routes (long_scenario)."""
    from safe_rl.rl.wrapper_multi_agent import SafeCompetitionZooEnv
    env = SafeCompetitionZooEnv(shared=shared)
    rng = np.random.default_rng(seed)                        # draws the routes of this process
    first = env.possible_agents[0]
    conn.send((env.observation_space(first), env.action_space(first)))
    flown = None                                             # (scenario, seconds lost) of the episode just flown
    while True:
        conn.send(("episode", flown))
        env._fixed_scenario = conn.recv()                    # a kept scenario, or None: the reset draws a new one
        if long_draw > 0 and env._fixed_scenario is None and rng.random() < long_draw:
            env._fixed_scenario, seed = long_scenario(env, seed), None   # a newly drawn scenario with long routes
        observations, _ = env.reset(seed=seed)
        env._fixed_scenario = None
        seed = None                                          # later episodes continue the same random stream
        if route_draw > 0:
            observations = env.draw_routes(route_draw, rng)  # the first observations again, with the drawn routes
        if order_draw > 0:
            observations = env.draw_order(order_draw, rng)   # the first observations again, with the order in force
        lost = 0.0                                           # seconds lost by all aircraft in this episode
        total = dict.fromkeys(env.agents, 0.0)               # reward of each aircraft since its last decision
        events = [(a, o, 0.0, False, False, {}, env.craft[a].row_names()) for a, o in observations.items() if o is not None]
        while True:
            numbers = {}
            if events:
                conn.send(events)
                numbers = conn.recv()                        # callsign -> two numbers, only for aircraft that decide now
            if not env.agents:                               # every aircraft is at its goal or out of time
                break
            live = list(env.agents)
            observations, rewards, terms, truncs, infos = env.step({a: numbers.get(a) for a in live})
            lost += sum(env.craft[a].lost() for a in live)   # the share of this second each of them has lost
            events = []
            for a in rewards:
                total[a] += rewards[a]
                if observations[a] is not None:              # its decision second, or its end
                    c, info = env.craft[a], infos[a]
                    if terms[a] or truncs[a]:                # its end: which route it flew, for the printed table
                        info = {**info, "route_options": len(c.choosable()), "route_other": int(c.choice != c.rule)}
                    events.append((a, observations[a], total[a], terms[a], truncs[a], info, c.row_names()))
                    total[a] = 0.0
        flown = (env.scenario, lost)


class Spaces(gym.Env):
    """Carries the two spaces to the SAC constructor. Never stepped: the processes fly, not the library."""

    def __init__(self, observation_space, action_space):
        self.observation_space, self.action_space = observation_space, action_space


def start_from(model, old):
    """Copy the actor, the critics, their target and the weight on acting randomly of the SAC model `old` into
    `model`. A weight that has more columns now (the critics' first layer for the rows of the other aircraft,
    whose rows also hold other_order now) gets the old weights in its old columns and zeros in the new ones, so
    the critics start out with exactly the values of the old ones. Any other difference stops the training."""
    new, src = model.policy.state_dict(), old.policy.state_dict()
    grown = []
    for k, w in new.items():
        o = src[k]                                           # a weight the old model does not have stops here
        if o.shape != w.shape:
            if o.dim() != 2 or o.shape[0] != w.shape[0] or o.shape[1] > w.shape[1]:
                raise ValueError(f"{k}: shape {tuple(o.shape)} in the old model, {tuple(w.shape)} now")
            o = torch.cat([o, torch.zeros(w.shape[0], w.shape[1] - o.shape[1], dtype=o.dtype)], dim=1)
            grown.append(k)
        new[k] = o.to(w.device)
    model.policy.load_state_dict(new)
    with torch.no_grad():
        model.log_ent_coef.copy_(old.log_ent_coef.to(model.device))
    print(f"started from the old model; weights with new zero columns: {grown}", flush=True)


def next_scenario(flown, w, kept, again, rng, share):
    """Process w is about to start an episode. flown: (scenario, seconds lost) of the episode it has just flown,
    None before its first. Returns the scenario it flies next: a kept one, or None for a newly drawn one.
    kept : one [scenario, seconds lost in its latest flight, times flown] per drawn scenario.
    again: process -> place in kept of the scenario it is flying again, None while it flies a new one."""
    if flown is not None:
        scenario, lost = flown
        if again.get(w) is None:
            kept.append([scenario, lost, 1])                 # a newly drawn scenario joins the kept ones
        else:
            kept[again[w]][1] = lost                         # flown again: the seconds lost this time
            kept[again[w]][2] += 1
    again[w] = None
    if kept and rng.random() < share:
        seconds = np.array([k[1] for k in kept])
        crowded = np.flatnonzero(seconds > seconds.mean())   # lost more than the average kept scenario
        if len(crowded):
            again[w] = int(rng.choice(crowded))
            return kept[again[w]][0]
    return None


def receive(conn, w, kept, again, rng, share):
    """The next list of events from process w. A process that is about to start an episode first sends
    ("episode", flown): it gets its next scenario back and then sends the first events of that episode."""
    msg = conn.recv()
    while isinstance(msg, tuple):                            # events come as a list
        conn.send(next_scenario(msg[1], w, kept, again, rng, share))
        msg = conn.recv()
    return msg


def store(model, venv, ret, key, o_prev, u, r, o, done):
    """One finished entry into the memory, and the reward scale updated as VecNormalize keeps it."""
    model.replay_buffer.add({k: np.asarray(v)[None] for k, v in o_prev.items()},
                            {k: np.asarray(v)[None] for k, v in o.items()},
                            u[None], np.array([r], dtype=np.float32), np.array([done]), [{}])
    ret[key] = ret.get(key, 0.0) * venv.gamma + r            # discounted sum of this aircraft's rewards so far
    venv.ret_rms.update(np.array([ret[key]]))
    if done:
        del ret[key]


def reward_scale(venv):
    """What the rewards are divided by before the critics learn from them (the running scale VecNormalize keeps)."""
    return float(np.sqrt(venv.ret_rms.var + venv.epsilon))


def clean(r):
    """True if this flight reached its goal with no loss of separation, no obstacle entry and no sector exit."""
    return bool(r["waypoint_reached"] and not (r["intrusion_events"] or r["restricted_area_events"] or r["sector_exit_events"]))


def report(model, rows, stored, kept, scale):
    """One printed table: the flights that ended since the last table, those among them that could fly more than
    one route and those that flew another route than the rule's, the kept scenarios, and the learner's own numbers."""
    log = model.logger
    log.record("flights/ended", len(rows))
    if rows:
        log.record("flights/clean_share", float(np.mean([clean(r) for r in rows])))
        log.record("flights/reached_share", float(np.mean([r["waypoint_reached"] for r in rows])))
        log.record("flights/flight_time", float(np.mean([r["flight_time"] for r in rows])))
        log.record("flights/los_events", float(np.mean([r["intrusion_events"] for r in rows])))
    other = [r for r in rows if r.get("route_other")]        # flights on another route than the rule's
    log.record("routes/with_choice", sum(r.get("route_options", 0) > 1 for r in rows))
    log.record("routes/on_other", len(other))
    if other:
        log.record("routes/clean_on_other", float(np.mean([clean(r) for r in other])))
        log.record("routes/time_on_other", float(np.mean([r["flight_time"] for r in other])))
    log.record("scenarios/drawn", len(kept))                 # scenarios drawn and flown to their end so far
    log.record("scenarios/flown_again", sum(k[2] - 1 for k in kept))   # episodes that flew a kept scenario again
    if kept:
        log.record("scenarios/lost_seconds", float(np.mean([k[1] for k in kept])))   # per scenario, in its latest flight
    log.record("memory/entries", stored)
    log.record("memory/reward_scale", scale)
    log.dump(stored)


if __name__ == "__main__":
    p = Params()
    counts = [int(a) for a in sys.argv[1:] if a.isdigit()]
    total = counts[0] if counts else 30_000                  # stored entries (one aircraft, one decision)
    n_proc = counts[1] if len(counts) > 1 else 8             # one BlueSky per process
    starts = counts[2] if len(counts) > 2 else p.learning_starts   # entries in the memory before the first update
    shared = "unshared" not in sys.argv
    share = 0.0 if "nolist" in sys.argv else LIST_SHARE      # 0: every episode draws a new scenario
    draw = 0.0 if "ruleroutes" in sys.argv else ROUTE_SHARE  # 0: every aircraft flies the rule's route
    order = 0.0 if "ruleorder" in sys.argv else ORDER_SHARE  # 0: every episode flies the longest route first
    long = LONG_SHARE if "longroutes" in sys.argv else 0.0   # 0: every new scenario is drawn at random
    start = next((a[6:] for a in sys.argv[1:] if a.startswith("start=")), None)   # start=FILE: start from that model
    name = "sac_multi_agent" if shared else "sac_multi_agent_unshared"
    name = next((a[5:] for a in sys.argv[1:] if a.startswith("name=")), name)   # name=...: another file name for the model
    os.makedirs("results/checkpoints", exist_ok=True)

    ctx = mp.get_context("spawn")
    conns = []
    for w in range(n_proc):
        here, there = ctx.Pipe()
        ctx.Process(target=worker, args=(there, 1000 + w, shared, draw, order, long), daemon=True).start()   # training scenarios: not seed 42
        there.close()                                        # so a process that stops shows up as an error here
        conns.append(here)
    obs_space, act_space = [c.recv() for c in conns][0]
    old = None
    if start is not None:                                    # the keys the old model reads, plus other_order
        old = SAC.load(start, device="cpu")
        obs_space = gym.spaces.Dict({k: obs_space[k] for k in list(old.observation_space.spaces) + ["other_order"]})

    # the library's SAC as learner only: it gets the spaces, we fill its memory and call its update ourselves
    venv = VecNormalize(DummyVecEnv([lambda: Spaces(obs_space, act_space)]), norm_obs=False, norm_reward=True)
    model = SAC(OthersCriticPolicy, venv, buffer_size=p.buffer_size, batch_size=p.batch_size,
                learning_rate=p.learning_rate, ent_coef=f"auto_{p.ent_start}", target_entropy=p.target_entropy,
                verbose=1, seed=0,
                policy_kwargs=dict(n_critics=p.n_critics, features_extractor_class=AircraftExtractor,
                                   features_extractor_kwargs=dict(set_dim=64)))
    model.set_logger(configure(None, ["stdout"]))
    with torch.no_grad():                                    # first decisions near the zero action, spread exp(-2) = 0.14
        model.actor.mu.weight.mul_(0.01)
        model.actor.mu.bias.zero_()
        model.actor.log_std.weight.zero_()
        model.actor.log_std.bias.fill_(-2.0)
    if old is not None:
        start_from(model, old)                               # replaces the start above

    last = {}                                                # (process, callsign) -> (observation, numbers, row callsigns) of its last decision
    current = {}                                             # (process, callsign) -> the two numbers it decided last
    waiting = {}                                             # (process, callsign) -> its entry whose next observation still lacks the others' next numbers
    ret = {}                                                 # (process, callsign) -> discounted sum of its rewards, for the reward scale
    ended = []                                               # metrics of the flights that ended since the last table
    kept, again = [], {}                                     # the kept scenarios, and which one each process is flying again
    rng = np.random.default_rng(0)                           # chooses between a new and a kept scenario
    stored = seen = printed = saved = 0
    while stored < total:
        batches = [receive(c, w, kept, again, rng, share) for w, c in enumerate(conns)]   # every process flies on to its next observation
        ask = []                                             # (process, callsign, observation, row callsigns) of the aircraft that decide now
        for w, events in enumerate(batches):
            for a, o, r, term, trunc, info, names in events:
                key, done = (w, a), term or trunc
                if key in last:                              # close its entry: from its last decision to this second
                    o_prev, u, names_prev = last.pop(key)
                    for k, other in enumerate(names_prev):   # what each other aircraft decided in between
                        if (w, other) in current:
                            o_prev["other_numbers"][k, 2:] = current[(w, other)]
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
                    current.pop(key, None)
                    ended.append(info)
                else:
                    ask.append((w, a, o, names))
        numbers = [{} for _ in conns]
        if ask:                                              # one call of the policy for all aircraft that decide now
            batch = {k: np.stack([np.asarray(o[k]) for _, _, o, _ in ask]) for k in obs_space.spaces}
            U, _ = model.predict(batch, deterministic=False)
            for (w, a, o, names), u in zip(ask, U):
                last[(w, a)] = (o, u, names)
                current[(w, a)] = u
                numbers[w][a] = u
        for c, n in zip(conns, numbers):
            c.send(n)

        fresh, seen = stored - seen, stored                  # entries stored in this round
        if fresh and stored >= starts:
            model.train(gradient_steps=fresh, batch_size=p.batch_size)   # one update per stored entry
        if stored // 1000 > printed:
            printed = stored // 1000
            report(model, ended, stored, kept, reward_scale(venv))
            ended = []
        if stored // 20_000 > saved:
            saved = stored // 20_000
            model.reward_scale = reward_scale(venv)          # goes into the file with the model
            model.save(f"results/checkpoints/{name}_{saved * 20_000}")

    report(model, ended, stored, kept, reward_scale(venv))
    model.reward_scale = reward_scale(venv)                  # goes into the file with the model
    model.save(f"results/{name}")
    back = getattr(SAC.load(f"results/{name}", device="cpu"), "reward_scale", None)
    print(f"saved results/{name}.zip after {stored} entries and {model._n_updates} updates; "
          f"reward scale {model.reward_scale:.5f}, read back from the file: {back}")