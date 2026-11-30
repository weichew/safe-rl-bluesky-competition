"""Seed-42 evaluation of the submitted model that also counts how the decisions were taken. From the folder root:

    LAYER_LOG=results/layer_use_log.csv python -m scripts.evaluate_layer_use --workers 8 --out results/layer_use.csv

The flights are the submitted ones: the table repeats submission/leaderboard_sa.csv, only counts are added.
One line per flight in LAYER_LOG:
- decisions (one every 30 s) and how many of them fly the policy's two numbers. The others fly the zero action
  (the route at full speed), chosen when not every critic rates the policy's numbers above it;
- seconds in each answer of the safety layer, separately for seconds in which the policy's numbers are in force
  and seconds with the zero action. accept: the proposed plan (or its braking copy) is valid; keep: the stored
  plan is flown; escape: a plan from the tree of turn sequences; best: nothing is valid, the least bad plan."""
import csv
import os
import numpy as np
import scripts.evaluate_leaderboard_fast as fast
import scripts.evaluate_sac_choice as choice      # importing it sets fast.load_policy to the critics' choice

LOG = os.environ.get("LAYER_LOG", "results/layer_use_log.csv")
MODES = ["accept", "keep", "escape", "best"]
WHO = ["policy", "zero"]
LOG_COLUMNS = ["scenario_hash", "decisions", "policy_decisions"] + [f"{w}_{m}" for w in WHO for m in MODES]


def counting_env(kind):
    from safe_rl.rl import wrapper as w

    class Counting(w.SafeCompetitionEnv):
        def reset(self, *args, **kwargs):
            self.count = dict.fromkeys(LOG_COLUMNS[1:], 0)
            self.second = 0
            return super().reset(*args, **kwargs)

        def _get_action(self, ac_id, action):
            super()._get_action(ac_id, action)
            who = "policy" if np.any(np.asarray(action)) else "zero"
            if self.second % int(self.p.decision) == 0:      # the first second of a decision
                self.count["decisions"] += 1
                self.count["policy_decisions"] += int(who == "policy")
            self.count[f"{who}_{self.last_filter['mode']}"] += 1
            self.second += 1

        def step(self, action):
            out = super().step(action)
            if out[2] or out[3]:                             # the flight has ended: its line in the log
                with open(LOG, "a", newline="") as f:
                    csv.writer(f).writerow([fast.scenario_hash(self)] + [self.count[k] for k in LOG_COLUMNS[1:]])
            return out

    return w.ActionHold(Counting(residual=True, use_route=True))


def summary():
    with open(LOG, newline="") as f:
        rows = list(csv.DictReader(f))
    tot = {k: sum(int(r[k]) for r in rows) for k in LOG_COLUMNS[1:]}
    print(f"\nflights in the log: {len(rows)}")
    print(f"decisions: {tot['decisions']}; with the policy's numbers: {tot['policy_decisions']} "
          f"({100 * tot['policy_decisions'] / max(tot['decisions'], 1):.1f}%)")
    print("flights with at least one decision with the policy's numbers:",
          sum(1 for r in rows if int(r["policy_decisions"]) > 0))
    for name, who in (("all seconds", WHO), ("seconds with the policy's numbers", WHO[:1]),
                      ("seconds with the zero action", WHO[1:])):
        n = sum(tot[f"{w}_{m}"] for w in who for m in MODES)
        parts = ", ".join(f"{m} {sum(tot[f'{w}_{m}'] for w in who)} ({100 * sum(tot[f'{w}_{m}'] for w in who) / max(n, 1):.2f}%)"
                          for m in MODES)
        print(f"{name}: {n}; {parts}")
    print("flights in which the layer accepted the proposal in every second:",
          sum(1 for r in rows if all(int(r[f"{w}_{m}"]) == 0 for w in WHO for m in MODES[1:])))


fast.make_env = counting_env                      # every worker flies the environment above

if __name__ == "__main__":
    os.makedirs(os.path.dirname(LOG) or ".", exist_ok=True)
    with open(LOG, "w", newline="") as f:         # a new log for this run; the flying processes add their lines
        csv.writer(f).writerow(LOG_COLUMNS)
    fast.main()
    summary()
