# Multi-agent submission for the BlueSky-Gym AI4REAL-NET competition

This folder holds the code, the two trained models and the result table of our submission for the
multi-agent environment (`CompetitionZooEnv`, ten aircraft). The single-agent submission is in the folder
`single_agent` of the same repository.

## Method in short

Every aircraft has a shortest route around the obstacles to its goal. One policy, shared by the ten aircraft and
trained with Soft Actor-Critic, decides every 30 seconds for its aircraft by how much it turns away from that route
and by how much it slows down. A safety layer (gatekeeper: Agrawal, Chen and Panagou, IEEE Transactions on Robotics,
2024) checks the path that follows from these two numbers against the obstacles, the sector and the stored plans of
the other aircraft. It stores the path as the aircraft's new plan only if the aircraft can leave it onto a holding
circle and stays free of conflict for the next 220 seconds. Otherwise the aircraft keeps the plan it has stored (the
report gives the cases in which that plan is no longer valid either). At second 0 the critics of the policy
choose the order of precedence among the ten aircraft. A second policy, trained in the same way, decides for an
aircraft that is held up. The report describes the method and the training.

## Install

    uv sync

This needs Python 3.11 or later. It installs bluesky-gym from the competition branch, at the commit fixed in `uv.lock`.

## Reproduce the reported table

With the organisers' script, in which only the two marked functions are edited:

    uv run python -m scripts.evaluate_competition --env ma

The command needs no further arguments. It flies the first 1,000 episodes of seed 42 one after another in one
process. Our safety layer checks every aircraft against the plans of the nine others in every second, so one episode
takes about one minute and the 1,000 episodes take between half a day and a day. A quick check of 20 episodes:

    uv run python -m scripts.evaluate_competition --env ma --episodes 20

With our own script, which flies the same 1,000 scenarios on several processes at once (here 8):

    uv run python -m scripts.evaluate_leaderboard_multi_agent --workers 8 --model submission/sac_ma.zip --second submission/sac_ma_second.zip --order --out leaderboard_ma.csv

It draws the scenarios from the same seed-42 random stream as the organisers' script and writes the same nine metrics
from the environment's `info`, with three more columns: the episode, the callsign and a hash of the scenario. On the
same machine both scripts give the same rows (checked on episodes 0 and 1).

## Reported result

`submission/leaderboard_ma.csv` is the table of the report: one row per flight, 1,000 episodes of seed 42, flown on a
Linux server with 40 processes.

| | |
| --- | ---: |
| Flights | 10,000 |
| Clean flights | 9,947 |
| Goal completion rate [%] | 99.94 |
| Flight time [s], mean | 960.2 |
| Intrusion events per flight | 0.0000 |
| Intrusion time [s] per flight | 0.0000 |
| Restricted-area events per flight | 0.0065 |
| Restricted-area time [s] per flight | 0.8993 |
| Sector-exit events per flight | 0.0000 |
| Time outside sector [s] per flight | 0.0000 |

A flight is clean if it reaches its goal with no loss of separation, no entry into an obstacle and no exit from the
sector.

Single flights can differ between machines: a difference in the last digits of a floating-point number can change
one decision of the safety layer, and the flight then continues differently. We saw this between our laptop and our
server. The totals of a run on another machine can therefore differ somewhat from this table.

On the same machine the result repeats exactly. We ran the last training stage of the shared policy and the
evaluation a second time on the server, with the code of this folder, and the table came out identical in every
flight.

## Settings of the environment

- `SafeCompetitionZooEnv` (`src/safe_rl/rl/wrapper_multi_agent.py`) is a subclass of `CompetitionZooEnv`. It overrides
  `_get_obs`, `_get_reward` and `_get_action`. It does not override `_update_metrics`, `_get_info` or `step`.
- Every constructor value is the default except `action_frequency = 1`: one step of the environment is one second,
  and each aircraft takes a new decision every 30 seconds.
- The aircraft receive heading and speed commands only.
- Evaluation uses the original scenario generator with seed 42. Training uses other seeds (1000 plus the number of
  the process), never seed 42.

## Files

- `submission/sac_ma.zip`: the shared policy and its critics.
- `submission/sac_ma_second.zip`: the second policy, for an aircraft that is held up.
- `submission/leaderboard_ma.csv`: the reported table.
- `scripts/evaluate_competition.py`: the organisers' script with our environment and policies in its two functions.
- `scripts/evaluate_leaderboard_multi_agent.py`: our script for several processes.
- `scripts/evaluate_leaderboard.py`: the script of the unofficial leaderboard, from which ours takes the names of the
  metrics and the hash of the scenario.
- `scripts/train_sac_multi_agent.py`, `scripts/train_second_policy_multi_agent.py`: training of the two models.
- `scripts/record_flight_multi_agent.py`: records one aircraft of one episode second by second.
- `src/safe_rl/`: the environment, the route planner, the safety layer and the networks.
