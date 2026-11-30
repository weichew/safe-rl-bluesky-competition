# Multi-agent submission for the BlueSky-Gym AI4REAL-NET competition

This folder contains the code, two trained models, and evaluation
results for our multi-agent submission (`CompetitionZooEnv`, ten
controlled aircraft).

## Method

Our method has three components.

1. A route planner provides each aircraft with a reference route to
   its goal waypoint.
2. A shared SAC policy proposes a residual action every 30 seconds
   to adjust the heading and speed used to follow that route.
3. A safety filter checks each proposal against restricted areas,
   the sector boundary, and the other aircraft's committed trajectories.

The aircraft choose actions at different times and share their committed
trajectories after each filter update. The filter checks whether an
aircraft can follow its proposal and then enter a holding circle while
avoiding conflicts over a 220-second horizon.

At the start of each scenario, the critics set an order of precedence
to determine which aircraft gives way. A second shared policy takes
over for held-up aircraft until the primary policy produces a proposal
that can be followed safely over the prediction horizon.

## Model architecture

[![Model architecture](multi-agent-framework.png)](multi-agent-framework.png)

## Install

Run the following commands from the `multi_agent/` folder.

```bash
uv sync
```

Python 3.11 or later is required. The competition version of
`bluesky-gym` is installed at the commit specified in `uv.lock`.

## Reproduce the results

The submitted models are included in this folder.

- `submission/sac_ma.zip` contains the primary policy and its critics.
- `submission/sac_ma_second.zip` contains the policy for held-up aircraft.

Both evaluation commands below run the first 1,000 episodes of seed 42,
covering 10,000 flights.

### Sequential evaluation

This uses the organisers' script with our environment and policies added
to its two designated functions. It runs one episode at a time and takes
between half a day and a day, depending on the machine.

```bash
uv run python -m scripts.evaluate_competition --env ma
```

For a quick check, run 20 episodes.

```bash
uv run python -m scripts.evaluate_competition --env ma --episodes 20
```

### Parallel evaluation

This runs the same 1,000 scenarios using 8 parallel processes.

```bash
uv run python -m scripts.evaluate_leaderboard_multi_agent \
  --workers 8 \
  --model submission/sac_ma.zip \
  --second submission/sac_ma_second.zip \
  --order \
  --out leaderboard_ma.csv
```

The script uses the same scenario sequence and metrics as the organisers'
script. It also records the episode number, aircraft callsign, and
scenario hash. We checked that both scripts produced identical results
for episodes 0 and 1 on the same machine.

### Submitted results

The results in `submission/leaderboard_ma.csv` were generated on a Linux
server using 40 parallel processes. Each row represents one flight.

| Measure | Result |
| --- | ---: |
| Goals reached | 9,994 / 10,000 |
| Clean flights | 9,947 |
| Loss-of-separation events | 0 |
| Restricted-area entries | 65 |
| Sector exits | 0 |
| Mean flight time | 960.2 s |

A flight is clean if it reaches its goal without losing separation,
entering a restricted area, or leaving the sector.

Individual flights may differ between machines. Small numerical
differences can change a safety-filter decision and affect the rest
of the flight. We repeated the final primary-policy training stage
and evaluation on the same server and obtained identical results
for every flight.

## Training

Training uses experience from all ten aircraft. The primary policy is
trained first, then kept fixed while the second policy learns to handle
held-up aircraft.

The submitted policies were trained using 40 parallel simulators on
a workstation with an NVIDIA Quadro RTX 4000 GPU. The final training
stage used 60,000 decisions for each policy.

### Train a primary policy

For example, the following command starts a new training run for
60,000 decisions using 40 parallel processes.

```bash
uv run python -m scripts.train_sac_multi_agent \
  60000 40 longroutes name=sac_ma
```

The model is saved to `results/sac_ma.zip`. The `longroutes` option
increases the proportion of training scenarios with long routes.

### Train the second policy

This command trains a second policy while keeping the primary model
at `results/sac_ma.zip` fixed.

```bash
uv run python -m scripts.train_second_policy_multi_agent \
  60000 40 \
  kept=results/sac_ma.zip \
  name=sac_ma_second
```

The second model is saved to `results/multi/sac_ma_second.zip`.

These commands illustrate how to train new models. Results depend on
the training history and may differ from the submitted checkpoints.

## Comparison without the safety filter

The following command evaluates the submitted primary policy on the
same 1,000 episodes with the filter disabled. The route planner remains
active, and the policy's proposals are executed directly.

```bash
uv run python -m scripts.evaluate_leaderboard_multi_agent \
  --workers 8 \
  --model submission/sac_ma.zip \
  --nolayer \
  --out leaderboard_ma_no_layer.csv
```

This evaluation uses the primary policy alone. The second policy and
critic-based order of precedence require the safety filter in this
script. Comparing this run with the full submission therefore measures
the combined effect of these changes.