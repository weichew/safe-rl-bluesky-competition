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

[![Model architecture](../media/multi-agent-framework.png)](../media/multi-agent-framework.png)

## Install

The package manager [uv](https://docs.astral.sh/uv/getting-started/installation/)
must be installed. Clone the repository, change to the `multi_agent/`
folder, and install the environment there.

```bash
git clone https://github.com/weichew/safe-rl-bluesky-competition.git
cd safe-rl-bluesky-competition/multi_agent
uv sync
```

Python 3.11 or later is required. The competition version of
`bluesky-gym` is installed at the commit specified in `uv.lock`.
All commands below are run from the `multi_agent/` folder.

## Reproduce the results

The two submitted models are included in this folder. They are used
together in every flight, and both evaluation commands in this section
load both files. Nothing has to be chosen or changed.

- `submission/sac_ma.zip` contains the primary policy and its critics.
- `submission/sac_ma_second.zip` contains the second policy, which
  decides for an aircraft while it is held up.

Both evaluation commands below run the first 1,000 episodes of seed 42,
covering 10,000 flights.

### Sequential evaluation

This uses the official evaluation script with our method. It runs one episode at a time and takes between half a day and a day, depending on the machine.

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

When the run ends, the script prints the organisers' metrics table.
The table is printed by the function `summarize` of the organisers'
script, so it has the same rows and the same format as in the
sequential evaluation. One further line gives the number of clean
flights.

### Other seeds

The parallel script takes the seed as an option. For example, the
following command runs the first 1,000 episodes of seed 43.

```bash
uv run python -m scripts.evaluate_leaderboard_multi_agent \
  --seed 43 \
  --workers 8 \
  --model submission/sac_ma.zip \
  --second submission/sac_ma_second.zip \
  --order \
  --out leaderboard_ma_seed_43.csv
```

The option `--workers` sets the number of parallel processes and
`--episodes` the number of episodes. On our server, 1,000 episodes
take about four hours with 42 processes.


### Submitted results

The results in `submission/leaderboard_ma.csv` were generated on a Linux
server using 40 parallel processes. Each row represents one flight.

| Metric | Result |
| --- | ---: |
| Goal completion (%) | 99.94 |
| Loss-of-separation events | 0.000 |
| Loss-of-separation time (s) | 0.000 |
| Restricted area entries | 0.006 |
| Restricted area time (s) | 0.876 |
| Sector exits | 0.000 |
| Time outside sector (s) | 0.000 |
| Flight time (s) | 960.3 |
| Clean flights (%) | 99.48 |

All values are means per flight over the 10,000 flights.

A flight is clean if it reaches its goal without losing separation,
entering a restricted area, or leaving the sector.

Individual flights may differ between machines. Small numerical
differences can change a safety-filter decision and affect the rest
of the flight. We repeated the final primary-policy training stage
and evaluation on the same server and obtained identical results
for every flight.

### Identical flights on another machine

The differences between machines come from the instruction set of the
processor. Our server has Intel Xeon E5-2699 v4 processors, which
support AVX2 but not AVX-512. A processor with AVX-512 adds the same
numbers in other groups, so the sums are rounded differently in their
last digits. To reproduce our flights on such a machine, limit the
numerical libraries to AVX2 by setting these variables before either
evaluation command.

```bash
export XLA_FLAGS=--xla_cpu_max_isa=AVX2
export ATEN_CPU_CAPABILITY=avx2
export MKL_ENABLE_INSTRUCTIONS=AVX2
export ONEDNN_MAX_CPU_ISA=AVX2
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR"
```

We tested this after the submission on six episodes of seed 42
(0, 1, 658, 785, 817 and 822) on an Intel Xeon machine with AVX-512.
Without the variables, 11 of the 60 flights had the same flight time
as in `submission/leaderboard_ma.csv`. With them, 58 of the 60 flights
were identical in all eight metrics, and the other two differed by
1 and 5 seconds in flight time. We have not tested AMD or ARM
processors. The variables are not needed to run the code. They only
make the flights comparable with our table.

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

## Parameters
| Component | Parameter | Value |
| --- | --- | ---: |
| Time | Simulation step | 1 s |
| Time | Steps between decisions, $\Delta$ | 30 |
| Time | Difference between the first decision steps $\tau^i$ of successive aircraft | 3 |
| Action | Largest heading adjustment by $u_k^{i,\psi}$, relative to the bearing to the next route point | 30 deg |
| Action | Airspeed range of $v_t^i$ | 68.1 to 165.6 m/s |
| Action | Largest acceleration and deceleration | 0.86 m/s^2 |
| Safety filter | Prediction horizon, $T_h$ | 220 s |
| Safety filter | Longest switch time of a candidate trajectory | 300 s |
| Safety filter | Bank angle of the backup maneuver (sets the maximum turn rate) | 25 deg |
| Reward | Weight of lost progress, $c_s$ | 0.01 |
| Reward | Penalty $V_t^i$ per step of loss of separation, restricted-area entry or sector exit | 1 |
| Reward | Penalty for reaching the time limit in training, $c_T$ | 10 |
| Reward | Distance flown in one step at maximum airspeed, $d_{\max}$ | 165.6 m |
| Reward | Bounds of the clipped lost progress $\bar\ell_t^{\,j}$ of a blocked aircraft | [0, 2] |
| SAC | Replay buffer size | 300,000 |
| SAC | Batch size | 256 |
| SAC | Learning rate | 3e-4 |
| SAC | Initial entropy coefficient | 0.1 |
| SAC | Target entropy | -1 |
| SAC | Discount factor per decision, $\gamma$ | 0.99 |
| SAC | Target critic update rate | 0.005 |
| SAC | Hidden layers of actor and critics | 2 x 256 |
| SAC | Encoder width and attention heads | 64, 4 |
| Training | Probability that an episode flies an earlier, slow scenario again | 0.5 |
| Training | Probability that an aircraft flies a randomly chosen candidate route | 0.5 |
| Training | Probability that an episode uses a randomly drawn order of precedence | 0.5 |
| Training | Probability that a new scenario has long routes (mean route time above 1,100 s) | 0.5 |