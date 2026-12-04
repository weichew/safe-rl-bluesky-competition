# Multi-agent submission for the BlueSky-Gym AI4REAL-NET competition

This folder contains the code, trained models, and evaluation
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

Make sure you have Python 3.11 or later and [uv](https://docs.astral.sh/uv/getting-started/installation/) installed before getting started.

Clone the repository, navigate to the `multi_agent/` folder, and set up the environment by running:

```
git clone https://github.com/weichew/safe-rl-bluesky-competition.git
cd safe-rl-bluesky-competition/multi_agent
uv sync
```

This will install all the required dependencies, including the competition version of `bluesky-gym` pinned to the commit specified in `uv.lock`.

Make sure you are in the `multi_agent/` folder when running any of the commands in the following sections.

## Reproduce the results

Both submitted models are available in the `submission/` folder:

- `submission/sac_ma.zip` contains the primary policy and its critics.
- `submission/sac_ma_second.zip` contains the secondary policy, which is responsible for decision-making when an aircraft is held up.

The two models work together during each flight. Both evaluation commands below automatically load the models, so no additional configuration is needed.

Each command evaluates the first 1,000 episodes using seed 42, covering a total of 10,000 flights.

### Sequential evaluation

To evaluate our method using the official evaluation script, run the command below. Episodes are evaluated one at a time, and the full evaluation takes approximately 12–24 hours, depending on your machine.

```
uv run python -m scripts.evaluate_competition --env ma
```

For a quick test, you can run just 20 episodes:

```
uv run python -m scripts.evaluate_competition --env ma --episodes 20
```

### Parallel evaluation

> [!TIP]
> We highly recommend using parallel evaluation.
> It evaluates the same 1,000 episodes as the sequential version,
> but runs multiple episodes simultaneously to reduce the evaluation time.

```bash
uv run python -m scripts.evaluate_leaderboard_multi_agent \
  --workers 8 \
  --out leaderboard_ma.csv
```

Adjust `--workers` according to your machine's available CPU resources.
On our 44-core server, the full evaluation takes approximately four
hours using 42 parallel processes.

> [!NOTE]
> The script uses seed 42 by default, which is the official competition
> evaluation seed. To evaluate a different seed, use the `--seed` option
> as described in the "Other seeds" section below.

Once the evaluation is complete, the results are automatically
displayed in the same format as the official evaluation, along with
the total number of clean flights.

The script also saves the results to a CSV file, with one row per
flight, including the episode number, aircraft callsign, and scenario
hash.

> [!IMPORTANT]
> Both evaluation scripts use the same scenario sequence and
> evaluation metrics. We verified that they produce identical results.

### Other seeds

To evaluate the models using a different seed, simply specify the `--seed` option. For example, the following command evaluates the first 1,000 episodes using seed 43.

```
uv run python -m scripts.evaluate_leaderboard_multi_agent \
  --seed 43 \
  --workers 8 \
  --out leaderboard_ma_seed_43.csv
```

You can adjust `--workers` to control the number of parallel processes and `--episodes` to specify how many episodes to evaluate.

By default, the script runs 1,000 episodes.


### Submitted results

Our submitted results are available in `submission/leaderboard_ma.csv`. The evaluation was performed on a Linux server using 40 parallel processes, with each row in the CSV file representing an individual flight.

| Group | Metric | Mean | Std |
| --- | --- | ---: | ---: |
| **Task** | `waypoint_reached` (%) | 99.940 | 2.449 |
| **Safety** | `intrusion_events` | 0.000 | 0.000 |
| | `intrusion_time` [s] | 0.000 | 0.000 |
| | `restricted_area_events` | 0.006 | 0.100 |
| | `time_in_restricted_area` [s] | 0.876 | 16.538 |
| | `sector_exit_events` | 0.000 | 0.000 |
| | `time_outside_sector` [s] | 0.000 | 0.000 |
| **Efficiency** | `flight_time` [s] | 960.250 | 321.261 |

Clean flights: 9,948 out of 10,000 (99.48%)

The table gives the mean and the standard deviation per flight over the 10,000 flights. A flight is considered clean if it successfully reaches its goal without losing separation, entering a restricted area, or leaving the sector.

#### Results on seed 43

We also evaluated the submitted models on seed 43. 

| Group | Metric | Mean | Std |
| --- | --- | ---: | ---: |
| **Task** | `waypoint_reached` (%) | 99.750 | 4.994 |
| **Safety** | `intrusion_events` | 0.000 | 0.000 |
| | `intrusion_time` [s] | 0.000 | 0.000 |
| | `restricted_area_events` | 0.005 | 0.096 |
| | `time_in_restricted_area` [s] | 0.921 | 20.096 |
| | `sector_exit_events` | 0.000 | 0.000 |
| | `time_outside_sector` [s] | 0.000 | 0.000 |
| **Efficiency** | `flight_time` [s] | 981.467 | 349.251 |

Clean flights: 9,944 out of 10,000 (99.44%)

> [!NOTE]
> Individual flight outcomes may vary slightly across machines due to
> differences in floating-point rounding.

Our evaluation server uses Intel Xeon E5-2699 v4 processors with AVX2
support. Different CPU instruction sets may affect the precision of
floating-point summations.

## Training

Both policies are trained using experience collected from all ten aircraft. We first train the primary policy and then keep it fixed while training the secondary policy to handle aircraft that are held up.

The submitted policies were trained using 40 parallel simulators on a workstation equipped with an NVIDIA Quadro RTX 4000 GPU. In the final training stage, each policy was trained for 60,000 decisions.

### Train the primary policy

To train a new primary policy for 60,000 decisions using 40 parallel processes, run:

```
uv run python -m scripts.train_sac_multi_agent \
  60000 40 longroutes name=sac_ma
```

The trained model is saved to `results/sac_ma.zip`.

The `longroutes` option increases the proportion of scenarios involving longer flight routes during training.

### Train the secondary policy

Once the primary policy has been trained, run the following command to train the secondary policy for 60,000 decisions while keeping the primary policy fixed.

```
uv run python -m scripts.train_second_policy_multi_agent \
  60000 40 \
  kept=results/sac_ma.zip \
  name=sac_ma_second
```

The trained secondary model is saved to `results/multi/sac_ma_second.zip`.

> These commands show how to train new models from scratch. Performance may vary depending on the training history and may not exactly match that of the submitted models.

## Comparison without the safety filter

To evaluate the submitted primary policy without the safety filter, run the following command. The evaluation uses the same 1,000 episodes, with the policy's proposed actions executed directly.

```
uv run python -m scripts.evaluate_leaderboard_multi_agent \
  --workers 8 \
  --nolayer \
  --out leaderboard_ma_no_layer.csv
```

In this configuration, both the secondary policy and critic-based prioritisation are disabled, as they rely on the safety filter.

Comparing this run with the full submission therefore measures the combined effect of the safety filter, the secondary policy and the critics' order of precedence.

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