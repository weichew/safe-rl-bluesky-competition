# Single-agent submission for the BlueSky-Gym AI4REAL-NET competition

This folder contains the code, the trained model, and evaluation
results for our single-agent submission (`CompetitionEnv-v0`, one
controlled aircraft).

## Method

Our method has three components.

1. A route planner provides a reference route to the goal waypoint.
2. A learned policy proposes a residual action that adjusts the heading
   and speed used to follow this route.
3. A safety filter checks the proposal and selects a trajectory to execute.

During evaluation, the residual action is selected only if all five
critics rate it above the zero action, which requests flight along the
route at maximum speed. Otherwise, the zero action is selected. In both
cases, the selected action passes through the safety filter.

## Model architecture

[![Model architecture](../media/single-agent-framework.png)](../media/single-agent-framework.png)


## Install

Make sure you have Python 3.11 or later and [uv](https://docs.astral.sh/uv/getting-started/installation/) installed before getting started.

Clone the repository, navigate to the `single_agent/` folder, and set up the environment by running:

```
git clone https://github.com/weichew/safe-rl-bluesky-competition.git
cd safe-rl-bluesky-competition/single_agent
uv sync
```

This will install all the required dependencies, including the competition version of `bluesky-gym` pinned to the commit specified in `uv.lock`.

Make sure you are in the `single_agent/` folder when running any of the commands in the following sections.

## Reproduce the results

The submitted model is available at `submission/sac_sa.zip`. It contains the policy and its five critics. Both evaluation commands below automatically load the model, so no additional configuration is needed.

Each command evaluates the first 1,000 episodes using seed 42, covering a total of 1,000 flights.

### Sequential evaluation

To evaluate our method using the official evaluation script, run the command below. Episodes are evaluated one at a time, and the full evaluation takes several hours, depending on your machine.

```
uv run python -m scripts.evaluate_competition --env sa
```

For a quick test, you can run just 20 episodes:

```
uv run python -m scripts.evaluate_competition --env sa --episodes 20
```

### Parallel evaluation

> [!TIP]
> We highly recommend using parallel evaluation.
> It evaluates the same 1,000 episodes as the sequential version,
> but runs multiple episodes simultaneously to reduce the evaluation time.

```bash
uv run python -m scripts.evaluate_sac_choice \
  --workers 8 \
  --out leaderboard_sa.csv
```

Adjust `--workers` according to your machine's available CPU resources. On a MacBook Air M4, the full evaluation takes approximately one hour using 8 parallel processes.

> [!NOTE]
> The script uses seed 42 by default, which is the official competition
> evaluation seed.

The script saves the results to a CSV file, with one row per flight, including the episode number, scenario hash, and all official metrics.

> [!IMPORTANT]
> Both evaluation scripts use the same scenario sequence and
> evaluation metrics.

### Submitted results

Our submitted results are available in `submission/leaderboard_sa.csv`. The evaluation was performed with the parallel command on a MacBook Air M4, with each row in the CSV file representing an individual flight.

| Metric                   | Mean     | Std     |
| ------------------------ | -------- | ------- |
| Goal completion rate [%] | 100.000  | 0.000   |
| Flight time [s]          | 1003.665 | 307.411 |
| Intrusion events         | 0.119    | 0.367   |
| Intrusion time [s]       | 4.991    | 18.680  |
| Restricted-area events   | 0.003    | 0.071   |
| Restricted-area time [s] | 0.579    | 13.196  |
| Sector-exit events       | 0.000    | 0.000   |
| Time outside sector [s]  | 0.000    | 0.000   |

Clean flights: 892 out of 1,000 (89.20%)

The table gives the mean and the standard deviation per flight over the 1,000 flights. A flight is considered clean if it successfully reaches its goal without losing separation, entering a restricted area, or leaving the sector.

> [!NOTE]
> Individual flight outcomes may vary slightly across machines due to
> differences in floating-point rounding.

## Training

To train a new model from scratch with the same settings as our submission, run:

```
uv run python -m scripts.train_sac 100000 8 zero
```

This trains the policy for 100,000 decisions using 8 parallel processes. The trained model is saved to `results/sac_zero.zip`. Our training run took approximately 11 hours on a MacBook Air M4 using the CPU only.

> Performance may vary between training runs and may not exactly match that of the submitted model. An earlier run with the same number of decisions achieved 891 clean flights and 119 loss-of-separation events.

## Comparisons without the safety filter

Both comparisons below use the same 1,000 evaluation episodes, keep
the route planner, and execute the policy’s proposals directly.

| Model | Training | Evaluation |
| --- | --- | --- |
| Submitted model | With filter | Without filter |
| Newly trained model | Without filter | Without filter |

### Submitted model evaluated without the filter

This measures the effect of removing the filter during evaluation.

```bash
SAC_MODEL=submission/sac_sa.zip \
uv run python -m scripts.evaluate_no_layer \
  --workers 8 --out leaderboard_no_layer.csv
```

### Model trained and evaluated without the filter

This tests a policy that learns to act without the filter. The remaining
training settings match those of the submitted model.

First, train the model. It is saved to `results/sac_no_layer.zip`.

```bash
uv run python -m scripts.train_sac_no_layer 100000 8
```

Then evaluate it.

```bash
SAC_MODEL=results/sac_no_layer.zip \
uv run python -m scripts.evaluate_no_layer \
  --workers 8 --out leaderboard_no_layer_trained.csv
```

## Parameters
| Component | Parameter | Value |
| --- | --- | ---: |
| Time | Simulation step | 1 s |
| Time | Steps between decisions, $\Delta$ | 30 |
| Action | Largest heading adjustment by $u_k^{\psi}$, relative to the bearing to the next route point | 30 deg |
| Action | Airspeed range of $v_t$ | 68.1 to 165.6 m/s |
| Action | Largest acceleration and deceleration | 0.86 m/s^2 |
| Safety filter | Prediction horizon, $T_h$ | 220 s |
| Safety filter | Longest switch time of a candidate trajectory | 300 s |
| Safety filter | Bank angle of the backup maneuver (sets the maximum turn rate) | 25 deg |
| Reward | Weight of progress, $c_d$ | 0.1 per km |
| Reward | Time cost per step, $c_s$ | 0.01 |
| Reward | Arrival bonus, $c_g$ | 8 |
| Reward | Penalty $V_t$ per step of loss of separation, restricted-area entry or sector exit | 1 |
| Reward | Weight of a filter rejection $F_t$, $c_r$ | 0.02 |
| Reward | Weight of the low-margin penalty $L_t$, $c_m$ | 0.01 |
| Reward | Margin threshold of $L_t$, $m_c$ | 2 km |
| Reward | Penalty for reaching the time limit in training, $c_T$ | 10 |
| SAC | Replay buffer size | 300,000 |
| SAC | Batch size | 256 |
| SAC | Learning rate | 3e-4 |
| SAC | Initial entropy coefficient | 0.1 |
| SAC | Target entropy | -1 |
| SAC | Discount factor per decision, $\gamma$ | 0.99 |
| SAC | Target critic update rate | 0.005 |
| SAC | Hidden layers of actor and critics | 2 x 256 |
| SAC | Encoder width and attention heads | 64, 4 |
| Training | Probability that an episode flies an earlier scenario with a predicted conflict or a violation again | 0.5 |