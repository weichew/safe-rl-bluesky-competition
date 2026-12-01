# Single-agent submission for the BlueSky-Gym AI4REAL-NET competition

This folder holds the code, the trained models and the result table of our submission for the
single-agent environment (`CompetitionEnv-v0`, one aircraft). 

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

    uv sync

## Reproduce the results

The submitted model is included at `submission/sac_sa.zip`, so you can
evaluate it directly. Both commands below run the first 1,000 episodes
of seed 42.

### Sequential evaluation

This uses the organisers’ script with our environment and policy added
to its two designated functions. It runs one episode at a time and
takes several hours.

```bash
uv run python -m scripts.evaluate_competition --env sa
```

### Parallel evaluation

This runs the same episodes using 8 parallel processes and takes about
one hour on a MacBook Air M4.

```bash
uv run python -m scripts.evaluate_sac_choice \
  --workers 8 --out leaderboard_sa.csv
```

### Submitted results

The results in `submission/leaderboard_sa.csv` were generated with the
parallel command on a MacBook Air M4.

| Metric | Result |
| --- | ---: |
| Goal completion (%) | 100.00 |
| Loss-of-separation events | 0.119 |
| Loss-of-separation time (s) | 4.991 |
| Restricted area entries | 0.003 |
| Restricted area time (s) | 0.579 |
| Sector exits | 0.000 |
| Time outside sector (s) | 0.000 |
| Flight time (s) | 1,003.7 |
| Clean flights (%) | 89.20 |

All values are means per flight over the 1,000 flights.

Individual flights may differ slightly between machines, which can
also affect the totals.

## Training

To train a model from scratch with the same settings as our submission,
run

```bash
uv run python -m scripts.train_sac 100000 8 zero
```

This trains for 100,000 decisions using 8 parallel processes and saves
the model to `results/sac_zero.zip`. Our run took about 11 hours on a
MacBook Air M4 CPU.

Results vary between training runs. An earlier run with the same
number of decisions achieved 891 clean flights and 119
loss-of-separation events.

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