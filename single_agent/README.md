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

[![Model architecture](single_agent/single-agent-framework.png)](single_agent/single-agent-framework.png)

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

| Measure | Result |
| --- | ---: |
| Goals reached | 1,000 / 1,000 |
| Clean flights | 892 |
| Loss-of-separation events | 119 |
| Restricted-area entries | 3 |
| Sector exits | 0 |
| Mean flight time | 1,003.7 s |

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