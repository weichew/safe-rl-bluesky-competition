# Safe reinforcement learning for BlueSky-Gym: single-agent track

Our entry for the single-agent track (CompetitionEnv-v0) of the AI4REAL-NET competition. The multi-agent entry is in the folder `multi_agent` of this repository.

## Method

A pilot flies the shortest route around the obstacles at full speed. Every 30 s a SAC policy proposes two numbers: a direction offset from the route and a target speed. A safety layer (gatekeeper, Agrawal, Chen and Panagou, IEEE T-RO 2024) accepts the policy's plan only if the plan, followed by a full-rate circle, stays clear of the obstacles, the sector edge and the other aircraft (predicted along their route points) for the next 220 s. Otherwise it keeps its stored plan, flies an escape from a tree of turn sequences, or, when nothing is valid, flies the least bad plan. At evaluation the policy's numbers are used only when every one of its five reward critics rates them above the zero action (the route at full speed).

## Install

    uv sync

## Reproduce our table

    uv run python -m scripts.evaluate_competition --env sa

This is the organisers' evaluation script with our environment and our policy in its two functions. It flies the first 1,000 episodes of seed 42 one after another with the model submission/sac_sa.zip, which takes several hours. The same episodes on several processes, in about one hour:

    uv run python -m scripts.evaluate_sac_choice --workers 8 --out leaderboard_sa.csv

Our table is submission/leaderboard_sa.csv (MacBook Air M4, written by the second command): goal reached in all 1,000 flights, 892 flights clean, 119 intrusion events (100 of them are aircraft already within 5 NM at the first second), 3 obstacle entries, 0 sector exits, mean flight time 1,003.7 s. Single flights can come out differently on another machine, so the totals may differ slightly.

Without the policy (pilot, route and safety layer only):

    uv run python -m scripts.evaluate_zero --workers 8 --out leaderboard_zero.csv

Without the safety layer (pilot, route and policy only; the policy was trained with the layer):

    uv run python -m scripts.evaluate_no_layer --workers 8 --out leaderboard_no_layer.csv

The submitted flights again, with counts of how the decisions were taken (the share of decisions that fly the policy's numbers, and the answers of the safety layer):

    LAYER_LOG=results/layer_use_log.csv uv run python -m scripts.evaluate_layer_use --workers 8 --out results/layer_use.csv

## Training

The submitted model was trained from zero on this code with

    uv run python -m scripts.train_sac 100000 8 zero

(8 processes on a MacBook Air M4, no GPU, about 11 hours; the model is saved as results/sac_zero.zip). A training run does not repeat exactly on another machine. An earlier run of the same length gave 891 clean flights and 120 events.

For comparison, the same policy trained without the safety layer (the model is saved as results/sac_no_layer.zip), and its flights:

    uv run python -m scripts.train_sac_no_layer 100000 8
    SAC_MODEL=results/sac_no_layer.zip uv run python -m scripts.evaluate_no_layer --workers 8 --out leaderboard_no_layer_trained.csv

Compare two tables flight by flight:

    uv run python -m scripts.compare_tables first.csv second.csv
