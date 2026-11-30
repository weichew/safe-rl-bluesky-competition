# BlueSky-Gym AI4REAL-NET competition

This repository contains our submissions for the single-agent and multi-agent tracks of the competition. Each folder is complete in itself: it has its own code,
its own trained models, its own result table and its own README.

| Folder | Environment | Result on the first 1,000 episodes of seed 42 |
| --- | --- | --- |
| `single_agent/` | `CompetitionEnv-v0`, one aircraft among ten scripted aircraft | 1,000 of 1,000 flights reach the goal, 892 flights clean, 119 intrusion events, 3 obstacle entries, 0 sector exits, mean flight time 1,003.7 s |
| `multi_agent/` | `CompetitionZooEnv`, ten aircraft | 9,994 of 10,000 flights reach the goal, 9,947 flights clean, 0 intrusion events, 65 obstacle entries, 0 sector exits, mean flight time 960.2 s |

A flight is clean if it reaches its goal with no loss of separation, no entry into an obstacle and no exit from the
sector.

## Reproduce the tables

Both folders use the organisers' evaluation script, edited only in its two marked functions.

    cd single_agent
    uv sync
    uv run python -m scripts.evaluate_competition --env sa

    cd multi_agent
    uv sync
    uv run python -m scripts.evaluate_competition --env ma

The organisers' script flies the 1,000 episodes one after another, which takes several hours for the single-agent
folder and between half a day and a day for the multi-agent folder. The README of each folder gives a second command
that flies the same episodes on several processes, and it describes the method, the files and the training.

## Why two folders

The two submissions were developed separately and some of their source files differ. Each folder therefore holds
exactly the code that produced its table.
