# BlueSky-Gym AI4REAL-NET competition

This repository contains our submissions for the single-agent and multi-agent tracks of the competition. Each folder is complete in itself: it has its own code,
its own trained models, its own result table and its own README.

The report is in [Bluesky_report.pdf](Bluesky_report.pdf).

| Folder | Environment |
| --- | --- |
| `single_agent/` | `CompetitionEnv-v0`: one controlled aircraft and ten scripted aircraft following fixed routes |
| `multi_agent/` | `CompetitionZooEnv`: ten controlled aircraft |

## Results

The results cover the first 1,000 episodes of seed 42, which are 1,000 flights in the single-agent track and 10,000 in the multi-agent track. The table follows the metrics and format of the organisers’ official evaluation script. In the multi-agent track, a loss of separation between two aircraft is counted for both.

| Group | Metric | Single-agent | Multi-agent |
| --- | --- | ---: | ---: |
| **Task** | `waypoint_reached` (%) | 100.000 | 99.940 |
| **Safety** | `intrusion_events` | 0.119 | 0.000 |
| | `intrusion_time` [s] | 4.991 | 0.000 |
| | `restricted_area_events` | 0.003 | 0.006 |
| | `time_in_restricted_area` [s] | 0.579 | 0.876 |
| | `sector_exit_events` | 0.000 | 0.000 |
| | `time_outside_sector` [s] | 0.000 | 0.000 |
| **Efficiency** | `flight_time` [s] | 1003.665 | 960.250 |

In addition, 892 of the 1,000 single-agent flights (89.2%) and 9,948 of the 10,000 multi-agent flights (99.48%) are clean. A flight is clean if it reaches its goal without losing separation, entering a restricted area, or leaving the sector.

## Reproduce the tables

Both folders use the organisers' evaluation script, edited only in its two marked functions.

The commands need the package manager [uv](https://docs.astral.sh/uv/getting-started/installation/). Clone the repository first. The commands for each track then start in the top folder of the repository.

    git clone https://github.com/weichew/safe-rl-bluesky-competition.git
    cd safe-rl-bluesky-competition

    cd single_agent
    uv sync
    uv run python -m scripts.evaluate_competition --env sa

    cd multi_agent
    uv sync
    uv run python -m scripts.evaluate_competition --env ma

The organisers’ evaluation script runs the 1,000 episodes sequentially, taking several hours for the single-agent track and between half a day and a day for the multi-agent track. Each track’s README includes a command to run the same episodes in parallel, along with details of the method, repository files, and training procedure.

For the multi-agent track, [multi_agent/README.md](multi_agent/README.md) also gives the command for other seeds and the settings that reproduce our flights on a machine with a different processor. The parallel command prints the organisers’ metrics table when it ends.

## Example flights

The videos below show episodes from the seed-42 evaluation using the submitted models. Each title describes the selection rule applied to the 1,000 episodes in the corresponding `submission/` results table. Click a title to watch the flight.

The green outline marks the sector boundary, grey areas show restricted areas, and white dots are the goals. Blue lines show the paths flown so far. Each circle shows the 5 NM separation distance around an aircraft and turns red during a loss of separation.

In single-agent videos, the black aircraft is controlled by our policy. The circles surround the ten scripted aircraft, and thin grey lines show their routes. In multi-agent videos, our policies control all ten aircraft, and a thin grey line connects each aircraft to its goal. The final frame gives the episode’s results.

### Single agent

<details open>
<summary><b>Shortest flight time</b> (582 s)</summary>
<br>
<img src="media/single_agent_shortest_flight_time.gif" width="440" alt="Single agent, episode 57">
</details>

<details>
<summary><b>A long flight</b> (2,430 s)</summary>
<br>
<img src="media/single_agent_longest_flight_time.gif" width="440" alt="Single agent, episode 96">
</details>

<details>
<summary><b>Hard case: most intrusion events</b> (3 events)</summary>
<br>
<img src="media/single_agent_most_intrusion_events.gif" width="440" alt="Single agent, episode 444">
</details>

<details>
<summary><b>Hard case: most obstacle entries</b> (2 entries)</summary>
<br>
<img src="media/single_agent_most_obstacle_entries.gif" width="440" alt="Single agent, episode 269">
</details>

### Multi agent

The flight time of a multi-agent episode is the mean over its ten aircraft.

<details open>
<summary><b>Shortest flight time</b> (mean 682 s)</summary>
<br>
<img src="media/multi_agent_shortest_flight_time.gif" width="440" alt="Multi agent, episode 871">
</details>

<details>
<summary><b>Longest flight time</b> (mean 1,896 s)</summary>
<br>
<img src="media/multi_agent_longest_flight_time.gif" width="440" alt="Multi agent, episode 134">
</details>

<details>
<summary><b>Hard case: fewest arrivals</b> (8 of 10 aircraft reach their goal)</summary>
<br>
<img src="media/multi_agent_fewest_arrivals.gif" width="440" alt="Multi agent, episode 658">
</details>

<details>
<summary><b>Hard case: most obstacle entries</b> (5 entries)</summary>
<br>
<img src="media/multi_agent_most_obstacle_entries.gif" width="440" alt="Multi agent, episode 822">
</details>



