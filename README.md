# BlueSky-Gym AI4REAL-NET competition

This repository contains our submissions for the single-agent and multi-agent tracks of the competition. Each folder is complete in itself: it has its own code,
its own trained models, its own result table and its own README.

The report is in [Bluesky_report.pdf](Bluesky_report.pdf).

| Folder | Environment |
| --- | --- |
| `single_agent/` | `CompetitionEnv-v0`: one controlled aircraft and ten scripted aircraft following fixed routes |
| `multi_agent/` | `CompetitionZooEnv`: ten controlled aircraft |

## Results in the organisers’ metrics

Results cover the first 1,000 episodes of seed 42, which are 1,000 flights in the single-agent track and 10,000 flights in the multi-agent track. Values below are averages per flight, with the total over all flights in brackets. In the multi-agent track, a loss of separation between two aircraft is recorded for both.

| Group | Measure | Single-agent | Multi-agent |
| --- | --- | ---: | ---: |
| Task | Goal completion | 100% (1,000/1,000) | 99.94% (9,994/10,000) |
| Safety | Loss-of-separation events (&lt; 5 NM) | 0.119 (119) | 0 (0) |
| Safety | Time in loss of separation | 4.99 s (4,991 s) | 0 s (0 s) |
| Safety | Restricted-area entries | 0.003 (3) | 0.0063 (63) |
| Safety | Time inside restricted areas | 0.58 s (579 s) | 0.88 s (8,759 s) |
| Safety | Sector exits | 0 (0) | 0 (0) |
| Safety | Time outside the sector | 0 s (0 s) | 0 s (0 s) |
| Efficiency | Flight time | 1,003.7 s | 960.3 s |
| Overall | Clean flights | 89.2% (892/1,000) | 99.48% (9,948/10,000) |

*A flight is clean if it reaches its goal without losing separation, entering a restricted area, or leaving the sector.


## Reproduce the tables

Both folders use the organisers' evaluation script, edited only in its two marked functions.

    cd single_agent
    uv sync
    uv run python -m scripts.evaluate_competition --env sa

    cd multi_agent
    uv sync
    uv run python -m scripts.evaluate_competition --env ma

The organisers’ evaluation script runs the 1,000 episodes sequentially, taking several hours for the single-agent track and between half a day and a day for the multi-agent track. Each track’s README includes a command to run the same episodes in parallel, along with details of the method, repository files, and training procedure.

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



