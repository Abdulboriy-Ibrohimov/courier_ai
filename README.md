# Courier AI

Live app: https://courier-ai-nf6ucfy9zcetkfla2mmnsa.streamlit.app

Watch a courier cross a 10x10 city grid with walls and moving traffic. The Streamlit app lets you replay each delivery tick by tick and compare three agents on the same maps.

Project for CSAI-3210 Introduction to AI, Webster University in Tashkent, Fall 2026.

> Simulation only: maps are generated and traffic moves randomly. This is not a real routing or vehicle-control tool.

**Update:** A* is now a real traffic-aware A*, and the old behaviour is a separate shortest-path (BFS) agent. See [A_STAR_UPDATE.md](A_STAR_UPDATE.md).

## How it works

All three agents choose a move each tick. The courier moves first, then traffic moves randomly. A collision ends the run, and the courier has 60 ticks to reach the depot.

- **Shortest path (BFS)** uses uninformed breadth-first search. Each tick it explores the wall map one layer at a time and follows a route with the fewest steps, ignoring traffic.
- **A\* (traffic-aware)** replans each tick using informed best-first search. It ranks cells by `g(n) + h(n)`. The cost so far, `g(n)`, adds 1 per step plus 10 for entering a traffic cell or 5 for entering an orthogonally adjacent cell. Only the largest penalty applies. The heuristic `h(n)` is Manhattan distance to the depot. It never overestimates the remaining cost because each step costs at least 1. If planning fails, the agent falls back to BFS.
- **A\* + Q-learning** uses the next move from a shortest-path route as a hint. The original unit-cost A* supplies that hint using walls alone. The Q-table combines it with the status of each of the four moves (clear, blocked, or on or beside traffic). The agent takes the highest-valued move and follows the hint for missing states or when all four values are equal.

## Files

- `env.py` - grid environment, BFS, A* search, and the state the agent sees.
- `agents.py` - the three policies, episode recording for the app, and evaluation.
- `train.py` - trains Q-learning (20,000 episodes, about 2 minutes) and writes `qtable.json`.
- `qtable.json` - the trained Q-table, so the app starts without training.
- `app.py` - the Streamlit app.
- `exp.py` - the original prototype experiment (random agent, A*-only, Q-learning).

## Run

    pip install -r requirements.txt
    streamlit run app.py

To retrain: `python train.py`.

## Results on 500 maps

Each row uses seeds 10000-10499. All 500 maps were unseen during Q-learning training, which used three hazards. We tested 16 A* penalty pairs on the first 100 of these seeds with three hazards, so those maps also contributed to tuning.

| Hazards | BFS delivered | BFS crashed | Traffic-aware A* delivered | Traffic-aware A* crashed | A* + Q-learning delivered | A* + Q-learning crashed |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 87.6% | 12.4% | 99.2% | 0.8% | 93.6% | 0.4% |
| 2 | 78.6% | 21.4% | 96.8% | 3.2% | 94.2% | 0.2% |
| 3 | 66.0% | 34.0% | 96.2% | 3.8% | 94.2% | 1.0% |
| 4 | 60.0% | 40.0% | 93.8% | 6.2% | 93.0% | 1.2% |
| 5 | 48.0% | 52.0% | 89.2% | 10.8% | 93.4% | 1.2% |
| 6 | 45.4% | 54.6% | 89.8% | 10.2% | 91.0% | 3.0% |

With three hazards, traffic-aware A* reduced crashes from 34.0% to 3.8% compared with BFS. Q-learning crashed least at every hazard count and delivered most often with five or six hazards. Any percentage left after deliveries and crashes represents timeouts.

## Planned

Larger grids and hazards that chase the courier.

## Team

- **Abdulboriy Ibrohimov**
- **Artyom Rafikov** - tester. I ran the live app on seeds 10002, 10004 and 10006 and the 100-map comparison at 1, 3 and 6 hazards, retrained the Q-table with `python train.py` to check the results are reproducible, and wrote down what I found (including a few bugs) in [TESTING.md](TESTING.md).
