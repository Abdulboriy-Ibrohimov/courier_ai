# Courier AI

Live app: https://courier-ai-nf6ucfy9zcetkfla2mmnsa.streamlit.app

A courier agent delivers a package across a 10x10 city grid with walls and moving traffic. It combines A* search (route planning) with Q-learning (reinforcement learning) that learns to avoid traffic. A Streamlit app lets you watch an episode tick by tick and compare the two agents.

Project for CSAI-3210 Introduction to AI, Webster University in Tashkent, Fall 2026.

> Simulation only: maps are generated and traffic moves randomly. This is not a real routing or vehicle-control tool.

## How it works

- **A\* (search and planning):** finds the shortest path on the wall map and outputs the next move and the remaining distance. It ignores traffic.
- **Q-learning (reinforcement learning):** sees A*'s suggested move plus whether each of the four moves is free, blocked or next to traffic, and learns which move to take. A*'s output is part of its state and of its reward (+0.3 for each step the A* distance drops; +10 delivered, -10 crash, -0.1 per step).

## Files

- `env.py` - grid environment, A* search, and the state the agent sees.
- `agents.py` - the two policies, episode recording for the app, and evaluation.
- `train.py` - trains Q-learning (20,000 episodes, about 2 minutes) and writes `qtable.json`.
- `qtable.json` - the trained Q-table, so the app starts without training.
- `app.py` - the Streamlit app.
- `exp.py` - the original prototype experiment (random agent, A*-only, Q-learning).

## Run

    pip install -r requirements.txt
    streamlit run app.py

To retrain: `python train.py`.

## Results (500 unseen maps, seeds 10000-10499; trained on 3 hazards)

| Hazards | A* only delivered | A* + Q-learning delivered | A* only crashed | A* + Q-learning crashed |
|---|---|---|---|---|
| 1 | 87.6% | 93.6% | 12.4% | 0.4% |
| 2 | 78.6% | 94.2% | 21.4% | 0.2% |
| 3 | 66.0% | 94.2% | 34.0% | 1.0% |
| 4 | 60.0% | 93.0% | 40.0% | 1.2% |
| 5 | 48.0% | 93.4% | 52.0% | 1.2% |
| 6 | 45.4% | 91.0% | 54.6% | 3.0% |

The remaining Q-learning failures are mostly timeouts (about 5-6%): the agent sometimes avoids traffic so cautiously that it does not reach the depot within 60 ticks.

## Planned

Larger grids, hazards that chase the courier, a stronger baseline (A* that treats cells next to traffic as walls and replans), and deployment on Streamlit Community Cloud.

## Team

- **Abdulboriy Ibrohimov**
- **Artyom Rafikov** - tester. I ran the live app on seeds 10002, 10004 and 10006 and the 100-map comparison at 1, 3 and 6 hazards, retrained the Q-table with `python train.py` to check the results are reproducible, and wrote down what I found (including a few bugs) in [TESTING.md](TESTING.md).
