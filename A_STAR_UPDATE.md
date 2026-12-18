# A* update: from shortest path to real A*

> **In short:** our first "A* only" agent was really a shortest-path search. We split it into an honest **BFS shortest-path** baseline and a **real, traffic-aware A\***. Crashes with 3 hazards fell from **34.0% to 3.8%**.

**Live app:** https://courier-ai-nf6ucfy9zcetkfla2mmnsa.streamlit.app
**Commit:** [`3f40951`](https://github.com/Abdulboriy-Ibrohimov/courier_ai/commit/3f40951)

---

## 1. What was wrong

The old agent ran A* on the wall map only, and every step cost **1**.

With equal step costs, A* finds the same route as any shortest-path search, so its cost function `g(n)` did no real work. The agent walked the shortest route and drove straight into traffic. A* can do much more: it finds the **cheapest** path for any cost function we give it.

## 2. What we changed

The app now has **three agents** that you can run side by side:

| | Agent | Search | Sees traffic? |
|---|---|---|:---:|
| 🟦 | **Shortest path (BFS)** | Uninformed breadth-first search on the wall map. This is the old "A* only" behaviour, under its correct name. | ❌ |
| 🟩 | **A\* (traffic-aware)** | Informed best-first search on `f(n) = g(n) + h(n)`. It replans every tick. | ✅ |
| 🟨 | **A\* + Q-learning** | Learned policy that uses the shortest route as a hint. It is unchanged, with the same Q-table and no retraining. | ✅ |

### How the new A* decides

```
f(n) = g(n) + h(n)

g(n)  cost so far: each step costs 1, plus a penalty
        +10  entering a cell with traffic
        +5   entering a cell next to traffic
       (only the larger penalty applies)

h(n)  Manhattan distance to the depot
```

- **Admissible heuristic:** every step costs at least 1, so Manhattan distance never overestimates the remaining cost. A* therefore returns the cheapest path.
- **Replanning:** traffic moves every tick, so the agent plans a new route every tick from where the courier stands.
- **Tuning:** we tested 16 penalty pairs on 100 maps and kept 10/5.

## 3. Results

These are 500 maps (seeds 10000–10499) with **3 traffic hazards**:

| Agent | Delivered | Crashed | Timed out |
|---|---:|---:|---:|
| Shortest path (BFS) | 66.0% | 🔴 34.0% | 0% |
| **A\* (traffic-aware)** | **96.2%** | 🟢 **3.8%** | 0% |
| A\* + Q-learning | 94.2% | 🟢 1.0% | 4.8% |

Delivery rate as traffic grows:

| Hazards | BFS | A\* (traffic-aware) | A\* + Q-learning |
|:---:|---:|---:|---:|
| 1 | 87.6% | **99.2%** | 93.6% |
| 2 | 78.6% | **96.8%** | 94.2% |
| 3 | 66.0% | **96.2%** | 94.2% |
| 4 | 60.0% | **93.8%** | 93.0% |
| 5 | 48.0% | 89.2% | **93.4%** |
| 6 | 45.4% | 89.8% | **91.0%** |

## 4. What this shows

- **Knowledge in the cost function pays off.** Just by counting traffic in the cost, A* cuts crashes by about 9× compared with BFS.
- **Search and learning do best in different places.** A* delivers most often at low and medium traffic. Q-learning crashes least at every traffic level and does better in heavy traffic (5–6 hazards), although it sometimes times out by being too careful.
- **BFS is now an honest baseline.** It shows what happens when the agent plans only around walls.

> **Note:** the penalties were tuned on the first 100 of the 500 test maps, so those maps are not completely unseen by A*.

## 5. Try it yourself

1. Open the [live app](https://courier-ai-nf6ucfy9zcetkfla2mmnsa.streamlit.app). If it shows "Zzzz", click **"Yes, get this app back up!"** and wait about a minute.
2. Pick a map seed, for example **10002**, keep **3** hazards, and run each agent. BFS crashes, while A* and A* + Q-learning go around the traffic.
3. Press **Compare all agents** to see all three on the same 100 maps.

Code: [`env.py`](env.py) has `bfs`, `astar` and `traffic_cost`. [`agents.py`](agents.py) has `bfs_policy` and `astar_policy`.
