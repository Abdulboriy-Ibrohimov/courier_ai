# Testing notes

Tested on the live app by Artyom.

| Map seed | Hazards | A* only | A* + Q-learning |
|---|---|---|---|
| 10002 | 3 | Crashed (8 steps) | Delivered (20 steps) |
| 10004 | 3 | Crashed (10 steps) | Delivered (18 steps) |
| 10006 | 3 | Crashed (6 steps) | Delivered (18 steps) |

Compare both agents (100 maps): 1 hazard A* only 88% delivered / 12% crashed, A* + Q-learning 95% delivered / 0% crashed / 5% timed out; 3 hazards A* only 67% / 33% crashed, A* + Q-learning 94% / 2% crashed / 4% timed out; 6 hazards A* only 48% / 52% crashed, A* + Q-learning 92% / 1% crashed / 7% timed out.

Observations:
- On all three seeds A* only drives straight into traffic, while A* + Q-learning detours around it and delivers.
- Q-learning is safer but slower: it takes 2-4 more steps on average (about 20 vs 18 at 3 hazards, 22.5 vs 18 at 6 hazards), and its failures are mostly timeouts, not crashes.
- The gap grows with traffic: A* only drops from 88% to 48% delivered, Q-learning stays above 90%.
- The 100-map numbers match the README's 500-map results closely.
- Possible bug: after pressing "Compare both agents", the map from the last episode disappears and shows a broken image icon until "Run episode" is pressed again.
- In the comparison chart, "Timed out" is red and "Crashed" is dark blue, while red means traffic on the map; swapping these colors would read more naturally.
- README "Planned" still lists deployment on Streamlit Community Cloud, but the app is already deployed.

Retraining: I downloaded the repo and ran `python train.py` locally. It finished with 187 states, the same as the committed `qtable.json`, and the new Q-table is identical to it, so the results above are reproducible.
