# Connect Four: Self-Play CNN-DQN with Tactical Decision Layer

**Authors:** Vedansh Panwar (`23SCSE1180112`) & Aditya Upadhyay (`23SCSE1180493`)  
**Department:** B.Tech CSE, Galgotias University  
**Project Repository:** [https://github.com/Vedansh1126/Self-Play_DQN_Project](https://github.com/Vedansh1126/Self-Play_DQN_Project)  
**Base Repository:** Built upon [egrund/Self-Play_DQN_Project](https://github.com/egrund/Self-Play_DQN_Project) (Eosandra Grund & Hanna Kirsch, WS22/23)

---

## Project Overview

This project improves a pre-trained **Self-Play Convolutional Deep Q-Network (CNN-DQN)** Connect Four agent by introducing a deterministic **1-Ply Tactical Decision Layer** (`TacticalDQNAgent`).

While a CNN-DQN learns strong positional strategy through self-play, statistical value approximation still causes occasional **1-step tactical blindness**—missing immediate wins or failing to block an opponent's winning move. To solve this without retraining the neural network, `TacticalDQNAgent` wraps the trained `DQNAgent` and evaluates every turn in three prioritized steps:

1. **Immediate Win (1-Ply Offensive Check):** If any legal column completes 4-in-a-row for the agent, select it immediately.
2. **Immediate Block (1-Ply Defensive Check):** Otherwise, if the opponent can win on their next turn, block that column immediately.
3. **CNN-DQN Policy Fallback:** If neither condition applies, use the trained CNN-DQN's Q-values with **boolean column masking** (`available_actions_bool`) to select the highest-scoring legal move.

Both **Original DQN** and **Tactical DQN** share the exact same pre-trained CNN weights (`agent_ConnectFour_tanh`, checkpoint `400`) for a controlled A/B comparison.

---

## Key Results (Controlled Evaluation: 1,000 Games per Opponent)

All matchups were evaluated with a fixed seed (`42`) and strictly balanced turn order (**500 First-Player + 500 Second-Player** games per opponent):

| Opponent (`N=1,000`) | Agent | Win / Draw / Loss | Non-Loss Rate | Mean Reward (±95% CI) | Missed Win-1 / Block-1 | *p*-value (Loss Diff) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **RandomAgent** | Original DQN | 99.1% / 0.0% / 0.9% | 99.1% | 0.982 ± 0.012 | 32.0% / 0.3% | — |
| **RandomAgent** | **Tactical DQN** | **99.8% / 0.0% / 0.2%** | **99.8%** | **0.996 ± 0.006** | **0.0% / 0.0%** | **0.0343** |
| **TacticalRandom (1-ply)** | Original DQN | 86.4% / 2.8% / 10.8% | 89.2% | 0.756 ± 0.039 | 12.2% / 1.1% | — |
| **TacticalRandom (1-ply)** | **Tactical DQN** | **90.0% / 2.8% / 7.2%** | **92.8%** | **0.828 ± 0.033** | **0.0% / 0.0%** | **0.0049** |
| **DQN (ε = 0.25)** | Original DQN | 71.1% / 7.6% / 21.3% | 78.7% | 0.498 ± 0.051 | 13.0% / 1.2% | — |
| **DQN (ε = 0.25)** | **Tactical DQN** | **69.6% / 14.5% / 15.9%** | **84.1%** | **0.537 ± 0.047** | **0.0% / 0.0%** | **0.0019** |
| **DQN (ε = 0.00)** | Original DQN | 50.0% / 0.0% / 50.0% | 50.0% | 0.000 ± 0.062 | 50.0% / 0.0% | — |
| **DQN (ε = 0.00)** | **Tactical DQN** | **50.0% / 50.0% / 0.0%** | **100.0%** | **0.500 ± 0.031** | **0.0% / 0.0%** | **5.30 × 10⁻¹⁴⁷** |

* **Zero Tactical Blunders:** Missed wins-in-1 and blocks-in-1 dropped to **0.00%** across all 4,000 evaluation games.
* **Undefeated Head-to-Head:** Achieved **50.0% Win / 50.0% Draw / 0.0% Loss** against the unmodified CNN-DQN.
* **Negligible Runtime Overhead:** Adds only **0.14–0.19 ms/move** (~0.45 ms → ~0.61 ms per move) while intervening on 13.5%–22.2% of moves.

[selfplaydqn/research_comparison.png]

---

## Software Requirements & Libraries Used

* **Python:** 3.10+ (tested with Python 3.10 in Conda)
* **Core Libraries:**
  * `tensorflow` & `tf_keras` (Deep Q-Network & CNN inference; requires `TF_USE_LEGACY_KERAS=1` on TensorFlow 2.16+ / Keras 3)
  * `numpy` (board tensor manipulation and 1-ply win/block simulation)
  * `gym` (reinforcement learning environment wrapper)
  * `pandas` (experiment aggregation and CSV export)
  * `matplotlib` & `seaborn` (publication-ready comparison plots)

### Environment Setup
```bash
conda create -n connect4 python=3.10 -y
conda activate connect4
pip install -r requirements.txt
pip install tf_keras pandas matplotlib seaborn