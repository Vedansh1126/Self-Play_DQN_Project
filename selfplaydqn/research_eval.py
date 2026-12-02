import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import time
import math
import random as rnd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from envs.envwrapper2 import SelfPLayWrapper
from envs.keras_gym_env import ConnectFourEnv
from agentmodule.agent import DQNAgent, TacticalDQNAgent, RandomAgent, Agent, find_tactical_moves

SEED = 42
np.random.seed(SEED)
rnd.seed(SEED)
tf.random.set_seed(SEED)


class TacticalRandomAgent(Agent):
    """1-ply heuristic opponent: takes win-in-1 or block-in-1, else random legal move."""
    def select_action_epsilon_greedy(self, epsilon, observations, available_actions, available_actions_bool, unavailable=False):
        actions = []
        for i in range(len(observations)):
            obs_np = np.asarray(observations[i])
            mask_np = np.asarray(available_actions_bool[i], dtype=bool)
            win_cols, blk_cols = find_tactical_moves(obs_np, mask_np)
            if win_cols:
                actions.append(win_cols[0])
            elif blk_cols:
                actions.append(blk_cols[0])
            else:
                actions.append(int(np.random.choice(available_actions[i])))
        return np.array(actions)


def two_prop_p_value(k1, n1, k2, n2):
    """Two-sided two-proportion z-test p-value."""
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(1e-12, p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
    z = (k1 / n1 - k2 / n2) / se
    return math.erfc(abs(z) / math.sqrt(2.0))


def run_eval(agent, opponent, n_games=1000, opp_eps=0.0):
    env = SelfPLayWrapper(ConnectFourEnv, opponent, opp_eps)
    rewards = []
    wins = draws = losses = 0
    first_wins = first_games = second_wins = second_games = 0
    win_opps = missed_wins = block_opps = missed_blocks = 0
    overrides = total_moves = 0
    total_time = 0.0
    select_fn = getattr(agent, "select_action_epsilon_greedy")

    for g in range(n_games):
        agent_first = (g % 2 == 0)
        obs = env.reset() if agent_first else env.opponent_starts()
        if agent_first:
            first_games += 1
        else:
            second_games += 1

        done = False
        while not done:
            obs_np = obs.numpy()
            mask_np = env.available_actions_mask
            win_cols, blk_cols = find_tactical_moves(obs_np, mask_np)

            t0 = time.perf_counter()
            action = int(select_fn(0.0, np.expand_dims(obs_np, axis=0), [env.available_actions], [mask_np], unavailable=False)[0])
            total_time += (time.perf_counter() - t0)
            total_moves += 1

            if isinstance(agent, TacticalDQNAgent) and agent.last_tactical_flags:
                if agent.last_tactical_flags[0] in ("win", "block"):
                    overrides += 1

            if win_cols:
                win_opps += 1
                if action not in win_cols:
                    missed_wins += 1
            elif blk_cols:
                block_opps += 1
                if action not in blk_cols:
                    missed_blocks += 1

            obs, reward, done = env.step(action, unavailable_in=False)

        r = float(reward)
        rewards.append(r)
        if r > 0.5:
            wins += 1
            if agent_first:
                first_wins += 1
            else:
                second_wins += 1
        elif r < -0.5:
            losses += 1
        else:
            draws += 1

    mean_r = float(np.mean(rewards))
    ci95 = 1.96 * float(np.std(rewards, ddof=1)) / math.sqrt(n_games)
    return {
        "n_games": n_games,
        "wins": wins, "draws": draws, "losses": losses,
        "win_pct": 100.0 * wins / n_games,
        "draw_pct": 100.0 * draws / n_games,
        "loss_pct": 100.0 * losses / n_games,
        "non_loss_pct": 100.0 * (wins + draws) / n_games,
        "first_win_pct": 100.0 * first_wins / max(1, first_games),
        "second_win_pct": 100.0 * second_wins / max(1, second_games),
        "mean_reward": mean_r,
        "ci95": ci95,
        "missed_win_pct": 100.0 * missed_wins / max(1, win_opps),
        "missed_block_pct": 100.0 * missed_blocks / max(1, block_opps),
        "override_pct": 100.0 * overrides / max(1, total_moves),
        "ms_per_move": 1000.0 * total_time / max(1, total_moves),
    }


best_model_path = "model/agent_ConnectFour_tanh/20230328-094318/best1"
env = SelfPLayWrapper(ConnectFourEnv)
original_dqn = DQNAgent(
    env, buffer=None, batch=1, model_path=best_model_path,
    conv_kernel=[4, 4], filters=128, hidden_units=[64, 64], output_activation=tf.nn.tanh
)
original_dqn.load_models(400)
tactical_dqn = TacticalDQNAgent(base_agent=original_dqn)

opponents = [
    ("RandomAgent", RandomAgent(), 0.0),
    ("TacticalRandom (1-ply)", TacticalRandomAgent(), 0.0),
    ("DQN (eps=0.25)", original_dqn, 0.25),
    ("DQN (eps=0.00)", original_dqn, 0.00),
]

N_GAMES = 1000
rows = []
print(f"Running controlled evaluation ({N_GAMES} games per matchup)...")

for opp_name, opp_agent, opp_eps in opponents:
    res_orig = run_eval(original_dqn, opp_agent, N_GAMES, opp_eps)
    res_tact = run_eval(tactical_dqn, opp_agent, N_GAMES, opp_eps)
    p_loss = two_prop_p_value(res_orig["losses"], N_GAMES, res_tact["losses"], N_GAMES)

    for model_name, res in [("Original DQN", res_orig), ("Tactical DQN", res_tact)]:
        res["opponent"] = opp_name
        res["agent"] = model_name
        res["p_value_loss_diff"] = p_loss if model_name == "Tactical DQN" else np.nan
        rows.append(res)

df = pd.DataFrame(rows)
cols = [
    "opponent", "agent", "win_pct", "draw_pct", "loss_pct", "non_loss_pct",
    "mean_reward", "ci95", "first_win_pct", "second_win_pct",
    "missed_win_pct", "missed_block_pct", "override_pct", "ms_per_move", "p_value_loss_diff"
]
df = df[cols]
df.to_csv("research_results.csv", index=False)
print("\n=== RESEARCH EVALUATION SUMMARY ===")
print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# 2x2 Publication Figure
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
opp_labels = [o[0] for o in opponents]
x = np.arange(len(opp_labels))
w = 0.35

orig_df = df[df["agent"] == "Original DQN"].reset_index(drop=True)
tact_df = df[df["agent"] == "Tactical DQN"].reset_index(drop=True)

# 1. Non-Loss Rate (Win + Draw %)
b1 = axes[0, 0].bar(x - w/2, orig_df["non_loss_pct"], w, label="Original DQN", color="#4C72B0")
b2 = axes[0, 0].bar(x + w/2, tact_df["non_loss_pct"], w, label="Tactical DQN", color="#55A868")
axes[0, 0].bar_label(b1, fmt="%.1f%%", fontsize=8, padding=2)
axes[0, 0].bar_label(b2, fmt="%.1f%%", fontsize=8, padding=2)
axes[0, 0].set_title("A. Non-Loss Rate (Win + Draw %)")
axes[0, 0].set_xticks(x)
axes[0, 0].set_xticklabels(opp_labels, rotation=15, ha="right")
axes[0, 0].set_ylim(0, 122)
axes[0, 0].set_ylabel("Percentage (%)")
axes[0, 0].legend()
axes[0, 0].grid(axis="y", linestyle="--", alpha=0.5)

# 2. Mean Reward (+1 / 0 / -1) with 95% CI
axes[0, 1].bar(x - w/2, orig_df["mean_reward"], w, yerr=orig_df["ci95"], capsize=4, label="Original DQN", color="#4C72B0")
axes[0, 1].bar(x + w/2, tact_df["mean_reward"], w, yerr=tact_df["ci95"], capsize=4, label="Tactical DQN", color="#55A868")
axes[0, 1].set_title("B. Mean Episode Reward (±95% CI)")
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(opp_labels, rotation=15, ha="right")
axes[0, 1].set_ylabel("Mean Reward")
axes[0, 1].axhline(0, color="black", linewidth=0.8)
axes[0, 1].legend()
axes[0, 1].grid(axis="y", linestyle="--", alpha=0.5)

# 3. 1-Ply Tactical Mistake Rate (%)
w4 = 0.2
m1 = axes[1, 0].bar(x - 1.5*w4, orig_df["missed_win_pct"], w4, label="Original: Missed Win-1", color="#C44E52")
m2 = axes[1, 0].bar(x - 0.5*w4, orig_df["missed_block_pct"], w4, label="Original: Missed Block-1", color="#DD8452")
m3 = axes[1, 0].bar(x + 0.5*w4, tact_df["missed_win_pct"], w4, label="Tactical: Missed Win-1", color="#55A868")
m4 = axes[1, 0].bar(x + 1.5*w4, tact_df["missed_block_pct"], w4, label="Tactical: Missed Block-1", color="#8172B3")
axes[1, 0].bar_label(m1, fmt="%.1f", fontsize=7, padding=2)
axes[1, 0].bar_label(m2, fmt="%.1f", fontsize=7, padding=2)
axes[1, 0].set_title("C. 1-Ply Tactical Mistake Rate (%)")
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(opp_labels, rotation=15, ha="right")
axes[1, 0].set_ylabel("Mistake Rate (%)")
axes[1, 0].legend(fontsize=8)
axes[1, 0].grid(axis="y", linestyle="--", alpha=0.5)

# 4. Inference Latency (ms/move) & Override Rate (%)
l1 = axes[1, 1].bar(x - w/2, orig_df["ms_per_move"], w, label="Original DQN (ms/move)", color="#4C72B0")
l2 = axes[1, 1].bar(x + w/2, tact_df["ms_per_move"], w, label="Tactical DQN (ms/move)", color="#55A868")
axes[1, 1].bar_label(l1, fmt="%.2f", fontsize=8, padding=2)
axes[1, 1].bar_label(l2, fmt="%.2f", fontsize=8, padding=2)
axes[1, 1].set_title("D. Inference Latency (ms/move)")
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(opp_labels, rotation=15, ha="right")
axes[1, 1].set_ylabel("Milliseconds per Move")
axes[1, 1].set_ylim(0, 0.80)
axes[1, 1].legend()
axes[1, 1].grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("research_comparison.png", dpi=300)
print("\nSaved: research_results.csv and research_comparison.png")
