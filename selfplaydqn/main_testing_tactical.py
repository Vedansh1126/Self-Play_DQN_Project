import numpy as np
import tensorflow as tf
import random as rnd

from envs.envwrapper2 import SelfPLayWrapper
from envs.keras_gym_env import ConnectFourEnv
from agentmodule.agent import DQNAgent, TacticalDQNAgent, RandomAgent
from agentmodule.testing import evaluate_agent_tactics, testing_adapting_dif_epsilon_opponents

SEED = 42
np.random.seed(SEED)
rnd.seed(SEED)
tf.random.set_seed(SEED)

# Load your best Connect Four DQN checkpoint
config_name = "agent_ConnectFour_tanh"
time_string = "20230328-094318"
index = 400
best_model_path = f"model/{config_name}/{time_string}/best1"

env = SelfPLayWrapper(ConnectFourEnv)
original_dqn = DQNAgent(
    env,
    buffer=None,
    batch=1,
    model_path=best_model_path,
    conv_kernel=[4, 4],
    filters=128,
    hidden_units=[64, 64],
    output_activation=tf.nn.tanh,
)
original_dqn.load_models(index)

tactical_dqn = TacticalDQNAgent(base_agent=original_dqn)


def print_summary(label, s, n_games):
    win_rate = 100.0 * s["wins"] / n_games
    draw_rate = 100.0 * s["draws"] / n_games
    loss_rate = 100.0 * s["losses"] / n_games
    first_wr = 100.0 * s["first_wins"] / max(1, s["first_games"])
    second_wr = 100.0 * s["second_wins"] / max(1, s["second_games"])
    miss_win = 100.0 * s["missed_wins"] / max(1, s["win_opps"])
    miss_blk = 100.0 * s["missed_blocks"] / max(1, s["block_opps"])
    avg_plies = s["total_plies"] / n_games

    print(f"\n--- {label} ({n_games} games) ---")
    print(f"Win / Draw / Loss : {win_rate:.1f}% / {draw_rate:.1f}% / {loss_rate:.1f}%")
    print(f"1st / 2nd Win Rate: {first_wr:.1f}% / {second_wr:.1f}%")
    print(f"Missed Win-in-1   : {s['missed_wins']}/{s['win_opps']} ({miss_win:.2f}%)")
    print(f"Missed Block-in-1 : {s['missed_blocks']}/{s['block_opps']} ({miss_blk:.2f}%)")
    print(f"Avg Game Length   : {avg_plies:.1f} plies")


N_GAMES = 500
random_opp = RandomAgent()

# 1. Controlled comparison vs RandomAgent
print_summary("Original DQN vs Random", evaluate_agent_tactics(original_dqn, ConnectFourEnv, random_opp, N_GAMES), N_GAMES)
print_summary("Tactical DQN vs Random", evaluate_agent_tactics(tactical_dqn, ConnectFourEnv, random_opp, N_GAMES), N_GAMES)

# 2. Controlled comparison vs Self-Play DQN (epsilon = 0.25)
print_summary("Original DQN vs DQN (eps=0.25)", evaluate_agent_tactics(original_dqn, ConnectFourEnv, original_dqn, N_GAMES, opponent_epsilon=0.25), N_GAMES)
print_summary("Tactical DQN vs DQN (eps=0.25)", evaluate_agent_tactics(tactical_dqn, ConnectFourEnv, original_dqn, N_GAMES, opponent_epsilon=0.25), N_GAMES)

# 3. Head-to-Head: Tactical DQN vs Original DQN
print_summary("Tactical DQN vs Original DQN (eps=0.0)", evaluate_agent_tactics(tactical_dqn, ConnectFourEnv, original_dqn, N_GAMES, opponent_epsilon=0.0), N_GAMES)

# 4. Sweep across opponent epsilon values (1.0 -> 0.0)
print("\n=== Sweep: Original DQN vs Epsilon-Scaled DQN ===")
testing_adapting_dif_epsilon_opponents(
    original_dqn, ConnectFourEnv, original_dqn,
    opponent_size=5, batch_size=100, sampling=5, printing=True, plot=False, adapting=False
)

print("\n=== Sweep: Tactical DQN vs Epsilon-Scaled DQN ===")
testing_adapting_dif_epsilon_opponents(
    tactical_dqn, ConnectFourEnv, original_dqn,
    opponent_size=5, batch_size=100, sampling=5, printing=True, plot=False, adapting=False
)