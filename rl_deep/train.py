import argparse
from datetime import datetime
from pathlib import Path
import random

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from .replay_buffers import ReplayBuffer, PrioritizedReplayBuffer
from .agents.dqn import DQNAgent
from .agents.double_dqn import DoubleDQNAgent
from .agents.dueling_dqn import DuelingDQNAgent
from .agents.per_dqn import PERDQNAgent


# =========================
# Hyperparameters
# =========================

SEED = 42

NUM_EPISODES = 1000

GAMMA = 0.99
LR = 1e-3

BUFFER_CAPACITY = 100_000
BATCH_SIZE = 64
LEARNING_STARTS = 1000

TARGET_UPDATE_FREQ = 1000

EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_STEPS = 20_000

DEVICE = "cpu"
SOLVED_AVG = 475
PER_BUFFER = {"alpha": 0.6, "priority_eps": 1e-6}
PER_AGENT = {"beta_start": 0.4, "beta_end": 1.0, "beta_anneal_steps": 100_000}

ALGORITHMS = {
    "dqn": (DQNAgent, "dqn_cartpole.pth", "training_curve.png", "Vanilla DQN"),
    "double": (DoubleDQNAgent, "double_dqn_cartpole.pth", "double_dqn_training_curve.png", "Double DQN"),
    "dueling": (DuelingDQNAgent, "dueling_dqn_cartpole.pth", "dueling_dqn_training_curve.png", "Dueling DQN"),
    "per": (PERDQNAgent, "per_dqn_cartpole.pth", "per_dqn_training_curve.png", "PER-DQN"),
}


def main(
    algo="dqn",
    num_episodes=NUM_EPISODES,
    seed=SEED,
    output_dir=None,
    show_plot=True,
    on_episode=None,
):
    if algo not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algo}")
    if num_episodes < 1 or seed < 0:
        raise ValueError("episodes must be positive and seed must be nonnegative")

    agent_class, model_name, curve_name, run_name = ALGORITHMS[algo]
    replay_buffer_class = PrioritizedReplayBuffer if algo == "per" else ReplayBuffer
    replay_buffer_kwargs = PER_BUFFER if algo == "per" else {}
    agent_kwargs = PER_AGENT if algo == "per" else {}
    if output_dir is None:
        run_id = f"{algo}_{datetime.now():%Y%m%d_%H%M%S_%f}_seed{seed}"
        output_dir = Path(__file__).resolve().parent / "results" / run_id
    output_dir = Path(output_dir)
    model_path = output_dir / model_name
    curve_path = output_dir / curve_name
    for path in (model_path, curve_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing result: {path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # =========================
    # 1. Set random seeds
    # =========================

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # =========================
    # 2. Create Environment
    # =========================

    env = gym.make("CartPole-v1")
    env.action_space.seed(seed)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    print("State dimension:", state_dim)
    print("Action dimension:", action_dim)

    # =========================
    # 3. Create Replay Buffer
    # =========================

    replay_buffer = replay_buffer_class(
        capacity=BUFFER_CAPACITY,
        state_dim=state_dim,
        seed=seed,
        **replay_buffer_kwargs
    )

    # =========================
    # 4. Create DQN Agent
    # =========================

    agent = agent_class(
        state_dim=state_dim,
        action_dim=action_dim,
        replay_buffer=replay_buffer,
        gamma=GAMMA,
        lr=LR,
        epsilon_start=EPSILON_START,
        epsilon_end=EPSILON_END,
        epsilon_decay_steps=EPSILON_DECAY_STEPS,
        device=DEVICE,
        **agent_kwargs
    )

    # =========================
    # 5. Training Loop
    # =========================

    episode_returns = []

    global_step = 0

    for episode in range(1, num_episodes + 1):

        state, info = env.reset(seed=seed + episode)

        episode_return = 0
        losses = []

        terminated = False
        truncated = False

        while not (terminated or truncated):

            # A. Select action
            action = agent.select_action(state)

            # B. Interact with environment
            next_state, reward, terminated, truncated, info = env.step(action)

            # C. Store transition
            replay_buffer.add(
                state,
                action,
                reward,
                next_state,
                terminated
            )

            state = next_state
            episode_return += reward

            global_step += 1

            # D. Update Online Network
            if len(replay_buffer) >= LEARNING_STARTS:

                loss = agent.update(BATCH_SIZE)

                if loss is not None:
                    losses.append(loss)

            # E. Synchronize Target Network
            if global_step % TARGET_UPDATE_FREQ == 0:
                agent.sync_target_network()

        # =========================
        # End of Episode
        # =========================

        episode_returns.append(episode_return)

        mean_loss = (
            np.mean(losses) if losses else float("nan")
        )

        # Moving average over the latest 100 episodes
        avg_reward = np.mean(episode_returns[-100:])
        if on_episode is not None:
            on_episode({
                "episode": episode, "reset_seed": seed + episode,
                "steps": global_step, "reward": episode_return,
                "avg100": avg_reward if episode >= 100 else None,
                "loss": mean_loss if losses else None, "epsilon": agent.epsilon,
                "terminated": terminated, "truncated": truncated,
            })

        if episode % 100 == 0:
            print(
                f"Episode: {episode:4d} | "
                f"Steps: {global_step:6d} | "
                f"Reward: {episode_return:6.1f} | "
                f"Avg100: {avg_reward:6.1f} | "
                f"Epsilon: {agent.epsilon:.3f} | "
                f"Loss: {mean_loss:.4f}"
            )

        # CartPole-v1 solving criterion
        if len(episode_returns) >= 100 and avg_reward >= SOLVED_AVG:
            print("\nEnvironment solved!")
            break

    env.close()

    # =========================
    # 6. Save Model
    # =========================

    torch.save(
        agent.online_net.state_dict(),
        model_path
    )

    print(f"\nModel saved to {model_path}")

    # =========================
    # 7. Plot Training Results
    # =========================

    plt.figure(figsize=(10, 5))

    plt.plot(
        np.arange(1, len(episode_returns) + 1),
        episode_returns,
        alpha=0.4,
        label="Episode Reward"
    )

    if len(episode_returns) >= 100:
        moving_avg = np.convolve(
            episode_returns,
            np.ones(100) / 100,
            mode="valid"
        )

        plt.plot(
            np.arange(100, len(episode_returns) + 1),
            moving_avg,
            label="Moving Average (100)"
        )

    plt.axhline(
        y=SOLVED_AVG,
        linestyle="--",
        label="Solving Threshold"
    )

    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title(f"{run_name} Training on CartPole-v1")
    plt.legend()
    plt.grid()

    plt.savefig(curve_path, dpi=150)
    if show_plot:
        plt.show()
    plt.close()
    return model_path, curve_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a CartPole DQN variant")
    parser.add_argument("--algo", choices=ALGORITHMS, default="dqn")
    parser.add_argument("--episodes", type=int, default=NUM_EPISODES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    main(args.algo, args.episodes, args.seed, args.output_dir, not args.no_show)
