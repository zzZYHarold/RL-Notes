
import argparse

import gymnasium as gym
import numpy as np
import torch

from .models import QNetwork, DuelingQNetwork


def evaluate(
    model_path,
    num_episodes=20,
    seed=10000,
    network_type="standard"
):
    if num_episodes < 1 or seed < 0:
        raise ValueError("episodes must be positive and seed must be nonnegative")

    if network_type == "standard":
        network_class = QNetwork

    elif network_type == "dueling":
        network_class = DuelingQNetwork

    else:
        raise ValueError("Unknown network type")

    env = gym.make("CartPole-v1")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    device = torch.device("cpu")

    model = network_class(
        state_dim,
        action_dim
    ).to(device)

    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    if network_type == "dueling" and "value_stream.weight" not in state_dict:
        env.close()
        raise ValueError(
            "Checkpoint is not a DuelingQNetwork. The legacy dueling_dqn_cartpole.pth "
            "contains a standard QNetwork; use --network standard to inspect that old result."
        )
    model.load_state_dict(state_dict)
    model.eval()

    episode_returns = []

    for episode in range(num_episodes):

        state, info = env.reset(
            seed=seed + episode
        )

        episode_return = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):

            state_tensor = torch.as_tensor(
                state,
                dtype=torch.float32,
                device=device
            ).unsqueeze(0)

            with torch.no_grad():
                q_values = model(state_tensor)
                action = q_values.argmax(dim=1).item()

            state, reward, terminated, truncated, info = \
                env.step(action)

            episode_return += reward

        episode_returns.append(episode_return)

        print(
            f"Episode {episode + 1:2d}: "
            f"Reward = {episode_return:.1f}"
        )

    print("\n========== Evaluation ==========")
    print("Model:", model_path)
    print("Mean:", np.mean(episode_returns))
    print("Std:", np.std(episode_returns))
    print("Max:", np.max(episode_returns))
    print("Min:", np.min(episode_returns))

    env.close()

    return episode_returns


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        required=True
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=20
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=10000
    )

    parser.add_argument(
        "--network",
        type=str,
        choices=["standard", "dueling"],
        default="standard"
    )

    args = parser.parse_args()

    evaluate(
        args.model,
        args.episodes,
        args.seed,
        args.network
    )
