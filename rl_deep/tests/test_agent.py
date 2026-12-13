
import gymnasium as gym
import numpy as np
import torch

from rl_deep.replay_buffers import ReplayBuffer
from rl_deep.agents.dqn import DQNAgent
from rl_deep.models import QNetwork, DuelingQNetwork


def main():
    torch.manual_seed(42)
    env = gym.make("CartPole-v1")
    try:
        state, info = env.reset(seed=42)
        print("Observation space:", env.observation_space)
        print("Action space:", env.action_space)
        print("reset -> (observation, info):", state, info)
        print("step(1) -> (next_state, reward, terminated, truncated, info):", env.step(1))
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
    finally:
        env.close()

    with torch.no_grad():
        states = torch.as_tensor(np.repeat(state[None, :], 32, axis=0))
        q = QNetwork(state_dim, action_dim)(states)
        print("QNetwork:", tuple(states.shape), "->", tuple(q.shape))
        dueling = DuelingQNetwork(state_dim, action_dim)
        features = dueling.feature(states[:1])
        value = dueling.value_stream(features)
        advantage = dueling.advantage_stream(features)
        print("V:", value, "A:", advantage)
        print("A - mean(A):", advantage - advantage.mean(dim=1, keepdim=True))
        print("Q = V + A - mean(A):", dueling(states[:1]))

    buffer = ReplayBuffer(
        capacity=1000,
        state_dim=state_dim,
        seed=42
    )

    # Fill Replay Buffer with dummy transitions
    rng = np.random.default_rng(42)

    for _ in range(100):

        state = rng.normal(size=state_dim).astype(np.float32)
        action = int(rng.integers(action_dim))
        reward = 1.0
        next_state = rng.normal(size=state_dim).astype(np.float32)
        terminated = False

        buffer.add(
            state,
            action,
            reward,
            next_state,
            terminated
        )


    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        replay_buffer=buffer
    )

    # Test action selection
    state = np.zeros(state_dim, dtype=np.float32)

    action = agent.select_action(state)

    print("Selected action:", action)
    print("Epsilon:", agent.epsilon)

    # Test one parameter update
    loss = agent.update(batch_size=32)

    print("Loss:", loss)

    # Test Target Network synchronization
    agent.sync_target_network()

    print("Target Network synchronized.")


if __name__ == "__main__":
    main()
