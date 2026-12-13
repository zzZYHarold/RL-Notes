
import numpy as np
import torch

from rl_deep.agents.per_dqn import PERDQNAgent
from rl_deep.replay_buffers import PrioritizedReplayBuffer, ReplayBuffer


def main():
    buffer = ReplayBuffer(
        capacity=5,
        state_dim=4,
        seed=42
    )

    # Add 5 transitions
    for i in range(5):
        state = np.full(4, i, dtype=np.float32)
        action = i % 2
        reward = 1.0
        next_state = state + 0.1
        terminated = False

        buffer.add(
            state,
            action,
            reward,
            next_state,
            terminated
        )

    print("Buffer size:", len(buffer))
    print("Write pointer:", buffer.ptr)

    # Add one more transition to test circular overwrite
    buffer.add(
        np.array([5, 5, 5, 5], dtype=np.float32),
        1,
        1.0,
        np.array([5.1, 5.1, 5.1, 5.1], dtype=np.float32),
        False
    )

    print("\nAfter overwrite:")
    print("Buffer size:", len(buffer))
    print("Write pointer:", buffer.ptr)
    print("Stored states:\n", buffer.states)

    # Sample a mini-batch
    states, actions, rewards, next_states, terminated = \
        buffer.sample(batch_size=3)

    print("\nSampled batch:")
    print("States:", states.shape)
    print("Actions:", actions.shape)
    print("Rewards:", rewards.shape)
    print("Next states:", next_states.shape)
    print("Terminated:", terminated.shape)

    # 手算用 alpha=1、eps=0 和非零误差。叶子为 [1,2,2,3]，总和为 8。
    torch.manual_seed(42)
    per = PrioritizedReplayBuffer(4, 4, alpha=1.0, priority_eps=0.0, seed=42)
    for i in range(4):
        per.add(np.full(4, i), i % 2, 1.0, np.full(4, i + 1), i == 3)
    per.update_priorities(range(4), [1, 2, 2, 3])
    tree = per.sum_tree
    leaves = tree.tree[per.capacity - 1:]
    print("Priorities:", leaves, "total:", tree.total)
    probabilities = leaves / tree.total
    print("P(i):", probabilities)
    for beta in (0.0, 0.4, 1.0):
        *_, indices, weights = per.sample(4, beta=beta)
        print(f"beta={beta}, indices={indices}, P={probabilities[indices]}, "
              f"batch-normalized IS weights={weights}")

    # 仅为演示把调度缩短到两次更新，正式训练为 100000 次。
    agent = PERDQNAgent(4, 2, per, beta_anneal_steps=2)
    for _ in range(2):
        print("Before update, beta:", agent.beta, "leaves:", leaves)
        loss = agent.update(batch_size=4)
        print("After priority writeback:", leaves, "loss:", loss, "next beta:", agent.beta)


if __name__ == "__main__":
    main()
