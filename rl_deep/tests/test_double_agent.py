
import torch
from torch import nn

from rl_deep.replay_buffers import ReplayBuffer
from rl_deep.agents.dqn import DQNAgent
from rl_deep.agents.double_dqn import DoubleDQNAgent


class FixedQNetwork(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.register_buffer(
            "values",
            torch.tensor(values, dtype=torch.float32)
        )

    def forward(self, states):
        return self.values.unsqueeze(0).expand(states.shape[0], -1)


def main():
    buffer = ReplayBuffer(100, 4, seed=42)

    vanilla = DQNAgent(4, 2, buffer)
    double = DoubleDQNAgent(4, 2, buffer)

    # Same test networks
    for agent in [vanilla, double]:
        agent.online_net = FixedQNetwork([3, 7])
        agent.target_net = FixedQNetwork([9, 5])

    next_states = torch.zeros((1, 4))

    with torch.no_grad():
        vanilla_value = vanilla._compute_bootstrap_values(next_states)
        double_value = double._compute_bootstrap_values(next_states)

    print("Vanilla DQN:", vanilla_value)
    print("Double DQN:", double_value)
    # r=1, gamma=0.9；真正终止时 y=r，时间截断仍使用最后的 observation。
    for terminated, truncated in [(False, False), (True, False), (False, True)]:
        discount = 0.9 * (1 - int(terminated))
        print(f"terminated={terminated}, truncated={truncated}, "
              f"end_episode={terminated or truncated}")
        print("  Vanilla target:", 1 + discount * vanilla_value)
        print("  Double target:", 1 + discount * double_value)


if __name__ == "__main__":
    main()
