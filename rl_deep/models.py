"""CartPole 的普通与 Dueling Q-network，保留原参数名称。"""

import torch
from torch import nn


class QNetwork(nn.Module):

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, state):
        return self.network(state)


class DuelingQNetwork(nn.Module):

    def __init__(
        self,
        state_dim,
        action_dim,
        hidden_dim=128
    ):
        super().__init__()

        # Shared Feature Extractor
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Value Stream: V(s)
        self.value_stream = nn.Linear(
            hidden_dim, 1
        )

        # Advantage Stream: A(s, a)
        self.advantage_stream = nn.Linear(
            hidden_dim, action_dim
        )

    def forward(self, state):

        features = self.feature(state)

        value = self.value_stream(features)

        advantage = self.advantage_stream(features)

        # Center the Advantage
        q_values = value + (
            advantage - advantage.mean(
                dim=1,
                keepdim=True
            )
        )

        return q_values


if __name__ == "__main__":
    model = QNetwork(
        state_dim=4,
        action_dim=2
    )

    dummy_state = torch.zeros((1, 4))

    q_values = model(dummy_state)

    print("Q-values:", q_values)
    print("Output shape:", q_values.shape)
