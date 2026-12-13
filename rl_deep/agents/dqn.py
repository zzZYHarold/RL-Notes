
import random

import torch
import torch.nn.functional as F

from ..models import QNetwork


class DQNAgent:

    # 子类选择网络结构；初始化时不能覆盖这个类属性。
    network_class = QNetwork

    def __init__(
        self,
        state_dim,
        action_dim,
        replay_buffer,
        gamma=0.99,
        lr=1e-3,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=20000,
        device="cpu"
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.device = torch.device(device)

        # Online Network
        self.online_net = self.network_class(
            state_dim, action_dim
        ).to(self.device)

        # Target Network
        self.target_net = self.network_class(
            state_dim, action_dim
        ).to(self.device)

        # Initialize Target Network
        self.sync_target_network()
        self.target_net.eval()

        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.online_net.parameters(),
            lr=lr
        )

        # Replay Buffer
        self.replay_buffer = replay_buffer

        # Epsilon schedule
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.steps_done = 0

    @property
    def epsilon(self):
        fraction = min(
            self.steps_done / self.epsilon_decay_steps,
            1.0
        )

        return self.epsilon_start + fraction * (
            self.epsilon_end - self.epsilon_start
        )

    def select_action(self, state, explore=True):
        if explore:
            eps = self.epsilon
            self.steps_done += 1

            # Random exploration
            if random.random() < eps:
                return random.randrange(self.action_dim)

        # Greedy action selection
        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.online_net(state_tensor)
            action = q_values.argmax(dim=1).item()

        return action

    def _compute_bootstrap_values(self, next_states):
        next_q_values = self.target_net(next_states)
        return next_q_values.max(dim=1).values

    def update(self, batch_size):

        if len(self.replay_buffer) < batch_size:
            return None

        # Sample a mini-batch
        (
            states,
            actions,
            rewards,
            next_states,
            terminated
        ) = self.replay_buffer.sample(batch_size)

        # NumPy -> PyTorch Tensor
        states = torch.as_tensor(
            states, dtype=torch.float32, device=self.device
        )
        actions = torch.as_tensor(
            actions, dtype=torch.long, device=self.device
        )
        rewards = torch.as_tensor(
            rewards, dtype=torch.float32, device=self.device
        )
        next_states = torch.as_tensor(
            next_states, dtype=torch.float32, device=self.device
        )
        terminated = torch.as_tensor(
            terminated, dtype=torch.float32, device=self.device
        )

        # 1. Current Q-values
        q_values = self.online_net(states)

        # Select Q(s, a) for the actions actually taken
        current_q = q_values.gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        # 2. TD Target
        with torch.no_grad():
            bootstrap_values = self._compute_bootstrap_values(
                next_states
            )

            targets = rewards + self.gamma * (
                    1.0 - terminated
            ) * bootstrap_values

        # 3. Loss
        loss = F.smooth_l1_loss(current_q, targets)

        # 4. Backpropagation
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def sync_target_network(self):
        self.target_net.load_state_dict(
            self.online_net.state_dict()
        )
