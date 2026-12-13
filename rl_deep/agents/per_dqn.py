import torch
import torch.nn.functional as F

from .dqn import DQNAgent


class PERDQNAgent(DQNAgent):

    def __init__(
        self,
        *args,
        beta_start=0.4,
        beta_end=1.0,
        beta_anneal_steps=100_000,
        **kwargs
    ):

        super().__init__(*args, **kwargs)

        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_anneal_steps = beta_anneal_steps

        self.update_steps = 0

    @property
    def beta(self):

        fraction = min(
            self.update_steps / self.beta_anneal_steps,
            1.0
        )

        return self.beta_start + fraction * (
            self.beta_end - self.beta_start
        )

    def update(self, batch_size):

        if len(self.replay_buffer) < batch_size:
            return None

        # 1. Calculate current beta
        beta = self.beta

        self.update_steps += 1

        # 2. Sample prioritized mini-batch
        (
            states,
            actions,
            rewards,
            next_states,
            terminated,
            indices,
            weights
        ) = self.replay_buffer.sample(
            batch_size,
            beta=beta
        )

        # 3. Convert to tensors
        states = torch.as_tensor(
            states,
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.as_tensor(
            actions,
            dtype=torch.long,
            device=self.device
        )

        rewards = torch.as_tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        next_states = torch.as_tensor(
            next_states,
            dtype=torch.float32,
            device=self.device
        )

        terminated = torch.as_tensor(
            terminated,
            dtype=torch.float32,
            device=self.device
        )

        weights = torch.as_tensor(
            weights,
            dtype=torch.float32,
            device=self.device
        )

        # 4. Current Q-values
        q_values = self.online_net(states)

        current_q = q_values.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        # 5. TD Target
        with torch.no_grad():

            bootstrap_values = (
                self._compute_bootstrap_values(next_states)
            )

            targets = rewards + self.gamma * (
                1.0 - terminated
            ) * bootstrap_values

        # 6. TD Errors for priority updates
        td_errors = targets - current_q.detach()

        # 7. Per-sample Loss
        per_sample_loss = F.smooth_l1_loss(
            current_q,
            targets,
            reduction="none"
        )

        # Apply Importance Sampling Weights
        loss = (
            weights * per_sample_loss
        ).mean()

        # 8. Backpropagation
        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()

        # 9. Update priorities
        self.replay_buffer.update_priorities(
            indices,
            td_errors.cpu().numpy()
        )

        return loss.item()
