from .dqn import DQNAgent


class DoubleDQNAgent(DQNAgent):

    def _compute_bootstrap_values(self, next_states):

        # 1. Online Network selects the best actions
        next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)

        # 2. Target Network evaluates the selected actions
        target_next_q_values = self.target_net(next_states)

        bootstrap_values = target_next_q_values.gather(1, next_actions).squeeze(1)

        return bootstrap_values
