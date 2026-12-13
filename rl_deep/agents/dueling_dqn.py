from .dqn import DQNAgent
from ..models import DuelingQNetwork


class DuelingDQNAgent(DQNAgent):
    network_class = DuelingQNetwork
