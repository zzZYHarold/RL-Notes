"""Uniform Replay、Prioritized Replay 与其 SumTree。"""

import numpy as np


class ReplayBuffer:

    def __init__(self, capacity, state_dim, seed=None):
        self.capacity = capacity
        self.state_dim = state_dim

        # Pre-allocate memory
        self.states = np.zeros(
            (capacity, state_dim), dtype=np.float32
        )
        self.actions = np.zeros(
            capacity, dtype=np.int64
        )
        self.rewards = np.zeros(
            capacity, dtype=np.float32
        )
        self.next_states = np.zeros(
            (capacity, state_dim), dtype=np.float32
        )
        self.terminated = np.zeros(
            capacity, dtype=np.float32
        )

        # Circular buffer pointers
        self.ptr = 0
        self.size = 0

        self.rng = np.random.default_rng(seed)

    def add(self, state, action, reward, next_state, terminated):
        # Store one transition
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.terminated[self.ptr] = terminated

        # Move pointer
        self.ptr = (self.ptr + 1) % self.capacity

        # Update current size
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        if self.size < batch_size:
            raise ValueError("Not enough samples in Replay Buffer")

        # Uniform random sampling without replacement
        indices = self.rng.choice(
            self.size,
            size=batch_size,
            replace=False
        )

        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.terminated[indices]
        )

    def __len__(self):
        return self.size


class SumTree:

    def __init__(self, capacity):

        self.capacity = capacity

        # Binary tree stored in an array
        self.tree = np.zeros(
            2 * capacity - 1,
            dtype=np.float64
        )

    @property
    def total(self):
        return self.tree[0]

    def update(self, data_idx, priority):

        tree_idx = data_idx + self.capacity - 1

        change = priority - self.tree[tree_idx]

        self.tree[tree_idx] = priority

        # Propagate the change to the root
        while tree_idx != 0:

            tree_idx = (tree_idx - 1) // 2

            self.tree[tree_idx] += change

    def get(self, value):

        if self.total <= 0:
            raise ValueError("SumTree is empty.")

        value = min(
            max(float(value), 0.0),
            np.nextafter(self.total, 0.0)
        )

        tree_idx = 0

        while True:

            left = 2 * tree_idx + 1
            right = left + 1

            if left >= len(self.tree):
                break

            if value < self.tree[left]:
                tree_idx = left

            else:
                value -= self.tree[left]
                tree_idx = right

        data_idx = tree_idx - self.capacity + 1

        priority = self.tree[tree_idx]

        return data_idx, priority


class PrioritizedReplayBuffer:

    def __init__(
        self,
        capacity,
        state_dim,
        alpha=0.6,
        priority_eps=1e-6,
        seed=None
    ):

        self.capacity = capacity
        self.alpha = alpha
        self.priority_eps = priority_eps

        self.ptr = 0
        self.size = 0

        self.rng = np.random.default_rng(seed)

        self.states = np.zeros(
            (capacity, state_dim),
            dtype=np.float32
        )

        self.actions = np.zeros(
            capacity,
            dtype=np.int64
        )

        self.rewards = np.zeros(
            capacity,
            dtype=np.float32
        )

        self.next_states = np.zeros(
            (capacity, state_dim),
            dtype=np.float32
        )

        self.terminated = np.zeros(
            capacity,
            dtype=np.float32
        )

        self.sum_tree = SumTree(capacity)

        # Raw priority of the newest experience
        self.max_priority = 1.0

    def __len__(self):
        return self.size

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        terminated
    ):

        idx = self.ptr

        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.terminated[idx] = terminated

        # New experiences receive maximum priority
        priority = self.max_priority ** self.alpha

        self.sum_tree.update(idx, priority)

        self.ptr = (self.ptr + 1) % self.capacity

        self.size = min(
            self.size + 1,
            self.capacity
        )

    def sample(self, batch_size, beta=0.4):

        if self.size < batch_size:
            raise ValueError("Not enough experiences.")

        if not 0 <= beta <= 1:
            raise ValueError("beta must be in [0, 1].")

        total_priority = self.sum_tree.total

        segment = total_priority / batch_size

        indices = []
        priorities = []

        # Stratified Sampling
        for i in range(batch_size):

            low = segment * i
            high = segment * (i + 1)

            value = self.rng.uniform(low, high)

            idx, priority = self.sum_tree.get(value)

            indices.append(idx)
            priorities.append(priority)

        indices = np.asarray(indices, dtype=np.int64)
        priorities = np.asarray(
            priorities,
            dtype=np.float64
        )

        # Sampling probabilities
        probabilities = priorities / total_priority

        # Importance Sampling Weights
        weights = (
            self.size * probabilities
        ) ** (-beta)

        # Normalize by maximum weight in this mini-batch
        weights /= weights.max()

        weights = weights.astype(np.float32)

        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.terminated[indices],
            indices,
            weights
        )

    def update_priorities(self, indices, td_errors):

        td_errors = np.asarray(
            td_errors
        ).reshape(-1)

        for idx, td_error in zip(indices, td_errors):

            raw_priority = (
                abs(float(td_error)) + self.priority_eps
            )

            priority = raw_priority ** self.alpha

            self.sum_tree.update(
                int(idx),
                priority
            )

            self.max_priority = max(
                self.max_priority,
                raw_priority
            )
