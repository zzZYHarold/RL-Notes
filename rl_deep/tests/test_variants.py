"""Dueling 网络选择回归检查，以及 PER 搬迁后的更新检查。"""

import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from rl_deep import compare, train
from rl_deep.agents.dueling_dqn import DuelingDQNAgent
from rl_deep.agents.per_dqn import PERDQNAgent
from rl_deep.models import QNetwork, DuelingQNetwork
from rl_deep.replay_buffers import ReplayBuffer, PrioritizedReplayBuffer, SumTree
from rl_deep.train import main


class VariantTests(unittest.TestCase):
    def test_comparison_resume_and_interrupted_run(self):
        with (tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp,
              patch.object(train, "NUM_EPISODES", 2),
              patch.object(train, "LEARNING_STARTS", 2),
              patch.object(train, "BATCH_SIZE", 2),
              patch.object(compare, "EVAL_EPISODES", 2),
              patch.object(torch, "set_num_threads")):
            root = Path(tmp)
            cfg = compare.configuration([42])
            compare.write_json(root / "config.json", cfg)
            with self.assertRaises(ValueError):
                compare.main([2042], resume=root, workers=1)
            incomplete = root / "dueling" / "seed_42"
            incomplete.mkdir(parents=True)
            log = incomplete / "training.csv"
            log.write_text("partial", encoding="utf-8")
            run = compare.run_one(root, "dueling", 42, cfg)
            self.assertNotEqual(run, incomplete)
            self.assertEqual(log.read_text(encoding="utf-8"), "partial")
            self.assertEqual(compare.summarize(run)["episodes"], 2)
            self.assertIsNone(compare.summarize(run)["best_avg100"])
            evaluation = compare.read_csv(run / "evaluation.csv")
            self.assertEqual([r["reset_seed"] for r in evaluation], ["10000", "10001"])
            with patch.object(train, "main") as fit:
                self.assertEqual(compare.run_one(root, "dueling", 42, cfg), run)
                fit.assert_not_called()
            (run / "evaluation.csv").write_text("partial", encoding="utf-8")
            self.assertFalse(compare.completed(run, compare.read_json(run / "config.json")))

    def test_cartpole_batch_shape(self):
        states = torch.zeros(32, 4)
        for model in (QNetwork, DuelingQNetwork):
            self.assertEqual(tuple(model(4, 2)(states).shape), (32, 2))

    def test_sum_tree_boundaries_and_replacement(self):
        tree = SumTree(4)
        with self.assertRaises(ValueError):
            tree.get(0)
        # [0,1), [1,3), [3,5), [5,8)，右端点 8 防止浮点取样越界。
        for i, priority in enumerate([1, 2, 2, 3]):
            tree.update(i, priority)
        self.assertEqual([tree.get(x)[0] for x in [0, 1, 3, 5, 8]], [0, 1, 2, 3, 3])
        tree.update(0, 3)
        self.assertEqual([tree.get(x)[0] for x in [1, 3, 5, 7]], [0, 1, 2, 3])

    def test_per_wraparound_and_stratified_sample(self):
        buffer = PrioritizedReplayBuffer(4, 4, alpha=1.0, priority_eps=0.0, seed=42)
        for i in range(4):
            buffer.add(np.full(4, i), i % 2, 1, np.zeros(4), False)
        buffer.update_priorities(range(4), [1, 2, 2, 3])
        buffer.add(np.full(4, 4), 0, 1, np.zeros(4), True)
        self.assertEqual((len(buffer), buffer.ptr), (4, 1))
        self.assertEqual(buffer.terminated.astype(bool).tolist(), [True, False, False, False])
        # 新样本继承最大 priority，区间 [0,3) 现在都指向槽位 0。
        self.assertEqual(buffer.sum_tree.get(2)[0], 0)
        states, *_, indices, weights = buffer.sample(4, beta=0.4)
        self.assertEqual(states.shape, (4, 4))
        self.assertEqual(indices.shape, weights.shape)
        self.assertEqual((indices[0], indices[-1]), (0, 3))
        self.assertTrue(np.all((weights > 0) & (weights <= 1)))

    def test_both_end_episode_only_termination_masks_bootstrap(self):
        env = Mock()
        env.observation_space.shape = (4,)
        env.action_space.n = 2
        env.reset.return_value = (np.zeros(4), {})
        env.step.side_effect = [
            (np.ones(4), 1, True, False, {}),
            (np.ones(4), 1, False, True, {}),
        ]
        buffer = ReplayBuffer(2, 4, seed=42)
        with (tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp,
              patch("rl_deep.train.gym.make", return_value=env),
              patch("rl_deep.train.ReplayBuffer", return_value=buffer)):
            main(num_episodes=2, output_dir=tmp, show_plot=False)
        self.assertEqual(env.reset.call_count, 2)
        self.assertEqual(buffer.terminated.astype(bool).tolist(), [True, False])

    def test_training_refuses_to_overwrite_existing_results(self):
        with patch("rl_deep.train.Path.exists", return_value=True):
            with patch("rl_deep.train.gym.make") as make_env:
                with self.assertRaises(FileExistsError):
                    main(output_dir="existing_results", num_episodes=1, show_plot=False)
                make_env.assert_not_called()

    def test_dueling_selects_both_streams_and_backpropagates(self):
        torch.manual_seed(42)
        buffer = ReplayBuffer(4, 4, seed=42)
        buffer.add(np.ones(4), 0, 1.0, np.zeros(4), True)
        buffer.add(np.zeros(4), 1, -1.0, np.ones(4), False)
        agent = DuelingDQNAgent(4, 2, buffer)

        self.assertIsInstance(agent.online_net, DuelingQNetwork)
        self.assertIsInstance(agent.target_net, DuelingQNetwork)
        self.assertEqual(tuple(agent.online_net(torch.zeros(2, 4)).shape), (2, 2))
        self.assertIn("value_stream.weight", agent.online_net.state_dict())
        self.assertIn("advantage_stream.weight", agent.online_net.state_dict())

        optimizer_parameters = {
            id(parameter)
            for group in agent.optimizer.param_groups
            for parameter in group["params"]
        }
        for stream in (agent.online_net.value_stream, agent.online_net.advantage_stream):
            for parameter in stream.parameters():
                self.assertIn(id(parameter), optimizer_parameters)

        loss = agent.update(batch_size=2)
        self.assertTrue(math.isfinite(loss))
        for stream in (agent.online_net.value_stream, agent.online_net.advantage_stream):
            for parameter in stream.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())
        self.assertTrue(all(parameter.grad is None for parameter in agent.target_net.parameters()))

    def test_per_update_returns_indices_and_updates_priorities(self):
        torch.manual_seed(42)
        buffer = PrioritizedReplayBuffer(4, 4, seed=42)
        for i in range(4):
            buffer.add(np.full(4, i), i % 2, 1.0, np.full(4, i + 1), i == 3)
        agent = PERDQNAgent(4, 2, buffer)
        initial_beta = agent.beta

        with patch.object(buffer, "update_priorities", wraps=buffer.update_priorities) as update:
            loss = agent.update(batch_size=4)
        self.assertTrue(math.isfinite(loss))
        update.assert_called_once()
        indices, td_errors = update.call_args.args
        self.assertEqual(indices.shape, (4,))
        self.assertEqual(td_errors.shape, (4,))
        self.assertTrue(np.isfinite(td_errors).all())
        self.assertGreater(agent.beta, initial_beta)


if __name__ == "__main__":
    unittest.main()
