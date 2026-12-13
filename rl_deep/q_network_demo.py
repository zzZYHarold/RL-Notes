"""RL-4A / 4B：基础 Q-network、Moving Target、Replay 与目标网络。

state 和 next_state 的形状为 (2,)，网络输出形状为 (2,)，action 是动作索引。
target = reward + gamma * max Q(next_state)，终止时 target = reward。
loss = 0.5 * (Q(state, action) - target)^2，目标分支用 no_grad() 固定。
4B 使用固定经验演示机制，未接入环境，不用于比较训练表现。
"""

from collections import deque
import random

import numpy as np
import torch
from torch import nn


if __name__ == "__main__":
    torch.manual_seed(7)
    print("RL-4A: single transition")

    # 先用线性层，让预测、梯度和参数更新都可以手算。
    online_net = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        online_net.weight.copy_(torch.tensor([[2.0, -1.0], [0.5, 1.0]]))
    optimizer = torch.optim.SGD(online_net.parameters(), lr=0.1)

    state = torch.tensor([2.0, 1.0])
    next_state = torch.tensor([1.0, 2.0], requires_grad=True)
    action = 0
    reward = 1.0
    gamma = 0.9
    terminated = False

    # 当前状态下，网络输出所有动作的 Q-value。
    q_values = online_net(state)
    q_pred = q_values[action]

    # TD target 的分支不传播梯度。
    with torch.no_grad():
        if terminated:
            td_target = reward
        else:
            next_q_values = online_net(next_state)
            next_q_max = next_q_values.max()
            td_target = reward + gamma * next_q_max

    loss = 0.5 * (q_pred - td_target).pow(2)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    with torch.no_grad():
        new_q_values = online_net(state)

    # 检查目标分支没有收到梯度。
    assert not td_target.requires_grad
    assert next_state.grad is None

    print("Q prediction:", q_pred.detach().item())
    print("TD target:", td_target.item())
    print("Loss:", loss.detach().item())
    print("Q values after update:", new_q_values.tolist())


    # -------------------
    print("\nRL-4B-1: moving target")
    theta = nn.Parameter(torch.tensor(1.0))
    moving_optimizer = torch.optim.SGD([theta], lr=0.1)
    q_pred = theta * 1.0
    with torch.no_grad():
        td_target = 0.0 + 0.5 * (3.0 * theta)

    loss = 0.5 * (q_pred - td_target).pow(2)

    moving_optimizer.zero_grad()
    loss.backward()
    moving_optimizer.step()

    with torch.no_grad():
        new_target = 0.0 + 0.5 * (3.0 * theta)

    print("Theta after update:", theta.item())
    print("Target before / recomputed:", td_target.item(), new_target.item())
    # no_grad() 只阻断本次 target 的梯度，参数更新后重算的 target 仍会变化。
    # 手算：theta_new = 1 + 0.1 * (1.5 - 1) * 1 = 1.05。


    # -------------------
    print("\nRL-4B-2: batch arithmetic exercise")
    rewards = torch.tensor([1.0, -1.0, 2.0])
    next_q_max = torch.tensor([2.0, 1.0, 0.0])
    terminated = torch.tensor([False, False, True])
    predictions = torch.tensor([2.0, 0.4, 1.5])

    targets = rewards + 0.9 * (~terminated).float() * next_q_max
    td_errors = targets - predictions
    batch_loss = 0.5 * td_errors.square().mean()

    print("Targets:", targets.tolist())
    print("TD errors:", td_errors.tolist())
    print("Batch loss:", batch_loss.item())


    # -------------------
    print("\nRL-4B-2: replay + target network (CPU, seed=7)")
    online_net = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        online_net.weight.copy_(torch.tensor([[2.0, -1.0], [0.5, 1.0]]))

    target_net = nn.Linear(2, 2, bias=False)
    target_net.load_state_dict(online_net.state_dict())
    target_net.requires_grad_(False)
    optimizer = torch.optim.SGD(online_net.parameters(), lr=0.1)

    # deque 自动丢弃最旧经验；random.sample 在一次 batch 内无放回抽样。
    replay_buffer = deque(maxlen=3)
    rng = random.Random(7)

    batch_size = 3
    gamma = 0.9
    target_update_interval = 2
    gradient_steps = 0
    warmup_steps = 0

    transitions = [
        ([2.0, 1.0], 0, 1.0, [1.0, 2.0], False),
        ([1.0, 0.0], 1, -1.0, [2.0, 0.0], False),
        # 终止后的输入故意填非零数值，target 仍只取 reward。
        ([0.0, 1.0], 0, 2.0, [9.0, 9.0], True),
    ]

    # shortcut: 固定经验流只检查更新机制，学习环境交互时再接 reset()/step()。
    for transition in transitions * 2:
        replay_buffer.append(transition)
        if len(replay_buffer) < batch_size:
            warmup_steps += 1
            continue

        assert len(replay_buffer) == replay_buffer.maxlen
        assert list(replay_buffer)[0] == transitions[gradient_steps % 3]

        batch = rng.sample(list(replay_buffer), batch_size)
        states, actions, rewards, next_states, terminated = zip(*batch)

        states = torch.from_numpy(np.asarray(states, dtype=np.float32))
        next_states = torch.from_numpy(np.asarray(next_states, dtype=np.float32))
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        terminated = torch.tensor(terminated, dtype=torch.bool)

        # Q(states) 为 (B, 2)，gather 按每条经验的 action 取出 (B,) 旧预测。
        predictions = online_net(states).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            targets = rewards.clone()
            nonterminal = ~terminated
            # y_j = r_j（终止）；否则 y_j = r_j + gamma * max_a Q_target(s'_j,a)。
            targets[nonterminal] += gamma * target_net(
                next_states[nonterminal]
            ).max(dim=1).values
        # L = (1 / (2B)) * sum_j (y_j - Q_online(s_j,a_j))^2。
        loss = 0.5 * (targets - predictions).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()  # theta_new = theta_old - lr * grad(L)。
        gradient_steps += 1

        assert not targets.requires_grad
        assert all(parameter.grad is None for parameter in target_net.parameters())
        synced = gradient_steps % target_update_interval == 0
        if synced:
            target_net.load_state_dict(online_net.state_dict())
        else:
            assert not torch.equal(target_net.weight, online_net.weight)
        with torch.no_grad():
            new_predictions = online_net(states).gather(1, actions[:, None]).squeeze(1)
        print(f"Update {gradient_steps}: loss={loss.item():.6f}, hard_sync={synced}")
        print("  Q before / after:", predictions.detach().tolist(), new_predictions.tolist())

    assert warmup_steps == 2 and gradient_steps == 4
    print("Warm-up skips:", warmup_steps)

    print("\nRL-4B-2: separate soft update example")
    # 单独演示 theta^-_new = tau * theta + (1 - tau) * theta^-，不与上面的 Hard 混用。
    online_parameter = torch.tensor(10.0)
    target_parameter = torch.tensor(4.0)
    tau = 0.01
    with torch.no_grad():
        target_parameter.lerp_(online_parameter, tau)
    print("Soft target: 4.0 ->", target_parameter.item())


# 环境交互时的数据流（说明，不是另一个待补齐的训练函数）：
# Online 的 epsilon-greedy 选动作 -> env.step(action) -> 保存 transition
# -> 样本足够后随机抽 batch -> Target 算 y -> Online 算 Q 和 loss
# -> SGD 更新 Online -> 每 C 次梯度更新复制 Target -> 终止后 reset。
# 本例 terminated 只表示真正终止；未来接有时间限制的环境时另行处理 truncated。
# Replay 降低时间相关性，Target 减缓目标变化；两者不保证收敛。
# 手写 batch 对照：predictions[j] = online_net(states[j])[actions[j]]
# targets[j] = rewards[j] if terminated[j] else rewards[j] + gamma * max(next_q[j])
# loss = sum(0.5 * (targets[j] - predictions[j]) ** 2 for j in range(B)) / B