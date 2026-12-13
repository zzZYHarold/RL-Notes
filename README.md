# ReinforcementLearning

强化学习代码实操仓库，已整理到 **RL-4D：从 DQN 到策略学习**。下一阶段为 RL-5 Policy Gradient。采用“先在一个文件中学习和实现，再按需整理”的方式。

## 学习入口

| 入口 | 内容 |
| --- | --- |
| [TASK](TASK.md) | 完整学习路线、当前进度、待办与验证记录 |
| [RL-3：Tabular RL](rl_tabular/README.md) | GridWorld、DP、MC / TD、SARSA / Q-learning 与线性函数近似 |
| [RL-4：Deep RL](rl_deep/README.md) | Q-network、DQN 稳定化、Double / Dueling / PER、连续动作局限与 Actor-Critic 入门 |
| [CartPole 对照实验](rl_deep/results/comparison_20261213_175154_469094) | [12 组记录](rl_deep/results/comparison_20261213_175154_469094/summary.csv) · [跨 seed 汇总](rl_deep/results/comparison_20261213_175154_469094/aggregate.csv) · [训练曲线](rl_deep/results/comparison_20261213_175154_469094/training.png) · [评估与交互成本](rl_deep/results/comparison_20261213_175154_469094/comparison.png) |

章节 README 结合实际代码讲解重点知识、公式与运行方法。以后新增有实际学习内容的章节时，再创建对应目录及 README；环境和测试说明归入所属章节。学习计划统一维护在 TASK。

## 目录

```text
ReinforcementLearning/
├── README.md
├── TASK.md
├── AGENTS.md
├── rl_tabular/
│   ├── README.md
│   ├── envs/
│   │   └── gridworld.py
│   ├── model_based_planning.py
│   ├── model_free_planning.py
│   ├── linear_approximation_demo.py
│   └── tests/
│       ├── test_planning.py
│       └── test_model_free_planning.py
└── rl_deep/
    ├── README.md
    ├── q_network_demo.py
    ├── models.py
    ├── replay_buffers.py
    ├── agents/
    │   ├── dqn.py
    │   ├── double_dqn.py
    │   ├── dueling_dqn.py
    │   └── per_dqn.py
    ├── train.py
    ├── evaluate.py
    ├── compare.py
    ├── tests/
    └── results/
```

## 运行

复用已有 `.venv`。当前环境为 Python 3.14.2、NumPy 2.5.4、PyTorch 2.15.0+cpu、Gymnasium 1.4.0、Matplotlib 3.11.2；`.idea` 和隐藏配置继续保留。以下命令均在仓库根目录运行：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m rl_tabular.model_based_planning
.\.venv\Scripts\python.exe -X utf8 -B -m rl_tabular.linear_approximation_demo
.\.venv\Scripts\python.exe -X utf8 -B -m rl_deep.q_network_demo
.\.venv\Scripts\python.exe -X utf8 -B -m rl_deep.train --help
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s rl_tabular/tests -v
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s rl_deep/tests -v
```

数值示例通过打印结果对照手算，测试归入各章节。单独训练时用 `--algo` 选择 `dqn`、`double`、`dueling` 或 `per`。以下命令会启动一组新的 12 次完整训练，并对各自的最终模型做独立评估。

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -u -m rl_deep.compare --seeds 42 2042 4042 --workers 6
```

恢复已有实验、统计口径、旧 Dueling 模型的限制和实际结果见 [RL-4 README](rl_deep/README.md)。学习进度与验收记录见 [TASK](TASK.md)。
