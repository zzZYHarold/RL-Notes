# 本项目的协作约定

## 项目定位

这是强化学习代码实操仓库，已有 RL-3 Tabular RL Lab、RL-4 DQN 与 CartPole 对照实验、4D 策略学习导论。下一阶段为 RL-5 Policy Gradient。先读根 `README.md`、`TASK.md` 和当前章节的 `README.md`，再处理具体任务。

## 学习方式

- 中文优先解释，保留算法、变量、公式和接口的 English 名称。
- 按用户当前学习步骤推进。默认给出小步实现、公式对应和验证，不主动一次写完后续算法；用户明确要求完整实现时，完成其指定范围。
- 默认采用“先在一个文件里学习和实现，用户要求后再整理”的工作流。不预先创建未来算法的空文件、空目录或包骨架。
- 用户不需要判断代码该放哪个模块。环境和算法可以暂时写在同一个文件中。目前环境在 `rl_tabular/envs/gridworld.py`，3A 和 3B 的算法分别在 `rl_tabular/model_based_planning.py` 和 `rl_tabular/model_free_planning.py`。
- RL-4A / 4B 当前代码放在 `rl_deep/q_network_demo.py`，按用户本轮所学内容逐步追加。
- 已授权整理的 RL-4C 实践使用 `rl_deep/models.py`、`replay_buffers.py`、`agents/` 和共享的 `train.py` / `evaluate.py`。保留各算法独立 Agent，后续不因新增小变体复制训练循环或预建新文件。
- 学习路线、计划和待办只在 `TASK.md` 维护；知识、公式、环境规则和运行方法放在所属章节的 `README.md`。新增有实际内容的学习章节时同步维护 README，不为环境、测试等子目录重复写 README。
- 用户仍在推进学习时，不主动拆文件、移动函数、调整类归属或做结构重构；不要因为学到新算法就要求换文件。
- 每个核心更新语句都要能反向对应数学公式。说明 target、旧值、更新后值各是什么。
- 保留用户的练习、注释、推导和失败结果；修正问题时说明原因，避免直接覆盖其思考过程。
- 区分“会话讨论过”“本地已实现”“运行验证通过”“用户已理解”，不能互相替代。

## 用户要求整理时

- 先读取当时的实际代码和调用关系，根据已有内容判断是否需要拆分，不能按旧目录方案机械分文件，也不能只凭文件名判断内容。
- 只拆确有必要的部分，保持算法行为、运行方式、用户注释和练习内容；同步必要的 import、调用和验证，并用简单语言说明每个新文件的用途。
- 不机械保存每个过渡片段。重复、等价或已被完整实现覆盖的内容，向用户说明后可以省略；保留仍有独立用途的学习例子。
- 整理中发现的算法或逻辑问题应单独说明，不要在结构整理中无声改动学习内容。
- 课程练习、笔记、输出、测试等目录在有实际内容时再创建，不为未来可能的需要预留。CS188 到对应阶段再确认版本和来源，保留课程原接口，不假定与自写环境相同。

## 实现约定

- RL-4 已有 4A / 4B 固定样本演示、4C 的普通 / Double / Dueling / PER CartPole 实现和 4D 理论笔记。保留 Dueling 的双分支网络选择。4D 仅引入 Actor-Critic，按学习步骤推进后续策略训练。
- 批量对照使用 `python -m rl_deep.compare` 复用单次训练及评估入口。复查时优先读取已保存的 CSV。需要恢复时用 `--resume` 核对配置和文件哈希，未完成组合另开目录。区分训练 Avg100、固定模型的评估均值与跨训练 seed 波动。
- NumPy 和 PyTorch 已安装，可适当用库实现；有独立学习价值的 from-scratch 写法保留为注释，不机械复制等价代码。
- 复用已有 `.venv`。不要为框架重建环境、安装库或改动 `.idea/`。
- 训练与评估从仓库根目录以 `python -m rl_deep.train` / `python -m rl_deep.evaluate` 运行，使用包内 import。保留模型参数键名以兼容原有 state_dict。
- 修改函数前搜索调用点；改动后同步受影响的调用、检查和说明。
- Python 文件使用 UTF-8、4 空格缩进；文件与函数使用 `snake_case`。优先直白的循环与表，不为少量代码添加抽象。

## RL 约定

- 3A 顺序：GridWorld → Bellman backup → synchronous Policy Evaluation → Value Iteration → Policy Iteration → CS188 Value Iteration。
- GridWorld 的具体 MDP 约定以 `rl_tabular/README.md` 为准；不要无声更改奖励、终止条件、状态或折扣。
- DP 使用 `transitions(state, action)` 访问模型；model-free 算法通过采样交互学习，不能调用模型偷看期望。
- Synchronous backup 的一轮全部读取同一份旧 value table，避免误写成原地更新。
- terminal reward 在进入终点的转移上领取，terminal 的未来价值为 0，避免重复计算奖励。
- SARSA 和 Q-learning 接收的环境用 `reset()` 返回初始状态，用 `step(action)` 返回 `(next_state, reward, done)`。动作序列由调用者传入。当前 `GridWorld` 提供的是 3A 的 `transitions()` 接口。

## 验证与交接

- 不再添加 `assert_close`、`assert_allclose` 这类数值接近断言，也不要换成等价断言绕过此要求；学习示例优先打印结果并对照手算。
- 测试放在所属学习章节；从根目录分别运行 `python -m unittest discover -s rl_tabular/tests -v` 与 `python -m unittest discover -s rl_deep/tests -v`。打印式检查脚本不计入 unittest 测试数，导入时不得执行更新。移动测试时保留内容并确认实际发现的测试数。
- 原有四份模型和曲线保留在 `rl_deep/results/`；旧 `dueling_dqn_cartpole.pth` 是普通网络，不能用于正确 Dueling 的对照结论。新训练创建独立运行目录，拒绝覆盖已有同名模型或曲线，不自动重训或清理实验记录。
- 用户要求实现或修复非平凡逻辑时，补一个小而有意义的检查，优先验证手算转移、边界、终点和 Bellman 数值。检查可以先放在当前文件中，不强制单独建立测试目录；仅更新文档或清理空文件时不顺带修改学习代码。
- 不把空脚本成功退出或“发现 0 个测试”当成算法通过。没有运行的检查明确写未运行。
- 做对比实验时记录环境、随机种子、参数、运行命令和指标；结论来自实际输出，不能预先保证实验现象。
- 实际推进后更新 `TASK.md`：完成了什么、如何验证、还缺什么、下一步是什么。不要自动勾选用户已掌握。
- 不删除实验记录或自动发布课程解答。涉及 Git 时先检查实际分支和工作区状态，保留用户未提交的代码；不把旧文档中的仓库状态当成现状。
