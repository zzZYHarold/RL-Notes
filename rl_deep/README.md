# RL-4：从 Q-network、CartPole 实验到策略学习

[q_network_demo.py](q_network_demo.py) 按 4A、4B 的顺序展示单条 transition 更新、Moving Target、batch 手算、Experience Replay 与 Target Network。4C 的 CartPole 完整实现按网络、经验池、Agent 和训练入口组织，学习计划统一见 [TASK](../TASK.md)。

4A / 4B 演示中的网络是 `nn.Linear(2, 2, bias=False)`，用线性层方便核对预测和梯度。4C 的 CartPole 网络则使用两个 128 维隐藏层，已经接入环境交互；两者用途不同。

## 4A：从 Q-table 到 Q-network

Tabular Q-learning 直接修改一个表项：

$$Q_{\mathrm{new}}(s,a)=Q_{\mathrm{old}}(s,a)+\alpha[y-Q_{\mathrm{old}}(s,a)]$$

Q-network 则用参数 $\theta$ 产生预测，再通过梯度下降修改参数。输入是 state，输出包含所有动作的 Q 值：

$$Q(s;\theta)=[Q(s,a_0;\theta),Q(s,a_1;\theta)]$$

因此代码使用 `online_net(state)[action]` 取出当前动作的预测，并不是把 action 作为网络的第二个输入。

### TD target 与终止状态

4A 使用同一个网络计算当前预测和下一状态的最大 Q 值：

$$y=\begin{cases}r,&\text{terminated}\cr r+\gamma\max_{a'}Q(s',a';\theta),&\text{otherwise}\end{cases}$$

`q_pred` 是参数更新前的 $Q(s,a;\theta)$，`td_target` 是本次更新的目标。target 分支置于 `torch.no_grad()` 内，在当前反向传播中视为常量。

### Loss、梯度与新预测

定义 TD error 为 target 减去旧预测：

$$\delta=y-Q(s,a;\theta)$$

当前示例采用带 $1/2$ 系数的平方损失：

$$L(\theta)=\frac{1}{2}[Q(s,a;\theta)-y]^2$$

目标分支不求导时，SGD 更新为：

$$\theta_{\mathrm{new}}=\theta_{\mathrm{old}}-\alpha\nabla_\theta L =\theta_{\mathrm{old}}+\alpha\delta\nabla_\theta Q(s,a;\theta_{\mathrm{old}})$$

代码把自动求导和更新分开：

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

`zero_grad()` 清除旧梯度，`backward()` 计算当前梯度，`step()` 才修改参数。更新后的 Q 值需要用新参数重新前向计算。

### 单条 transition 的手算

初始权重、当前状态和下一状态为：

$$W=\begin{bmatrix}2&-1\cr 0.5&1\end{bmatrix},\qquad s=\begin{bmatrix}2\cr 1\end{bmatrix},\qquad s'=\begin{bmatrix}1\cr 2\end{bmatrix}$$

取 `action=0`、`reward=1.0`、`gamma=0.9`、`lr=0.1`，且非终止：

| 项目 | 手算值 |
| --- | --- |
| $Q(s;\theta)$ | `[3.0, 2.0]` |
| $Q(s';\theta)$ | `[0.0, 2.5]` |
| target $y$ | `3.25` |
| TD error $\delta$ | `0.25` |
| loss | `0.03125` |
| 权重梯度 | `[[-0.5, -0.25], [0.0, 0.0]]` |
| 新权重 | `[[2.05, -0.975], [0.5, 1.0]]` |
| 更新后 $Q(s)$ | `[3.125, 2.0]` |

## 4B-1：朴素 DQN 为什么可能不稳定

### 连续经验的相关性

环境交互产生的是一条轨迹，相邻状态和动作通常相关。连续使用相似样本更新，可能使梯度方向与访问分布出现偏移。非 i.i.d. 数据并不意味着梯度下降必然失败，但训练不能直接照搬固定独立样本的直觉。

### Moving Target 与共享参数

网络参数同时影响多个状态的预测。即使本次 target 分支使用 `no_grad()`，更新 Online Network 后，下一轮重新计算的 target 仍可能变化。

在这个标量例子中，两个状态的估值共享同一个参数 $\theta$。

$$Q(s_1,a_1;\theta)=\theta,\qquad Q(s_2,a_2;\theta)=3\theta$$

初始条件为 $\theta=1,\quad r=0,\quad \gamma=0.5$。先计算旧目标，再更新参数并重新计算目标。

$$y_{\mathrm{old}}=0+0.5\times3=1.5$$

$$\theta_{\mathrm{new}}=1+0.1(1.5-1)\times1=1.05$$

$$y_{\mathrm{recomputed}}=0.5\times3\times1.05=1.575$$

`no_grad()` 阻断当前计算图的梯度，不会冻结网络参数，也不会阻止下一次重新计算目标。

### Deadly Triad

$$\text{Function Approximation}+\text{Bootstrapping}+\text{Off-policy}$$

三者分别对应共享参数近似价值、用下一状态估计构造目标、以及行为策略与目标策略不同。它们结合可能带来不稳定甚至发散风险，但不是“所有 DQN 必然发散”的结论。

## 4B-2：Experience Replay

经验池保存历史 transition：

$$e_t=(s_t,a_t,r_{t+1},s_{t+1},\text{terminated}_t)$$

本例使用 `deque(maxlen=3)` 自动淘汰最旧经验，再用 `random.sample` 抽取 mini-batch。一次 batch 内无放回；同一条经验可以在多次更新中重复使用。

Replay 的作用是降低训练样本的时间相关性、复用历史经验。它不保证严格 i.i.d.，也不能单独固定 TD target。

本例 batch size 与池容量都为 3，每次更新抽到池内全部经验，只改变排列。这足以演示数据流和 batch 更新，不构成随机抽取少量经验能改善训练效果的实验。

## Online Network 与 Target Network

| 网络 | 职责 | 参数如何变化 |
| --- | --- | --- |
| Online Network， $\theta$ | 当前状态 Q 值预测；环境交互时也用于动作选择 | SGD 梯度更新 |
| Target Network， $\theta^-$ | 为下一状态提供相对稳定的 target | Hard 或 Soft Update |

初始化时把 Online 参数复制到另一个网络，不能让两个变量指向同一个网络对象。现有代码使用 `load_state_dict()` 复制，并对 Target 调用 `requires_grad_(False)`；optimizer 只持有 Online 参数。

非终止样本的 target 改为：

$$y_j=r_j+\gamma\max_{a'}Q(s'_j,a';\theta^-)$$

Target 的前向仍放在 `no_grad()` 中。Replay 改变数据的组织方式，Target Network 减缓目标变化，二者分工不同。

### Hard Update

初始化及每隔 $C$ 次梯度更新时完整复制：

$$\theta^-\leftarrow\theta$$

本例 `C=2`，按 `optimizer.step()` 的执行次数计数，而不是按收集 transition 的次数。两次复制之间 Target 参数保持不变；对于同一条固定 transition，它提供的目标也保持不变。

### Soft Update

每次只混合一部分 Online 参数：

$$\theta_{\mathrm{new}}^{-}=\tau\theta+(1-\tau)\theta_{\mathrm{old}}^{-}$$

取 $\theta=10,\quad \theta_{\mathrm{old}}^{-}=4,\quad \tau=0.01$，得到 $\theta_{\mathrm{new}}^{-}=4.06$。代码以 `target_parameter.lerp_(online_parameter, tau)` 单独演示这个标量混合，不与主例子的 Hard Update 同时使用。

## Batch 的形状与更新公式

当前状态特征维度和动作数都为 2，batch size 为 $B$：

| 张量 | shape | 含义 |
| --- | --- | --- |
| `states`、`next_states` | `(B, 2)` | 当前和下一状态特征 |
| `actions` | `(B,)`，long | 每条经验的动作索引 |
| `rewards`、`terminated` | `(B,)` | 奖励与真正终止标记 |
| `online_net(states)` | `(B, 2)` | 每条状态的全部动作 Q 值 |
| `predictions`、`targets` | `(B,)` | 被训练的旧预测与 target |

NumPy 把状态列表组装成 `float32` 数组，`torch.from_numpy` 转为 Tensor。取动作对应预测的代码为：

```python
predictions = online_net(states).gather(1, actions[:, None]).squeeze(1)
```

`actions[:, None]` 形成 `(B, 1)` 的索引，`gather` 沿动作维选值，`squeeze(1)` 去掉该维。保持预测与 target 同为 `(B,)`，避免意外广播成 `(B, B)`。

用 $d_j$ 表示第 $j$ 条样本是否真正终止。目标先复制奖励，再只对非终止样本加入 bootstrap。

$$y_j=\begin{cases}r_j,&d_j=1\cr r_j+\gamma\max_{a'}Q(s'_j,a';\theta^-),&d_j=0\end{cases}$$

终止样本无需计算下一状态网络输出。代码中的 `[9.0, 9.0]` 是终止后输入的占位值，不能参与 bootstrap。本例 `terminated` 只表示真正终止，不处理环境时间限制的 `truncated`。

每批数据使用一次平均 loss 和一次参数更新：

$$\delta_j=y_j-Q(s_j,a_j;\theta_{\mathrm{old}})$$

$$L(\theta)=\frac{1}{2B}\sum_{j=1}^B\delta_j^2$$

$$\theta_{\mathrm{new}}=\theta_{\mathrm{old}}-\alpha\nabla_\theta L$$

对应 `0.5 * (targets - predictions).square().mean()`。旧预测参与本次 loss，更新后通过新的前向计算得到 `new_predictions`。

### 三条样本的手算练习

聊天练习只给出网络输出，不指定权重和状态；它与后面另行构造的 Replay 网络样本分开演示：

| Sample | reward | terminated | 下一状态 Target Q 值 | 旧预测 | target | TD error |
| --- | --- | --- | --- | --- | --- | --- |
| A | 1 | False | `[1, 2]` | 2.0 | 2.8 | 0.8 |
| B | -1 | False | `[1, 0.5]` | 0.4 | -0.1 | -0.5 |
| C | 2 | True | 不需要 | 1.5 | 2.0 | 0.5 |

$$L=\frac{0.8^2+(-0.5)^2+0.5^2}{2\times3}=0.19$$

## 4A / 4B 的运行与实现边界

在仓库根目录运行，使用已安装 NumPy、PyTorch 的 `.venv`：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m rl_deep.q_network_demo
```

固定经验演示使用 CPU、seed=`7`、buffer capacity=`3`、batch size=`3`、`gamma=0.9`、SGD `lr=0.1` 和 Hard Update `C=2`。三条经验重复输入两遍，前两次样本不足而跳过更新，其后完成四次梯度更新。第 2、4 次后同步 Target。

程序依次打印 4A、Moving Target、batch 手算、Replay 更新及 Soft Update。浮点结果可能显示为 `0.18999998` 或 `4.05999994`，阅读时对照上面的手算值即可；不添加数值接近断言。

文件末尾的注释概括环境交互数据流：

```text
Online 选动作 → 环境产生 transition → Replay 存储和抽样
→ Target 计算 y → Online 计算预测与 loss → SGD 更新 → 定期同步 Target
```

这个演示文件不执行环境交互。固定样本的 loss 输出不能证明完整 DQN 收敛；后续学习安排只在 [TASK](../TASK.md) 维护。

## 4C：完整 CartPole 实现的代码结构

| 文件 | 职责 |
| --- | --- |
| [models.py](models.py) | `QNetwork` 与 `DuelingQNetwork`；输入 4 维状态，输出 2 个动作 Q 值 |
| [replay_buffers.py](replay_buffers.py) | `ReplayBuffer`、`PrioritizedReplayBuffer` 与 `SumTree` |
| [agents/dqn.py](agents/dqn.py) | ε-greedy、目标计算、loss、Adam 更新与 Target 同步 |
| [agents/double_dqn.py](agents/double_dqn.py) | 只改变下一状态的 bootstrap 值计算 |
| [agents/dueling_dqn.py](agents/dueling_dqn.py) | 选择 Dueling 网络，复用普通 DQN 更新 |
| [agents/per_dqn.py](agents/per_dqn.py) | IS 权重、加权 loss、priority 更新和 β 调度 |
| [train.py](train.py) | 四种算法共用的环境交互、训练、保存与绘图 |
| [evaluate.py](evaluate.py) | 加载 checkpoint，以贪心策略独立评估 |
| [compare.py](compare.py) | 复用训练与评估入口，记录各 seed 的原始数据和统计结果 |

普通网络为 `4 → 128 → 128 → 2`，隐藏层使用 ReLU，输出层不加 Softmax。Q 值是累计回报估计，不是动作概率。Dueling 网络在共享特征之后分为 Value / Advantage 两个线性分支。

训练调用链为：`env.step` 产生 transition → Replay 存储 / 抽样 → Agent 更新 → 定期同步 Target。普通 DQN、Double、Dueling 和 PER 分别保留独立 Agent；后面三种是对普通 DQN 的单项改动，没有自动组合成一种算法。

### Maximization Bias 与 Double DQN

带噪声的各动作估计即使分别无偏，取最大值也可能产生高估：

$$\mathbb{E}[\max_a\hat Q(s,a)]\geq\max_a\mathbb{E}[\hat Q(s,a)]$$

普通 DQN 在 Target Network 中同时完成选动作和评价：

$$y_{\mathrm{DQN}}=r+\gamma(1-d)\max_a Q(s',a;\theta^-)$$

Double DQN 用 Online 选动作，再由 Target 评价该动作：

$$a^{\ast}=\arg\max_a Q(s',a;\theta)$$

$$y_{\mathrm{DDQN}}=r+\gamma(1-d)Q(s',a^{\ast};\theta^-)$$

其中 $d$ 为真正终止标记。两种实现通过 `_compute_bootstrap_values` 的差异体现；其余更新复用同一份代码。固定输出例子中，Online 为 `[3, 7]`，Target 为 `[9, 5]`，因此两者 bootstrap 值分别为 `9` 和 `5`；当 `r=1`、`gamma=0.9`、非终止时，target 为 `9.1` 和 `5.5`。

Double DQN 缓解的是过估计偏差，不是用来替代 Target Network 解决 Moving Target，也不保证每次估计更准确。

### Dueling 的 Value / Advantage 分解

`DuelingQNetwork` 使用均值中心化聚合：

$$Q(s,a)=V(s)+A(s,a)-\frac{1}{\lvert\mathcal{A}\rvert}\sum_b A(s,b)$$

Value Stream 输出 `(B, 1)`，Advantage Stream 输出 `(B, 2)`，沿动作维中心化后相加得到 `(B, 2)` 的 Q 值。原始 Advantage 输出整体平移不会影响 Q，真正满足均值为零的是中心化后的 Advantage。这里的 Value 分支也不能直接当作某个特定策略的真实 $V^\pi$。

给定 `V=8`、原始 `A=[4, 2, 0, -2]`，均值为 `1`，中心化后为 `[3, 1, -1, -3]`，最终 `Q=[11, 9, 7, 5]`。

网络类型通过 Agent 的 `network_class` 类属性选择。父类初始化使用这个属性创建 Online 和 Target，不在实例初始化中写死普通网络。

### PER、α 与 β

PER 根据 TD error 更新原始 priority，并计算采样概率：

$$\delta_i=y_i-Q(s_i,a_i;\theta),\qquad p_i=\lvert\delta_i\rvert+\varepsilon$$

$$P(i)=\frac{p_i^\alpha}{\sum_jp_j^\alpha}$$

α 决定采样偏向高 priority 的程度，`alpha=0` 时变为均匀分布。当前实现以 SumTree 保存 $p_i^\alpha$ 的和，采用分层抽样；同一经验可能在一个 batch 中重复出现。普通 Replay 则是均匀无放回抽样。

β 控制抽中之后的 Importance Sampling 修正：

$$w_i=(N P(i))^{-\beta}$$

`N` 是当前池内经验数。`beta=0` 时权重都为 1；未归一化且 `beta=1` 时，可修正相对于均匀经验目标的采样偏差。本实现按当前 batch 的最大权重归一化：

$$\tilde w_i=\frac{w_i}{\max_{j\in\mathrm{batch}}w_j}$$

因此不能直接把最终更新称为严格无偏估计。IS 权重乘在每条经验的 loss 上，不乘 reward，也不修改 TD target。β 按梯度更新次数从 `0.4` 线性增加到 `1.0`，调度长度为 `100000`。

手算例子：`P=[1/8, 1/4, 1/4, 3/8]`、`N=4`、`beta=1`，得到 `w=[2, 1, 1, 2/3]`，最大值归一化后为 `[1, 1/2, 1/2, 1/3]`。

### 实践中的 loss 与更新

4A / 4B 手算例子使用 $\frac{1}{2}\delta^2$。已有 4C 实践代码使用 PyTorch `smooth_l1_loss`，本次整理保持这一选择：

$$\ell(\delta)=\begin{cases}\frac{1}{2}\delta^2,&\lvert\delta\rvert\lt 1\cr \lvert\delta\rvert-\frac{1}{2},&\text{otherwise}\end{cases}$$

普通 DQN、Double 和 Dueling 对 batch 取平均；PER 对每条 loss 加权后取平均：

$$L=\frac{1}{B}\sum_i\tilde w_i\ell(\delta_i)$$

`current_q` 是参数更新前的预测，`targets` 在 `no_grad()` 内计算；`optimizer.step()` 使用 Adam 更新 Online 参数。PER 再使用这批更新前的 TD errors 回写 priority。Adam 是已有实践代码的选择，不与 4A / 4B 的手算 SGD 混为一谈。

### 环境与默认参数

Gymnasium 的 `reset()` 返回 `(state, info)`，`step()` 返回五项。`terminated or truncated` 都结束当前 episode，但 Replay 只保存 `terminated` 作为 bootstrap mask；时间限制截断仍允许使用实际下一状态估计价值。

| 参数 | 默认值 |
| --- | --- |
| 环境、设备、seed | `CartPole-v1`、CPU、`42` |
| 最多 episodes | `1000`；最近 100 回合平均 reward 达到 `475` 时提前结束 |
| 隐藏层、gamma、Adam lr | `128 → 128`、`0.99`、`0.001` |
| Replay capacity、batch size、learning starts | `100000`、`64`、`1000` |
| Target 同步 | 每 `1000` 次环境交互，不是每 `1000` 次梯度更新 |
| ε 调度 | 按探索交互次数，`1.0 → 0.05`，长度 `20000` |
| PER α、priority ε | `0.6`、`1e-6` |

本轮复用现有 Python 3.14.2、NumPy 2.5.4、PyTorch 2.15.0+cpu、Gymnasium 1.4.0、Matplotlib 3.11.2，没有安装或升级依赖。

## 训练、评估与结果保存

以下命令均在仓库根目录运行。四个旧训练脚本合并成一个入口，默认参数保留原设置：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m rl_deep.train --algo dqn --no-show
.\.venv\Scripts\python.exe -X utf8 -B -m rl_deep.train --algo double --no-show
.\.venv\Scripts\python.exe -X utf8 -B -m rl_deep.train --algo dueling --no-show
.\.venv\Scripts\python.exe -X utf8 -B -m rl_deep.train --algo per --no-show
```

可用 `--episodes`、`--seed` 指定回合数与种子。`--no-show` 只关闭交互绘图窗口，仍保存 PNG。新训练默认创建 `rl_deep/results/<算法>_<时间戳>_seed<种子>/`，并打印实际保存路径；也可用 `--output-dir` 指定目录。如果同名模型或曲线已存在，训练会在环境交互前拒绝覆盖。

普通、Double 和 PER 模型用 `--network standard`，正确的新 Dueling 模型用 `--network dueling`：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m rl_deep.evaluate --model rl_deep/results/dqn_cartpole.pth --network standard
```

评估默认 20 回合、起始 seed=`10000`，使用贪心动作；`--model` 是相对于当前工作目录的路径，也支持绝对路径。评估新训练时，把上述模型路径替换为训练打印的路径。

### 保留的历史结果与 Dueling 修复

[results](results) 中保留原有四份 `.pth` 和四张 `.png`，文件名与字节内容不变。模型保存的仍是原始 `state_dict`，移动类定义不改变参数键名。

**旧 `dueling_dqn_cartpole.pth` 实际是普通 QNetwork。** 原父类在初始化时执行 `self.network_class = QNetwork`，覆盖了子类的网络选择；该 checkpoint 只有 `network.*`，没有 `feature.*`、`value_stream.*`、`advantage_stream.*`。旧曲线和模型保留供追溯，不能作为正确 Dueling 实现的对照结果。

本轮将普通网络默认值改为父类的类属性，Dueling 子类选择 Value / Advantage 网络；未用修复后的结果覆盖旧产物。把旧 checkpoint 当 Dueling 加载时，评估入口会明确报错。若仅复查旧模型，可使用 `--network standard`，但这不恢复其 Dueling 实验标签。

## 组件检查与自动测试

保留的三个脚本用于打印观察结果；加了入口保护，导入时不会执行更新，不计入 unittest 测试数：

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m rl_deep.tests.test_buffer
.\.venv\Scripts\python.exe -X utf8 -B -m rl_deep.tests.test_agent
.\.venv\Scripts\python.exe -X utf8 -B -m rl_deep.tests.test_double_agent
.\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s rl_deep/tests -v
```

| 打印脚本 | 重点核对 |
| --- | --- |
| [test_agent](tests/test_agent.py) | CartPole 的 reset、step，两种网络的 batch 维度，Dueling 的 V、原始 A、中心化 A 和最终 Q |
| [test_buffer](tests/test_buffer.py) | 环形覆盖，SumTree 的叶子、采样概率、重复索引、归一化 IS 权重与回写前后的 priority |
| [test_double_agent](tests/test_double_agent.py) | 同一组 Q 值下 DQN 与 Double 的 target 分别为 9.1 和 5.5，真正终止时都为 1，时间截断时保留 bootstrap |

PER 手算演示特意取非零误差、α=1、priority ε=0，让四个叶子恰好为 1、2、2、3。分层抽样的四个区间长度都是 2，同一个叶子可以跨区间，因而能抽到重复索引。β 用两次更新从 0.4 变到 0.7 再到 1，便于看清更新计数。正式实验用上面列出的默认值。

[test_variants.py](tests/test_variants.py) 的自动检查覆盖两个网络的 batch 输出、双分支梯度、SumTree 区间边界、PER 环形覆盖和回写、两种结束条件的存储、文件保护以及中断恢复。

## 4C-5：Deep Q-Learning 综合比较与实验分析

### 在一次更新中，各算法改变了哪一步？

| 算法 | 网络输出 | 下一状态的 bootstrap | 经验抽样 | Smooth L1 Loss |
| --- | --- | --- | --- | --- |
| Vanilla DQN | MLP 输出 Q | Target 选取最大值 | 均匀 | 样本平均 |
| Double DQN | 同上 | Online 选动作，Target 取该动作的值 | 均匀 | 样本平均 |
| Dueling DQN | V 和中心化 A 聚合成 Q | Target 选取最大值 | 均匀 | 样本平均 |
| PER-DQN | MLP 输出 Q | Target 选取最大值 | 按 priority 分层抽样 | 每项乘 IS 权重后求平均 |

这三个改动处理的是不同问题。Double 尝试缓解最大化偏差，Dueling 让不同动作共享状态价值信息，PER 把更多更新机会分给 TD error 较大的经验。因此可以用 Dueling 表示 Q，同时用 Double 构造目标，再对 PER 抽到的样本加权。本次把它们分开，便于观察每种单项改动。

改善某个环节未必能提高最终回报。比如 CartPole 只有两个动作，Dueling 的共享结构能带来多少收益需要实测。大的 TD error 可能来自有学习价值的经验，也可能来自噪声。Double 改变了目标估计，最终动作质量还受探索和训练过程影响。

### 复现实验

在仓库根目录运行第一条命令创建新实验。第二条用于检查或恢复本次记录，单独使用即可。

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -u -m rl_deep.compare --seeds 42 2042 4042 --workers 6
.\.venv\Scripts\python.exe -X utf8 -B -m rl_deep.compare --resume rl_deep/results/comparison_20261213_175154_469094 --workers 1
```

- 第一组为 Dueling / 42。用双分支网络严格加载后完成评估，才开始其余组合。`--workers` 指定后续并行进程上限，默认 4。本次用 6，每个进程使用一个 PyTorch 计算线程。
- 每次训练从头初始化，训练环境按 `seed + episode` 重置，episode 从 1 开始。三组初始状态种子区间互不重叠。每个模型都在相同的 `10000～10019` 上贪心评估，关闭探索和学习。
- 每次运行都保存 [配置](results/comparison_20261213_175154_469094/config.json)。以 [Dueling / 42](results/comparison_20261213_175154_469094/dueling/seed_42) 为例，`training.csv` 保存逐回合回报、累计步数、Avg100、平均 loss、ε 与两种结束标志。前 99 回合的 Avg100 留空，没有更新时 loss 留空。`evaluation.csv` 保存每个评估 seed 的回报。
- `--resume` 核对根配置、各组合配置和完成记录里的 SHA-256。完整组合直接跳过，中断或文件损坏的组合从头重训到 `_retry2` 等新目录。原文件保留，已有汇总发生变化时新报告放在 `report_<时间戳>`。
- `training_seconds` 为单组训练入口的墙钟耗时，含模型与训练图保存，不含独立评估。并行任务会竞争资源，不据此判断算法的计算效率。

### 怎样读这几个数字？

**Training Reward** 是训练时一个 episode 的回报，动作受当时的 ε 和正在更新的网络共同影响。**Avg100** 是最近 100 个完整训练回合的平均值。只有满 100 个回合且均值至少为 475，才触发提前停止。

**Evaluation Reward** 来自固定的最终模型。每个训练 seed 先对 20 个回合求均值，再对三个均值求平均和总体标准差（`ddof=0`）。同一模型在 20 个初始状态上的波动记在 `eval_std`，模型之间的波动记在 `seed_std`。这两种波动回答不同的问题。

选择最终 checkpoint 可以直接观察训练结束时的策略。`best_avg100` 只记录训练中出现过的最高百回合均值，不能据此恢复对应的网络。若要比较最佳 checkpoint，应另设验证集进行选择，保留独立评估集到最后。

### 2026-12-13 实测结果

[逐组明细](results/comparison_20261213_175154_469094/summary.csv) · [跨 seed 汇总](results/comparison_20261213_175154_469094/aggregate.csv) · [模型和逐回合日志](results/comparison_20261213_175154_469094)

每列 seed 是一个单独重训的模型在 20 个固定评估初始状态上的平均回报。最后一列为每个模型平均使用的训练交互步数，四舍五入到整数。

| 算法 | 42 | 2042 | 4042 | 跨 seed 均值 ± 标准差 | 训练达标 | 平均交互步数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla DQN | 293.80 | 107.35 | 89.60 | 163.58 ± 92.36 | 0/3 | 101,871 |
| Double DQN | 500.00 | 412.65 | 500.00 | 470.88 ± 41.18 | 0/3 | 96,472 |
| Dueling DQN | 403.20 | 107.45 | 155.25 | 221.97 ± 129.63 | 0/3 | 81,513 |
| PER-DQN | 169.75 | 178.90 | 103.40 | 150.68 ± 33.64 | 0/3 | 109,199 |

![最终模型的贪心评估、训练期间最高 Avg100 与达标数、实际交互步数](results/comparison_20261213_175154_469094/comparison.png)

**为什么有两个模型评估满分，训练达标数却是零？** 以 [Double / 42](results/comparison_20261213_175154_469094/double/seed_42) 为例，它的最后 100 个训练回合平均 212.21，历史最高百回合平均 305.91。训练时 ε 最低仍为 0.05，网络每步都在变化。评估时冻结最终网络并采用贪心动作，20 个回合全部达到 500。两种口径对应不同策略、状态样本和时间窗口，现有数据无法把差异全部归因于探索。

![四种算法在每个训练回合的 Avg100 跨 seed 均值和标准差](results/comparison_20261213_175154_469094/training.png)

图中实线是各 seed 的 Avg100 均值，阴影为正负一个跨 seed 标准差，虚线是 475。`n` 在有效 seed 数变化时标出。本次全部训练到 1000 回合，从第 100 回合起一直有 3 个有效 seed。共记录 12,000 个训练回合、1,167,166 次训练交互和 240 个评估回合。

- **训练峰值和最终策略可能相差很远。** PER / 4042 的 Avg100 曾到 335.27，最后降到 76.83。PER / 2042 以 418.15 结束，最终模型贪心评估只有 178.90。不能用训练曲线的高点代替最后模型的独立评估。
- **Dueling 波动最大。** 评估均值从 107.45 到 403.20。三份新模型都通过双分支严格加载，检查到了 `feature`、`value_stream` 和 `advantage_stream` 参数。旧模型只有 `network`，已排除在统计之外。
- **相同回合数不保证相同训练量。** 单组交互从 72,453 步到 131,768 步。CartPole 活得越久，每回合可用的更新机会越多。单凭这里的交互总量无法比较达到同一表现所需的样本数。
- **结论范围。** 这三个训练 seed 下，Double 在每组配对评估中均高于 Vanilla。没有单独测量 Q 值高估量，也没有做多环境验证，因此不能由回报差异直接推断机制成因或普遍排名。

## 4D-1：从两个离散动作到六维连续动作

CartPole 的状态是四维连续向量，动作只有 LEFT 和 RIGHT。网络可以直接接受连续的状态输入，输出两个动作各自的 Q 值。难点出现在**动作**也连续时。

假设机械臂末端的归一化速度指令为

$$a=(v_x,v_y,v_z,\omega_x,\omega_y,\omega_z)\in[-1,1]^6.$$

如果每个维度只取 $K$ 档，独立组合 $d$ 个维度后，动作数是 $\lvert\mathcal{A}\rvert=K^d$。

| 每维档数 $K$ | 六维动作总数 | 每次都输出所有 Q 值时的输出维数 |
| --- | ---: | ---: |
| 3 | 729 | 729 |
| 5 | 15,625 | 15,625 |
| 11 | 1,771,561 | 1,771,561 |
| 21 | 85,766,121 | 85,766,121 |

以 $K=3$ 为例，每维只能选 $-1,0,1$。粗网格会损失精度，增加档数又使组合数迅速增长。即使能承担输出层的计算成本，也要考虑有多少种动作能被充分探索。

| Q-network 的接口 | 一次前向能回答什么 | 贪心动作如何得到 |
| --- | --- | --- |
| $s\mapsto Q_\theta(s,\cdot)$ | 有限集合中每个动作的估值 | 沿动作维取 `argmax` |
| $(s,a)\mapsto Q_\theta(s,a)$ | 某个指定动作的标量估值 | 在允许的动作集合上进行优化 |

第二种网络可以为 $a=(0.1,0,-0.2,0,0.1,0)$ 打出 5.3 分。要知道有没有更好的动作，仍要解

$$a^{\ast}=\arg\max_{a\in[-1,1]^6}Q_\theta(s,a).$$

这也影响训练。DQN 的非终止 target 中有 $\max_{a'}Q_{\theta^-}(s',a')$，每条样本都需要下一状态的最大估值。连续动作下，直接沿输出维取最大值的做法不再适用。一个自然的思路是学习从状态直接产生动作的函数 $a=\mu_\theta(s)$。

## 4D-2：Value-based 与 Policy-based

给定同一个 CartPole 状态，下面两个长度为 2 的向量含义不同。

| 输出 | 数值 | 如何选动作 |
| --- | --- | --- |
| $Q_\theta(s,\cdot)$ | `[2.4, 3.7]` | 贪心选 RIGHT，因为 $3.7>2.4$ |
| $\pi_\theta(\cdot\mid s)$ | `[0.2, 0.8]` | 独立重复采样时，约 80% 选 RIGHT |

DQN 训练中的 ε-greedy 也可能选 LEFT。若探索时从两个动作中均匀采样，且 RIGHT 是唯一的最大值动作，那么选 LEFT 的概率为 $\varepsilon/2$。这里随机性由外部探索规则引入。随机策略直接学习条件分布，概率随状态和策略参数变化。

- **Deterministic Policy** 给定状态输出一个动作 $a=\mu_\theta(s)$，训练时可另外引入探索噪声。
- **Stochastic Policy** 给定状态输出分布参数，按 $a\sim\pi_\theta(\cdot\mid s)$ 采样。离散动作可以用类别分布，连续动作可以用高斯分布。连续情形下 $\pi_\theta(a\mid s)$ 通常表示密度。

### 保留的练习：机械臂沿 x 方向平均移动得太快

给定 $v_x\sim\mathcal{N}(0.5,0.1^2)$，应该先调整哪个参数？

> 当时的回答是均值偏大和标准差过小可能共同导致移动过快，优先调小均值，再按需调整标准差。

优先调小均值的方向正确。对这个未经变换的高斯分布， $\mathbb{E}[v_x]=\mu=0.5$。把 $\sigma$ 从 0.1 改为 0.05，平均速度分量仍是 0.5，样本更集中。把 $\mu$ 改为 0.3，分布中心才会移到 0.3。若问题是偶尔出现幅度很大的动作，则还要看分布尾部和动作边界。实际有界控制可使用 `tanh` 等变换，变换后的均值需要另行计算。

### 策略优化的目标

DQN 根据 TD target 更新所选动作的估值。换成策略网络以后，环境提供的是互动过程中的奖励，很少直接给出一个正确的动作概率向量。可以把优化目标写成策略产生的轨迹上的期望回报

$$J(\theta)=\mathbb{E}_ {\tau\sim\pi_\theta}\left[\sum_{t=0}^{T-1}\gamma^t r_{t+1}\right].$$

这里 $\tau$ 包含初始状态、策略采样的动作和环境产生的转移。如何通过采样轨迹估计 $\nabla_\theta J(\theta)$，是进入 Policy Gradient 时要解决的问题。

## 4D-3：从 DQN 走向 Actor-Critic

假设两次实际回报都是 5。若当前策略在第一个状态通常能得到 2，这次比预期高 3。若在第二个状态通常能得到 20，这次比预期低 15。**同一个回报，在不同状态下可能提供相反的学习信号。**

Actor 负责策略。Critic 估计价值，帮助判断当前动作相对预期的表现。对给定策略 $\pi$，有

$$V^\pi(s)=\mathbb{E}_\pi[G_t\mid S_t=s]$$

$$Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a]$$

$$A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).$$

### 两种 Advantage 估计

| 估计方式 | 公式 | 信息来源 |
| --- | --- | --- |
| Monte Carlo | $\hat A_t^{\mathrm{MC}}=G_t-V_\phi(s_t)$ | 从当前时刻起的采样回报 |
| One-step TD | $\hat A_t^{\mathrm{TD}}=r_{t+1}+\gamma(1-d_t)V_\phi(s_{t+1})-V_\phi(s_t)$ | 一步奖励与下一状态估值 |

这里 $d_t$ 表示真正终止。MC 例子中，Actor 以 `[0.3, 0.7]` 采样并选中 RIGHT，Critic 预测 8，实际回报为 10，所以 $\hat A_t=2$。TD 估计可以更早得到，但依赖 Critic 的预测质量。若 $V_\phi=V^\pi$，一步 TD error 在给定 $(s_t,a_t)$ 下的条件期望等于真实 Advantage。

### 最终手算题

已知当前估值 $V_\phi(s_t)=5$ 和下一状态估值 $V_\phi(s_{t+1})=7$。本步奖励为 $r_{t+1}=2$，折扣因子为 $\gamma=0.9$，下一状态未终止。

$$y_t=2+0.9\times 7=8.3,\qquad \delta_t=y_t-5=3.3.$$

你的答案是 **3.3，倾向于提高本次所选动作的概率**。在简单的随机策略 Actor-Critic 中，可以把同一个信号用于两个不同的更新。

- Critic 把 $y_t$ 当成本次更新的固定目标，最小化 $\frac{1}{2}(y_t-V_\phi(s_t))^2$，推动旧估值 5 向 8.3 靠近。更新后的估值需要重新前向计算。
- Actor 把 $\delta_t$ 当作固定权重，沿 $\delta_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)$ 更新策略。正号鼓励这个动作，单个样本无法证明它最优。

若这一步真正终止，target 只剩奖励 2， $\delta_t=2-5=-3$。若仅触及时间限制，仍可从最后的有效 observation 计算 bootstrap，本题仍得到 3.3。

### Dueling DQN 的两个分支为什么不同于 Actor-Critic？

| 比较点 | Dueling DQN | 随机策略 Actor-Critic 示例 |
| --- | --- | --- |
| 网络输出 | 两个分支聚合成每个动作的 Q 值 | Actor 给出动作分布，Critic 给出状态估值 |
| 动作来源 | 对 Q 值贪心选择或 ε-greedy | 从 Actor 的分布采样 |
| 分支怎样学习 | 用同一个 Q 的 TD loss 训练两个分支 | 策略目标更新 Actor，价值损失更新 Critic |
| Advantage 的中心 | 示例中按动作做均匀平均 | 真实 $A^\pi$ 在策略分布下期望为零 |

Dueling 中心化后， $V$ 等于各动作 Q 值的算术平均。对非均匀策略， $V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$ 使用策略概率加权。Dueling 没有单独学习策略的 Actor。Actor 和 Critic 即使共享特征层，也仍有各自的学习目标。

## RL-4 总结

| 阶段 | 核心问题 | 对照例子 |
| --- | --- | --- |
| 4A | 网络参数更新怎样改变 Q 值？ | 旧预测 3，目标 3.25，SGD 后预测 3.125 |
| 4B | 如何降低样本相关性、减缓目标漂移？ | Replay 改变抽样，Target 定期同步 |
| 4C | 在 DQN 的哪个环节改进？ | Double 改目标，Dueling 改结构，PER 改抽样和加权 |
| 4D | 如何从动作估值转向直接学习决策？ | 策略产生动作，价值估计帮助判断表现 |

回到 CartPole，下一步可以从 `[0.2, 0.8]` 出发，考察策略如何给整条轨迹分配概率，以及这个概率怎样影响 $J(\theta)$。

## 来源

本章沿用已读取的 [RL-4B 分享快照](https://chatgpt.com/share/6af8876a-d500-83e8-88c3-1abeba195ae0)，并按本地实际代码说明张量形状、终止处理和梯度更新计数。文档写法参考 [ML-Notes 的章节 README](https://github.com/zzZYHarold/ML-Notes/blob/main/neural-network/README.md)。

4C 理论与实践来自已读取的 [RL-4C 最新分享快照](https://chatgpt.com/share/6b007e3a-f690-83e8-be0d-1e05bf68bb1e)。以本地实际实现及本轮验证区分讨论内容、已有实验和修复状态。

4D 的六维动作、速度分布与 TD Advantage 练习来自 [RL-4D 分享快照](https://chatgpt.com/share/6b1e68f6-da80-83ee-a7a7-2047c88960cc)。
