# 使用无模型强化学习进行展示广告的预算约束出价

*Budget Constrained Bidding by Model-free Reinforcement Learning in Display Advertising*

Di Wu、Xiujun Chen、Xun Yang、Hao Wang、Qing Tan、Xiaoxun Zhang、Jian Xu、Kun Gai，阿里巴巴集团。CIKM 2018，意大利都灵。[论文 DOI](https://doi.org/10.1145/3269206.3271748) · [原论文 PDF](Budget%20Constrained%20Bidding%20by%20Model%20Predictive%20Control.pdf)

> 译注：本地 PDF 文件名含 Model Predictive Control。译文标题与内容以 PDF 首页的 Model-free Reinforcement Learning 为准。

## 摘要

实时竞价（RTB）是在线展示广告的重要机制。针对每次页面访问给出合适的出价，对营销效果至关重要。预算约束出价是 RTB 的典型场景，广告主希望在预设预算内最大化赢得展示的总价值。拍卖环境复杂且变化快，最优出价策略难以推导。本文把问题表述为马尔可夫决策过程，提出无模型强化学习框架。分析表明，关键资源受约束时，环境给出的即时奖励会误导学习。为此我们为受约束强化学习提出一种奖励函数设计方法，并用深度神经网络学习合适的奖励，以有效学习最优策略。先前基于模型的方法存在扩展困难，本文框架更便于部署在大规模工业系统。两个真实数据集上的实验验证了该框架的效果。

**学科分类。** 计算广告、强化学习。**关键词。** RTB、展示广告、出价优化、强化学习。

## 1 引言

近年来，在线展示广告已成为重要产业，仅美国市场在 2017 年上半年的相关收入就达到 176 亿美元 [1]。实时竞价 [28, 30] 是其中的重要机制。广告主可以对一次展示机会出价，最高出价者赢得机会、展示广告并获得相应价值，同时支付一定费用。展示价值一般与广告点击、转化等期望结果关联，费用取决于采用的拍卖机制。本文着重讨论第二价格拍卖 [12]，胜者支付第二高出价。方法也适用于 Vickrey–Clarke–Groves（VCG）等机制 [25]。

RTB 中，广告主通常希望在一定预算下最大化赢得展示的总价值。预算约束出价提供了自动化方案。广告主可以设定预算及最大化点击量或转化量等目标，由策略替其在各次展示机会中出价。它简化营销决策并提高效率，Google、Facebook、阿里巴巴等平台都提供这类策略。

预算约束出价本质上是背包问题 [21]。Zhang 等人 [31] 证明，在第二价格拍卖中，最优出价呈 $v/\lambda$ 的形式，其中 $v$ 为展示价值，$\lambda$ 把展示价值映射到出价尺度。展示越有价值，出价越高。$\lambda$ 偏大时出价偏低，预算可能花不完。$\lambda$ 偏小时出价偏高，预算可能过早耗尽，错过之后更有价值的展示。实际 RTB 环境中，成千上万不同的广告主争夺相同的展示机会，市场高度动态且难以预测。广告主也会调整预算、受众等设置，因此最优 $\lambda$ 很难取得。

已有研究分为两类。第一类采用理论出价公式，动态调节 $\lambda$。一个办法是让 $\lambda$ 随预算花费变化，因为它决定消费速度。但什么节奏最好，仍是开放问题 [33]。第二类把拍卖过程写成马尔可夫决策过程（MDP）[27]，让动作为直接生成出价。Cai 等人 [8] 尝试用强化学习求解，但基于模型的实现要存储状态转移矩阵并做动态规划，计算成本超出了真实平台可承受的范围。

本文采用无模型强化学习，训练智能体逐步调节 $\lambda$，再按公式生成展示级出价。智能体学习适应非平稳环境，让 $\lambda$ 尽量接近最优值，因此既利用最优出价的理论形式，又避免基于模型的强化学习带来的高计算成本。

训练时我们发现，仅依靠即时奖励容易收敛到次优解。奖励忽略预算约束，智能体在每一步都倾向于降低 $\lambda$ 以多拿眼前的奖励。本文设计新的奖励，并根据状态动作价值的分布调整 $\epsilon$-greedy 策略的探索概率。大规模真实数据上的关键指标优于已有强化学习出价策略。主要贡献如下：

1. 据作者所知，本文首次为预算约束出价提出无模型强化学习方法，相比已有启发式和基于模型的方法有明显优势。
2. 提出能让智能体更高效接近最优策略的奖励设计，也可用于其他受资源约束的强化学习。
3. 提出结合深度网络、无模型强化学习及策略优化改进的 DRLB 框架，已在工业规模广告系统部署和验证。

第 2 节介绍背景。第 3 节介绍建模、奖励与探索策略。第 4 节为实验，第 5 节为相关工作，第 6 节总结。

## 2 背景

### 2.1 预算约束出价

在一天等给定时间段内，$N$ 次展示机会按序到来。用 $i$ 表示第 $i$ 次机会。广告主根据展示价值 $v_i$ 出价 $b_i$，与其他人实时竞争。最高出价赢得展示，获得价值并产生费用 $c_i$。第二价格拍卖中，费用取决于第二高出价。过程在总花费达到预算上限 $B$，或全部机会已进入拍卖时结束。设 $x_i$ 表示是否赢得展示 $i$，则目标为

$$
\max_{x_i\in\{0,1\}}\sum_{i=1}^{N}x_i v_i
\quad\text{s.t.}\quad \sum_{i=1}^{N}x_i c_i\le B.
\tag{1}
$$

Lin 等人 [21] 将其表述为背包问题。Zhang 等人 [31, 32] 证明，在第二价格拍卖下，最优出价具有以下形式：

$$
b_i=v_i/\lambda.
\tag{2}
$$

当提前知道展示机会的序列时，可用贪心近似算法 [10] 求得最优 $\lambda^*$。真正的实时出价无法看到未来候选展示，各广告主又不断变化，使拍卖环境高度非平稳，因此难以得到 $\lambda^*$。

### 2.2 强化学习与约束马尔可夫决策过程

强化学习源于行为主义心理学。智能体通过依次采取动作、观察后果并改变行为，以最大化累计回报。通常将其表示为 MDP，包含状态空间 $S$、动作空间 $A$、转移规律 $T:S\times A\to P(S)$、即时奖励 $r:S\times A\to\mathbb R$ 和折扣因子 $\gamma\in[0,1]$。$P(S)$ 是在 $S$ 上的概率分布集合。策略 $\pi:S\to P(A)$ 给出各状态下的动作分布。

智能体与环境交互，生成轨迹 $(s_1,a_1,r_1,\ldots,s_T,a_T,r_T)$。$T=\infty$ 时是无限时域，否则是分回合过程。折扣累计回报 $R=\sum_{t=1}^T \gamma^{t-1}r_t$。目标是最大化从初始状态起的期望回报：

$$
\pi^*=\arg\max_\pi \mathbb E[R\mid\pi].
\tag{3}
$$

与环境交互还可能产生 $K$ 种费用，令 $c_k:S\times A\to\mathbb R$，$C_k=\sum_t\gamma^{t-1}c_{k,t}$。约束马尔可夫决策过程（CMDP）[3] 增加了费用限制：

$$
\max_\pi \mathbb E[R\mid\pi]\quad
\text{s.t.}\quad \mathbb E[C_k\mid\pi]\le b_{C_k},\quad k=1,\ldots,K.
\tag{4}
$$

其中 $b_{C_k}$ 为第 $k$ 种费用上限。

## 3 方法

一个直接的想法是将预算约束出价写成 CMDP，对每个展示机会采取一个出价动作，并用总预算约束。实际系统难以采用这种做法。CMDP 的策略优化通常使用基于模型的强化学习，特别是线性规划 [3, 11, 14, 16]。它事先需要知道或预测转移规律 $T$，而高度非平稳的 RTB 环境难以预测。同时这类方法计算昂贵，广告主一天面对的展示机会可能以十亿计。

受最优出价理论 [31] 启发，我们在 CMDP 中控制 $\lambda$，用无模型强化学习求解。具体采用深度 Q 网络（DQN）[24]，即 Q 学习的一种变体。Q 学习迭代更新 $Q(s_t,a_t)$，衡量在状态 $s_t$ 采取动作 $a_t$ 的价值，DQN 用深度神经网络表示这个函数。因为只用即时奖励会忽略预算并得到次优策略，我们设计新奖励，并改进 $\epsilon$-greedy 在利用和探索间的平衡。

### 3.1 建模

令 $\gamma=1$。一个回合通常对应一天，以预算 $B$ 和初始值 $\lambda_0$ 开始。智能体固定执行 $T$ 步，步之间通常相隔 15 分钟。在第 $t$ 步观测 $s_t$，用 $a_t$ 把 $\lambda_{t-1}$ 调为 $\lambda_t$，该时间段内对机会 $i$ 出价 $v_i/\lambda_t$。窗口内赢得展示的价值构成即时奖励 $r_t$，相应支出为 $c_t$。智能体要满足 $\sum_t c_t\le B$，同时最大化 $\sum_t r_t$。

![预算约束出价中的参数控制流程](Budget%20Constrained%20Bidding%20by%20Model%20Predictive%20Control_files/figure-1.png)

图 1. 预算约束出价中的 $\lambda$ 控制。（A）智能体训练。（B）线上预测。

- **状态 $S$。** 用七个量表示竞价环境与投放状态：当前步 $t$、剩余预算 $B_t$、剩余调节次数 $\mathrm{ROL}_t$、预算消耗率 $\mathrm{BCR}_t=(B_t-B_{t-1})/B_{t-1}$、上一窗口赢得展示的千次展示成本 $\mathrm{CPM}_t$、竞价胜率 $\mathrm{WR}_t$、上一窗口赢得展示的总价值 $r_{t-1}$，价值可用点击或转化等表示。
- **动作 $A$。** 为 $\lambda$ 设定若干调整幅度。动作 $a$ 将参数变为 $\lambda_t=\lambda_{t-1}(1+\beta_a)$。
- **转移 $T$。** 采用无模型强化学习，求策略时无需显式估计转移概率。
- **奖励与费用。** 设 $I_t$ 为窗口 $[t,t+1)$ 的机会集合，则奖励 $r_t=\sum_{i\in I_t}x_i v_i$，费用 $c_t=\sum_{i\in I_t}x_i c_i$。
- **折扣 $\gamma$。** 只关心预算内的累计总回报，奖励和费用都不按时间折扣。

写出分回合 CMDP 仍未解决问题。即时奖励可能使策略趋于次优，DQN 的探索有时也不够高效。下面分别讨论。

### 3.2 奖励函数设计

#### 3.2.1 即时奖励的陷阱

即时奖励是当期赢得展示的总价值。参数 $\lambda$ 越小，出价越激进，当期赢得的展示越多，即时回报通常随之增加。于是智能体会反复降低 $\lambda$，得到次优策略。原因有两点。

1. **奖励忽略预算。** 开始阶段为争夺展示花掉过多预算，全天结果可能变差，但即时奖励并未考虑预算的机会成本。
2. **早期偏好与探索不足。** 训练初期，当期奖励强烈影响 $Q$。大即时奖励的动作容易获得较高评分。原表述没有惩罚，智能体难以改掉倾向。一旦早期耗尽预算，后续的高价值展示无法参与，也很难探索出好的动作序列。已有 CMDP 工作会把 $r_t+\alpha c_t$ 用作奖励；选择能平衡费用和最终效果的 $\alpha$ 需要额外调试。

#### 3.2.2 用回合回报设计奖励

新奖励应能自然反映资源约束，易于实现，并可推广到其他任务。整个回合获得的回报能告诉我们智能体总体做得怎样，可以把它用来监督回合中的每个状态动作对。由于回合回报同时由多个动作决定，为减轻其他动作的干扰，我们为同一状态动作对取已见过回合中的最大回报。记原始即时奖励为 $r$，新奖励为 $\bar r$：

$$
\bar r(s,a)=\max_{e\in E(s,a)} \sum_{t=1}^{T} r_t^{(e)}.
\tag{5}
$$

$E(s,a)$ 指曾在状态 $s$ 执行动作 $a$ 的回合集合。利用问题的回合结构，策略优化中持续更新新奖励。它也可推广到其他资源约束强化学习问题，如 [Gold Miner](https://www.crazygames.com/game/gold-miner) 中，在单位时间内带来更高价值的动作会获更大强化。

人们可能关心新奖励是否保留原奖励的最优策略。作者证明，当 MDP 是确定性的、只有一个初始状态且步数固定时，答案是肯定的。

**定理 3.1。** 若固定 $T$ 步的确定性 MDP 仅有一个初始状态 $s_1$，则以 $\bar r$ 为奖励得到的最优策略 $\pi_{\bar r}^*$ 也是原即时奖励 $r$ 下的最优策略。作者在证明中省略花费函数和预算符号，最优策略仍需满足预算。

**证明。** 令 $V_u^\pi$ 表示用奖励 $u$ 评价策略 $\pi$ 的回报。对新奖励最优策略的轨迹，由于只有一个初始状态，式（5）中任一可行回合的总回报都不超过原奖励最优值。因此

$$
\bar r(s_i,\pi_{\bar r}^*(s_i))\le V_r^{\pi_r^*},\quad i=1,\ldots,T.
\tag{6}
$$

对各步求和，有

$$
V_{\bar r}^{\pi_{\bar r}^*}=\sum_{i=1}^T\bar r(s_i,\pi_{\bar r}^*(s_i))\le T V_r^{\pi_r^*}.
\tag{7}
$$

等号成立当且仅当轨迹上每个新奖励都达到原回报的最优值。另一方面，$\pi_r^*$ 生成的回合本身取得最优回报。该轨迹上每个对都出现在这个最优回合里，按式（5），新奖励也达到该回报，所以

$$
V_{\bar r}^{\pi_r^*}=\sum_{i=1}^T\bar r(s_i,\pi_r^*(s_i))=T V_r^{\pi_r^*}.
\tag{8}
$$

$\pi_{\bar r}^*$ 在新奖励下最优，因此

$$
V_{\bar r}^{\pi_{\bar r}^*}\ge V_{\bar r}^{\pi_r^*}=T V_r^{\pi_r^*}.
\tag{9}
$$

式（7）和式（9）取等。原文由此得出，在每个状态上，$\pi_{\bar r}^*(s_i)$ 也是按原奖励 $r$ 衡量的最优动作。由此得到定理。原文符号同时使用两种形态的 $r$，这里用 $\bar r$ 区分新奖励。

### 3.3 自适应 $\epsilon$-greedy 策略

DQN 通常以概率 $1-\epsilon$ 选价值最大的动作 $a^*=\arg\max_a Q(s,a)$，以概率 $\epsilon$ 随机探索。$\epsilon$ 由大到小退火。下降太快容易探索不足，下降太慢又拖延收敛。

最优出价理论给每一步 $t$ 对应的目标 $\lambda_t^*$。在当前状态下，理想动作应该把 $\lambda$ 调到尽可能接近它的位置。动作按调整幅度 $\beta_a$ 排序时，离理想动作越远，预期价值应越低，因此作者预期 $Q$ 近似单峰，如图 2(a)。出现图 2(b) 一类非单峰形态，作者认为当前价值估计可能有问题，提高 $\epsilon$ 鼓励该状态下的探索。实践中，这个方法在预算约束出价任务上通常效果良好。

![动作价值随参数调整率变化的两种情况](Budget%20Constrained%20Bidding%20by%20Model%20Predictive%20Control_files/figure-2.png)

图 2. 训练中的动作价值分布示例。（a）正常单峰。（b）异常形态。

### 3.4 深度强化学习出价（DRLB）

DRLB 构建在 DQN [24] 上，状态动作价值函数 $Q$ 用参数为 $\theta$ 的神经网络表示。交互流程见图 3。第 $t$ 步，智能体按自适应策略在 $s_t$ 下选择 $a_t$，使用更新后的 $\lambda_t$ 依式（2）出价。环境给出后续奖励和新状态。智能体从经验中抽取 $(s,a,s',\bar r(s,a))$ 的小批量样本，求损失并用梯度下降更新 $\theta$。完整过程见算法 1。

新奖励不能在每次交互时直接从环境读到。对工业级系统，存储所有 $(s,a)$ 的最大回报不现实，所以另外用参数为 $\eta$ 的网络预测它，称作 RewardNet。在 DRLB 中，RewardNet 与 $Q$ 并行学习，训练见算法 2。

**算法 1. 深度强化学习出价。**

1. 初始化容量 $N_1$ 的经验池 $D_1$，随机初始化 $Q$ 的参数 $\theta$，复制到目标网络 $\theta^-=\theta$。
2. 每个回合初始化 $\lambda_0$，按式（2）出价。每步先用历史数据训练 RewardNet，观察 $s_t$，按自适应策略取 $a_t$，更新 $\lambda$ 并出价。
3. 用 RewardNet 获得训练奖励 $\bar r_t$，观测 $s_{t+1}$，将 $(s_t,s_{t+1},a_t,\bar r_t)$ 放入 $D_1$。
4. 从 $D_1$ 抽样。终止状态的目标 $y_j=\bar r_j$，其他状态的目标 $y_j=\bar r_j+\gamma\max_{a'}Q(s_{j+1},a';\theta^-)$。用 $(y_j-Q(s_j,a_j;\theta))^2$ 更新 $\theta$。每 $C$ 步将主网络参数复制到目标网络。
5. 回合结束后保存 RewardNet 所需数据。

**算法 2. 学习 RewardNet。**

1. 初始化容量 $N_2$ 的经验池 $D_2$、随机参数 $\eta$、以及容量 $N_3$ 的奖励字典 $M$。
2. 每个回合置临时集合 $S$ 为空、累计回报 $V=0$。每步若 $D_2$ 已够一个小批次，从经验中共取 $(s_j,a_j,M(s_j,a_j))$，用 $(R(s_j,a_j;\eta)-M(s_j,a_j))^2$ 更新网络。
3. 观察状态，智能体执行动作，从环境获得原即时奖励 $r_t$，累加 $V\leftarrow V+r_t$，将 $(s_t,a_t)$ 放进 $S$。
4. 回合结束，对每个 $(s_j,a_j)\in S$ 更新 $M(s_j,a_j)\leftarrow\max(M(s_j,a_j),V)$，并保存到 $D_2$。若超出 $N_3$，用 LRFU [18] 删除旧键。

> 译注：算法 2 原框先以 $D_2$ 的长度为条件且向 $D_2$ 写入监督条目，抽样语句却印为 $D_1$。这处记号在原文中不一致。按数据结构读，DQN 经验池和 RewardNet 监督池各有用途。

![DRLB 的智能体、奖励网络和竞价环境](Budget%20Constrained%20Bidding%20by%20Model%20Predictive%20Control_files/figure-3.png)

图 3. 深度强化学习出价的交互流程。

## 4 实验结果

本节首先介绍实验设置和实现细节，然后在两个大型数据集上比较 DRLB、基线和 RLB [8]，最后分析奖励与自适应探索的效果。

### 4.1 实验设置

#### 4.1.1 数据集

数据集 A 来自中国一家大型电商广告平台，含 2018 年 1 月连续 10 天的 20 亿次展示及其预估 CTR。数据集 B 使用 [iPinYou 数据](http://data.computational-advertising.org)，用 [8] 中相同的模型补充预估 CTR。两个数据集的前 7 天训练，后 3 天评估。一天为一个回合，每回合 96 个时间步，步间隔 15 分钟。

数据集 A 的环境可能每天显著变化。例如服装等类目在妇女节等节假日遇到突发流量和更激烈的竞价，广告主也会相应调整预算和活动配置。

#### 4.1.2 指标

目标是最大化获量展示的总价值。展示价值与点击或转化等期望行为关联，可用获量展示的预估 CTR 总和或实际点击量衡量。A 记录赢和输的机会，输掉的机会没有点击观测，所以使用预估 CTR。已知全回合的候选价值 $v_i$、成本 $c_i$ 后，可用贪心近似 [10] 获得离线参照 $\lambda^*$ 与 $R^*$。用当前策略获得的 $R$ 除以 $R^*$ 进行评估。B 中候选展示的点击结果已知，用实际点击数比较。

#### 4.1.3 对照方法

1. **固定线性出价（FLB）。** 使用固定 $\lambda_0$，做法直接且常用于工业。

$$
\mathrm{bid}=v_i/\lambda_0.
\tag{10}
$$

2. **预算平滑线性出价（BSLB）[15]。** 将固定出价式与预算消耗信号 $\Delta$ 结合。$\Delta$ 是回合剩余时间比例除以剩余预算比例。剩余预算比例比剩余时间小，$\Delta$ 变大、出价降低，反之提高。

$$
\mathrm{bid}=\frac{v_i}{\lambda_0\Delta}.
\tag{11}
$$

3. **强化学习出价（RLB）[8]。** 把对每个机会直接出价当作 MDP 动作，采用基于模型的强化学习，在预算约束下最大化获得的展示价值。

#### 4.1.4 实现细节

$Q$ 和 RewardNet 均为全连接网络，各有三层隐藏层，每层 100 个节点。小批量 32，经验池 100,000。七个动作的 $\lambda$ 调整率分别为 −8%、−3%、−1%、0%、1%、3%、8%。每步调节 $\lambda$。原文给出 $\epsilon$ 初值 0.9、末值 0.05，并报告每步的经验设定为 $\max(0.95-r_\epsilon t,0.05)$，其中 $r_\epsilon$ 控制退火速度。遇到非单峰的估值，提高探索概率至 $\max(\epsilon,0.5)$。目标网络每 $C=100$ 步同步，学习率 0.001，动量 0.95。

### 4.2 数据集 A 的实验结果

FLB、BSLB、DRLB 每回合需要一个 $\lambda_0$，可用上一回合的离线最优 $\lambda^*_{\mathrm{prev}}$ 初始化。因为环境和投放设置每日不同，它会偏离当前回合的 $\lambda^*$。按 $(\lambda_0-\lambda^*)/\lambda^*$ 把活动分成 9 组。

**表 1. 数据集 A 中按初值偏差分组的 $R/R^*$。**

| 初值偏差 | 活动数 | FLB | BSLB | RLB | DRLB | 相对 FLB | 相对 BSLB | 相对 RLB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [−100%, −80%) | 43 | 0.436 | 0.525 | 0.430 | 0.878 | 101.38% | 67.24% | 104.19% |
| [−80%, −40%) | 89 | 0.434 | 0.647 | 0.800 | 0.884 | 103.69% | 36.63% | 10.50% |
| [−40%, −20%) | 66 | 0.697 | 0.901 | 0.927 | 0.945 | 35.58% | 4.88% | 1.94% |
| [−20%, 0%) | 41 | 0.863 | 0.936 | 0.965 | 0.953 | 10.43% | 1.82% | −1.24% |
| [0%, 20%) | 39 | 0.825 | 0.925 | 0.944 | 0.950 | 15.15% | 2.70% | 0.64% |
| [20%, 40%) | 48 | 0.491 | 0.947 | 0.895 | 0.948 | 93.08% | 0.11% | 5.92% |
| [40%, 80%) | 85 | 0.391 | 0.904 | 0.832 | 0.928 | 137.34% | 2.65% | 11.54% |
| [80%, 160%) | 57 | 0.307 | 0.813 | 0.709 | 0.924 | 200.98% | 13.65% | 30.32% |
| [160%, ∞) | 32 | 0.291 | 0.668 | 0.618 | 0.904 | 210.65% | 35.33% | 46.28% |
| 平均 | — | 0.526 | 0.807 | 0.791 | 0.924 | 100.92% | 18.33% | 16.80% |

DRLB 在绝大多数分组超过三个对照，论文分别报告总体提升 100.92%、18.33%、16.80%。初值偏差变大时，其他方法下降明显，DRLB 仍能得到较好的结果。在 [−20%, 0%) 一类偏差小的分组，各方法表现都较好。在 [−100%, −80%) 组，DRLB 为 0.878，而 FLB、BSLB、RLB 分别为 0.436、0.525、0.430。

测试环境可能与训练环境差别很大，预算、市场价等旧统计量可能失效。FLB 使用固定参数，无法感知变化，表现最差。RLB 假设市场价分布固定，再按该分布求出价策略，因此响应偏弱。BSLB 和 DRLB 都能适应变化。DRLB 同时利用更多竞价信息，比分配规则只看预算和时间的 BSLB 更灵活。式（11）在当天初期对时间变化不够敏感，DRLB 的状态表示有助于及时调整。

### 4.3 数据集 B 的实验结果

**表 2. iPinYou 上 DRLB 与 RLB 的实际点击。原表口径为 $T=1000$、$c_0=1/16$。**

| 活动 | CTR 模型 AUC | RLB | DRLB | 提升 |
| --- | ---: | ---: | ---: | ---: |
| 1458 | 97.73% | 473 | 474 | 0.2% |
| 2259 | 67.90% | 23 | 22 | −4.3% |
| 2261 | 62.16% | 17 | 15 | −11.8% |
| 2821 | 62.95% | 66 | 66 | 0% |
| 2997 | 60.44% | 119 | 117 | −1.6% |
| 3358 | 97.58% | 219 | 225 | 2.7% |
| 3386 | 77.96% | 109 | 134 | 22.9% |
| 3427 | 97.41% | 307 | 310 | 1.0% |
| 3476 | 95.84% | 203 | 239 | 17.7% |
| 合计 | — | 1536 | 1602 | 4.3% |

9 个活动中有 5 个获得更多点击，整体提升 4.3%。DRLB 表现差于 RLB 的活动通常有较低的 CTR 预测 AUC。DRLB 基于预估 CTR 表示展示价值，并对该价值做线性出价，所以预测质量低时表现可能偏弱。作者认为 CTR 预测质量可以作为独立任务改进，实际广告系统也通常这样做，改善后的预测可以进一步改善 DRLB。

> 译注：第 4.1.1 节描述按日 96 步，表 2 列的是比较时标注的 $T=1000$ 与 $c_0=1/16$。保留两处原文口径。

### 4.4 与即时奖励的收敛对比

在数据集 A 上训练两个模型，一个用 RewardNet，一个用即时奖励。每 10 个回合保存模型，并在测试数据比较。图 4(a) 中，RewardNet 较快达到 $R/R^*=0.893$，即时奖励模型停在较差策略，只有 0.418。这说明 RewardNet 有助于策略学习。

图 4(b) 展示一条典型轨迹中各步即时奖励 $r_t/R^*$ 的分布，并给出离线最优 $\lambda^*$ 的参照。仅用即时奖励的策略倾向于前几步拿过多奖励，预算耗尽后，长期表现偏差。RewardNet 的分布更接近最优参照，帮助智能体避免贪心地提前花完预算，提高整体收益。

![RewardNet 和即时奖励的收敛及日内回报](Budget%20Constrained%20Bidding%20by%20Model%20Predictive%20Control_files/figure-4.png)

图 4. RewardNet 与即时奖励。（a）$R/R^*$ 随训练步数变化。（b）两种方法与理想分布在一个回合内的回报分布。

### 4.5 自适应 $\epsilon$-greedy 的效果

在两个退火速度 $r_\epsilon=2\times10^{-5}$、$10^{-5}$ 下对比自适应策略和原始策略。两种设置下，自适应策略均能有效探索并取得更好表现。退火更快时，自适应策略加速收敛，优势尤其明显。这说明训练时间有限时自适应探索更有效，强化学习中常有这样的情况。

![两个退火速率下的自适应探索效果](Budget%20Constrained%20Bidding%20by%20Model%20Predictive%20Control_files/figure-5.png)

图 5. 自适应与原始 $\epsilon$-greedy 的表现。（a）$r_\epsilon=2\times10^{-5}$。（b）$r_\epsilon=10^{-5}$。

## 5 相关工作

展示广告 RTB 中，已有研究使用预估点击率 [22] 或转化率 [20] 衡量展示价值，辅助展示级出价。第二价格拍卖下按真实估值出价是最优策略 [17]。考虑重复拍卖和预算，真实出价可能表现较差 [32]，例如过早用完预算而错过更有价值的机会。

Perlich 等人 [26]、Zhang 等人 [32]、Cai 等人 [8] 研究预算约束下如何最大化累计展示价值。[26, 32] 用静态输入分布设出价，真实分布改变时效果会变差。Cai 等人 [8] 用强化学习建模，展现出对非平稳环境的适应性。其转移模型基于拍卖竞争推导逐展示出价策略，数据大时计算成本高。本文把问题变为 $\lambda$ 调节，使用无模型决策过程求策略。

其他方法适用于不同的场景。Amin 等人 [4] 与 Yuan 等人 [29] 采用基于模型的 MDP，在搜索广告的关键词层出价。Ghosh 等人 [13] 在固定预算下优化策略以保障给定展示量。[19, 7, 2, 23] 调整预设出价以平滑消耗，帮助广告主覆盖不同时段的受众并维持持续影响。文献 [5, 6, 9] 从平台角度研究竞价机制设计。本文关注广告主利益与竞价结果。

## 6 结论

本文为展示广告 RTB 的预算约束出价提出无模型深度强化学习方法。基于线性出价式，把问题表述为 $\lambda$ 控制。为应对即时奖励使智能体难以学到最优策略的问题，设计 RewardNet 生成训练奖励。通过动态调整原始 $\epsilon$-greedy 的随机概率，缓解探索不足。真实数据实验表明，模型收敛快，且明显超过广泛使用的竞价方法。RewardNet 的设计思路也可用于其他确定性 MDP，特别是奖励函数难以设计、却需要优化长期结果的任务。

## 参考文献


[1] 2017. IAB internet advertising revenue report. https://www.iab.com/wp-content/ uploads/2017/12/IAB-Internet-Ad-Revenue-Report-Half-Year-2017-REPORT. pdf.

[2] Zoe Abrams, Ofer Mendelevitch, and John Tomlin. 2007. Optimal delivery of sponsored search advertisements subject to budget constraints. In Proceedings of the 8th ACM conference on Electronic commerce . ACM, 272–278.

[3] Eitan Altman. 1999. Constrained Markov decision processes . Vol. 7. CRC Press.

[4] Kareem Amin, Michael Kearns, Peter Key, and Anton Schwaighofer. 2012. Budget optimization for sponsored search: Censored learning in MDPs. arXiv preprint arXiv:1210.4847 (2012).

[5] Santiago Balseiro and Yonatan Gur. 2017. Learning in repeated auctions with budgets: Regret minimization and equilibrium. (2017).

[6] Santiago Balseiro, Anthony Kim, Mohammad Mahdian, and Vahab Mirrokni. 2017. Budget management strategies in repeated auctions. In Proceedings of the 26th International Conference on World Wide Web. International World Wide Web Conferences Steering Committee, 15–23.

[7] Christian Borgs, Jennifer Chayes, Nicole Immorlica, Kamal Jain, Omid Etesami, and Mohammad Mahdian. 2007. Dynamics of bid optimization in online advertisement auctions. In Proceedings of the 16th international conference on World Wide Web. ACM, 531–540.

[8] Han Cai, Kan Ren, Weinan Zhang, Kleanthis Malialis, Jun Wang, Yong Yu, and Defeng Guo. 2017. Real-Time Bidding by Reinforcement Learning in Display Advertising. In Proceedings of the Tenth ACM International Conference on Web Search and Data Mining . ACM, 661–670.

[9] Vincent Conitzer, Christian Kroer, Eric Sodomka, and Nicolas E Stier-Moses. 2017. Multiplicative Pacing Equilibria in Auction Markets. arXiv preprint arXiv:1706.07151 (2017).

[10] George B Dantzig. 1957. Discrete-variable extremum problems. Operations research 5, 2 (1957), 266–288.

[11] Manxing Du, Redouane Sassioui, Georgios Varisteas, Mats Brorsson, Omar Cherkaoui, et al. 2017. Improving Real-Time Bidding Using a Constrained Markov Decision Process. In International Conference on Advanced Data Mining and Applications. Springer, 711–726.

[12] Benjamin Edelman, Michael Ostrovsky, and Michael Schwarz. 2007. Internet advertising and the generalized second-price auction: Selling billions of dollars worth of keywords. American economic review 97, 1 (2007), 242–259.

[13] Arpita Ghosh, Benjamin IP Rubinstein, Sergei Vassilvitskii, and Martin Zinkevich. 2009. Adaptive bidding for display advertising. In Proceedings of the 18th international conference on World wide web . ACM, 251–260.

[14] William B Haskell and Rahul Jain. 2013. Stochastic dominance-constrained Markov decision processes. SIAM Journal on Control and Optimization 51, 1 (2013), 273–303.

[15] John Hegeman, Rong Yan, and Gregory Joseph Badros. 2011. Budget-based advertisment bidding. US Patent 20130124308A1.

[16] Yonghui Huang, Zhongfei Li, and Xianping Guo. 2014. Constrained optimality for finite horizon semi-Markov decision processes in Polish spaces. Operations Research Letters 42, 2 (2014), 123–129.

[17] Vijay Krishna. 2009. Auction theory. Academic press.

[18] Donghee Lee, Jongmoo Choi, Jong-Hun Kim, Sam H Noh, Sang Lyul Min, Yookun Cho, and Chong Sang Kim. 2001. LRFU: A spectrum of policies that subsumes the least recently used and least frequently used policies. IEEE transactions on Computers 50, 12 (2001), 1352–1361.

[19] Kuang-Chih Lee, Ali Jalali, and Ali Dasdan. 2013. Real time bid optimization with smooth budget delivery in online advertising. In Proceedings of the Seventh International Workshop on Data Mining for Online Advertising . ACM, 1.

[20] Kuang-chih Lee, Burkay Orten, Ali Dasdan, and Wentong Li. 2012. Estimating conversion rate in display advertising from past erformance data. In Proceedings of the 18th ACM SIGKDD international conference on Knowledge discovery and data mining. ACM, 768–776.

[21] Chi-Chun Lin, Kun-Ta Chuang, Wush Chi-Hsuan Wu, and Ming-Syan Chen. 2016. Combining powers of two predictors in optimizing real-time bidding strategy under constrained budget. In Proceedings of the 25th ACM International on Conference on Information and Knowledge Management . ACM, 2143–2148.

[22] H Brendan McMahan, Gary Holt, David Sculley, Michael Young, Dietmar Ebner, Julian Grady, Lan Nie, Todd Phillips, Eugene Davydov, Daniel Golovin, et al. 2013. Ad click prediction: a view from the trenches. In Proceedings of the 19th ACM SIGKDD international conference on Knowledge discovery and data mining . ACM, 1222–1230.

[23] Aranyak Mehta, Amin Saberi, Umesh Vazirani, and Vijay Vazirani. 2007. Adwords and generalized online matching. Journal of the ACM (JACM) 54, 5 (2007), 22.

[24] Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Andrei A Rusu, Joel Veness, Marc G Bellemare, Alex Graves, Martin Riedmiller, Andreas K Fidjeland, Georg Ostrovski, et al. 2015. Human-level control through deep reinforcement learning. Nature 518, 7540 (2015), 529–533.

[25] Noam Nisan, Tim Roughgarden, Eva Tardos, and Vijay V Vazirani. 2007. Algorithmic game theory. Cambridge university press.

[26] Claudia Perlich, Brian Dalessandro, Rod Hook, Ori Stitelman, Troy Raeder, and Foster Provost. 2012. Bid optimizing and inventory scoring in targeted online advertising. In Proceedings of the 18th ACM SIGKDD international conference on Knowledge discovery and data mining . ACM, 804–812.

[27] Richard S Sutton and Andrew G Barto. 1998. Reinforcement learning: An introduction. Vol. 1. MIT press Cambridge.

[28] Jun Wang and Shuai Yuan. 2015. Real-time bidding: A new frontier of computational advertising research. In Proceedings of the Eighth ACM International Conference on Web Search and Data Mining . ACM, 415–416.

[29] Shuai Yuan and Jun Wang. 2012. Sequential selection of correlated ads by POMDPs. In Proceedings of the 21st ACM international conference on Information and knowledge management. ACM, 515–524.

[30] Shuai Yuan, Jun Wang, and Xiaoxue Zhao. 2013. Real-time bidding for online advertising: measurement and analysis. InProceedings of the Seventh International Workshop on Data Mining for Online Advertising . ACM, 3.

[31] Weinan Zhang, Kan Ren, and Jun Wang. 2016. Optimal real-time bidding frameworks discussion. arXiv preprint arXiv:1602.01007 (2016).

[32] Weinan Zhang, Shuai Yuan, and Jun Wang. 2014. Optimal real-time bidding for display advertising. In Proceedings of the 20th ACM SIGKDD international conference on Knowledge discovery and data mining . ACM, 1077–1086.

[33] Yunhong Zhou, Deeparnab Chakrabarty, and Rajan Lukose. 2008. Budget constrained bidding in keyword auctions and online knapsack problems. In International Workshop on Internet and Network Economics . Springer, 566–576.
