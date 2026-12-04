# 基于价值引导探索的生成式自动出价

*Generative Auto-Bidding with Value-Guided Explorations*

[本地原版 PDF](./Generative%20Auto-Bidding%20with%20Value-Guided%20Explorations.pdf) · [arXiv:2504.14587v2](https://arxiv.org/abs/2504.14587v2)（2025 年 4 月 25 日） · [SIGIR 2025，DOI: 10.1145/3726302.3729987](https://doi.org/10.1145/3726302.3729987)

## 作者、机构与出版信息

- Jingtong Gao — 香港城市大学，中国香港；jt.g@my.cityu.edu.hk
- Yewen Li — 南洋理工大学，新加坡；yewen001@e.ntu.edu.sg
- Shuai Mao — 香港中文大学，中国香港；smao@mae.cuhk.edu.hk
- Peng Jiang — 快手科技，中国北京；jiangpeng07@kuaishou.com
- Nan Jiang — 快手科技，中国北京；jiangnan07@kuaishou.com
- Yejing Wang — 香港城市大学，中国香港；yejing.wang@my.cityu.edu.hk
- Qingpeng Cai* — 快手科技，中国北京；caiqingpeng@kuaishou.com
- Fei Pan — 快手科技，中国北京；panfei05@kuaishou.com
- Peng Jiang — 快手科技，中国北京；jiangpeng@kuaishou.com
- Kun Gai — 无机构隶属，中国北京；gai.kun@qq.com
- Bo An — 南洋理工大学，新加坡；boan@ntu.edu.sg
- Xiangyu Zhao* — 香港城市大学，中国香港；xianzhao@cityu.edu.hk

作者姓名后的星号表示通讯作者。作者表中两个 Peng Jiang 条目按原文保留。

**CCS 分类**　信息系统 → 计算广告。

**关键词**　自动出价、生成式模型、决策 Transformer。

**ACM 引用格式**　Jingtong Gao, Yewen Li, Shuai Mao, Peng Jiang, Nan Jiang, Yejing Wang, Qingpeng Cai, Fei Pan, Peng Jiang, Kun Gai, Bo An, and Xiangyu Zhao. 2025. 基于价值引导探索的生成式自动出价（Generative Auto-Bidding with Value-Guided Explorations）. 收录于第 48 届 ACM SIGIR 国际信息检索研究与发展会议论文集（SIGIR ’25），2025 年 7 月 13–18 日，意大利帕多瓦。ACM，美国纽约，11 页。[DOI: 10.1145/3726302.3729987](https://doi.org/10.1145/3726302.3729987)。ACM ISBN 979-8-4007-1592-1/2025/07。

**原文版权声明译文**　允许免费制作本文全部或部分内容的数字或纸质副本，用于个人或课堂用途，前提是副本不用于营利或商业利益，并且在首页保留本声明和完整引文。对于本文中由作者以外的其他权利人拥有版权的组成部分，必须尊重其版权。允许在注明出处的前提下撰写摘要。其他复制、再出版、发布到服务器或向邮件列表再分发的行为，需要事先获得明确许可和／或支付费用。许可申请请发送至 permissions@acm.org。© 2025，版权归权利人／作者所有，出版权授权给 ACM。

## 摘要

自动出价能够在动态且竞争激烈的在线环境中优化出价决策，因而已成为广告平台的一项关键策略。现有方法通常采用基于规则的策略或强化学习（Reinforcement Learning，RL）技术。然而，基于规则的策略缺少适应时变市场条件的灵活性，而基于 RL 的方法在马尔可夫决策过程（Markov Decision Process，MDP）框架下，难以捕获关键的历史依赖和观测信息。此外，这些方法往往难以确保策略能够适应多样化的广告目标。随着离线训练方法越来越多地用于部署和维护稳定的在线策略，在固定离线数据集上训练所导致的局限于已记录行为模式以及行为坍塌问题，也变得日益突出。

为解决这些局限，本文提出一种新的离线生成式自动出价框架：基于价值引导探索的生成式自动出价（Generative Auto-bidding with Value-Guided Explorations，**GAVE**）。GAVE 通过基于评分的剩余回报（Return-To-Go，RTG）模块适配不同广告目标；通过结合动作探索机制与基于 RTG 的评估方法，探索新动作并保持更新稳定；同时设计可学习的价值函数，引导动作探索方向并缓解分布外（Out-of-Distribution，OOD）问题。在两个离线数据集及真实部署中的实验表明，GAVE 在离线评估和在线 A/B 测试中均优于当前最先进的基线。应用该框架的核心方法，我们在 NeurIPS 2024 竞赛“AIGB 赛道：使用生成式模型学习自动出价智能体”中获得第一名[脚注 1](#fn1)。实现代码已经公开，以支持结果复现和进一步研究[脚注 2](#fn2)。

## 1 引言

出价一直是现代在线广告平台的基础组成部分 [11, 14, 58, 62]，帮助企业触达目标受众并提升销售。随着数字广告的发展，传统的人工出价管理方法越来越难以胜任，成本效率也不断下降，无法满足当今动态市场的需求 [18, 34]。现代广告系统具有市场条件持续波动、用户行为多样化等复杂特征 [1]，这要求自动化方案既能适应这些变化，又能与广告主多样化的目标保持一致 [4, 48]。需要实时处理的海量广告曝光进一步强化了这一需求：在这种规模下，人工干预并不现实，而且通常无法最优地实现广告目标 [4, 16]。

为满足这些要求，现有方案已发展为两大类：预定义的基于规则的策略 [7, 55]，以及基于强化学习的方法 [5, 13, 54, 59]。规则策略计算开销小、易于部署，但其静态特性使其不适合动态市场，也无法兼顾广告主的多样需求 [5, 15, 24, 30]。基于 RL 的方法虽然利用 MDP [35, 54, 60, 61] 适应环境变化并获得更好的表现，却面临一个关键的结构性约束：MDP 框架的状态独立性假设，本质上忽略了出价序列中的时间依赖与观测信息 [6, 25, 27]。这一局限阻碍了对不断演变的行为模式和市场波动的识别，显著削弱了 RL 在高度波动的实时竞价环境中的实际适用性。

近年来，决策 Transformer（Decision Transformer，DT）[6, 10, 12] 成为一种强大的框架，能够有效捕获时间依赖和历史上下文。因此，将 DT 用于离线出价建模，是改进策略的一个有前景的方向。具体而言，通过采用离线训练范式，DT 避免了在线训练的风险和实施难题，因而能够适用于更加多样的场景 [9, 26, 31, 49]。DT 的生成式建模基础还使其能够显式捕获时间依赖和历史出价上下文，从而进行适应真实广告环境动态特性的决策。

但是，在真实场景中实现基于 DT 的自动出价，仍面临几项关键挑战。第一，实际部署需要兼顾复杂的广告目标，其评估指标超出了总点击数或总转化数等基本指标。这些目标通常表现为复杂的函数，对相互依赖的参数具有不同偏好，例如每次行动成本（CPA）阈值和每次点击成本（CPC）上限 [16, 27]。因此，DT 建模需要具备自适应的优化目标，以适配不同业务标准。第二，直接在离线环境中训练 DT，可能使其局限于已记录的行为模式 [21, 29]，并遭遇行为坍塌 [9]，因此需要在稳定更新的前提下增强动作探索。

为应对这些挑战，我们提出统一框架 GAVE，通过价值引导探索增强 DT 的离线生成式自动出价能力。首先，为适配复杂广告目标 [16, 17]，我们设计带有可定制评分函数的**评分型 RTG 模块**，利用可微编程，自适应地建模 CPA 约束等不同目标要求。其次，我们提出**动作探索机制**以及**基于 RTG 的评估方法**，探索和评估固定数据集以外的动作，并在探索动作与原始动作之间进行保持稳定的更新。然而，在动作空间庞大且高度敏感的竞价环境中，通过随机探索学习有益策略、同时避免 OOD 风险非常困难 [20, 32, 53]。因此，我们引入**可学习价值函数** [21, 46] 来引导动作探索，使其指向潜在的最优动作。这一机制将探索锚定在合理区域内，同时允许受控外推，进而促进策略改进并进一步缓解 OOD 问题。

本文贡献如下：

- 提出创新框架 GAVE，利用 DT 优化自动出价策略，并以无缝适配多种真实场景为设计目标。
- 提出三项技术创新：（1）基于可定制函数的评分型 RTG 模块，通过可微编程适配不同广告目标；（2）结合 RTG 评估的动作探索机制，以保持更新稳定；（3）可学习价值函数，将探索锚定在合理区域，缓解 OOD 风险，并允许通过受控外推改进策略。
- 两个公开数据集上的实验以及在线部署结果表明，相比多种最先进的离线出价基线，GAVE 具有有效性。此外，应用本框架的核心方法，我们在阿里妈妈主办的 NeurIPS 2024 竞赛“AIGB 赛道：使用生成式模型学习自动出价智能体”中获得第一名[脚注 1](#fn1)。

## 2 预备知识

本节首先说明自动出价问题，然后介绍用于建模的基于 DT 的决策过程。

### 2.1 自动出价问题

考虑在离散时间段内依次到达的 $I$ 次曝光机会，编号为 $i=1,\ldots,I$。广告主通过提交出价 $\{b_i\}_{i=1}^{I}$，实时竞争这些曝光。

拍卖机制遵循以下规则：如果广告主的出价 $b_i$ 高于其他参与者中的最高竞争出价 $b_i^{-}$，则赢得曝光 $i$。获胜广告主随后支付由拍卖机制决定的成本 $c_i$。遵循业界标准实践 [2, 8]，我们采用广义第二价格拍卖机制，其中获胜成本等于第二高出价。广告主的目标是在该时段内最大化通过获胜曝光获得的总价值。形式化表示为：

$$
\max\sum_{i=1}^{I}x_i v_i \tag{1}
$$

其中，$v_i\in\mathbb{R}^{+}$ 表示广告主对曝光 $i$ 的私有估值，例如转化或点击率；$x_i\in\{0,1\}$ 是表示拍卖结果的二元决策变量：

$$
x_i=\begin{cases}1,&\text{若 }b_i>b_i^{-},\\0,&\text{其他情况。}\end{cases}\tag{2}
$$

同时，广告主必须满足多项约束，以保证广告活动的有效管理。最基本的约束是总预算限制：

$$
\sum_{i=1}^{I}x_i c_i\le B \tag{3}
$$

其中，$B\in\mathbb{R}^{+}$ 是广告主的总预算。其他关键绩效指标（KPI）约束，例如每次获客成本（CPA），可以表示为：

$$
\frac{\sum_{i=1}^{I}x_i c_i}{\sum_{i=1}^{I}x_i v_i}\le C \tag{4}
$$

其中，$C\in\mathbb{R}^{+}$ 表示允许的最高 CPA。该比值衡量广告支出相对于所创造价值的效率。由于大多数其他 KPI 约束都可以类似建模，为简化问题，本文仅考虑 CPA 约束。然而，与拍卖平台直接管理的预算约束不同，这些 KPI 约束在实际场景中通常并非严格约束。原因在于，计算这些约束需要所有参与竞价曝光的广告主估值 $v_i$，只有在整个竞价过程结束后，才能确定真实 CPA。尽管如此，我们仍希望在建模时将其作为软约束。

因此，完整的出价过程可以表示为：

$$
\begin{aligned}\max_{b_1,\ldots,b_I}\quad&\sum_i x_i v_i\\\text{s.t.}\quad&\sum_i x_i c_i\le B,\\&\frac{\sum_i x_i c_i}{\sum_i x_i v_i}\le C.\end{aligned}\tag{5}
$$

曝光数量巨大以及未来拍卖表现本质上的不确定性，使这一优化问题难以求解。已有研究 [17] 将其重写为线性规划问题，得到一种简化的最优出价策略：

$$
b_i^{*}=\lambda_0^{*}v_i-\sum_j\lambda_j^{*}\left(q_{ij}\left(1-\mathbf{1}_{CR_j}\right)-k_jp_{ij}\right)\tag{6}
$$

其中，$b_i^{*}$ 是曝光 $i$ 的理论最优出价；$q_{ij}$ 可以是任意绩效指标或常数；$\mathbf{1}_{CR_j}$ 是用于判断约束 $j$ 是否与成本相关的指示函数。在多 KPI 条件下，$p_{ij}$ 和 $k_j$ 可以视为式（5）中 $v_i$ 和 $C$ 的扩展表达。该重写将自动出价问题转化为寻找满足所有约束的最优 $\lambda_0^{*}$ 和 $\lambda_j^{*}$。令 $j=1$、$\mathbf{1}_{CR_j}=1$、$p_{ij}=v_i$、$k_j=C$，且 $q_{ij}$ 为任意绩效指标或常数，将式（6）代入式（5），可得：

$$
b_i^{*}=(\lambda_0^{*}+\lambda_1^{*}C)v_i=\lambda^{*}v_i\tag{7}
$$

其中，$\lambda^{*}=\lambda_0^{*}+\lambda_1^{*}C$ 充当统一出价参数。因此，近期许多研究通过在竞价过程中迭代寻找最优 $\lambda^{*}$ 来解决出价问题 [17, 27, 44]。此外，按式（7）求解出价问题时，第一个条件，即 $\sum_i x_i c_i\le B$，总能够满足，因为广告主预算不足时，竞价平台会自动控制 $x_i$，确保广告主不会欠款。但是，由于预测的 $\lambda$ 与最优 $\lambda^{*}$ 存在差距，第二个条件并不总能满足。一种简单的解决办法是在评估阶段，为式（7）的目标函数加入 CPA 条件相关的惩罚项，用于模型选择 [44]。第 3.2 节将进一步讨论这一点。

### 2.2 基于 DT 的自动出价

现有方法采用基于规则的策略 [3, 42] 或 RL 方法 [51, 56] 来优化自动出价。但是，规则策略通常无法适应真实竞价环境的高度动态性 [17]；而 RL 方法 [47] 依赖于 $s_{t+1}=f(s_t,a_t)$ 定义的状态转移，这使得竞价生态中重要的时间依赖和历史观测难以建模 [57]。

Transformer 架构的最新进展 [23, 28] 推动了 DT [6, 52, 63] 的出现，使其成为序列决策领域的先进方法。DT 擅长捕获长程依赖，因此非常适合拍卖结果具有显著时间相关性的出价环境。基于该框架，我们在 DT 设置下，将自动出价视为序列建模任务 [27, 44]。竞价周期被划分为离散时间步，每一步具有以下环境设置：

**状态 $\boldsymbol{s}_t$**　状态向量包含刻画时间步 $t$ 竞价条件的一组特征。在广告场景中，这些特征可以是剩余时间、未使用预算、历史出价统计等。

**动作 $a_t$**　动作表示整个竞价周期中可以迭代调整的出价变量。根据式（7），本文的最优动作为 $a=\lambda^{*}$。因此，将时间步 $t$ 的实际动作记为：

$$
a_t=\lambda_t\tag{8}
$$

**奖励 $rw_t$**　假设 $t$ 到 $t+1$ 之间到达 $N_t$ 个候选曝光，则奖励可定义为：

$$
rw_t=\sum_{n=0}^{N_t}x_{nt}v_{nt}\tag{9}
$$

其中，$x_{nt}$ 和 $v_{nt}$ 分别是时间步 $t$ 第 $n$ 次曝光的二元指示变量和价值。

**剩余回报（RTG）$r_t$**　RTG 表示未来时间步中将获得的奖励总量：

$$
r_t=\sum_{t'=t}^{T}rw_{t'}\tag{10}
$$

其中，$T$ 是最后一个时间步。

上述设置得到如下轨迹表示，适用于自回归训练和推理：

$$
\tau=(r_1,\boldsymbol{s}_1,a_1,r_2,\boldsymbol{s}_2,a_2,\ldots,r_T,\boldsymbol{s}_T,a_T)\tag{11}
$$

## 3 框架

本节详细介绍 GAVE 的整体设计和关键组成部分。

![GAVE 整体结构：评分型 RTG、动作探索、价值函数、训练与离线评估](./Generative%20Auto-Bidding%20with%20Value-Guided%20Explorations_files/figure-1.png)

**图 1**　GAVE 的整体结构。

**图内文字对照**　（a）基于价值引导探索的生成式自动出价；（a.1）评分型 RTG；（a.2）动作探索；（a.3）可学习价值函数；causal transformer：因果 Transformer；linear decoder：线性解码器；emb., pos.enc.：嵌入、位置编码。（b）训练；Input：输入；Dataset：数据集；Label：标签；（b.1）权重生成；（b.2）损失计算；Expectile Loss：期望分位数损失。（c）离线评估；Model：模型；Environment：环境；Impressions：曝光机会；Advertisers：广告主；Bid：出价；Others’ Bids：其他参与者的出价；Bidding Simulation：竞价仿真；Environment Update：环境更新。Sigmoid 保留为函数名称。

### 3.1 GAVE 概览

如图 1 所示，GAVE 采用 DT 架构，由 RTG、状态和动作构成输入序列，即时间戳 $t$ 对应的 $(r_t,\boldsymbol{s}_t,a_t)$。与传统 DT 不同，GAVE 引入若干关键创新，以实现自适应优化、增强稳定性并促进策略改进。其中包括：用于对齐多样广告目标的评分型 RTG（图 1(a.1)）；配备 RTG 评估机制的动作探索模块（图 1(a.2)），用于发现和评估新动作、稳定更新；以及可学习价值函数（图 1(a.3)），用于引导探索以改进策略，同时缓解 OOD 风险。GAVE 采用离线训练范式（图 1(b)），输入序列样本并生成预测标签。在评估阶段，采用模拟竞价环境（图 1(c)），让待测模型与固定策略智能体交互。

具体而言，GAVE 使用自适应的评分型 RTG 函数，使优化目标能够与不同广告目标对齐。在时间步 $t$ 进行动作探索时，除预测动作 $\hat a_t$ 外，GAVE 还预测系数 $\hat\beta_t$、用于估计可学习价值函数 $V_{t+1}$ 的 $\hat V_{t+1}$，以及 RTG 值 $\hat r_{t+1}$。形式化表示如下：

$$
\begin{cases}(\hat\beta_t,\hat a_t,\hat V_{t+1})=\mathrm{GAVE}(r_{t-M},\boldsymbol{s}_{t-M},a_{t-M},\ldots,r_t,\boldsymbol{s}_t),\\\hat r_{t+1}=\mathrm{GAVE}(r_{t-M},\boldsymbol{s}_{t-M},a_{t-M},\ldots,r_t,\boldsymbol{s}_t,a_t),\\\tilde a_t=\hat\beta_t a_t.\end{cases}\tag{12}
$$

其中，$M$ 是超参数，表示输入序列包含 $M+1$ 个时间步。

GAVE 利用基于 RTG 的评估方法，评估探索动作 $\tilde a_t$ 和动作标签 $a_t$，并采用平衡更新策略协调二者，从而保持更新过程稳定。此外，引入可学习价值函数 $V_{t+1}$，将模型引向潜在的最优策略，并进一步降低 OOD 风险。这些创新共同提升了 GAVE 的性能和鲁棒性。

### 3.2 评分型 RTG

如第 2.1 节所述，直接优化获胜曝光的累计价值，可能使 CPA 显著超出约束上限。为解决这一问题，可以建立包含惩罚项的目标函数作为评估指标，使对 CPA 约束的重视程度能够根据具体广告目标调整。这有助于评估和选择最优模型。例如，已有研究 [44] 提出在测试阶段使用评分 $S$ 评估模型的实际表现，从而选择表现更好的模型。该评分结合 CPA 约束惩罚项，评估整个竞价周期内出价模型的总体表现，取 $\gamma=2$：

$$
\begin{cases}\mathrm{CPA}=\dfrac{\sum_i x_i c_i}{\sum_i x_i v_i},\\\mathcal P(\mathrm{CPA};C)=\min\left\{\left(\dfrac{C}{\mathrm{CPA}}\right)^\gamma,1\right\},\\S=\mathcal P(\mathrm{CPA};C)\cdot\displaystyle\sum_i x_i v_i.\end{cases}\tag{13}
$$

本文将约束直接融入训练阶段，不再仅依赖对预训练模型进行选择来改善评估得分。为了与不同广告目标的评估指标保持一致，我们提出使用带约束的评分函数，替代不带约束的 $\sum_{i=1}^{I}x_i v_i$，用于 GAVE 的 RTG 建模，如图 1(a.1) 所示。例如，基于式（13）定义的评估指标，可以使用如下评分型 RTG 函数，使训练与评估同步：

$$
\begin{cases}\mathrm{CPA}_t=\dfrac{\sum_i^{I_t}x_i c_i}{\sum_i^{I_t}x_i v_i},\\\mathcal P(\mathrm{CPA}_t;C)=\min\left\{\left(\dfrac{C}{\mathrm{CPA}_t}\right)^\gamma,1\right\},\\S_t=\mathcal P(\mathrm{CPA}_t;C)\cdot\displaystyle\sum_i^{I_t}x_i v_i,\\r_t=S_T-S_{t-1}.\end{cases}\tag{14}
$$

这里，$I_t$ 表示从时间步 0 到时间步 $t$ 的曝光数量，$S_t$ 表示时间步 $t$ 的广义评分函数，$T$ 表示竞价周期的最后一个时间步。通过将评分计算推广到每个时间步，得到表示未来尚未获得评分的 RTG $r_t$，从而引导 GAVE 的优化方向。

此外，在实际应用中，不同广告目标对 CPA 约束的依赖程度可能不同，从而产生不同评估指标。尽管如此，仍可用类似方式，将 $S$ 推广到每个时间步，即 $S_t$，使训练与评估保持一致，得到：

$$
r_t=S_T-S_{t-1}\tag{15}
$$

这一评分型 RTG 函数增强了 GAVE 的灵活性，确保其适用于多种广告目标。

### 3.3 动作探索

本节的主要目标是在训练期间探索新动作，发现离线数据集中可能不存在的策略，从而更好地优化模型。然而，在无法与环境交互的离线设置下，仅从固定数据集学习，可能导致模型局限于已记录的行为模式。反过来，探索数据集以外的动作又会引入固有的分布偏移，进而可能导致行为坍塌 [6, 21]。此外，与真实动作标签相比，探索动作对模型性能的影响既可能有益，也可能有害，这为设计保持稳定的更新过程带来重大挑战。

为应对这些挑战，GAVE 引入新的动作探索机制，并结合基于 RTG 的评估方法，如图 1(a.2) 所示。通过识别动作的重要程度，GAVE 能够自适应调整动作的探索方向和更新方向，从而保持更新稳定。具体而言，在时间步 $t$，GAVE 预测与 $a_t$ 维度相同的系数 $\hat\beta_t$，以生成新动作 $\tilde a_t$：

$$
\begin{cases}\hat\beta_t=\sigma\!\left(FC_\beta\!\left(DT(r_{t-M},\boldsymbol{s}_{t-M},a_{t-M},\ldots,r_t,\boldsymbol{s}_t)\right)\right),\\\tilde a_t=\hat\beta_t a_t.\end{cases}\tag{16}
$$

其中，$DT(\cdot)$ 表示 DT 主干网络，$FC_\beta(\cdot)$ 表示全连接层，$\sigma$ 为缩放函数。为缓解 OOD 问题，该函数定义为：

$$
\sigma(x)=\operatorname{Sigmoid}(x)+0.5\tag{17}
$$

该形式将 $\hat\beta_t$ 限制在 $(0.5,1.5)$ 区间内，确保探索动作 $\tilde a_t$ 保持在动作标签 $a_t$ 附近。

为最小化分布偏移，并在训练期间保持更新稳定，我们不直接使用 $\tilde a_t$ 生成新样本，而将其作为额外标签，与原始标签 $a_t$ 一同平衡动作更新。这需要估计 $\tilde a_t$ 和 $a_t$ 的相对重要程度，从而确定预测动作 $\hat a_t$ 的最优更新方向。遵循强化学习惯例 [21, 39, 41]，我们将 $a_t$ 的动作价值定义为 $r_{t+1}$，即时间步 $t+1$ 的 RTG，因为它表示执行动作 $a_t$ 后的累计未来回报。由此，可以设计图 1(b.1) 中的 $w_t$，用于平衡更新方向：

$$
\begin{cases}\tilde r_{t+1}=\mathrm{GAVE}(r_{t-M},\boldsymbol{s}_{t-M},a_{t-M},\ldots,r_t,\boldsymbol{s}_t,\tilde a_t),\\w_t=\operatorname{Sigmoid}\!\left(\alpha_r\cdot(\tilde r_{t+1}-\hat r_{t+1})\right).\end{cases}\tag{18}
$$

其中，$\tilde r_{t+1}$ 和 $\hat r_{t+1}$ 分别表示对 $\tilde a_t$ 和 $a_t$ 的 RTG 估计。动作探索对应的损失函数定义为：

$$
\begin{aligned}L_r&=\frac{1}{M+1}\sum_{k=t-M}^{t}(\hat r_{k+1}-r_{k+1})^2,\\L_a&=\frac{1}{M+1}\sum_{k=t-M}^{t}\left[(1-w'_k)(\hat a_k-a_k)^2+w'_k(\hat a_k-\tilde a'_k)^2\right].\end{aligned}\tag{19}
$$

其中，$w'$ 和 $\tilde a'_t$ 表示冻结梯度后的 $w$ 和 $\tilde a_t$。通过 $L_r$，GAVE 保证 RTG 预测的准确性，从而可靠地估计 $\tilde a_t$ 和 $a_t$ 的 RTG。通过 $L_a$，GAVE 在 $\tilde a_t$ 与 $a_t$ 之间维持平衡且稳定的更新过程：当 $\tilde a_t$ 更优，即 $w_t>0.5$ 时，更新偏向 $\tilde a_t$；否则偏向 $a_t$，以缓解 OOD 问题及探索可能带来的负面影响。

> **译注**　式（19）、（21）、（22）的原文求和写作上下限为 t−M 和 t 的求和，并在求和项中重复使用 t。本译本仅将求和哑变量规范为 k，以区分当前时间步和求和索引；各损失项及求和范围均保持原意。式（18）原文末尾多余的右括号作排版修正。

### 3.4 可学习价值函数

尽管动作探索机制能够在数据集之外探索并保持更新稳定，但随机生成的 $\tilde a_t$ 并不能保证改善模型性能。为解决这一局限，我们提出可学习价值函数，以促进发现更好的动作并改进策略，如图 1(a.3) 所示。具体而言，受强化学习惯例 [21, 39, 41] 启发，我们提出类似于 RL 最优状态价值函数的序列价值函数 $V_{t+1}$，表示 $r_{t+1}$ 的上界：

$$
V_{t+1}=\underset{a_t\in\mathcal A}{\arg\max}\;r_{t+1}\tag{20}
$$

其中，$\mathcal A$ 表示可用动作空间。由于动作空间巨大，而离线数据集中的真实动作有限，无法直接通过统计计算得到 $V_{t+1}$。不过，可以利用 $r_{t+1}$，通过期望分位数回归（expectile regression）学习该价值：

$$
\begin{aligned}L_e&=\frac{1}{M+1}\sum_{k=t-M}^{t}L_2^\tau(r_{k+1}-\hat V_{k+1})\\&=\frac{1}{M+1}\sum_{k=t-M}^{t}\left|\tau-\mathbf 1\!\left((r_{k+1}-\hat V_{k+1})<0\right)\right|(r_{k+1}-\hat V_{k+1})^2.\end{aligned}\tag{21}
$$

其中，$L_2^\tau(y-m(x))$ 表示使用模型 $m(x)$ 预测标签 $y$ 的期望分位数 $\tau\in(0,1)$ 时的损失函数 [21]。$\hat V_{t+1}$ 表示 $V_{t+1}$ 的预测值。依据式（20），我们设定 $\tau=0.99$，学习 $r_{t+1}$ 的上界，从而有效估计 $V_{t+1}$。

> **译注**　式（20）按原文保留 argmax。通常 argmax 返回使目标最大的动作，而上下文将 V 定义为回报的上界；按这一语义，更相符的记号是 max。此外，τ=0.99 的 expectile 是高位期望分位数估计，并不等同于严格最大值。此处区别是译者说明，正文仍忠实保留作者表述。

通过用 $\hat V_{t+1}$ 估计 $V_{t+1}$，并用它引导 $\tilde r_{t+1}$ 的更新方向，GAVE 隐式地将探索动作 $\tilde a_t$ 的更新方向引向潜在最优动作。图 1(b.2) 展示了该过程，形式化表示为：

$$
L_v=\frac{1}{M+1}\sum_{k=t-M}^{t}(\tilde r_{k+1}-\hat V'_{k+1})^2\tag{22}
$$

其中，$\hat V'_{t+1}$ 表示冻结梯度的 $\hat V_{t+1}$。通过应用 $L_v$，GAVE 将探索动作的 RTG 锚定在 $\hat V_{t+1}$ 附近，隐式引导 $\tilde a_t$ 朝最优动作更新。这一方法缓解了 OOD 风险，并允许受控外推以改进策略。

### 3.5 优化算法

通过上述机制，GAVE 实现了结合价值引导探索的离线生成式自动出价框架，以增强策略学习。整体损失函数由式（19）、（21）、（22）定义的各组成部分加权组合而成：

$$
L_o=\alpha_1 L_r+\alpha_2 L_a+\alpha_3 L_e+\alpha_4 L_v\tag{23}
$$

其中，$\{\alpha_1,\alpha_2,\alpha_3,\alpha_4\}$ 是控制各损失项相对贡献的超参数。完整优化过程见算法 1，训练过程如图 1(b) 所示。

#### 算法 1 GAVE 的优化算法

**输入**　从竞价环境采样得到的训练数据集 $\mathcal D=\{(\boldsymbol z_j,\boldsymbol y_j)\}_{j=1}^{|\mathcal D|}$，共 $|\mathcal D|$ 个样本。$\boldsymbol z_j$ 是包含 $M+1$ 个时间步的序列，$\boldsymbol y_j$ 为标签集合：

$$
\boldsymbol z_j=\{r_{t-M},\boldsymbol s_{t-M},a_{t-M},\ldots,r_t,\boldsymbol s_t,a_t\},\qquad\boldsymbol y_j=\{a_t,r_{t+1}\}.
$$

**输出**　参数为 $\boldsymbol\Phi$ 的已训练模型 $f$。

1. 随机初始化模型 $f$ 的参数 $\boldsymbol\Phi$。
2. 对 Step = 1, …, Max Step，执行：
3. 从 $\mathcal D$ 中采样训练批次 $B$。
4. 根据式（12），通过 $f(B)$ 得到 $\hat\beta_t$、$\hat a_t$、$\hat V_{t+1}$、$\hat r_{t+1}$ 和 $\tilde a_t$。
5. 根据式（18），得到 $\tilde r_{t+1}$ 和 $w_t$。
6. 根据式（19）、（21）、（22），计算损失 $L_r$、$L_a$、$L_e$ 和 $L_v$。
7. 根据式（23），计算整体损失 $L_o$。
8. 通过最小化 $L_o$ 更新 $\boldsymbol\Phi$。
9. 结束循环。
10. 返回 $f$。

推理阶段，如图 1(c) 所示，GAVE 对每个输入序列进行处理，预测 $\hat a_t=\lambda_t$，作为时间步 $t$ 的出价参数。随后，根据式（7），将时间步 $t$ 第 $n$ 次曝光的出价计算为 $b_{tn}=\lambda_t v_{tn}$，从而进行实时竞价仿真。

## 4 离线实验

本节在两个公开数据集上开展实验，研究以下问题：

- **RQ1**　与最先进的自动出价基线相比，GAVE 表现如何？
- **RQ2**　GAVE 能否适应多样化的广告目标？
- **RQ3**　所提出的可学习价值函数在促进动作探索方面有多大效果？
- **RQ4**　GAVE 中各组件对最终出价性能有何贡献？

下面首先说明评估设置，然后简要分析实验结果，回答上述问题。

### 4.1 实验设置

#### 4.1.1 数据集

以往自动出价研究主要依赖私有竞价日志进行评估，其问题定义也往往针对特定场景。这种评估方法的异质性，妨碍了不同方法之间公平、系统的比较。近期，阿里妈妈推出 AuctionNet[脚注 3](#fn3) [44]，这是业界首个标准化的大规模模拟竞价基准，支持在一致条件下全面评估模型。

本研究使用 AuctionNet 框架中的两个数据集：（i）**AuctionNet**：包含完整竞价轨迹的主要数据集；（ii）**AuctionNet-Sparse**：降低转化率后得到的 AuctionNet 稀疏变体。两者均包含约 50 万条竞价轨迹，采集自约 1 万个不同投放周期；每个周期包含 48 个时间步，交互来自数百万次曝光机会。详细统计见表 1。

**表 1**　数据统计。

| 参数 | AuctionNet | AuctionNet-Sparse |
|---|---:|---:|
| 轨迹数量 | 479,376 | 479,376 |
| 投放周期数量 | 9,987 | 9,987 |
| 每条轨迹的时间步数 | 48 | 48 |
| 状态维度 | 16 | 16 |
| 动作维度 | 1 | 1 |
| RTG 维度 | 1 | 1 |
| 动作范围 | [0, 493] | [0, 589] |
| 曝光价值范围 | [0, 1] | [0, 1] |
| CPA 范围 | [6, 12] | [60, 130] |
| 总转化数范围 | [0, 1512] | [0, 57] |

#### 4.1.2 评估协议

评估方法遵循 AuctionNet 基准 [44]，使用模拟真实广告系统的仿真环境 [27]，如图 1(c) 所示。评估覆盖一个 24 小时投放周期，离散为 48 个均匀时间步，每一步使用预测动作出价，即 $\hat a_t=a_t$。在该仿真环境中，48 个具有不同策略的竞价智能体竞争到达的曝光机会，使用式（13）衡量性能，取 $\gamma=2$。

为确保评估全面，我们采用轮换测试策略：待测模型依次替换 48 个智能体中的每一个，在每一轮与其余智能体竞争。最终表现计算为所有评估得分的平均值，从而稳健地衡量模型有效性。

#### 4.1.3 基线方法

为评估 GAVE 的有效性，我们与多种基线方法进行全面比较：

- **DiffBid [16]**　利用扩散框架模拟竞价轨迹并建模出价序列。
- **USCB [17]**　在在线 RL 竞价环境中，动态调整出价参数以获得最优出价表现。
- **CQL [22]**　学习保守价值函数，以缓解离线 RL 中的高估问题。
- **IQL [21]**　利用期望分位数回归，在不评估范围外动作的情况下改进策略。
- **BCQ [9]**　在典型离线 RL 学习过程中限制动作空间。
- **DT [6]**　采用 Transformer 架构建模序列决策，并通过行为克隆学习数据集中的平均策略。
- **CDT [33]**　尝试在离线设置下训练满足约束的策略，以平衡安全性和任务表现。
- **GAS [27]**　尝试构建基于 DT 的离线出价框架，通过蒙特卡洛树搜索（MCTS）实现训练后搜索。

#### 4.1.4 实现细节

遵循已有研究 [27, 44]，我们使用相对于原始数据集不同的预算比例开展评估。性能采用如下评分指标：

$$
S=\mathcal P(\mathrm{CPA};C)\cdot\sum_i x_i v_i\tag{24}
$$

其定义与式（13）一致，取 $\gamma=2$。

所有实验均在 NVIDIA H100 GPU 上进行，固定批次大小为 128，最多训练 40 万步。GAVE 使用 8 层、16 个注意力头的因果 Transformer 架构。模型参数通过 AdamW 优化器 [36] 优化，学习率为 $10^{-5}$。其他超参数通过全面的网格搜索确定，以最大化性能。为保证统计显著性，我们在最优参数配置下进行 10 次独立运行，并报告平均性能指标。

### 4.2 总体性能（RQ1）

我们在不同预算设置下，全面比较 GAVE 和多种基线，结果汇总于表 2。实验分析得到以下主要发现：

- GAVE 在所有预算和数据集配置下均表现出更优性能，持续优于已有方法。这一优势可归因于我们提出的价值函数引导动作探索方法：该方法可以在离线数据集以外发现新的潜在最优动作，同时通过平衡探索收益与风险的稳定更新过程，保持训练鲁棒性。
- 在所有基线中，基于 DT 的方法（GAS、DT 和 CDT）表现较优，表明 DT 结构能够有效捕获时间依赖，并促进竞价场景中的序列决策。GAS 优于 DT 和 CDT，验证了其 MCTS 实现在策略优化中的有效性。
- DiffBid 在这些数据集上的表现不佳，可能是因为较长序列和高度动态的环境，使其准确预测轨迹并从逆向过程中学习面临额外挑战。

**表 2**　性能比较。粗体表示最高得分，下划线表示基线中的最佳结果。“*”表示相对于最佳基线的提升在统计上显著，即双侧 t 检验 $p<0.05$。

| 数据集 | 预算 | DiffBid | USCB | CQL | IQL | BCQ | DT | CDT | GAS | GAVE | 提升 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AuctionNet | 50% | 54 | 86 | 113 | 164 | 190 | 191 | 174 | <u>193</u> | **201**\* | 4.15% |
| AuctionNet | 75% | 100 | 135 | 139 | 232 | 259 | 265 | 242 | <u>287</u> | **296**\* | 3.14% |
| AuctionNet | 100% | 152 | 157 | 171 | 281 | 321 | 329 | 326 | <u>359</u> | **376**\* | 4.74% |
| AuctionNet | 125% | 193 | 220 | 201 | 355 | 379 | 396 | 378 | <u>409</u> | **421**\* | 2.93% |
| AuctionNet | 150% | 234 | 281 | 238 | 401 | 429 | 450 | 433 | <u>461</u> | **467**\* | 1.30% |
| AuctionNet-Sparse | 50% | 9.9 | 11.5 | 12.8 | 16.5 | 17.7 | 14.8 | 11.2 | <u>18.4</u> | **19.6**\* | 6.52% |
| AuctionNet-Sparse | 75% | 15.4 | 14.9 | 16.7 | 22.1 | 24.6 | 22.9 | 18.0 | <u>27.5</u> | **28.3**\* | 2.91% |
| AuctionNet-Sparse | 100% | 19.5 | 17.5 | 22.2 | 30.0 | 31.1 | 29.6 | 31.2 | <u>36.1</u> | **37.2**\* | 3.05% |
| AuctionNet-Sparse | 125% | 25.3 | 26.7 | 28.6 | 37.1 | 34.2 | 34.3 | 31.7 | <u>40.0</u> | **42.7**\* | 6.75% |
| AuctionNet-Sparse | 150% | 30.8 | 31.3 | 35.8 | 43.1 | 37.9 | 44.5 | 39.1 | <u>46.5</u> | **47.4**\* | 1.94% |

### 4.3 目标对齐分析（RQ2）

如第 3.2 节所述，不同广告目标可能需要不同评估指标。为此，GAVE 采用自适应的评分型 RTG 建模，以适配各种优化目标，从而如式（15）所示，使训练目标与评估指标对齐。本节通过考察不同 RTG 与评估指标配置下 GAVE 的表现，回答 RQ2。具体而言，考虑以下三种评估指标：

$$
\begin{cases}S_1=\displaystyle\sum_i x_i v_i,\\S_2=\min\left\{\left(\dfrac C{\mathrm{CPA}}\right)^2,1\right\}\cdot\displaystyle\sum_i x_i v_i,\\S_3=\min\left\{\left(\dfrac C{\mathrm{CPA}}\right)^5,1\right\}\cdot\displaystyle\sum_i x_i v_i.\end{cases}\tag{25}
$$

其中，$S_1$ 只考虑所获得的曝光总价值，代表 CPA 条件限制较有弹性的业务场景。$S_2$ 是本文的优化目标与评估评分，增加了 CPA 约束惩罚。$S_3$ 进一步增强 CPA 惩罚系数，代表对 CPA 条件具有严格限制的业务场景。这些指标可用于训练期间的 RTG 建模，也可作为测试期间的评估标准。结果见表 3。

**表 3**　AuctionNet-Sparse 数据集、100% 预算下的目标对齐分析。“训练”表示将该评分用于 RTG 建模，“评估”表示将其作为评估指标。

| 训练 \ 评估 | $S_1$ | $S_2$ | $S_3$ |
|---|---:|---:|---:|
| $S_1$ | **41.4** | 33.0 | 23.6 |
| $S_2$ | 39.9 | **37.2** | 33.3 |
| $S_3$ | 39.1 | 36.8 | **33.5** |

由表 3 可见，当训练 RTG 对应的函数与评估指标相同时，GAVE 总能取得最高性能。这强调了通过评分型 RTG 将训练目标与特定评估指标对齐的重要性。

### 4.4 参数分析（RQ3）

为回答 RQ3，我们对图 1(b.1) 中的权重 $w_t$ 进行参数分析，以阐明训练过程中 $\tilde a_t$ 与 $a_t$ 的差别。具体而言，图 2 展示了平均整体损失 $L_o$ 和权重 $w_t$ 随训练步数的变化，使我们能够观察 $\tilde r_{t+1}$ 与 $\hat r_{t+1}$ 的差异。更大的 $w_t$ 表示 $\tilde r_{t+1}$ 相对于 $\hat r_{t+1}$ 具有更大的影响，从而表明 $\tilde a_t$ 优于 $a_t$。这一结果突出了价值函数引导动作探索的有效性。

![AuctionNet 上损失和探索动作权重 w 随训练步数变化的曲线](./Generative%20Auto-Bidding%20with%20Value-Guided%20Explorations_files/figure-2.png)

**图 2**　AuctionNet 上的参数 w 分析。横轴 Number of step：训练步数；左纵轴及蓝色曲线 Loss：损失；右纵轴及绿色曲线 w：权重。

由图 2 可见，随着训练推进，权重 $w_t$ 从约 0.5 上升，并稳定在大于 0.5 的位置。稳定位置同时受到数据集分布和模型超参数的影响。这一趋势验证了可学习价值函数对动作探索的引导效果。在价值函数引导下，模型持续探索具有更高 RTG 值 $\tilde r_{t+1}$、且该值接近估计最优价值 $\hat V_{t+1}$ 的动作 $\tilde a$。该方法有助于学习潜在最优策略，同时缓解 OOD 问题。

### 4.5 消融研究（RQ4）

为进一步说明 GAVE 各模块的贡献并回答 RQ4，我们评估以下修改版本，进行消融研究：

**GAVE-V**　去除第 3.4 节的可学习价值函数。在这一配置中，用以下更新规则替换损失 $L_v$ 和 $L_e$，通过提高探索动作的 RTG 值 $\tilde r_{t+1}$，使探索动作通常优于原始标签：

$$
L_w=1-\operatorname{Sigmoid}\!\left(\alpha_r\cdot(\tilde r_{t+1}-\hat r'_{t+1})\right)\tag{26}
$$

其中，$\hat r'_{t+1}$ 是 $\hat r_{t+1}$ 的梯度冻结版本。但是，缺少价值函数时，$\tilde r_{t+1}$ 的更新方向不受界限约束，导致 OOD 问题和次优性能。

**GAVE-VA**　同时移除第 3.4 节的价值函数与第 3.3 节的动作探索机制。

**DT**　移除 GAVE 的全部设计模块，包括第 3.4、3.3 和 3.2 节的模块。因此，该配置对应纯 DT 框架 [6]，使用 $S=\sum_i x_i v_i$ 建模 RTG。

![100% 预算下 GAVE、GAVE-V、GAVE-VA、DT 在两个数据集的消融比较](./Generative%20Auto-Bidding%20with%20Value-Guided%20Explorations_files/figure-3.png)

**图 3**　100% 预算下的消融研究。（a）AuctionNet；（b）AuctionNet-Sparse。各柱对应 GAVE、GAVE-V、GAVE-VA 和 DT。

图 3 展示了评估结果。研究发现：（i）通过评分型 RTG 建模使优化目标与评估指标对齐，使 GAVE-VA 优于 DT，证明了训练中目标对齐的重要性；（ii）在 GAVE-V 中引入动作探索机制和基于 RTG 的评估，使模型能够发现离线数据集之外的潜在策略，并评估其重要程度以保持更新稳定，从而优于 GAVE-VA；（iii）在完整 GAVE 中整合价值函数，引导动作探索，能够利用潜在最优策略，进一步缓解 OOD 问题并提升整体性能。

## 5 在线应用

我们通过两个工业实时竞价场景中的 A/B 测试，评估 GAVE 的有效性：**Nobid**[脚注 4](#fn4)，即在每日预算内最大化转化；以及 **Costcap**，即在 CPA／ROI 限制下最大化转化。实验设置如下。

**状态**　20 步序列，包含预算、CPA 上限、预测值、流量／消耗速度、分时预算、剩余时间以及窗口平均出价系数等特征。

**动作**　为稳定出价结果，出价系数 $\lambda$ 基于此前两小时内、包含 $E$ 个时间步的窗口平均值确定：

$$
\lambda_t=a_t+\frac{1}{|E|}\sum_{t'=t-E}^{t-1}\lambda_{t'}.
$$

其中，$a_t$ 是 GAVE 在时间步 $t$ 输出的动作。

**剩余回报（RTG）**　考虑到真实转化的稀疏性，训练期间使用预期总转化数 $\sum_i pcvr_i$，其中 $pcvr_i$ 是获胜流量 $i$ 的预测转化率。推理阶段，整个序列的 RTG 设为该广告活动前一天的预期总转化数。

我们将 GAVE 与当前线上使用的离线强化学习算法 IQL [21] 比较。评估指标包括消耗（Cost）、转化数（Conversion）、目标消耗（Target cost）以及 CPA 达标率（CPA valid ratio），出价策略的目标是在预算和 CPA 约束内最大化转化。为考虑不同广告活动的目标差异，目标消耗被用作按价值加权的转化指标：对于 Costcap 广告活动，转化价值等于 CPA 上限；对于 Nobid 广告活动，则使用全部流量的平均实际 CPA。如果 Costcap 广告活动的 CPA 低于上限，则认为其 CPA 达标；该指标仅用于 Costcap 广告活动。在为期五天的在线 A/B 测试中，为基线出价模型和 GAVE 分别分配每个广告活动 25% 的预算和流量，结果汇总于表 4。

**表 4**　在线 A/B 测试。数值为论文报告的相对基线变化；“/”表示该场景不评估该指标。

| 场景 | 消耗 | 转化数 | 目标消耗 | CPA 达标率 |
|---|---:|---:|---:|---:|
| Nobid | +0.8% | +8.0% | +3.2% | / |
| Costcap | +2.0% | +3.6% | +2.2% | +1.9% |

在 Nobid 和 Costcap 两种场景中，GAVE 均提高了消耗和转化。在 Nobid 广告活动中，GAVE 的消耗增加 0.8%，转化增加 8.0%，目标消耗增加 3.2%。在 Costcap 广告活动中，广告收入和广告主价值同步提高，同时 CPA 达标情况显著改善：消耗增加 2.0%，转化增加 3.6%，目标消耗增加 2.2%，CPA 达标率增加 1.9%。

## 6 相关工作

本节简要回顾相关研究主题，即离线强化学习和自动出价。

### 6.1 离线强化学习与决策 Transformer

强化学习通过与环境交互训练决策智能体，从早期基础工作 [37, 38]，发展到策略梯度 [45]、深度 Q 学习 [39] 和确定性策略优化 [43] 等先进方法。这些方法虽然有效，但依赖频繁在线交互，在现实应用中带来风险和成本 [19]。离线 RL 通过从静态数据集学习策略解决这一问题。BCQ [9]、CQL [22] 和 IQL [21] 等方法，为稳定的连续控制、缓解价值高估及减少分布偏移提供了稳健方案。然而，它们对 MDP 的依赖，限制了对先前观测的访问和长程依赖建模，而这些能力对于具有明显时间模式的序列任务至关重要。

DT [6] 通过将 RL 重新表述为序列建模来克服上述局限，利用 Transformer 架构捕获历史模式与长期依赖，取得最先进的离线 RL 表现。CDT [33] 等扩展方法进一步支持零样本约束适配，无需在线微调即可平衡安全性与性能。基于 DT，我们提出自动出价框架，将出价调整建模为基于轨迹的序列生成，发挥 DT 的优势，在高风险、数据敏感环境中有效捕获复杂时间相关性。

### 6.2 在线广告平台中的自动出价

自动出价通过自动优化每次曝光的出价以满足广告主目标，在管理大规模广告拍卖中发挥重要作用。PID [7] 和 OnlineLP [55] 等早期方法侧重规则策略，通过反馈回路和随机规划解决预算节奏控制与出价优化问题，但依赖简化假设。为应对现代广告生态的复杂性，RLB [5]、USCB [17]、MAAB [50] 和 SORL [40] 等基于 RL 的方案支持自适应决策，并具备处理高维状态和多智能体协调的能力。

然而，由于实时竞价的风险，能够利用历史数据的离线 RL 方法，如 BCQ [9]、CQL [22] 和 IQL [21]，越来越受到重视。这些方法在 MDP 框架下虽然有效，却难以建模对序列出价优化至关重要的长程时间依赖。DiffBid [16] 和 GAS [27] 等生成式序列建模方法，分别采用扩散模型以及结合 MCTS 的 Transformer，应对这些挑战并改善出价轨迹生成。本文提出评分型 RTG、动作探索机制和可学习价值函数框架，以对齐优化目标与评估指标、增强动作探索，并学习最优策略，从而借助 DT 改善出价表现。

## 7 结论

本文提出 GAVE，通过价值引导探索增强 DT 的离线生成式自动出价能力。为适配复杂广告目标，我们设计可定制的评分型 RTG 机制，自适应建模不同优化目标，并与不同评估指标保持一致。此外，我们将动作探索机制与基于 RTG 的评估方法相结合，探索离线数据集以外的动作，同时保持更新稳定。为进一步引导探索并缓解 OOD 风险，我们采用可学习价值函数，将 RTG 更新锚定在分布上合理的区域内，同时允许受控外推以改善策略。

大量实验、在线部署及 NeurIPS 竞赛[脚注 1](#fn1) 的结果证明，GAVE 能够增强自动出价策略的适应性和性能，为动态环境中的数字广告活动优化提供一种通用方案。

## 致谢

本研究获得快手、研究影响基金（Research Impact Fund，编号 R1015-23）及协作研究基金（Collaborative Research Fund，编号 C1043-24GF）的部分支持。

## 脚注与资源

<p id="fn1"><strong>脚注 1：</strong><a href="https://tianchi.aliyun.com/competition/entrance/532236/rankingList">NeurIPS 2024 AIGB 竞赛排行榜</a>。</p>
<p id="fn2"><strong>脚注 2：</strong><a href="https://github.com/Applied-Machine-Learning-Lab/GAVE">GAVE 公开实现代码</a>。</p>
<p id="fn3"><strong>脚注 3：</strong><a href="https://github.com/alimama-tech/AuctionNet">AuctionNet 基准代码</a>。</p>
<p id="fn4"><strong>脚注 4：</strong><a href="https://support.google.com/google-ads/answer/7381968?hl=en">Google Ads：最大化转化次数出价说明</a>。</p>

## 参考文献

1. Gagan Aggarwal, Ashwinkumar Badanidiyuru, Santiago R Balseiro, Kshipra Bhawalkar, Yuan Deng, Zhe Feng, Gagan Goel, Christopher Liaw, Haihao Lu, Mohammad Mahdian, et al. 2024. Auto-bidding and auctions in online advertising: A survey. ACM SIGecom Exchanges (2024), 159–183.
2. Gagan Aggarwal, Shan Muthukrishnan, Dávid Pál, and Martin Pál. 2009. General auction mechanism for search advertising. In Proc. of WWW . 241–250.
3. Raju Balakrishnan and Rushi P Bhatt. 2014. Real-time bid optimization for groupbuying ads. ACM Transactions on Intelligent Systems and Technology (TIST) (2014), 1–21.
4. Nikolay Borissov, Dirk Neumann, and Christof Weinhardt. 2010. Automated bidding in computational markets: an application in market-based allocation of computing services. Autonomous Agents and Multi-Agent Systems (2010), 115–142.
5. Han Cai, Kan Ren, Weinan Zhang, Kleanthis Malialis, Jun Wang, Yong Yu, and Defeng Guo. 2017. Real-time bidding by reinforcement learning in display advertising. In Proc. of WSDM. 661–670.
6. Lili Chen, Kevin Lu, Aravind Rajeswaran, Kimin Lee, Aditya Grover, Misha Laskin, Pieter Abbeel, Aravind Srinivas, and Igor Mordatch. 2021. Decision transformer: Reinforcement learning via sequence modeling. Proc. of NeurIPS (2021), 15084–15097.
7. Ye Chen, Pavel Berkhin, Bo Anderson, and Nikhil R Devanur. 2011. Real-time bidding algorithms for performance-based display ad allocation. In Proc. of KDD. 1307–1315.
8. Benjamin Edelman, Michael Ostrovsky, and Michael Schwarz. 2007. Internet advertising and the generalized second-price auction: Selling billions of dollars worth of keywords. American economic review (2007), 242–259.
9. Scott Fujimoto, David Meger, and Doina Precup. 2019. Off-policy deep reinforcement learning without exploration. In Proc. of ICML. 2052–2062.
10. Jingtong Gao, Bo Chen, Xiangyu Zhao, Weiwen Liu, Xiangyang Li, Yichao Wang, Wanyu Wang, Huifeng Guo, and Ruiming Tang. [n. d.]. LLM4Rerank: LLM-based Auto-Reranking Framework for Recommendations. In Proc. of WWW .
11. Jingtong Gao, Bo Chen, Menghui Zhu, Xiangyu Zhao, Xiaopeng Li, Yuhao Wang, Yichao Wang, Huifeng Guo, and Ruiming Tang. 2024. HierRec: Scenario-Aware Hierarchical Modeling for Multi-scenario Recommendations. In Proc. of CIKM. 653–662.
12. Jingtong Gao, Zhaocheng Du, Xiaopeng Li, Yichao Wang, Xiangyang Li, Huifeng Guo, Ruiming Tang, and Xiangyu Zhao. 2025. SampleLLM: Optimizing Tabular Data Synthesis in Recommendations. arXiv preprint arXiv:2501.16125 (2025).
13. Jingtong Gao, Xiangyu Zhao, Bo Chen, Fan Yan, Huifeng Guo, and Ruiming Tang. 2023. AutoTransfer: Instance transfer for cross-domain recommendations. In Proc. of SIGIR. 1478–1487.
14. Jingtong Gao, Xiangyu Zhao, Muyang Li, Minghao Zhao, Runze Wu, Ruocheng Guo, Yiding Liu, and Dawei Yin. 2024. SMLP4Rec: an Efficient all-MLP architecture for sequential recommendations. ACM Transactions on Information Systems (2024), 1–23.
15. Chaojie Guo, Russell G Thompson, Greg Foliente, and Xiaoshuai Peng. 2021. Reinforcement learning enabled dynamic bidding strategy for instant delivery trading. Computers & Industrial Engineering (2021), 107596.
16. Jiayan Guo, Yusen Huo, Zhilin Zhang, Tianyu Wang, Chuan Yu, Jian Xu, Bo Zheng, and Yan Zhang. 2024. AIGB: Generative Auto-bidding via Conditional Diffusion Modeling. In Proc. of KDD. 5038–5049.
17. Yue He, Xiujun Chen, Di Wu, Junwei Pan, Qing Tan, Chuan Yu, Jian Xu, and Xiaoqiang Zhu. 2021. A unified solution to constrained bidding in online display advertising. In Proc. of KDD. 2993–3001.
18. Arti Jha, Harshit Jain, Parikshit Sharma, Yashvardhan Sharma, and Kamlesh Tiwari. 2024. Optimizing Real-Time Bidding Strategies: An Experimental Analysis of Reinforcement Learning and Machine Learning Techniques.Procedia Computer Science (2024), 2017–2026.
19. Haruka Kiyohara, Kosuke Kawakami, and Yuta Saito. 2021. Accelerating offline reinforcement learning application in real-time bidding and recommendation: Potential use of simulation. arXiv preprint arXiv:2109.08331 (2021).
20. Ilya Kostrikov, Rob Fergus, Jonathan Tompson, and Ofir Nachum. 2021. Offline reinforcement learning with fisher divergence critic regularization. In Proc. of ICML. 5774–5783.
21. Ilya Kostrikov, Ashvin Nair, and Sergey Levine. [n. d.]. Offline Reinforcement Learning with Implicit Q-Learning. In Proc. of ICLR.
22. Aviral Kumar, Aurick Zhou, George Tucker, and Sergey Levine. 2020. Conservative q-learning for offline reinforcement learning. Proc. of NeurIPS (2020), 1179–1191.
23. Pranjal Kumar. 2024. Large language models (LLMs): survey, technical frameworks, and future challenges. Artificial Intelligence Review (2024), 260.
24. Chengxi Li, Yejing Wang, Qidong Liu, Xiangyu Zhao, Wanyu Wang, Yiqi Wang, Lixin Zou, Wenqi Fan, and Qing Li. 2023. STRec: Sparse transformer for sequential recommendations. In Proc. of RecSys. 101–111.
25. Xinhang Li, Zhaopeng Qiu, Xiangyu Zhao, Zihao Wang, Yong Zhang, Chunxiao Xing, and Xian Wu. 2022. Gromov-wasserstein guided representation learning for cross-domain recommendation. In Proc. of CIKM. 1199–1208.
26. Xiaopeng Li, Fan Yan, Xiangyu Zhao, Yichao Wang, Bo Chen, Huifeng Guo, and Ruiming Tang. 2023. Hamur: Hyper adapter for multi-domain recommendation. In Proc. of CIKM. 1268–1277.
27. Yewen Li, Shuai Mao, Jingtong Gao, Nan Jiang, Yunjian Xu, Qingpeng Cai, Fei Pan, Peng Jiang, and Bo An. 2024. GAS: Generative Auto-bidding with Post-training Search. arXiv preprint arXiv:2412.17018 (2024).
28. Tianyang Lin, Yuxin Wang, Xiangyang Liu, and Xipeng Qiu. 2022. A survey of transformers. AI open (2022), 111–132.
29. Weilin Lin, Xiangyu Zhao, Yejing Wang, Yuanshao Zhu, and Wanyu Wang. 2023. Autodenoise: Automatic data instance denoising for recommendations. In Proc. of WWW. 1003–1011.
30. Haochen Liu, Da Tang, Ji Yang, Xiangyu Zhao, Hui Liu, Jiliang Tang, and Youlong Cheng. 2022. Rating distribution calibration for selection bias mitigation in recommendations. In Proc. of WWW . 2048–2057.
31. Haochen Liu, Xiangyu Zhao, Chong Wang, Xiaobing Liu, and Jiliang Tang. 2020. Automated embedding size search in deep recommender systems. In Proc. of SIGIR. 2307–2316.
32. Shuchang Liu, Qingpeng Cai, Bowen Sun, Yuhao Wang, Ji Jiang, Dong Zheng, Peng Jiang, Kun Gai, Xiangyu Zhao, and Yongfeng Zhang. 2023. Exploration and regularization of the latent action space in recommendation. In Proc. of WWW . 833–844.
33. Zuxin Liu, Zijian Guo, Yihang Yao, Zhepeng Cen, Wenhao Yu, Tingnan Zhang, and Ding Zhao. 2023. Constrained decision transformer for offline safe reinforcement learning. In Proc. of ICML. 21611–21630.
34. Ziru Liu, Shuchang Liu, Zijian Zhang, Qingpeng Cai, Xiangyu Zhao, Kesen Zhao, Lantao Hu, Peng Jiang, and Kun Gai. 2024. Sequential recommendation for optimizing both immediate feedback and long-term retention. In Proc. of SIGIR. 1872–1882.
35. Ziru Liu, Jiejie Tian, Qingpeng Cai, Xiangyu Zhao, Jingtong Gao, Shuchang Liu, Dayou Chen, Tonghao He, Dong Zheng, Peng Jiang, et al. 2023. Multi-task recommendations with reinforcement learning. In Proc. of WWW . 1273–1282.
36. I Loshchilov. 2017. Decoupled weight decay regularization. arXiv preprint arXiv:1711.05101 (2017).
37. Donald Michie and Roger A Chambers. 1968. BOXES: An experiment in adaptive control. Machine intelligence (1968), 137–152.
38. Marvin Minsky. 1961. Steps toward artificial intelligence. Proceedings of the IRE (1961), 8–30.
39. Volodymyr Mnih. 2013. Playing atari with deep reinforcement learning. arXiv preprint arXiv:1312.5602 (2013).
40. Zhiyu Mou, Yusen Huo, Rongquan Bai, Mingzhou Xie, Chuan Yu, Jian Xu, and Bo Zheng. 2022. Sustainable online reinforcement learning for auto-bidding. Proc. of NeurIPS (2022), 2651–2663.
41. Ofir Nachum, Mohammad Norouzi, Kelvin Xu, and Dale Schuurmans. 2017. Bridging the gap between value and policy based reinforcement learning. Proc. of NeurIPS (2017).
42. Amin Sayedi. 2018. Real-time bidding in online display advertising. Marketing Science (2018), 553–568.
43. David Silver, Guy Lever, Nicolas Heess, Thomas Degris, Daan Wierstra, and Martin Riedmiller. 2014. Deterministic policy gradient algorithms. In Proc. of ICML. 387–395.
44. Kefan Su, Yusen Huo, Zhilin Zhang, Shuai Dou, Chuan Yu, Jian Xu, Zongqing Lu, and Bo Zheng. 2024. AuctionNet: A Novel Benchmark for Decision-Making in Large-Scale Games. In Proc. of NeurIPS.
45. Richard S Sutton, David McAllester, Satinder Singh, and Yishay Mansour. 1999. Policy gradient methods for reinforcement learning with function approximation. Proc. of NeurIPS (1999).
46. Csaba Szepesvári and Michael L Littman. 1999. A unified analysis of valuefunction-based reinforcement-learning algorithms. Neural computation (1999), 2017–2060.
47. X Wang, S Wang, X Liang, D Zhao, J Huang, X Xu, B Dai, and Q Miao. 2022. Deep Reinforcement Learning: A Survey. IEEE Transactions on Neural Networks and Learning Systems (2022).
48. Yuhao Wang, Ha Tsz Lam, Yi Wong, Ziru Liu, Xiangyu Zhao, Yichao Wang, Bo Chen, Huifeng Guo, and Ruiming Tang. 2023. Multi-task deep recommender systems: A survey. arXiv preprint arXiv:2302.03525 (2023).
49. Yuhao Wang, Xiangyu Zhao, Bo Chen, Qidong Liu, Huifeng Guo, Huanshuo Liu, Yichao Wang, Rui Zhang, and Ruiming Tang. 2023. PLATE: A prompt-enhanced paradigm for multi-scenario recommendations. In Proc. of SIGIR. 1498–1507.
50. Chao Wen, Miao Xu, Zhilin Zhang, Zhenzhe Zheng, Yuhui Wang, Xiangyu Liu, Yu Rong, Dong Xie, Xiaoyang Tan, Chuan Yu, et al. 2022. A cooperative-competitive multi-agent framework for auto-bidding in online advertising. In Proc. of WSDM. 1129–1139.
51. Di Wu, Xiujun Chen, Xun Yang, Hao Wang, Qing Tan, Xiaoxun Zhang, Jian Xu, and Kun Gai. 2018. Budget constrained bidding by model-free reinforcement learning in display advertising. In Proc. of CIKM. 1443–1451.
52. Yueh-Hua Wu, Xiaolong Wang, and Masashi Hamaya. 2024. Elastic decision transformer. Proc. of NeurIPS (2024).
53. Haoran Xu, Li Jiang, Jianxiong Li, Zhuoran Yang, Zhaoran Wang, Victor Wai Kin Chan, and Xianyuan Zhan. [n. d.]. Offline RL with No OOD Actions: In-Sample Learning via Implicit Value Regularization. In Proc. of ICLR.
54. Yujian Ye, Dawei Qiu, Mingyang Sun, Dimitrios Papadaskalopoulos, and Goran Strbac. 2019. Deep reinforcement learning for strategic bidding in electricity markets. IEEE Transactions on Smart Grid (2019), 1343–1355.
55. Hao Yu, Michael Neely, and Xiaohan Wei. 2017. Online convex optimization with stochastic constraints. Proc. of NeurIPS (2017).
56. Congde Yuan, Mengzhuo Guo, Chaoneng Xiang, Shuangyang Wang, Guoqing Song, and Qingpeng Zhang. 2022. An actor-critic reinforcement learning model for optimal bidding in online display advertising. In Proc. of CIKM. 3604–3613.
57. Shuai Yuan, Jun Wang, and Xiaoxue Zhao. 2013. Real-time bidding for online advertising: measurement and analysis. InProceedings of the seventh international workshop on data mining for online advertising . 1–8.
58. Jun Zhao, Guang Qiu, Ziyu Guan, Wei Zhao, and Xiaofei He. 2018. Deep reinforcement learning for sponsored search real-time bidding. In Proc. of KDD . 1021–1030.
59. Xiangyu Zhao, Changsheng Gu, Haoshenglun Zhang, Xiwang Yang, Xiaobing Liu, Jiliang Tang, and Hui Liu. 2021. Dear: Deep reinforcement learning for online advertising impression in recommender systems. In Proc. of AAAI. 750–758.
60. Xiangyu Zhao, Long Xia, Jiliang Tang, and Dawei Yin. 2019. " Deep reinforcement learning for search, recommendation, and online advertising: a survey" by Xiangyu Zhao, Long Xia, Jiliang Tang, and Dawei Yin with Martin Vesely as coordinator. ACM sigweb newsletter (2019), 1–15.
61. Xiangyu Zhao, Liang Zhang, Zhuoye Ding, Long Xia, Jiliang Tang, and Dawei Yin. 2018. Recommendations with negative feedback via pairwise deep reinforcement learning. In Proc. of KDD. 1040–1048.
62. Xiangyu Zhao, Xudong Zheng, Xiwang Yang, Xiaobing Liu, and Jiliang Tang. 2020. Jointly learning to recommend and advertise. In Proc. of KDD. 3319–3327.
63. Qinqing Zheng, Amy Zhang, and Aditya Grover. 2022. Online decision transformer. In Proc. of ICML. 27042–27059.
