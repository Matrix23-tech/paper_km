# 十亿用户的客户生命周期价值预测：快手的工业级方案

*Billion-user Customer Lifetime Value Prediction: An Industrial-scale Solution from Kuaishou*

**Kunpeng Li、Guangcui Shao、Naijun Yang、Xiao Fang、Yang Song（通信作者）** · 北京快手科技有限公司

CIKM ’22，美国亚特兰大，2022 年 10 月 17–21 日。[DOI: 10.1145/3511808.3557152](https://doi.org/10.1145/3511808.3557152) · arXiv:2208.13358v1。

## 摘要

客户生命周期价值（LTV）是单个用户预期能为企业带来的总收入，广泛用于新客获取决策。LTV 分布复杂且多变。既有方法要么直接拟合后验数据分布，要么使用带有强先验分布假设的统计模型，难以捕捉这类变化。本文提出一套工业级建模方案。顺序依赖单调网络（ODMN）显式建模不同时间跨度 LTV 的先后依赖，大幅改善预测表现。基于分治的多分布多专家模块（MDME）把高度不平衡的整体分布问题拆成一系列相对均衡的子分布问题，从而降低建模复杂度。本文还提出基于洛伦兹曲线的总体分布评估指标 Mutual Gini，用于比较预测与真实分布。ODMN 已在快手多个业务场景中部署。真实工业数据实验表明，该方法优于 ZILN 和两阶段 XGBoost 等基线。

**CCS 分类**　信息系统 → 信息系统应用、决策支持系统、专家系统。

**关键词**　LTV、ODMN、MDME、Mutual Gini。

## 1 引言

LTV 指企业在用户生命周期内从与其交互中获得的全部经济收益。企业日益受益于建立和维护长期客户关系，因而需要据此制定运营决策。营销人员需要预测未来数月到数年的总消费收入，以便编制预算、制定客户关系管理（CRM）策略。增长运营和广告业务也要预估用户的长期贡献，据此计算投资回报率（ROI），指导渠道选择或按用户质量出价。

已有方法大致分两类：利用历史经验或经典概率统计模型 [1, 9, 12]，以及直接用机器学习或深度学习建模 [2, 4, 14]。尽管效果不断改善，仍有两个主要难点。第一，LTV 分布复杂。常用 MSE 的平方项对大值敏感，用随机梯度下降训练时容易产生较大的梯度，影响收敛和稳定性。快手用户可经由电商、广告等渠道贡献收入，其分布如图 1 所示，呈非典型长尾，用上述方法难以拟合。

![图 1](Billion-user%20Customer%20Lifetime%20Value%20Prediction-%20An%20Industrial-scale%20Solution%20from%20Kuaishou_files/figure-1.png)

**图 1.** 数据集的 LTV 分布。高价值用户稀少，长尾末端存在翘起。

第二，已有研究往往忽略不同跨度 LTV 的顺序依赖。运营既要关心长期价值，也需要短期价值以便及时调整。$ltv_{30}$、$ltv_{90}$、$ltv_{180}$、$ltv_{365}$ 对应未来一个月、一季度、半年和一年的累计价值。业务上它们应满足 $ltv_{30}\le ltv_{90}\le ltv_{180}\le ltv_{365}$。建模上，周期越长通常越难，30 天预估应比 365 天更准。传统做法要么为每个周期单建模型，成本较高，要么用多任务学习，但未建模顺序关系，可能出现 30 天预测值反而高于 90 天的情况。

ODMN 显式捕捉这种关系，用较容易的短期任务辅助较难的长期任务。每项任务采用基于分治的 MDME。通过切分分布并对子分布进一步划桶，将高度不平衡的问题拆为更均衡的子问题，降低难度并提升表现。

本文的四项贡献是：

- 提出 ODMN，显式建模不同跨度的顺序依赖。
- 提出 MDME，从粗到细处理复杂不平衡分布。
- 用基于洛伦兹曲线的 Mutual Gini 量化模型对不平衡标签分布的拟合程度。
- 方案具有可扩展性并已上线，离线实验和线上 A/B 测试均验证了方法效果。

## 2 相关工作

### 2.1 LTV 预测

第一类方法基于历史数据或经典统计。RFM [6] 按最近消费时间、频次和金额对用户分组，粗略估计何时或多久购买一次。近期花费较大且消费频繁的用户，短期内更可能再次消费。BTYD [16] 假设复购和流失遵循某种随机过程。其代表 Pareto/NBD [6] 面向没有显式合约且可随时购买的场景，分别用 Pareto 分布建模活跃状态、用负二项分布估计购买频率。此类方法多描述购买与频率等粗粒度习惯，较少直接刻画长期金额与价值。

第二类直接用机器学习或深度学习。早期依赖人工特征和树模型。文献 [4] 用两阶段 XGBoost，先识别优质用户，再预测其 LTV。文献 [14] 先对用户分组，再在组内训练随机森林。ZILN [18] 借助 DNN 的特征交叉与信息提取能力来拟合正值部分的对数正态参数，利用分布期望估计 LTV，但分布假设较强。[2] 显示 CNN 比 MLP 更适合处理 LTV 时间序列，[21] 用小波变换和图注意力网络，从稀疏多变的历史行为序列中学习用户表征。这两类表征方案仍以简单 MSE 拟合 LTV。

### 2.2 长尾建模

多数用户贡献较低，LTV 往往严重不平衡，长尾很常见。相关研究大致包含类别再平衡、信息增强和模块改进 [23]。

- **类别再平衡。** 随机过采样（ROS）重复尾部样本，随机欠采样（RUS）丢弃头部样本。极度不平衡时，ROS 容易过拟合尾部，而 RUS 会削弱头部表现。代价敏感学习给少数类更大的权重，给多数类更小的权重。但权重依赖标签分布，分布变化后需要重新确定。
- **信息增强。** 迁移学习包括头部向尾部迁移知识 [22]、知识蒸馏 [10] 和预训练 [5]。数据增强增加样本数量和质量，但新增数据质量难以保证。
- **模块改进。** 可以改进表征提取、设计更合适的分类器、解耦特征提取与分类，或用集成学习改善架构。

本文沿用深度学习路线，从不平衡分布入手建模 LTV，并显式学习各预测跨度间的顺序依赖。

## 3 方法

ODMN 同时建模多个跨度的 LTV。图 2 的共享底层可按业务需要升级为 MMoE [11] 或 PLE [13]，底层架构并非本文重点。

### 3.1 问题定义

给定固定观测窗内（如 7 天）的用户特征 $\mathbf x$，预测未来 $N$ 天带来的价值 $LTV_N$。累计价值随时间非减。多任务框架同时预测 $T$ 个时间跨度。

$$
\hat y=f(LTV_{N_1},LTV_{N_2},\ldots,LTV_{N_t},\ldots,LTV_{N_T}\mid \mathbf x),\qquad 1\le t\le T,\quad N_1<N_2<\cdots<N_T.
\tag{1}
$$

### 3.2 共享嵌入层与用户编码器

输入主要包括画像特征及一段时间内的历史行为。行为按天组织，例如活跃时长序列 $[13,7,70,23,44,12,9]$ 表示最近七天每天在快手 App 活跃的分钟数。实践中这种序列提供更多信息。为提高泛化能力，排除用户 ID、物品 ID 等高度个性化的特征。离线分析发现部分场景存在周期波动，例如周末消费倾向上升、工作日下降。节假日和购物节也会改变消费倾向，因此将周期、季节和异常事件纳入特征。此外加入渠道信息，以衡量各渠道用户的价值，以及 RFM 启发的最近消费时间、频率和金额等特征。

共享嵌入层将每项 $x_i$ 映射到低维向量 $v_i$。稠密数值先离散化，长尾特征倾向按等频分桶。拼接每项嵌入得到最终用户向量 $v$。可用 DeepFM [8]、DCN [17] 做更复杂的特征交叉，也可用 Transformer [15] 或 BERT [3] 处理行为序列，本文不展开。

![图 2](Billion-user%20Customer%20Lifetime%20Value%20Prediction-%20An%20Industrial-scale%20Solution%20from%20Kuaishou_files/figure-2.png)

**图 2.** ODMN 总体结构。每个时间跨度由 MDME 建模，$o_t$ 是归一化的桶多项分布。Mono Unit 是使用非负参数的 MLP，捕捉上游输出分布的偏移趋势，让下游相应调整分布。

### 3.3 多分布多专家模块（MDME）


直接拟合 LTV 时，标签分布不平衡使尾部样本难以学习。更均衡的分布较易学习 [20]。因此，MDME 根据价值切分样本集合，再进一步细化。

![图 3](Billion-user%20Customer%20Lifetime%20Value%20Prediction-%20An%20Industrial-scale%20Solution%20from%20Kuaishou_files/figure-3.png)

**图 3.** MDME 结构。DSM 为分布切分模块，包括分布分类塔 DCT 和分布序数塔 DOT。SDM 为子分布建模模块，包括桶分类塔 BCT、桶序数塔 BOT 和桶偏移塔 BBT。

端到端学习分三步：

1. DSM 按 LTV 将样本分到互斥的子分布，标签为子分布编号。像零膨胀分布中的 0 一样，高频单值可单独划为一个子分布。
2. SDM 在每个子分布中继续按金额划桶，标签改为桶编号。通过调节桶宽可让每桶样本量接近。高频单值可以设为宽度为 1 的独立桶。完成两次标签重定义后，建模粒度下降到单桶，分布也相对均衡。
3. 对桶内 LTV 做最小–最大归一化，将数值压到 $[0,1]$，定义为偏移系数，用 MSE 回归。缩小标签和损失的量级，可以减轻极端值对其他任务的干扰。最终先确定子分布，再预测桶和桶内偏移，得到由粗到细的 LTV 预测。

DCT 和 BCT 的输出均为 softmax，分别给出子分布概率和条件桶概率。按子分布概率加权各自的桶概率，得到整个 LTV 的归一化桶多项分布 $o_t$。Mono Unit 将上游分布变换后加到下游 DCT 和 BCT 的 logits，让下游感知上游偏移。子分布之间、桶之间也有相对顺序。DOT 和 BOT 以 sigmoid 输出序数回归 [7] 结果，作为软标签分别蒸馏给 DCT 和 BCT。BBT 对宽度大于 1 的桶输出归一化偏移，用 sigmoid 将结果约束在零和一之间。

第 $t$ 项任务切分出 $S_t$ 个子分布，记其中之一为 $s_t$，各塔的输出为

$$
p_t^c=\operatorname{softmax}\!\left(f_{\mathrm{DCT}}^t(v)+\operatorname{Mono}_{\mathrm{DCT}}(\operatorname{stop\_gradient}(o_{t-1}))\right).
\tag{2}
$$

$$
q_{s_t}^c=\operatorname{softmax}\!\left(f_{\mathrm{BCT}}^{s_t}(v)+\operatorname{Mono}_{\mathrm{BCT}}(\operatorname{stop\_gradient}(o_{t-1}))\right).
\tag{3}
$$

$$
p_t^o=\operatorname{sigmoid}(g_{\mathrm{DOT}}^t(v)).
\tag{4}
$$

$$
q_{s_t}^o=\operatorname{sigmoid}(g_{\mathrm{BOT}}^{s_t}(v)).
\tag{5}
$$

$$
q_{s_t}^b=\operatorname{sigmoid}(h_{\mathrm{BBT}}^{s_t}(v)).
\tag{6}
$$

$f_{\mathrm{DCT}}^t$、$g_{\mathrm{DOT}}^t$ 是任务 $t$ 的两塔，输出维度为子分布数。$f_{\mathrm{BCT}}^{s_t}$、$g_{\mathrm{BOT}}^{s_t}$、$h_{\mathrm{BBT}}^{s_t}$ 是子分布 $s_t$ 的三塔。若该子分布共有 $m$ 个桶，其中 $r$ 个宽度大于 1，则 $q_{s_t}^c,q_{s_t}^o\in\mathbb R^m$，$q_{s_t}^b\in\mathbb R^r$，且 $m\ge r$。$o_{t-1}$ 经单调变换后影响当前任务的输出分布。

推理时，先取 DCT 概率最高的子分布，再取对应 BCT 概率最高的桶 $u_t$。读出该桶的左边界和宽度，根据 BBT 的桶内偏移得到 LTV：

$$
u_t=\arg\max q^c_{\arg\max(p_t^c)}.
\tag{7}
$$

$$
\hat y_t=\mathrm{left\_boundary}_{u_t}+q^b_{\arg\max(p_t^c)}\,\mathrm{bucket\_width}_{u_t}.
\tag{8}
$$

式（8）的偏移取目标桶对应分量。MDME 也能拆出来作为独立模型预测单一跨度的 LTV。

### 3.4 归一化多项分布与 Mono Unit

累计 LTV 满足业务设定的顺序关系。传统单任务模型或普通多任务学习没有充分利用这种依赖。用隐藏层参数非负的多个 MLP（Mono Unit）串联各任务输出，让上游分布以单调的方式直接作用于下游输出。选择接在输出层附近，是因为越接近输出层，表征通常越富含任务信息 [19]。

MDME 前两步输出子分布概率和桶概率，可组合为归一化桶分布 $o_t$。任务 $t-1$ 的这一分布通过 $S_t+1$ 个 Mono Unit，分别加到任务 $t$ 的 DCT 和 $S_t$ 个 BCT 的 logits。Mono Unit 捕捉上游多项分布的偏移趋势，让短期任务辅助长期任务。上下游之间截断梯度，减少长期任务反向影响短期任务。这样获得的是分布层面的软单调约束。简单任务辅助复杂任务，缓解长周期 LTV 的建模难度。

### 3.5 细粒度校准与联合优化

每个 DSM 包含子分布多分类交叉熵 $\mathcal L_t^c$、序数回归损失 $\mathcal L_t^o$、蒸馏分类交叉熵 $\mathcal L_t^{dis}$。每个 SDM 包含对应的桶多分类、序数、蒸馏损失及桶内偏移回归 $\mathcal L_{s_t}^b$。序数回归定义为

$$
\mathcal L^o(\theta)=-\frac1B\sum_{(x,y_t)\in\mathcal D}\left[\sum_{u=0}^{y_t-1}\log P_u+\sum_{u=y_t}^{U-1}\log(1-P_u)\right].
\tag{9}
$$

$$
P_u=P(\hat l>u\mid\theta).
\tag{10}
$$

$$
\hat l=\sum_{u=0}^{U-1}\eta(P_u\ge0.5).
\tag{11}
$$

$B$ 是批大小，$U$ 是输出维度，$y_t$ 是真实标签，$\hat l$ 是序数估计，$u$ 是桶编号，$\eta$ 为指示函数。$P_u$ 表示预测序数大于编号 $u$ 的概率。DSM 用全部样本训练，各 SDM 则只使用落入该子分布或对应桶的样本。

粗粒度上，Mono Unit 传播桶概率分布的偏移。进一步在预测值层面加入细粒度校准：若短期预测高于相邻的长期预测，加入惩罚。

$$
\mathcal L_t^{cali}=\frac1B\sum_{(x,y_t)\in\mathcal D}\sum_{t=1}^{T-1}\max(\hat y_t-\hat y_{t+1},0).
\tag{12}
$$

联合损失如下。$\alpha$ 控制校准权重，$\beta$ 和 $\gamma_{s_t}$ 控制各蒸馏损失的权重。

$$
\mathcal L=\sum_{t=1}^T\mathcal L_t+\alpha\mathcal L_t^{cali}.
\tag{13}
$$

$$
\mathcal L_t=\mathcal L_t^c+\mathcal L_t^o+\beta \mathcal L_t^{dis}+\sum_{s_t=1}^{S_t}\bigl(\mathcal L_{s_t}^c+\mathcal L_{s_t}^o+\gamma_{s_t}\mathcal L_{s_t}^{dis}+\mathcal L_{s_t}^b\bigr).
\tag{14}
$$

> **译注**　式（12）和式（13）按原文保留校准损失的下标。式（12）已对全部相邻任务求和。

## 4 评估指标

### 4.1 常见指标

使用文献 [21] 的归一化均方根误差（NRMSE）和归一化平均绝对误差（NMAE），并报告平均偏差误差的绝对值（AMBE）。这三个指标越低越好，但不能衡量高低价值用户的区分能力，也不能衡量对不平衡分布的拟合程度。

ZILN [18] 根据洛伦兹曲线和基尼系数定义了归一化模型基尼。横轴为累计用户占比，纵轴为累计 LTV 占比。预测曲线越接近真实曲线，分布拟合越好。基尼是区分指标，论文将更大的模型基尼解释为更强的区分能力。设总样本量为 $N$、第 $i$ 类样本数为 $N_i$、类别数为 $C$，则

$$
I_{\mathrm{Gini}}=\frac{\sum_{i=1}^C(2i-C-1)N_i}{C\sum_{i=1}^C N_i}.
\tag{15}
$$

模型基尼除以真实基尼得到归一化模型基尼。但两条曲线可能交叉，所以比值为 1 时也不一定重合。

![图 4](Billion-user%20Customer%20Lifetime%20Value%20Prediction-%20An%20Industrial-scale%20Solution%20from%20Kuaishou_files/figure-4.png)

**图 4.** 标签与预测的洛伦兹曲线。横轴为累计用户占比，纵轴为累计 LTV 占比。原定义按真实值升序，本文改为降序以便解释高价值客户。

### 4.2 Mutual Gini

定义真实洛伦兹曲线（图中绿线）与预测曲线（红线）之间的绝对面积为 Mutual Gini。指标越小，说明越能拟合真实的不平衡分布。

$$
\mathrm{Mutual\ Gini}=\int_0^1|\Phi(x)-\Psi(x)|\,dx.
\tag{16}
$$

$\Phi$ 和 $\Psi$ 分别是标签和预测的洛伦兹曲线。该指标衡量的是整体分布误差，而非逐点误差。实际运营经常依赖整个分布做决策，因此这一点很重要。

## 5 实验

在真实工业数据上比较所提方案与基线。下面给出数据、参数、评估和实验分析。

### 5.1 实验设置

**数据。** 数据来自快手用户增长业务。原文记载截至 2021 年 11 月，其日活达 3.2 亿、月活超过 10 亿。实验抽样 1.8 亿新用户，渠道包括新手机预装、应用商店、裂变等。特征包括用户画像、渠道、注册后七天内的行为以及周期、季节和异常事件，分为数值和类别两类。标签使用新用户注册后一个月、一季度、半年和一年内的活跃天数，同时预测 $ltv_{30}$、$ltv_{90}$、$ltv_{180}$ 和 $ltv_{365}$。图 1 给出数据的 $ltv_{365}$ 分布。

**参数。** 使用 Adam，批大小 512。网络与嵌入学习率分别为 0.05、0.1。顺序校准权重 $\alpha=1$，序数蒸馏权重 $\beta=\gamma=0.5$。每个 MDME 设两个子分布，切分点取决于具体分布。各自的桶数按不平衡程度确定。经验上两级划分数量对结果有影响，但幅度不大。

### 5.2 性能对比

选取 Two-Stage [4] 和 ZILN [18] 作为基线。TSUR [21] 等重点在用户表征，可以和本文框架结合，因此未纳入对照。Two-Stage 先判断是不是优质用户，再预测金额。ZILN 用零膨胀对数正态分布描述长尾，借助神经网络预测分布参数，进而估算期望 LTV。

**表 1.** 未来 30、90、180、365 天的预测表现，粗体表示各周期最优值。基尼作为参考。

| 方法 / 天数 | NRMSE | NMAE | AMBE | Mutual Gini | Gini* |
| --- | --- | --- | --- | --- | --- |
| Two-Stage30[4] | 0.8888 | 0.5768 | 0.3181 | 0.0273 | 0.4737 |
| ZILN30[18] | 0.4831 | 0.2963 | 0.1336 | 0.0226 | 0.4996 |
| ODMN30 | **0.4765** | **0.2683** | **0.0423** | **0.0125** | **0.5688** |
| Two-Stage90[4] | 1.1554 | 0.8159 | 1.8596 | 0.0550 | 0.5067 |
| ZILN90[18] | 0.7759 | 0.4707 | 1.4697 | 0.0470 | 0.5318 |
| ODMN90 | **0.7514** | **0.4158** | **0.1263** | **0.0169** | **0.6617** |
| Two-Stage180[4] | 1.3992 | 0.9791 | 3.4375 | 0.0639 | 0.5386 |
| ZILN180[18] | 0.9441 | 0.5761 | 4.9021 | 0.0543 | 0.5742 |
| ODMN180 | **0.9037** | **0.4812** | **0.2460** | **0.0098** | **0.7054** |
| Two-Stage365[4] | 1.7507 | 1.1749 | 6.6276 | 0.0821 | 0.5727 |
| ZILN365[18] | 1.2103 | 0.6833 | 8.6644 | 0.0558 | 0.6251 |
| ODMN365 | **1.1538** | **0.5833** | **0.3123** | **0.0083** | **0.7507** |

表 1 比较四个时间窗口。Two-Stage 整体最弱，ZILN 多数指标更好，但平均偏差仍较大，两者的 Mutual Gini 表明对不平衡分布拟合不佳。基尼列也列作参考。ODMN 在实验所列指标上均优于两个基线。

### 5.3 消融实验

实验分两个方向：单时间窗口验证 MDME，多个时间窗口验证 ODMN。

#### 5.3.1 MDME

用更难的 365 天预测比较四个变体。NM 只切分和划桶，用桶中点作为最终值，不做偏移回归或序数蒸馏。NMB 在 NM 上加桶偏移，NMO 在 NM 上加序数蒸馏，MDME 为完整模块。

**表 2.** 四种 MDME 变体消融，粗体表示最优值。

| 方法 / 天数 | NRMSE | NMAE | AMBE | Mutual Gini | Gini* |
| --- | --- | --- | --- | --- | --- |
| NM365 | 1.4129 | 0.6795 | 8.3200 | 0.0194 | 0.7626 |
| NMB365 | 1.4006 | 0.6707 | 5.3401 | 0.0201 | **0.7707** |
| NMO365 | **1.2064** | **0.6006** | 4.1688 | 0.0151 | 0.7669 |
| MDME365 | 1.2119 | 0.6081 | **0.5606** | **0.0127** | 0.7622 |

从整体效果看大致为 NM、NMB、NMO、MDME 依次改善。BBT 减少平均偏差，序数蒸馏可大幅降低 Mutual Gini、NRMSE 和 NMAE，表明模型更善于理解子分布及桶之间的顺序。完整 MDME 整体表现最好。

#### 5.3.2 ODMN

同时估计四个时间窗以验证模块。S 是共享底层的多任务结构，每项任务用 MDME。SM 在 S 上加 Mono Unit，SC 在 S 上加细粒度有序校准，ODMN 为完整方案。

**表 3.** 四种 ODMN 变体消融，粗体表示各周期最优值。

| 方法 / 天数 | NRMSE | NMAE | AMBE | Mutual Gini | Gini* |
| --- | --- | --- | --- | --- | --- |
| S30 | 0.4877 | 0.2765 | 0.1098 | 0.0147 | 0.5591 |
| SM30 | 0.4860 | 0.2726 | 0.0678 | 0.0131 | 0.5687 |
| SC30 | 0.4816 | 0.2704 | 0.0744 | 0.0134 | 0.5631 |
| ODMN30 | **0.4765** | **0.2683** | **0.0423** | **0.0125** | **0.5688** |
| S90 | 0.7784 | 0.4338 | 0.3787 | 0.0215 | **0.6685** |
| SM90 | 0.7620 | 0.4187 | 0.2161 | 0.0185 | 0.6589 |
| SC90 | 0.7606 | 0.4183 | 0.1528 | 0.0193 | 0.6623 |
| ODMN90 | **0.7514** | **0.4158** | **0.1263** | **0.0169** | 0.6617 |
| S180 | 0.9484 | 0.5013 | 0.5787 | 0.0135 | 0.7096 |
| SM180 | 0.9246 | 0.4893 | 0.3561 | 0.0121 | 0.7071 |
| SC180 | 0.9281 | 0.4913 | 0.3521 | 0.0113 | **0.7134** |
| ODMN180 | **0.9037** | **0.4812** | **0.2460** | **0.0098** | 0.7054 |
| S365 | 1.2163 | 0.6086 | 0.6475 | 0.0144 | 0.7305 |
| SM365 | 1.1995 | 0.6057 | 0.5496 | 0.0092 | 0.7497 |
| SC365 | 1.1862 | 0.6002 | 0.4155 | 0.0101 | **0.7568** |
| ODMN365 | **1.1538** | **0.5833** | **0.3123** | **0.0083** | 0.7507 |

普通多任务的提升有限。Mono Unit 能捕捉长短期之间的单调关系，细粒度校准进一步强化这类约束。从 30 天到 365 天，基尼随时间跨度上升，反映分布更不均衡、建模更难。长期任务提升空间较大，结果表明短期任务确实能为长期任务提供辅助。

### 5.4 线上 A/B 测试

在快手用户增长广告中，取 10% 流量作为对照组，10% 作为实验组。分别用 ZILN 和本文方法预测 30 天 LTV，向预计 ROI 最高的用户投放广告。为便于观察，标签改为用户在 30 天内给平台带来的价值，两组采用相同投放策略（商业保密）。累计 7、14、30 天数据并比较 ROI，原文只披露相对提升。

**表 4.** 线上 A/B 测试的 ROI 对比。

| 指标 | ROI-7 | ROI-14 | ROI-30 |
| --- | --- | --- | --- |
| ROI 提升 | 11.9% | 12.8% | 14.7% |

结果验证了方案效果。模型已全面部署到快手用户增长业务，每天进行训练和全量用户预测，将估计值写入缓存供线上实时查询。

## 6 结论

ODMN 利用长短期 LTV 的顺序关系，捕捉短期桶概率分布的偏移并直接影响长期输出，形成粗粒度软单调约束。引入顺序校准后进一步加强了单调性。单任务中，MDME 逐步切分重度不平衡的分布，序数蒸馏提高对不同子分布和桶的排序、分类准确率。Mutual Gini 用洛伦兹曲线衡量对真实分布的拟合效果。工业数据和线上业务中的收益表明方法有效。

## 参考文献

[1] Wen Chang, Chen Chang, and Qianpin Li. 2012. Customer lifetime value: A review. Social Behavior and Personality: an international journal 40, 7 (2012), 1057–1064.

[2] Pei Pei Chen, Anna Guitart, Ana Fernández del Río, and Africa Periánez. 2018. Customer lifetime value in video games using deep learning and parametric models. In 2018 IEEE international conference on big data (big data). IEEE, 2134– 2140.

[3] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2018. Bert: Pre-training of deep bidirectional transformers for language understanding.arXiv preprint arXiv:1810.04805 (2018).

[4] Anders Drachen, Mari Pastor, Aron Liu, Dylan Jack Fontaine, Yuan Chang, Julian Runge, Rafet Sifa, and Diego Klabjan. 2018. To be or not to be... social: Incorporating simple social features in mobile game customer lifetime value predictions. In Proceedings of the Australasian Computer Science Week Multiconference. 1–10.

[5] Dumitru Erhan, Aaron Courville, Yoshua Bengio, and Pascal Vincent. 2010. Why does unsupervised pre-training help deep learning?. In Proceedings of the thirteenth international conference on artificial intelligence and statistics. JMLR Workshop and Conference Proceedings, 201–208.

[6] Peter S Fader, Bruce GS Hardie, and Ka Lok Lee. 2005. RFM and CLV: Using iso-value curves for customer base analysis. Journal of marketing research 42, 4 (2005), 415–430.

[7] Huan Fu, Mingming Gong, Chaohui Wang, Kayhan Batmanghelich, and Dacheng Tao. 2018. Deep ordinal regression network for monocular depth estimation. In Proceedings of the IEEE conference on computer vision and pattern recognition. 2002–2011.

[8] Huifeng Guo, Ruiming Tang, Yunming Ye, Zhenguo Li, and Xiuqiang He. 2017. DeepFM: a factorization-machine based neural network for CTR prediction.arXiv preprint arXiv:1703.04247 (2017).

[9] Sunil Gupta, Dominique Hanssens, Bruce Hardie, Wiliam Kahn, V Kumar, Nathaniel Lin, Nalini Ravishanker, and S Sriram. 2006. Modeling customer lifetime value. Journal of service research 9, 2 (2006), 139–155.

[10] Yin-Yin He, Jianxin Wu, and Xiu-Shen Wei. 2021. Distilling Virtual Examples for Long-tailed Recognition. arXiv preprint arXiv:2103.15042 (2021).

[11] Jiaqi Ma, Zhe Zhao, Xinyang Yi, Jilin Chen, Lichan Hong, and Ed H Chi. 2018. Modeling task relationships in multi-task learning with multi-gate mixture-ofexperts. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. 1930–1939.

[12] Monica Talaba et al. 2013. Comparison between Customer Lifetime Value (CLV) and traditional measurement tools of customer value. Knowledge Horizons- Economics 5, 2 (2013), 189–192.

[13] Hongyan Tang, Junning Liu, Ming Zhao, and Xudong Gong. 2020. Progressive layered extraction (ple): A novel multi-task learning (mtl) model for personalized recommendations. In Fourteenth ACM Conference on Recommender Systems. 269– 278.

[14] Ali Vanderveld, Addhyan Pandey, Angela Han, and Rajesh Parekh. 2016. An engagement-based customer lifetime value system for e-commerce. InProceedings of the 22nd ACM SIGKDD international conference on knowledge discovery and data mining. 293–302.

[15] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. In Advances in neural information processing systems. 5998–6008.

[16] Edward Wadsworth. 2012. Buy’Til You Die-A Walkthrough.

[17] Ruoxi Wang, Bin Fu, Gang Fu, and Mingliang Wang. 2017. Deep & cross network for ad click predictions. In Proceedings of the ADKDD’17. 1–7.

[18] Xiaojing Wang, Tianqi Liu, and Jingang Miao. 2019. A deep probabilistic model for customer lifetime value prediction. arXiv preprint arXiv:1912.07753 (2019).

[19] Dongbo Xi, Zhen Chen, Peng Yan, Yinger Zhang, Yongchun Zhu, Fuzhen Zhuang, and Yu Chen. 2021. Modeling the Sequential Dependence among Audience Multistep Conversions with Multi-task Learning in Targeted Display Advertising. arXiv preprint arXiv:2105.08489 (2021).

[20] Liuyu Xiang, Guiguang Ding, and Jungong Han. 2020. Learning from multiple experts: Self-paced knowledge distillation for long-tailed classification. In European Conference on Computer Vision. Springer, 247–263.

[21] Mingzhe Xing, Shuqing Bian, Wayne Xin Zhao, Zhen Xiao, Xinji Luo, Cunxiang Yin, Jing Cai, and Yancheng He. 2021. Learning Reliable User Representations from Volatile and Sparse Data to Accurately Predict Customer Lifetime Value. In Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery & Data Mining. 3806–3816.

[22] Xi Yin, Xiang Yu, Kihyuk Sohn, Xiaoming Liu, and Manmohan Chandraker. 2019. Feature transfer learning for face recognition with under-represented data. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 5704–5713.

[23] Yifan Zhang, Bingyi Kang, Bryan Hooi, Shuicheng Yan, and Jiashi Feng. 2021. Deep long-tailed learning: A survey. arXiv preprint arXiv:2110.04596 (2021).
