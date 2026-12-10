# 点击后 GMV 预测中的延迟反馈建模：基准、洞察与方法

*Delayed Feedback Modeling for Post-Click Gross Merchandise Volume Prediction: Benchmark, Insights and Approaches*

**作者**　Xinyu Li、Sishuo Chen（共同贡献）、Guipeng Xv、Li Zhang、Mingxuan Luo、Zhangming Chan、Xiang-Rong Sheng、Han Zhu、Jian Xu、Chen Lin（通信作者）。机构为厦门大学信息学院与阿里巴巴淘宝天猫集团。

**出处**　ACM Web Conference 2026（WWW ’26），2026 年 4 月 13–17 日，迪拜。本 PDF 为 arXiv:2601.20307v1 的会议定稿，采用 CC BY 4.0 许可。[原文记录](https://doi.org/10.48550/arXiv.2601.20307) · [代码与数据](https://github.com/alimama-tech/OnlineGMV)

## 摘要

在线广告排序的预测目标正从转化率（CVR）之类的概率指标，转向点击后成交总额（GMV）之类的业务数值指标。CVR 的延迟反馈已得到广泛研究，但 GMV 的延迟反馈建模尚缺乏探索，也更加困难。GMV 是连续目标，一次点击可带来多笔订单，订单金额不断累积成为标签。

我们构建 TRACE 基准，记录每次点击带来的完整交易序列，并支持在线流式延迟反馈建模。分析与探索性实验表明，GMV 标签分布快速变化，需要在在线流式训练中处理延迟反馈；复购样本的标签分布与单购显著不同，宜分别建模。我们提出复购感知双分支预测器 READER。路由器预测复购并选择专家参数，模型动态校准回归目标，以减轻不完整标签造成的低估。实验显示 READER 在 TRACE 的准确率指标上相对提升 2.19%，优于所比较的基线。

**ACM CCS 分类**　信息系统 → 在线广告，应用计算 → 电子商务。  
**关键词**　在线广告、成交总额、点击后 GMV 预测、延迟反馈建模、基准与数据集。

## 1 引言

最大化转化价值（Max Conversion Value）与目标广告支出回报（Target ROAS）等价值出价策略越来越重要 [1, 11, 23]。广告模型的目标已从点击率（CTR）和点击后转化率（CVR）扩展到点击后 GMV [19]，即给定发生转化，一次点击所归因的总销售额。

考虑用户可能多次购买，在归因窗 $w_a$ 中，一次点击 $c$ 的标签为 $\mathrm{GMV}_c=\sum_{i=1}^N p_i$，其中 $N$ 是购买次数，$p_i$ 是第 $i$ 单成交价。实时竞价要求精确预测，但点击的实际转化与真实 GMV 要过一段时间才可知。如图 1，归因窗口内标签最多更新 $N$ 次，需要兼顾标签准确性与数据新鲜度 [4, 6, 9]。CVR 延迟反馈已有大量研究 [3–10, 12, 13, 15, 16, 18]，点击后 GMV 却较少涉及。TranSUN [19] 等工作只考虑单次购买，忽略现实电商中常见的复购及反馈延迟。

![单购和复购产生不同的 GMV 累加轨迹](Delayed%20Feedback%20Modeling%20for%20Post-Click%20Gross%20Merchandise%20Volume%20Prediction-%20Benchmark%2C%20Insights%20and%20Approaches_files/figure-1.png)

**图 1.** GMV 标签随交易累加，最终取归因窗口 $w_a$ 内所有成交价之和。

为弥补这一不足，我们构建 TRACE（TRAnsaCtion sEquences）基准，覆盖单次与多次购买。凡点击后产生购买，TRACE 就记录从点击至归因窗结束的完整交易序列，以便开发流式更新模型。数据采自阿里巴巴淘宝展示广告系统，并经严格匿名化。分析发现，在线更新的模型明显优于离线模型，凸显了数据时效和在线处理延迟的价值。单购与复购的标签分布也明显不同，用一个模型同时学习较困难，分别建模更有潜力。

因此，我们提出 READER（RepurchasE-Aware Dual-branch prEdictoR）。模型包含单购、复购两座专家塔，以及预测一次点击会带来几次购买的轻量路由器。标签校准器将已观测的累积金额映射为伪最终标签，减轻低估；归因窗结束时，通过部分标签遗忘减轻残余偏差。实验表明，准确率与 AUC 分别较所选基线提升 2.19% 和 0.86%。消融结果验证了各关键组件的有效性。

本文贡献包括发布 TRACE、从数据中验证在线学习及按购买次数双分支建模的价值，以及提出结合双分支和去偏策略的 READER。

## 2 背景与相关工作

### 2.1 GMV 预测

#### 2.1.1 GMV 目标的定义

GMV 可按场景定义在卖家层级 [17, 20]、用户层级 [14] 或订单层级 [19]。据作者所知，本研究首次正式定义并处理点击后 GMV 预测，即预测产生转化的广告点击所带来的总 GMV。订单级预测只估计单笔金额，不覆盖同一点击触发的后续购买 [19]。

#### 2.1.2 点击后 GMV 对广告排序的重要性

在价值出价策略下 [1, 11, 23]，广告 $a$ 的每千次展示有效收益分数（ECPM）可写为

$$
\mathrm{ECPM}(a)=\mathrm{pCTR}(a)\,\mathrm{bid}(a)
=\mathrm{pCTR}(a)\lambda\,\mathrm{pCVR}(a)\,\mathrm{pGMV}(a).
\tag{1}
$$

pCTR、pCVR、pGMV 分别是预测点击率、转化率和点击后 GMV，$\lambda$ 为出价参数。商品标价虽然已知，但复购、商品规格和优惠券会改变总金额，直接用标价替代 pGMV 不够准确。因此该预测对自动出价和流量分配很重要 [1, 11]。

### 2.2 延迟反馈建模

曝光后的点击很快可见，而购买等点击后目标存在显著延迟，需要专门的反馈建模 [4, 22]。考虑广告场景高度动态，已有方法使用样本收集策略 [6, 9, 15]，在 $w_a$ 结束前取得新鲜标签并在线更新。同时通过去偏方法 [6, 7, 12, 16] 缩小不完整标签与最终标签之间的差异，平衡新鲜度和准确性。以往几乎都集中于点击是否转化的 CVR 任务，较少涉及 GMV 等数值业务目标。据作者所知，本文首次研究这一问题。

## 3 基准与洞察

### 3.1 基准构造

#### 3.1.1 概览

TRACE 采自淘宝展示广告日志，记录每条产生购买的点击对应的完整交易序列，包括交易时间和价格。利用它可系统研究在线流式更新与延迟反馈建模。这些方法已在 CVR [6, 9] 中有效，在 GMV 预测中却鲜有探索。数据覆盖 82 天采样点击，归因窗为 7 天。

**表 1.** TRACE 的数据统计。复购样本是带来多笔购买的广告点击。

| 点击量 | 复购样本 | 用户 | 商品 |
| ---: | ---: | ---: | ---: |
| 716 万 | 384 万（53.55%） | 360 万 | 196 万 |

#### 3.1.2 采样标准

出于保密及实验效率考虑，从广告场景和用户两个维度采样。随机选取淘宝 App 内 15 个有代表性的广告场景，再按活跃度分层，对活跃用户采用较高采样率。所得数据不代表实际商业指标或运营条件。

#### 3.1.3 特征与标签

每次点击包括 22 个用户、商品和上下文类别属性，点击时间和购买时间序列，与购买时间对齐的原始成交价序列，以及派生出的累计 GMV 轨迹和最终标签。

#### 3.1.4 合规与数据发布

所有用户、商品、活动和广告位标识均经过不可逆哈希处理，直接或间接识别身份的属性已删除。仅保留学术建模需要的字段。特定的场景与用户采样使之不能直接反映真实商业场景。该基准已公开，以便进一步研究。

### 3.2 问题设置

样本为 $c=\langle x,t_c,\mathcal P\rangle$，$x\in\mathbb R^d$ 是类别特征的嵌入，$t_c$ 为点击时间，$\mathcal P=\{(t_i^p,p_i)\}_{i=1}^N$ 是归因窗内的购买序列。最终标签为 $y^*=\sum_{i=1}^N p_i$，仅在归因窗结束时才能确认。在某时刻 $t$，可取当时的部分标签 $y(t)=\sum_{t_i^p\le t}p_i$ 以更新模型。

**表 2.** 主要符号。

| 符号 | 定义 |
| --- | --- |
| $x$ | 用户、商品与上下文特征嵌入 |
| $t_c$ | 点击时点 |
| $\mathcal P$ | 带时间和价格的购买序列 |
| $t_i^p,p_i$ | 第 $i$ 笔购买的时点与成交价 |
| $N$ | 购买总次数 |
| $y^*$ | 最终 GMV 标签 |
| $y(t)$ | 截至 $t$ 的观测 GMV |
| $\tilde y(t)$ | 调整 $y(t)$ 后得到的伪标签 |
| $\hat y$ | GMV 预测 |

### 3.3 数据分析与探索性实验

总结有两点。一是 GMV 标签分布快速变化，宜在流式在线训练中建模延迟反馈。二是单购与复购的标签分布显著不同，分别建模有潜力。

#### 3.3.1 在线处理延迟反馈的重要性

图 2 计算不同时段点击的平均 GMV，午夜、9 点和 19 点附近出现峰值，说明流式更新有助于跟上行为变化。探索性实验中，离线模型只在 7 天归因窗结束后用 $y^*$ 每日更新，在线模型在每笔购买到来时立即用 $y(t)$ 更新。表 3 中在线模型 AUC 更高，体现了模型新鲜度的价值。

![各点击小时的平均 GMV](Delayed%20Feedback%20Modeling%20for%20Post-Click%20Gross%20Merchandise%20Volume%20Prediction-%20Benchmark%2C%20Insights%20and%20Approaches_files/figure-2.png)

**图 2.** 平均 GMV 标签的逐小时变化。

**表 3.** 在线训练相对离线训练的表现。

| 训练方式 | AUC |
| --- | ---: |
| 离线 | 0.8055 |
| 在线 | 0.8165 |

不过，直接在线使用部分标签仍会使估计有偏。图 3 显示，点击后即时购买只贡献约 40% 的最终 GMV。一天后累计超过 60%，之后稳步增长至归因结束，增长率逐渐放缓。直接把早期部分标签当目标会严重低估，需在在线训练中专门处理延迟。

![点击后的 GMV 累计比例](Delayed%20Feedback%20Modeling%20for%20Post-Click%20Gross%20Merchandise%20Volume%20Prediction-%20Benchmark%2C%20Insights%20and%20Approaches_files/figure-3.png)

**图 3.** 随时间累计可见的 GMV 比例。

#### 3.3.2 区分单购与复购的潜力

图 4 显示，复购样本的平均 GMV 更高，右尾更显著。双样本 Kolmogorov–Smirnov 检验的 $p$ 值按原文精度显示为 0.00，表明分布差异显著。单模型拟合两种分布可能较困难，因此分别建模有潜力。为检验能否区分两类样本，作者训练 MLP 路由器，在留出测试集上获得超过 0.80 的 AUC，表明复购可预测，且分塔建模可行。

![单购与复购的对数 GMV 密度分布](Delayed%20Feedback%20Modeling%20for%20Post-Click%20Gross%20Merchandise%20Volume%20Prediction-%20Benchmark%2C%20Insights%20and%20Approaches_files/figure-4.png)

**图 4.** 单购和复购样本的 GMV 分布差异明显。

## 4 方法

根据第 3.3 节的发现，READER 以复购感知双分支为主体，通过专门的在线去偏策略处理迟到反馈。模型采用先预训练、再在线学习的两阶段流程（图 5）。

![READER 模型及其预训练、首次购买、复购和归因结束时的更新流程](Delayed%20Feedback%20Modeling%20for%20Post-Click%20Gross%20Merchandise%20Volume%20Prediction-%20Benchmark%2C%20Insights%20and%20Approaches_files/figure-5.png)

**图 5.** READER 的工作流程。

### 4.1 复购感知双分支

#### 4.1.1 双分支预测器

为刻画单购与复购的分布差异，模型保留共同表征、分别进行预测。共享嵌入 $\mathrm{Emb}_t$ 和参数为 $\theta$ 的底座编码器生成 $h$。

$$
h=f_\theta(\mathrm{Emb}_t(x)).
\tag{2}
$$

在共享底座之上，两个独立 MLP 专家塔分别预测单购与复购 GMV。

$$
\hat y_s=f^S(h),\qquad \hat y_r=f^R(h).
\tag{3}
$$

#### 4.1.2 样本路由器

在线训练时，第一次购买一出现就需要决定样本分支。将路由和回归联合学习容易使梯度纠缠、两塔互相干扰，因此使用有独立嵌入和 MLP 编码器的路由器。温度参数为 $T$。

$$
r=\sigma\big(f_\phi(\mathrm{Emb}_\phi(x))/T\big).
\tag{4}
$$

输出 $r\in(0,1)$ 代表一次点击最终带来多次购买的概率。

#### 4.1.3 路由机制

线上预测以及只有首次购买信息时，使用 $r$ 决定路由。

$$
\hat y=
\begin{cases}
\hat y_s,&r\le\tau_1\quad\text{（单购）},\\
(1-r)\hat y_s+r\hat y_r,&\tau_1<r<\tau_2\quad\text{（混合）},\\
\hat y_r,&r\ge\tau_2\quad\text{（复购）}.
\end{cases}
\tag{5}
$$

阈值 $\tau_1=0.1$、$\tau_2=0.9$。两端的高置信度样本使用专门专家，中间模糊区域进行可微的软插值，缓解硬分配错误。

### 4.2 去偏策略

以真实标签对齐（GRA）为基础，模型还使用标签校准（LC）与部分标签遗忘（PLU）。

#### 4.2.1 标签校准器

对复购点击，当前累积金额 $y(t)$ 通常低于最终金额 $y^*$。校准器提高复购塔的训练目标，输入特征、点击后经过的时长及当前已知购买次数 $N_t$。

$$
\hat\delta=\operatorname{softplus}\big(f_\psi(\mathrm{Emb}_\psi(x),\Delta t,N_t)\big).
\tag{6}
$$

其中 $\mathrm{Emb}_\psi$ 和 $f_\psi$ 是校准器自己的嵌入与 MLP，距点击的标准化时间为

$$
\Delta t=\frac{t_i^p-t_c}{w_a}.
\tag{7}
$$

输出 $\hat\delta$ 近似真实的对数金额差。

$$
\delta=\log(1+y^*)-\log(1+y(t)).
\tag{8}
$$

调整后的伪标签为 $\tilde y(t)=\exp(\log(1+y(t))+\hat\delta)-1$，可为线上模型提供更准确的监督，减轻低估并提高稳定性。

#### 4.2.2 真实标签对齐与部分标签遗忘

校准标签提供了及时监督，但归因结束时，伪标签与真实金额仍可能不同。GRA 先按最终购买次数路由到单购或复购塔，再用完整标签拟合：

$$
\mathcal L_{\mathrm{GRA}}=
\frac{1}{|\mathcal D_{\mathrm{GR}}|}
\sum_{x\in\mathcal D_{\mathrm{GR}}}
|\log(1+\hat y_x)-\log(1+y_x^*)|.
\tag{9}
$$

$\mathcal D_{\mathrm{GR}}$ 为标签成熟的样本集合。在 GRA 之上，PLU 抑制最后一次购买时点 $t_N^p$ 的膨胀伪标签 $\tilde y^{(t_N^p)}$。该时点的实际累计金额已经等于真实值，但在线时还不知道这是最后一笔，校准可能错误增加金额。借鉴机器遗忘 [2]，作者仅抵消来自最后一次伪标签的影响，保留早先更新学到的行为规律。当真实值到来时，最大化

$$
\mathcal L_{\mathrm{PLU}}=
\frac1{|\mathcal D_{\mathrm{GR}}|}
\sum_{x\in\mathcal D_{\mathrm{GR}}}
|\log(1+\hat y_x)-\log(1+\tilde y_x^{(t_N^p)})|.
\tag{10}
$$

PLU 和 GRA 配合，避免最后一笔的膨胀标签误导训练，缓解残留偏差并提高稳定性。

### 4.3 两阶段训练流程

#### 4.3.1 预训练

使用完整标签和最终购买次数初始化各组件。对预测器按真实次数分流：

$$
\hat y=
\begin{cases}
\hat y_s,&N=1,\\
\hat y_r,&N>1.
\end{cases}
\tag{11}
$$

在预训练数据 $\mathcal D_{\mathrm{PRE}}$ 上最小化对数 MAE（探索性实验中，在长尾标签上优于所尝试的 MAE、MSE 及 log-MSE）。

$$
\mathcal L_{\mathrm{predictor}}^{\mathrm{pretrain}}
=\frac1{|\mathcal D_{\mathrm{PRE}}|}
\sum_{x\in\mathcal D_{\mathrm{PRE}}}
|\log(1+\hat y_x)-\log(1+y_x^*)|.
\tag{12}
$$

路由器真实标签为 $y_{\mathrm{router}}^*=\mathbb 1(N>1)$，采用交叉熵。

$$
\mathcal L_{\mathrm{router}}=-\frac1{|\mathcal D_{\mathrm{PRE}}|}
\sum_{x\in\mathcal D_{\mathrm{PRE}}}
[y^*_{\mathrm{router}}\log r+(1-y^*_{\mathrm{router}})\log(1-r)].
\tag{13}
$$

标签校准器在复购子集 $\mathcal D_{\mathrm{RE}}$ 上学习式（6）和（8）的差值。

$$
\mathcal L_{\mathrm{calib}}=\frac1{|\mathcal D_{\mathrm{RE}}|}
\sum_{x\in\mathcal D_{\mathrm{RE}}}|\hat\delta_x-\delta_x|.
\tag{14}
$$

#### 4.3.2 在线学习

用户持续购买、部分标签依次到达。首次购买时用路由器预测样本类型，按式（5）计算双分支输出。预测器的校准目标按复购概率混合当前金额与校准金额。

$$
\tilde y(t)=(1-r)y(t)+r\big(\exp(\log(1+y(t))+\hat\delta)-1\big).
\tag{15}
$$

$r$ 是复购概率，$\hat\delta$ 由式（6）得到。后续购买到达时，图 5 将已知复购样本更新到复购塔。实验在在线阶段冻结校准器，因为持续更新校准器收益很小。使用预测 $\hat y$ 和伪目标 $\tilde y$，更新双分支预测器和路由器，最小化在线数据流 $\mathcal D_{\mathrm{ON}}$ 上的 log-MAE。

$$
\mathcal L_{\mathrm{online}}
=\frac1{|\mathcal D_{\mathrm{ON}}|}\sum_{x\in\mathcal D_{\mathrm{ON}}}
|\log(1+\hat y_x)-\log(1+\tilde y_x)|.
\tag{16}
$$

整体最小化在线损失与式（9）、（10）去偏损失的加权组合。

$$
\mathcal L_{\mathrm{overall}}
=\mathcal L_{\mathrm{online}}+
\lambda_1(\mathcal L_{\mathrm{GRA}}-\lambda_2\mathcal L_{\mathrm{PLU}}).
\tag{17}
$$

$\lambda_1=0.1$、$\lambda_2=0.5$。

> **译注**　图 5 将首次购买的目标画作未调整的 $y(t_1^p)$，正文式（15）则明确给出以 $r$ 混合观测与校准金额。这里保留两处原有口径，细节见详解。

## 5 实验

### 5.1 实验设置

#### 5.1.1 基线

- **Pre-Single** 只用预训练数据，以后保持冻结。
- **Offline-Single** 只用真实 $y^*$，每天更新一次。
- **Online-Single** 每笔购买发生时用已知部分 $y(t)$ 更新。
- **Pre-Dual、Offline-Dual、Online-Dual** 为上述三种方式的双分支版本。
- **Oracle-Single 与 Oracle-Dual** 在首次购买时便以完整标签训练，分别为单双分支上界参照。这些数据在真实在线系统中无法预先获得。

#### 5.1.2 训练设置

Pre-Single 和 Pre-Dual 以外的模型采用两阶段流程。预训练用第 0 至 50 天的点击，在线学习覆盖第 57 至 82 天。训练为一个轮次 [21]，在 $\{10^{-2},10^{-3},10^{-4}\}$ 中搜索学习率。复购样本可能进入在线训练多次，但标签会变化，作者未观察到单轮次过拟合 [6]。

#### 5.1.3 指标

AUC 衡量样本对的排序一致性，ACC 衡量 GMV 相对误差在 20% 以内的样本比例，ALPR 为对数相对误差的平均值。公式见附录 A。

### 5.2 主要结果

**表 4.** GMV 预测表现。Oracle 仅作参照。最末行保留原表的相对提升口径。

| 方法 | AUC ↑ | ACC ↑ | ALPR ↓ |
| --- | ---: | ---: | ---: |
| Oracle-Single | 0.8168 | 0.2580 | 0.7823 |
| Oracle-Dual | 0.8486 | 0.4134 | 0.6273 |
| Pre-Single | 0.8035 | 0.2488 | 0.8220 |
| Offline-Single | 0.8055 | 0.2556 | 0.8125 |
| Online-Single | 0.8165 | 0.2495 | 0.8079 |
| Pre-Dual | 0.8045 | 0.2466 | 0.8213 |
| Offline-Dual | 0.8114 | 0.2507 | 0.7974 |
| Online-Dual | 0.8161 | 0.2562 | 0.8506 |
| READER | **0.8235** | **0.2612** | **0.7523** |
| 原文报告的相对改善 | +0.86% | +2.19% | −6.88% |

READER 在三个指标上均优于对比方法。作者报告，相比 Online-Single，AUC 相对提升 0.86%，ALPR 下降 6.88%；相比 Offline-Single，ACC 相对提升 2.19%。READER 优于 Oracle-Single，并缩小与 Oracle-Dual 的差距。作者还强调，复购感知双分支提升了表现，Oracle、预训练和离线设定下的单双分支比较整体支持该结构。在线学习直接换成双分支后，ACC 提升，但 AUC 和 ALPR 变差，说明需叠加去偏方法。

> **译注**　按表 4，ACC 的最高非 READER、非 Oracle 基线是 Online-Dual（0.2562），不是正文比较的 Offline-Single（0.2556）。ALPR 的最低基线是 Offline-Dual（0.7974），不是正文比较的 Online-Single（0.8079）。与逐指标最强基线相比，READER 的 ACC 相对提高约 1.95%，ALPR 降低约 5.66%。此外，Pre-Dual 与 Offline-Dual 的 ACC 均低于各自单分支版本。表内指标和正文给出的比较口径仍按原文保留。

### 5.3 消融研究

#### 5.3.1 去偏方法

**表 5.** 标签校准（LC）、真实标签对齐（GRA）与部分标签遗忘（PLU）的消融。

| LC | GRA | PLU | AUC ↑ | ACC ↑ | ALPR ↓ |
| --- | --- | --- | ---: | ---: | ---: |
| 无 | 无 | 无 | 0.8161 | 0.2562 | 0.8506 |
| 有 | 无 | 无 | 0.8180 | 0.2568 | 0.7738 |
| 有 | 有 | 无 | 0.8235 | 0.2604 | 0.7534 |
| 有 | 有 | 有 | 0.8235 | 0.2612 | 0.7523 |

每种去偏方法在此消融序列中都有贡献。仅标签校准小幅提升 AUC，明显降低 ALPR。再用真实标签对齐，AUC 增加 0.0055，ACC 也改善，说明归因期结束后反馈有用。PLU 在 AUC 持平的同时进一步提高 ACC、降低 ALPR。

#### 5.3.2 架构设计

为排除延迟与错误路由影响，在 Oracle 条件下于首次购买时提供最终标签 $y^*$，检验各结构的理想表现。Single-Branch 共用单模型。Independent Dual-Branch 使用两座完全独立的塔。Frozen-Bottom Dual-Branch 共享固定的特征提取器。Shared-Bottom Dual-Branch 共享可训练的底座，预测头独立。

**表 6.** Oracle 条件下的架构比较。

| 架构 | AUC ↑ | ACC ↑ | ALPR ↓ |
| --- | ---: | ---: | ---: |
| 单分支 | 0.8168 | 0.2580 | 0.7823 |
| 独立双分支 | 0.8348 | 0.3772 | 0.6819 |
| 冻结底座的双分支 | 0.8404 | 0.3902 | 0.6593 |
| 共享可训底座的双分支 | **0.8520** | **0.4124** | **0.6199** |

共享可训底座的双分支优于其余方案。作者据此认为，共享底层表征有利于捕捉共同的行为线索，在线适应的底座重要，异质分布在一个塔中共同拟合并不理想。这符合第 3.3.2 节的分析。

#### 5.3.3 路由策略

硬路由以 0.5 为界，$r<0.5$ 选单购塔，否则选复购塔。混合路由按式（5）将两端样本分派给专门塔，中间不确定时插值。

**表 7.** 不同路由策略的表现。

| 策略 | AUC ↑ | ACC ↑ | ALPR ↓ |
| --- | ---: | ---: | ---: |
| 硬路由 | 0.8066 | 0.2538 | 0.8566 |
| 混合路由 | **0.8161** | **0.2562** | **0.8506** |

混合路由在各指标上优于硬路由，说明路由设计对复购感知预测重要。更先进的路由策略是下一步可研究的方向。

## 6 结论

本文处理广告中受到忽视的点击后 GMV 延迟反馈问题。TRACE 覆盖每条点击引起的完整购买事件序列，为研究在线训练和延迟反馈提供公开基准。根据流式训练的优势与复购分别建模的潜力，本文提出由复购感知双分支和在线去偏策略组成的 READER。实验表明 READER 优于基线，消融证实了各个模块的作用。作者期望数据、分析和方法能够为在线广告的 GMV 预测提供实践参考。

## 致谢

本研究由国家自然科学基金（62432011、62372390）、福建省杰出青年科学基金（2025J010001）和阿里巴巴创新研究计划资助。Chen Lin 为通信作者。第一作者在阿里巴巴实习期间完成此项工作。

## 参考文献

[1] Gagan Aggarwal, Ashwinkumar Badanidiyuru, Santiago R Balseiro, Kshipra Bhawalkar, Yuan Deng, Zhe Feng, Gagan Goel, Christopher Liaw, Haihao Lu, Mohammad Mahdian, et al. 2024. Auto-bidding and auctions in online advertising: A survey.ACM SIGecom Exchanges22, 1 (2024), 159–183.

[2] Lucas Bourtoule, Varun Chandrasekaran, Christopher A Choquette-Choo, Hengrui Jia, Adelin Travers, Baiwu Zhang, David Lie, and Nicolas Papernot. 2021. Machine unlearning. In 2021 IEEE symposium on security and privacy (SP). IEEE, 141–159.

[3] Zhangming Chan, Yu Zhang, Shuguang Han, Yong Bai, Xiang-Rong Sheng, Siyuan Lou, Jiacen Hu, Baolin Liu, Yuning Jiang, Jian Xu, et al. 2023. Capturing conversion rate fluctuation during sales promotions: A novel historical data reuse approach. In Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 3774–3784.

[4] Olivier Chapelle. 2014. Modeling delayed feedback in display advertising. In The 20th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, KDD ’14, New York, NY, USA - August 24 - 27, 2014, Sofus A. Macskassy, Claudia Perlich, Jure Leskovec, Wei Wang, and Rayid Ghani (Eds.). ACM, 1097– 1105. doi:10.1145/2623330.2623634

[5] Sishuo Chen, Zhangming Chan, Xiang-Rong Sheng, Lei Zhang, Sheng Chen, Chenghuan Hou, Han Zhu, Jian Xu, and Bo Zheng. 2025. See Beyond a Single View: Multi-Attribution Learning Leads to Better Conversion Rate Prediction. In Proceedings of the 34th ACM International Conference on Information and Knowledge Management. 5600–5608.

[6] Yu Chen, Jiaqi Jin, Hui Zhao, Pengjie Wang, Guojun Liu, Jian Xu, and Bo Zheng. 2022. Asymptotically Unbiased Estimation for Delayed Feedback Modeling via Label Correction. In WWW ’22: The ACM Web Conference 2022, Virtual Event, Lyon, France, April 25 - 29, 2022, Frédérique Laforest, Raphaël Troncy, Elena Simperl, Deepak Agarwal, Aristides Gionis, Ivan Herman, and Lionel Médini (Eds.). ACM, 369–379. doi:10.1145/3485447.3511965

[7] Sunhao Dai, Yuqi Zhou, Jun Xu, and Ji-Rong Wen. 2023. Dually enhanced delayed feedback modeling for streaming conversion rate prediction. In Proceedings of the 32nd ACM International Conference on Information and Knowledge Management. 390–399.

[8] Chenlu Ding, Jiancan Wu, Yancheng Yuan, Junfeng Fang, Cunchun Li, Xiang Wang, and Xiangnan He. 2025. Addressing Delayed Feedback in Conversion Rate Prediction via Influence Functions.CoRRabs/2502.01669 (2025). arXiv:2502.01669 doi:10.48550/ARXIV.2502.01669

[9] Siyu Gu, Xiang-Rong Sheng, Ying Fan, Guorui Zhou, and Xiaoqiang Zhu. 2021. Real Negatives Matter: Continuous Training with Real Negatives for Delayed Feedback Modeling. In KDD ’21: The 27th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, Virtual Event, Singapore, August 14-18, 2021, Feida Zhu, Beng Chin Ooi, and Chunyan Miao (Eds.). ACM, 2890–2898. doi:10.1145/3447548.3467086

[10] Sofia Ira Ktena, Alykhan Tejani, Lucas Theis, Pranay Kumar Myana, Deepak Dilipkumar, Ferenc Huszár, Steven Yoo, and Wenzhe Shi. 2019. Addressing delayed feedback for continuous training with neural networks in CTR prediction. In Proceedings of the 13th ACM Conference on Recommender Systems, RecSys 2019, Copenhagen, Denmark, September 16-20, 2019, Toine Bogers, Alan Said, Peter Brusilovsky, and Domonkos Tikk (Eds.). ACM, 187–195. doi:10.1145/3298689.3347002

[11] Ningyuan Li, Zhilin Zhang, Tianyan Long, Yuyao Liu, Rongquan Bai, Yurong Chen, Xiaotie Deng, Pengjie Wang, Chuan Yu, Jian Xu, et al. 2025. Beyond Advertising: Mechanism Design for Platform-Wide Marketing Service “QuanZhanTui”. In Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 2. 1447–1457.

[12] Qiming Liu, Xiang Ao, Yuyao Guo, and Qing He. 2024. Online conversion rate prediction via multi-interval screening and synthesizing under delayed feedback. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 38. 8796–8804.

[13] Yanshi Wang, Jie Zhang, Qing Da, and Anxiang Zeng. 2020. Delayed feedback modeling for the entire space conversion rate prediction.arXiv preprint arXiv:2011.11826(2020).

[14] Shen Xin, Martin Ester, Jiajun Bu, Chengwei Yao, Zhao Li, Xun Zhou, Yizhou Ye, and Can Wang. 2019. Multi-task based sales predictions for online promotions. In Proceedings of the 28th ACM international conference on information and knowledge management. 2823–2831.

[15] Jia-Qi Yang, Xiang Li, Shuguang Han, Tao Zhuang, De-Chuan Zhan, Xiaoyi Zeng, and Bin Tong. 2021. Capturing Delayed Feedback in Conversion Rate Prediction via Elapsed-Time Sampling. In Thirty-Fifth AAAI Conference on Artificial Intelligence, AAAI 2021, Thirty-Third Conference on Innovative Applications of Artificial Intelligence, IAAI 2021, The Eleventh Symposium on Educational Advances in Artificial Intelligence, EAAI 2021, Virtual Event, February 2-9, 2021. AAAI Press, 4582–4589. doi:10.1609/AAAI.V35I5.16587

[16] Jia-Qi Yang, Xiang Li, Shuguang Han, Tao Zhuang, De-Chuan Zhan, Xiaoyi Zeng, and Bin Tong. 2021. Capturing delayed feedback in conversion rate prediction via elapsed-time sampling. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 35. 4582–4589.

[17] Borui Ye, Shuo Yang, Binbin Hu, Zhiqiang Zhang, Youqiang He, Kai Huang, Jun Zhou, and Yanming Fang. 2022. Gaia: Graph Neural Network with Temporal Shift aware Attention for Gross Merchandise Value Forecast in E-commerce. In 38th IEEE International Conference on Data Engineering, ICDE 2022, Kuala Lumpur, Malaysia, May 9-12, 2022. IEEE, 3320–3326. doi:10.1109/ICDE53745.2022.00313

[18] Yuya Yoshikawa and Yusaku Imai. 2018. A nonparametric delayed feedback model for conversion rate prediction.arXiv preprint arXiv:1802.00255(2018).

[19] Jiahao Yu, Haozhuang Liu, Yeqiu Yang, Lu Chen, Wu Jian, Yuning Jiang, and Bo Zheng. 2025. TranSUN: A Preemptive Paradigm to Eradicate Retransformation Bias Intrinsically from Regression Models in Recommender Systems.arXiv preprint arXiv:2505.13881(2025).

[20] Qianyu Yu, Shuo Yang, Zhiqiang Zhang, Ya-Lin Zhang, Binbin Hu, Ziqi Liu, Kai Huang, Xingyu Zhong, Jun Zhou, and Yanming Fang. 2021. A Graph Attention Network Model for GMV Forecast on Online Shopping Festival. In Web and Big Data - 5th International Joint Conference, APWeb-W AIM 2021, Guangzhou, China, August 23-25, 2021, Proceedings, Part I (Lecture Notes in Computer Science, Vol. 12858), Leong Hou U, Marc Spaniol, Yasushi Sakurai, and Junying Chen (Eds.). Springer, 134–139. doi:10.1007/978-3-030-85896-4_11

[21] Zhao-Yu Zhang, Xiang-Rong Sheng, Yujing Zhang, Biye Jiang, Shuguang Han, Hongbo Deng, and Bo Zheng. 2022. Towards understanding the overfitting phenomenon of deep click-through rate models. In Proceedings of the 31st ACM international conference on information & knowledge management. 2671–2680.

[22] Yunfeng Zhao, Xu Yan, Xiaoqiang Gui, Shuguang Han, Xiang-Rong Sheng, Guoxian Yu, Jufeng Chen, Zhao Xu, and Bo Zheng. 2023. Entire space cascade delayed feedback modeling for effective conversion rate prediction. In CIKM. 4981–4987.

[23] Han Zhu, Junqi Jin, Chang Tan, Fei Pan, Yifan Zeng, Han Li, and Kun Gai. 2017. Optimized cost per click in taobao display advertising. In Proceedings of the 23rd ACM SIGKDD international conference on knowledge discovery and data mining. 2191–2200.

## 附录 A · 评估指标

设 $y$ 为真实标签，$\hat y$ 为预测值。

**AUC。** 对回归问题，从样本中随机取一对 $(i,j)$，预测反映真实排序的概率定义为

$$
\mathrm{AUROC}=\Pr\big((\hat y_i-\hat y_j)(y_i-y_j)>0\big).
\tag{18}
$$

它表示排序正确的样本对比例。理想排序为 1，在没有并列的条件下随机排序为 0.5。原文未说明如何另行计入并列样本。

**准确率（ACC）。** 相对误差不超过 20% 的比例。

$$
\mathrm{ACC}
=\frac1N\sum_{i=1}^N\mathbb 1\left(\frac{|\hat y_i-y_i|}{|y_i|}\le0.2\right).
\tag{19}
$$

$N$ 是样本数，指示函数只在条件满足时取 1。这里统一使用 $N$ 作为分母，与原文文字定义一致。

**绝对对数相对误差（ALPR）。** 用对数衡量预测值与真实值之间平均的倍数偏差。

$$
\mathrm{ALPR}=\frac1N\sum_{i=1}^N\left|\log_2\left(\frac{\hat y_i}{y_i}\right)\right|.
\tag{20}
$$

相对 MSE 和 MAE，ALPR 对目标特别大的极端样本不那么敏感，更能反映不同量级的预测准确度。本文数据是已产生交易的点击，该公式要求标签和预测为正值。
