# 延迟反馈下转化率预测的反馈偏移校正

**原题**　A Feedback Shift Correction in Predicting Conversion Rates under Delayed Feedback

**作者**　Shota Yasui、Gota Morishita、Komei Fujita、Masashi Shibata，均来自 CyberAgent, Inc.（日本东京涩谷）。前两位作者贡献相同。

**作者邮箱**　yasui_shota@cyberagent.co.jp、morishit_gota@cyberagent.co.jp、fujita_komei@cyberagent.co.jp、shibata_masashi@cyberagent.co.jp。

**出处**　The Web Conference 2020（WWW ’20），2020 年 4 月 20–24 日，中国台湾台北。ACM，美国纽约，7 页。ISBN 978-1-4503-7023-3/20/04。[DOI 10.1145/3366423.3380032](https://doi.org/10.1145/3366423.3380032)。本译文依据 arXiv:2002.02068v1（2020 年 2 月 6 日）的 PDF。

**版权**　© 2020 IW3C2（国际万维网大会委员会）。原文以 [CC BY 4.0 国际许可协议](https://creativecommons.org/licenses/by/4.0/) 发布。作者保留在适当署名的前提下，通过个人网站和企业网站传播本文的权利。

## 摘要

在展示广告中，转化率是用户在广告主网站上执行某个预先定义的操作（如购买商品）的概率。预测转化率是估算广告展示价值的基础。然而，一次点击与由它带来的转化之间往往有较长延迟。由于反馈延迟，收集训练数据时，有些本应为正的样本尚未完成转化，因而被标记为负。训练数据和线上生产环境中的条件标签分布由此产生差异。本文将这种情况称为**反馈偏移**。我们用通常用于校正协变量偏移的重要性加权方法解决这个问题，并证明了该方法在反馈偏移下的一致性。离线和在线实验结果表明，所提方法的表现优于已有方法。

**ACM CCS 分类**　信息系统 → 展示广告。计算方法 → 协变量偏移下的学习。

**关键词**　延迟反馈、转化率预测、重要性权重。

## 1 引言

过去十年，通过实时竞价程序化购买广告，已成为效果类展示广告中的常用方式。广告主可以选择多种付费方式，例如按展示付费（CPM）、按点击付费（CPC）和按转化付费（CPA）。广告主更愿意为有可能带来利润的转化付费，因此偏好 CPA。本文关注的 CPA 模式仅在用户点击广告并在广告主网站上完成预先定义的操作后收费。在这一模式下，准确预测转化率（CVR）对于估算一次广告展示的价值至关重要。

然而，一次点击发生后，需要经过一段时间才会出现由它带来的转化。在生产环境中，训练数据往往在模型训练前夕收集。对接近训练时点的样本，一部分转化还没有被观测到，从而造成训练样本的标签错误。测试数据会跟踪足够长的时间，以便给出准确的标签，因此训练集和测试集的条件标签分布存在差异。

一种做法是等待固定的时间窗，再给广告点击打标签并用这些数据训练。但如 [2] 所述，时间窗较短时，训练集中的正样本更容易被错标为负。所有可用于训练的样本都至少有一个时间窗那么旧。时间窗较长时，季节性和广告活动变化会造成更大的时间偏移，使训练出的模型难以反映当前情况。

已有研究涉及延迟反馈问题。据我们所知，最早处理该问题的是 [2]。[2] 假设转化延迟服从指数分布，提出一个预测 CVR 的模型和一个预测转化延迟的模型，并通过期望最大化（EM）算法或梯度下降联合训练这两个模型。[25] 扩展了这一思路，提出用非参数模型估计延迟分布。

上述研究主要关注 CVR 预测。[12] 研究的是视频广告的点击率（CTR）预测。其平台的特征分布变化剧烈，需要用新鲜数据在线训练模型，因此也遇到了延迟反馈问题。

本文将延迟反馈视为一种特征分布保持相同、训练与测试的条件标签分布不同的数据偏移，称之为**反馈偏移**。与这一概念密切相关的是协变量偏移。在协变量偏移下，训练与测试的特征分布不同，但给定特征的标签分布保持不变 [18]。与协变量偏移类似，反馈偏移也会使经验损失失去一致性，降低模型表现。为此，我们采用重要性加权（IW）。这是校正协变量偏移的一种常用方法 [18]。类似 [20]，下文将证明重要性加权后的损失估计在反馈偏移下也具有一致性。由于计算准确的权重需要未知的测试数据分布，我们先估计权重，再用估得的权重训练 CVR 模型。

我们进行了两项离线实验和一项在线实验。离线实验分别使用 Criteo 发布的公开转化日志<sup>[1](#footnote-1)</sup>和 Dynalyst 提供的内部数据<sup>[2](#footnote-2)</sup>。第一项实验使用公开数据检验所提方法的有效性。第二项实验把重要性加权引入场感知因子分解机（FFM）[10]，将得到的方法称为 FFMIW。我们用内部数据评估 FFMIW，发现它在特定条件下优于 FFM。最后，我们根据离线结果开展线上 A/B 测试，检验所提方法在生产系统中的效果。

## 2 相关工作

部分 CVR 预测研究忽略了延迟反馈问题 [1, 3, 9, 14, 16]。自 [2] 发表以来，延迟反馈受到持续关注，近年来已有多项研究试图解决这一问题 [12, 17, 22, 25]。[2] 还指出，延迟反馈问题与正例—未标注学习（PU 学习）有关。

我们将延迟反馈视为反馈偏移。类似协变量偏移的校正方法，可以用重要性加权处理反馈偏移。协变量偏移也被称为样本选择偏差，已有大量研究 [5, 7, 18, 21, 26]。另一个相关概念是标签偏移，即训练与测试的标签分布不同。原文将这种更一般的标签分布差异与反馈偏移联系起来 [13, 19, 27]。

多臂老虎机算法中的延迟反馈也有相关研究 [8, 15, 23, 24]。多臂老虎机问题的目标是依次作出决策，以最小化累计遗憾。本文的目标是预测 CVR 并据此确定广告竞价的出价。多臂老虎机问题同样要考虑奖励反馈的延迟，[8, 23, 24] 在观测到奖励的时刻更新奖励估计器。

## 3 初步分析

我们分析 Criteo 和 Dynalyst 数据集，验证实际数据中确实存在转化延迟。

首先，我们在 Criteo 数据集上计算了不同观察时长下的 CVR。图 1 展示了点击到转化之间的延迟。30% 的转化在点击后不到 1 小时发生，约一半在 1 天后才发生，还有 13% 在两周后才发生。这样长的延迟意味着相当一部分训练样本会被错标，进而造成训练集和测试集的标签分布不同。

![Criteo 点击到转化的累计分布，横轴为距点击的小时数，纵轴为已观测转化的比例](A%20Feedback%20Shift%20Correction%20in%20Predicting%20Conversion%20Rates%20under%20Delayed%20Feedback_files/figure-1.png)

**图 1.** Criteo 数据集上从点击到转化的延迟累积分布。

如第 1 节所述，一种避免延迟导致标签错误的办法是等待固定的时间窗再打标签。但从图 1 可以看到，要观测到约 90% 的转化，至少需要等待两周。如果把固定时间窗设为两周，最近两周内采集的样本就没有标签，因而无法用于训练 CVR 模型。然而，广告活动经常变化，会使训练和测试数据产生偏移。例如，[2] 中有 11.3% 的流量来自新的广告活动。除了广告活动变化，新商品上市和特殊事件也会影响 CVR。例如，图 2 中 Dynalyst 数据的 CVR 在特定时段出现了上升。因此，单纯等待固定时间窗并非消除延迟影响的最佳方法。使用新鲜数据可以缓解随时间产生的数据偏移，但如引言所述，这些样本又容易因为延迟反馈而被错标。关键在于既使用新鲜数据，又校正延迟带来的影响。

![Dynalyst 逐日归一化 CVR，横轴为第 1 到第 16 天](A%20Feedback%20Shift%20Correction%20in%20Predicting%20Conversion%20Rates%20under%20Delayed%20Feedback_files/figure-2.png)

**图 2.** Dynalyst 数据集上归一化后的观测 CVR。

其次，我们计算了 Criteo 和 Dynalyst 数据集中转化延迟的经验概率密度。Criteo 数据呈现出 24 小时周期，因为人们在一天的某些时段上网更频繁 [2]。如图 3 和图 4 所示，不同广告活动的周期模式也不相同。[2] 忽略这种周期性并假设延迟服从指数分布。我们提出的重要性加权方法可以用灵活的模型估计权重，从而捕捉延迟分布中的起伏并提高 CVR 预测效果。

![Criteo 三个广告活动的延迟密度，平均延迟分别为 50、107 和 157 小时](A%20Feedback%20Shift%20Correction%20in%20Predicting%20Conversion%20Rates%20under%20Delayed%20Feedback_files/figure-3.png)

**图 3.** Criteo 数据集中三个广告活动从点击到转化的延迟概率密度。三个活动选自平均延迟不同的多个广告活动。

![Dynalyst 活动 S、M、L 的延迟密度，平均延迟分别为 77、95 和 103 小时](A%20Feedback%20Shift%20Correction%20in%20Predicting%20Conversion%20Rates%20under%20Delayed%20Feedback_files/figure-4.png)

**图 4.** Dynalyst 数据集中三个平均延迟不同的广告活动从点击到转化的延迟概率密度。

## 4 延迟反馈

本节描述 CVR 预测中的延迟反馈机制，并说明它如何造成训练与测试的条件标签分布差异，即反馈偏移。

### 4.1 延迟反馈的形式化

设 $\mathcal X\subseteq\mathbb R^d$，定义下列随机变量。

- $X\in\mathcal X$ 表示特征。
- $Y\in\{0,1\}$ 表示训练时可观测的标签。训练数据收集时已观测到转化，则 $Y=1$。
- $C\in\{0,1\}$ 表示最终转化标签。若最终发生转化，则 $C=1$。
- $S\in\{0,1\}$ 表示训练标签是否正确。若 $Y=C$，则 $S=1$。
- $D\in\mathbb R$ 表示点击到转化的延迟。当 $C=0$ 时，$D$ 无定义。
- $E\in\mathbb R$ 表示从点击到训练时点的已过时长。

完整数据结构为 $(X,Y,E,D,C,S)$。由于 $C$ 和 $S$ 在训练时不可观测，训练数据由样本 $(x_i,y_i,e_i,d_i)$ 构成，小写字母表示相应随机变量的实现值。当 $y_i=0$ 时，$d_i$ 缺失。

训练数据中标记为正的样本都是真正例（$C=1$），而且由于 $Y=C$，这些样本的训练标签是正确的（$S=1$）。形式化地，$Y=1\iff(S=1,\ C=1)$。在延迟反馈场景中，一些正样本的已过时长 $E$ 短于转化延迟 $D$，因此被错标，即 $E<D\implies S=0$。虽然 $C=1$，这类样本却被打上 $Y=0$ 的标签。例如，一条接近训练数据截止时点的点击，可能当时还未转化，后来则发生了转化。训练集里标为负的样本因此既包含假负例，也包含真负例，即 $Y=0\iff(C=0\text{ 或 }S=0)$。

据此，$Y$ 和 $C$ 的条件分布满足以下关系。

$$
P(Y=1\mid X=x)=P(C=1\mid X=x)\,P(S=1\mid C=1,X=x).
\tag{1}
$$

$$
P(Y=0\mid X=x)=P(C=0\mid X=x)+P(S=0,C=1\mid X=x).
\tag{2}
$$

式（1）表示训练标签为正的概率等于发生转化且被正确标为正的概率。式（2）表示训练标签为负的概率等于未发生转化的概率加上发生了转化却被错标的概率。

CVR 预测的目标是估计 $P(C=1\mid X)$。训练数据中无法观测到 $C$，所以必须用 $Y$ 训练 CVR 预测模型。我们把延迟反馈看作特征分布 $P(X)$ 保持不变、训练条件标签分布 $P(Y\mid X)$ 与测试条件标签分布 $P(C\mid X)$ 存在差异的问题，称之为**反馈偏移**。

### 4.2 问题形式化

设损失函数为 $\mathcal L(x,y,\hat y)\colon\mathcal X\times\mathcal Y\times\mathcal Y\to[0,\infty)$。为简化表述，假设模型是参数化的。记预测 $C$ 的模型为 $\hat f(x,\theta)$，其中 $\theta\in\Theta\subset\mathbb R^b$。在真实标签分布下计算的期望测试误差，即泛化误差 $G$，写为

$$
G\equiv\mathbb E_{(x,c)\sim(X,C)}
  \big[\mathcal L\big(x,c;\hat f(x,\theta)\big)\big].
\tag{3}
$$

令 $\theta^*\in\arg\min_{\theta\in\Theta}G$。我们的目标是估计 $\theta^*$，进而得到 CVR 预测器。通常可以用经验风险最小化（ERM）来估计 $\theta^*$。计算经验风险需要 $c_i$，但训练期内无法观测到它。改用 $y_i$ 时，经验风险定义为

$$
\hat G^{(n)}\equiv \frac{1}{n}\sum_{i=1}^{n}
  \mathcal L\big(x_i,y_i;\hat f(x_i,\theta)\big).
\tag{4}
$$

对上述经验风险求最小值得到估计量 $\hat\theta_{\mathrm{ERM}}^{(n)}$。若 $c_i$ 与 $y_i$ 来自相同的条件标签分布，则该估计量具有一致性 [18]。

$$
\hat\theta_{\mathrm{ERM}}^{(n)}
  \equiv \arg\min_{\theta\in\Theta}\hat G^{(n)}.
\tag{5}
$$

在延迟反馈下，反馈偏移使 $c_i$ 所来自的测试条件标签分布与 $y_i$ 所来自的训练条件标签分布不同。因此，多数情况下 ERM 估计量不具有一致性。

$$
\lim_{n\to\infty}\hat\theta_{\mathrm{ERM}}^{(n)}\ne\theta^*.
$$

具体来说，从式（1）和式（2）可知 $P(Y=1\mid X=x)\le P(C=1\mid X=x)$，因而 CVR 预测容易出现向下偏差。

## 5 重要性加权（IW）方法

为获得一致的 ERM 估计量，我们引入**反馈偏移重要性权重**（feedback shift importance weight，FSIW）。先给出理论依据，再说明如何估计该权重。

### 5.1 理论依据

使用 FSIW 加权的经验损失定义如下。

$$
\hat G_{\mathrm{IW}}^{(n)}
  \equiv \frac{1}{n}\sum_{i=1}^{n}
  \frac{P(C=y_i\mid X=x_i)}{P(Y=y_i\mid X=x_i)}
  \mathcal L\big(x_i,y_i;\hat f(x_i,\theta)\big).
\tag{6}
$$

**定理 5.1**　在反馈偏移下，使用 FSIW 加权的损失具有一致性，即

$$
\lim_{n\to\infty}\hat G_{\mathrm{IW}}^{(n)}
  =\mathbb E_{(x,c)\sim(X,C)}
  \big[\mathcal L\big(x,c;\hat f(x,\theta)\big)\big].
\tag{7}
$$

> **译注**　原文式（7）右侧的损失函数使用了 $y$ 和 $x_i$，这里按式（3）和证明末行统一为 $c$ 和 $x$。

**证明**　由于特征分布保持不变，根据大数定律，有

$$
\begin{aligned}
\lim_{n\to\infty}\hat G_{\mathrm{IW}}^{(n)}
&=\mathbb E_{(x,y)\sim(X,Y)}
\left[\frac{P(C=y\mid X=x)}{P(Y=y\mid X=x)}
\mathcal L\big(x,y;\hat f(x,\theta)\big)\right] \\
&=\int \sum_{y\in\{0,1\}}
\frac{P(C=y\mid X=x)}{P(Y=y\mid X=x)}
\mathcal L\big(x,y;\hat f(x,\theta)\big)
P(Y=y\mid X=x)\,dP_X(x) \\
&=\int \sum_{y\in\{0,1\}}
P(C=y\mid X=x)\,\mathcal L\big(x,y;\hat f(x,\theta)\big)\,dP_X(x) \\
&=\int \sum_{c\in\{0,1\}}
\mathcal L\big(x,c;\hat f(x,\theta)\big)\,P(C=c\mid X=x)\,dP_X(x) \\
&=\mathbb E_{(x,c)\sim(X,C)}\big[\mathcal L\big(x,c;\hat f(x,\theta)\big)\big].
\end{aligned}
$$

> **译注**　以上推导将原文对二值标签的积分写为求和。权重比值要求测试分布中概率非零的特征与标签组合，在训练分布中也有非零概率。

上述证明未指定模型、损失函数或参数学习方法，所以该加权方法可以用于多种模型和算法。

由于式（6）的加权经验损失一致地估计了式（3）的真实损失，只要对它求最小值，就可以得到 $\theta^*$ 的一致估计。直接估计 FSIW 的难点在于，分子 $P(C=y\mid X=x)$ 正是我们最终要预测的东西。延迟反馈场景允许间接估计 FSIW。下一节说明具体做法。

### 5.2 FSIW 的估计

由式（1）和式（2）可得

$$
\frac{P(C=1\mid X=x)}{P(Y=1\mid X=x)}
  =\frac{1}{P(S=1\mid C=1,X=x)}.
\tag{8}
$$

$$
\frac{P(C=0\mid X=x)}{P(Y=0\mid X=x)}
  =1-\frac{P(S=0,C=1\mid X=x)}{P(Y=0\mid X=x)}.
\tag{9}
$$

因此，可以将点击后的已过时长和其他特征作为输入，分别估计两项概率。正样本的权重是最终正样本在当前时点已被正确标记的概率 $P(S=1\mid C=1,X=x)$ 的倒数。负样本的权重是观察到的负样本为真负例的概率，即式（9）右侧。

为估计这两个概率，我们构造一份人为包含延迟反馈的数据。先设定一个称为**反事实截止时长**的量 $\tau$，用它把实际的数据截止时点 $T$ 提前到 $T-\tau$。接着，丢弃在反事实截止时点之后发生点击的样本。如果 $\tau$ 足够长，保留下的点击在实际时点 $T$ 已观察了足够久，因此假设原观测标签 $Y=C$。实验部分还会分析该假设不完全满足时的方法表现。然后，计算从点击到反事实截止时点的已过时长 $e_i'=e_i-\tau$。最后，以 $T$ 时的标签作为参照，给保留样本标注 $S$。若实际观测标签为 $Y=1$，则根据转化发生在反事实截止时点之前还是之后，判定反事实标签是否正确。若 $Y=0$，则令 $S=1$。由此得到带有 $S$ 标签的人工数据集。

估计 $P(S=1\mid C=1,X=x)$ 时，只用人工数据里在实际时点 $T$ 已观测到转化的样本，因为在这份数据中用 $Y=1$ 近似 $C=1$。用这些样本训练模型 $M$ 后，在原训练集中所有 $Y=1$ 的样本上预测 $S$，包括用于训练辅助模型的样本，以估计这一概率。估计式（9）右侧的概率时，使用人工数据中原标签 $Y=0$ 的样本，以及原标签 $Y=1$ 但被标为 $S=0$ 的样本。这些样本在反事实截止时点下都表现为负。用它们训练另一个模型，再在原训练集的 $Y=0$ 样本上预测。预测时使用原本的已过时长 $e_i$。详细过程见算法 1。

**算法 1.** FSIW 估计伪代码。

**输入**　训练数据 $\mathcal D=\{(x_i,y_i,e_i,d_i,t_i^{s})\}$、反事实截止时长 $\tau$、用于估计权重的模型 $M$，以及收集数据 $\mathcal D$ 的时点 $T$。其中，$x_i$ 是特征向量，$y_i$ 是观测标签，$e_i$ 是从点击到 $T$ 的已过时长，$d_i$ 是从点击到转化的延迟，$t_i^{s}$ 是点击时点。

**输出**　每条样本的 FSIW。

1. 初始化 $\mathcal D_{\mathrm{IW}}^1=\varnothing$，$\mathcal D_{\mathrm{IW}}^0=\varnothing$。
2. 遍历训练数据中的每条样本 $i$。
    1. 若 $t_i^{s}<T-\tau$ 且 $y_i=1$，则当 $t_i^{s}+d_i<T-\tau$ 时令 $s_i=1$，否则令 $s_i=0$。将 $(x_i,e_i-\tau,s_i)$ 加入 $\mathcal D_{\mathrm{IW}}^1$。
    2. 若 $t_i^{s}<T-\tau$，且满足 $y_i=0$ 或已知转化时点 $t_i^{s}+d_i\ge T-\tau$，则当 $y_i=0$ 时令 $s_i=1$，否则令 $s_i=0$。将 $(x_i,e_i-\tau,s_i)$ 加入 $\mathcal D_{\mathrm{IW}}^0$。
3. 在 $\mathcal D_{\mathrm{IW}}^1$ 上训练 $M$，用训练好的模型预测 $\mathcal D$ 中 $y_i=1$ 的样本的 $s_i$。
4. 在 $\mathcal D_{\mathrm{IW}}^0$ 上训练 $M$，用训练好的模型预测 $\mathcal D$ 中 $y_i=0$ 的样本的 $s_i$。
5. 对 $y_i=1$ 的样本，返回预测概率的倒数作为权重。对 $y_i=0$ 的样本，直接返回预测概率作为权重。

## 6 实验

我们开展了两组实验。首先，在 Criteo 数据集<sup>[3](#footnote-3)</sup>上将所提方法与当时表现最好的方法比较，以验证所提方法的效率。随后，我们把重要性加权引入 FFM，在包含三个广告活动的内部离线数据集上评估 FFMIW。根据离线评估结果，我们选择其中一个广告活动进行线上 A/B 测试，以检验所提方法的有效性。

### 6.1 公开数据集（Criteo）

#### 6.1.1 数据与指标

我们使用 [2] 中的 Criteo 数据集评估所提方法。为公平比较，实验流程与 [2] 保持一致，包括特征交叉、特征哈希等特征工程。数据包含点击时点，以及发生转化时的转化时点。估计 FSIW 时，我们还把点击后的已过时长作为特征。

我们把原始数据划分成七组时间切分。每组训练集从一个指定时点开始，持续三周。测试集紧接训练集，覆盖随后一天<sup>[4](#footnote-4)</sup>。后一组训练集的起点比前一组晚一天，以此类推。

评估指标包括对数损失（LL）、精确率–召回率曲线下面积（PR-AUC）和归一化对数损失（NLL）。NLL 以朴素预测器的对数损失为归一化基准。这个预测器始终输出训练集的平均 CVR。PR-AUC 比 AUC 对类别不平衡更敏感，而转化日志通常类别不平衡，因此 PR-AUC 更常用 [12]。在展示广告中，预测概率直接用于计算广告展示的价值，也就是广告竞价的出价。因此，LL 和 NLL 比 PR-AUC 更重要。此外，LL 强烈依赖训练集的标签均值，也就是这里的 CVR。相比之下，NLL 对背景 CVR 的敏感度较低，更适合评估 CVR 预测器 [6]。

> **译注**　原文未给出 NLL 的具体归一化公式。按表 1 和表 2 的比较口径，NLL 越高越好。

#### 6.1.2 FSIW 估计与超参数

如第 5.2 节所述，本实验使用 LightGBM [11] 分别估计 FSIW 所需的两项概率，两者采用不同的超参数。估计 $P(S=1\mid C=1,X=x)$ 时，学习率为 0.01，叶节点数为 64，最大深度为 6。估计 $1-P(S=0,C=1\mid X=x)/P(Y=0\mid X=x)$ 时，学习率为 0.01，叶节点数为 63，最大深度为 6。两者都用早停确定树的数量。反事实截止时长设为 7 天。训练 CVR 预测器时，用估得的 FSIW 作为样本权重。

对于直接用原训练数据训练、不考虑延迟的朴素逻辑回归（LR），我们使用 [2] 随 Criteo 数据集提供的代码。当 L2 正则化参数设为 100 时，能够复现 [2] 报告的 LL。为公平比较，本实验中用于预测 CVR 的所有 LR 模型均采用这一设置。

**表 1.** 各方法的平均指标。LR 为不考虑延迟的逻辑回归，DFM 为 [2] 提出的延迟反馈模型，LR-FSIW 为采用 FSIW 的逻辑回归。带 \* 的结果表示与 DFM 相比差异有统计显著性。

| 指标 | LR | DFM | LR-FSIW |
| --- | ---: | ---: | ---: |
| LL | 0.4076 | 0.3989 | 0.3928\* |
| PR-AUC | 0.6345 | 0.6481 | 0.6482 |
| NLL | 25.21 | 27.33 | 28.02\* |

#### 6.1.3 结果

我们在实验中比较 DFM [2]、LR 和所提方法。所提方法采用加入 FSIW 的逻辑回归（LR-FSIW）。结果见表 1。在本文后续的统计比较中，我们使用自助抽样法（bootstrap）[4] 计算 95% 置信区间。与 DFM 相比，LR-FSIW 的 LL 降低了 1.5%，NLL 提高了 2.5%，两项改善均有统计显著性。PR-AUC 的差异未达到统计显著。

为验证所提方法的可行性，我们测量了两个模型在七组数据上的总训练时间。DFM 约需 140 小时，所提方法约需 2.1 小时<sup>[5](#footnote-5)</sup>。

#### 6.1.4 反事实截止时长

Criteo 数据的观察期为 30 天。观察期是跟踪样本以最终确定其标签的时长。据此，可以把反事实截止时长设为 30 天。不过，这样会让用于估计 FSIW 的数据过于陈旧。因此需要缩短反事实截止时长，但没有直接确定这个时长的方法。我们将其设为 1 至 7 天，分别评估模型表现。图 5 的结果验证了所提方法在这些设置下的稳定性。

![不同反事实截止时长下的对数损失柱状图，横轴为 1 至 7 天](A%20Feedback%20Shift%20Correction%20in%20Predicting%20Conversion%20Rates%20under%20Delayed%20Feedback_files/figure-5.png)

**图 5.** 不同反事实截止时长下的对数损失（LL）。

### 6.2 Dynalyst 数据集

#### 6.2.1 数据与指标

实验采用 Dynalyst 提供的内部数据。数据集包含三个广告活动，都是开展所提方法线上测试的候选活动。

在生产环境中，不同活动的观察期由各自的广告主设定。活动 L 的观察期为一周，活动 M 为 3 天，活动 S 为 1 天。数据包含 8 个类别特征，以及 5 个离散化后的数值特征。即便使用特征哈希，维度仍为 $10^5$。我们沿用上一实验的切分方法，把数据划分为 16 组。此外，在训练与测试数据之间加入 1 天的验证集。每组包含 13 天训练数据、1 天验证数据和 1 天测试数据。

#### 6.2.2 FSIW 估计与超参数

在生产环境中，每个广告活动单独建模。因此，我们分别为三个活动训练并评估模型。

估计 FSIW 所用的超参数与上一实验相同。本实验将各活动的观察期用作其反事实截止时长。例如，活动 L 的观察期为 7 天，因此反事实截止时长也设为 7 天。7 天前采集的样本已经获得正确标签，因此这一设置是合理的。

我们采用 FFM [10] 作为 CVR 预测器。FFM 和 FFMIW 使用相同的超参数，即 4 个潜在因子和 0.00002 的正则化参数。我们还在验证集上应用早停来确定迭代次数。对于 FFMIW，计算验证损失时也使用 FSIW 对样本加权。最后，合并训练集和验证集，在合并后的数据上重新训练模型。

#### 6.2.3 结果

我们在 16 组数据上比较 FFM 和 FFMIW。表 2 报告了三个广告活动的平均指标。各活动中 FFMIW 的指标都优于 FFM，但只有活动 L 的 NLL 差异具有统计显著性。如第 6.1.1 节所述，NLL 是生产环境中最重要的指标。因此，我们仅在活动 L 上得出 FFMIW 优于 FFM 的结论。

活动 S 和 M 的观察期相对较短，因而转化延迟的影响较小。

**表 2.** FFM 和 FFMIW 在三个广告活动上的平均指标。带 \* 的结果表示差异有统计显著性。

| 广告活动 | 模型 | LL | PR-AUC | NLL |
| --- | --- | ---: | ---: | ---: |
| L | FFM | 0.3523 | 0.1612 | 1.7197 |
| L | FFMIW | **0.3500** | **0.1660** | **2.304\*** |
| M | FFM | 0.2409 | 0.0808 | 0.2160 |
| M | FFMIW | **0.2401** | **0.0828** | **0.3771** |
| S | FFM | 0.4026 | 0.2055 | 2.9953 |
| S | FFMIW | **0.3967** | **0.2058** | **3.361** |

### 6.3 在线实验

根据离线实验的结果，所提方法在活动 L 中优于现有方法。因此，我们在活动 L 上对 FFM 和 FFMIW 进行了为期 14 天的 A/B 测试。

我们每天训练一次 FFM 和 FFMIW，每次使用 14 天的训练数据。迭代次数和超参数的确定方式与第 6.2 节相同。A/B 测试期间，每当收到竞价请求，就以相同的概率随机选择两个模型之一来预测 CVR。此次测试共覆盖约 100 万次广告展示。

结果见表 3。与 FFM 相比，FFMIW 的转化量（CV）和总花费均显著上升。FFM 忽略延迟反馈，预测值容易偏低。FFMIW 考虑了延迟，因此出价相对更高，相应地花费更多，也获得了更多转化。FFMIW 的单次转化成本（CPA）下降 2%，差异未达到统计显著。

这些结果表明，FFMIW 能以相近的单次转化成本花出更多预算。对于 CPA 模式，只要单次转化成本持平或下降，更高的总花费是有利的，因为广告主能够扩大活动规模并增加产品总销量。因此，在本次生产环境的测试中，FFMIW 的表现优于 FFM。

**表 3.** 线上实验中 FFMIW 相对 FFM 的变化。带 \* 的结果表示差异有统计显著性。

| 转化量（CV） | 总花费 | 单次转化成本（CPA） |
| ---: | ---: | ---: |
| +31%\* | +28%\* | −2% |

## 7 结论

本文用重要性加权技术构造了一致的经验损失，以解决 CVR 预测中的延迟反馈问题。实验表明，所提方法在 Criteo 数据集上的表现优于已有方法。我们还将重要性加权引入 FFM，并在内部数据集上比较了引入权重前后的模型表现。最后，我们通过线上 A/B 测试验证了所提方法在生产系统中的有效性。

## 脚注

1. <a id="footnote-1"></a>[Criteo 转化日志数据集](https://labs.criteo.com/2013/12/conversion-logs-dataset/)。
2. <a id="footnote-2"></a>[Dynalyst](http://www.dynalyst.io/)。
3. <a id="footnote-3"></a>[Criteo 转化日志数据集](https://labs.criteo.com/2013/12/conversion-logs-dataset/)。
4. <a id="footnote-4"></a>测试集中的点击样本跟踪 30 天，以便获得准确标签。
5. <a id="footnote-5"></a>DFM 使用 Cython 实现。本实验使用 Google Cloud Platform Compute Engine 的 N1 系列实例，配备 8 个 CPU 核。[DFM 实现](https://github.com/CyberAgent/delayedFeedback)。

## 参考文献

[1] Deepak Agarwal, Rahul Agrawal, Rajiv Khanna, and Nagaraj Kota. 2010. Estimating rates of rare events with multiple hierarchies through scalable log-linear models. In KDD.

[2] Olivier Chapelle. 2014. Modeling delayed feedback in display advertising. In Proceedings of the 20th ACM SIGKDD international conference on Knowledge discovery and data mining. ACM, 1097–1105.

[3] Kuang chih Lee, Burkay Orten, Ali Dasdan, and Wentong Li. 2012. Estimating conversion rate in display advertising from past erformance data. In KDD.

[4] Bradley Efron and Trevor Hastie. 2016. Computer Age Statistical Inference: Algorithms, Evidence, and Data Science (1st ed.). Cambridge University Press, New York, NY, USA.

[5] Arthur Gretton, Alex Smola, Jiayuan Huang, Marcel Schmittfull, Karsten M. Borgwardt, and Bernhard Schölkopf. 2008. 1 Covariate Shift by Kernel Mean Matching.

[6] Xinran He, Junfeng Pan, Ou Jin, Tianbing Xu, Bin Liu, Tao Xu, Yanxin Shi, Antoine Atallah, Ralf Herbrich, Stuart Bowers, and Joaquin Quiñonero Candela. 2014. Practical Lessons from Predicting Clicks on Ads at Facebook. In ADKDD@KDD.

[7] Jiayuan Huang, Alexander J. Smola, Arthur Gretton, Karsten M. Borgwardt, and Bernhard Schölkopf. 2006. Correcting Sample Selection Bias by Unlabeled Data. In NIPS.

[8] Pooria Joulani, András György, and Cs. Szepesvari. 2013. Online Learning under Delayed Feedback. In ICML.

[9] Yuchin Juan, Damien Lefortier, and Olivier Chapelle. 2017. Field-aware Factorization Machines in a Real-world Online Advertising System. ArXiv abs/1701.04099 (2017).

[10] Yu-Chin Juan, Yong Zhuang, Wei-Sheng Chin, and Chih-Jen Lin. 2016. Field-aware Factorization Machines for CTR Prediction. In RecSys.

[11] Guolin Ke, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye, and Tie-Yan Liu. 2017. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. In NIPS.

[12] Sofia Ira Ktena, Alykhan Tejani, Matthias Bethge, Pranay K. Myana, Deepak Dilipkumar, Ferenc Huszár, Steven Yoo, and Wenzhe Shi. 2019. Addressing Delayed Feedback for Continuous Training with Neural Networks in CTR prediction. ArXiv abs/1907.06558 (2019).

[13] Zachary Chase Lipton, Yu-Xiang Wang, and Alexander J. Smola. 2018. Detecting and Correcting for Label Shift with Black Box Predictors. In ICML.

[14] Aditya Krishna Menon, Krishna Prasad Chitrapura, Sachin Garg, Deepak Agarwal, and Nagaraj Kota. 2011. Response prediction using collaborative filtering with hierarchies and side-information. In KDD.

[15] Ciara Pike-Burke, Shipra Agrawal, Cs. Szepesvari, and Steffen Grünewälder. 2017. Bandits with Delayed, Aggregated Anonymous Feedback. In ICML.

[16] Rómer Rosales, Haibin Cheng, and Eren Manavoglu. 2012. Post-click conversion modeling and analysis for non-guaranteed delivery display advertising. In WSDM.

[17] Abdollah Safari, Rachel MacKay Altman, and Thomas M. Loughin. 2017. Display advertising: Estimating conversion probability efficiently.

[18] Hidetoshi Shimodaira. 2000. Improving predictive inference under covariate shift by weighting the loglikelihood function.

[19] Amos J. Storkey. 2013. When Training and Test Sets are Different: Characterising Learning Transfer.

[20] Masashi Sugiyama, Matthias Krauledat, and Klaus-Robert Muller. 2007. Covariate Shift Adaptation by Importance Weighted Cross Validation. In Journal of Machine Learning Research 8. 985–1005.

[21] Masashi Sugiyama, Shinichi Nakajima, Hisashi Kashima, Paul von Bünau, and Motoaki Kawanabe. 2007. Direct Importance Estimation with Model Selection and Its Application to Covariate Shift Adaptation. In NIPS.

[22] Marcelo Tallis and Pranjul Yadav. 2018. Reacting to Variations in Product Demand: An Application for Conversion Rate (CR) Prediction in Sponsored Search. 2018 IEEE International Conference on Big Data (Big Data) (2018), 1856–1864.

[23] Claire Vernade, Olivier Cappé, and Vianney Perchet. 2017. Stochastic Bandit Models for Delayed Conversions. CoRR abs/1706.09186 (2017).

[24] Claire Vernade, Alexandra Carpentier, Giovanni Zappella, Beyza Ermis, and Michael Brueckner. 2018. Contextual Bandits under Delayed Feedback. ArXiv abs/1807.02089 (2018).

[25] Yuya Yoshikawa and Yusaku Imai. 2018. A Nonparametric Delayed Feedback Model for Conversion Rate Prediction. In arXiv. arXiv.

[26] Bianca Zadrozny. 2004. Learning and evaluating classifiers under sample selection bias. In ICML.

[27] Kun Zhang, Bernhard Schölkopf, Krikamol Muandet, and Zhikun Wang. 2013. Domain Adaptation under Target and Conditional Shift. In ICML.
