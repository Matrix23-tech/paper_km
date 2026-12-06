# 真实负样本很重要：用真实负样本持续训练延迟反馈模型

*Real Negatives Matter: Continuous Training with Real Negatives for Delayed Feedback Modeling*

**作者**：Siyu Gu、Xiang-Rong Sheng、Ying Fan、Guorui Zhou、Xiaoqiang Zhu  
**单位**：阿里巴巴集团，中国北京  
**通信邮箱**：{wushang.gsy, xiangrong.sxr, fanying.fy, guorui.xgr, xiaoqiang.zxq}@alibaba-inc.com  
**作者说明**：Siyu Gu 与 Xiang-Rong Sheng 对本研究贡献相同。  
**版本**：arXiv:2104.14121v2，2021 年 8 月 12 日。

## 摘要

转化率（CVR）预测的难点之一，是转化可能在点击很久之后才发生。这种延迟反馈带来一个难题。新鲜数据有利于持续训练，但样本进入训练流水线时，标签信息可能尚不完整。为了在模型的时效性和标签的确定性之间取得平衡，以往方法设置较短的等待窗口，甚至完全不等待转化信号。如果转化发生在等待窗口之外，就把这条样本复制一份，赋予正标签后再送入训练。然而，这些方法存在两个问题。第一，它们假设观测到的特征分布与真实分布一致，但补入复制样本会破坏这个假设。第二，确定的转化信息只来自正样本，而商业系统的转化稀少，正样本也很少。这些问题会给延迟反馈建模带来偏差。

本文提出利用真实负样本进行延迟反馈建模的方法 Defer（DElayed FEedback modeling with Real negatives）。该方法将真实负样本送入训练流水线，使观测特征分布和真实分布一致，从而减少偏差。补入真实负样本也带来了更多确定的转化标签信息。为校正分布偏移，Defer 用重要性采样为损失函数加权。工业数据集上的实验验证了 Defer 的优势。Defer 已部署在阿里巴巴的展示广告系统中，在多个场景里使 CVR 提升超过 6.0%。论文的代码和数据已开源。<sup><a id="note-1-back" href="#note-1">1</a></sup>

**CCS 分类**：信息系统 → 信息检索。  
**关键词**：延迟反馈、持续学习、展示广告。

**ACM 引用格式**

Siyu Gu\*, Xiang-Rong Sheng\*, Ying Fan, Guorui Zhou, Xiaoqiang Zhu. 2021. Real Negatives Matter: Continuous Training with Real Negatives for Delayed Feedback Modeling. In Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD ’21), August 14–18, 2021, Virtual Event, Singapore. ACM, New York, NY, USA, 9 pages. <https://doi.org/10.1145/3447548.3467086>

## 1 引言

展示广告利用互联网获取网站流量并传递营销信息 [3, 6, 8, 27, 28]。按转化付费（CPA）是展示广告中常见的按效果付费模式。广告主为购买、加入购物车等预先定义的转化行为出价，系统再根据预测 CVR 把出价换算成有效千次展示费用（eCPM）。因此，准确估计 CVR 对广告系统的竞争力很重要。

在展示广告中，特殊活动以及活跃广告主、广告活动和用户的变化，会使数据分布持续变化。为跟上分布变化，模型通常会持续更新以保持时效性 [12, 16]。大多数工业系统都对点击率（CTR）和 CVR 预测模型进行持续训练。训练流水线会先等一个时间窗口，再给样本赋标签。若点击或转化发生在窗口内，就标为正样本，否则标为负样本。之后将样本送入训练。

与 CTR 预测不同，CVR 预测面临严重的延迟反馈问题，转化可能在几小时乃至几天后才发生。对于训练开始前不久才点击的样本，如果等待转化的时间太短，就可能误标为负样本。也就是说，短等待窗口有利于实时训练，却会引入**假负样本** [12]，即被错误赋予负标签的样本。长窗口则能提高标签的准确性，但会牺牲数据的时效性。

以往方法 [12, 24] 通过重新设计数据流水线和损失函数来解决持续训练中的延迟反馈问题。为了让模型在新鲜的数据流上训练，它们设置短窗口来等待一部分很快发生的转化，有些方法甚至完全不等。如果转化没有在等待窗口内发生，就先把该样本标成负样本并送入训练。等转化实际发生后，再把同一条数据复制一份，赋予正标签并送入训练。复制样本带来了更确定的转化信息。由于观测分布和真实分布有差异，这些方法用重要性采样为损失函数加权。

![图 1　以往方法与 Defer 的数据流水线](Real%20Negatives%20Matter-%20Continuous%20Training%20with%20Real%20Negatives%20for%20Delayed%20Feedback%20Modeling_files/figure-1.png)

**图 1.** （a）以往在线延迟反馈方法的数据流水线。它们复制假负样本，并为复制样本赋予正标签。（b）本文方法的数据流水线。该方法同时复制正样本与真实负样本。复制后，特征分布与真实分布保持一致。

以往方法仍有两个问题。第一，补入复制的正样本改变了特征分布，但这些方法假设观测特征分布保持不变，由此增加了偏差。第二，确定的转化信息只来自稀少的正标签，模型难以学好。

本文提出用于在线 CVR 预测的 Defer，通过补入复制的真实负样本来解决上述问题，如图 1 所示。具体而言，对于最终没有转化的负样本，也将其复制一份，以负标签送入训练。按本文的建模，补入这些复制样本使观测特征分布 $q(\mathbf{x})$ 和真实分布 $p(\mathbf{x})$ 一致，从而减小偏差。补入真实负样本也提高了标签的确定性，有助于延迟反馈建模。在补入真实负样本后，Defer 进一步用重要性采样校正分布偏移。真实负样本的延迟时间相当于正样本的最大延迟时间，它们能为训练带来更多确定的标签信息，预计对模型时效性的影响不大。工业数据集上的实验验证了 Defer 的有效性。我们还表明，补入真实负样本也能改善以往的在线延迟反馈方法。

除了在线 CVR 预测方法，我们还分享了在不同转化归因机制和业务需求下的部署实践。归因机制用来确定应将一次转化归功于哪次点击 [12, 23]。这一机制包含一个**归因窗口**。只有在该窗口内发生的转化，才会归因到对应点击。我们将部署条件划分为三类，并给出相应的解决方案。

1. 对于归因窗口较短的场景，例如 1 天，用 Defer 进行持续训练。
2. 对于归因窗口较长的场景，例如 7 天，补入复制样本会增加维护数据缓存的基础设施成本。我们设置一个短于归因窗口的窗口来近似获得这些复制样本。实验证明，这种近似在长归因窗口场景中能够取得接近的效果。
3. 持续训练虽然更有利于 CVR 预测，但有些工业场景考虑到业务要求和实时更新的资源消耗，会每天或每周用跨度更长的数据训练模型，本文称这种方式为**离线训练**。离线训练的数据时效性较低，但有更多准确标签，持续训练方法不适用于这一情形。对于无法部署持续训练的商业平台，我们也提出了处理延迟反馈的离线训练方案，并在展示广告系统的一些场景中验证了它的有效性。

本文的主要贡献如下。

- 强调真实负样本在 CVR 持续训练中的重要性。将真实负样本复制后送入训练，可以消除仅复制正样本引入的特征分布偏差。此前的方法忽略了这一偏差。真实负样本还提供了更多确定的转化信息，有助于延迟反馈建模。本文进一步提出了用于 CVR 建模的重要性采样方法。
- 在工业数据集上进行了实验，并把算法部署到阿里巴巴的展示广告系统。实验结果验证了 Defer 的有效性，也表明补入真实负样本可以改进既有的延迟反馈方法。线上实验中，所提方法在多个场景中使 CVR 提升超过 6.0%。实验代码和数据已经公开。
- 针对不同归因机制和业务要求，分享持续训练和离线训练的部署实践。这些经验也可应用于其他场景，供研究人员和工业从业者参考。

## 2 相关工作

以往一些 CVR 预测研究 [13, 14, 17, 19] 并未重点处理延迟反馈问题。这些方法不做持续训练，并忽略被错误标记的负样本。例如，用 30 天的数据训练模型，归因窗口为 7 天，也就是一次转化最多可在点击 7 天后归因到该点击，那么最近 7 天中一些样本的负标签可能并不正确，因为转化可能在未来发生。点击刚发生不久时，把它标为负样本尤其容易出错。

### 2.1 延迟反馈模型

在展示广告中，活跃广告主、广告活动和用户的变化会使数据分布不断改变。例如，系统中新加了一批广告活动时，以历史数据训练的模型在新活动上可能表现不佳。为了及时跟上数据变化，机器学习模型应持续更新。训练时可以设置一个等待窗口，将在该窗口内发生的转化与点击关联起来，让训练算法及时使用新鲜样本。不过，窗口越短，持续训练就越可能引入被错误赋予负标签的样本，即假负样本。

延迟反馈模型 [2, 26] 用于校正假负样本引起的偏差。DFM [2] 率先强调了延迟反馈建模的重要性。在 DFM 中，由于转化可能尚未发生，暂时观测为负的样本被视为未标注样本。DFM 除了预测 CVR，还引入第二个模型，刻画点击到转化的延迟，并假设延迟服从指数分布。两个模型联合训练。延迟反馈建模与研究生存时间分布的生存分析 [5] 密切相关。实际数据未必满足指数分布假设。为此，Yoshikawa 和 Imai [26] 提出了用于 CVR 预测的非参数延迟反馈模型，在不预设参数分布的情况下刻画延迟分布。

Ktena 等人 [12] 也采用持续训练。所有样本一开始都以负标签送入训练。如果之后发生正向互动，同一样本就会被复制，赋予正标签后第二次送入训练。因此，带偏的观测数据分布由两部分组成，即真实分布中统一标负的全部样本，以及原本的正样本。为从这种带偏分布中学习，Ktena 等人 [12] 提出了 FNW 和 FNC 两种处理方法，通过重要性采样 [1, 21] 来处理分布偏移。Yasui 等人 [25] 提出了反馈偏移重要性加权算法。它先在一定时间内等待实际转化，无需起初把全部样本都标负，但后续也不补入复制的正样本，即使未来真的发生转化。为了在训练延迟与假负样本比例之间取得平衡，ESDFM [24] 对观测转化分布与真实转化分布的关系进行建模。

![图 2　真实负样本、假负样本和正样本的时间线](Real%20Negatives%20Matter-%20Continuous%20Training%20with%20Real%20Negatives%20for%20Delayed%20Feedback%20Modeling_files/figure-2.png)

**图 2.** 真实负样本、假负样本和正样本示意图。等待窗口是点击到样本进入训练流水线之间的时间。真实负样本在归因窗口内没有发生转化。假负样本在等待窗口结束后、归因窗口结束前发生转化。正样本在等待窗口内发生转化。图中蓝点表示点击，橙点表示转化，蓝灰色和黑色方块分别表示等待窗口和归因窗口的结束时刻。

### 2.2 延迟反馈老虎机问题

一些多臂老虎机算法 [10, 18, 22] 也研究延迟反馈。此类算法通过序列决策来最小化累积遗憾。Joulani 等人 [10] 分析了延迟对在线学习算法遗憾的影响，发现延迟在对抗性问题中以乘法形式增加遗憾，在随机问题中则以加法形式增加遗憾。Pike-Burke 等人 [18] 研究了反馈延迟、聚合且匿名的老虎机问题。Vernade 等人 [22] 研究了随机延迟反馈老虎机问题，并在延迟分布已知的假设下进行了完整分析。

## 3 预备知识

本节先简要介绍在线 CVR 建模的背景，再说明已有方法如何处理 CVR 预测中的延迟反馈问题。

### 3.1 背景

在 CVR 预测中，模型输入为 $(\mathbf{x},y)\sim(X,Y)$，其中 $\mathbf{x}$ 是特征，$y\in\{0,1\}$ 是转化标签。CVR 预测的目标是学习参数为 $\theta$ 的函数 $f$，使其在该分布上的泛化误差最小。

$$
\mathbb{E}_{(\mathbf{x},y)\sim(X,Y)}\bigl[\ell(\mathbf{x},y;f_\theta(\mathbf{x}))\bigr].
\tag{1}
$$

其中，$\ell$ 是损失函数。

由于转化可能延迟，传统监督学习方法会把一部分样本误标为负样本。将转化与点击之间的时长记为 $z$。如果样本最终不转化，记作 $z=+\infty$。设 $w_1$ 和 $w_2$ 分别为等待窗口和归因窗口的长度，且 $w_2>w_1$。如图 2 所示，延迟反馈建模中有三类样本。

- **真实负样本**（$z>w_2$）。在归因窗口内没有发生转化的样本。
- **假负样本**（$w_1<z<w_2$）。训练时还没发生转化，因等待窗口太短而被误标为负的样本。
- **正样本**（$z<w_1$）。在等待窗口内发生转化的样本。

假负样本最终也是正样本，只是转化没有发生在等待窗口内。一种简单的做法是等待足够久，以确保大多数标签准确。不过，展示广告系统的数据分布在动态变化，例如系统会不断加入新的广告活动。CVR 模型需要持续更新才能跟上数据的变化，因此必须兼顾模型时效性和标签确定性。

以往方法设置一个较短的窗口，等待很快就会发生的转化。一旦发生转化，就把先前的假负样本复制一份，标为正样本并送入训练，以纠正标签噪声 [12]。于是，如图 1（a）所示，观测分布包含真实负样本、正样本、假负样本，以及由假负样本复制而来的正标签样本。直接使用假负样本训练会误导优化方向，因此以往研究提出了多种校正分布偏移的方法。

### 3.2 假负样本加权（FNW）

由于观测分布与真实分布不同，可以通过重要性采样来校正分布偏移。Ktena 等人 [12] 提出了假负样本加权（Fake Negative Weighted，FNW）方法。CVR 预测的损失函数可写成

$$
\begin{aligned}
L
&=\mathbb{E}_{(\mathbf{x},y)\sim p}\ell(\mathbf{x},y;f_\theta(\mathbf{x}))\\
&=\iint p(\mathbf{x})q(y\mid\mathbf{x})\frac{p(y\mid\mathbf{x})}{q(y\mid\mathbf{x})}\ell(\mathbf{x},y;f_\theta(\mathbf{x}))\,d\mathbf{x}\,dy\\
&\approx\iint q(\mathbf{x})q(y\mid\mathbf{x})\frac{p(y\mid\mathbf{x})}{q(y\mid\mathbf{x})}\ell(\mathbf{x},y;f_\theta(\mathbf{x}))\,d\mathbf{x}\,dy\\
&=\mathbb{E}_{(\mathbf{x},y)\sim q}\frac{p(y\mid\mathbf{x})}{q(y\mid\mathbf{x})}\ell(\mathbf{x},y;f_\theta(\mathbf{x})).
\end{aligned}
\tag{2}
$$

其中 $q$ 是带偏的观测分布。由于补入了复制的正样本，观测特征分布 $q(\mathbf{x})$ 与真实特征分布 $p(\mathbf{x})$ 并不相同。FNW 假设 $p(\mathbf{x})\approx q(\mathbf{x})$，这可能给延迟反馈建模带来额外偏差。

FNW 不设等待窗口，样本立即以负标签送入训练。一旦用户产生转化，同一条样本就会以正标签再次送入。于是有 $q(\mathbf{x}\mid y=0)=p(\mathbf{x})$、$q(\mathbf{x}\mid y=1)=p(\mathbf{x}\mid y=1)$，以及 $q(y=0)=1/(1+p(y=1))$。带偏分布中观测到转化的概率为

$$
\begin{aligned}
q(y=1\mid\mathbf{x})
&=\frac{q(y=1)q(\mathbf{x}\mid y=1)}
{q(y=1)q(\mathbf{x}\mid y=1)+q(y=0)q(\mathbf{x}\mid y=0)}\\
&=\frac{\dfrac{p(y=1)}{1+p(y=1)}p(\mathbf{x}\mid y=1)}
{\dfrac{p(y=1)}{1+p(y=1)}p(\mathbf{x}\mid y=1)+\dfrac{1}{1+p(y=1)}p(\mathbf{x})}\\
&=\frac{p(y=1)p(\mathbf{x}\mid y=1)}{p(y=1)p(\mathbf{x}\mid y=1)+p(\mathbf{x})}\\
&=\frac{p(y=1\mid\mathbf{x})}{1+p(y=1\mid\mathbf{x})}.
\end{aligned}
\tag{3}
$$

同理，带偏分布中观测到负样本的概率为

$$
q(y=0\mid\mathbf{x})=\frac{1}{1+p(y=1\mid\mathbf{x})}.
\tag{4}
$$

将式（3）和式（4）代入式（2），可将损失写为

$$
\begin{aligned}
L=-\sum_{\mathbf{x},y}\bigl[&y(1+p(y=1\mid\mathbf{x}))\log f_\theta(\mathbf{x})\\
&+(1-y)p(y=0\mid\mathbf{x})(1+p(y=1\mid\mathbf{x}))\log(1-f_\theta(\mathbf{x}))\bigr].
\end{aligned}
\tag{5}
$$

由于无法直接获得 $p(y=1\mid\mathbf{x})$，FNW 用模型的估计值 $f_\theta$ 代替它，并在训练时阻断梯度经该估计值传播。

### 3.3 假负样本校准（FNC）

假负样本校准（Fake Negative Calibration，FNC）学习一个函数来直接估计带偏分布 $q$，之后按下式校准得到 $p(y=1\mid\mathbf{x})$。

$$
p(y=1\mid\mathbf{x})=\frac{q(y=1\mid\mathbf{x})}{1-q(y=1\mid\mathbf{x})}.
\tag{6}
$$

## 4 利用真实负样本进行延迟反馈建模

本节详细介绍 Defer。我们先说明 Defer 的数据流水线如何复制真实负样本，以校正分布偏移，再说明这一流水线下的重要性采样方法。其他方法也可以用真实负样本训练，本文推导了对应的损失函数或校准公式。最后，我们分享在不同归因机制和生产资源预算下的部署经验。

### 4.1 数据流

如前所述，以往持续训练方法为了保留数据的时效性，会先将包含假负样本的数据送入训练，代价是引入标签噪声。为了得到更多确定的转化信息，这些方法会补入复制样本，并用重要性采样校正分布偏移。不过，复制样本改变了特征分布，采用 $q(\mathbf{x})\approx p(\mathbf{x})$ 的近似可能带来额外偏差。此外，确定的标签信息都来自正样本，而 CVR 预测中的正样本稀少，模型因而难以学好。为了在保留时效性的同时减少偏差，我们将复制的正样本和复制的真实负样本都送入训练流水线。

在重新设计的流水线中，每个样本都先经过一个长度为 $w_1$ 的等待窗口。可以为所有样本使用相同的窗口，也可以逐样本设置。不同商品的延迟分布可能不同。例如，昂贵商品的预期转化时间比便宜商品长，因此需要等待更久。一种逐样本设定窗口的方法是预设多个候选窗口长度，训练多分类模型 $p_{\mathrm{length}}(w_1\mid\mathbf{x})$，然后选择模型预测概率最高的长度。

$$
w_1=\arg\max_w p_{\mathrm{waiting}}(w\mid\mathbf{x}).
\tag{7}
$$

在等待窗口内发生转化的样本标为正样本，未发生转化的样本则可能是真实负样本，也可能是假负样本。如果一个假负样本后来在归因窗口内发生转化，就给它补上一条正标签记录。对于最终没有转化的真实负样本，也复制一份，以负标签送入训练。补入的记录带来了更多确定的转化信息。因此，如图 1（b）所示，本文方法的训练流有四类记录，即真实负样本、正样本、假负样本，以及带真实标签的复制样本。最后一类可以带正标签，也可以带负标签。

### 4.2 损失函数

由于观测分布仍与真实分布不同，本文用重要性采样校正分布偏移。补入复制样本后，按本文推导有 $q(\mathbf{x})=p(\mathbf{x})$，联合概率 $q(\mathbf{x},y=0)$ 可计算为

$$
q(\mathbf{x},y=0)=p(\mathbf{x},y=0)+\tfrac12p(\mathbf{x},y=1,z>w_1).
\tag{8}
$$

条件概率 $q(y=0\mid\mathbf{x})$ 可写为

$$
\begin{aligned}
q(y=0\mid\mathbf{x})
&=\frac{q(\mathbf{x},y=0)}{q(\mathbf{x})}\\
&=\frac{p(\mathbf{x},y=0)+\tfrac12p(\mathbf{x},y=1,z>w_1)}{p(\mathbf{x})}\\
&=p(y=0\mid\mathbf{x})+\tfrac12p_{dp}(\mathbf{x}).
\end{aligned}
\tag{9}
$$

其中 $p_{dp}(\mathbf{x})=p(\mathbf{x},y=1,z>w_1\mid\mathbf{x})$ 表示给定特征 $\mathbf{x}$ 时样本为假负样本的概率。同理，$q(y=1\mid\mathbf{x})$ 可以写成

$$
q(y=1\mid\mathbf{x})=p(y=1\mid\mathbf{x})-\tfrac12p_{dp}(\mathbf{x}).
\tag{10}
$$

由式（2）可计算特征 $\mathbf{x}$ 对应的重要性采样权重。

$$
\begin{aligned}
\frac{p(y=0\mid\mathbf{x})}{q(y=0\mid\mathbf{x})}
&=\frac{p(y=0\mid\mathbf{x})}{p(y=0\mid\mathbf{x})+\tfrac12p_{dp}(\mathbf{x})},\\
\frac{p(y=1\mid\mathbf{x})}{q(y=1\mid\mathbf{x})}
&=\frac{p(y=1\mid\mathbf{x})}{p(y=1\mid\mathbf{x})-\tfrac12p_{dp}(\mathbf{x})}.
\end{aligned}
\tag{11}
$$

因此，重要性加权后的 CVR 损失函数为

$$
\begin{aligned}
L=-\sum_{\mathbf{x},y}\biggl[&
y\,\frac{p(y=1\mid\mathbf{x})}{p(y=1\mid\mathbf{x})-\tfrac12p_{dp}(\mathbf{x})}\log f_\theta(\mathbf{x})\\
&+(1-y)\,\frac{p(y=0\mid\mathbf{x})}{p(y=0\mid\mathbf{x})+\tfrac12p_{dp}(\mathbf{x})}\log(1-f_\theta(\mathbf{x}))\biggr].
\end{aligned}
\tag{12}
$$

因为无法直接获得 $p(y=1\mid\mathbf{x})$ 和 $p(y=0\mid\mathbf{x})$，分别用模型估计 $f_\theta(\mathbf{x})$ 和 $1-f_\theta(\mathbf{x})$ 替代。对于 $p_{dp}(\mathbf{x})$，训练一个分类器 $f_{dp}$ 来预测特征为 $\mathbf{x}$ 的样本是假负样本的概率。沿用文献 [12] 的做法，阻断梯度经重要性权重传播。代入后得到

$$
\begin{aligned}
L=-\sum_{\mathbf{x},y}\biggl\{&
y\left[\frac{f_\theta(\mathbf{x})}{f_\theta(\mathbf{x})-\tfrac12f_{dp}(\mathbf{x})}\right]\log f_\theta(\mathbf{x})\\
&+(1-y)\left[\frac{1-f_\theta(\mathbf{x})}{1-f_\theta(\mathbf{x})+\tfrac12f_{dp}(\mathbf{x})}\right]\log(1-f_\theta(\mathbf{x}))\biggr\}.
\end{aligned}
\tag{13}
$$

其中，$[\cdot]$ 表示停止梯度传播。

> **译注**　式（8）至式（10）的 $\tfrac12$ 对应于每个原始样本等权贡献初始标签和最终标签各一条记录。在这一计数下，一条延迟转化记录对应一负一正，故一半的延迟正样本概率质量落在观测负类中。第 4.1 节只明确描述了迟到的正样本和最终负样本如何补入，未明确说明等待窗口内已转化的样本是否也重复计入。如果这类样本只计一次、其余样本各计两次，就不能直接得到 $q(\mathbf{x})=p(\mathbf{x})$。

### 4.3 方法变体

FNW 和 FNC 等其他方法也可以通过补入复制的真实负样本来改进学习。下面分别推导对应的损失函数和校准关系。

#### 4.3.1 FNW

对 FNW，有

$$
\begin{aligned}
q(y=1\mid\mathbf{x})
&=\frac{p(y=1\mid\mathbf{x})}{1+p(y=1\mid\mathbf{x})+p(y=0\mid\mathbf{x})}\\
&=\frac{p(y=1\mid\mathbf{x})}{2}.
\end{aligned}
\tag{14}
$$

$$
\begin{aligned}
q(y=0\mid\mathbf{x})
&=\frac{1+p(y=0\mid\mathbf{x})}{1+p(y=1\mid\mathbf{x})+p(y=0\mid\mathbf{x})}\\
&=\frac{1+p(y=0\mid\mathbf{x})}{2}.
\end{aligned}
\tag{15}
$$

因此有

$$
\begin{aligned}
\frac{p(y=1\mid\mathbf{x})}{q(y=1\mid\mathbf{x})}&=2,\\
\frac{p(y=0\mid\mathbf{x})}{q(y=0\mid\mathbf{x})}&=\frac{2p(y=0\mid\mathbf{x})}{1+p(y=0\mid\mathbf{x})}.
\end{aligned}
\tag{16}
$$

最后，原文将损失写为

$$
\begin{aligned}
L=-\sum_{\mathbf{x},y}\biggl[&
2y\log f_\theta(\mathbf{x})\\
&+(1-y)p(y=0\mid\mathbf{x})\left(\frac{2p(y=0\mid\mathbf{x})}{1+p(y=0\mid\mathbf{x})}\right)\log(1-f_\theta(\mathbf{x}))\biggr].
\end{aligned}
\tag{17}
$$

> **译注**　式（17）按原文保留了负样本项中的额外因子 $p(y=0\mid\mathbf{x})$。若直接按式（2）用式（16）的比值加权交叉熵，就不会再乘一次这个因子。

#### 4.3.2 FNC

同理，对于补入真实负样本的 FNC，有

$$
p(y=1\mid\mathbf{x})=2q(y=1\mid\mathbf{x}).
\tag{18}
$$

### 4.4 真实负样本在生产环境中的设置

在展示广告中，不同业务场景的用户行为不同，因而常采用不同的归因窗口。例如，在阿里巴巴，有些场景以 1 天为归因窗口，有些则用 7 天。真实负样本要等到正样本可能出现的最大延迟时间才能确认。补入这些样本会增加标签的确定性，预计也不会明显削弱模型的时效性。

对于归因窗口较长的场景，补入复制样本可能增加维护数据缓存的基础设施成本。因此，我们使用较短的窗口 $w_3$（$w_1<w_3<w_2$）来近似得到真实负样本。到 $w_3$ 仍未转化的样本，近似当作真实负样本送入训练。对于归因窗口较短的场景，则直接补入真实负样本。也就是说，短归因窗口直接使用上面的方法，长归因窗口则在 $w_3$ 到达后补入近似的真实负样本。$w_3$ 可以对所有样本固定，也可以由多分类模型逐样本预测。

$$
w_3=\arg\max_w p_{\mathrm{attribution}}(w\mid\mathbf{x}).
\tag{19}
$$

### 4.5 离线训练方法

对于采用离线训练的商业平台，我们也提出了一种方案，并在展示广告系统的一些场景中验证了其有效性。

![图 3　离线多任务模型的结构](Real%20Negatives%20Matter-%20Continuous%20Training%20with%20Real%20Negatives%20for%20Delayed%20Feedback%20Modeling_files/figure-3.png)

**图 3.** 本文提出的离线模型利用转化时间中的信息，通过多任务学习提高模型的泛化能力。一个预测头输出 $p(y=1\mid\mathbf{x})$，即点击最终转化的概率。其余预测头预测点击是否会在预先设定的时间窗口 $w_1,w_2,w_3$ 内转化。图中的 Shared Layers 为共享层，Labeled Data 为带标签的数据，cross_entropy_loss 为交叉熵损失。

如图 3 所示，模型在共享底层上设有 $N+1$ 个预测头。一个预测点击最终转化的概率，记为 $p(y=1\mid\mathbf{x})$。其余预测头预测转化会不会发生在各自的预设窗口 $w_1,w_2,\ldots,w_N$ 内。对第 $n$ 个窗口，有

$$
p(z<w_n,y=1\mid\mathbf{x})
=p(z<w_n\mid y=1,\mathbf{x})\cdot p(y=1\mid\mathbf{x}).
\tag{20}
$$

将表示样本是否在 $w_n$ 内转化的标签记为 $y_n$，损失函数写为

$$
\begin{aligned}
L={}&-\sum_n\sum_{\mathbf{x}}y_n\log p(z<w_n,y=1\mid\mathbf{x})\\
&-\sum_n\sum_{\mathbf{x}}(1-y_n)\log(1-p(z<w_n,y=1\mid\mathbf{x}))\\
&-\sum_{\mathbf{x}}y\log p(y=1\mid\mathbf{x})
-\sum_{\mathbf{x}}(1-y)\log(1-p(y=1\mid\mathbf{x})).
\end{aligned}
\tag{21}
$$

临近训练数据截止时间的样本可能没有全部 $N+1$ 个标签，因此只依据已观测到的标签更新相应参数。例如，若样本尚未满预设窗口 $w_n,\ldots,w_N$，就只利用已有标签，通过 $p(y=1,z<w_1\mid\mathbf{x}),\ldots,p(y=1,z<w_{n-1}\mid\mathbf{x})$ 更新模型，并屏蔽其他预测头对应的损失。由于窗口转化概率包含最终转化概率这一因子，前面这些窗口任务的梯度也会更新 $p(y=1\mid\mathbf{x})$ 对应的参数。

例如，假设归因窗口为 7 天，另设 1 天、3 天、5 天三个时间窗口。如果某次点击距离数据截止时间为 4 天，就只用 $p(z<w_1,y=1\mid\mathbf{x})$ 和 $p(z<w_2,y=1\mid\mathbf{x})$ 对应的损失更新参数。距离数据截止已超过 7 天的样本可以同时更新所有预测头。

## 5 实验

本节评估 Defer 的效果。第 5.1 节介绍实验设置，包括使用的工业数据集、数据流的构造方式、评价指标和对比方法。第 5.2 节分析实验结果，第 5.3 节研究窗口长度的影响，第 5.4 节给出生产环境的实验结果及部署经验。

### 5.1 实验设置

**数据集**

实验使用两个工业数据集，统计信息见表 1。

**表 1.** Criteo 与 Taobao-30days 数据集的统计信息。

| 数据集 | 用户数 | 商品数 | 特征数 | 转化数 | 样本数 | 平均 CVR | 覆盖时长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Criteo | – | 5443 | 17 | 360 万 | 159 万 | 0.2269 | 60 天 |
| Taobao-30days | 200 万 | 650 万 | 11 | 1200 万 | 1.16 亿 | 0.1034 | 30 天 |

> **译注**　Criteo 一行按 PDF 表 1 原样转录。原表将转化数列为 360 万、样本数列为 159 万，与平均 CVR 和下文给出的数据量不一致。

- **Criteo 数据集**<sup><a id="note-2-back" href="#note-2">2</a></sup>。包含 Criteo 在 60 天内的 1500 多万条真实流量数据。大部分特征是类别特征，连续特征也通过适当的量化转换为类别特征。数据还包含点击和转化的时间戳。
- **Taobao-30days 数据集**。来自阿里巴巴展示广告系统 30 天的真实流量日志。实验抽取 20% 的负样本和 1% 的用户。采样后约有 1.2 亿条样本。该任务把转化归因于 7 天内的最后一次点击。数据集包含 6 组用户特征和 5 组商品特征。

**数据流**

为了模拟持续训练，将每个数据集分成两部分。第一部分用于预训练，以便给持续训练提供较好的参数初值。为防止标签泄漏，如果某条预训练样本的转化发生在第二部分，就把该样本的标签记为 0。第二部分用于后续训练和评估。按点击时间戳把这部分数据分成多个小时批次。按照工业系统的在线训练方式，用第 $t$ 小时的数据训练，用第 $t+1$ 小时的数据测试。报告的指标为数据流中各小时指标的加权平均。

**评价指标**

在离线数据集上用 AUC、PR-AUC 和负对数似然（NLL）评估模型。

- **AUC** [4] 是 CTR 和 CVR 预测任务 [12, 14, 20, 29, 30] 常用的指标，可理解为正样本排在负样本之前的概率。
- **PR-AUC** 是精确率–召回率曲线下面积。当负样本远多于正样本时，它比 AUC 更敏感。
- **NLL** 是衡量概率模型质量的标准指标 [7]，对预测概率的绝对值敏感 [2]。

我们还计算各模型相对于预训练模型的改进程度。以 AUC 的相对改进 RI-AUC 为例，Defer 的指标计算如下。

$$
\mathrm{RI\!-\!AUC}_{\mathrm{Defer}}
=\frac{\mathrm{AUC}_{\mathrm{Defer}}-\mathrm{AUC}_{\mathrm{Pre\text{-}trained}}}
{\mathrm{AUC}_{\mathrm{Oracle}}-\mathrm{AUC}_{\mathrm{Pre\text{-}trained}}}\times100\%.
$$

分母是 Oracle 相对于预训练模型可达到的改进幅度，分子是 Defer 相对于预训练模型实际达到的改进幅度。相对改进越接近 100%，方法表现越好。PR-AUC 和 NLL 的相对改进（RI-PR-AUC、RI-NLL）同理。

线上 A/B 测试报告 CVR。线上 CVR 反映实际业务表现，可以据此判断哪种方法更适合该系统。

**对比方法**

- **Pre-trained**。仅用流式数据之前的数据进行预训练。
- **Vanilla-NoDup**。在设有等待窗口的数据流上进行在线学习，无复制样本。样本在等待窗口内转化则标为正，否则标为负。
- **Vanilla-NoWin**。在没有等待窗口的数据流上训练。样本立即以负标签送入训练，等到发生转化时，再补一条正标签记录。
- **Vanilla-Win**。在设有等待窗口的数据流上训练。补入窗口后转化的正样本。
- **Vanilla-RN**。在设有等待窗口的数据流上训练。窗口结束后补入复制的正样本和真实负样本。
- **FNW** [12]。与 Vanilla-NoWin 使用相同的流式训练数据，使用重要性加权损失。
- **FNW-RN**。在 FNW 的基础上补入复制的真实负样本。
- **FNC** [12]。与 Vanilla-NoWin 使用相同的流式训练数据。
- **FNC-RN**。在 FNC 的基础上补入复制的真实负样本。
- **ES-DFM** [24]。与 Vanilla-Win 使用相同的流式训练数据，使用 ES-DFM 损失。
- **DEFER**。本文提出的方法，与 Vanilla-RN 使用相同的流式训练数据，并使用本文提出的损失函数。
- **Oracle**。可直接取得真实标签，相当于提前知道将来是否会发生转化。由于它不受延迟转化影响，表现可视为能达到的性能上界。

所有 Vanilla 系列方法均使用普通对数损失。FNW、FNW-RN、ESDFM 和 Defer 使用重要性加权损失。FNC 和 FNC-RN 以普通对数损失训练，随后校准预测概率。

**实现细节**

CVR 模型采用深度神经网络。特征先变换为嵌入向量，再送到全连接层。所有模型都用三层隐藏层，大小固定为 $\{256,256,128\}$，激活函数为 Leaky ReLU [15]。每个隐藏层都使用批归一化 [9] 加速训练。所有方法都用 Adam [11] 优化。沿用 ES-DFM [24] 的设置，等待窗口 $z_1$ 设为 0.25 小时。为保证公平性，仔细调节了各对比方法的超参数。对于使用真实负样本的方法，也同样调节用于近似真实负样本的窗口 $z_3$，并报告最佳窗口长度对应的结果。

> **译注**　实验部分沿用原文的记号 $z_1$、$z_3$，分别对应前文的 $w_1$、$w_3$。0.25 小时为 15 分钟。

### 5.2 实验结果

我们在 Criteo 与 Taobao-30days 数据集上评估了所有方法，结果见表 2。Taobao-30days 上，Defer 的 PR-AUC 与 FNW-RN 很接近。除此之外，Defer 在各项指标上基本都优于其他方法，验证了它的有效性。下面从几个方面分析结果。

**表 2.** 各模型在 Criteo 与 Taobao-30days 数据集上的性能。Oracle 不受转化延迟影响，代表可达到的性能上界。粗体表示对比方法中的最优结果。

| 方法 | Criteo AUC | Criteo PRAUC | Criteo NLL | Criteo RI-AUC | Criteo RI-PR-AUC | Criteo RI-NLL | Taobao AUC | Taobao PRAUC | Taobao NLL | Taobao RI-AUC | Taobao RI-PR-AUC | Taobao RI-NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pre-trained | 0.8075 | 0.5811 | 0.5425 | 0.00% | 0.00% | 0.00% | 0.6087 | 0.6142 | 0.7693 | 0.00% | 0.00% | 0.00% |
| Vanilla-NoDup | 0.7989 | 0.5794 | 0.6149 | -24.29% | -2.70% | -47.20% | 0.6395 | 0.6442 | 0.7754 | 68.44% | 75.38% | -4.85% |
| Vanilla-NoWin | 0.8347 | 0.6189 | 0.4302 | 76.84% | 60.00% | 73.21% | 0.6368 | 0.6395 | 0.7444 | 62.44% | 63.57% | 19.81% |
| Vanilla-Win | 0.8348 | 0.6251 | 0.4079 | 77.12% | 69.84% | 87.74% | 0.6427 | 0.6474 | 0.6756 | 75.56% | 83.42% | 74.54% |
| Vanilla-RN | 0.8351 | 0.6266 | 0.4562 | 77.97% | 72.22% | 56.26% | 0.6446 | 0.6496 | 0.6707 | 79.78% | 88.94% | 78.44% |
| FNC | 0.8347 | 0.6189 | 0.4659 | 76.84% | 60.00% | 49.93% | 0.6368 | 0.6395 | 0.7196 | 62.44% | 63.57% | 39.54% |
| FNC-RN | 0.8370 | 0.6299 | 0.4103 | 83.33% | 77.46% | 86.18% | 0.6411 | 0.6447 | 0.6710 | 72.00% | 76.63% | 78.20% |
| FNW | 0.8348 | 0.6262 | 0.4006 | 77.12% | 71.59% | 92.50% | 0.6440 | 0.6477 | 0.6589 | 78.44% | 84.17% | 87.83% |
| FNW-RN | 0.8372 | 0.6326 | 0.3970 | 83.90% | 81.75% | 94.85% | 0.6458 | **0.6499** | 0.6592 | 82.44% | **89.70%** | 87.59% |
| ES-DFM | 0.8373 | 0.6347 | 0.3956 | 84.18% | 85.08% | 95.76% | 0.6453 | 0.6476 | 0.6560 | 81.33% | 83.92% | 90.14% |
| DEFER | **0.8394** | **0.6367** | **0.3943** | **90.11%** | **88.25%** | **96.61%** | **0.6483** | 0.6497 | **0.6550** | **88.00%** | 89.20% | **90.93%** |
| Oracle | 0.8429 | 0.6441 | 0.3891 | 100.00% | 100.00% | 100.00% | 0.6537 | 0.6540 | 0.6436 | 100.00% | 100.00% | 100.00% |

**在持续训练中补入复制样本能够提升效果。** 除了 Vanilla-NoDup，所有持续训练方法都优于预训练方法，在 NLL 上尤其明显。与 FNW 和 FNC 相比，Vanilla-NoDup 的表现较差，因为它没有纠正等待窗口以外发生的转化，使观测分布明显偏离真实分布。这表明在实时样本上持续训练及补入复制样本都很重要。我们还观察到，Vanilla-Win 好于 Vanilla-NoWin，说明等待窗口能提高标签的准确性。FNW 与 ES-DFM 的对比也说明了等待窗口的重要性。

作者观察到，使用复制真实负样本的方法（Vanilla-RN、FNC-RN、FNW-RN、Defer）整体优于未使用真实负样本的对应方法（Vanilla-Win、FNC、FNW、ES-DFM）。这种改善表明，补入真实负样本可以减少偏差，并带来更多确定的转化信息。Vanilla-NoDup 在 Criteo 上的表现比在 Taobao-30days 上更差，这是由两者不同的转化延迟分布造成的。Criteo 的延迟反馈更严重，只有 35% 的转化在 0.25 小时内发生，而 Taobao-30days 的这一比例约为 55%。这也验证了在延迟反馈严重时补入带真实标签的样本很重要。

> **译注**　原文在此强调一致改善。按表 2，仍有个别指标例外，例如 Criteo 上 Vanilla-RN 的 NLL 高于 Vanilla-Win，Taobao-30days 上 FNW-RN 的 NLL 也略高于 FNW。NLL 越低越好。

Vanilla-NoWin、FNC 和 FNW 的对比说明，设计适当的损失函数很有必要。Vanilla-Win 与 ES-DFM 以及 Vanilla-RN 与 Defer 的性能差异也印证了重要性采样有助于校正分布偏移。最后，Oracle、Pre-trained 和 Defer 的相对指标表明，本文方法显著缩小了预训练模型与 Oracle 之间的差距。

### 5.3 窗口长度 $z_3$ 的分析

用较短的窗口来近似真实负样本，可以降低数据缓存的维护成本，但也可能引入假负样本。我们研究了用于近似真实负样本的不同窗口长度 $z_3$ 对结果的影响。

![图 4　不同近似窗口长度对 AUC、PR-AUC 和损失的影响](Real%20Negatives%20Matter-%20Continuous%20Training%20with%20Real%20Negatives%20for%20Delayed%20Feedback%20Modeling_files/figure-4.png)

**图 4.** 近似真实负样本所用窗口长度的影响。横轴为窗口长度，单位为天。子图（a）为 AUC，（b）为 PR-AUC，（c）为损失。

在 Criteo 上分别取 $z_3$ 为 1、3、5、7、9 天，训练 FNW-RN、FNC-RN 和 Defer。如图 4 所示，当 $z_3=3$ 天时，Defer 的表现最好。而 FNW-RN 和 FNC-RN 都在 $z_3=9$ 天时表现最好。值得注意的是，当窗口长度超过 3 天时，三种方法的各项指标都较为稳定。结果表明，可以用相对短的窗口来近似真实负样本。可以推断，样本第一次进入训练流水线时，模型已经利用了数据的时效性。后来补入的复制样本主要用来消除观测分布中的偏差，减少不确定性。延长确认真实负样本的窗口收益有限，却会增加资源消耗，因此工业实践中可以选用合适的短窗口。

### 5.4 部署

#### 5.4.1 持续训练与线上服务

为验证持续训练方法的效果，我们在阿里巴巴展示广告系统的两个场景中进行了实验。两个场景的 CVR 模型都预测加入购物车的概率，转化归因窗口均为 1 天。在线上 A/B 测试中，相比预训练模型，CVR 提升了 8.5%。该模型已部署到生产环境，承接这些场景的主要流量。

#### 5.4.2 离线训练与线上服务

我们在展示广告系统的一个离线训练场景中评估了多任务方法。CVR 模型预测购买概率，转化归因窗口为 7 天。模型使用 30 天的数据训练，并在接下来一天的数据上测试。本文方法的 AUC 为 0.8385，使用普通对数损失的基线模型为 0.8347。线上 A/B 测试中，CVR 提升了 6%。该模型也已部署到生产环境，承接主要流量。

## 6 结论

本文研究了在线延迟反馈建模问题。与以往方法相比，Defer 补入复制的真实负样本，同时保持原始特征分布不变。补入的真实负样本带来了更多准确的标签，有助于延迟反馈建模。Defer 进一步使用重要性采样来校正分布偏移。除在线 CVR 预测方法外，我们还分享了不同转化归因机制和资源预算下的部署经验。工业数据集的实验结果验证了本文方法的优势。论文撰写时，这些方法已成功部署到阿里巴巴的展示广告系统。

部署中获得的实践经验也可用于其他设置，可供研究人员和工业从业者参考。

## 7 致谢

感谢 Jia-Qi Yang 提供有益的讨论和实验支持。

## 参考文献

[1] Léon Bottou, Jonas Peters, Joaquin Quiñonero Candela, Denis Xavier Charles, Max Chickering, Elon Portugaly, Dipankar Ray, Patrice Y. Simard, and Ed Snelson. 2013. Counterfactual Reasoning and Learning Systems: the Example of Computational Advertising. Journal of Machine Learning Research 14, 1 (2013), 3207–3260.

[2] Olivier Chapelle. 2014. Modeling delayed feedback in display advertising. In Proceedings of the 20th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 1097–1105.

[3] David S Evans. 2009. The online advertising industry: Economics, evolution, and privacy. Journal of economic perspectives 23, 3 (2009), 37–60.

[4] Tom Fawcett. 2006. An introduction to ROC analysis. Pattern Recognit. Lett. 27, 8 (2006), 861–874.

[5] Laurence L. George. 2003. The Statistical Analysis of Failure Time Data. Technometrics 45, 3 (2003), 265–266.

[6] Avi Goldfarb and Catherine Tucker. 2011. Online Display Advertising: Targeting and Obtrusiveness. Marketing Science 30, 3 (2011), 389–404.

[7] Trevor Hastie, Jerome H. Friedman, and Robert Tibshirani. 2001. The Elements of Statistical Learning: Data Mining, Inference, and Prediction. Springer.

[8] Xinran He, Junfeng Pan, Ou Jin, Tianbing Xu, Bo Liu, Tao Xu, Yanxin Shi, Antoine Atallah, Ralf Herbrich, Stuart Bowers, and Joaquin Quiñonero Candela. 2014. Practical Lessons from Predicting Clicks on Ads at Facebook. In Proceedings of the 8th International Workshop on Data Mining for Online Advertising. ACM, 5:1–5:9.

[9] Sergey Ioffe and Christian Szegedy. 2015. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. In Proceedings of the 32nd International Conference on Machine Learning, Vol. 37. 448–456.

[10] Pooria Joulani, András György, and Csaba Szepesvári. 2013. Online Learning under Delayed Feedback. In Proceedings of the 30th International Conference on Machine Learning, Vol. 28. 1453–1461.

[11] Diederik P. Kingma and Jimmy Ba. 2015. Adam: A Method for Stochastic Optimization. In Proceedings of the 3rd International Conference on Learning Representations.

[12] Sofia Ira Ktena, Alykhan Tejani, Lucas Theis, Pranay Kumar Myana, Deepak Dilipkumar, Ferenc Huszár, Steven Yoo, and Wenzhe Shi. 2019. Addressing Delayed Feedback for Continuous Training with Neural Networks in CTR Prediction. In Proceedings of the 13th ACM Conference on Recommender Systems. 187–195.

[13] Kuang-chih Lee, Burkay Orten, Ali Dasdan, and Wentong Li. 2012. Estimating Conversion Rate in Display Advertising from Past Performance Data. In Proceedings of the 18th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 768–776.

[14] Xiao Ma, Liqin Zhao, Guan Huang, Zhi Wang, Zelin Hu, Xiaoqiang Zhu, and Kun Gai. 2018. Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate. In Proceedings of the 41st International ACM SIGIR Conference on Research & Development in Information Retrieval. 1137–1140.

[15] Andrew L Maas, Awni Y Hannun, and Andrew Y Ng. 2013. Rectifier nonlinearities improve neural network acoustic models. In Proceedings of the 30th International Conference on Machine Learning, Vol. 30. 3.

[16] H. Brendan McMahan. 2011. Follow-the-Regularized-Leader and Mirror Descent: Equivalence Theorems and L1 Regularization. In Proceedings of the 14th International Conference on Artificial Intelligence and Statistics, Vol. 15. 525–533.

[17] Aditya Krishna Menon, Krishna Prasad Chitrapura, Sachin Garg, Deepak Agarwal, and Nagaraj Kota. 2011. Response Prediction Using Collaborative Filtering with Hierarchies and Side-Information. In Proceedings of the 17th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. ACM, 141– 149.

[18] Ciara Pike-Burke, Shipra Agrawal, Csaba Szepesvári, and Steffen Grünewälder. 2018. Bandits with Delayed, Aggregated Anonymous Feedback. In Proceedings of the 35th International Conference on Machine Learning, Vol. 80. 4102–4110.

[19] Rómer Rosales, Haibin Cheng, and Eren Manavoglu. 2012. Post-Click Conversion Modeling and Analysis for Non-Guaranteed Delivery Display Advertising. In Proceedings of the 5th International Conference on Web Search and Web Data Mining, Eytan Adar, Jaime Teevan, Eugene Agichtein, and Yoelle Maarek (Eds.). 293–302.

[20] Xiang-Rong Sheng, Liqin Zhao, Guorui Zhou, Xinyao Ding, Binding Dai, Qiang Luo, Siran Yang, Jingshan Lv, Chi Zhang, Hongbo Deng, and Xiaoqiang Zhu. 2021. One Model to Serve All: Star Topology Adaptive Recommender for Multi-Domain CTR Prediction. CoRR abs/2101.11427 (2021). arXiv:2101.11427 https://arxiv.org/abs/2101.11427

[21] Masashi Sugiyama, Shinichi Nakajima, Hisashi Kashima, Paul von Bünau, and Motoaki Kawanabe. 2007. Direct Importance Estimation with Model Selection and Its Application to Covariate Shift Adaptation. In Advances in Neural Information Processing Systems 20. 1433–1440.

[22] Claire Vernade, Olivier Cappé, and Vianney Perchet. 2017. Stochastic Bandit Models for Delayed Conversions. In Proceedings of the 33rd Conference on Uncertainty in Artificial Intelligence, Gal Elidan, Kristian Kersting, and Alexander T. Ihler (Eds.).

[23] Jun Wang, Weinan Zhang, and Shuai Yuan. 2017. Display Advertising with Real-Time Bidding (RTB) and Behavioural Targeting. Foundations and Trends® in Information Retrieval 11, 4-5 (2017), 297–435.

[24] Jia-Qi Yang, Xiang Li, Shuguang Han, Tao Zhuang, De-Chuan Zhan, Xiaoyi Zeng, and Bin Tong. 2020. Capturing Delayed Feedback in Conversion Rate Prediction via Elapsed-Time Sampling. CoRR abs/2012.03245 (2020).

[25] Shota Yasui, Gota Morishita, Komei Fujita, and Masashi Shibata. 2020. A Feedback Shift Correction in Predicting Conversion Rates under Delayed Feedback. In Proceedings of The Web Conference 2020. 2740–2746.

[26] Yuya Yoshikawa and Yusaku Imai. 2018. A Nonparametric Delayed Feedback Model for Conversion Rate Prediction. CoRR abs/1802.00255 (2018).

[27] Weinan Zhang, Shuai Yuan, and Jun Wang. 2014. Optimal Real-time Bidding for Display Advertising. In Proceedings of the 20th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 1077–1086.

[28] Weinan Zhang, Tianxiong Zhou, Jun Wang, and Jian Xu. 2016. Bid-aware Gradient Descent for Unbiased Learning with Censored Data in Display Advertising. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. ACM, 665–674.

[29] Guorui Zhou, Na Mou, Ying Fan, Qi Pi, Weijie Bian, Chang Zhou, Xiaoqiang Zhu, and Kun Gai. 2019. Deep Interest Evolution Network for Click-Through Rate Prediction. In Proceedings of the 33rd AAAI Conference on Artificial Intelligence. Honolulu, Hawaii, USA, 5941–5948.

[30] Guorui Zhou, Xiaoqiang Zhu, Chenru Song, Ying Fan, Han Zhu, Xiao Ma, Yanghui Yan, Junqi Jin, Han Li, and Kun Gai. 2018. Deep interest network for click-through rate prediction. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. ACM, 1059–1068.

## 原文脚注与出版信息

<a id="note-1"></a>**1.** 论文的代码与数据。<https://github.com/gusuperstar/defer.git> [↩](#note-1-back)

<a id="note-2"></a>**2.** Criteo 转化日志数据集。<https://labs.criteo.com/2013/12/conversion-logs-dataset/> [↩](#note-2-back)

KDD ’21，2021 年 8 月 14–18 日，新加坡线上会议。© 2021 Association for Computing Machinery。ACM ISBN 978-1-4503-8332-5/21/08，15.00 美元。<https://doi.org/10.1145/3447548.3467086>

**原文版权声明译文**　允许为个人或课堂使用免费制作本文全部或部分的电子或纸质副本，但不得为营利或商业利益制作或分发副本，且须在副本首页保留本声明及完整引文。须尊重本文中由 ACM 以外的权利人享有的版权。注明出处后可以摘述。以其他方式复制、重新出版、发布到服务器或向邮件列表再分发，须事先取得明确许可，可能需要付费。许可申请请发往 <permissions@acm.org>。
