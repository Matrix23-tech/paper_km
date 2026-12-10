# 通过标签校正实现延迟反馈建模的渐近无偏估计

*Asymptotically Unbiased Estimation for Delayed Feedback Modeling via Label Correction*

**作者**　Yu Chen、Jiaqi Jin、Hui Zhao、Pengjie Wang、Guojun Liu、Jian Xu、Bo Zheng，均来自阿里巴巴集团。Yu Chen 和 Jiaqi Jin 为共同第一作者，Hui Zhao 对研究工作提供了大量指导，Bo Zheng 为通信作者。

**作者邮箱**　{shuyuan.cy, jinjiaqi.jjq, shuqian.zh, pengjie.wpj, guojun.liugj, xiyu.xj, bozheng}@alibaba-inc.com

**出处**　The ACM Web Conference 2022（WWW ’22），2022 年 4 月 25–29 日，法国里昂线上会议。ACM，美国纽约，11 页。ISBN 978-1-4503-9096-5/22/04。[DOI 10.1145/3485447.3511965](https://doi.org/10.1145/3485447.3511965)。本译文依据 arXiv:2202.06472v2（2022 年 2 月 15 日）的 PDF。

**原文版权声明**　© 2022 Association for Computing Machinery。个人或课堂使用时，可免费复制本作品的全部或部分内容，前提是复制品不以营利或商业利益为目的制作或分发，并在首页保留版权声明及完整引文。作品中由 ACM 以外主体拥有的内容须尊重其版权。可在注明出处的前提下摘录摘要。其他复制、再出版、发布到服务器或向邮件列表再分发的行为须预先获得许可及／或缴费。授权申请请发至 permissions@acm.org。

## 摘要

缓解延迟反馈问题对在线广告的转化率（CVR）预测至关重要。此前的延迟反馈建模方法采用观察窗口，在等待准确标签与及时利用新反馈之间取得平衡。为了从包含假负例、虽然新鲜却有偏的观测分布估计 CVR，这些方法广泛使用重要性采样来减小分布偏差。尽管已有方法有效，我们认为，它们在加权时把假负例误当成真负例，也没有充分利用已经观测到的正例，导致表现仍有提升空间。

本文提出 DEFUSE（带无偏估计的延迟反馈建模），在更细的粒度上分别校正即时正例、假负例、真负例和延迟正例的重要性权重。具体而言，我们采用两步优化，先推断观测负例属于假负例的概率，再进行重要性采样。为充分利用观测分布中标签准确的即时正例，我们还提出双分布建模框架，联合建模无偏的即时转化与有偏观测下的延迟转化。在公开数据集与工业数据集上的实验验证了 DEFUSE 的效果。[论文代码](https://github.com/ychen216/DEFUSE.git)

**ACM CCS 分类**　信息系统 → 计算广告。

**关键词**　延迟反馈、在线广告、转化率预测。

## 1 引言

在线广告已经成为智能电商的主要商业模式，帮助广告主触达潜在客户 [3, 4, 14]。按操作付费（CPA）和按点击付费（CPC）是两种常见的付费方式，直接影响平台收入和广告主的投资回报率（ROI）。以 ROI 为优化目标的 CVR 预测是两类出价过程的基础，也是维持广告平台健康运行的重要环节 [12]。

流式学习是一种常用训练框架，它根据实时反馈持续微调模型，在点击率（CTR）预测任务上表现良好 [13, 18, 21, 22]。但是，如表 1 所示，转化反馈普遍存在长尾延迟，使 CVR 模型难以直接从流式学习获益。具体来说，如图 1 所示，在 $t_0$ 发生的一次点击，需要等待足够长的归因窗口 $w_a$ 才能确定真实标签。只有在 $t_0+w_a$ 前完成转化的样本才标为正。不同业务的归因窗口通常从一天到数周不等。即使归因窗口短至一天，对保证样本新鲜度而言仍然过长，这也是流式 CVR 预测的主要障碍。

![即时正例、假负例和真负例三条时间线，分别展示转化位于观察窗口内、两窗口之间和归因窗口之外](Asymptotically%20Unbiased%20Estimation%20for%20Delayed%20Feedback%20Modeling%20via%20Label%20Correction_files/figure-1.png)

**图 1.** 不同标签类型的示意图。观察窗口 $w_o$ 是从点击到样本进入流式训练的最短时间间隔。归因窗口 $w_a$ 决定样本的真实标签。

已有工作通常引入一个短得多的观察窗口 $w_o$，例如 30 分钟，使带有当前观测标签的点击在 $t_0+w_o$ 后即可收集并送入训练流水线。调节 $w_o$ 可以在样本的新鲜度和标签的准确性之间做取舍。这种做法明显提高了样本新鲜度，同时在观察窗口内覆盖了相当一部分转化，代价是把延迟较长的反馈暂时标成假负例。因此，当前工作主要致力于从包含假负例的新鲜观测分布中估计 CVR。

**表 1.** 淘宝和 Criteo 数据集的转化延迟分布。区间占比（Inc）是该时间段内发生的转化比例，累计占比（Acc）是截至该时间段末的转化比例。

| 延迟区间 | 淘宝区间占比（%） | 淘宝累计占比（%） | Criteo 区间占比（%） | Criteo 累计占比（%） |
| --- | ---: | ---: | ---: | ---: |
| 少于 30 分钟 | 61 | 61 | 42 | 42 |
| 30 分钟到 12 小时 | 13 | 74 | 14 | 56 |
| 12 小时到 1 天 | 4 | 78 | 5 | 61 |
| 1 天到 3 天 | 7 | 85 | 10 | 71 |
| 3 天到 7 天 | 6 | 91 | 10 | 81 |
| 7 天到 30 天 | 9 | 100 | 19 | 100 |

由于交叉熵等标准二分类损失难以在这些数据上实现无偏估计，现有方法引入各种辅助任务来建模转化延迟，以缓解假负例带来的偏差。早期方法 [2, 29] 基于假定的延迟分布建立预测延迟时间 $d$ 的模型，并与 CVR 预测联合优化。但这类方法直接在有偏的观测分布上训练，未充分利用稀少的延迟正反馈。

为解决这一问题，近期研究在延迟转化发生时，把样本作为正例重新加入训练。研究者设计了不同的样本复制机制，以充分利用每条转化。FNC/FNW [10] 令 $w_o=0$，并在转化到达时重新发送所有正样本。ES-DFM [27] 只复制此前被错误标记为负的延迟正例。DEFER [5] 在标签归因完成后重用带真实标签的所有样本，以保持特征边际分布一致，同时利用真负例。此外，重要性采样 [1] 被用于校正真实分布与有偏观测分布之间的差异。

我们认为，已有方法仍有两方面的局限。第一，它们主要通过训练流水线设计来减小特征空间的偏差，加权时则把观测样本分为正、负两类。观测负例中可能含有假负例，把它们当成真负例会影响表现。第二，观测正例可以进一步分成即时正例（IP）和延迟正例（DP）。复制机制使这两类样本对 CVR 模型的作用不同。排除重复送达的 DP 后，还可以在与真实即时正例分布一致的观测数据上，直接无偏地估计即时转化概率。

本文提出用于流式 CVR 预测的 DEFUSE，研究假负例对重要性采样的影响，并充分利用延迟正例。我们将样本正式划分为即时正例（IP）、假负例（FN）、真负例（RN）和延迟正例（DP）。由于观测负例混有 FN，我们先推断观测负例属于假负例的概率，再对四类样本分别进行重要性采样，实现无偏的 CVR 预测。我们还设计了一个双分布框架，以充分利用流式学习中的即时正例。公开和工业数据集上的实验表明，DEFUSE 优于已有先进方法。

本文主要贡献如下。

- 将观测样本细分为四类，并指出这种细分对准确进行重要性采样的重要性。
- 提出基于两步优化的无偏重要性采样方法 DEFUSE，并设计双分布框架以充分利用流式训练中的即时正例。
- 在公开和工业数据集上进行了广泛的实验，验证 DEFUSE 相比已有方法的表现。

## 2 相关工作

### 2.1 延迟反馈模型

延迟反馈学习在 CVR 预测研究中受到广泛关注。Chapelle [2] 假定延迟服从指数分布，提出两个广义线性模型，分别预测 CVR 和延迟时间。实际场景的延迟分布可能难以用这一较强假设刻画。[29] 提出用于 CVR 预测的非参数延迟反馈模型，借助核密度估计，组合多个高斯分布近似真实的延迟分布。近期还有一些工作 [23, 25] 将延迟时间离散到按天划分的时间段，对延迟反馈进行细粒度的生存分析。作者指出，这些方法主要对已观测的转化信息做优化，对实际到达的延迟正反馈利用不足。

### 2.2 无偏 CVR 估计

当前主流方法利用重要性采样，从另一观测分布估计真实期望 [5, 10, 27, 28]。Ktena 等人 [10] 首先将所有样本标为负，在转化时复制样本、给它打上正标签，再送入训练流水线。为了用有偏分布进一步做 CVR 预测，他们基于重要性采样 [1] 提出了假负例加权（FNW）和假负例校准（FNC）两种方法。这些方法侧重样本的时效性，对首次标签的准确性考虑较少。ES-DFM [27] 因此引入观察窗口，研究窗口内等待较准确的标签与窗口外利用较新鲜样本之间的权衡。Gu 等人 [5] 进一步复制真负例和观察窗口内稀少的正例，以消除仅复制延迟正例造成的特征分布偏差。

> **译注**　原文第 2.2 节在此处将 ES-DFM 引为 [12]，按第 3.2 节及参考文献列表对照，本文采用 [27]。

### 2.3 延迟奖励的多臂老虎机

延迟反馈也在多臂老虎机方法中受到关注 [17, 20]。这些方法把建模问题视为依次作出决策以最大化长期奖励的问题 [6, 8, 24]。Joulani 等人 [8] 提出了将无延迟算法改造到有延迟场景的元算法，并分析延迟反馈对流式学习的影响。[24] 提出一个随机延迟的多臂老虎机模型，在延迟分布已知的假设下，对有删失和无删失两种情形给出算法证明。[6] 在连续动作空间的博弈中研究多臂老虎机式流式学习，提出了一种在奖励延迟与部分反馈下不需要梯度的学习策略。

## 3 预备知识

本节先对延迟反馈下的流式 CVR 预测进行形式化，再简要介绍已有方法使用的标准重要性采样。本文符号汇总见表 2。

**表 2.** 论文主要符号。

| 符号 | 含义 |
| --- | --- |
| $\mathbf{x},y,d$ | 输入特征、标签，以及点击到支付的时间间隔 |
| $p(\mathbf{x},y),q(\mathbf{x},y)$ | 真实分布和观测分布 |
| $w_o,w_a$ | 观察窗口和归因窗口 |
| $w_i(\mathbf{x},y),z(\mathbf{x})$ | 重要性权重和与 $\mathbf{x}$ 相关的隐变量 |

### 3.1 问题定义

标准 CVR 预测任务的输入为 $(\mathbf{x},y)\sim p(\mathbf{x},y)$，其中 $\mathbf{x}$ 表示特征，$y\in\{0,1\}$ 表示转化标签。一般的 CVR 模型通过优化以下理想损失 [12, 14] 来学习二分类函数 $f$ 的参数 $\theta$。

$$
\mathcal L_{\mathrm{ideal}}
=\mathbb E_{(\mathbf{x},y)\sim p(\mathbf{x},y)}\ell\big(y,f_\theta(\mathbf{x})\big).
\tag{1}
$$

这里 $(\mathbf{x},y)$ 是从真实分布 $p(\mathbf{x},y)$ 中抽取的训练样本，$\ell$ 表示分类损失，如常用的交叉熵。然而，观察窗口之外才转化的点击起初会被标成假负例，使观测分布 $q(\mathbf{x},y)$ 偏离真实分布 $p(\mathbf{x},y)$。如图 1 所示，在线广告系统中可以区分以下四类样本。

- **即时正例（IP）**。例如 $d<w_o$。在观察窗口内完成转化，因此直接标为正。
- **假负例（FN）**。例如 $w_o<d<w_a$。由于转化延迟，训练时被错标为负。
- **真负例（RN）**。例如 $d>w_a$ 或 $d=\infty$。等待完整的归因窗口后仍未发生归因转化，因此标为真负。
- **延迟正例（DP）**。实际转化发生后，将这条点击复制并标为正，再送入训练流水线。

![真实分布与 FNW、FNC、ES-DFM 和 DEFER 的样本组成对比，虚线区分观察记录和复制记录](Asymptotically%20Unbiased%20Estimation%20for%20Delayed%20Feedback%20Modeling%20via%20Label%20Correction_files/figure-2.png)

**图 2.** 已有在线延迟反馈方法的数据分布。紫色表示正标签，绿色表示负标签。

### 3.2 重要性采样

重要性采样在反事实学习 [26] 和无偏估计 [5, 27] 等任务中被广泛研究和使用。已有方法通常用它从观测分布中估计训练损失的期望，并将理想 CVR 损失改写如下。

$$
\mathcal L
=\mathbb E_{(\mathbf{x},y)\sim p(\mathbf{x},y)}\ell\big(y,f_\theta(\mathbf{x})\big)
\tag{2}
$$

$$
=\mathbb E_{(\mathbf{x},y)\sim q(\mathbf{x},y)}w(\mathbf{x},y)\,\ell\big(y,f_\theta(\mathbf{x})\big).
\tag{3}
$$

$f_\theta$ 是希望进行无偏 CVR 预测的模型。$p(\mathbf{x},y)$ 和 $q(\mathbf{x},y)$ 分别是真实数据的联合密度和包含重复记录的观测联合密度。通过重要性采样引入的 $w(\mathbf{x},y)$ 是两者的似然比，用于得到无偏的 $f_\theta^*(\mathbf{x})$。

已有方法 [5, 10, 27] 假设或通过样本复制设计保证 $p(\mathbf{x})\approx q(\mathbf{x})$，并采用 [10] 最先给出的权重推导。

$$
\mathcal L
=\mathbb E_{(\mathbf{x},y)\sim q(\mathbf{x},y)}
 w(\mathbf{x},y)\ell\big(y,f_\theta(\mathbf{x})\big)
\tag{4}
$$

$$
=\int q(\mathbf{x})\,d\mathbf{x}\int q(y\mid\mathbf{x})
 \frac{p(\mathbf{x},y)}{q(\mathbf{x},y)}
 \ell\big(\mathbf{x},y;f_\theta(\mathbf{x})\big)\,dy
\tag{5}
$$

$$
=\int q(\mathbf{x})\frac{p(\mathbf{x})}{q(\mathbf{x})}\,d\mathbf{x}
 \int q(y\mid\mathbf{x})\frac{p(y\mid\mathbf{x})}{q(y\mid\mathbf{x})}
 \ell\big(\mathbf{x},y;f_\theta(\mathbf{x})\big)\,dy
\tag{6}
$$

$$
\approx\int q(\mathbf{x})\,d\mathbf{x}
 \int q(y\mid\mathbf{x})\frac{p(y\mid\mathbf{x})}{q(y\mid\mathbf{x})}
 \ell\big(\mathbf{x},y;f_\theta(\mathbf{x})\big)\,dy
\tag{7}
$$

$$
\begin{aligned}
\approx\sum_{(\mathbf{x}_i,y_i)\in\mathcal D}
 \Bigg[&y_i\frac{p(y_i=1\mid\mathbf{x}_i)}{q(y_i=1\mid\mathbf{x}_i)}
 \log f_\theta(\mathbf{x}_i)\\
 &+(1-y_i)\frac{p(y_i=0\mid\mathbf{x}_i)}{q(y_i=0\mid\mathbf{x}_i)}
 \log\big(1-f_\theta(\mathbf{x}_i)\big)\Bigg].
\end{aligned}
\tag{8}
$$

其中 $\mathcal D$ 是观测数据集。已有方法的区别主要在于以下两点。

1. 训练流水线的设计，例如 $w_o$ 的选择和被复制样本的定义（图 2），会使 $q(y\mid\mathbf{x})$ 的形式不同。
2. 延迟项的建模方式不同，例如建模 $p(d>w_o\mid\mathbf{x},y=1)$，或建模 $p(d>w_o\mid y=1)p(y=1\mid\mathbf{x})$ 等。

如图 2 所示，FNW/FNC [10] 首先设 $w_o=0$，在点击时将所有点击标为负，转化发生时重新收集所有正例并作为 DP 回放。ES-DFM [27] 与 DEFER [5] 保留合理的观察时间 $w_o$，因此 $t_0+w_o$ 以内转化的点击可以正确标为 IP。两者在这里的区别是 ES-DFM 只回放延迟正例，而 DEFER 复制所有点击，包括 IP 和 RN。两种方法都将 $f_{dp}(\mathbf{x})=p(d>w_o,y=1\mid\mathbf{x})=p(d>w_o\mid\mathbf{x},y=1)p(y=1\mid\mathbf{x})$ 作为一个整体进行建模。复制机制的区别最终导致了不同的 $q(y\mid\mathbf{x})$，分别见式（9）至式（11）。

$$
q_{\mathrm{fnw}}(y=0\mid\mathbf{x})=\frac{1}{1+p(y=1\mid\mathbf{x})}.
\tag{9}
$$

$$
q_{\mathrm{esdfm}}(y=0\mid\mathbf{x})=
\frac{p(y=0\mid\mathbf{x})+f_{dp}(\mathbf{x})}{1+f_{dp}(\mathbf{x})}.
\tag{10}
$$

$$
q_{\mathrm{defer}}(y=0\mid\mathbf{x})=
p(y=0\mid\mathbf{x})+\frac{1}{2}f_{dp}(\mathbf{x}).
\tag{11}
$$

#### 3.2.1 局限

虽然已有方法成功减小了偏差，作者认为它们在推导权重 $w(\mathbf{x},y)$ 时存在一个隐含问题。通常的重要性采样在从 $p(\mathbf{x},y)$ 向 $q(\mathbf{x},y)$ 切换时，以相同的被积变量求值。第 3.1 节则说明，即使对同一次点击，观测标签也可能暂时偏离真实标签。设 $v$ 表示观测标签，并把有偏分布写成 $q(\mathbf{x},v)$，则有

$$
y=y(v,d)=
\begin{cases}
1,&v=1,\\
0,&v=0,\ d=+\infty,\\
1,&v=0,\ d>w_o.
\end{cases}
\tag{12}
$$

式（8）由此把本应由 $p(d>w_o,y=1\mid\mathbf{x})/q(y=0\mid\mathbf{x})$ 表征的假负例当成了真负例，影响表现并使 CVR 预测有偏。

> **译注**　式（12）中的有限转化延迟指归因窗口内的转化。窗口外转化与未发生转化同属归因负例，这一点以图 1 及第 3.1 节的定义为准。

## 4 方法

本节详细介绍 DEFUSE。我们首先给出分别对四类样本加权的无偏估计校正，再提出两步优化算法。最后，为进一步减小有偏观测分布的影响，我们设计双分布建模框架，充分利用真实分布的即时转化。DEFUSE 适用于不同训练流水线。为方便说明，下文以 ES-DFM 的数据流水线为例。

### 4.1 无偏延迟反馈建模

如第 3.2.1 节所述，我们的目标是改进假负例的损失项，以实现无偏的延迟反馈建模。根据式（5）和式（12），可以得到

$$
\mathcal L_{\mathrm{ub}}
=\int q(\mathbf{x})\,d\mathbf{x}\int q(v\mid\mathbf{x})
 \frac{p(\mathbf{x})}{q(\mathbf{x})}\,
 \frac{p(y(v,d)\mid\mathbf{x})}{q(v\mid\mathbf{x})}
 \ell\big(\mathbf{x},y(v,d);f_\theta(\mathbf{x})\big)\,dv.
\tag{13}
$$

$\ell\big(\mathbf{x},y(v,d);f_\theta(\mathbf{x})\big)$ 是标签为 $y(v,d)$ 的观测样本的损失。已有方法通常通过假设 $p(\mathbf{x})\approx q(\mathbf{x})$ [10, 27]，或者设计能保证特征分布相同的训练流水线 [5]，消去 $p(\mathbf{x})/q(\mathbf{x})$。

#### 4.1.1 DEFUSE 的重要性加权

不同于主要关注复制机制的已有工作，我们通过合理估计 $\ell\big(\mathbf{x},y(v,d);f_\theta(\mathbf{x})\big)$ 的权重来实现无偏的 CVR 估计。如表 3 所示，观测样本可以分成四类。若已知每条样本属于哪一类，式（13）可以重新写成

$$
\mathcal L_{\mathrm{ub}}=
\int q(\mathbf{x})
\Bigg[\sum_{v_i}q(v_i\mid\mathbf{x})\,
 w_i\big(\mathbf{x},y(v_i,d)\big)\,
 \ell\big(\mathbf{x},y(v_i,d);f_\theta(\mathbf{x})\big)\Bigg]d\mathbf{x}.
\tag{14}
$$

其中 $w_i=p(\mathbf{x},y(v_i,d))/q(\mathbf{x},v_i)$，$i\in\{IP,FN,RN,DP\}$，满足 $\sum_i v_i=1$ 且 $v_i\in\{0,1\}$。已有方法在式（8）中只对观测正例和观测负例建模，忽略了假负例的影响，造成标签分布偏差。

**表 3.** 四类样本的观测标签与归因后标签的差异。可辨识性指模型在流式训练期间能否区分样本所属的类别。

| 属性 | IP | FN | RN | DP |
| --- | --- | --- | --- | --- |
| 流式训练时能辨识 | 是 | 否 | 否 | 是 |
| 观测标签 | 1 | 0 | 0 | 1 |
| 归因标签 | 1 | 1 | 0 | 1 |

为求解式（14），我们先引入隐变量 $z$，推断观测负例是否属于 FN，再分别建模四类样本的重要性权重 $w_i$。由此，式（14）等价于

$$
\begin{aligned}
\min_\theta\mathcal L_{\mathrm{ub}}\ \Longleftrightarrow\
\min_\theta\int q(\mathbf{x})\Big[&
v\big(w_{DP}\log f_\theta(\mathbf{x})+
  \mathbb{I}_{IP}(w_{IP}-w_{DP})\log f_\theta(\mathbf{x})\big)\\
&+(1-v)\big(w_{FN}z\log f_\theta(\mathbf{x})+
 w_{RN}(1-z)\log(1-f_\theta(\mathbf{x}))\big)
\Big]\,d\mathbf{x}.
\end{aligned}
\tag{15}
$$

约束为 $w_{IP}(\mathbf{x})=w_{RN}(\mathbf{x})=1+f_{dp}(\mathbf{x})$，以及 $w_{DP}(\mathbf{x})+w_{FN}(\mathbf{x})=1+f_{dp}(\mathbf{x})$。其中 $w_{IP},w_{DP},w_{FN},w_{RN}$ 是对应的权重，$\mathbb I_{IP}$ 是观测即时正例的指示变量。由于 DP 可以被观测到，我们在实验中设 $w_{DP}(\mathbf{x})=1$、$w_{FN}(\mathbf{x})=f_{dp}(\mathbf{x})$。证明详见附录。与标准交叉熵相比，这里引入了辅助任务 $f_{dp}(\mathbf{x})$，为不同样本类型构造权重，而非直接使用观测标签。

> **译注**　式（8）、式（15）和后文若干公式保留了原文的正号对数项。实际作为交叉熵最小化目标时，需对这类加权对数似然整体取负号，或等价地最大化对数似然。

#### 4.1.2 优化

接下来需要优化无偏损失函数。式（15）中的 $z$ 无法直接观测，因此我们引入一个辅助模型 $z(\mathbf{x})$ 进行两步优化，预测观测负例属于假负例的概率，将它的贡献拆为真负和假负两部分。

$$
\mathcal L_{\mathrm{neg}}
= z(\mathbf{x}) w_{FN} \log f_\theta(\mathbf{x})
 +(1-z(\mathbf{x}))w_{RN}\log\big(1-f_\theta(\mathbf{x})\big).
\tag{16}
$$

$$
z(\mathbf{x})=
\frac{p(y=1,d>w_o\mid\mathbf{x})}
{p(y=0\mid\mathbf{x})+p(y=1,d>w_o\mid\mathbf{x})}.
\tag{17}
$$

$z(\mathbf{x})$ 是假负例概率，即观测负例实际为正的概率。实际实现中，我们尝试了两种方式。

- $z_1(\mathbf{x})=1-f_{rn}(\mathbf{x})$。通过二分类模型 $f_{rn}$ 预测观测负例实际为真负的概率 [27]。训练时排除观察窗口内的即时正例，将负例标为 1，将随后获知的延迟正例标为 0。
- $z_2(\mathbf{x})=f_{dp}(\mathbf{x})/(f_{dp}(\mathbf{x})+1-f_\theta(\mathbf{x}))$。用 CVR 模型 $f_\theta$ 和延迟模型 $f_{dp}$ 间接估计假负例概率。训练 $f_{dp}$ 时，将延迟正例标为 1，其余样本标为 0。

### 4.2 双分布建模

尽管理论上无偏，DEFUSE 仍有潜在缺点。估计重要性权重 $w$ 和隐变量 $z(\mathbf{x})$，尤其是乘积 $z(\mathbf{x})w_{FN}$ 和 $(1-z(\mathbf{x}))w_{RN}$，可能带来较大方差。这通常会使模型收敛变慢，尤其在反馈稀疏时容易影响表现。因此，我们希望构建一个能直接充分利用观测样本的训练框架。

如前所述，我们将观察样本分为四类，其中 IP 和 DP 分别表示即时转化和延迟转化。我们采用多任务学习 [11, 15, 19, 26]，联合优化以下两个子任务。

1. **窗口内模型（Inw）**。预测观察窗口 $w_o$ 内的即时转化概率 $\mathcal F_{IP}(\mathbf{x})=p(y=1,d\le w_o\mid\mathbf{x})$。
2. **窗口外模型（Outw）**。预测 $w_o$ 以后的归因转化概率 $\mathcal F_{DP}(\mathbf{x})$。

总转化概率可写为

$$
p(y=1\mid\mathbf{x})=\mathcal F_{IP}(\mathbf{x})+\mathcal F_{DP}(\mathbf{x}).
\tag{18}
$$

![双分布模型架构以及两个任务的数据组成，窗口内外专家和共享专家经门控分别输出概率](Asymptotically%20Unbiased%20Estimation%20for%20Delayed%20Feedback%20Modeling%20via%20Label%20Correction_files/figure-3.png)

**图 3.** 双分布模型示意图。左侧为模型架构，其中 Inw Exp、Share Exp、Outw Exp 分别是窗口内、共享和窗口外的单层专家网络。右侧展示两个任务的标签构成。

如图 3(b) 所示，第一个任务使用无重复且标签准确的样本，因此 $\mathcal F_{IP}$ 可以直接在真实分布上进行无偏训练。第二个任务必须用有偏的观测分布训练，这个分布与 $w'_o=0$ 的 FNW [10] 相同。因此，我们将 DEFUSE 应用于 $\mathcal F_{DP}$，通过重要性采样得到无偏估计。类似式（15），可得

$$
\mathcal L_{IP}=\int p(\mathbf{x},y_{IP})
 \big[y_{IP}\log f_{IP}(\mathbf{x})
 +(1-y_{IP})\log(1-f_{IP}(\mathbf{x}))\big]\,d\mathbf{x}.
\tag{19}
$$

$$
\begin{aligned}
\mathcal L_{DP}=\int q(\mathbf{x},v_{DP})\Big[
 &v_{DP}w'_{DP}(\mathbf{x})\log f_{DP}(\mathbf{x})\\
 &+(1-v_{DP})w'_{FN}(\mathbf{x})z'(\mathbf{x})\log f_{DP}(\mathbf{x})\\
 &+(1-v_{DP})w'_{RN}(\mathbf{x})(1-z'(\mathbf{x}))
             \log(1-f_{DP}(\mathbf{x}))\Big]\,d\mathbf{x}.
\end{aligned}
\tag{20}
$$

其中 $w'_{DP}(\mathbf{x})+w'_{FN}(\mathbf{x})=1+f_{dp}(\mathbf{x})$，$w'_{RN}(\mathbf{x})=1+f_{dp}(\mathbf{x})$。$p(\mathbf{x},y_{IP})$ 和 $q(\mathbf{x},v_{DP})$ 分别表示两个子任务训练数据的分布，$w'_{DP}$、$w'_{FN}$、$w'_{RN}$ 是重要性权重，$z'(\mathbf{x})$ 为推断假负例的隐变量模型。最后，我们采用图 3(a) 中的多任务架构，通过优化联合损失来学习所需的 CVR 模型。

$$
\mathcal L=\mathcal L_{IP}+\mathcal L_{DP}.
\tag{21}
$$

这样，延迟反馈建模便被分为无偏的窗口内预测和基于重要性采样的窗口外预测。只有第二部分需要用重要性权重和隐变量 $z$ 训练，由此可以限制估计 $w$ 和 $z$ 的高方差带来的不利影响。

## 5 实验

本节先介绍实验设置，再在公开广告数据集和工业数据集上开展实验，以回答以下问题。

- **RQ1**　与已有先进方法相比，DEFUSE 在流式 CVR 预测任务上的表现如何？
- **RQ2**　采用不同的样本复制机制时，DEFUSE 表现如何？
- **RQ3**　隐变量估计、窗口长度和超参数等组件与设置，如何影响 DEFUSE 的结果？

### 5.1 数据集

我们在公开数据集和工业数据集上进行评估。处理后的数据统计见表 4。

- **Criteo** 是延迟反馈建模中被广泛研究的公开数据集 [2, 5, 10]。它采自 Criteo 连续 60 天的线上流量，归因窗口为 30 天。我们使用点击时间、支付时间（若存在）、所有经过哈希化的类别特征及连续特征进行训练和评估。由于 30 天的归因周期在工业线上广告中难以承受，我们另外构造了 Criteo-1d，将一天内转化的样本标为正。[Criteo 转化日志数据集](https://labs.criteo.com/2013/12/conversion-logs-dataset/)
- **淘宝数据集** 来自淘宝系统的每日点击与转化日志。该工业数据集涵盖近 4 亿用户与约 1,000 万个商品之间的约 52 亿次交互。实验设置 $w_a=1$ 天，以等待每条样本的真实标签。

**表 4.** Criteo 和淘宝数据集统计。

| 数据集 | 用户数 | 商品数 | 特征数 | 转化数 | 样本数 | 平均 CVR | 持续时间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Criteo | 未列出 | 5,443 | 17 | 3,619,801 | 15,898,883 | 0.2269 | 60 天 |
| 淘宝 | 3.82 亿 | 1,060 万 | 23 | 2.08 亿 | 52 亿 | 0.04005 | 21 天 |

#### 5.1.1 数据流

为模拟流式训练环境，我们将每个数据集分为两部分。第一部分打乱后用于预训练，以获得良好的模型初始化。为防止标签泄漏，我们沿用 [5] 的做法，将第一部分中转化落到第二部分时段的样本标为 0。在第二部分中，首次观测样本按点击时间排序，延迟到达的复制样本按转化时间排序，然后按小时切分数据。为模拟在线流式学习，用第 $t$ 个小时的数据训练，并在第 $t+1$ 个小时上测试。报告值为各小时指标的加权平均。

### 5.2 实验设置

#### 5.2.1 评估指标

我们采用三种常用指标评估流式 CVR 预测表现。

- **AUC** 是 ROC 曲线下面积，用于评价模型在转化和未转化样本之间的成对排序表现。
- **PR-AUC** 是精确率–召回率曲线下面积，在 CVR 预测的类别不平衡数据上比 AUC 更敏感。
- **NLL** 最初用于 DFM [2]，对 CVR 预测的绝对概率值比较敏感。在 CPA 模式下，预测概率直接用于计算一次展示的价值，因此十分重要。

为展示相对于预训练模型的改进，我们遵循 [5, 27]，同时计算 RI-AUC。

$$
\mathrm{RI\text{-}AUC}_{\mathrm{DEFUSE}}
=\frac{\mathrm{AUC}_{\mathrm{DEFUSE}}-\mathrm{AUC}_{\mathrm{Pre\text{-}trained}}}
{\mathrm{AUC}_{\mathrm{Oracle}}-\mathrm{AUC}_{\mathrm{Pre\text{-}trained}}}
\times100\%.
$$

它表示 DEFUSE 弥合了多少预训练模型与 Oracle 之间的 AUC 差距。越接近 100%，该方法表现越好。

#### 5.2.2 基线

我们将 DEFUSE 与下列方法比较。

- **Pre-trained**。只用第一部分数据训练的模型，随后不在数据流上继续更新。其他方法均在流式模拟中以该模型为初始模型进行微调。
- **Oracle**。用真实标签进行微调，作为延迟反馈建模的参考上限。
- **Vanilla**。在等待窗口结束后使用样本，无样本复制，采用标准交叉熵。
- **Vanilla-Win**。在带有等待窗口的数据流上训练，DP 在转化发生后带真实标签复制，重新送入训练流水线。
- **FNW [10]**。使用假负例加权损失，在预训练模型上微调。
- **FNC [10]**。使用假负例校准损失，在预训练模型上微调。
- **ES-DFM [27]**。与 Vanilla-Win 使用相同的数据流，另引入辅助任务并采用 ES-DFM 损失。
- **DEFER [5]**。在图 2 所示的 DEFER 数据流水线上，采用 DEFER 损失训练。

我们也尝试了 DFM [2]。它依赖较强的分布假设来估计延迟，在大规模工业数据集上，延迟反馈损失难以收敛。尽管 DFM 在 Criteo 上表现良好，本实验没有将它列为对比方法。

#### 5.2.3 参数设置

DEFUSE 采用 TensorFlow 实现。为了公平比较，我们对各模型的参数设置进行调优。所有模型的隐藏层尺寸统一为 $\{256,256,128\}$，每个隐藏层均使用 Leaky ReLU [16] 和 BatchNorm [7]，所有方法以 Adam [9] 优化。基本参数采用网格搜索，$L_2$ 正则化系数在 $\{0.0001,0.0005,0.001,0.01\}$ 中选择，学习率在 $\{0.0001,0.0005,0.001\}$ 中选择，或直接使用原论文 [10, 27] 报告的最优参数。我们还在 $\{0.25,0.5,1\}$ 小时中调整等待窗口。在线模型以同一个预训练模型初始化。

### 5.3 整体表现（RQ1）

在 Criteo 和淘宝数据集上，我们进行了 5 次随机运行，表 5 给出各方法的平均结果，最佳方法以粗体标示。

**表 5.** AUC、RI-AUC、PR-AUC 与 NLL 的总体比较。原文因篇幅限制且趋势相似，省略了 RI-PR-AUC 和 RI-NLL。粗体为原表标注的最佳可部署方法，Oracle 是使用真实标签的参照。

| 方法 | Criteo-30d AUC | RI-AUC | PR-AUC | NLL | Criteo-1d AUC | RI-AUC | PR-AUC | NLL | 淘宝 AUC | RI-AUC | PR-AUC | NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pre-trained | 0.8307 | 0% | 0.6251 | 0.4009 | 0.8285 | 0% | 0.5218 | 0.3001 | 0.8015 | 0% | 0.6074 | 0.1516 |
| Vanilla | 0.8098 | −108.29% | 0.5902 | 0.5453 | 0.8384 | 53.38% | 0.5408 | 0.3088 | 0.8047 | 32.65% | 0.6168 | 0.1504 |
| Vanilla-Win | 0.8375 | 35.23% | 0.6288 | 0.4055 | 0.8385 | 52.91% | 0.5408 | 0.3088 | 0.8059 | 44.90% | 0.6169 | 0.1495 |
| Oracle | 0.8500 | 100% | 0.6468 | 0.3869 | 0.8474 | 100% | 0.5519 | 0.2874 | 0.8113 | 100% | 0.6197 | 0.1470 |
| FNC | 0.8373 | 34.20% | 0.6222 | 0.4688 | 0.8343 | 30.69% | 0.4806 | 0.3145 | 0.8053 | 38.78% | 0.6150 | 0.1495 |
| FNW | 0.8376 | 35.75% | 0.6310 | 0.3971 | 0.8348 | 33.33% | 0.4982 | 0.3367 | 0.8054 | 39.80% | 0.6148 | 0.1497 |
| ES-DFM | 0.8396 | 46.11% | 0.6384 | 0.3947 | 0.8459 | 92.06% | 0.5492 | **0.2885** | 0.8066 | 52.04% | 0.6155 | 0.1494 |
| DEFER | 0.8382 | 38.86% | 0.6338 | 0.4800 | 0.8463 | 94.17% | 0.5490 | 0.3098 | 0.8065 | 51.02% | 0.6153 | 0.1529 |
| DEFUSE | **0.8408** | **52.33%** | **0.6400** | **0.3946** | 0.8465 | 95.24% | 0.5490 | 0.3086 | 0.8069 | 55.10% | 0.6177 | **0.1489** |
| Bi-DEFUSE | 0.8379 | 37.31% | 0.6301 | 0.3963 | **0.8467** | **96.30%** | **0.5499** | 0.3092 | **0.8080** | **66.33%** | **0.6185** | 0.1512 |

主要观察如下。

- 作者报告所提方法在所有数据集上都有明显改善。相对于最强基线，DEFUSE 或 Bi-DEFUSE 在 Criteo-30d、Criteo-1d 和淘宝数据集上的 RI-AUC 分别提高了 6.22、2.13 和 15.31 个百分点。已有方法在重要性采样时只区分观测正例和负例，我们将观测反馈细分为四类，并通过辅助任务从观测负例推断假负例。此外，从 RI-AUC 可见，在 Criteo-1d 上，所提方法进一步缩小了延迟反馈造成的差距。[30] 曾报告，离线 AUC 小幅提升可以带来线上 CTR 的明显变化。在我们的场景中，作者认为 CVR 预测的 AUC 即使提高 0.1%，对于线上也有实际价值。
- ES-DFM 和 DEFER 通常优于 FNW 和 FNC。这可归因于复制机制配合适当的 $w_o$，在标签准确性和样本新鲜度之间取得了较好的平衡。Vanilla-Win 与 Vanilla 的比较也体现了复制机制的重要性。
- 与预训练模型相比，几乎所有持续学习方法都取得了较好表现，验证了新鲜样本对 CVR 预测的价值。Vanilla 在 Criteo-30d 上表现不佳，在 Criteo-1d 上则有所改善，可能因为较长的 $w_a$ 使观测分布更明显地偏离真实分布。这也体现了在延迟反馈建模中利用所有转化、进行无偏估计的重要性。DEFER 和 ES-DFM 表现接近。原因之一可能是长归因窗口导致的分布偏差，例如 DEFER 会把 30 天前的真负例再送入训练流水线。

> **译注**　表 5 和表 6 保留原文公布的 RI-AUC。用表内 AUC 依公式复算，部分条目存在非舍入所能解释的差异。第 5.3 节淘宝的 15.31 个百分点对应与 DEFER 的比较；若按表 5 的最高基线 ES-DFM 计算，差距为 14.29 个百分点。

### 5.4 不同复制机制下的实验（RQ2）

DEFUSE 的无偏估计思路可以用于不同的复制机制。为进一步验证效果，我们在 Criteo 上分别使用 FNW、ES-DFM 和 DEFER 的训练流水线。表 6 给出 AUC 和 RI-AUC。总体上，在三种复制流水线上，通过标签校正并对四种反馈加权，均带来了表现改善。

**表 6.** DEFUSE 在 Criteo 不同样本复制机制下的表现。

| 方法 | Criteo-30d AUC | Criteo-30d RI-AUC | Criteo-1d AUC | Criteo-1d RI-AUC |
| --- | ---: | ---: | ---: | ---: |
| FNW | 0.8376 | 35.75% | 0.8348 | 33.33% |
| FNW+DEFUSE | 0.8393 | 44.60% | 0.8351 | 34.92% |
| ES-DFM | 0.8396 | 46.11% | 0.8459 | 92.06% |
| ES-DFM+DEFUSE | 0.8408 | 52.33% | 0.8465 | 95.24% |
| DEFER | 0.8382 | 38.86% | 0.8463 | 94.17% |
| DEFER+DEFUSE | 0.8387 | 41.45% | 0.8466 | 95.77% |

### 5.5 DEFUSE 的消融研究（RQ3）

我们通过消融实验验证 DEFUSE 部分设计的合理性和有效性。具体包括不同的 $z$ 估计方式如何影响表现、Bi-DEFUSE 各组成部分的贡献，以及归因窗口 $w_a$ 的长度有何影响。

#### 5.5.1 隐变量 $z(\mathbf{x})$ 的估计方式

为识别假负例，我们引入隐变量 $z$，并使用额外的辅助模型 $z(\mathbf{x})$ 从观测负例中预测 FN。如第 4.1.2 节所述，我们尝试了两种建模方式。为了解两步优化的表现上限，我们还评估了直接使用 $z_{\mathrm{oracle}}\in\{0,1\}$、即已知 $z$ 的真实标签时 DEFUSE 的理想表现。见表 7。

**表 7.** Criteo 上不同隐变量推断方法对 AUC 和 RI-AUC 的影响。

| 方法 | Criteo-30d AUC | Criteo-30d RI-AUC | Criteo-1d AUC | Criteo-1d RI-AUC |
| --- | ---: | ---: | ---: | ---: |
| DEFUSE+$z_1$ | 0.8408 | 52.33% | 0.8465 | 96.30% |
| DEFUSE+$z_2$ | 0.8405 | 50.78% | 0.8464 | 94.71% |
| DEFUSE+$z_{\mathrm{oracle}}$ | 0.8426 | 61.66% | 0.8468 | 96.83% |

- DEFUSE+$z_1$ 始终优于 DEFUSE+$z_2$。作者将改善归因于缓解了 $z(\mathbf{x})$ 的高方差。$z_2(\mathbf{x})$ 的计算涉及两个独立模型输出构成的比值，可能使估计不稳定并影响表现。
- DEFUSE+$z_{\mathrm{oracle}}$ 一直表现最好，说明改进 $z(\mathbf{x})$ 的预测有望进一步提高无偏估计的效果。
- Criteo-1d 上 $z_1$ 与 $z_{\mathrm{oracle}}$ 的差距小于 Criteo-30d。作者认为原因在于归因窗口较短时假负例占比更小，因而更容易估计 $z(\mathbf{x})$。

> **译注**　表 7 的 Criteo-1d 上，DEFUSE+$z_1$ 的 AUC 0.8465 对应 RI-AUC 96.30%。表 5 和表 6 中相同的 AUC 0.8465 对应 RI-AUC 95.24%。各表均照录原文。

#### 5.5.2 Bi-DEFUSE 各组件的贡献

为进一步理解 Bi-DEFUSE，我们评估了三个版本。第一是图 3(a) 的完整 Bi-DEFUSE。第二用 MLP 替换门控、专家和输出头，记为 w/o IOGate。第三完全关闭共享网络，以两个独立模型分别估计窗口内和窗口外的 CVR，记为 ind。图 4 的结果如下。

![Criteo-30d 和 Criteo-1d 上，Bi-DEFUSE、移除门控版和独立模型的 AUC 与 PR-AUC 柱状图](Asymptotically%20Unbiased%20Estimation%20for%20Delayed%20Feedback%20Modeling%20via%20Label%20Correction_files/figure-4.png)

**图 4.** Bi-DEFUSE 的消融实验。

- 移除多门控混合专家（MMoE）的门控和专家后，表现下降。完整的 Bi-DEFUSE 始终优于 w/o IOGate。
- ind 一直占优，表明 IP 和 DP 的分布可能差异很大。分别建模能避免共享模型同时预测 IP 和长延迟 DP 时的任务冲突。但在工业环境中，ind 会使计算和存储开销翻倍，难以落地。
- 在 Criteo-1d 上，Bi-DEFUSE 仍能达到与 ind 接近的表现。原因可能是较小的 $w_a$ 提高了 IP 在转化样本中的比例，使无偏的 IP 估计更有决定性，同时减小了 IP 和 DP 的差异，使共享网络更可行。

#### 5.5.3 不同归因窗口下 Bi-DEFUSE 的表现

表 5 表明，$w_a$ 较大时，Bi-DEFUSE 的表现可能下降。为进一步研究归因窗口的影响，我们在 Criteo 上比较 DEFUSE 和 Bi-DEFUSE，取 $w_a\in\{1,3,7,14,30\}$ 天。因为 DEFUSE 已持续优于对比基线，这里只评估这两种方法。图 5 的结果表明，在较短 $w_a$（例如不超过 7 天）下，Bi-DEFUSE 在 AUC 和 PR-AUC 上有更好的表现。作者认为，较小的 $w_a$ 既提高了无偏 IP 预测的重要性，也减小了估计 $z(\mathbf{x})$ 和预测 DP 的难度，从而放大了 Bi-DEFUSE 的优势。

![DEFUSE 和 Bi-DEFUSE 随 1、3、7、14、30 天归因窗口变化的 AUC 与 PR-AUC](Asymptotically%20Unbiased%20Estimation%20for%20Delayed%20Feedback%20Modeling%20via%20Label%20Correction_files/figure-5.png)

**图 5.** 不同归因窗口 $w_a$ 的影响。

### 5.6 线上评估

我们在实际线上场景中开展 A/B 测试，评估所提 Bi-DEFUSE 框架。观察窗口设为 30 分钟，归因窗口设为 1 天，观察到 CVR 稳定提升 **2.28%**。这与离线流式实验的结果一致，验证了 DEFUSE 在工业系统中的有效性。

## 6 结论

本文提出一种用于流式 CVR 预测的渐近无偏估计方法，通过对四类观测样本分别加权来处理延迟反馈。我们设计了新的两步优化方法 DEFUSE，先推断观测负例中的假负例概率，再校正各类观测样本的重要性权重。为了充分利用标签准确的即时正例，我们进一步提出了双分布建模框架。实验表明，DEFUSE 和 Bi-DEFUSE 的表现优于有竞争力的对比方法。

## 参考文献

[1] Christopher M Bishop. 2006. Pattern recognition. Machine learning 128, 9 (2006).

[2] Olivier Chapelle. 2014. Modeling delayed feedback in display advertising. In The 20th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, KDD ’14, New York, NY, USA - August 24 - 27, 2014, Sofus A. Macskassy, Claudia Perlich, Jure Leskovec, Wei Wang, and Rayid Ghani (Eds.). ACM, 1097–1105. https://doi.org/10.1145/2623330.2623634

[3] David S Evans. 2009. The online advertising industry: Economics, evolution, and privacy. Journal of economic perspectives 23, 3 (2009), 37–60.

[4] Avi Goldfarb and Catherine Tucker. 2011. Online display advertising: Targeting and obtrusiveness. Marketing Science 30, 3 (2011), 389–404.

[5] Siyu Gu, Xiang-Rong Sheng, Ying Fan, Guorui Zhou, and Xiaoqiang Zhu. 2021. Real Negatives Matter: Continuous Training with Real Negatives for Delayed Feedback Modeling. In KDD ’21: The 27th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, Virtual Event, Singapore, August 14-18, 2021, Feida Zhu, Beng Chin Ooi, and Chunyan Miao (Eds.). ACM, 2890–2898. https://doi.org/10.1145/3447548.3467086

[6] Amélie Héliou, Panayotis Mertikopoulos, and Zhengyuan Zhou. 2020. Gradient-free Online Learning in Games with Delayed Rewards. In ICML’20: The 37th International Conference on Machine Learning.

[7] Sergey Ioffe and Christian Szegedy. 2015. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. In Proceedings of the 32nd International Conference on Machine Learning, ICML 2015, Lille, France, 6-11 July 2015 (JMLR Workshop and Conference Proceedings, Vol. 37), Francis R. Bach and David M. Blei (Eds.). JMLR.org, 448–456. http://proceedings.mlr.press/v37/ioffe15.html

[8] Pooria Joulani, Andras Gyorgy, and Csaba Szepesvári. 2013. Online learning under delayed feedback. In International Conference on Machine Learning. PMLR, 1453–1461.

[9] Diederik P. Kingma and Jimmy Ba. 2015. Adam: A Method for Stochastic Optimization. In 3rd International Conference on Learning Representations, ICLR 2015, San Diego, CA, USA, May 7-9, 2015, Conference Track Proceedings, Yoshua Bengio and Yann LeCun (Eds.). http://arxiv.org/abs/1412.6980

[10] Sofia Ira Ktena, Alykhan Tejani, Lucas Theis, Pranay Kumar Myana, Deepak Dilipkumar, Ferenc Huszár, Steven Yoo, and Wenzhe Shi. 2019. Addressing delayed feedback for continuous training with neural networks in CTR prediction. In Proceedings of the 13th ACM Conference on Recommender Systems, RecSys 2019, Copenhagen, Denmark, September 16-20, 2019, Toine Bogers, Alan Said, Peter Brusilovsky, and Domonkos Tikk (Eds.). ACM, 187–195. https://doi.org/10.1145/3298689.3347002

[11] Kuang-chih Lee, Burkay Orten, Ali Dasdan, and Wentong Li. 2012. Estimating conversion rate in display advertising from past erformance data. In The 18th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, KDD ’12, Beijing, China, August 12-16, 2012, Qiang Yang, Deepak Agarwal, and Jian Pei (Eds.). ACM, 768–776. https://doi.org/10.1145/2339530.2339651

[12] Kuang-chih Lee, Burkay Orten, Ali Dasdan, and Wentong Li. 2012. Estimating conversion rate in display advertising from past erformance data. In Proceedings of the 18th ACM SIGKDD international conference on Knowledge discovery and data mining. 768–776.

[13] Xun Liu, Wei Xue, Lei Xiao, and Bo Zhang. 2017. PBODL : Parallel Bayesian Online Deep Learning for Click-Through Rate Prediction in Tencent Advertising System. CoRR abs/1707.00802 (2017). arXiv:1707.00802 http://arxiv.org/abs/1707.00802

[14] Quan Lu, Shengjun Pan, Liang Wang, Junwei Pan, Fengdan Wan, and Hongxia Yang. 2017. A practical framework of conversion rate prediction for online display advertising. In Proceedings of the ADKDD’17. 1–9.

[15] Jiaqi Ma, Zhe Zhao, Xinyang Yi, Jilin Chen, Lichan Hong, and Ed H. Chi. 2018. Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining, KDD 2018, London, UK, August 19-23, 2018, Yike Guo and Faisal Farooq (Eds.). ACM, 1930–1939. https://doi.org/10.1145/3219819.3220007

[16] Andrew L Maas, Awni Y Hannun, Andrew Y Ng, et al. 2013. Rectifier nonlinearities improve neural network acoustic models. In Proc. icml, Vol. 30. Citeseer, 3.

[17] Travis Mandel, Yun-En Liu, Emma Brunskill, and Zoran Popović. 2015. The queue method: Handling delay, heuristics, prior data, and evaluation in bandits. In Twenty-Ninth AAAI Conference on Artificial Intelligence.

[18] Taesup Moon, Lihong Li, Wei Chu, Ciya Liao, Zhaohui Zheng, and Yi Chang. 2010. Online learning for recency search ranking using real-time user feedback. In Proceedings of the 19th ACM Conference on Information and Knowledge Management, CIKM 2010, Toronto, Ontario, Canada, October 26-30, 2010, Jimmy Huang, Nick Koudas, Gareth J. F. Jones, Xindong Wu, Kevyn Collins-Thompson, and Aijun An (Eds.). ACM, 1501–1504. https://doi.org/10.1145/1871437.1871657

[19] Junwei Pan, Yizhi Mao, Alfonso Lobos Ruiz, Yu Sun, and Aaron Flores. 2019. Predicting Different Types of Conversions with Multi-Task Learning in Online Advertising. In Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining, KDD 2019, Anchorage, AK, USA, August 4-8, 2019, Ankur Teredesai, Vipin Kumar, Ying Li, Rómer Rosales, Evimaria Terzi, and George Karypis (Eds.). ACM, 2689–2697. https://doi.org/10.1145/3292500.3330783

[20] Ciara Pike-Burke, Shipra Agrawal, Csaba Szepesvari, and Steffen Grunewalder. 2018. Bandits with delayed, aggregated anonymous feedback. In International Conference on Machine Learning. PMLR, 4105–4113.

[21] Doyen Sahoo, Quang Pham, Jing Lu, and Steven C. H. Hoi. 2018. Online Deep Learning: Learning Deep Neural Networks on the Fly. In Proceedings of the Twenty-Seventh International Joint Conference on Artificial Intelligence, IJCAI 2018, July 13-19, 2018, Stockholm, Sweden, Jérôme Lang (Ed.). ijcai.org, 2660–2666. https://doi.org/10.24963/ijcai.2018/369

[22] Linqi Song, Cem Tekin, and Mihaela van der Schaar. 2016. Online Learning in Large-Scale Contextual Recommender Systems. IEEE Trans. Serv. Comput. 9, 3 (2016), 433–445. https://doi.org/10.1109/TSC.2014.2365795

[23] Yumin Su, Liang Zhang, Quanyu Dai, Bo Zhang, Jinyao Yan, Dan Wang, Yongjun Bao, Sulong Xu, Yang He, and Weipeng Yan. 2020. An Attention-based Model for Conversion Rate Prediction with Delayed Feedback via Post-click Calibration. In Proceedings of the Twenty-Ninth International Joint Conference on Artificial Intelligence, IJCAI 2020, Christian Bessiere (Ed.). ijcai.org, 3522–3528. https://doi.org/10.24963/ijcai.2020/487

[24] Claire Vernade, Olivier Cappé, and Vianney Perchet. 2017. Stochastic bandit models for delayed conversions. arXiv preprint arXiv:1706.09186 (2017).

[25] Yanshi Wang, Jie Zhang, Qing Da, and Anxiang Zeng. 2020. Delayed Feedback Modeling for the Entire Space Conversion Rate Prediction. CoRR abs/2011.11826 (2020). arXiv:2011.11826 https://arxiv.org/abs/2011.11826

[26] Zhuojian Xiao, Yunjiang Jiang, Guoyu Tang, Lin Liu, Sulong Xu, Yun Xiao, and Weipeng Yan. 2021. Adversarial Mixture Of Experts with Category Hierarchy Soft Constraint. In 37th IEEE International Conference on Data Engineering, ICDE 2021, Chania, Greece, April 19-22, 2021. IEEE, 2453–2463. https://doi.org/10.1109/ICDE51399.2021.00278

[27] Jia-Qi Yang, Xiang Li, Shuguang Han, Tao Zhuang, De-Chuan Zhan, Xiaoyi Zeng, and Bin Tong. 2021. Capturing Delayed Feedback in Conversion Rate Prediction via Elapsed-Time Sampling. In Thirty-Fifth AAAI Conference on Artificial Intelligence, AAAI 2021. AAAI Press, 4582–4589. https://ojs.aaai.org/index.php/AAAI/article/view/16587

[28] Shota Yasui, Gota Morishita, Komei Fujita, and Masashi Shibata. 2020. A Feedback Shift Correction in Predicting Conversion Rates under Delayed Feedback. In WWW ’20: The Web Conference 2020, Taipei, Taiwan, April 20-24, 2020, Yennun Huang, Irwin King, Tie-Yan Liu, and Maarten van Steen (Eds.). ACM / IW3C2, 2740–2746. https://doi.org/10.1145/3366423.3380032

[29] Yuya Yoshikawa and Yusaku Imai. 2018. A Nonparametric Delayed Feedback Model for Conversion Rate Prediction. CoRR abs/1802.00255 (2018). arXiv:1802.00255 http://arxiv.org/abs/1802.00255

[30] Guorui Zhou, Xiaoqiang Zhu, Chenru Song, Ying Fan, Han Zhu, Xiao Ma, Yanghui Yan, Junqi Jin, Han Li, and Kun Gai. 2018. Deep interest network for click-through rate prediction. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. 1059–1068.

## 附录 A

### A.1 式（15）的详细证明及权重推导

我们先给出 $\mathcal L_{\mathrm{ub}}$ 的等价形式，再详细推导 $w_i(\mathbf{x},y)$，其中 $i\in\{IP,FN,RN,DP\}$。

#### A.1.1 $\mathcal L_{\mathrm{ub}}$ 的证明

令 $v$ 为观测标签，$v_{IP}$、$v_{DP}$ 分别为即时正例和延迟正例的指示变量。将 $\mathcal L_{\mathrm{ub}}$ 的最小化写为

$$
\begin{aligned}
\min_\theta\mathcal L_{\mathrm{ub}}
=\min_\theta\int q(\mathbf{x})\Big[
 &v_{IP} w_{IP}(\mathbf{x},y)\log f_\theta(\mathbf{x})\\
 &+v_{IP}w_{IP}(\mathbf{x},y)\log p(d\le w_o)\\
 &+\big(v_{DP}w_{DP}(\mathbf{x},y)+z(1-v)w_{FN}(\mathbf{x},y)\big)\log f_\theta(\mathbf{x})\\
 &+\big(v_{DP}w_{DP}(\mathbf{x},y)+z(1-v)w_{FN}(\mathbf{x},y)\big)\log p(d>w_o)\\
 &+(1-v)(1-z)w_{RN}(\mathbf{x},y)\log(1-f_\theta(\mathbf{x}))
 \Big]\,d\mathbf{x}.
\end{aligned}
\tag{22}
$$

其中 $z$ 为隐变量。$\log p(d\le w_o)$ 和 $\log p(d>w_o)$ 两项与 $\mathcal L_{\mathrm{ub}}$ 对 $f_\theta$ 的求导无关，因此可以得到以下等价形式。

$$
\begin{aligned}
\min_\theta\mathcal L_{\mathrm{ub}}\ \Longleftrightarrow\
\min_\theta\int q(\mathbf{x})\Big[
 &v_{IP} w_{IP}(\mathbf{x},y)\log f_\theta(\mathbf{x})\\
 &+\big(v_{DP}w_{DP}(\mathbf{x},y)+z(1-v)w_{FN}(\mathbf{x},y)\big)\log f_\theta(\mathbf{x})\\
 &+(1-v)(1-z)w_{RN}(\mathbf{x},y)\log(1-f_\theta(\mathbf{x}))\Big]\,d\mathbf{x}\\
=\min_\theta\int q(\mathbf{x})\Big[
 &v\big(w_{DP}\log f_\theta(\mathbf{x})+\mathbb I_{IP}(w_{IP}-w_{DP})\log f_\theta(\mathbf{x})\big)\\
 &+(1-v)\big(w_{FN}z\log f_\theta(\mathbf{x})+
  w_{RN}(1-z)\log(1-f_\theta(\mathbf{x}))\big)
 \Big]\,d\mathbf{x}.
\end{aligned}
\tag{23}
$$

为保证无偏估计，我们需要式（14）的 $\mathcal L_{\mathrm{ub}}$ 等于式（1）的 $\mathcal L_{\mathrm{ideal}}$，即

$$
\begin{aligned}
&\int q(\mathbf{x})\Bigg[\sum_{v_i}q(v_i\mid\mathbf{x})\,
w_i\big(\mathbf{x},y(v_i,d)\big)\,\ell\big(\mathbf{x},y(v_i,d);f_\theta(\mathbf{x})\big)\Bigg]\,d\mathbf{x}\\
&=\int p(\mathbf{x})\Bigg[\sum_{y(v_i,d)} p(y(v_i,d)\mid\mathbf{x})\,
 \ell\big(\mathbf{x},y(v_i,d);f_\theta(\mathbf{x})\big)\Bigg]\,d\mathbf{x}.
\end{aligned}
\tag{24}
$$

左侧可以写成如下离散求和。

$$
\begin{aligned}
\mathcal L_{\mathrm{left}}=\sum\Big[
 &v_{IP}w_{IP}(\mathbf{x},y)\log\big(f_\theta(\mathbf{x})p(d\le w_o\mid\mathbf{x},y=1)\big)\\
 &+\big(v_{DP}w_{DP}(\mathbf{x},y)+z(\mathbf{x})(1-v)w_{FN}(\mathbf{x},y)\big)\ell_{DP}(\mathbf{x},y)\\
 &+(1-v)(1-z(\mathbf{x}))w_{RN}(\mathbf{x},y)\log(1-f_\theta(\mathbf{x}))\Big].
\end{aligned}
\tag{25}
$$

这里 $\ell_{DP}(\mathbf{x},y)=\log\big(f_\theta(\mathbf{x})p(d>w_o\mid\mathbf{x},y=1)\big)$，$z(\mathbf{x})$ 为假负例概率。类似地，右侧可写成

$$
\begin{aligned}
\mathcal L_{\mathrm{right}}=\sum\Big[
 &y_{IP}\log\big(f_\theta(\mathbf{x})p(d<w_o\mid\mathbf{x},y=1)\big)\\
 &+y_{DP}\log\big(f_\theta(\mathbf{x})p(d>w_o\mid\mathbf{x},y=1)\big)\\
 &+(1-y)\log(1-f_\theta(\mathbf{x}))\Big].
\end{aligned}
\tag{26}
$$

以式（25）与式（26）的中间项为例，无偏估计要求两边关于延迟正例的加权损失相等，即

$$
\begin{aligned}
&\sum \big(v_{DP}w_{DP}(\mathbf{x},y)+z(\mathbf{x})(1-v)w_{FN}(\mathbf{x},y)\big)\ell_{DP}(\mathbf{x},y)\\
&=\sum y_{DP}\log\big(f_\theta(\mathbf{x})p(d>w_o\mid\mathbf{x},y=1)\big).
\end{aligned}
$$

也可以按原文写出逐点的系数等式。

$$
v_{DP}(\mathbf{x})w_{DP}(\mathbf{x},y)
+z(\mathbf{x})(1-v)w_{FN}(\mathbf{x},y)
=y_{DP}(\mathbf{x}),\qquad \forall\mathbf{x}.
\tag{27}
$$

为求权重，进一步将式（27）写成期望形式。

$$
\mathbb E_q\big[v_{DP}w_{DP}(\mathbf{x},y)+z(1-v)w_{FN}(\mathbf{x},y)\big]
=\mathbb E_p[y_{DP}].
\tag{28}
$$

原文在给定 $\mathbf{x}$ 时采用以下期望量。

$$
\mathbb E_q[v_{DP}](\mathbf{x})=\frac{f_{dp}(\mathbf{x})}{1+f_{dp}(\mathbf{x})}.
\tag{29}
$$

$$
\mathbb E_q[z](\mathbf{x})=\frac{f_{dp}(\mathbf{x})}{1-p_{\mathrm{win}}(\mathbf{x})}.
\tag{30}
$$

$$
\mathbb E_p[y_{DP}](\mathbf{x})=f_{dp}(\mathbf{x}).
\tag{31}
$$

$$
\mathbb E_q[1-v](\mathbf{x})
=\mathbb E_q[1-(v_{IP}+v_{DP})](\mathbf{x})
=\frac{1-p_{\mathrm{win}}(\mathbf{x})}{1+f_{dp}(\mathbf{x})}.
\tag{32}
$$

其中 $p_{\mathrm{win}}(\mathbf{x})=p(y=1\mid\mathbf{x})p(d<w_o\mid\mathbf{x},y=1)$。数字广告通常有充裕的样本。在数据充足时，可以作如下渐近无偏估计。

$$
\begin{aligned}
 &\frac{f_{dp}(\mathbf{x})}{1+f_{dp}(\mathbf{x})}w_{DP}(\mathbf{x},y)\\
 &+\frac{f_{dp}(\mathbf{x})}{1-p_{\mathrm{win}}(\mathbf{x})}
 \frac{1-p_{\mathrm{win}}(\mathbf{x})}{1+f_{dp}(\mathbf{x})}w_{FN}(\mathbf{x},y)
 \longrightarrow f_{dp}(\mathbf{x}).
\end{aligned}
\tag{33}
$$

由此得到 $w_{DP}(\mathbf{x},y)+w_{FN}(\mathbf{x},y)=1+f_{dp}(\mathbf{x})$。同理可推得 $w_{IP}(\mathbf{x},y)=w_{RN}(\mathbf{x},y)=1+f_{dp}(\mathbf{x})$。

> **译注**　将式（30）与式（32）相乘时，$z$ 的概率口径为给定 $v=0$ 时的假负例比例，即可用条件期望 $\mathbb E_q[z(1-v)\mid\mathbf{x}]=q(v=0\mid\mathbf{x})\,\mathbb E_q[z\mid\mathbf{x},v=0]$ 表达。约束针对期望中的样本质量，不能要求每条观测记录都与其真实点击一一相等。

### A.2 其他复制机制下的无偏估计

下面给出其他复制机制（FNW+DEFUSE、DEFER+DEFUSE）的无偏估计。由于推导过程相似，直接列出损失形式。

#### A.2.1 FNW 复制机制下的 $\mathcal L_{\mathrm{ub}}$

在 FNW 的复制机制中，$w_o=0$，因此可将观测样本划分为 DP、FN 和 RN。无偏损失写为

$$
\begin{aligned}
\min_\theta\mathcal L_{\mathrm{ub}}\ \Longleftrightarrow\
\min_\theta\int q(\mathbf{x})\Big[
 &v w_{DP}(\mathbf{x},y)\log f_\theta(\mathbf{x})\\
 &+z(1-v)w_{FN}(\mathbf{x},y)\log f_\theta(\mathbf{x})\\
 &+(1-v)(1-z)w_{RN}(\mathbf{x},y)\log(1-f_\theta(\mathbf{x}))
 \Big]\,d\mathbf{x}.
\end{aligned}
\tag{34}
$$

约束为 $w_{RN}(\mathbf{x},y)=1+f_{dp\text{-}fnw}(\mathbf{x})$，以及 $w_{DP}(\mathbf{x},y)+w_{FN}(\mathbf{x},y)=1+f_{dp\text{-}fnw}(\mathbf{x})$。其中 $f_{dp\text{-}fnw}=f_\theta$，表示观测负例属于假负例的概率。因为 DP 可以观测，实验中设 $w_{DP}(\mathbf{x},y)=1$，此时假负例权重 $w_{FN}(\mathbf{x},y)$ 化为 $f_\theta$。

#### A.2.2 DEFER 复制机制下的 $\mathcal L_{\mathrm{ub}}$

DEFER 与 ES-DFM+DEFUSE 的无偏损失形式相同，两者都有观察窗口 $w_o$ 和归因窗口 $w_a$。主要差异在于 DEFER 的真负例复制方式，这会改变重要性权重的估计形式。

$$
\begin{aligned}
\min_\theta\mathcal L_{\mathrm{ub}}\ \Longleftrightarrow\
\min_\theta\int q(\mathbf{x})\Big[
 &v_{IP}w_{IP}(\mathbf{x},y)\log f_\theta(\mathbf{x})\\
 &+\big(v_{DP}w_{DP}(\mathbf{x},y)+z(1-v)w_{FN}(\mathbf{x},y)\big)\log f_\theta(\mathbf{x})\\
 &+(1-v)(1-z)w_{RN}(\mathbf{x},y)\log(1-f_\theta(\mathbf{x}))
 \Big]\,d\mathbf{x}.
\end{aligned}
\tag{35}
$$

约束为 $w_{IP}(\mathbf{x},y)=w_{RN}(\mathbf{x})=2$，以及 $w_{DP}(\mathbf{x},y)+w_{FN}(\mathbf{x})=2$。IP 和 RN 的权重都翻倍。此外，由于 DP 样本和 FN 样本的特征分布相同，实验中设 $w_{DP}(\mathbf{x},y)=w_{FN}(\mathbf{x},y)=1$。
