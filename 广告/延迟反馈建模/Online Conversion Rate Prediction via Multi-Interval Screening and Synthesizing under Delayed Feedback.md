# 延迟反馈下基于多区间筛选与综合的在线转化率预测

*Online Conversion Rate Prediction via Multi-Interval Screening and Synthesizing under Delayed Feedback*

**作者**　Qiming Liu、Xiang Ao（通信作者）、Yuyao Guo、Qing He（通信作者）。机构为中国科学院计算技术研究所智能信息处理重点实验室、中国科学院大学及中国科学院苏州智能计算技术研究院。

**出处**　AAAI-24，第 8796–8804 页。原文版权 © 2024 Association for the Advancement of Artificial Intelligence。

## 摘要

按行动付费（CPA）要求实时预测转化率（CVR）。大量样本的真实标签在长延迟后才可用，导致观测训练数据偏离真实分布，损害模型表现。已有研究表明，结合不同标签等待窗口的模型有益，但仍缺少公认的聚合框架。本文提出多区间筛选与综合模型 MISS。先用多输出头在不同窗口内获得准确且有差异的估计，再用轻量综合模型与组装式训练流水线挖掘各头的知识和关系，产生可靠预测。两个真实广告数据集的实验验证了该方法。

## 引言

广告主在实时竞价平台通过按点击付费（CPC）或按行动付费（CPA）等方式购买广告（Guo et al. 2023; Hojjat et al. 2017; Zhang, Yuan, and Wang 2014; Liu et al. 2023）。CPA 允许对购买、注册等指定转化出价，和实际回报紧密相关，也更能抵御某些欺诈（Chapelle, Manavoglu, and Rosales 2014; Goldfarb and Tucker 2011）。广告平台因此需要精确的 CVR。线上系统还需采用流式服务，持续预测并吸收最新数据（He et al. 2016; Guo et al. 2022）。

但用户点击广告后，转化反馈可能晚几秒到几天到达。如图 1，Criteo 只有约 60% 的转化在点击后第一天发生，最长延迟达 30 天。等待 30 天会使上线模型用上过时数据。较短等待窗口则会把暂未转化、可能稍后转化的点击标成假负例，损害标签准确性。

![Criteo 逐日及累计转化延迟分布](Online%20Conversion%20Rate%20Prediction%20via%20Multi-Interval%20Screening%20and%20Synthesizing%20under%20Delayed%20Feedback_files/figure-1.png)

**图 1.** Criteo 的转化延迟分布。柱表示各区间占比，曲线为累计占比。

早期方法联合训练延迟模型和 CVR 模型（Chapelle 2014; Yoshikawa and Imai 2018），需大量离线数据，不适合流式部署。常见在线方案选择一个等待窗口（Yang et al. 2021），平衡数据新鲜度与标签准确性。有些方法使用零或一个短窗口，采用重要性采样（Bottou et al. 2013）降低假负例的影响，但仍面临非随机缺失与观测数据偏差（Chen et al. 2022; Gao and Yang 2022）。

延迟给样本带来等待时长这一维度。只选一个窗口会遗漏其余观测视角。近来的多任务方法将转化按延迟分桶分别建模（Gao and Yang 2022; Wang et al. 2020）。一些方法预测不同窗口的 CVR，再借助条件概率更新最终估计（Gu et al. 2021; Hou et al. 2021）。不同窗口代表新鲜度和准确性的不同权衡，因此适合做集成。Li 等人（2021）提出按目标聚合，但融合框架和策略仍无共识。

本文提出 MISS。多头筛选模型为不同窗口设置独立优化任务，以全局正例加权提升各头准确性并保留差异。轻量综合模型对各头预测作归一化，再学习它们之间的关系并输出动态权重。综合模型在最新真阳性与已确认真负例拼成的流水线上训练，在保持新鲜度的同时逼近理想分布。两个公开基准的实验表明 MISS 优于已有模型，尤其是此前的多任务方法。

本文的主要贡献是论证联合观察多个期限的价值，提出在保留各头区别的同时减小估计偏差的通用聚合框架，并通过真实 CVR 数据的实验验证效果。

## 相关工作

### 延迟反馈模型

转化建模在广告中具有较高价值（Badanidiyuru et al. 2021; Choi et al. 2020; Lee et al. 2012）。DFM 在指数延迟假设下联合估计 CVR 与延迟时间（Chapelle 2014）。NoDeF 放弃具体参数分布假设（Yoshikawa and Imai 2018）。近期的 GDFM 等方法考虑特定场景下的用户行为、借助辅助序列训练（Yang and Zhan 2022; Su et al. 2021）。多任务模型按延迟分桶（Gao and Yang 2022; Hou et al. 2021; Huangfu et al. 2022; Wang et al. 2020）。FTP 从不同延迟状态学习多头，再模仿理想教师进行聚合（Li et al. 2021）。MISS 则通过综合模型进一步利用各头对应流水线的特点。

由于能够从有偏观测推断真实分布，无偏估计在流式 CVR 中受到重视（Gu et al. 2021; Ktena et al. 2019; Yasui et al. 2020）。FNW 起初将所有新样本记为负，正反馈到来时复制改标。ES-DFM 先等待一个窗口，只补发窗口外转化的正例。DEFUSE 将观测反馈细分为四类，分别赋权。已有权重方法通常着眼于设计采样方案，并引入模型为每个样本精确估权；MISS 以简单的全局办法减轻偏差。

## 预备知识

### 数据流水线

在时刻 $\tau$，定义理想真实标签数据集为

$$
\widehat{\mathcal D}_\tau=\{(c_i,v_i,x_i,\hat y_i)\}_{i=1}^{N_\tau}.
\tag{1}
$$

$c_i$ 为点击时点，$v_i$ 为转化时点，$x_i$ 为特征，$\hat y_i\in\{0,1\}$ 为最终标签。样本点击均早于 $\tau$。永不转化的样本取 $v_i=\infty$，只将最大归因时间 $d_{\max}$ 内的转化视为有效。

$$
\hat y_i=
\begin{cases}
1,&v_i\le c_i+d_{\max},\\
0,&v_i>c_i+d_{\max}.
\end{cases}
\tag{2}
$$

在线模型若等足 $d_{\max}$，数据过时严重。常用较短窗口 $d<d_{\max}$。只使用在 $\tau-d$ 前已点击的样本，则这些样本的窗口标签都可确定。

$$
\mathcal D_{\tau,d}=\left.\{(c_i,v_i,x_i,y_i)\}_{i=1}^{N_\tau}\right|_{c_i<\tau-d}
=\{(c_i,v_i,x_i,y_i)\}_{i=1}^{N_{\tau-d}}.
\tag{3}
$$

$$
y_i=
\begin{cases}
1,&v_i\le c_i+d,\\
0,&v_i>c_i+d.
\end{cases}
\tag{4}
$$

时刻 $\tau$ 的已确认正负样本分别为

$$
\mathcal P_\tau=\left.\widehat{\mathcal D}_\tau\right|_{v_i\le\tau},
\tag{5}
$$

$$
\mathcal N_\tau=\left.(\widehat{\mathcal D}_\tau\setminus\mathcal P_\tau)\right|_{c_i\le\tau-d_{\max}}.
\tag{6}
$$

真负例必须等待整个归因窗口。某些已确认正例的延迟大于 $d$，却曾在 $\mathcal D_{\tau,d}$ 中被标为负。将它们带正标签补发，从而缩小与真实数据的差距。

$$
\mathcal D^+_{\tau,d}=\left.\mathcal P_\tau\right|_{c_i+d<v_i}\cup\mathcal D_{\tau,d}.
\tag{7}
$$

这里的并集表示合并训练记录，迟到正例可同时留下原先的负记录和一条新的正记录。归因范围仍遵循式（2）。

### 重要性采样

在线 CVR 学习希望用参数 $\theta$ 的函数 $f$ 最小化理想损失。以下保留原文经验求和的记法，按平均风险解释时求和隐含归一化。

$$
\mathcal L_{\mathrm{ideal}}
=\sum_{(x_i,\hat y_i)\in\widehat{\mathcal D}_\tau}\ell(\hat y_i,f_\theta(x_i))
=\mathbb E_{(x,y)\sim\hat p(x,y)}\ell(y,f_\theta(x)).
\tag{8}
$$

$\ell$ 是二元交叉熵，$\hat p$ 为理想分布。调整后的 $\mathcal D^+_{\tau,d}$ 仍可能过时并含假负例。设 $q$ 为其分布，沿用 Ktena 等（2019）、Yang 等（2021）的 $\hat p(x)\approx q(x)$ 假设，通过重要性采样有

$$
\begin{aligned}
\mathcal L_{\mathrm{ideal}}
&=\int \hat p(x)\int \hat p(y\mid x)\ell(y,f_\theta(x))\,dy\,dx\\
&\approx\int q(x)\int q(y\mid x)\frac{\hat p(y\mid x)}{q(y\mid x)}
 \ell(y,f_\theta(x))\,dy\,dx\\
&\approx\mathbb E_q\left[\frac{\hat p(y\mid x)}{q(y\mid x)}\ell(y,f_\theta(x))\right]\\
&\approx\sum_{(x_i,y_i)\in\mathcal D^+_{\tau,d}}w(x_i,y_i)\ell(y_i,f_\theta(x_i)).
\end{aligned}
\tag{9}
$$

已有方法利用 CVR 模型加辅助模型精确估计样本权重 $w$。我们的轻量方法用于减少全局偏差，同时维持各头区别。

## 方法

如图 2，先以共享网络层与多个不同等待期限的输出头做多区间筛选，再通过组装式数据流水线训练综合模型，让它充分利用各头知识。最后通过轻量办法提高真实正例的全局权重，缓解延迟导致的预测偏差。

![MISS 多区间筛选、组装式数据流水线与综合预测](Online%20Conversion%20Rate%20Prediction%20via%20Multi-Interval%20Screening%20and%20Synthesizing%20under%20Delayed%20Feedback_files/figure-2.png)

**图 2.** MISS 的筛选和综合模型及各自训练流水线。DP 表示迟到正例。

### 多区间筛选

较短的窗口允许使用新鲜信息，较长窗口有机会取得较准确的标签（Hou et al. 2021; Li et al. 2021）。筛选模型由共享嵌入和隐藏层及多个独立输出头组成。给头 $h_1,\ldots,h_N$ 分配 $d_{\max}\ge d_1>d_2>\cdots>d_N>0$，$h_i$ 使用 $\mathcal D^+_{\tau,d_i}$ 训练。

$$
\mathcal L_{\mathrm{heads}}=
\sum_{i=1}^N\sum_{(x_j,y_j)\in\mathcal D^+_{\tau,d_i}}
\ell(y_j,h_i(s(x_j)))
=\sum_{i=1}^N\sum_{(x_j,y_j)\in\mathcal D^+_{\tau,d_i}}
\ell(y_j,y_{h_i}).
\tag{10}
$$

$s$ 是共享层。每路数据的梯度只更新对应输出头和共享层。相比未调整的 $\mathcal D_{\tau,d_i}$，补发迟到正例的训练集更接近真实分布；确认的正例还能多次更新共享层，以减轻假负例影响。这是 MISS 与此前工作的一个主要差异。

### 组装式流水线的聚合

各头虽更准确，仍代表不同的时效与标签质量。分布稳定时，最长窗口引入的假负例较少，可能效果最好。若一批快速转化突然到达，短窗口可以更早更新、观察到趋势。比较头间的关系也能提供线索，例如短窗口头突然给出高值可能代表即时转化机会增加。

这些差异适合采用 bagging 或 stacking 等集成思想（Breiman 2004; Wolpert 1992）。综合模型拼接各头预测，并追加归一化后的预测向量。

$$
x^{\mathrm{pred}}=[y_{h_1},\ldots,y_{h_N}]_{\mathrm{concat}}.
\tag{11}
$$

$$
x^{\mathrm{norm}}=[x^{\mathrm{pred}}]_{\mathrm{norm}}.
\tag{12}
$$

$$
x=[x^{\mathrm{pred}},x^{\mathrm{norm}}]_{\mathrm{concat}}.
\tag{13}
$$

直接以头的输出为输入可降低复杂度。小型全连接层和 softmax 输出动态权重 $w_1,\ldots,w_N$，得到最终估计。

$$
y_s=\sum_{i=1}^N w_i\,y_{h_i}.
\tag{14}
$$

此前方法用 $\mathcal D_{\tau,d_{\max}}$ 训练聚合，虽减少错标，却只能用较早的数据。我们构造 $\mathcal M_\tau$，由 $\mathcal P_\tau$ 中最新转化和 $\mathcal N_\tau$ 中已确认的真负例组成。负例仍等待完整归因窗；正例在转化到来时就确认。具体来说，过去在 $\tau-d_{\max}$ 点击、延迟为 $d$ 的正例，用在 $\tau-d$ 点击、恰在 $\tau$ 转化且具有相同延迟的正例替换。这样能改善数据的新鲜度。在 Criteo 上，计算旧正例与最新正例各自相对理想正例延迟分布的累计 KL 散度，图 3 表明使用最新转化时更接近理想分布。

![旧正例与组装式新正例相对理想数据的累计 KL 散度](Online%20Conversion%20Rate%20Prediction%20via%20Multi-Interval%20Screening%20and%20Synthesizing%20under%20Delayed%20Feedback_files/figure-3.png)

**图 3.** $\mathcal D_{\tau,d_{\max}}$ 和 $\mathcal M_\tau$ 中正例的累计 KL 散度。

### 全局正例加权

聚合虽能提取各头信息，但短窗口的假负例仍可能把整组的预测压低。我们从式（9）出发，统一提高各头正例的权重。

$$
w(x,y,d)=\frac{\hat p(y=1\mid x)}{q(y=1\mid x)}.
\tag{15}
$$

补发迟到正例后，正例数覆盖理想正例，而被重复记录的迟到正例增加了总样本数。于是

$$
q(y=1\mid x)=
\frac{\hat p(y=1\mid x)}
 {1+\hat p(y=1\mid x)\hat p(d>d_i\mid y=1,x)}.
\tag{16}
$$

$$
\begin{aligned}
w(x,y,d)
&=1+\hat p(y=1\mid x)\hat p(d>d_i\mid y=1,x)\\
&=1+\alpha\,
\frac{\sum_{(x_j,y_j,d_j)\in\mathcal P_\tau}\mathbb 1(d_j>d)}
{|\mathcal P_\tau|}.
\end{aligned}
\tag{17}
$$

用 $\mathcal P_\tau$ 中迟到正例比例近似条件延迟尾概率，并用超参数 $\alpha\in[0,1]$ 替代理想 CVR。$\alpha$ 越大，正例权重放大越多。各头共用同一个 $\alpha$。这里的目标只是缓解全局偏差，后续综合模型承担进一步提升准确性的任务。直接用统计量而无需额外估权模型，能省去额外计算。同批次正例共用权重，作者认为这有助于保留各头的排序差异。

> **译注**　式（17）第二行的阈值写成 $d$，第一行及随后正文写成各头的窗口 $d_i$。若按同一头同批次正例共用权重来实现，尾概率应按该头的窗口 $d_i$ 统计，而非按单条样本的延迟分别赋权。

## 实验

本文在两个公开广告数据集上评估三个问题：RQ1 为 MISS 对比先进方法的表现，RQ2 为全局正例加权对偏差的影响，RQ3 为调整数据与综合模型的各自作用。原文后文将 RQ2 和 RQ3 的对应小节顺序互换。

### 数据集

使用各数据集原有的最大归因窗口。Criteo 是广泛使用的 CVR 数据集（Chen et al. 2022），包含 60 天日志，最大归因窗口为 30 天。2017 腾讯广告算法大赛的数据包含 9 天日志、约 2,260 万条样本，归因窗为 5 天。[Criteo](https://labs.criteo.com/2013/12/conversion-logs-dataset/) · [Tencent](https://algo.qq.com/?lang=en)

**表 1.** 数据集统计。

| 数据集 | 特征数 | 转化数 | 样本数 | 平均 CVR | 日志周期 | 归因窗口 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Criteo | 17 | 3,619,793 | 15,898,863 | 0.2277 | 60 天 | 30 天 |
| Tencent | 19 | 624,411 | 22,601,402 | 0.0276 | 9 天 | 5 天 |

### 实验设置

**流式模拟。** 沿用已有研究（Chen et al. 2022; Yang et al. 2021），将数据分为预训练和流式两部分。各方法可用全部第一段数据预训练，之后按小时评估和更新。在每个时点，只能使用已经可见的信息。指标包括 ROC 曲线下面积（AUC）、负对数似然（NLL）和精确率–召回率曲线下面积（PR-AUC）。

**对比方法。**

- **Oracle**：用理想真实标签数据 $\widehat{\mathcal D}_\tau$ 训练，作为上界参照。
- **Pretrain**：只用预训练部分训练，作为下界参照。
- **Vanilla**：在调优后的等待窗口上训练。
- **FNW、FNC**（Ktena et al. 2019）：补发正例，并分别应用假负例加权损失或校准。
- **ES-DFM**（Yang et al. 2021）：补发正例并使用 ES-DFM 损失。
- **DEFUSE**（Chen et al. 2022）：补发正例并使用 DEFUSE 损失。
- **MTDFM**（Huangfu et al. 2022）：使用补发机制的双任务模型。
- **FTP**（Li et al. 2021）：使用多任务训练与聚合策略。

作者采用 DEFUSE 而非 Bi-DEFUSE，是因为前者在原论文 Criteo 上表现更好。同时重点比较了 FTP 等多任务方法。

**参数。** MISS 采用 TensorFlow 实现。所有方法使用具有两层 128 单元的 DNN 骨干，隐藏层之后使用 Leaky ReLU（Maas et al. 2013）。MISS 的综合器只有一层 32 单元的隐藏层。Criteo 与 Tencent 的 L2 系数分别是 $10^{-6}$、$10^{-7}$，使用 Adam（Kingma and Ba 2014）。学习率网格为 $\{0.0001,0.0005,0.001\}$，已有方法的等待窗口依据原论文调节。FTP 和 MISS 使用同一窗口组：Criteo 为 1、7、14、21、30 天，Tencent 为 1、6、24、48、120 小时。[代码](https://github.com/NealWalker/MISS)

### 主实验（RQ1）

在两个数据集各进行 5 次随机运行。表 2 为平均结果与显著性检验。沿用 Gu 等（2021）、Yang 等（2021）及 Yang and Zhan（2022），指标以 Pretrain 为 0%、Oracle 为 100% 的相对改善表示。括号为绝对值，星号表示相较最强实际基线的 $t$ 检验达到 $p<0.05$。

**表 2.** MISS 与基线的主实验结果。

| 方法 | Criteo AUC | Criteo NLL | Criteo PR-AUC | Tencent AUC | Tencent NLL | Tencent PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pretrain | 0.0% (0.833) | 0.0% (0.407) | 0.0% (0.628) | 0.0% (0.775) | 0.0% (0.108) | 0.0% (0.089) |
| Vanilla | 27.5% | 33.9% | 26.5% | 70.0% | 60.3% | 75.1% |
| FNW | 46.0% | 49.2% | 20.1% | 74.3% | 70.7% | 61.1% |
| FNC | 44.9% | 22.8% | 7.4% | 73.0% | 67.2% | 55.7% |
| ES-DFM | 64.6% | 74.0% | 66.4% | 70.2% | 65.5% | 56.6% |
| DEFUSE | 66.9% | −19.3% | 66.8% | 70.0% | −70.7% | 58.4% |
| MTDFM | 65.8% | 56.8% | 65.4% | 75.6% | 68.4% | 70.8% |
| FTP | 59.5% | 50.8% | 54.8% | 79.9% | 72.4% | 72.8% |
| MISS | **83.7%\*** | **83.9%\*** | **78.1%\*** | **86.0%\*** | **82.8%\*** | **88.2%\*** |
| Oracle | 100% (0.851) | 100% (0.382) | 100% (0.656) | 100% (0.818) | 100% (0.102) | 100% (0.111) |

- MISS 在两个数据集上获得比基线更好的结果。相对 AUC 上，分别比 Criteo 与 Tencent 最强基线高 16.8 和 6.1 个百分点，NLL 与 PR-AUC 也有改善。作者认为，原因是多头模型学习不同分布，综合模型再提取其中可利用的信息。与需要额外完整辅助模型和嵌入层的 ES-DFM、DEFUSE 相比，MISS 增加的参数量很小。
- 给 Vanilla 较长的等待窗口（如 10 天）也可能得到不错的表现，说明保留长窗口有价值。FNW 和 FNC 通过重要性采样或校准提高表现，ES-DFM 借助辅助估权进一步改善。MTDFM 用额外的头辅助校准，改善了 AUC。DEFUSE 用隐变量模型精确估权，在 Criteo 的对比基线中取得最高 AUC 与 PR-AUC，但 NLL 较弱。
- Tencent 的样本量大、反馈稀少，平均 CVR 约 2.76%。较低 CVR 和长尾分布削弱了局部重要性估权的优势。FTP 和 MISS 都保留长窗口，因而能在引入较少假负例的情况下刻画分布，且主要依靠多窗口学习而非复杂的逐样本估权。FTP 各头预测不同期限内的 CVR，短头只见到部分最终转化。MISS 补发正例并估权，使各头朝同一真实 CVR 目标学习，再用专门构造的流水线训练综合器。

### 消融研究（原文标为 RQ2）

我们在 Criteo 上用下列变体检验数据调整和综合模型的作用。MISS O 去掉复制机制，MISS L 不用综合器、直接取论文所称的最后一个头，MISS A 直接对各头取平均，MISS R 用完整等待后的旧数据训练综合器，MISS H 额外向综合器输入隐藏层中间表示。

**表 3.** Criteo 的消融研究。

| 模型 | AUC ↑ | NLL ↓ | PR-AUC ↑ |
| --- | ---: | ---: | ---: |
| MISS | 0.8477 | 0.3856 | 0.6495 |
| MISS O | 0.8451 | 0.3944 | 0.6435 |
| MISS L | 0.8390 | 0.3950 | 0.6382 |
| MISS A | 0.8469 | 0.3860 | 0.6489 |
| MISS R | 0.8459 | 0.3886 | 0.6430 |
| MISS H | 0.8477 | 0.3857 | 0.6496 |

移除复制后表现下滑，说明直接利用各头预测时应调整对应训练数据。简单平均已明显优于只取一个头，动态权重又有所提升。MISS R 的 PR-AUC 和 NLL 较弱，作者推测旧训练数据与长窗口头相似，使综合器偏向长窗口而忽略其他头。用组装数据训练能更充分地利用各头。添加隐藏层结果后的指标与只用预测接近，说明无需额外中间特征。

### 全局正例加权（原文标为 RQ3）

$\alpha$ 控制正例权重的放大程度。NLL 对概率的绝对值敏感，因此本文用它展示偏差变化，其他指标趋势相近。图 4 中，随测试范围内 $\alpha$ 增大，NLL 持续下降。尽管式（17）用 $\alpha$ 代替理想 CVR，大于总体平均 CVR 的 $\alpha$ 反而可能表现更好。作者解释，负例权重未被主动下调，因此提高正例权重可产生相近的修正效果。

![不同 alpha 设置下 Criteo 的 NLL](Online%20Conversion%20Rate%20Prediction%20via%20Multi-Interval%20Screening%20and%20Synthesizing%20under%20Delayed%20Feedback_files/figure-4.png)

**图 4.** Criteo 上 MISS 使用不同 $\alpha$ 时的表现。

> **译注**　图 4 曲线在 $\alpha=0.8$ 时最低，$\alpha=1$ 时略有回升。原文正文的「持续下降」可理解为所测范围内整体下降。

## 结论

本文提出 MISS 以处理在线 CVR 预测的延迟反馈。模型保留不同等待窗口的观察结果，通过组装训练数据研究各头关系并综合预测。全局正例加权和组装式流水线可减轻偏差。在两个真实数据集上的实验表明该方法有效。

## 致谢

本研究得到国家重点研发计划（2022YFC3303302）、国家自然科学基金（61976204）以及 CAAI–华为昇思开放基金支持。Xiang Ao 同时获中国科学院青年创新促进会和北京市科技新星计划支持。

## 参考文献

Badanidiyuru, A.; Evdokimov, A.; Krishnan, V .; Li, P.; V onnegut, W.; and Wang, J. 2021. Handling many conversions per click in modeling delayed feedback. arXiv preprint arXiv:2101.02284.

Bottou, L.; Peters, J.; Quiñonero-Candela, J.; Charles, D. X.; Chickering, D. M.; Portugaly, E.; Ray, D.; Simard, P.; and Snelson, E. 2013. Counterfactual Reasoning and Learning Systems: The Example of Computational Advertising.Journal of Machine Learning Research, 14(11).

Breiman, L. 2004. Bagging predictors. Machine Learning, 24: 123–140.

Chapelle, O. 2014. Modeling delayed feedback in display advertising. In Proceedings of the 20th ACM SIGKDD international conference on Knowledge discovery and data mining, 1097–1105.

Chapelle, O.; Manavoglu, E.; and Rosales, R. 2014. Simple and Scalable Response Prediction for Display Advertising. ACM Transactions on Intelligent Systems and Technology (TIST), 5: 1 – 34.

Chen, Y .; Jin, J.; Zhao, H.; Wang, P.; Liu, G.; Xu, J.; and Zheng, B. 2022. Asymptotically Unbiased Estimation for Delayed Feedback Modeling via Label Correction. In Proceedings of the ACM Web Conference 2022, 369–379.

Choi, Y .; Kwon, M.; Park, Y .; Oh, J.; and Kim, S. 2020. Delayed Feedback Model with Negative Binomial Regressionfor Multiple Conversions.

Gao, H.; and Yang, Y . 2022. Multi-Head Online Learning for Delayed Feedback Modeling. arXiv preprint arXiv:2205.12406.

Goldfarb, A.; and Tucker, C. 2011. Online display advertising: Targeting and obtrusiveness. Marketing Science, 30(3): 389–404.

Gu, S.; Sheng, X.-R.; Fan, Y .; Zhou, G.; and Zhu, X. 2021. Real Negatives Matter: Continuous Training with Real Negatives for Delayed Feedback Modeling. In Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery & Data Mining, 2890–2898.

Guo, Y .; Ao, X.; Liu, Q.; and He, Q. 2023. Leveraging PostClick User Behaviors for Calibrated Conversion Rate Prediction Under Delayed Feedback in Online Advertising. In Proceedings of the 32nd ACM International Conference on Information and Knowledge Management.

Guo, Y .; Li, H.; Ao, X.; Lu, M.; Liu, D.; Xiao, L.; Jiang, J.; and He, Q. 2022. Calibrated Conversion Rate Prediction via Knowledge Distillation under Delayed Feedback in Online Advertising. In Proceedings of the 31st ACM International Conference on Information & Knowledge Management, 3983–3987.

He, X.; Zhang, H.; Kan, M.-Y .; and Chua, T.-S. 2016. Fast matrix factorization for online recommendation with implicit feedback. In Proceedings of the 39th International ACM SIGIR conference on Research and Development in Information Retrieval, 549–558.

Hojjat, S. A.; Turner, J. G.; Cetintas, S.; and Yang, J. 2017. A Unified Framework for the Scheduling of Guaranteed Targeted Display Advertising Under Reach and Frequency Requirements. Oper. Res., 65: 289–313.

Hou, Y .; Zhao, G.; Liu, C.; Zu, Z.; and Zhu, X. 2021. Conversion Prediction with Delayed Feedback: A Multi-task Learning Approach. In 2021 IEEE International Conference on Data Mining (ICDM), 191–199.

Huangfu, Z.; Zhang, G.-D.; Wu, Z.; Wu, Q.; Zhang, Z.; Gu, L.; Zhou, J.; and Gu, J. 2022. A Multi-Task Learning Approach for Delayed Feedback Modeling. InCompanion Proceedings of the Web Conference 2022, WWW ’22, 116–120.

Kingma, D.; and Ba, J. 2014. Adam: A Method for Stochastic Optimization. International Conference on Learning Representations.

Ktena, S. I.; Tejani, A.; Theis, L.; Myana, P. K.; Dilipkumar, D.; Huszár, F.; Yoo, S.; and Shi, W. 2019. Addressing delayed feedback for continuous training with neural networks in CTR prediction. In Proceedings of the 13th ACM conference on recommender systems, 187–195.

Lee, K.-c.; Orten, B.; Dasdan, A.; and Li, W. 2012. Estimating conversion rate in display advertising from past erformance data. In Proceedings of the 18th ACM SIGKDD international conference on Knowledge discovery and data mining, 768–776.

Li, H.; Pan, F.; Ao, X.; Yang, Z.; Lu, M.; Pan, J.; Liu, D.; Xiao, L.; and He, Q. 2021. Follow the Prophet: Accurate Online Conversion Rate Prediction in the Face of Delayed Feedback. In Proceedings of the 44th International ACM SIGIR Conference on Research and Development in Information Retrieval.

Liu, Q.; Li, H.; Ao, X.; Guo, Y .; Dong, Z.; Zhang, R.; Chen, Q.; Tong, J.; and He, Q. 2023. Online Conversion Rate Prediction via Neural Satellite Networks in Delayed Feedback Advertising. In Proceedings of the 46th International ACM SIGIR Conference on Research and Development in Information Retrieval, 1406–1415.

Maas, A. L.; Hannun, A. Y .; Ng, A. Y .; et al. 2013. Rectifier nonlinearities improve neural network acoustic models. In Proc. icml, volume 30, 3. Citeseer.

Su, Y .; Zhang, L.; Dai, Q.; Zhang, B.; Yan, J.; Wang, D.; Bao, Y .; Xu, S.; He, Y .; and Yan, W. 2021. An attentionbased model for conversion rate prediction with delayed feedback via post-click calibration. In Proceedings of the 29th IJCAI, 3522–3528.

Wang, Y .; Zhang, J.; Da, Q.; and Zeng, A. 2020. Delayed feedback modeling for the entire space conversion rate prediction. arXiv preprint arXiv:2011.11826.

Wolpert, D. H. 1992. Stacked generalization. Neural Networks, 5: 241–259.

Yang, J.-Q.; Li, X.; Han, S.; Zhuang, T.; Zhan, D.-C.; Zeng, X.; and Tong, B. 2021. Capturing delayed feedback in conversion rate prediction via elapsed-time sampling. In Proceedings of the AAAI Conference on Artificial Intelligence , volume 35, 4582–4589.

Yang, J.-Q.; and Zhan, D.-C. 2022. Generalized Delayed Feedback Model with Post-Click Information in Recommender Systems. In NeurIPS 2022.

Yasui, S.; Morishita, G.; Komei, F.; and Shibata, M. 2020. A feedback shift correction in predicting conversion rates under delayed feedback. In Proceedings of The Web Conference 2020, 2740–2746.

Yoshikawa, Y .; and Imai, Y . 2018. A nonparametric delayed feedback model for conversion rate prediction. arXiv preprint arXiv:1802.00255.

Zhang, W.; Yuan, S.; and Wang, J. 2014. Optimal real-time bidding for display advertising. In Proceedings of the 20th ACM SIGKDD international conference on Knowledge discovery and data mining, 1077–1086.
