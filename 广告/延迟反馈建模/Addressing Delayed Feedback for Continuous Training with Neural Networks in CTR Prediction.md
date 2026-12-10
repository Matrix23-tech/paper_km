# 点击率预测中神经网络持续训练的延迟反馈处理

*Addressing Delayed Feedback for Continuous Training with Neural Networks in CTR Prediction*

**Sofia Ira Ktena、Alykhan Tejani、Lucas Theis、Pranay Kumar Myana、Deepak Dilipkumar、Ferenc Huszár、Steven Yoo、Wenzhe Shi**（Twitter）

[arXiv:1907.06558v2](https://arxiv.org/abs/1907.06558v2)，2021 年 4 月 23 日。原文页眉标注为 2019 年 7 月预印本。此译文包含该版本的补充材料。

## 摘要

展示广告面临的一个挑战是，季节性、新广告活动及其他因素都可能使特征分布和点击率（CTR）随时间发生显著变化。跟上这些变化的常见做法，是不断以最新数据训练预测模型，避免模型过时。然而，许多广告系统只能在一段可能很长且随机的延迟之后观测到正标签。这给持续训练的数据时效性带来挑战：新数据送入训练时，标签可能还不完整。把所有未取得正标签的样本直接当负样本的简单方法，往往低估 CTR，导致较差的用户体验和广告主表现。

本文旨在找出最适合在标签延迟下进行大规模流式训练的模型与损失函数搭配。我们比较五种损失函数，其中三种首次用于这一问题。在公开和内部数据上，结合浅层、深层模型做离线比较，并讨论各种损失在生产上的工程成本。随后对离线表现最好的方法做在线实验，验证其在持续训练中的表现。在用 6.68 亿条内部数据进行离线训练时，所提方法的相对交叉熵（RCE）得分比此前最佳方法高约 3%。在线实验中，每千次请求收入（RPMq）相比直接使用对数损失提高约 55%。

**CCS 概念**　展示广告；持续训练；神经网络。

**关键词**　推荐系统；延迟反馈；假负样本。

**原文出版说明**　© 2019，版权归权利人或作者所有。个人或课堂用途可以免费制作部分或全部副本，前提是不得为营利或商业利益复制或传播，并在首页保留原声明和完整引文。第三方材料的版权须得到尊重。其他用途请联系权利人或作者。PDF 上的 ACM ISBN 和 DOI 为预印本占位符。

## 1 引言

许多广告主只有在用户执行预先指定的行为（如点击广告或访问网站）后才愿意付费。因此，广告领域引入了按点击计费（CPC）和按转化计费（CPA）等模式，让广告主仅为指定互动付费。这些按效果计费的模式要求估计一次曝光会引发某种互动的概率。特殊事件、新广告活动等因素可能使特征和 CTR 的分布明显变化，如图 1 和图 2。为应对这些变化，Twitter 的广告预测模型不断在新数据上在线训练，数据流中有新样本到达就更新，如图 3。

用户行为的反馈延迟是其中一项关键挑战。点击或视频广告的 MRC 观看<sup id="fn1back"><a href="#fn1">1</a></sup>可能在曝光后 1 分钟、1 小时，甚至 1 天才发生。可以等待一个固定时间窗口，给曝光样本赋予标签后再训练，也可以用启发式规则先确定标签。前者需要维护数据缓存，等待期间模型还可能变得过时。后者会把部分样本错标为负，使负样本多于真实分布。理想的等待时长也难以决定，因为需要在训练延迟与假负率（观察窗口过短导致的误标比例）之间取舍。

![图 1](Addressing%20Delayed%20Feedback%20for%20Continuous%20Training%20with%20Neural%20Networks%20in%20CTR%20Prediction_files/figure-1.png)

**图 1.** 相对于基准日，各小时中带有新广告活动 ID 的流量占比。横轴是经过的小时数。

![图 2](Addressing%20Delayed%20Feedback%20for%20Continuous%20Training%20with%20Neural%20Networks%20in%20CTR%20Prediction_files/figure-2.png)

**图 2.** 一个连续特征的取值分布在三天内的变化。

内部实验表明，模型更新即使只延迟五分钟，也可能明显影响表现。朴素持续学习将小批样本立即以负标签送入训练，即使特征分布变化剧烈，模型也能持续更新。由于无需保存尚未被点击的样本的额外快照，从技术上讲可以一直等到正标签出现，再立刻送入模型，如图 3。代价是每个样本最初都带负标签，即使用户之后会互动。

另一种做法保留无标签状态，并像文献 [3] 那样令互动概率取决于曝光后已过的时间。这个时间依赖假设合理，但必须定期保存数据快照来捕捉延迟分布。同一条数据随快照数多次存储，批训练在缺少大幅下采样时会不断膨胀，显著增加基础设施成本。文献 [13] 那样的固定窗口可以在训练前获取大部分正样本，但窗口外的互动仍会留下假负标签，同时仍有模型过时的风险。

![图 3](Addressing%20Delayed%20Feedback%20for%20Continuous%20Training%20with%20Neural%20Networks%20in%20CTR%20Prediction_files/figure-3.png)

**图 3.** 持续训练框架。训练服务读取训练数据流，模型管理器定期获取快照并把模型更新推给预测服务；预测服务接收请求并返回结果。

本文预测 Twitter 平台上的特定用户点击某条视频广告的概率（pCTR）。我们在两个数据集上离线比较两类模型和五种损失，再将表现最佳的搭配进行在线验证。第一类采用逻辑回归，因其简单、效果好、易于在线吸收新样本，在展示广告中得到广泛应用 [3, 13]。第二类采用 Wide & Deep [5]，用于处理推荐系统中复杂、多样的特征。比较的方法为对数损失、假负样本加权、假负样本校准、正例–未标注损失 [7, 8] 和延迟反馈损失 [3]。对数损失已广泛用于 CTR 预测 [14]。在线实验采用持续学习，它兼顾基础设施成本、生产部署难度和持续利用最新数据的能力。

在线梯度下降在浅层模型（线性或基于核的模型）上已有广泛应用 [12]，但深度神经网络持续学习的研究相对较少 [21]。目标函数非凸，使这一问题尤其困难，已有研究提出对冲等替代策略 [24]。据作者所知，这是首次用深度模型处理展示广告 pCTR 估计中的延迟反馈。本文旨在比较不额外增加工程成本的可行做法。正例–未标注、假负样本加权、假负样本校准首次用于这一问题，后两种基于重要性采样。实验显示，在小数据集、线性模型上的结果不能直接推广到深度模型。举例来说，延迟反馈损失在线性模型与公开数据的搭配上取得最高 RCE，但在 Twitter 离线数据和深度模型上落后于本文提出的方法，文中在此处报告 2.99% 的 RCE 提升。损失的效果也随可用数据量变化。作者希望为广告点击预测中的深度模型持续训练提供选用损失函数的依据。

<a id="fn1"></a>**脚注 1.** MRC（Media Rating Council）。<http://mediaratingcouncil.org> [返回正文](#fn1back)

## 2 相关工作

为保证模型始终在最新数据流上训练，一些样本会被误标为负，或者暂不标注。一旦用户与广告发生互动，同一样本将带着正标签再次送入模型。文献 [13] 用足够长的窗口以减少经验 CTR 与真实 CTR 之间因误标而产生的偏差。大多数方法忽略已有的时间信息，即曝光后经过的时间和用户互动所需的时间。有些方法则联合训练延迟模型与 CPC 或 CPA 模型 [3, 28]。下面讨论可用于处理假负问题的五类方法及其各自的难点。

### 2.1 重要性采样

相对于真实数据分布 $p$，模型的交叉熵为

$$
\mathcal L(\theta)=-\mathbb E_p[\log f_\theta(y\mid\mathbf x)]
=-\sum_{\mathbf x,y}p(\mathbf x,y)\log f_\theta(y\mid\mathbf x).
\tag{1}
$$

$\mathbf x$ 是特定请求的用户和广告特征，$y$ 是表示互动与否的二元标签，$f_\theta$ 是拟合 $p$ 的模型。在线训练中样本先以负例送入，直到正标签出现。模型看到的是带偏分布 $b$，因此只能从 $b$ 采样。对式（1）中的期望可用适当加权获得无偏估计：

$$
\mathbb E_p[\log f_\theta(y\mid\mathbf x)]
=\mathbb E_b\left[\frac{p(\mathbf x,y)}{b(\mathbf x,y)}\log f_\theta(y\mid\mathbf x)\right].
\tag{2}
$$

$w(\mathbf x,y)=p(\mathbf x,y)/b(\mathbf x,y)$ 为重要性权重，用来校正采样分布不同带来的影响。从 $b$ 采样后，式（2）的期望可估为

$$
\frac1N\sum_n w(\mathbf x_n,y_n)\log f_\theta(y_n\mid\mathbf x_n).
$$

用一个分布的样本来估计另一个分布下的期望称为重要性采样。它在反事实分析等情境中广泛应用。文献 [2] 讨论相关假设及如何用它在计算广告中估计目标量的反事实期望。这里最难的是估计 $w$。下文以 $f_\theta(\mathbf x)$ 简写 $f_\theta(y=1\mid\mathbf x)$。

### 2.2 逆倾向加权

因果推断中，某些群体在样本中可能代表不足。对单个样本赋予适当权重，可以校正样本与总体的差别 [1]。采样概率已知时，使用其倒数进行加权。倾向得分 $p(x)=P(T=1\mid X=x)$ 是在给定协变量时分配到特定处理的概率。处理并非随机分配时，反事实估计相当于设想总体样本都能以相同的机会分到不同处理条件。CTR 场景可以类似处理，把是否赋予真实标签看作处理。实践中必须由单独的参考模型估计倾向权重。

### 2.3 正例–未标注学习

正例–未标注（PU）学习不显式识别负标签，只从正例（P）和未标注例（U）学习。它适用于标签不可得或代价很高的场景，例如文本分类 [10]、分子生物学 [9]，也用于异常检测 [25] 和时间序列分类 [23]。训练数据包含一组不完整但随机抽取的正例，以及可能为正或负的未标注样本。

设从 $p(\mathbf x,y,s)$ 随机抽样，每个三元组只记录 $(\mathbf x,s)$。$s$ 是观测标签，$y$ 是实际标签，对应的行为可能尚未发生。假设被标记的正例从全体正例中完全随机选出，即 $p(s=1\mid\mathbf x,y=1)=p(s=1\mid y=1)$。先训练分类器 $g(\mathbf x)=p(s=1\mid\mathbf x)$，便可估计正例被标记的概率 [9]：

$$
p(s=1\mid y=1)=\frac1{n_P}\sum_{\mathbf x\in P}g(\mathbf x).
$$

$n_P$ 为已标注正例数。接下来把每个未标注样本视为一个正例和一个负例的组合，正例权重为 $p(y=1\mid\mathbf x,s=0)$，负例用其补数。已标记的正例权重为 1。正例权重可写为

$$
p(y=1\mid\mathbf x,s=0)
=\frac{1-p(s=1\mid y=1)}{p(s=1\mid y=1)}
\frac{p(s=1\mid\mathbf x)}{1-p(s=1\mid\mathbf x)}.
$$

随后按标准训练程序使用这些权重训练分类器。文献 [19] 通过逻辑回归估计观测到正标签的条件概率，目标为线性权重平方和与加权 logistic 损失之和。U 的权重为 1，P 的权重为 $n_U/n_P$。也可以在 P 和随机抽取的 U 子集上训练分类器后做集成 [22]。

du Plessis 等 [7, 8] 首次提出无偏非凸风险估计，并分析从数据估计类别先验时的超额风险。标准二分类风险为

$$
\hat R_{PN}(f_\theta)=p(y=1)\mathbb E_{p(\mathbf x\mid y=1)}[\ell(f_\theta(\mathbf x))]
+p(y=0)\mathbb E_{p(\mathbf x\mid y=0)}[\ell(1-f_\theta(\mathbf x))].
$$

其中 $\ell$ 是损失。由 $p(\mathbf x)=p(y=1)p(\mathbf x\mid y=1)+p(y=0)p(\mathbf x\mid y=0)$，负类项可写作

$$
p(y=0)\mathbb E_{p(\mathbf x\mid y=0)}[\ell(1-f_\theta(\mathbf x))]
=\mathbb E_{p(\mathbf x)}[\ell(1-f_\theta(\mathbf x))]
-p(y=1)\mathbb E_{p(\mathbf x\mid y=1)}[\ell(1-f_\theta(\mathbf x))].
$$

因此，可以用下式估计分类风险：

$$
\begin{aligned}
\hat R_{PU}(f_\theta)={}&p(y=1)\mathbb E_{p(\mathbf x\mid y=1)}[\ell(f_\theta(\mathbf x))]\\
&-p(y=1)\mathbb E_{p(\mathbf x\mid y=1)}[\ell(1-f_\theta(\mathbf x))]
+\mathbb E_{p(\mathbf x)}[\ell(1-f_\theta(\mathbf x))].
\end{aligned}
\tag{3}
$$

$p(\mathbf x)$ 对应所有未标注样本的特征边缘分布。文献 [18] 指出，模型过于灵活时，无偏风险估计可能给出负的经验风险，导致神经网络难以优化且易过拟合。

### 2.4 延迟反馈模型

文献 [3] 建模 CPA，考虑广告点击后的经过时间，无需设置匹配窗口。只有真的观察到正标签才标正，其余视作未标注，类似 PU。点击后的转化可能在未来任何时候发生，所以无法确定真正的负标签。多数 PU 方法 [9, 19] 假设正例标签缺失的概率是常量。文献 [3] 指出，最近点击的真实标签更不容易观察到，因为等待时间不足。

因此，文献 [3] 额外使用与生存分析相似的模型 [15]，刻画点击到转化的延迟。延迟模型与最终转化模型分开但联合训练。随机变量 $Y\in\{0,1\}$ 表示是否已经观测到转化，$C\in\{0,1\}$ 表示最终是否会转化。训练完后保留最终转化概率 $P(c=1\mid\mathbf x)$ 的模型，舍弃转化延迟 $P(d\mid\mathbf x,c=1)$ 的模型。互动概率用标准逻辑回归，非负延迟用指数分布：

$$
P(d\mid\mathbf x,c=1)=\lambda(\mathbf x)\exp(-\lambda(\mathbf x)d).
\tag{4}
$$

$y=0$ 可能因为经过时间 $e$ 短于转化延迟 $d$，也可能因为用户永远不会转化，即 $c=0$。该方法虽在 CPA 场景提出，也可用于本文关注的 CPC。图 4 显示了与指数衰减相近的曝光后点击延迟分布。作为扩展，文献 [28] 提出非参数延迟反馈模型 NoDeF，不预设指数或威布尔分布。每个样本有一个隐变量表示是否最终转化，参数通过 EM 算法 [6] 估计。这些做法需要另训延迟模型，明显增加生产系统的基础设施成本和复杂度。

### 2.5 延迟老虎机

马尔可夫决策过程（MDP）中已广泛研究延迟反馈 [16, 27]，但无界延迟使应用更困难。文献 [26] 提出离散时间随机多臂老虎机，处理长延迟和可能被截尾的反馈，即有些反馈不可观测。未截尾版本允许在任意久之后观测转化；截尾版本只在行动后的 $m$ 步内观测。每轮奖励是时刻 $t$ 观测到的转化数。与前述方法不同，这些模型假设延迟分布已知。作者认为可由历史数据估计；若所有行动共享延迟分布，作者也认为可以在线估计且无额外成本。

![图 4](Addressing%20Delayed%20Feedback%20for%20Continuous%20Training%20with%20Neural%20Networks%20in%20CTR%20Prediction_files/figure-4.png)

**图 4.** 训练样本中曝光到点击的延迟分布，仅含超过五分钟的点击。该分布已用截尾分布的累积分布函数（CDF）校正。横轴为分钟，纵轴为点击数。

## 3 所提方法

本文采用持续训练，因此原则上可以在曝光后一直等到正向互动出现。既有做法是先将全部样本以负标签送入训练，待用户互动时再以正标签回补。于是，在带偏的观测分布中，所有原始样本都出现为负记录，正记录则对应原始分布中的全部正例。

### 3.1 模型结构

#### 3.1.1 逻辑回归

使用展示广告中广泛采用的标准逻辑回归 [3, 13]：

$$
f_\theta(\mathbf x)=\frac1{1+\exp(-\mathbf w_c\cdot\mathbf x)}=\sigma(\mathbf w_c\cdot\mathbf x).
$$

$\sigma$ 是 sigmoid。输入 $\mathbf x$ 以稀疏向量表示该请求的用户和候选广告的数千个特征。

#### 3.1.2 Wide & Deep

宽侧是广义线性模型，处理原始特征以及交叉变换后的特征，给模型加入非线性表达能力。深侧是标准前馈网络，利用嵌入将高维稀疏类别特征变为低维稠密向量。输入包括用户、上下文和广告特征。预测值为

$$
f_\theta(\mathbf x)=\sigma\!\left(\mathbf w_{\mathrm{wide}}^\top[\mathbf x,\phi(\mathbf x)]+\mathbf w_{\mathrm{deep}}^\top\alpha^{(l_f)}+b\right).
$$

$\mathbf w_{\mathrm{wide}}$ 和 $\mathbf w_{\mathrm{deep}}$ 分别为宽侧和深侧权重，$\phi(\mathbf x)$ 是交叉特征，$\alpha^{(l_f)}$ 是深侧最后一层的激活，$b$ 在此处是偏置项。

### 3.2 损失函数

#### 3.2.1 延迟反馈损失

延迟假设为指数分布，延迟模型与逻辑回归或深度 pCTR 模型联合训练。设 $\lambda(\mathbf x)=\exp(\mathbf w_d\cdot\mathbf x)$，pCTR 参数为 $\theta$，正则强度为 $\alpha$，优化问题是

$$
\arg\min_{\theta,\mathbf w_d}\left\{\mathcal L_{DF}(\theta,\mathbf w_d)+\alpha\bigl(\lVert\theta\rVert_2^2+\lVert\mathbf w_d\rVert_2^2\bigr)\right\}.
$$

其中

$$
\begin{aligned}
\mathcal L_{DF}(\theta,\mathbf w_d)={}&-\sum_{\mathbf x,y=1}\bigl[\log f_\theta(\mathbf x)+\log\lambda(\mathbf x)-\lambda(\mathbf x)d\bigr]\\
&-\sum_{\mathbf x,y=0}\log\bigl[1-f_\theta(\mathbf x)+f_\theta(\mathbf x)\exp(-\lambda(\mathbf x)e)\bigr].
\end{aligned}
\tag{5}
$$

$f_\theta(\mathbf x)$ 是 pCTR 输出，$d$ 是正样本从曝光到点击的时间，$e$ 是自曝光以来经过的时间。原文另给出称为数值更稳定的写法：

$$
\begin{aligned}
\mathcal L_{DF}(\theta,\mathbf w_d)={}&-\sum_{\mathbf x,y}\log f_\theta(\mathbf x)-\sum_{\mathbf x,y=1}\bigl[\mathbf w_d\cdot\mathbf x-\lambda(\mathbf x)d\bigr]\\
&-\sum_{\mathbf x,y=0}\log\bigl[\exp(-f_\theta(\mathbf x))+\exp(-\lambda(\mathbf x)e)\bigr].
\end{aligned}
$$

> **译注**　上一式按 PDF 保留。按本节对 $f_\theta(\mathbf x)$ 的概率定义，它与式（5）不等价。例如，提取公共因子 $f_\theta$ 后，负例项中的第一项应为 $(1-f_\theta)/f_\theta$。实现时可直接按式（5）在对数域计算。

#### 3.2.2 正例–未标注损失

将带偏训练数据里的全部负记录视为未标注记录，由式（3）得到

$$
\begin{aligned}
\mathcal L_{PU}(\theta)={}&-\sum_{\mathbf x,y=1}[\log f_\theta(\mathbf x)-\log(1-f_\theta(\mathbf x))]\\
&-\sum_{\mathbf x,y=0}\log(1-f_\theta(\mathbf x)).
\end{aligned}
\tag{6}
$$

可以理解为对正负记录使用通常的对数损失，但正例出现时，额外沿原负例梯度的反方向更新一次。理由是每个正例在回补前都曾作为假负记录更新模型。

#### 3.2.3 假负样本加权（FNW）

该损失使用重要性采样。样本先以负标签入流，发生互动时再以正标签复制入流。设 $b$ 为观测分布、$p$ 为真实分布。假设 $b(\mathbf x\mid y=0)=p(\mathbf x)$、$b(\mathbf x\mid y=1)=p(\mathbf x\mid y=1)$。由于全部样本先标负，$b(y=0)=1/(1+p(y=1))$。正文将式（1）的损失写成

$$
\begin{aligned}
&-\sum_{\mathbf x,y}\bigl[p(y=1\mid\mathbf x)\log f_\theta(\mathbf x)+p(y=0\mid\mathbf x)\log f_\theta(y=0\mid\mathbf x)\bigr]\\
={}&-\sum_{\mathbf x,y}\left[b(y=1\mid\mathbf x)\frac{p(y=1\mid\mathbf x)}{b(y=1\mid\mathbf x)}\log f_\theta(\mathbf x)\right.\\
&\left.\qquad +b(y=0\mid\mathbf x)\frac{p(y=0\mid\mathbf x)}{b(y=0\mid\mathbf x)}\log f_\theta(y=0\mid\mathbf x)\right].
\end{aligned}
\tag{7}
$$

> **译注**　式（7）保留正文写法。补充材料 A.2 明确指出，它作为重要性采样表达式并不能由式（2）直接推出：式（2）需要联合密度比，条件比还少了特征边缘分布之比。详见补充材料。

由 Bayes 公式，观测到正互动的概率可写成

$$
b(y=1\mid\mathbf x)=
\frac{b(y=1)b(\mathbf x\mid y=1)}{b(y=1)b(\mathbf x\mid y=1)+b(y=0)b(\mathbf x\mid y=0)}.
$$

令 $w(\mathbf x)=1/(1+p(y=1\mid\mathbf x))$，按正文的写法化简：

$$
\begin{aligned}
b(y=1\mid\mathbf x)
&=\frac{w(\mathbf x)p(y=1)p(\mathbf x\mid y=1)}{w(\mathbf x)p(y=1)p(\mathbf x\mid y=1)+w(\mathbf x)p(\mathbf x)}\\
&=\frac{p(y=1\mid\mathbf x)p(\mathbf x)}{p(y=1\mid\mathbf x)p(\mathbf x)+p(\mathbf x)}
=\frac{p(y=1\mid\mathbf x)}{1+p(y=1\mid\mathbf x)}.
\end{aligned}
\tag{8}
$$

同理，观测为负的条件概率为

$$
b(y=0\mid\mathbf x)=1-b(y=1\mid\mathbf x)=\frac1{1+p(y=1\mid\mathbf x)}.
\tag{9}
$$

将式（8）和式（9）代入式（7）得

$$
\begin{aligned}
\mathcal L_{IS}(\theta)=-\sum_{\mathbf x,y}\bigl[&
b(y=1\mid\mathbf x)(1+p(y=1\mid\mathbf x))\log f_\theta(\mathbf x)\\
&+b(y=0\mid\mathbf x)p(y=0\mid\mathbf x)(1+p(y=1\mid\mathbf x))\log f_\theta(y=0\mid\mathbf x)\bigr].
\end{aligned}
\tag{10}
$$

因此，正样本权重为 $1+p(y=1\mid\mathbf x)$，负样本权重为 $(1-p(y=1\mid\mathbf x))(1+p(y=1\mid\mathbf x))$。由于无法直接知道 $p$，如果模型能收敛到 $p$，可以用 $f_\theta$ 代替。将模型估计代入权重，再由式（8）和式（9）得到

$$
\begin{aligned}
\mathcal L_{IS}(\theta)=-\sum_{\mathbf x,y}\biggl[
&\frac{p(y=1\mid\mathbf x)}{1+p(y=1\mid\mathbf x)}[1+f_\theta(\mathbf x)]\log f_\theta(\mathbf x)\\
&+\frac1{1+p(y=1\mid\mathbf x)}[(1-f_\theta(\mathbf x))(1+f_\theta(\mathbf x))]\log(1-f_\theta(\mathbf x))\biggr].
\end{aligned}
$$

计算梯度时，方括号内的权重停止梯度。记 $p_1=p(y=1\mid\mathbf x)$，得到对 $f_\theta$ 的梯度：

$$
\frac{\partial\mathcal L_{IS}}{\partial f_\theta}
=-\frac{p_1}{1+p_1}\frac{1+f_\theta(\mathbf x)}{f_\theta(\mathbf x)}+\frac{1+f_\theta(\mathbf x)}{1+p_1}
=\frac{(1+f_\theta(\mathbf x))(f_\theta(\mathbf x)-p_1)}{(1+p_1)f_\theta(\mathbf x)}.
\tag{11}
$$

在 $f_\theta(\mathbf x)>0$ 且 $p_1\in(0,1]$ 时，梯度为零对应 $f_\theta(\mathbf x)=p_1$；若模型高估则梯度为正，低估则为负。因此，作者指出 FNW 的逐点梯度会把预测推向真实概率。

#### 3.2.4 假负样本校准（FNC）

先拟合带偏分布 $b$，再从式（8）解出真实概率：

$$
p(y=1\mid\mathbf x)=\frac{b(y=1\mid\mathbf x)}{1-b(y=1\mid\mathbf x)}.
$$

在设定的观测分布中，每个正样本都有对应的假负记录，所以 $b(y=1\mid\mathbf x)\le0.5$，反推的真实概率不超过 1。下文简称 FN 校准。

## 4 实验

### 4.1 设置

#### 4.1.1 离线指标

首先使用内部和公开数据进行离线训练和测试，比较模型与损失。评估集去除了假负样本。报告对数损失、相对交叉熵（RCE）和精确率–召回率曲线下面积（PR-AUC）。RCE 以忽略用户和广告特征的朴素预测为基准，例如始终输出训练集平均 CTR。令 $CE_{\mathrm{naive}}$ 和 $CE_{\mathrm{pred}}$ 分别为基准与待评估预测的平均交叉熵，则

$$
\mathrm{RCE}=100\,\frac{CE_{\mathrm{naive}}-CE_{\mathrm{pred}}}{CE_{\mathrm{naive}}}.
$$

交叉熵越低，预测越好，RCE 越高。通过 RCE 可以判断模型是否优于朴素预测。PR-AUC 是常用指标，在偏斜数据上比 ROC-AUC 更敏感。

#### 4.1.2 在线指标

持续训练是目标应用，因此将离线表现较好的搭配用于在线 A/B 测试。在留出的 Twitter 数据上比较对照组和实验组。评估日期结束后最多再等待九小时收集互动标签，以移除假负记录。报告合并 RCE（pooled RCE）和每千次请求收入（RPMq）[20]。合并 RCE 将两个模型放在相同的合并流量上比较，避免各自在自己的流量上评估。RPMq 的提升既可能来自更优广告带来的互动，也可能只是每次请求展示更多广告。需要结合 CTR 解读；若 RPMq 高而 CTR 低，可能损害体验并带来长期负面影响。

#### 4.1.3 超参数

离线优化器为 SGD，学习率 0.02，衰减率 0.000001，批大小 128。延迟反馈损失使用学习率 0.005，$L_2$ 正则参数为 2。输入包含类别与连续特征，连续特征离散到固定数目的桶。Wide & Deep 深部为四层，宽度依次为 400、300、200、100，中间层使用 leaky ReLU。权重以 Glorot [11] 初始化。在线模型用同样的超参数初始化。

### 4.2 数据

#### 4.2.1 公开数据

Criteo [3] 的公开数据记录点击后的转化，因此延迟通常比点击率预测的延迟更长。各样本包含哈希类别特征和少数连续特征。训练集有 1,550 万条，评估集有 350 万条。用最后一次转化或点击的时间作为快照时间，并为每个正例在原点击时间插入一条假负记录。原数据用于逻辑回归下的对数损失和延迟反馈损失；插入假负后的版本用于 PU、FNW、FNC。

#### 4.2.2 Twitter 离线数据

在四天的内部数据上训练，用随后一天的数据评估。实际点击的曝光占比很小。为应对类别不平衡，训练负例下采样至 5%，并增加其损失权重做补偿。处理后训练集含 6.68 亿条视频广告样本，测试集有 700 万条。评估时，曝光后九小时内有互动即标正，否则标负。随后对正负例均采样至原来的 5%。

为获取已过时间与点击延迟，每日结束时记录一次快照。尚未观测到互动的样本标负，加入曝光到快照的已过时间。快照前已互动的样本还记录互动时间与曝光时间之差。只有延迟反馈损失所需的延迟模型使用这些时间特征。清除多数假负后，正负样本比例比原来高。

#### 4.2.3 Twitter 在线数据

在线模型均从曝光回调实时生成的数据流训练。广告曝光后根据当前点击信息确定标签，此时可能引入假负。训练样本发布到训练服务订阅的流。持续训练每 10 分钟输出模型，预测服务读取并服务线上流量。计算 pooled RCE 时，评估数据来源与离线相同，等九小时再赋标签。每个在线实验只服务生产流量的 1%，训练流量仍主要由既有生产模型产生。在线 pooled RCE 按未被实验模型影响的参照生产流量计算，让各模型使用相同评估集。

### 4.3 结果

#### 4.3.1 离线评估

**表 1.** 逻辑回归在 Criteo 公开数据上的离线结果。粗体是该列最佳值。第一名和第二名之间的差异没有统计显著性。

| 损失 | Loss | RCE | PR-AUC |
| --- | ---: | ---: | ---: |
| 对数损失 | 0.3963 | 17.26 | **0.5081** |
| 延迟反馈损失 | 0.3970 | **17.32** | 0.5080 |
| PU 损失 | 0.4065 | 15.10 | 0.5048 |
| FN 加权 | 0.4008 | 16.30 | 0.5037 |
| FN 校准 | **0.3961** | 17.29 | 0.4983 |

在 Criteo 上，延迟反馈损失的 RCE 最高（17.32），其次是 FN 校准（17.29），和对数损失相近。对数损失与延迟反馈损失的评估损失分别为 0.3963 和 0.3970，与文献 [3] 一致。PU 最差，且多次运行不稳定。作者认为延迟反馈损失更合适简单模型（如逻辑回归）与较少数据，Wide & Deep 等复杂模型则需要更稳健的方法。PU 在简单模型上也较难优化，各次运行指标波动。

**表 2.** 逻辑回归在 Twitter 数据上的离线结果。粗体是该列最佳值。星号表示相对次优方法的非配对 $t$ 检验达到统计显著性（$p<0.05$）。

| 损失 | Loss | RCE | PR-AUC |
| --- | ---: | ---: | ---: |
| 对数损失 | 0.6087 | 5.48 | 0.5596 |
| 延迟反馈损失 | 0.5725 | 10.59 | 0.5725 |
| PU 损失 | 0.5754 | 10.65 | 0.5690 |
| FN 加权 | 0.5713 | 11.30 | 0.5730 |
| FN 校准 | **0.5641\*** | **12.41\*** | **0.5813\*** |

**表 3.** Wide & Deep 在 Twitter 数据上的离线结果。粗体是该列最佳值。第一名和第二名之间的差异没有统计显著性。

| 损失 | Loss | RCE | PR-AUC |
| --- | ---: | ---: | ---: |
| 对数损失 | 0.5953 | 7.81 | 0.5872 |
| 延迟反馈损失 | 0.5781 | 12.11 | 0.5781 |
| PU 损失 | 0.5567 | 13.57 | **0.5927** |
| FN 加权 | 0.5568 | 13.54 | 0.5925 |
| FN 校准 | **0.5566** | **13.58** | 0.5923 |

表 2 和表 3 分别给出每个模型八次不同初始化评估的中位数。整体上深度模型表现更好。两类模型用对数损失训练时 RCE 最低。线性模型以 FN 校准最佳，RCE 为 12.41，Loss 为 0.5641。深度模型用 PU 和 FN 校准时 RCE 分别为 13.57、13.58，很接近 FN 加权的 13.54，因此三者都与对数损失做在线比较。延迟反馈损失在两类模型上均提升了对数损失的 RCE，线性模型为 10.59 比 5.48，深度模型为 12.11 比 7.81。PR-AUC 的变化没那么大，但对线性模型而言，前两名非配对 $t$ 检验的差异仍显著。

#### 4.3.2 在线评估

实验运行一周，选择展示广告时不考虑广告主预算。表 4 给出 Wide & Deep 的结果。与对数损失相比，FN 加权和 FN 校准的 RPMq 分别上涨 55.10% 与 54.37%，商业化 CTR 分别上涨 23.01% 与 23.19%。PU 虽然离线表现好，两天后却发散，因此表中仅给出发散前的指标。

**表 4.** Twitter 的 Wide & Deep 在线实验。RPMq 和商业化 CTR 均以对数损失为 100 标准化。PU 仅报告发散前（两天内）的数据。

| 损失 | Pooled RCE | RPMq | 商业化 CTR |
| --- | ---: | ---: | ---: |
| 对数损失 | 7.68 | 100.00 | 100.00 |
| PU 损失 | *12.27* | *137.00* | *118.59* |
| FN 加权 | **13.39** | **155.10** | 123.01 |
| FN 校准 | 13.37 | 154.37 | **123.19** |

## 5 结论

本文用不同损失处理深度模型持续训练中的延迟反馈。点击分布偏移也可以在特征侧处理，本文专注延迟标签。用内部和公开数据做广泛的离线、在线比较，为展示广告中的处理方式提供依据。FN 加权和 FN 校准结合 Wide & Deep 有较好的离线表现，也带来线上收益。PU 损失在线发散，未来可研究非负 PU 学习 [18]。

这些方法还需考虑梯度更新的时间依赖，即同一样本的假负更新先于正例更新。未来可以结合重要性采样和延迟建模，为样本赋予随时间变化的权重。灾难性遗忘 [17] 和过拟合等持续学习问题值得在广告场景研究。也需要进一步研究系统性消除数据集偏差，以及采用探索–利用机制 [4] 的方法。

## 参考文献

[1] Peter C Austin and Elizabeth A Stuart. 2015. Moving towards best practice when using inverse probability of treatment weighting (IPTW) using the propensity score to estimate causal treatment effects in observational studies. Statistics in medicine 34, 28 (2015), 3661–3679.

[2] Léon Bottou, Jonas Peters, Joaquin Quiñonero-Candela, Denis X Charles, D Max Chickering, Elon Portugaly, Dipankar Ray, Patrice Simard, and Ed Snelson. 2013. Counterfactual reasoning and learning systems: The example of computational advertising. The Journal of Machine Learning Research 14, 1 (2013), 3207–3260.

[3] Olivier Chapelle. 2014. Modeling delayed feedback in display advertising. In Proceedings of the 20th ACM SIGKDD international conference on Knowledge discovery and data mining. ACM, 1097–1105.

[4] Minmin Chen, Alex Beutel, Paul Covington, Sagar Jain, Francois Belletti, and Ed H Chi. 2019. Top-K Off-Policy Correction for a REINFORCE Recommender System. In Proceedings of the Twelfth ACM International Conference on Web Search and Data Mining. ACM, 456–464.

[5] Heng-Tze Cheng, Levent Koc, Jeremiah Harmsen, Tal Shaked, Tushar Chandra, Hrishi Aradhye, Glen Anderson, Greg Corrado, Wei Chai, Mustafa Ispir, et al. 2016. Wide & deep learning for recommender systems. In Proceedings of the 1st Workshop on Deep Learning for Recommender Systems. ACM, 7–10.

[6] Arthur P Dempster, Nan M Laird, and Donald B Rubin. 1977. Maximum likelihood from incomplete data via the EM algorithm. Journal of the royal statistical society. Series B (methodological) (1977), 1–38.

[7] Marthinus Du Plessis, Gang Niu, and Masashi Sugiyama. 2015. Convex formulation for learning from positive and unlabeled data. In International Conference on Machine Learning. 1386–1394.

[8] Marthinus C du Plessis, Gang Niu, and Masashi Sugiyama. 2014. Analysis of learning from positive and unlabeled data. In Advances in neural information processing systems. 703–711.

[9] Charles Elkan and Keith Noto. 2008. Learning classifiers from only positive and unlabeled data. In Proceedings of the 14th ACM SIGKDD international conference on Knowledge discovery and data mining. ACM, 213–220.

[10] Gabriel Pui Cheong Fung, X Yu Jeffrey, Hongjun Lu, and S Yu Philip. 2006. Text classification without negative examples revisit. IEEE Transactions on Knowledge & Data Engineering 1 (2006), 6–20.

[11] Xavier Glorot and Yoshua Bengio. 2010. Understanding the difficulty of training deep feedforward neural networks. In Proceedings of the thirteenth international conference on artificial intelligence and statistics. 249–256.

[12] Elad Hazan, Alexander Rakhlin, and Peter L Bartlett. 2008. Adaptive online gradient descent. In Advances in Neural Information Processing Systems. 65–72.

[13] Xinran He, Junfeng Pan, Ou Jin, Tianbing Xu, Bo Liu, Tao Xu, Yanxin Shi, Antoine Atallah, Ralf Herbrich, Stuart Bowers, et al. 2014. Practical lessons from predicting clicks on ads at facebook. In Proceedings of the Eighth International Workshop on Data Mining for Online Advertising. ACM, 1–9.

[14] Yuchin Juan, Yong Zhuang, Wei-Sheng Chin, and Chih-Jen Lin. 2016. Field-aware factorization machines for CTR prediction. In Proceedings of the 10th ACM Conference on Recommender Systems. ACM, 43–50.

[15] John D Kalbfleisch and Ross L Prentice. 2011. The statistical analysis of failure time data. Vol. 360. John Wiley & Sons.

[16] Konstantinos V Katsikopoulos and Sascha E Engelbrecht. 2003. Markov decision processes with delays and asynchronous cost collection. IEEE transactions on automatic control 48, 4 (2003), 568–574.

[17] James Kirkpatrick, Razvan Pascanu, Neil Rabinowitz, Joel Veness, Guillaume Desjardins, Andrei A Rusu, Kieran Milan, John Quan, Tiago Ramalho, Agnieszka Grabska-Barwinska, et al. 2017. Overcoming catastrophic forgetting in neural networks. Proceedings of the national academy of sciences 114, 13 (2017), 3521– 3526.

[18] Ryuichi Kiryo, Gang Niu, Marthinus C du Plessis, and Masashi Sugiyama. 2017. Positive-unlabeled learning with non-negative risk estimator. In Advances in neural information processing systems. 1675–1685.

[19] Wee Sun Lee and Bing Liu. 2003. Learning with positive and unlabeled examples using weighted logistic regression. In ICML, Vol. 3. 448–455.

[20] Cheng Li, Yue Lu, Qiaozhu Mei, Dong Wang, and Sandeep Pandey. 2015. Click-through prediction for advertising in twitter timeline. In Proceedings of the 21th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. ACM, 1959–1968.

[21] Xun Liu, Wei Xue, Lei Xiao, and Bo Zhang. 2017. Pbodl: Parallel bayesian online deep learning for click-through rate prediction in tencent advertising system. arXiv preprint arXiv:1707.00802 (2017).

[22] Fantine Mordelet and J-P Vert. 2014. A bagging SVM to learn from positive and unlabeled examples. Pattern Recognition Letters 37 (2014), 201–209.

[23] Minh Nhut Nguyen, Xiao-Li Li, and See-Kiong Ng. 2011. Positive unlabeled learning for time series classification. In Twenty-Second International Joint Conference on Artificial Intelligence.

[24] Doyen Sahoo, Quang Pham, Jing Lu, and Steven CH Hoi. 2018. Online deep learning: learning deep neural networks on the fly. In Proceedings of the 27th International Joint Conference on Artificial Intelligence. AAAI Press, 2660–2666.

[25] Clayton Scott and Gilles Blanchard. 2009. Novelty detection: Unlabeled data definitely help. In Artificial Intelligence and Statistics. 464–471.

[26] Claire Vernade, Olivier Cappé, and Vianney Perchet. 2017. Stochastic Bandit Models for Delayed Conversions. In Conference on Uncertainty in Artificial Intelligence.

[27] Thomas J Walsh, Ali Nouri, Lihong Li, and Michael L Littman. 2009. Learning and planning in environments with delayed feedback. Autonomous Agents and Multi-Agent Systems 18, 1 (2009), 83.

[28] Yuya Yoshikawa and Yusaku Imai. 2018. A Nonparametric Delayed Feedback Model for Conversion Rate Prediction. arXiv preprint arXiv:1802.00255 (2018).

## 补充材料

**Stefan Webb、Caojin Zhang、Sofia Ira Ktena、Wenzhe Shi**

补充材料给出假负样本损失的详细推导，并增加实验，与传统延迟反馈处理方法比较。

### A 假负样本损失的推导

下面给出假负样本重要性采样损失的蒙特卡洛估计。

#### A.1 记号

二元变量 $y$ 表示用户是否进行了“转化”，例如点击视频广告。$x$ 表示预测所需的全部相关特征，$p(y\mid x)$ 是转化概率。目标是通过监督学习训练分类器 $f_\theta(y\mid x)$。最小化 $p(x)$ 下平均的交叉熵，等价于最小化 $p(x)$ 下平均的 KL 散度。平均交叉熵为

$$
\mathcal L(\theta)=\mathbb E_{p(x)}\bigl[\mathbb E_{p(y\mid x)}[-\ln f_\theta(y\mid x)]\bigr].
\tag{12}
$$

$$
{}=-\mathbb E_{p(x,y)}[\ln f_\theta(y\mid x)].
\tag{13}
$$

这对应正文的交叉熵目标。

#### A.2 重要性采样

我们从含假负记录的带偏分布 $b$ 而非 $p$ 采样，所以不能直接估计式（12）。通过重要性采样得到

$$
\mathcal L(\theta)=-\mathbb E_{b(x,y)}\left[\frac{p(x,y)}{b(x,y)}\ln f_\theta(y\mid x)\right].
\tag{14}
$$

这解决了无法从 $p(x,y)$ 采样的问题，但密度比仍需估计。正文式（7）并非由式（2）推出，因为其中使用了下面这种条件化的表达式：

$$
-\mathbb E_{p(y\mid x)}\left[\frac{p(y\mid x)}{b(y\mid x)}\ln f_\theta(y\mid x)\right]\ne\mathcal L(\theta).
$$

首先，左侧没有对 $x$ 的分布取期望，因此仍依赖随机变量 $x$。

> **译注**　此段正文排版把密度比和比较式的右端记号写得不一致。这里依据式（12）至式（14）明确写成联合密度比 $p(x,y)/b(x,y)$ 与损失 $\mathcal L(\theta)$。

#### A.3 蒙特卡洛估计

根据假负样本的生成机制，设

$$
b(x\mid y=0)=p(x),\qquad b(x\mid y=1)=p(x\mid y=1),\qquad b(y=1)=\frac{p(y=1)}{1+p(y=1)}.
$$

先展开带偏分布下的期望，以便分别化简正负两类的密度比：

$$
\begin{aligned}
\mathcal L(\theta)
&=-\sum_x\sum_{y\in\{0,1\}}b(x,y)\frac{p(x,y)}{b(x,y)}\ln f_\theta(y\mid x)\\
&=-\sum_x\left[
b(x,1)\frac{p(x,1)}{b(x,1)}\ln f_\theta(1\mid x)
+b(x,0)\frac{p(x,0)}{b(x,0)}\ln f_\theta(0\mid x)
\right].
\end{aligned}
$$

正类项可以用下式变换：

$$
\begin{aligned}
b(x,y=1)&=b(y=1)b(x\mid y=1)\\
&=\frac{p(y=1)}{1+p(y=1)}b(x\mid y=1)
=\frac{p(x,y=1)}{1+p(y=1)}
=b(y=0)p(x,y=1).
\end{aligned}
$$

负类项满足

$$
b(x,y=0)=b(y=0)b(x\mid y=0)=b(y=0)p(x).
$$

代回原损失得到

$$
\begin{aligned}
\mathcal L(\theta)
&=-\sum_x\left[\frac{b(x,1)}{b(y=0)}\ln f_\theta(1\mid x)
+p(y=0\mid x)\frac{b(x,0)}{b(y=0)}\ln f_\theta(0\mid x)\right]\\
&=\frac{b(y=1)}{b(y=0)}\mathbb E_{b(x\mid y=1)}[-\ln f_\theta(1\mid x)]
+\mathbb E_{b(x\mid y=0)}[-p(y=0\mid x)\ln f_\theta(0\mid x)].
\end{aligned}
$$

记观测总记录数为 $N$，标签为 1 和 0 的记录数分别为 $N_1$、$N_0$。对应的蒙特卡洛估计为

$$
\begin{aligned}
\widehat{\mathcal L}(\theta)
={}&\frac{N_1/N}{N_0/N}\frac1{N_1}\sum_{(x',y'=1)}-\ln f_\theta(1\mid x')\\
&+\frac1{N_0}\sum_{(x',y'=0)}-p(y=0\mid x')\ln f_\theta(0\mid x')\\
\propto{}&\sum_{(x',y'=1)}-\ln f_\theta(1\mid x')
+\sum_{(x',y'=0)}-p(y=0\mid x')\ln f_\theta(0\mid x').
\end{aligned}
$$

所以，可以给正记录赋权 1，给负记录赋权 $1-f_\theta(y=1\mid x')$，进行近似重要性采样。正文第 3.2.3 节给正记录赋权 $1+f_\theta(y=1\mid x')$，给负记录赋权 $(1-f_\theta(y=1\mid x'))(1+f_\theta(y=1\mid x'))$。两者权重不同。

> **译注**　原补充材料的离散期望展开漏写了 $b(x,y)$，并有个别条件量和下标排版不一致。本译文按式（14）补全求和测度，统一条件量记号。推导到正权重为 1、负权重为 $1-p(y=1\mid x')$ 的结论与补充材料一致。最后用模型预测替代真实条件概率属于近似。

### B 补充实验

传统做法之一是设置归因窗口。曝光后等待 $N$ 小时再确定是否有正互动。窗口越长，标签越准确，数据也越旧。正文未比较假负损失与不同窗口下的对数损失，故这里增加实验。

#### B.1 评估指标

用离线相对交叉熵（RCE）和精确率–召回率曲线下面积（PR-AUC）比较损失函数和归因窗口对预测准确性的影响。

#### B.2 数据与模型

在广告预测生产服务上进行离线评估。基线为 Wide & Deep [5]。训练数据为两天，随后四小时用于测试。比较假负损失和对数损失时改变训练标签的归因窗口，测试集统一用九小时窗口。

**表 5.** Twitter 上 Wide & Deep 模型采用不同归因窗口和损失的补充结果。

| 损失函数 | 训练归因窗口 | RCE | PR-AUC |
| --- | --- | ---: | ---: |
| 对数损失 | 1 小时 | 8.02 ± 0.03 | $0.026\pm10^{-4}$ |
| 对数损失 | 9 小时 | 11.21 ± 0.034 | $0.029\pm10^{-4}$ |
| 假负损失 | 无 | 11.47 ± 0.029 | $0.0303\pm10^{-4}$ |

#### 补充材料结论

我们给出假负损失的详细推导，并用实验说明它优于这里考察的传统方案。一小时窗口产生大量假负，损害模型表现。延长窗口获得更准确的标签，表现提升明显。假负损失在处理延迟反馈的同时，避免了等待长窗口造成的时效性损失，因此能进一步改善模型效果。
