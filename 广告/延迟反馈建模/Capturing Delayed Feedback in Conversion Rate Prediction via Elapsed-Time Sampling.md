# 通过等待时长采样刻画转化率预测中的延迟反馈

*Capturing Delayed Feedback in Conversion Rate Prediction via Elapsed-Time Sampling*

**Jia-Qi Yang**¹<sup><a id="author-note-1" href="#fn-author-1">*</a></sup>、**Xiang Li**²<sup><a id="author-note-2a" href="#fn-author-2">†</a></sup>、**Shuguang Han**²、**Tao Zhuang**²、**De-Chuan Zhan**¹<sup><a id="author-note-2b" href="#fn-author-2">†</a></sup>、**Xiaoyi Zeng**²、**Bin Tong**²

¹ 南京大学计算机软件新技术国家重点实验室，中国南京  
² 阿里巴巴集团，中国杭州

¹ {yangjq,zhandc}@lamda.nju.edu.cn  
² {leo.lx,shuguang.sh,zhuangtao.zt,yuanhan,tongbin.tb}@alibaba-inc.com

[本地原文 PDF](Capturing%20Delayed%20Feedback%20in%20Conversion%20Rate%20Prediction%20via%20Elapsed-Time%20Sampling.pdf) · [arXiv:2012.03245v4](https://arxiv.org/abs/2012.03245v4)（2021 年 7 月 16 日，AAAI 2021）

版权所有 © 2021，Association for the Advancement of Artificial Intelligence（[AAAI](https://www.aaai.org/)）。保留所有权利。

## 摘要

转化率（CVR）预测是数字展示广告最关键的任务之一。商业系统通常需要以在线学习的方式更新模型，以适应不断变化的数据分布。然而，用户点击之后通常不会立即转化，因而可能出现标签不准确的问题，称为延迟反馈。以往研究或是等待较长时间以获得正标签，或是在样本到达时先将其作为负样本使用，随后在转化发生时再插入一条正样本副本。等待更准确的标签与利用更新鲜的数据之间存在取舍，现有工作尚未考虑这一点。为了取得平衡，我们提出等待时长采样延迟反馈模型（Elapsed-Time Sampling Delayed Feedback Model，ES-DFM），对观测转化分布与真实转化分布之间的关系建模。随后，我们在等待时长采样分布下通过重要性采样优化真实转化分布下的期望，并为每条样本估计重要性权重，用于加权 CVR 预测损失。我们在一个公开数据集和一个私有工业数据集上进行了广泛实验，以验证 ES-DFM 的有效性。实验结果表明，我们的方法持续优于先前的先进方法。

## 引言

数字展示广告已经成为许多在线服务的主要商业模式，广告主付费在这些平台上投放广告。在可选的付费方式中，按转化付费（CPA）通常占主导地位，因为转化可以直接带来收益。在 CPA 模式下，只有用户针对广告完成某项预先定义的转化行为，广告主才付费。为了有效地展示广告，学术界和工业界广泛使用机器学习模型预测转化率（CVR）（Lee et al. 2012；Chapelle, Manavoglu, and Rosales 2014；Ma et al. 2018）。

为了捕捉用户需求的动态变化，商业系统通常在较短时间内使用最新数据更新已训练的模型，即采用在线训练方式（Jugovac, Jannach, and Karimi 2018；Guo et al. 2019；Ktena et al. 2019）。用户点击后通常不会立即转化，这进一步增加了 CVR 预测的难度。延迟反馈让流式 CVR 预测面临两难。一方面，需要等待足够长的时间，观测信息才能大致反映真实转化。另一方面，为了保持模型的新鲜度，又希望尽快更新模型。

Chapelle（2014）是较早研究延迟反馈问题的工作之一。所提出的延迟反馈模型（DFM）将预测 CVR 与转化延迟分布组成联合概率进行优化。该联合概率在观测时间区间内估计，可能偏离真实转化分布。在在线学习中，延迟反馈可能进一步降低有偏 CVR 预测的准确性。

为获得无偏的 CVR 估计，近期研究探索了通过重要性采样优化真实转化分布下的期望（Bishop 2007）。Ktena et al.（2019）提出假负样本加权（FNW）。每条到达的样本先标记为负样本，随后在转化发生时予以纠正。在纠正之前，每条假负样本都可能对学习到的模型产生负面影响。如果数据分布频繁变化，这种影响还会被放大。例如，促销活动开始时，用户点击量可能骤增，而多数转化要过一段时间才发生。大量假负样本可能损害预测模型。

Yasui et al.（2020）提出反馈偏移重要性加权（FSIW）算法。模型在一定时间区间内等待真实转化，再为到达的样本定标签。不过，即使随后发生转化，FSIW 也不允许对数据进行纠正。我们认为，正样本比负样本更少，因此对延迟反馈预测尤其重要。此外，等待过久也可能降低 FSIW 的模型新鲜度。因此，无论是近乎实时地更新模型（Ktena et al. 2019），还是等待足够长的时间才处理转化（Yasui et al. 2020），都可能无法充分解决流式 CVR 预测中的延迟反馈问题。

为在在线场景中无偏地估计 CVR，我们提出等待一段时间，并将这段时长建模为一个分布。利用届时可获得的转化信息，模型可以在标签准确性和在线模型新鲜度之间取舍，这两者分别是 FSIW 和 FNW 的侧重点。引入观测时长分布后，可以用重要性采样比 FNW 更好地处理延迟正样本。特别是在促销场景中，观测时段内的正样本分布可能与日常情况差异很大，FNW 因而可能无法获得无偏估计。另一方面，FSIW 能保证标签的准确性，但模型新鲜度不足。此外，后来到达的延迟正样本也无法用来纠正原样本的标签。我们引入时长分布，使模型可以降低负样本权重、提高正样本权重，从而纠正样本标签的影响。

本文提出 ES-DFM，对观测转化分布与真实转化分布的关系建模。我们在等待时长采样分布下通过重要性采样优化真实转化分布下的期望，并为每条样本估计重要性权重，对 CVR 预测损失加权。为验证 ES-DFM 的有效性，我们在两个广泛使用的数据集上进行了大量实验，分别是 Criteo 的公开广告转化日志和淘宝的私有数据。实验结果表明，我们的方法在大多数情况下持续优于先前的先进方法。主要贡献如下。

- 据我们所知，本文是首项在流式 CVR 预测中研究等待更准确的标签与利用更新鲜的数据之间取舍的工作。
- 通过将等待时长显式建模为概率分布，我们获得对真实转化分布的无偏估计。实验还显示，即使数据分布偏离日常情况，模型也具有较好的稳健性。
- 我们提供了一套严格的流式训练和评估设置，更贴近工业系统，且易于应用到实际场景。

## 相关工作

### 延迟反馈模型

Chapelle（2014）是解决延迟反馈问题引用最广的工作之一。作者指出，该问题与生存时间分析（John D. Kalbfleisch 2002）有关。延迟反馈模型（DFM）假设转化延迟服从指数分布，并据此提出两个模型，分别预测 CVR 和转化延迟。沿着 DFM 的思路，Yoshikawa and Imai（2018）进一步提出非参数延迟反馈模型（NoDeF），对延迟时间建模时不预设参数分布。本文作者认为，上述方法的一项重要缺点是只优化基于已观测的转化信息，未直接利用实际发生的延迟转化。

### 重要性采样

重要性采样可以利用来自一个分布的样本估计另一个分布下的期望。Ktena et al.（2019）提出假负样本加权（FNW），用重要性采样优化基于真实标签的 CVR 预测目标。假设所有样本最初都被标为负样本，FNW 可以在期望意义下解决延迟反馈问题。然而，在流式场景中，每条假负样本都会对模型产生负面影响，直到对应的正样本副本到达。分布变化时，这种负面影响可能显著放大。Yasui et al.（2020）提出反馈偏移重要性加权（FSIW），借助等待时长信息估计重要性权重。但 FSIW 不允许插入样本副本，因此无法通过插入后来获得的正标签来纠正错标样本。

### 延迟反馈下的多臂老虎机

已有研究探讨多臂老虎机算法中的延迟反馈（Joulani, György, and Szepesvári 2013；Mandel et al. 2015；Cesa-Bianchi, Gentile, and Mansour 2019）。这些方法往往在延迟反馈场景中高效，并具有可证明的最优性。但是，这类方法通常要先收到足够的反馈才开始学习，在非平稳环境中可能不适用。Vernade, György, and Mann（2020）定义了一种新的随机多臂老虎机模型，并讨论在非平稳环境中处理延迟反馈的实际建模问题。多臂老虎机以通过序贯决策最小化累计遗憾为目标，本文则以预测 CVR 并据此确定广告拍卖出价为目标。

## 背景

本文研究 CVR 预测。输入为用户特征 $x_u$ 和商品特征 $x_i$，所有特征合记为 $x$，目标是学习用户对该商品发生转化的概率。$y\in\{0,1\}$ 表示转化标签，$y=1$ 表示发生转化，否则 $y=0$。

![图 1 点击、转化与观测的时间关系](Capturing%20Delayed%20Feedback%20in%20Conversion%20Rate%20Prediction%20via%20Elapsed-Time%20Sampling_files/figure-1.png)

**图 1.** 延迟反馈任务中不同时间信息的示意图。橙点表示点击，蓝色方块表示转化，绿色短线表示观测时刻。三行自上而下依次为真负样本、假负样本和正样本。

理想情况下，在从真实分布 $p(x,y)$ 中取得的训练数据 $(x,y)$ 上训练 CVR 模型，进而优化以下理想损失。

$$
L_{\mathrm{ideal}}=\mathbb E_{(x,y)\sim p(x,y)}\ell(y,f_\theta(x)).
\tag{1}
$$

$f$ 是 CVR 模型函数，$\theta$ 是参数，$\ell$ 是分类损失。本文采用常用的交叉熵。但由于延迟反馈，训练数据的观测分布 $q(x,y)$ 往往偏离真实分布 $p(x,y)$，所以无法直接获得理想损失 $L_{\mathrm{ideal}}$。

为更准确地描述这一场景，图 1 给出三个时间点及相应的时间间隔。三个时间点分别为用户点击商品的点击时刻 $c_t$、转化行为发生的转化时刻 $v_t$，以及抽取训练样本的观测时刻 $o_t$。从 $c_t$ 到 $o_t$ 的间隔记为等待时长 $e$，从 $c_t$ 到 $v_t$ 的间隔记为反馈延迟 $h$。因此，当 $e>h$ 时，训练数据中的样本标为 $y=1$（正样本）。当 $e<h$ 时，一些实际为正的样本会被错标为 $y=0$（假负样本）。

## 所提方法

为灵活控制等待时长，我们假设它从分布 $p(e\mid x)$ 中抽取。接着建立一个概率模型，将等待时长分布 $p(e\mid x)$、转化延迟分布 $p(h\mid x,y=1)$ 和转化率 $p(y=1\mid x)$ 纳入同一框架。为无偏地估计实际的 CVR 预测目标，我们提出与等待时长采样方案相匹配的重要性加权方法。随后给出一种可在实践中估计重要性权重的方法，并分析估计引入的偏差，用以指导如何设计合适的等待时长分布 $p(e\mid x)$。

### 等待时长采样延迟反馈模型

为在获取准确反馈和保持模型新鲜度之间取得平衡，需要在建模过程中引入合适的等待时长。等待时长 $e$ 应服从依赖于 $x$ 的分布 $p(e\mid x)$。例如，用户购买高价商品往往需要更久的考虑时间，因此需要等待更久。一条点击 $x_i$ 到达后，从 $p(e\mid x_i)$ 中抽取等待时长 $e_i$。对样本 $x_i$ 等待 $e_i$ 后打标签，再用该样本训练。借助这个时长分布，我们提出 ES-DFM，按以下方式描述观测转化分布 $q(y\mid x)$ 与真实转化分布 $p(y\mid x)$ 之间的关系。

$$
\begin{aligned}
q(y=0\mid x)={}&p(y=0\mid x)\\
&+p(y=1\mid x)p(h>e\mid x,y=1).
\end{aligned}
\tag{2}
$$

$$
q(y=1\mid x)=p(y=1\mid x)p(h\le e\mid x,y=1).
\tag{3}
$$

其中

$$
\begin{aligned}
&p(h>e\mid x,y=1)\\
&\quad=\int_0^\infty\left[p(e\mid x)\int_e^\infty p(h\mid x,y=1)\,dh\right]de.
\end{aligned}
\tag{4}
$$

$$
\begin{aligned}
&p(h\le e\mid x,y=1)\\
&\quad=\int_0^\infty\left[p(e\mid x)\int_0^e p(h\mid x,y=1)\,dh\right]de.
\end{aligned}
\tag{5}
$$

模型训练时，有些最终会发生的转化尚未观察到。以前的 DFM、FSIW 等方法忽略了这些转化。我们认为，这些转化对延迟反馈任务很重要，因为正样本远少于负样本，并可能决定模型优化的方向。因此，在本文的方法中，一旦用户完成转化，就向模型发送一条带正标签的数据。如果该点击已经以假负样本的身份进入过训练，则插入正样本副本。随后按下式重新归一化 $q(y\mid x)$。

$$
q(y=0)=\frac{p(y=0)+p(y=1)p(h>e\mid y=1)}
{1+p(y=1)p(h>e\mid y=1)}.
\tag{6}
$$

$$
q(y=1)=\frac{p(y=1)}
{1+p(y=1)p(h>e\mid y=1)}.
\tag{7}
$$

为简洁起见，上式略去条件 $x$，即 $q(y=0)=q(y=0\mid x)$、$p(y=0)=p(y=0\mid x)$，其他项同理。插入延迟正样本后，样本总数以原样本数为单位增加 $p(y=1)p(h>e\mid y=1)$，因此用 $1+p(y=1)p(h>e\mid y=1)$ 归一化。负样本数保持不变，式（2）除以此归一化因子即得到式（6）。正样本数的增量为 $p(y=1)p(h>e\mid y=1)$，因此 $q(y=1)$ 的分子是 $p(y=1)p(h\le e\mid y=1)+p(y=1)p(h>e\mid y=1)$。利用 $p(h\le e\mid y=1)+p(h>e\mid y=1)=1$，即可得到式（7）。

### ES-DFM 的重要性权重

为在延迟反馈下无偏估计 CVR，我们通过重要性采样优化 $p(y\mid x)$ 下的期望（Bishop 2007）。首先给出重要性采样的理论背景。

$$
L_{\mathrm{ideal}}=\mathbb E_{(x,y)\sim p(x,y)}\ell(y,f_\theta(x))
\tag{8}
$$

$$
=\int p(x)\,dx\int p(y\mid x)\ell(y,f_\theta(x))\,dy
\tag{9}
$$

$$
=\int p(x)\,dx\int q(y\mid x)\frac{p(y\mid x)}{q(y\mid x)}
\ell(y,f_\theta(x))\,dy
\tag{10}
$$

$$
\approx\mathbb E_{(x,y)\sim q(x,y)}
\frac{p(y\mid x)}{q(y\mid x)}\ell(y,f_\theta(x))
\tag{11}
$$

$$
=L_{\mathrm{iw}}.
\tag{12}
$$

这里 $f$ 是 CVR 模型函数，$\theta$ 是参数。分类损失 $\ell$ 采用常用的交叉熵。注意，从式（10）到式（11）假设 $p(x)\approx q(x)$。延迟正样本的占比较小，因此这一近似较为合理。Ktena et al.（2019）也使用了这一近似。根据式（11），可用合适的权重 $w(x,y)=p(y\mid x)/q(y\mid x)$ 优化理想目标。接着给出所提等待时长采样分布下的重要性权重。由式（6）和（7）可得

$$
\frac{p(y=0\mid x)}{q(y=0\mid x)}
=[1+p_{\mathrm{dp}}(x)]p_{\mathrm{rn}}(x)
\tag{13}
$$

$$
\frac{p(y=1\mid x)}{q(y=1\mid x)}
=1+p_{\mathrm{dp}}(x).
\tag{14}
$$

其中

$$
p_{\mathrm{dp}}=p(y=1)p(h>e)
\tag{15}
$$

$$
p_{\mathrm{rn}}=\frac{p(y=0)}
{p(y=0)+p(y=1)p(h>e)}.
\tag{16}
$$

$p_{\mathrm{dp}}(x)$ 称为延迟正样本概率，表示一条原始样本会成为需要插入正样本副本的点击的概率。$p_{\mathrm{rn}}(x)$ 称为真负样本概率，表示某条观测负样本的真实标签为负、最终不会转化的概率。

结合式（8）至式（14），得到重要性加权的 CVR 损失。

$$
\begin{aligned}
L^n_{\mathrm{iw}}=-\sum_{(x_i,y_i)\in\widetilde D}\Bigl[
&y_i[1+p_{\mathrm{dp}}(x_i)]\log f_\theta(x_i)\\
&+(1-y_i)[1+p_{\mathrm{dp}}(x_i)]p_{\mathrm{rn}}(x_i)\log(1-f_\theta(x_i))
\Bigr].
\end{aligned}
\tag{17}
$$

其中 $\widetilde D$ 是从等待时长采样分布 $q(x,y)$ 中取得的训练数据。

> **译注**　式（15）、（16）中 $p(h>e)$ 沿用原文简写，表示式（4）中在给定 $x,y=1$ 时对抽取的等待时长求平均后的尾部概率。式（17）补写了方括号，以明确交叉熵的整体负号和求和范围。原文版面省略了这一分组，式（13）、（14）、补充材料的推导及作者代码均支持此读法。

### 重要性权重的估计

用重要性采样解决延迟反馈问题的难点在于，需要估计重要性权重 $w(x,y)$。

根据式（13）和（14），我们将 $w(x,y)$ 分解为 $p_{\mathrm{dp}}(x)$ 和 $p_{\mathrm{rn}}(x)$ 两部分，并用两个二分类器估计这两个概率。分类器 $f_{\mathrm{dp}}$ 预测样本是延迟正样本的概率（式（15）），分类器 $f_{\mathrm{rn}}$ 预测观测负样本是真负样本的概率（式（16））。$f_{\mathrm{dp}}(x)$ 和 $f_{\mathrm{rn}}(x)$ 采用与 CVR 预测模型相同的网络架构。

构建训练数据时，对每条样本 $(x_i,y_i)$，从 $p(e\mid x_i)$ 中抽取等待时长 $e$。对 $f_{\mathrm{dp}}$，延迟正样本标为 1，其余样本标为 0。对 $f_{\mathrm{rn}}$，排除观测时已是正例的样本，将真负样本标为 1，延迟正样本标为 0。实践中，可以从一条延后到达的数据流拿到所需标签，例如延后 30 天以保证标签准确性。样本筛选可通过损失函数的掩码实现，所以我们用共享网络在流式训练中联合训练 $f_{\mathrm{rn}}$ 和 $f_{\mathrm{dp}}$。

重要性采样涉及两个概率相除，通常容易产生较高的方差。我们的方法较不容易引入很大的方差，这取决于如何计算重要性权重 $p(y\mid x)/q(y\mid x)$。对某些 $(x,y)$，若 $q(y\mid x)\ll p(y\mid x)$，上述比值很大，这往往是重要性采样出现高方差的主要原因。本文用延迟正样本率 $p_{\mathrm{dp}}$ 和真负样本率 $p_{\mathrm{rn}}$ 估计重要性权重（见式（17）），这两个量都是概率，取值位于 $[0,1]$。

### 估计权重的偏差分析

使用理想的 $p_{\mathrm{dp}}$ 和 $p_{\mathrm{rn}}$ 时，式（17）的重要性加权损失是无偏的。不过，使用 $f_{\mathrm{dp}}$ 和 $f_{\mathrm{rn}}$ 估计重要性权重可能引入偏差。将式（17）中的理想概率替换为估计值并优化损失，预测概率 $f(x)$ 收敛到

$$
f(x)=\frac{p(y=1\mid x)}
{p(y=1\mid x)+p_{\mathrm{neg}}(x)f_{\mathrm{rn}}(x)}
\tag{18}
$$

$$
p_{\mathrm{neg}}(x)=p(y=0\mid x)+p(y=1\mid x)p(h>e\mid x).
\tag{19}
$$

**证明概要。** 对式（17）关于 $f$ 求偏导并令其为零。详细证明见补充材料<sup><a id="fn-link-sup-method" href="#fn-supplement">‡</a></sup>。

由式（18）和（19）可得到以下观察，用来指导设计合适的等待时长采样分布 $p(e\mid x)$。

- 若 $f_{\mathrm{rn}}$ 完全准确，即 $f_{\mathrm{rn}}=p_{\mathrm{rn}}$，则 $f(x)=p(y=1\mid x)$，因而没有偏差。但实践中 $f_{\mathrm{rn}}$ 是用历史数据学习的，通常存在偏差。
- 式（18）和（19）表明，偏差还与 $p(y=1\mid x)$ 有关。因此，转化率的绝对值较大时，$f_{\mathrm{rn}}$ 引入的偏差可能更大。
- 可以通过采样分布 $p(e\mid x)$ 控制偏差。若等待时间较长，$p(h>e)$ 会变小，于是 $p(y=0)+p(y=1)p(h>e)$ 会接近 $p(y=0\mid x)$。由于假负样本变少，$f_{\mathrm{rn}}$ 会更接近 1，因此 $p_{\mathrm{neg}}(x)f_{\mathrm{rn}}(x)$ 会更接近 $p(y=0\mid x)$。

因此，我们可以通过控制等待时长分布 $p(e\mid x)$ 来降低偏差。这是实现前述取舍的核心，也是现有方法所缺少的部分。

## 实验<sup><a id="experiment-note-code" href="#fn-code">*</a></sup>

为评估所提模型，我们设计了一组实验来回答以下研究问题。

- **RQ1**　在流式 CVR 预测任务中，ES-DFM 与先进模型相比表现如何？
- **RQ2**　选择不同的等待时长会怎样影响表现？数据集上的最佳等待时长是多少？
- **RQ3**　流式训练中的错标样本如何影响重要性加权方法？
- **RQ4**　ES-DFM 在线上推荐系统中表现如何？

### 数据集

**公开数据集。** 我们使用 Chapelle（2014）采用的 Criteo 数据集<sup><a id="experiment-note-data" href="#fn-data">†</a></sup>评估所提方法。该数据集来自 Criteo 在 60 天内的真实流量，记录点击后的转化。每条样本由一组经过哈希处理的类别特征和少量连续特征描述。此外，还记录点击时间戳，以及在发生转化时的转化时间戳。Criteo 数据集的统计信息见表 1。

**淘宝数据集。** 我们从淘宝系统的每日点击和转化日志中收集了 14 天内的 $98\times 10^8$ 条样本。样本包含用户特征、商品特征及用于 CVR 任务的标签（即点击或转化）。商品的特征集由若干类别特征和连续特征组成。淘宝数据集的统计信息见表 1。

**数据预处理。** 我们将公开数据集和匿名数据集各均分为两部分。第一部分用于模型预训练，得到初始化良好的 CVR 预测模型。第二部分用于模拟数据流，评估各对比方法。

**表 1.** Criteo 和淘宝数据集统计。

| 数据集 | 用户数 | 商品数 | 类别特征数 | 连续特征数 | 转化数 | 样本数 | 平均 CVR | 日志周期 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Criteo | — | 5,443 | 9 | 8 | 3,619,801 | 15,898,883 | 0.2269 | 60 天 |
| 淘宝 | 2.5 亿 | 8 亿 | 12 | 10 | 3.2 亿 | 98 亿 | 0.03273 | 14 天 |

### 评价指标

我们采用 CVR 预测任务中广泛使用的三个指标（Ni et al. 2018；Zhou et al. 2019；Ktena et al. 2019；Yasui et al. 2020），从不同角度评估模型性能。第一个指标是 ROC 曲线下面积（AUC），用于评估转化和未转化样本之间的成对排序表现。第二个指标是精确率–召回率曲线下面积（PR-AUC），在 CVR 预测这类类别不均衡的任务中比 AUC 更敏感（Yasui et al. 2020）。最后一个指标是负对数似然（NLL），对 CVR 预测值的大小敏感（Chapelle 2014）。在 CPA 模式下，预测概率很重要，因为它直接用于计算一次广告曝光的价值。

### 流式实验协议

我们为流式 CVR 预测设计了一种实验评估方法，用来充分验证不同方法在在线学习场景下的表现。

本文按点击时间戳将流式数据切分为多个数据集，每个数据集包含一小时的数据。按照工业系统的在线训练方式，先用第 $t$ 小时的数据训练，在第 $t+1$ 小时的数据上测试。然后用第 $t+1$ 小时的数据训练，在第 $t+2$ 小时的数据上测试，如此继续。训练数据经过重建，包含假负样本，评估数据采用原始数据。因此，我们汇报各小时评估指标的加权结果，用于验证各方法在流式数据上的总体表现。

### 对比方法

我们将所提方法与以下先进方法比较。

- **Pre-trained（预训练模型）**　未经微调的 CVR 模型。
- **Vanilla Finetune（常规微调模型）**　在预训练模型的基础上使用流式数据微调，作为基线方法。
- **Delayed Feedback Model（DFM，延迟反馈模型）**（Chapelle 2014）　在预训练模型的基础上采用延迟反馈损失微调。
- **Fake Negative Weighted（FNW，假负样本加权）**（Ktena et al. 2019）　在预训练模型的基础上采用假负样本加权损失微调。
- **Fake Negative Calibration（FNC，假负样本校准）**（Ktena et al. 2019）　在预训练模型的基础上采用假负样本校准损失微调。
- **Feedback Shift Importance Weighting（FSIW，反馈偏移重要性加权）**（Yasui et al. 2020）　使用 FSIW 损失和预训练的辅助模型微调 CVR 模型。
- **Elapsed-Time Sampling Delayed Feedback Model（ES-DFM，等待时长采样延迟反馈模型）**　本文所提方法，力求保持模型新鲜度，同时减少引入的偏差。

我们还报告了 **Oracle\*** 模型的表现。假设在点击时就已知道转化标签，模型使用真实标签进行微调。此时不存在延迟反馈，作者将这一结果视为可实现提升的上界。星号表示 Oracle\* 不属于基线方法。

### 参数设置

为保证公平比较，我们仔细调节所有对比方法的超参数。数值特征和类别特征的特征工程采用 Chapelle（2014）的设置。本文主要关注延迟反馈问题，因此模型采用简单的多层感知机，各模型的隐藏层宽度固定为 $[256,256,128]$。激活函数为 Leaky ReLU，每个隐藏层之后接一个 BatchNorm 层（Ioffe and Szegedy 2015），以加速学习。优化器采用 Adam（Kingma and Ba 2015），学习率为 $10^{-3}$，$L_2$ 正则化强度为 $10^{-6}$。篇幅所限，对比方法的详细设置见补充材料<sup><a id="fn-link-sup-experiments" href="#fn-supplement">‡</a></sup>。

### 如何选择 $p(e\mid x)$

等待时长采样分布 $p(e\mid x)$ 可以根据专家知识和前述偏差分析设计。例如，用户购买高价商品时需要考虑更久，相应地需要更长的等待时长。但公开数据集已经匿名化，价格档位等信息不可用。为了在流式设置中验证引入 $p(e\mid x)$ 的有效性，我们采用简化实现。

具体而言，设 $p(e=c\mid x)=1$，其中 $c$ 是常数，即 $p(e\mid x)$ 退化为狄拉克分布。这有两个好处。第一，可以用单一参数 $c$ 在获取准确反馈与保持模型新鲜度之间取得平衡。第二，我们可以在公开数据集上实验不同的 $c$，实验表明，选择最佳的 $c$ 可以显著提升表现。我们也在私有数据集上调节 $c$，并报告 $c=1$ 时取得的最佳结果。

### 标准流式实验（RQ1）

**表 2.** 所提模型和基线模型在 AUC、PR-AUC、NLL 上的表现比较。粗体标出每列最优值，下划线标出所有基线方法中的最优值。指标值后的 \* 表示使用 $t$ 检验，以 0.05 为显著性阈值，与最佳基线相比有显著提升。R-AUC、R-PR-AUC 和 R-NLL 表示在延迟反馈造成的性能差距中，方法弥合的比例。

<table>
<thead>
<tr><th rowspan="2">方法</th><th colspan="6">Criteo 数据集</th><th colspan="6">淘宝数据集</th></tr>
<tr><th>AUC</th><th>PR-AUC</th><th>NLL</th><th>R-AUC</th><th>R-PR-AUC</th><th>R-NLL</th><th>AUC</th><th>PR-AUC</th><th>NLL</th><th>R-AUC</th><th>R-PR-AUC</th><th>R-NLL</th></tr>
</thead>
<tbody>
<tr><td>Pre-trained</td><td>0.8307</td><td>0.6251</td><td><u>0.4009</u></td><td>-0.9212</td><td>-0.2058</td><td><u>0.2139</u></td><td>0.8731</td><td>0.6525</td><td>0.1156</td><td>-1.0374</td><td>-0.5217</td><td>-0.2419</td></tr>
<tr><td>Vanilla</td><td><u>0.8376</u></td><td>0.6288</td><td>0.4047</td><td><u>0.0000</u></td><td>0.0000</td><td>0.0000</td><td>0.8842</td><td>0.6645</td><td>0.1141</td><td>0.0000</td><td>0.0000</td><td>0.0000</td></tr>
<tr><td>Oracle*</td><td>0.8450</td><td>0.6469</td><td>0.3868</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>0.8949</td><td>0.6875</td><td>0.1079</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
<tr><td>DFM</td><td>0.8132</td><td>0.5784</td><td>1.2599</td><td>-3.2581</td><td>-2.7833</td><td>-47.645</td><td>0.8702</td><td>0.6471</td><td>0.1271</td><td>-1.3084</td><td>-0.7565</td><td>-2.0968</td></tr>
<tr><td>FSIW</td><td>0.8290</td><td>0.6189</td><td>0.4099</td><td>-1.1432</td><td>-0.5479</td><td>-0.2891</td><td>0.8735</td><td>0.6591</td><td>0.1149</td><td>-0.9971</td><td>-0.2348</td><td>-0.1290</td></tr>
<tr><td>FNC</td><td>0.8373</td><td>0.6267</td><td>0.4382</td><td>-0.0393</td><td>-0.1147</td><td>-1.8646</td><td><u>0.8851</u></td><td>0.6669</td><td>0.1142</td><td><u>0.0841</u></td><td>0.1043</td><td>-0.0161</td></tr>
<tr><td>FNW</td><td>0.8373</td><td><u>0.6313</u></td><td>0.4033</td><td>-0.0308</td><td><u>0.1400</u></td><td>0.0773</td><td>0.8845</td><td><u>0.6672</u></td><td><u>0.1137</u></td><td>0.0280</td><td><u>0.1174</u></td><td><u>0.0645</u></td></tr>
<tr><td>ES-DFM</td><td><strong>0.8402*</strong></td><td><strong>0.6393*</strong></td><td><strong>0.3924*</strong></td><td><strong>0.3560</strong></td><td><strong>0.5799</strong></td><td><strong>0.6831</strong></td><td><strong>0.8895*</strong></td><td><strong>0.6762*</strong></td><td><strong>0.1112*</strong></td><td><strong>0.4953</strong></td><td><strong>0.5087</strong></td><td><strong>0.4677</strong></td></tr>
</tbody>
</table>

> **译注**　表 2 沿用原表数值和标记。粗体列最优的比较范围排除了作为参照上界的 Oracle\*。

表 2 显示，所提方法相对于所有基线均有显著改进，达到当时的先进水平。还能得到以下观察。第一，DFM 和 FSIW 在公开数据集和淘宝数据集上都弱于 Vanilla 基线。作者认为，DFM 难以收敛，因此在流式 CVR 预测中表现不佳。FSIW 则不支持在后来发生转化时纠正数据，而这种纠正对于延迟反馈很重要。第二，在大多数情况下，FNC 和 FNW 优于 Vanilla。尤其是 FNW 在 PR-AUC 和 NLL 上均优于基线，与 Ktena et al.（2019）报告的结果一致。第三，现有方法在 AUC 上改进有限，本文方法则在 Criteo 和淘宝数据集上分别比最佳基线提升 0.26% 和 0.44%。Zhou et al.（2018）报告 DIN 将 AUC 提高了 1.13%，线上 CTR 改进了 10.0%，说明较小的离线 AUC 改进也可能带来显著的线上 CTR 提升。在我们的实践中，对于先进的 CVR 预测模型，即使 AUC 只提升 0.1%，也是可观的，并能带来显著的线上提升。

我们进一步分析解决延迟反馈可以带来的最大收益，将其定义为 Oracle 模型与 Vanilla 基线之间的性能差距。处理延迟反馈的方法旨在缩小这一差距。我们汇报三个反映差距缩小程度的相对指标，分别是相对 AUC（R-AUC）、相对 PR-AUC（R-PR-AUC）和相对 NLL（R-NLL）。如表 2 所示，相比其他方法，所提方法能显著缩小延迟反馈造成的差距。当延迟反馈造成的差距较大时，绝对改进也更大。

### 等待时长的影响（RQ2）

![图 2 等待时长对 AUC、PR-AUC 和 NLL 的影响](Capturing%20Delayed%20Feedback%20in%20Conversion%20Rate%20Prediction%20via%20Elapsed-Time%20Sampling_files/figure-2.png)

**图 2.** 等待时长对效果的影响。用参数 $c$ 控制等待时长，它对应横轴的取值，单位为小时。

为验证选择不同等待时长的效果，我们在 Criteo 数据集上对不同的 $c$ 进行了实验。图 2 表明，Criteo 数据集上的最佳 $c$ 约为 15 分钟，此时可以观察到约 35% 的转化。更大或更小的 $c$ 都会降低表现。随着 $c$ 变小，效果缓慢下降，表明重要性加权模型引入的偏差较小。随着 $c$ 变大，效果下降得更快，说明此时数据新鲜度更重要。$c$ 大于 1 小时时，表现会明显受损。

### 稳健性实验（RQ3）

![图 3 标签扰动强度对各方法的影响](Capturing%20Delayed%20Feedback%20in%20Conversion%20Rate%20Prediction%20via%20Elapsed-Time%20Sampling_files/figure-3.png)

**图 3.** 抗扰动实验。横轴为扰动强度，控制被翻转的正样本比例。

在延迟反馈场景中，同一样本可能被标为负样本，也可能被标为正样本。这与含噪标签学习（Natarajan et al. 2013）密切相关，后者有一部分标签被随机翻转。我们假设，处理延迟反馈的方法既要纠正错误标签，也应在标签尚未得到纠正或纠正失败时减少它们的负面影响。例如，权重模型偏离较大时，偏差可能很大，从而导致纠正失败。因此，我们做了稳健性实验。

在流式数据集中，随机抽取占全体正样本比例为 $d$ 的样本，再为每条选中的正样本随机抽取一个负样本，交换两者的标签、点击时刻和支付时刻。预训练数据集保持原样，因此初始 CVR 模型和预训练的重要性加权模型不受扰动。我们用不同的扰动强度 $d$ 进行实验，结果见图 3。与 FNW 和 FSIW 相比，所提方法更能抵抗扰动，而且随着扰动增强，性能差距进一步扩大，NLL 上尤其明显。关于 FNW 和 FSIW 稳健性较弱的直观解释，见补充材料<sup><a id="fn-link-sup-robustness" href="#fn-supplement">‡</a></sup>。

### 线上评估（RQ4）

我们在自有的线上评估框架中进行了 A/B 测试，观察到稳定的性能提升。与最佳基线相比，7 天窗口内 AUC 提升 0.3%，CVR 提升 0.7%，商品交易总额（GMV）提升 1.8%。GMV 按成交商品数量与各自价格的乘积计算。线上 A/B 测试结果与离线流式评估一致，表明 ES-DFM 在工业系统中有效。

## 结论

过去尚未有人在流式训练场景下考虑标签准确性与模型新鲜度之间的取舍。在流式设置中，等待多久是方法主动做出的决策，而在离线设置中，它是数据被动带来的特征。本文提出等待时长分布，以便在标签准确性和模型新鲜度之间取得平衡，解决流式 CVR 预测中的延迟反馈问题。我们在等待时长采样分布下，通过重要性采样优化真实转化分布下的期望。此外，我们提出了更贴近实际工业应用的严格流式训练和测试协议。最后，大量实验展示了所提方法的优势。

## 原文脚注

- <a id="fn-author-1"></a> **\*** Jia-Qi Yang 在阿里巴巴实习期间完成这项工作。[返回作者](#author-note-1)
- <a id="fn-author-2"></a> **†** De-Chuan Zhan 和 Xiang Li 是通信作者。本工作得到国家自然科学基金（61773198、6163000043、61921006、61751306）资助。[返回 Xiang Li](#author-note-2a) · [返回 De-Chuan Zhan](#author-note-2b)
- <a id="fn-code"></a> **\*** 用于复现公开数据集结果的代码由作者发布。[代码仓库](https://github.com/ThyrixYang/es_dfm) · [返回实验](#experiment-note-code)
- <a id="fn-data"></a> **†** 作者说明 Criteo 提供的[原始链接](https://labs.criteo.com/2013/12/conversion-logs-dataset/)已失效，因此在[代码仓库](https://github.com/ThyrixYang/es_dfm)提供数据副本。使用该数据集需遵循 Criteo 的使用条款。[返回数据集](#experiment-note-data)
- <a id="fn-supplement"></a> **‡** 一些实验细节和讨论见[补充材料](https://github.com/ThyrixYang/es_dfm/blob/master/aaai21_sup.pdf)。[返回偏差分析](#fn-link-sup-method) · [返回参数设置](#fn-link-sup-experiments) · [返回稳健性实验](#fn-link-sup-robustness)

## 参考文献

Bishop, C. M. 2007. Pattern recognition and machine learning. Springer.

Cesa-Bianchi, N.; Gentile, C.; and Mansour, Y. 2019. Delay and cooperation in nonstochastic bandits. The Journal of Machine Learning Research 20(1): 613–650.

Chapelle, O. 2014. Modeling delayed feedback in display advertising. In KDD, 1097–1105. ACM.

Chapelle, O.; Manavoglu, E.; and Rosales, R. 2014. Simple and scalable response prediction for display advertising. TIST 5(4): 1–34.

Guo, L.; Yin, H.; Wang, Q.; Chen, T.; Zhou, A.; and Quoc Viet Hung, N. 2019. Streaming session-based recommendation. In KDD, 1569–1577.

Ioffe, S.; and Szegedy, C. 2015. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. In ICML, 448–456. PMLR.

John D. Kalbfleisch, R. L. P. 2002. The Statistical Analysis of Failure Time Data.

Joulani, P.; György, A.; and Szepesvári, C. 2013. Online Learning under Delayed Feedback. In ICML, 1453–1461. JMLR.org.

Jugovac, M.; Jannach, D.; and Karimi, M. 2018. Streamingrec: a framework for benchmarking stream-based news recommenders. In Recsys, 269–273.

Kingma, D. P.; and Ba, J. 2015. Adam: A method for stochastic optimization. In ICLR.

Ktena, S. I.; Tejani, A.; Theis, L.; Myana, P. K.; Dilipkumar, D.; Huszár, F.; Yoo, S.; and Shi, W. 2019. Addressing delayed feedback for continuous training with neural networks in CTR prediction. In RecSys, 187–195. ACM.

Lee, K.-c.; Orten, B.; Dasdan, A.; and Li, W. 2012. Estimating conversion rate in display advertising from past erformance data. In KDD, 768–776. ACM.

Ma, X.; Zhao, L.; Huang, G.; Wang, Z.; Hu, Z.; Zhu, X.; and Gai, K. 2018. Entire space multi-task model: An effective approach for estimating post-click conversion rate. In SIGIR, 1137–1140.

Mandel, T.; Liu, Y.-E.; Brunskill, E.; and Popovic, Z. 2015. The Queue Method: Handling Delay, Heuristics, Prior Data, and Evaluation in Bandits. In AAAI, 2849–2856.

Natarajan, N.; Dhillon, I. S.; Ravikumar, P.; and Tewari, A. 2013. Learning with Noisy Labels. In NIPS.

Ni, Y.; Ou, D.; Liu, S.; Li, X.; Ou, W.; Zeng, A.; and Si, L. 2018. Perceive Your Users in Depth: Learning Universal User Representations from Multiple E-commerce Tasks. In KDD, 596–605.

Vernade, C.; György, A.; and Mann, T. A. 2020. Non-Stationary Delayed Bandits with Intermediate Observations. In ICML. PMLR.

Yasui, S.; Morishita, G.; Fujita, K.; and Shibata, M. 2020. A Feedback Shift Correction in Predicting Conversion Rates under Delayed Feedback. In WWW ’20: The Web Conference 2020, 2740–2746. ACM / IW3C2.

Yoshikawa, Y.; and Imai, Y. 2018. A Nonparametric Delayed Feedback Model for Conversion Rate Prediction.

Zhou, G.; Mou, N.; Fan, Y.; Pi, Q.; Bian, W.; Zhou, C.; Zhu, X.; and Gai, K. 2019. Deep interest evolution network for click-through rate prediction. In AAAI, volume 33, 5941–5948.

Zhou, G.; Zhu, X.; Song, C.; Fan, Y.; Zhu, H.; Ma, X.; Yan, Y.; Jin, J.; Li, H.; and Gai, K. 2018. Deep interest network for click-through rate prediction. In KDD, 1059–1068. ACM.
