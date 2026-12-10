# 推荐系统中利用点击后信息的广义延迟反馈模型

*Generalized Delayed Feedback Model with Post-Click Information in Recommender Systems*

**Jia-Qi Yang** · **De-Chuan Zhan**<sup><a id="author-note" href="#fn-author">*</a></sup>

南京大学计算机软件新技术国家重点实验室，中国南京 210023  
yangjq@lamda.nju.edu.cn · zhandc@nju.edu.cn

第 36 届神经信息处理系统大会（NeurIPS 2022）。[本地原文 PDF](Generalized%20Delayed%20Feedback%20Model%20with%20Post-Click%20Information%20in%20Recommender%20Systems.pdf) · [arXiv:2206.00407v2](https://arxiv.org/abs/2206.00407v2)（2022 年 11 月 24 日）· [会议论文与补充材料](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a7f90da65dd41d699d00e95700e6fa1e-Abstract.html)

## 摘要

转化率预测是基于机器学习的推荐系统中的一个基本问题，例如预测用户购买某件商品的概率。然而，准确的转化标签往往要在很久之后才能确定，这会影响推荐系统的时效性。以往研究主要利用提前发生的转化来缓解这类延迟反馈。本文表明，用户点击后的行为同样包含与转化率预测有关的信息，可以用来提高时效性。我们提出广义延迟反馈模型（Generalized Delayed Feedback Model，GDFM），将点击后行为和早期转化统一视为随机的点击后信息，从而高效地进行流式训练。基于 GDFM，我们进一步提出一个视角，将延迟反馈引起的性能差距归因于时间差距和采样差距。受这一分析启发，我们提出结合时间距离与样本复杂度衡量点击后信息的质量，据此给训练目标重新加权，使信息丰富且及时的信号获得更高权重。我们用公开数据集验证了分析，实验结果证实了方法的有效性。

## 1 引言

随着按转化付费（CPA）模式普及，转化率（CVR）预测已经成为展示广告的核心问题 [1–3]。在 CPA 模式下，广告主针对预先定义的用户行为出价，例如购买或下载。希望提高销量的在线零售商也有类似需求 [4]，他们需要向用户推荐转化率较高的商品。然而，购买等转化行为可能在点击后很久才发生 [5]，导致转化标签延后。在迅速变化的市场中，用户和商品特征每秒都在更新，延迟反馈带来的不利影响也更显著。因此，近年来大量研究关注如何在反馈延迟时及时更新 CVR 模型 [5–11]。

点击之后，转化会逐步显现。以往文献主要关注较早可以获得的转化标签。将早期转化插入训练流，也会引入许多假负样本 [6]，也就是最终会转化但目前还未转化的样本。为减轻假负样本的不利影响，Chapelle [5] 提出延迟反馈模型（DFM），同时建模转化率和预期的转化延迟，再通过最大化观测标签的似然训练模型。后续工作引入核方法估计分布 [12] 和表达能力更强的神经网络 [10, 13, 14]，进一步改进了 DFM。不过，这类方法需要维护时间跨度较长的离线数据集，在大规模推荐系统中会影响训练效率 [6]。

为了高效地进行流式训练，Ktena 等人 [6] 提出在点击样本到达后先插入负样本，在观察到该点击转化时再插入一条正样本副本，并通过重要性采样 [15] 校正假负样本。后续方法使用不同的采样策略，进一步改进了基于重要性采样的方法 [7–9, 16]。

实际推荐系统除了记录转化标签，还记录许多与转化有关的事件 [17–19]。例如，用户点击某个商品后，可能决定将其加入购物车。统计数据表明，这类点击后行为与转化有很强的联系。进入购物车的商品约有 12% 最终被买下，未进入购物车的商品最终被购买的比例不到 2% [17]。直观上，点击后行为的延迟通常比转化短，利用这类行为有望缓解 CVR 预测中的延迟反馈问题。但加入点击后行为后，行为与转化之间的关系比只考虑转化时更复杂。延迟反馈下的流式训练进一步增加了难度。

本文提出广义延迟反馈模型（GDFM），扩展 DFM [5]，将点击后行为和早期转化纳入同一模型。基于 GDFM，我们提出理解延迟反馈学习的新视角。作者认为，在延迟反馈问题中使用点击后信息进行训练，从三个方面区别于传统学习问题。（i）通过点击后行为估计转化率，比直接使用转化标签需要更多样本，因此样本复杂度十分重要。（ii）点击后行为携带的是过去分布的信息，会引入时间差距。（iii）点击后行为给出的信号具有很强的随机性，会造成目标模型的训练方差较大，甚至损害转化率预测。

受上述分析启发，我们提出三点做法。（i）用条件熵衡量点击后行为所携带的信息，并用实验显示它与估计转化率的样本复杂度有关。（ii）用时间延迟衡量分布的时间差距。（iii）用在过去数据分布上训练的模型构造正则项，稳定流式训练。我们在含延迟反馈的公开数据集上，采用流式训练与评估协议开展多组实验，实验结果验证了所提方法的有效性。主要贡献如下。

- 提出广义延迟反馈模型 GDFM，支持转化标签以外的多种用户行为，以及用户行为任意设定的揭示时点。
- 从新的角度分析延迟反馈，将高效利用用户行为的困难归因于采样差距和时间差距。
- 根据分析提出重加权方法，选择性地强调信息更丰富的用户行为，以改善表现。与基线相比，所提方法获得稳定提升。

## 2 背景

推荐系统从用户行为序列中采集数据流。不失一般性，这里以电子商务搜索引擎为例。展示广告 [2, 3] 和个性化推荐 [4] 也适用类似流程。用户搜索关键词时，搜索引擎会为其提供若干商品。其中一个「用户、关键词、商品」三元组称为一次曝光，对应一个样本 $\mathbf x$。浏览商品详情页后，用户可能购买商品。用户点击后购买的概率就是转化率（CVR）。转化也可以是注册账号、下载游戏等其他期望的用户行为。不失一般性，下文只考虑一种转化，所提方法无需修改也可用于多类别转化 [20]。如果曝光样本 $\mathbf x$ 最终转化，标签为 $y=1$，否则为 $y=0$。$\mathbf x$ 的转化率对应 $p(y=1\mid\mathbf x)$。

在实际推荐系统中，$p(\mathbf x)$ 和 $p(y\mid\mathbf x)$ 的变化很快。例如，促销开始时，大幅打折商品的转化率可能陡增，而促销每天都可能发生。CVR 模型需要及时更新以捕捉分布变化。

![图 1 代理反馈损失及 GDFM 网络结构](Generalized%20Delayed%20Feedback%20Model%20with%20Post-Click%20Information%20in%20Recommender%20Systems_files/figure-1.png)

**图 1.** （a）第 $j$ 项行为 $a_j$ 的代理反馈损失。（b）GDFM 的神经网络结构。

然而，真实转化标签只能在很长的延迟后取得。许多用户在点击事件 $\mathbf x$ 后数天才购买 [5]。通常需要等待足够长的时间，例如 30 天 [5]，才能将样本标为负例。记转化标签的等待时长为 $\delta_y$。除转化标签外，我们用 $a_j$（$j\in\{1,\ldots,m\}$）表示点击后的行为。每项行为 $a_j$ 配有一个揭示时点 $\delta_j$，表示在点击后等待 $\delta_j$ 时可以确定 $a_j$。例如，可以在点击 10 分钟（$\delta_j$）后查询数据库，判断用户是否已将商品加入购物车。若已经加购，则 $a_j=1$，否则 $a_j=0$。一种行为可以有多个揭示时点，例如在 10 分钟、30 分钟和 1 小时后分别查询加购信息。由于揭示时点不同，在模型中将它们视为不同的行为信号。揭示转化标签也可以视为一种行为。

为描述数据分布随时间变化的特点，记时刻 $t$ 的数据分布为 $p^t(\mathbf x,y)=p^t(\mathbf x)p^t(y\mid\mathbf x)$。我们的目标是训练参数为 $\theta$ 的模型 $q_\theta(y\mid\mathbf x)$，预测时刻 $t$ 的 $p^t(y\mid\mathbf x)$。若数据分布没有偏移，可以直接对 $p^t$ 采样并优化似然。但存在延迟反馈时，最新可用的标签也滞后了 $\delta_y$。因此，仅用已经取得标签的数据训练会得到 $q_\theta(y\mid\mathbf x)=p^{t-\delta_y}(y\mid\mathbf x)$。

## 3 广义延迟反馈模型

我们提出以下广义延迟反馈模型，描述样本特征 $\mathbf x$、转化标签 $y$、点击后行为 $\mathbf a$、行为揭示时点 $\boldsymbol\delta$ 与时刻 $t$ 的数据分布之间的关系。

$$
p^t(\mathbf x,y,\mathbf a,\boldsymbol\delta)
=p^t(y\mid\mathbf x)\,p(\mathbf a\mid\mathbf x,y,\boldsymbol\delta)\,p(\boldsymbol\delta)\,p^t(\mathbf x).
\tag{1}
$$

这一表达统一了此前的延迟反馈模型 [5, 10–12]，并支持更一般的反馈和揭示时点。$p^t(y\mid\mathbf x)$ 是目标 CVR 分布。原文把该分布的参数化设定为无需以用户行为 $\mathbf a$ 为输入，便于将模型接入现有 CVR 预测框架。为描述点击后行为，我们引入行为分布 $p(\mathbf a\mid\mathbf x,y,\boldsymbol\delta)$，它依赖样本特征 $\mathbf x$、转化标签 $y$ 和揭示时点 $\boldsymbol\delta$。我们假设行为分布固定，或其变化明显慢于 $p^t(y\mid\mathbf x)$，因此没有为行为分布加上时间指标 $t$。

这一假设对延迟反馈学习十分关键，因为点击后行为与转化之间的关系需要保持稳定，行为才能提供有用的信息。此前文献也隐含类似假设，例如转化延迟可以预测 [5]，或损失函数依赖于在本文框架下相对稳定的点击后行为分布 [7–9]。我们的表达将行为分布和转化分布拆开，使该假设显式化，并可以在此基础上继续分析。

还可以采用一种更直观的定义，即 $p^t(\mathbf x,y,\mathbf a,\boldsymbol\delta)=p^t(\mathbf a\mid\mathbf x,\boldsymbol\delta)p(y\mid\mathbf x,\mathbf a,\boldsymbol\delta)p(\boldsymbol\delta)p(\mathbf x)$。这种方法在预测时需要对 $\mathbf a$ 和 $\boldsymbol\delta$ 求和。补充材料对此进行了讨论。我们进一步引入点击后行为的揭示时点分布 $p(\boldsymbol\delta)$，并设定其独立于其他变量。以往文献也将 $\delta$ 称为等待时长（elapsed time）[5, 8]。通过设定揭示时点，可以在可控的时间 $\delta$ 将行为信息送入训练。$\delta$ 通常小于 $\delta_y$，从而可以更早更新模型。下一节介绍 GDFM 的流式训练方法。

> **译注**　式（1）用 $p^t(y\mid\mathbf x)$ 表示预测阶段直接输出的边缘条件分布。行为与标签的统计关联仍由 $p(\mathbf a\mid\mathbf x,y,\boldsymbol\delta)$ 表达。正文所列替代分解最后一项写作 $p(\mathbf x)$，补充材料第 4 节式（1）写作 $p^t(\mathbf x)$。

### 3.1 训练 GDFM

我们引入行为预测模型 $q_\phi(\mathbf a\mid\mathbf x,y,\boldsymbol\delta)$，估计行为分布 $p(\mathbf a\mid\mathbf x,y,\boldsymbol\delta)$。将 CVR 预测模型记为 $q_\theta(y\mid\mathbf x)$，用来预测 $p^t(y\mid\mathbf x)$。在数据流中，式（1）所定义的信息不会在同一时刻全部可用，因此我们提出流式训练方法，在各个时间点使用届时可以获得的信息。设当前时间戳为 $t$，根据 $\mathbf a$ 和 $y$ 是否可用，分为以下几种情况。

**$\mathbf a,\mathbf x,y$ 均可用。** 当行为、特征和真实标签都已具备时，可以用下式训练行为预测模型 $q_\phi(\mathbf a\mid\mathbf x,y,\boldsymbol\delta)$。

$$
\mathcal L_{\mathrm{action}}
=-\mathbb E_{p^{t-\delta_y}}\log q_\phi(a_j\mid\mathbf x,y,\delta_j).
\tag{2}
$$

在 $p(a_j\mid\mathbf x,y,\delta_j)$ 不随 $t$ 变化的假设下，当 $p(a_j\mid\mathbf x,y,\delta_j)=q_\phi(a_j\mid\mathbf x,y,\delta_j)$ 时，式（2）的损失最小。

**$y,\mathbf x$ 可用。** 已知真实转化标签 $y$ 时，可以通过最小化交叉熵直接更新 CVR 模型。

$$
\mathcal L_{\delta_y}
=-\mathbb E_{p^{t-\delta_y}}\log q_{\theta_{t-\delta_y}}(y\mid\mathbf x).
\tag{3}
$$

当 $p^{t-\delta_y}(y\mid\mathbf x)=q_{\theta_{t-\delta_y}}(y\mid\mathbf x)$ 时，该损失最小。

**$\mathbf a,\mathbf x$ 可用。** 由于用户行为的等待时长 $\delta_j$ 小于转化标签的等待时长 $\delta_y$，一旦观察到用户行为，就可以更新 CVR 模型。在揭示时点 $\delta_j$ 观测到第 $j$ 项用户行为 $a_j$ 后，可以通过以下代理反馈损失更新预测模型 $q_\theta(y\mid\mathbf x)$。

$$
\begin{aligned}
\mathcal L'_{\delta_j}
&=-\mathbb E_{p^{t-\delta_j}}\log q(a_j\mid\mathbf x,\delta_j)\\
&=-\mathbb E_{p^{t-\delta_j}}\log\sum_y
q_\phi(a_j\mid\mathbf x,y,\delta_j)\,q_\theta(y\mid\mathbf x).
\end{aligned}
\tag{4}
$$

图 1（a）展示了这一损失。接下来要回答的是，优化式（4）是否有助于学习 $p^t(y\mid\mathbf x)$。

> **译注**　原文式（4）后的句子写作 $p^t(\mathbf x\mid y)$。结合本节开头、模型训练目标及第 3.2 节，正文译文按 $p^t(y\mid\mathbf x)$ 理解。

### 3.2 用点击后行为缩小延迟反馈差距

代理反馈损失的训练目标可以视为由不同行为组成的多任务学习问题。Hou 等人 [10] 和 Li 等人 [11] 也研究过这类做法。但存在延迟反馈的学习有别于普通多任务学习。因为不同时刻使用的是不同的数据分布，各任务之间会有内在冲突，可能损害目标任务 [10, 21]。以下各节分析这种影响。

#### 3.2.1 点击后行为可以提供信息

GDFM 使用的是 $t-\delta_j$ 的点击后行为，比 $t-\delta_y$ 的真实标签更新，因此有机会获得更好的表现。不过，优化式（4）能否改善 $q(y\mid\mathbf x)$ 的表现？不失一般性，考虑一个取值为 $a\in\{a_1,\ldots,a_k\}$ 的行为，并设

$$
p(a\mid\mathbf x)=\sum_y p(y\mid\mathbf x)p(a\mid\mathbf x,y),\qquad
y\in\{y_1,\ldots,y_n\},
$$

其中略去对 $\delta$ 的条件。假设能够准确估计 $p(a\mid\mathbf x)$，且 $k\ge n$，得到如下结论。

**引理 3.1。** 用矩阵 $\mathbf M_{\mathbf x}\in\mathbb R^{k\times n}$ 表示条件概率 $p(a\mid\mathbf x,y)$，其中 $(\mathbf M_{\mathbf x})_{ji}=p(a=a_j\mid\mathbf x,y=i)$。当且仅当 $\operatorname{rank}(\mathbf M_{\mathbf x})=n$ 时，可以从 $p(a\mid\mathbf x)$ 恢复 $p(y\mid\mathbf x)$。

**证明概要。** $p(a\mid\mathbf x)$ 是 $p(y\mid\mathbf x)$ 的线性变换，变换矩阵为 $\mathbf M_{\mathbf x}$。根据构造，方程存在解。$\operatorname{rank}(\mathbf M_{\mathbf x})=n$ 保证解唯一。

引理 3.1 说明利用点击后行为的好处。如果行为和目标之间的关系可预测，即可以用模型 $q(a\mid\mathbf x,y)$ 逼近 $p(a\mid\mathbf x,y)$，而且行为提供了足够信息，即 $\operatorname{rank}(\mathbf M)=n$，即使没有真实标签 $y$，也可以恢复目标分布。秩小于 $n$ 意味着矩阵的列向量线性相关，作者认为这种情况在实际问题中较少发生，所以下一节先假定满列秩。第 3.2.4 节会讨论该假设失效的情况。即使 $\operatorname{rank}(\mathbf M)=n$，恢复 $p(y\mid\mathbf x)$ 仍有难度，因为必须先用来自 $p(a\mid\mathbf x)$ 的样本估计该分布，而通过 $p(a\mid\mathbf x)$ 估计 $p(y\mid\mathbf x)$ 的难度也取决于 $p(a\mid\mathbf x,y)$ 的性质。

> **译注**　原文这里写的是部分「行」可由其他行线性表示。引理比较的是秩与列数 $n$，因此秩亏的准确表述是列向量线性相关。补充材料第 1 节将问题写成相应的线性方程组。

#### 3.2.2 衡量行为携带的信息

不同行为携带的 $p(y\mid\mathbf x)$ 信息量不同。例如，与 $y$ 无关的常值行为可能不含任何关于 $y$ 的信息。如果行为始终与 $y$ 相等，就携带全部信息。实际的行为与标签关系更复杂，通常介于这两种情况之间。为更有效地使用各项行为，我们希望估计其信息量，并提出用条件熵衡量。给定 $a$ 时 $y$ 的条件熵为

$$
H(y\mid a)
=\sum_{a,y}p(y,a)\log\frac{p(a)}{p(y,a)}.
\tag{5}
$$

条件熵衡量已知 $a$ 后描述 $y$ 仍需的信息量。当 $a$ 不提供关于 $y$ 的信息，即 $p(a,y)=p(a)p(y)$ 时，$H(y\mid a)=H(y)$，达到最大值。当 $a$ 能确定 $y$，即存在函数 $y=f(a)$ 时，$H(y\mid a)=0$。该量的取值尺度只由 $p(y)$ 决定，因此不同行为的指标可相互比较，这是所需的性质。

![图 2 条件熵和变换后的总变差距离](Generalized%20Delayed%20Feedback%20Model%20with%20Post-Click%20Information%20in%20Recommender%20Systems_files/figure-2.png)

**图 2.** 条件熵与变换后的分布距离。

实验表明，条件熵还与式（4）中经由 $p(a\mid\mathbf x)=\sum_y p(a\mid\mathbf x,y)p(y\mid\mathbf x)$ 估计 $p(y\mid\mathbf x)$ 的样本复杂度有关，此处仍略去 $\delta$。在延迟反馈学习中，各个时间戳 $t$ 的样本来自不同的 $p^t$，因此有效学习要求模型可以快速学到信息。基于固定分布中大量独立同分布样本的分析，难以捕捉这种学习难度。

性质检验 [22] 考察学习分布的样本复杂度。具体来说，要以至少 $1-\epsilon$ 的概率区分两个离散分布 $p$ 和 $q$，从 $q$ 和 $p$ 抽取的样本量需要达到 $\Omega\!\left(\frac{1}{D_{\mathrm{TV}}^2(p,q)}\log\frac{1}{\epsilon}\right)$。其中 $D_{\mathrm{TV}}$ 为总变差距离，原文定义为 $D_{\mathrm{TV}}(p,q)=\sum_i|p(i)-q(i)|$。我们通过代理分布 $p(a\mid y)$ 来估计 $p(y\mid\mathbf x)$，所以样本复杂度取决于变换后的 $p(a\mid\mathbf x)$ 有多接近。

我们在实验中发现，通过 $p(a\mid\mathbf x)$ 学习 $p(y\mid\mathbf x)$ 会更困难。两个分布 $p_1(y\mid\mathbf x)$ 和 $p_2(y\mid\mathbf x)$ 分别变换为 $p_1(a\mid\mathbf x)$ 和 $p_2(a\mid\mathbf x)$ 后，距离会缩小。因此，经由 $p(a\mid\mathbf x)$ 学习 $p(y\mid\mathbf x)$ 的难度，取决于随机变换 $p(a\mid y)$ 引起的分布距离变化。我们通过蒙特卡洛采样考察距离变化与条件熵的关系。图 2 的实验结果显示，随着条件熵增大，变换后的分布距离呈指数下降的趋势。这启发了以下信息权重。

$$
w_{\mathrm{info}}\!\left(p(a_j,y)\right)
=e^{-\alpha H(y\mid a_j)}.
\tag{6}
$$

其中 $\alpha$ 是超参数。式（6）的权重粗略刻画了通过 $p^{t-\delta_j}(a_j\mid\mathbf x)$ 学习 $p^{t-\delta_j}(y\mid\mathbf x)$ 所需样本复杂度的倒数，使每项行为按其单个样本携带的有效信息量获得权重。

> **译注**　式（5）计算的是边缘联合分布下的 $H(y\mid a)$，并未对 $\mathbf x$ 再作条件化。此处沿用论文的总变差距离尺度，即 $\ell_1$ 距离，等于常用定义下总变差距离的两倍。补充材料第 2 节指出，多类别实验没有呈现严格的指数关系。

#### 3.2.3 衡量时间差距

除了通过行为分布估计 $p^{t-\delta_j}(y\mid\mathbf x)$ 的样本复杂度，$p^t$ 与 $p^{t-\delta_j}$ 之间本身的时间差距，也会影响预测表现。即使有无限多个来自 $p^{t-\delta_j}$ 的样本，能够恢复的也只是 $p^{t-\delta_j}(y\mid\mathbf x)$，因此需要考虑揭示时点 $\delta_j$。由于真实分布未知且随时间变化，无法准确估计 $p^{t-\delta_j}$ 与 $p^t$ 的差距。经验上，如图 3 所示，用 KL 散度衡量的分布差距往往随时间间隔增大。因此，我们提出时间权重

$$
w_{\mathrm{time}}(\delta_j)=e^{-\beta\delta_j}.
\tag{7}
$$

它衡量 $p^t$ 与 $p^{t-\delta_j}$ 的差距。超参数 $\beta$ 反映数据分布随时间变化的预期速度。$\beta$ 越大，陈旧数据的权重降得越多。

综合两部分，我们对式（4）的损失加入权重

$$
w_j=w\!\left(p(a_j,y),\delta_j\right)
=w_{\mathrm{info}}\!\left(p(a_j,y)\right)w_{\mathrm{time}}(\delta_j).
\tag{8}
$$

为简化起见，本文采用与 $\mathbf x$ 无关的 $w_j$，也可以直接扩展为依赖 $\mathbf x$ 的权重。权重包括两部分。$w_{\mathrm{info}}$ 衡量行为 $a_j$ 对目标 $y$ 提供了多少信息，$w_{\mathrm{time}}$ 衡量 $p^t$ 和 $p^{t-\delta_j}$ 的差距。算法 2 汇总了权重向量 $\mathbf w\in\mathbb R^m$ 的计算流程。

**算法 1　GDFM 的流式训练**

1. 遍历数据流中的 $\{\mathbf x,y,\mathbf a,\boldsymbol\delta\}$。
2. 对其中尚未得到 $y$ 标签的 $\{\mathbf x,y,\mathbf a\}$：
   1. 用式（10）更新 $q_\theta(y\mid\mathbf x)$。
3. 对其中已得到 $y$ 标签的 $\{\mathbf x,y,\mathbf a\}$：
   1. 用式（2）更新 $q_\phi(\mathbf a\mid\mathbf x,y,\boldsymbol\delta)$。
   2. 用式（3）更新 $q_{\theta_{t-\delta_y}}(y\mid\mathbf x)$。

**算法 2　估计 $w_j$**

输入数据集 $\{y,\mathbf a\}$，参数为 $\alpha,\beta$。

1. 通过计数估计 $p(\mathbf a,y)$。
2. 用式（5）计算 $H(y\mid\mathbf a)$。
3. 用式（6）计算 $w_{\mathrm{info}}$。
4. 用式（7）计算 $w_{\mathrm{time}}$。
5. 用式（8）计算各项权重 $w_j$。
6. 归一化 $\mathbf w$，使 $\operatorname{mean}(\mathbf w)=1$。

#### 3.2.4 用延迟正则项降低方差

流式训练中，通过采样估计概率会产生方差，导致训练不稳定，并可能损害表现。由于这里借助随机的代理分布 $p(a\mid\mathbf x)$ 进行估计，方差可能进一步增大。为降低方差并稳定训练，我们引入式（9）的正则化损失，约束训练更新。其中 $q_{\theta_{t-\delta_y}}(y\mid\mathbf x)$ 用式（3）的损失训练。

$$
\mathcal L_{\mathrm{reg}}
=\operatorname{KL}\!\left(
q_{\theta_{t-\delta_y}}(y\mid\mathbf x)
\,\middle\|\,
q_\theta(y\mid\mathbf x)
\right).
\tag{9}
$$

除了降低训练方差，$\mathcal L_{\mathrm{reg}}$ 的另一项关键作用是降低引入更多行为的风险。第 3.2.1 节说明，有信息的行为可以让模型经由 $p(a\mid\mathbf x)$ 学习 $p(y\mid\mathbf x)$。但如果 $\operatorname{rank}(\mathbf M)<n$（例如 $k<n$），或像第 3.2.2 节分析的那样，$p(a\mid\mathbf x)$ 所带的信息太弱，行为信号的干扰可能使 GDFM 无法学到 $p(y\mid\mathbf x)$。正则项 $\mathcal L_{\mathrm{reg}}$ 引入来自 $p^{t-\delta_y}$ 的真实转化标签监督。作者认为，这可以让 GDFM 的表现保持在与 $p^{t-\delta_y}$ 对应的方法（实验中的 Vanilla）相近的范围内，降低新增点击后信息引起效果骤降的风险。这对于生产环境很重要。揭示时点为 $\delta_j$ 时，总损失为

$$
\mathcal L_{\delta_j}=w_j\mathcal L'_{\delta_j}+\lambda\mathcal L_{\mathrm{reg}}.
\tag{10}
$$

算法 1 总结了 GDFM 的流式训练流程。

## 4 实验

### 4.1 数据集与数据分析

我们使用两个大规模真实数据集。（1）**Criteo Conversion Logs**<sup><a id="dataset-criteo" href="#fn-criteo">2</a></sup> 来自在线展示广告服务的 60 天日志，约有 1,600 万条样本，带有转化标签和时间戳 [5]。（2）**Taobao User Behavior**<sup><a id="dataset-taobao" href="#fn-taobao">3</a></sup> 是淘宝 9 天内用户行为的一个子集，包含 7,000 多万条样本和 100 万用户 [23]。淘宝数据集提供页面浏览、购买、加购和收藏四种行为。

![图 3 Criteo 的条件熵和时间差距，以及淘宝的行为条件概率和转化率](Generalized%20Delayed%20Feedback%20Model%20with%20Post-Click%20Information%20in%20Recommender%20Systems_files/figure-3.png)

**图 3.** 左图为 Criteo 数据集上条件熵（橙色）和时间差距（蓝色）随时间的变化。右图为淘宝数据集，其中条件分布 $p(a\mid y)$（柱）比转化率（折线）更稳定。

我们分析两个数据集以验证 GDFM 的假设，结果如图 3 所示。

首先，考察转化率分布 $p(y\mid\mathbf x)$ 的变化。由于真实的 $p(y\mid\mathbf x)$ 不可用，我们在前 30 天的数据上训练 CVR 模型，估计第 30 天的转化率，记为 $p^0(y\mid\mathbf x)$。随后逐日微调该模型，得到第 $t$ 天的转化率估计 $p^t(y\mid\mathbf x)$。将两者之间的 KL 散度 $D_{\mathrm{KL}}(p^0\|p^t)$ 用作时间差距的估计。图 3 左图显示，时间差距随时间总体增大，因此需要像第 3 节那样分析随时间变化的转化分布 $p^t(y\mid\mathbf x)$。

其次，我们用第 3.2.2 节所提出的条件熵考察行为信息的质量。具体做法是，把揭示时点 $\delta$ 已观测到的转化作为点击后行为 $A_\delta$，并让揭示时点在 0 到 30 天之间变化。图 3 左图显示，该行为携带的信息随时间稳步增加，即条件熵下降。直观上，较晚揭示的行为信号提供了更多信息。

最后，考察点击后行为和转化之间的关系。图 3 右图给出淘宝数据集中的转化率，以及已转化样本的加购、收藏比例，即 $p(a=1\mid y=1)$。行为条件概率 $p(a=1\mid y=1)$ 比转化率更稳定，与第 3 节关于行为分布稳定性的假设相符。

### 4.2 评估

**流式评估**<sup><a id="experiment-code" href="#fn-code">4</a></sup>。我们沿用 Yang 等人 [8] 提出的流式评估协议。具体而言，将数据划分为预训练集和流式数据集。用预训练集训练初始 CVR 模型和辅助模型，例如 ES-DFM 的重要性加权模型与 GDFM 的行为分布模型 $q_\phi$，以模拟实际推荐系统经过长时间流式训练后的稳定状态。随后，在流式数据集上逐小时评估和更新模型。每种方法都只使用对应时刻可以获得的信息训练。沿用 [8–10, 16] 的做法，报告 ROC 曲线下面积（AUC）、精确率–召回率曲线下面积（PR-AUC）和负对数似然（NLL）。我们按小时计算各项指标，并报告流式数据集上的平均表现。

**基线方法。** 将 GDFM 与以下方法比较。

1. **Pretrain**。在预训练集上训练 CVR 模型，在流式评估阶段固定模型。以下方法在流式评估开始时均由该预训练模型初始化。
2. **Vanilla**。等待 $\delta_y$，然后使用转化标签训练模型。
3. **Oracle**。无延迟地使用转化标签训练。作者用 Oracle 的表现作为反馈延迟设置下的参考上界。
4. **FNW** [6]。一种代表性的重要性采样方法。样本到达时先标为负例，观察到转化后再插入一条副本。使用假负样本加权损失调整训练目标。
5. **ES-DFM** [8]。另一种代表性的重要性采样方法。等待预先设定的时长后，如果仍未观察到转化，将样本标为负例。如果样本在该时长之后转化，就插入一条副本。使用 ES-DFM 损失调整训练目标。
6. **MM-DFM** [10]。基于 DFM 的多任务学习方法。将各观测转化标签的预测视为多任务学习问题，使用流式数据联合优化这些任务。

**表 1.** 各方法在 Criteo 和淘宝数据集上的表现。Pretrain 对应 0%，Oracle 对应 100%，括号内为两者的绝对指标值。表中也报告了采用 5 个不同随机种子得到的各方法标准差。

<table>
<thead>
<tr><th rowspan="2">方法</th><th colspan="3">Criteo</th><th colspan="3">淘宝</th></tr>
<tr><th>AUC</th><th>PR-AUC</th><th>NLL</th><th>AUC</th><th>PR-AUC</th><th>NLL</th></tr>
</thead>
<tbody>
<tr><td>Pretrain</td><td>0.0%（0.815）</td><td>0.0%（0.607）</td><td>0.0%（0.414）</td><td>0.0%（0.703）</td><td>0.0%（0.054）</td><td>0.0%（0.084）</td></tr>
<tr><td>Vanilla</td><td>25.2 ± 0.2%</td><td>25.1 ± 0.2%</td><td>24.6 ± 0.1%</td><td>58.9 ± 0.8%</td><td>61.7 ± 1.7%</td><td>46.0 ± 1.9%</td></tr>
<tr><td>FNW [6]</td><td>62.0 ± 0.3%</td><td>43.1 ± 0.5%</td><td>40.3 ± 1.2%</td><td>39.6 ± 0.8%</td><td>−30.5 ± 1.7%</td><td>−361 ± 12%</td></tr>
<tr><td>ES-DFM [8]</td><td>71.4 ± 0.5%</td><td>63.3 ± 1.1%</td><td>66.2 ± 1.2%</td><td>62.6 ± 0.7%</td><td>19.6 ± 3.2%</td><td>−214 ± 1.2%</td></tr>
<tr><td>MM-DFM [10]</td><td>69.7 ± 1.2%</td><td>39.2 ± 6.7%</td><td>54.2 ± 3.6%</td><td>59.8 ± 3.6%</td><td>62.1 ± 2.6%</td><td>−14.9 ± 10.5%</td></tr>
<tr><td>GDFM（本文）</td><td><strong>74.9 ± 0.7%</strong></td><td><strong>68.1 ± 1.6%</strong></td><td><strong>72.4 ± 0.6%</strong></td><td><strong>79.4 ± 0.5%</strong></td><td><strong>80.7 ± 0.9%</strong></td><td><strong>49.6 ± 3.1%</strong></td></tr>
<tr><td>Oracle</td><td>100%（0.841）</td><td>100%（0.642）</td><td>100%（0.389）</td><td>100%（0.724）</td><td>100%（0.063）</td><td>100%（0.083）</td></tr>
</tbody>
</table>

**实现。** 沿用 [8, 9] 的做法，对 Criteo 的数值特征进行离散化，并按类别特征处理。由于淘宝数据集不提供用户特征，我们使用用户最近 5 次行为作为特征 [23]。受 Weinberger 等人 [24] 启发，采用哈希把用户 ID 和商品 ID 映射到不同桶，再用嵌入向量表示各桶。所有方法使用相同架构以保证比较公平，并仔细调参。对 GDFM，设 $\alpha=2$、$\beta=1$、$\lambda=0.01$、学习率 $\mathrm{lr}=10^{-3}$。GDFM 的网络结构及式（4）中代理反馈损失的计算流程见图 1（b）。

实验结果见表 1。沿用 [8, 9, 16] 的做法，我们以 Pretrain 与 Oracle 之间的性能差距为基准，汇报各方法填补该差距的比例。根据这些结果，可得出以下观察。

1. GDFM 的表现明显优于各对比方法。
2. FNW 和 ES-DFM 明显损害了淘宝数据集上的 NLL。作者将这种现象归因于这两种方法引入的假负样本。
3. FNW 和 MM-DFM 的结果比 ES-DFM 和 GDFM 有更大波动，淘宝数据集的 NLL 尤其明显。作者认为，ES-DFM 使用固定的权重模型给损失重新加权，起到了类似于 GDFM 显式正则项的稳定训练作用。
4. 在 Criteo 上，GDFM 只使用转化标签提供的点击后信息，也能优于其他方法，说明本文的信息度量对于早期转化有效。
5. 在淘宝上，GDFM 还使用加购、收藏等点击后信息。结果表明，将丰富的点击后信息纳入 GDFM 可以改善 CVR 预测。

### 4.3 GDFM 的实验分析

为了进一步研究 GDFM 的性能提升来自哪里，我们构造了多组实验。首先，将相应系数设为零，消去信息权重、时间权重或正则项的影响。表 2 说明 GDFM 的表现来自各组成部分的共同作用。分别去掉 $\alpha$ 和 $\lambda$ 后，表现明显下降，说明样本复杂度和训练方差是 Criteo 上的重要因素。去掉 $\beta$ 的影响相对较小，说明在 Criteo 上时间差距的影响较弱。

**表 2.** Criteo 上超参数的影响。

| 方法 | AUC | PR-AUC | NLL |
| --- | ---: | ---: | ---: |
| 去掉 $\alpha$ | 0.8333 | 0.6244 | 0.3983 |
| 去掉 $\beta$ | 0.8343 | **0.6314** | 0.3964 |
| 去掉 $\lambda$ | 0.8339 | 0.6226 | 0.3988 |
| 完整 GDFM | **0.8349** | 0.6311 | **0.3960** |

其次，为验证 GDFM 处理更多行为的能力，我们在 Criteo 中构造了一项额外的用户行为。令该行为以概率 $p$ 与 $y$ 相同，以概率 $1-p$ 等于 $1-y$。这样便可考察信息度量如何影响表现。表 3 汇报不同 $p$ 对应的结果。

**表 3.** 加入更多行为。

| $p$ | 熵 | AUC | PR-AUC | NLL |
| ---: | ---: | ---: | ---: | ---: |
| 0.500 | 0.529 | 0.835 | 0.631 | 0.396 |
| 0.800 | 0.394 | 0.836 | 0.634 | 0.394 |
| 0.900 | 0.264 | 0.839 | 0.638 | 0.392 |
| 0.950 | 0.166 | 0.840 | 0.641 | 0.391 |

当 $p=0.5$ 时，新增行为不包含关于 $y$ 的信息，模型表现没有下降，表明 GDFM 在该实验中可以稳健地扩展到更多行为。当 $p>0.5$ 时，行为提供的信息增多，GDFM 的表现稳步提升，说明 GDFM 可以有效利用行为携带的信息。当 $p=0.95$ 时，行为对 $y$ 非常有信息量，模型表现接近 Oracle，说明 GDFM 可以从高质量行为特征中有效提取信息。

第三，与其他实验一样设 $\alpha=2$、$\beta=1$，绘制不同揭示时点 $\delta$ 对应的权重 $w_{\mathrm{info}}$、$w_{\mathrm{time}}$ 和 $w$。

![图 4 Criteo 上各揭示时点的信息权重、时间权重和组合权重](Generalized%20Delayed%20Feedback%20Model%20with%20Post-Click%20Information%20in%20Recommender%20Systems_files/figure-4.png)

**图 4.** Criteo 数据集上的权重。横轴为揭示时点 $\delta_j$，以小时计。

从图 4 可推知三点。（1）随揭示时点推迟，行为携带的信息量增大。（2）揭示时点越晚，时间差距也越大。（3）组合权重 $w$ 在第 7 天达到最大值，说明第 7 天揭示的信息在该设置下对转化预测获得的权重最高。其他时点的信息仍具有不可忽略的权重，也会影响训练。

## 5 相关工作与讨论

延迟反馈模型（DFM）[5] 率先引入生存分析 [25, 26] 处理延迟反馈问题。后续方法预测用户在预设等待时间之前发生转化的概率 [8–10]。此前文献对何时复制训练样本采用不同的策略 [8–10, 16]。GDFM 显式定义了揭示时点分布，样本应在每个揭示时点复制一次。GDFM 的信息权重 $w$ 通过信息度量调整各揭示时点的实际影响。

据我们所知，我们是首个用时变分布分析延迟反馈学习特性的方法。既有分析 [5, 8, 9, 16] 假定分布稳定，即可以从固定的 $p(\mathbf x,y)$ 中获取无限量样本 [5]，或者假定能够准确估计行为分布 $p(a\mid\mathbf x)$ [8, 9, 16]。实际的 $p^t(\mathbf x,y)$ 会随时间变化，否则便无需流式训练。因此，静态的 $p(\mathbf x,y)$ 难以刻画延迟反馈问题的特性。行为分布 $p(a\mid\mathbf x)=\sum_y p(a\mid\mathbf x,y)p(y\mid\mathbf x)$ 也会随 $p^t(y\mid\mathbf x)$ 变化。GDFM 因而能为理解和分析延迟反馈问题提供更合适的模型。

延迟反馈也引起了多臂老虎机学习领域的关注 [27–29]。其中的目标是最小化决策问题中的遗憾。Vernade 等人 [27] 也提出在取得奖励之前利用中间观测，并表明这类中间观测可以减少遗憾，从另一个角度印证了我们的分析。

GDFM 的一个局限是，训练成本随不同揭示时点 $\delta_j$ 的数量线性增长，这可能成为大规模流式训练的瓶颈。

## 6 结论

在点击后行为与转化之间的关系相对稳定的假设下，我们分析了延迟反馈问题。结果表明，要改善延迟反馈学习的表现，应使用点击后信息作为补充。为此，我们提出广义延迟反馈模型，以纳入更一般的用户行为，并提出重加权方法，有效利用行为信息。公开数据集上的实验验证了所提方法的有效性。

## 致谢

本工作得到国家自然科学基金（NSFC，61921006）资助。

## 原文脚注

- <a id="fn-author"></a> **\*** De-Chuan Zhan 是通信作者。[返回作者](#author-note)
- <a id="fn-criteo"></a> **2** [Criteo Conversion Logs 数据集](https://labs.criteo.com/2013/12/conversion-logs-dataset/) · [返回数据集](#dataset-criteo)
- <a id="fn-taobao"></a> **3** [Taobao User Behavior 数据集](https://tianchi.aliyun.com/dataset/dataDetail?dataId=649&userId=1&lang=en-us) · [返回数据集](#dataset-taobao)
- <a id="fn-code"></a> **4** [作者公开的代码](https://github.com/ThyrixYang/gdfm_nips22) · [返回流式评估](#experiment-code)

## 参考文献

[1] Olivier Chapelle, Eren Manavoglu, and Rómer Rosales. Simple and scalable response prediction for display advertising. ACM Trans. Intell. Syst. Technol., 5(4):61:1–61:34, 2014.

[2] Quan Lu, Shengjun Pan, Liang Wang, Junwei Pan, Fengdan Wan, and Hongxia Yang. A practical framework of conversion rate prediction for online display advertising. In ADKDD, pages 9:1–9:9. ACM, 2017.

[3] Kuang-chih Lee, Burkay Orten, Ali Dasdan, and Wentong Li. Estimating conversion rate in display advertising from past erformance data. In KDD, pages 768–776. ACM, 2012.

[4] Dietmar Jannach and Michael Jugovac. Measuring the business value of recommender systems. ACM Trans. Manag. Inf. Syst., 10(4):16:1–16:23, 2019.

[5] Olivier Chapelle. Modeling delayed feedback in display advertising. In Sofus A. Macskassy, Claudia Perlich, Jure Leskovec, Wei Wang, and Rayid Ghani, editors, KDD, pages 1097–1105. ACM, 2014.

[6] Sofia Ira Ktena, Alykhan Tejani, Lucas Theis, Pranay Kumar Myana, Deepak Dilipkumar, Ferenc Huszár, Steven Yoo, and Wenzhe Shi. Addressing delayed feedback for continuous training with neural networks in CTR prediction. In RecSys, pages 187–195. ACM, 2019.

[7] Shota Yasui, Gota Morishita, Komei Fujita, and Masashi Shibata. A feedback shift correction in predicting conversion rates under delayed feedback. In WWW, pages 2740–2746. ACM / IW3C2, 2020.

[8] Jia-Qi Yang, Xiang Li, Shuguang Han, Tao Zhuang, De-Chuan Zhan, Xiaoyi Zeng, and Bin Tong. Capturing delayed feedback in conversion rate prediction via elapsed-time sampling. In AAAI, pages 4582–4589. AAAI Press, 2021.

[9] Siyu Gu, Xiang-Rong Sheng, Ying Fan, Guorui Zhou, and Xiaoqiang Zhu. Real negatives matter: Continuous training with real negatives for delayed feedback modeling. In KDD, pages 2890–2898. ACM, 2021.

[10] Yilin Hou, Guangming Zhao, Chuanren Liu, Zhonglin Zu, and Xiaoqiang Zhu. Conversion prediction with delayed feedback: A multi-task learning approach. In ICDM, pages 191–199. IEEE, 2021.

[11] Haoming Li, Feiyang Pan, Xiang Ao, Zhao Yang, Min Lu, Junwei Pan, Dapeng Liu, Lei Xiao, and Qing He. Follow the prophet: Accurate online conversion rate prediction in the face of delayed feedback. In SIGIR, pages 1915–1919. ACM, 2021.

[12] Yuya Yoshikawa and Yusaku Imai. A nonparametric delayed feedback model for conversion rate prediction. CoRR, abs/1802.00255, 2018.

[13] Yanshi Wang, Jie Zhang, Qing Da, and Anxiang Zeng. Delayed feedback modeling for the entire space conversion rate prediction. CoRR, abs/2011.11826, 2020.

[14] Yumin Su, Liang Zhang, Quanyu Dai, Bo Zhang, Jinyao Yan, Dan Wang, Yongjun Bao, Sulong Xu, Yang He, and Weipeng Yan. An attention-based model for conversion rate prediction with delayed feedback via post-click calibration. In IJCAI, pages 3522–3528. ijcai.org, 2020.

[15] Surya T Tokdar and Robert E Kass. Importance sampling: a review. Wiley Interdisciplinary Reviews: Computational Statistics, 2(1):54–60, 2010.

[16] Yu Chen, Jiaqi Jin, Hui Zhao, Pengjie Wang, Guojun Liu, Jian Xu, and Bo Zheng. Asymptotically unbiased estimation for delayed feedback modeling via label correction. In WWW, pages 369–379. ACM, 2022.

[17] Hong Wen, Jing Zhang, Yuan Wang, Fuyu Lv, Wentian Bao, Quan Lin, and Keping Yang. Entire space multi-task modeling via post-click behavior decomposition for conversion rate prediction. In SIGIR, pages 2377–2386. ACM, 2020.

[18] Hong Wen, Jing Zhang, Fuyu Lv, Wentian Bao, Tianyi Wang, and Zulong Chen. Hierarchically modeling micro and macro behaviors via multi-task learning for conversion rate prediction. In SIGIR, pages 2187–2191. ACM, 2021.

[19] Han Zhu, Xiang Li, Pengye Zhang, Guozheng Li, Jie He, Han Li, and Kun Gai. Learning tree-based deep model for recommender systems. In KDD, pages 1079–1088. ACM, 2018.

[20] Junwei Pan, Yizhi Mao, Alfonso Lobos Ruiz, Yu Sun, and Aaron Flores. Predicting different types of conversions with multi-task learning in online advertising. In KDD, pages 2689–2697. ACM, 2019.

[21] Michael Crawshaw. Multi-task learning with deep neural networks: A survey. CoRR, abs/2009.09796, 2020.

[22] Clément L Canonne. A survey on distribution testing: Your data is big. but is it blue? Theory of Computing, pages 1–100, 2020.

[23] Han Zhu, Daqing Chang, Ziru Xu, Pengye Zhang, Xiang Li, Jie He, Han Li, Jian Xu, and Kun Gai. Joint optimization of tree-based index and deep model for recommender systems. In NeurIPS, pages 3973–3982, 2019.

[24] Kilian Q. Weinberger, Anirban Dasgupta, John Langford, Alexander J. Smola, and Josh Attenberg. Feature hashing for large scale multitask learning. In ICML, volume 382, pages 1113–1120. ACM, 2009.

[25] Ping Wang, Yan Li, and Chandan K. Reddy. Machine learning for survival analysis: A survey. ACM Comput. Surv., 51(6):110:1–110:36, 2019.

[26] Nicola Barbieri, Fabrizio Silvestri, and Mounia Lalmas. Improving post-click user engagement on native ads via survival analysis. In WWW, pages 761–770. ACM, 2016.

[27] Claire Vernade, András György, and Timothy A. Mann. Non-stationary delayed bandits with intermediate observations. In ICML, volume 119, pages 9722–9732. PMLR, 2020.

[28] András György and Pooria Joulani. Adapting to delays and data in adversarial multi-armed bandits. In ICML, volume 139, pages 3988–3997. PMLR, 2021.

[29] Ciara Pike-Burke, Shipra Agrawal, Csaba Szepesvári, and Steffen Grünewälder. Bandits with delayed, aggregated anonymous feedback. In ICML, volume 80, pages 4102–4110. PMLR, 2018.

## 核对清单

1. **面向所有作者**
   - （a）摘要和引言中的主要主张是否准确反映论文的贡献及范围？［是］
   - （b）是否描述了研究的局限？［是］见第 5 节。
   - （c）是否讨论了研究可能造成的负面社会影响？［不适用］
   - （d）是否阅读了伦理审查指南，并确保论文符合指南？［是］
2. **如包含理论结果**
   - （a）是否陈述了所有理论结果所用的全部假设？［是］
   - （b）是否给出了所有理论结果的完整证明？［是］见补充材料。
3. **如开展了实验**
   - （a）是否在补充材料或链接中给出了复现主要实验结果所需的代码、数据和说明？［是］补充材料中有代码与详细信息，数据链接见脚注 3 和 2。
   - （b）是否说明了训练细节，例如数据划分、超参数及其选择方式？［是］详情见补充材料。
   - （c）是否报告了误差条，例如用不同随机种子多次实验所得的波动？［是］
   - （d）是否说明了总算力开销和所用计算资源的类型，例如 GPU 型号、内部集群或云服务商？［是］详情见补充材料。
4. **如使用已有资源（例如代码、数据、模型）或整理、发布新资源**
   - （a）如果使用已有资源，是否引用了创建者？［是］
   - （b）是否说明了这些资源的许可证？［是］许可证见链接。
   - （c）是否在补充材料或链接中提供了任何新资源？［不适用］
   - （d）是否讨论了是否取得数据涉及人员的同意，以及如何取得？［不适用］
   - （e）是否讨论了使用或整理的数据中有无可识别个人身份的信息或冒犯性内容？［不适用］
5. **如使用众包或开展涉及人类受试者的研究**
   - （a）是否给出了发给参与者的完整说明，并在适用时附上截图？［不适用］
   - （b）是否说明了参与者面临的潜在风险，并附有适用的机构审查委员会（IRB）审批链接？［不适用］
   - （c）是否给出了付给参与者的估计时薪与参与者报酬总额？［不适用］
