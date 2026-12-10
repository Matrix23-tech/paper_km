# 用于客户生命周期价值预测的深度概率模型

*A Deep Probabilistic Model for Customer Lifetime Value Prediction*

**Xiaojing Wang**（Google，山景城）、**Tianqi Liu**（Google Research，纽约）、**Jingang Miao**（Google，纽约）

[arXiv:1912.07753v1](https://arxiv.org/abs/1912.07753v1)，2019 年 12 月 16 日。

## 摘要

利用客户属性和历史购买行为准确预测未来生命周期价值（LTV），有助于制定以客户为中心的营销策略。营销人员可按预测 LTV 对客户分层，为不同群体定制营销信息或广告文案。LTV 预测还可直接为营销预算分配提供依据，并改进广告曝光的实时定向和出价。

LTV 建模的难点在于部分客户不会再次购买，而且 LTV 分布可能具有重尾。常见的均方误差（MSE）损失没有显式处理只购买一次的客户所产生的大量零值，也容易受到高消费客户极大 LTV 的影响。本文将给定特征后的 LTV 分布建模为零点质量与对数正态分布的混合，称为零膨胀对数正态（ZILN）分布。它同时刻画流失概率和 LTV 的重尾特性，并可直接量化点预测的不确定性。ZILN 损失适用于线性模型和深度神经网络（DNN）。评估方面，本文推荐使用归一化基尼系数衡量区分能力，用十分位图评估校准。在两个真实公开数据集上验证了该模型的预测表现。

## 1 引言

营销人员越来越需要准确预测客户未来一年、两年甚至五年的购买。这种长期预测通常称为客户生命周期价值（CLV 或 LTV）。LTV 预测既有助于企业进行财务规划，也能辅助营销决策和客户关系管理（CRM）。利用 LTV 可以将客户划入不同价值区间，进而改善营销支出的分配，为促销、个性化触达、专属优惠、忠诚度奖励及高规格客服选择适当的目标人群。

已有很多关于存量客户 LTV 的研究。许多方法由 RFM（最近一次购买时间、购买频率、购买金额）框架扩展而来（Khajvand et al., 2011）。代表性方法是 Buy Till You Die（BTYD）模型族（Fader et al., 2005b；Fader & Hardie, 2009）。它用概率生成模型描述复购与客户流失，假设两种行为都遵循某种随机过程。多种变体可以处理离散时间的购买事件或降低计算量（Schmittlein et al., 1987；Fader et al., 2005a；2010）。

本文聚焦于研究相对较少的新客户 LTV 预测。它对广告业务很重要。例如，营销人员可以将预测值作为关键绩效指标（KPI），持续跟踪获客活动的表现。BTYD 依靠购买频率和最近一次购买时间区分客户，但新客户的这两个量相同。预测信号须来自其他渠道，例如注册时获取的客户属性或首次购买的商品、服务类型。

我们采用监督回归预测新客户 LTV。与 BTYD 相比，监督回归能利用全部客户级特征，直接最小化指定预测误差。它无需建模流失或复购的底层过程。可用于回归的方法包括线性回归、随机森林、梯度提升和支持向量机。本文选用 DNN，因为其表现有竞争力，能捕捉预测特征与 LTV 之间复杂的非线性关系。

财务规划中的总体业务指标相对容易预测，准确到单个客户则难得多。首先，很多客户只购买一次，造成大量零标签。其次，复购客户的 LTV 波动大且高度右偏，少数高消费客户可能贡献相当大比例的总支出，体现了二八法则。

MSE 虽是常用回归损失，却把零值与连续值混在一起拟合平均值，而且平方项对异常值很敏感。大规模训练通常使用随机梯度下降。小批量梯度有噪声，偶尔会变得极大，导致数值不稳定或收敛问题。我们提出从零膨胀对数正态分布推导混合损失，从设计上处理零值和极大值。

用 ZILN 损失训练的 DNN 能同时预测流失概率和 LTV，降低先用分类模型预测是否复购、再用回归模型预测复购金额这类两阶段方案的工程复杂度（Vanderveld et al., 2016）。它还输出完整的 LTV 概率分布，以便量化点预测的不确定性。评估时，建议用归一化基尼系数衡量模型区分高价值客户的能力。它对异常值更稳健，也更容易用业务语言解释。校准可用十分位图定性检查。

第 2 节回顾相关研究，第 3 节介绍 DNN 和 ZILN 损失，第 4 节介绍评估指标，第 5 节报告公开数据实验，第 6 节给出结论。

## 2 相关工作

Gupta et al.（2006）综述了 LTV 方法，并给出证据表明，随机森林（Breiman, 2001）等机器学习方法能够纳入更多特征，因此优于曾经流行的 RFM 和 BTYD 模型。

Vanderveld et al.（2016）和 Chamberlain et al.（2017）采用两阶段随机森林预测电商用户的 LTV。第一阶段是二分类，预测用户在指定时间窗内是否购买。第二阶段预测第一阶段判为会购买的用户的金额。这种分解直观，也能说明驱动 LTV 的不同因素，主要代价是要维护两个模型。

另一种两阶段策略分别回归购买频率和平均订单金额（或利润），再合成为 LTV（Venkatesan & Kumar, 2004）。RFM 和 BTYD 也有类似做法。Fader et al.（2005b）用 Pareto/NBD 表示最近购买时间与频率，并令金额独立地服从 Gamma/Gamma 分布。该分解依赖购买金额和频率相互独立，但实际中高频客户的单次金额可能更低。

许多研究偏好直接预测 LTV，因为更简单，准确度也常更高（Gupta et al., 2006）。Malthouse & Blattberg（2005）把 LTV 作为回归的因变量，还考虑 Box–Cox 变换（Sakia, 1992）以稳定方差，用平方根或对数变换减轻右偏。变换后直接反变换会引入偏差。例如，由 Jensen 不等式，取对数后的期望再做指数变换，结果不大于原变量的期望。

Benoit & Van den Poel（2009）主张使用分位数回归，预测中位数等条件分位数。标准最小二乘给出条件均值，每位客户只有一个点估计，无法表达真实值围绕预测值的离散程度。尽管可借助渐近正态性构造预测区间，分位数回归为量化不确定性提供了直接方法。例如，第 5 和第 95 百分位构成一个 90% 预测区间。

Chamberlain et al.（2017）指出大量客户的 LTV 为零，正值则跨越多个数量级。作者先预测 LTV 的百分位排名，再把排名映射回真实值供下游任务使用。Sifa et al.（2018）在免费游戏玩家 LTV 上发现类似问题，少数付费用户贡献大部分收入。他们建议训练 DNN 时使用合成少数类过采样（SMOTE，Chawla et al., 2002），人为生成少数类样本以正则化模型，并学习能表征少数类的结构。

Chamberlain et al.（2017）发现，只要隐藏单元足够，DNN 的表现可以媲美随机森林。对流失预测而言，Wide & Deep（Cheng et al., 2016）还能进一步提升表现，它结合了宽线性模型的记忆能力和深度网络的泛化能力。

## 3 使用 ZILN 损失的 DNN

回归标签是客户首次购买之后固定时间内的消费总额。我们排除首单金额，关注的是客户未来的剩余价值。用整年作为预测窗口可以避开季节波动。实践中多采用 1、2 或 3 年。更长窗口需要更久的历史数据来构造标签，往往不可行。Vanderveld et al.（2016）与 Chamberlain et al.（2017）均选择一年。

特征可以来自多种数据。购买历史（如果有）通常是首要来源，此外还有人口统计属性、客户队列、退货历史和客服质量指标。Vanderveld et al.（2016）采用购买决策前的互动特征，例如营销邮件的打开与点击次数、优惠曝光和搜索。Sifa et al.（2018）使用免费游戏玩家的会话、局数、游玩天数及游戏币购买量等活动指标，首次与末次会话间隔、天间和会话间隔分布等时间模式，以及国家、设备类型、操作系统和获客渠道等元信息。Chamberlain et al.（2017）结合人工特征和从商品浏览会话及应用日志中无监督学习的嵌入，兼顾领域知识和原始行为中的丰富模式。

![图 1](A%20DEEP%20PROBABILISTIC%20MODEL%20FOR%20CUSTOMER%20LIFETIME%20VALUE%20PREDICTION_files/figure-1.png)

**图 1.** 典型 LTV 分布。大量客户只购买一次，复购客户的 LTV 则可相差多个数量级。

我们选择 DNN 是考虑表现、灵活性和扩展性。DNN 已在计算机视觉、语音识别、推荐和自然语言处理等领域取得成功。在线数据科学竞赛的经验表明，它能刻画复杂非线性，在表格数据上的表现也很有竞争力。它易于自定义损失，能处理数值、类别乃至多取值特征。稀疏类别可以编码为嵌入，通过监督学习得到。TensorFlow 和 PyTorch 等框架的实现可扩展到百万乃至十亿客户。

图 1 是一家典型线上广告主的 LTV 分布。零点峰值代表大量没有复购的客户。复购客户的 LTV 范围很宽，少数高价值客户的花费比典型客户高几个数量级。MSE 可能过度惩罚高价值客户的预测误差，训练也更容易受异常值干扰。分位数损失可以减轻该问题，但会使模型预测分位数，而业务常需要均值。

本文使用 ZILN 分布的负对数似然作为混合损失，可同时学习购买倾向和金额，省去分别维护分类模型和金额模型的工程复杂度。对数正态分布只取正值，具有重尾，适合表示复购客户的 LTV。对数正态变量的负对数似然为

$$
\mathcal L_{\mathrm{Lognormal}}(x;\mu,\sigma)=\log(x\sigma\sqrt{2\pi})+\frac{(\log x-\mu)^2}{2\sigma^2}.
\tag{1}
$$

其中 $\mu$ 与 $\sigma$ 是对数尺度上的位置和标准差参数。第二项相当于对数变换后的加权 MSE，权重由 $\sigma$ 决定。$\sigma$ 和 $\mu$ 一样可以随输入特征变化，从而形成异方差的对数正态分布。准确估计 $\sigma$ 至关重要，因为它直接影响均值预测的无偏性。

$$
\mathbb E(X)=\exp\left(\mu+\frac{\sigma^2}{2}\right).
\tag{2}
$$

![图 2](A%20DEEP%20PROBABILISTIC%20MODEL%20FOR%20CUSTOMER%20LIFETIME%20VALUE%20PREDICTION_files/figure-2.png)

**图 2.** 单个观测值为 $x=20$ 时，比较 MSE 和对数正态损失随均值参数 $\theta$ 的变化。

图 2 显示，MSE 在观测值周围对称惩罚，对数正态损失对高估的惩罚较轻。使后者最小的均值参数随 $\sigma$ 增大而增大。

令 $p$ 为取非零值的概率，ZILN 的负对数似然为

$$
\mathcal L_{\mathrm{ZILN}}(x;p,\mu,\sigma)=-\mathbf 1_{\{x=0\}}\log(1-p)-\mathbf 1_{\{x>0\}}\bigl[\log p-\mathcal L_{\mathrm{Lognormal}}(x;\mu,\sigma)\bigr].
\tag{3}
$$

$\mathbf 1$ 为指示函数。损失可拆成复购分类损失和仅用于复购客户的金额回归损失。

$$
\mathcal L_{\mathrm{ZILN}}(x;p,\mu,\sigma)=\mathcal L_{\mathrm{CrossEntropy}}(\mathbf 1_{\{x>0\}};p)+\mathbf 1_{\{x>0\}}\mathcal L_{\mathrm{Lognormal}}(x;\mu,\sigma).
\tag{4}
$$

![图 3](A%20DEEP%20PROBABILISTIC%20MODEL%20FOR%20CUSTOMER%20LIFETIME%20VALUE%20PREDICTION_files/figure-3.png)

**图 3.** 采用 ZILN 损失的 DNN 结构。$p$ 是复购概率，$\mu$ 和 $\sigma$ 是复购 LTV 的对数正态分布参数。

DNN 最后一层有三个激活前输出，分别通过 sigmoid、恒等变换和 softplus 得到 $p$、$\mu$ 和 $\sigma$。中间层在复购分类和复购金额预测之间共享表征。这样能改善两个任务的泛化，体现了多任务学习的思路（Ruder, 2017）。

ZILN 还提供完整的预测分布，既有复购概率，也有条件金额分布。除均值预测外，还可以像分位数回归一样，通过对数正态分布的分位数评估不确定性。

## 4 评估指标

复购二分类可用 ROC 曲线下面积（AUC；Coussement et al., 2010；Lemmens & Croux, 2006）或精确率–召回率曲线下面积（AUC_PR；Boyd et al., 2013）。AUC 的概率解释是，从复购与不复购客户中各随机抽一人，分类器把前者排在后者之前的概率。原文以 0.5 为随机排序基准，越接近 1，区分越好。

对 LTV 回归而言，（根）MSE 和平均绝对误差（MAE）与 ZILN 的训练目标不完全匹配。MSE 对应均值回归，MAE 对应中位数回归。尤其是 MSE 会放大大误差，让高价值客户对训练产生过强的影响。传统上用预测与实际 LTV 的 Pearson 相关系数（Donkers et al., 2007；Vanderveld et al., 2016），但它对异常值敏感。Chamberlain et al.（2017）使用更稳健的 Spearman 秩相关。本文从两方面评估：区分能力衡量能否找出高价值客户，校准衡量预测与实际 LTV 的一致程度。

### 4.1 模型区分能力

Donkers et al.（2007）提出命中率，衡量预测与真实 LTV 落在同一类别的比例。若真实 LTV 最高的 25% 客户都超过 200，就看这些客户中有多少人的预测值也超过 200。Malthouse & Blattberg（2005）的排序命中率则问：真实前 25% 中有多少也进入预测前 25%。

我们使用无需指定阈值或百分位的推广指标。Gini（1997）所述基尼系数常用来衡量收入或财富分布的不平等程度。计算标签基尼系数分三步：

1. 按真实 LTV 降序排列。原定义采用升序，这里改为降序便于解释高价值客户。
2. 绘制洛伦兹曲线（Gastwirth, 1972），横轴是客户累计占比，纵轴是 LTV 总量的累计占比。点 $(x,y)$ 表示前 $x\%$ 客户贡献总价值的 $y\%$。$(20,80)$ 对应二八法则（Trueswell, 1969）。
3. 曲线与表示随机排序的 45 度对角线之间的面积乘二，即为基尼系数。越大说明消费分布越不均匀。

![图 4](A%20DEEP%20PROBABILISTIC%20MODEL%20FOR%20CUSTOMER%20LIFETIME%20VALUE%20PREDICTION_files/figure-4.png)

**图 4.** 累计增益图。点 $(x,y)$ 表示按预测排序的前 $x\%$ 客户贡献了 $y\%$ 的总价值。模型 A 更擅长区分客户。真实曲线按实际 LTV 排序。

在步骤 1 改用预测 LTV 排序即可计算模型基尼系数，步骤 2 生成累计增益图（Berry & Linoff, 2004）。排序时纵轴仍用实际 LTV。模型曲线越接近真实洛伦兹曲线，区分越好。模型基尼的含义接近二八法则，容易为营销人员理解。与 AUC 类似，它是区分指标，二分类时基尼等于两倍 AUC 减一。它只依赖排序，对校准误差不敏感，适合以预测 LTV 分层的场景。

模型基尼除以标签基尼得到归一化基尼。完美排序为 1，随机排序为 0。它推广了命中率而无须指定命中阈值。若在步骤 1 改用首单金额，则得到基线基尼。首单金额和 LTV 高度相关，这是实用的基准。超过基准的增益可以归因于客户属性、首单元数据、首单前非购买行为等额外预测信号。

### 4.2 模型校准

二分类常用校准图（Cohen & Goldszmidt, 2004）评估连续概率。横轴是预测概率，纵轴是实际正例占比。例如，预测高价值概率为 20% 的客户，平均每 100 人应有约 20 位真实高价值客户。完美校准落在 45 度线上。

回归的校准图可画成散点图。LTV 高度偏斜时，散点图难以反映较窄预测区间的校准。十分位图与累计增益图、提升图（Berry & Linoff, 2004）关系密切。按预测排名划出十组，每组并排比较预测和标签的均值。校准良好时两者应接近。区分较好的模型，各组的实际均值也会拉开更大差距。

![图 5](A%20DEEP%20PROBABILISTIC%20MODEL%20FOR%20CUSTOMER%20LIFETIME%20VALUE%20PREDICTION_files/figure-5.png)

**图 5.** 十分位图。左图高分组高估、低分组低估。右图各组预测值和真实值较接近。

原文还建议用十分位级 MAPE 量化校准。$\hat y_i$ 和 $y_i$ 分别为第 $i$ 组的预测与标签均值。

$$
\mathrm{MAPE}=\sum_{i=1}^{10}\frac{|\hat y_i-y_i|}{y_i}.
\tag{5}
$$

> **译注**　式（5）沿用原式，未写通常用于计算平均值的 $1/10$ 因子。

## 5 数据实验

我们在两个公开数据集上评估模型预测表现。

### 5.1 Kaggle Acquire Valued Shoppers Challenge

该数据含 31.1 万名客户从 3.3 万家公司获得的完整购物篮级记录。任务是预测首购后 12 个月总购买金额。特征包括首购金额、商品数量及各商品的零售连锁、品类、品牌和规格。我们取客户数最多的 20 家公司，聚焦于 2012-03-01 至 2012-07-01 首购的客户。每家公司随机取 80% 训练，其余 20% 评估。

比较沿两个维度进行：模型结构选线性或 DNN，损失选 ZILN 或 MSE。同时报告复购分类结果。实现基于 TensorFlow。线性模型对类别特征独热编码，DNN 用嵌入。DNN 两层隐藏层分别有 64 和 32 个单元。模型最多训练 400 个 epoch，小批量 1,024，使用 Adam（Kingma & Ba, 2014），学习率 $2\times10^{-4}$，并使用早停避免过拟合。

**Spearman 相关。** 如表 1，ZILN 比 MSE 在线性模型上平均高 23.9%，在 DNN 上平均高 48.0%。同用 ZILN 时，DNN 平均比线性模型高 2.2%，与其更强的表达能力一致。

**表 1.** 预测与实际 LTV 的 Spearman 相关（越高越好）。

| 公司 | DNN MSE | DNN ZILN | 线性 MSE | 线性 ZILN |
| --- | --- | --- | --- | --- |
| 10000 | 0.062 | 0.311 | 0.189 | 0.302 |
| 101200010 | 0.351 | 0.423 | 0.294 | 0.413 |
| 101410010 | 0.344 | 0.384 | 0.364 | 0.376 |
| 101600010 | 0.325 | 0.424 | 0.376 | 0.418 |
| 102100020 | 0.289 | 0.415 | 0.335 | 0.403 |
| 102700020 | 0.210 | 0.313 | 0.269 | 0.308 |
| 102840020 | 0.275 | 0.383 | 0.270 | 0.378 |
| 103000030 | 0.294 | 0.340 | 0.294 | 0.335 |
| 103338333 | 0.404 | 0.463 | 0.435 | 0.460 |
| 103400030 | 0.206 | 0.295 | 0.261 | 0.287 |
| 103600030 | 0.269 | 0.312 | 0.287 | 0.304 |
| 103700030 | 0.301 | 0.397 | 0.233 | 0.390 |
| 103800030 | 0.308 | 0.409 | 0.371 | 0.397 |
| 104300040 | 0.274 | 0.380 | 0.327 | 0.371 |
| 104400040 | 0.321 | 0.391 | 0.359 | 0.378 |
| 104470040 | 0.275 | 0.321 | 0.248 | 0.312 |
| 104900040 | 0.277 | 0.390 | 0.225 | 0.385 |
| 105100050 | 0.259 | 0.335 | 0.257 | 0.331 |
| 105150050 | 0.225 | 0.300 | 0.246 | 0.293 |
| 107800070 | 0.263 | 0.330 | 0.285 | 0.324 |

**区分能力。** 表 2 比较四种模型与按首单金额排序的基线。DNN-MSE、DNN-ZILN、线性-ZILN 相对基线平均提升 10.6%、23.1%、21.3%。部分情况下线性-MSE 低于基线，说明异常值会影响小批量训练的收敛。ZILN 在线性和 DNN 上均优于 MSE，相对提升分别为 28.6% 和 11.4%。DNN-ZILN 凭借模型灵活性和对标签分布的刻画，区分能力最好。

**表 2.** 归一化基尼系数（越高越好）。

| 公司 | 基线 | DNN MSE | DNN ZILN | 线性 MSE | 线性 ZILN |
| --- | --- | --- | --- | --- | --- |
| 10000 | 0.813 | 0.750 | 0.866 | 0.498 | 0.862 |
| 101200010 | 0.639 | 0.628 | 0.700 | 0.451 | 0.687 |
| 101410010 | 0.350 | 0.482 | 0.510 | 0.472 | 0.500 |
| 101600010 | 0.376 | 0.404 | 0.480 | 0.372 | 0.472 |
| 102100020 | 0.582 | 0.605 | 0.683 | 0.577 | 0.676 |
| 102700020 | 0.256 | 0.348 | 0.409 | 0.366 | 0.394 |
| 102840020 | 0.484 | 0.504 | 0.573 | 0.375 | 0.571 |
| 103000030 | 0.347 | 0.414 | 0.437 | 0.397 | 0.424 |
| 103338333 | 0.323 | 0.504 | 0.558 | 0.485 | 0.552 |
| 103400030 | 0.544 | 0.574 | 0.610 | 0.587 | 0.595 |
| 103600030 | 0.410 | 0.427 | 0.460 | 0.410 | 0.451 |
| 103700030 | 0.467 | 0.451 | 0.540 | 0.293 | 0.533 |
| 103800030 | 0.574 | 0.605 | 0.652 | 0.626 | 0.650 |
| 104300040 | 0.448 | 0.460 | 0.533 | 0.452 | 0.529 |
| 104400040 | 0.581 | 0.629 | 0.663 | 0.623 | 0.651 |
| 104470040 | 0.535 | 0.600 | 0.623 | 0.517 | 0.617 |
| 104900040 | 0.539 | 0.526 | 0.618 | 0.343 | 0.613 |
| 105100050 | 0.330 | 0.389 | 0.447 | 0.253 | 0.441 |
| 105150050 | 0.614 | 0.655 | 0.689 | 0.646 | 0.684 |
| 107800070 | 0.442 | 0.441 | 0.498 | 0.417 | 0.497 |

**校准。** 表 3 报告十分位 MAPE。与 MSE 相比，ZILN 使线性模型下降 60.0%、DNN 下降 68.9%。固定 ZILN 时，DNN 又比线性模型低 5.3%。

**表 3.** 十分位级 MAPE（越低越好）。

| 公司 | DNN MSE | DNN ZILN | 线性 MSE | 线性 ZILN |
| --- | --- | --- | --- | --- |
| 10000 | 0.653 | 0.182 | 0.456 | 0.187 |
| 101200010 | 0.405 | 0.129 | 0.375 | 0.165 |
| 101410010 | 0.249 | 0.057 | 0.265 | 0.055 |
| 101600010 | 0.259 | 0.055 | 0.196 | 0.056 |
| 102100020 | 0.272 | 0.122 | 0.223 | 0.132 |
| 102700020 | 0.185 | 0.040 | 0.163 | 0.052 |
| 102840020 | 0.350 | 0.118 | 0.260 | 0.130 |
| 103000030 | 0.191 | 0.042 | 0.252 | 0.045 |
| 103338333 | 0.208 | 0.073 | 0.348 | 0.075 |
| 103400030 | 0.265 | 0.143 | 0.212 | 0.148 |
| 103600030 | 0.408 | 0.057 | 0.272 | 0.067 |
| 103700030 | 0.280 | 0.115 | 0.289 | 0.115 |
| 103800030 | 0.356 | 0.124 | 0.352 | 0.119 |
| 104300040 | 0.392 | 0.087 | 0.138 | 0.082 |
| 104400040 | 0.242 | 0.100 | 0.365 | 0.098 |
| 104470040 | 0.253 | 0.084 | 0.231 | 0.099 |
| 104900040 | 0.337 | 0.126 | 0.378 | 0.122 |
| 105100050 | 0.328 | 0.096 | 0.136 | 0.091 |
| 105150050 | 0.314 | 0.095 | 0.181 | 0.097 |
| 107800070 | 0.371 | 0.087 | 0.305 | 0.109 |

**复购预测。** 表 4 报告复购二分类的 AUC_PR。ZILN 与标准二元交叉熵（BCE）的表现相近。

**表 4.** 复购预测的 AUC_PR（越高越好）。

| 公司 | DNN BCE | DNN ZILN | 线性 BCE | 线性 ZILN |
| --- | --- | --- | --- | --- |
| 10000 | 0.911 | 0.910 | 0.906 | 0.907 |
| 101200010 | 0.889 | 0.889 | 0.886 | 0.886 |
| 101410010 | 0.878 | 0.877 | 0.876 | 0.876 |
| 101600010 | 0.958 | 0.958 | 0.957 | 0.957 |
| 102100020 | 0.968 | 0.968 | 0.967 | 0.966 |
| 102700020 | 0.869 | 0.868 | 0.867 | 0.868 |
| 102840020 | 0.958 | 0.957 | 0.957 | 0.957 |
| 103000030 | 0.875 | 0.876 | 0.875 | 0.875 |
| 103338333 | 0.965 | 0.965 | 0.965 | 0.965 |
| 103400030 | 0.902 | 0.902 | 0.902 | 0.901 |
| 103600030 | 0.836 | 0.837 | 0.834 | 0.834 |
| 103700030 | 0.962 | 0.963 | 0.962 | 0.962 |
| 103800030 | 0.936 | 0.937 | 0.935 | 0.935 |
| 104300040 | 0.925 | 0.925 | 0.923 | 0.923 |
| 104400040 | 0.942 | 0.943 | 0.941 | 0.941 |
| 104470040 | 0.889 | 0.888 | 0.887 | 0.887 |
| 104900040 | 0.907 | 0.908 | 0.906 | 0.906 |
| 105100050 | 0.941 | 0.941 | 0.940 | 0.940 |
| 105150050 | 0.871 | 0.872 | 0.871 | 0.871 |
| 107800070 | 0.858 | 0.858 | 0.856 | 0.856 |

### 5.2 KDD Cup 1998

第二届国际知识发现与数据挖掘工具竞赛（KDD Cup 1998）使用 Paralyzed Veterans of America（PVA）的数据。该非营利机构为有脊髓损伤或疾病的美国退伍军人提供服务，通过直邮募款，关注至少 12 个月未捐款的人群。数据约有 20 万名收到 1997 年邮寄活动且此前 12 个月未捐款的流失捐赠者。任务与比赛一致，预测他们响应这次活动的捐赠金额。

约 95% 未响应，标签为零。其余 5% 的金额分布见图 6。实验固定使用四层 DNN，比较 ZILN 与 MSE。采用捐赠者人口统计、推广和捐赠历史等部分特征。由于固定超参数下各次训练仍有波动，每种模型训练 50 次并报告指标均值。

![图 6](A%20DEEP%20PROBABILISTIC%20MODEL%20FOR%20CUSTOMER%20LIFETIME%20VALUE%20PREDICTION_files/figure-6.png)

**图 6.** 响应 1997 年邮寄活动的 5% 流失捐赠者的金额分布，横轴为对数尺度。

![图 7](A%20DEEP%20PROBABILISTIC%20MODEL%20FOR%20CUSTOMER%20LIFETIME%20VALUE%20PREDICTION_files/figure-7.png)

**图 7.** KDD Cup 1998 上 50 次重复实验的箱线图，比较 Spearman 相关、归一化基尼、十分位 MAPE 和总利润。最右图横线是竞赛冠军报告的利润。

与 MSE 相比，ZILN 的 Spearman 相关更高（0.027 对 0.020），归一化基尼更高（0.190 对 0.184），十分位 MAPE 更低（0.176 对 0.210）。原竞赛的目标是最大化 1997 年邮寄活动的总利润。每封成本 0.68 美元。只给预期收入超过该成本的捐赠者发信，利润为收到的捐款扣除邮寄成本。竞赛冠军报告 14,712.24 美元。50 次训练中利润最高的 DNN-ZILN 为 15,498.24 美元，进一步提升约 5%。

## 6 结论

本文回顾如何用 LTV 辅助营销决策，以客户属性和首购元数据为输入，用 DNN 预测新客户 LTV。ZILN 损失针对零值与重尾正值混合的标签设计。我们建议以归一化基尼评估区分能力，以十分位图评估校准，并在两个公开数据集上展示方法的竞争力。

## 致谢

感谢 Jim Koehler、Tim Au、Georg Goerg、Dustin Tseng、Yael Grossman Levy 和 Henry Tappen 的讨论，以及 Google Ads 工程和产品团队的支持。感谢评阅人 Jim Koehler、Nicolas Remy、David Chan 和 Charis Kountouris 对原稿提出改进意见。

## 参考文献

Dries F Benoit and Dirk Van den Poel. Benefits of quantile regression for the analysis of customer lifetime value in a contractual setting: An application in financial services. Expert Systems with Applications, 36(7):10475–10484, 2009.

Michael JA Berry and Gordon S Linoff. Data mining techniques: for marketing, sales, and customer relationship management. John Wiley & Sons, 2004.

Kendrick Boyd, Kevin H Eng, and C David Page. Area under the precision-recall curve: point estimates and confidence intervals. In Joint European conference on machine learning and knowledge discovery in databases, pp. 451–466. Springer, 2013.

Leo Breiman. Random forests. Machine learning, 45(1):5–32, 2001.

Benjamin Paul Chamberlain, Angelo Cardoso, Chak H Liu, Roberto Pagliari, and Marc Peter Deisenroth. Customer lifetime value prediction using embeddings. In Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 1753– 1762. ACM, 2017. URL https://arxiv.org/pdf/1703.02596.pdf.

Nitesh V Chawla, Kevin W Bowyer, Lawrence O Hall, and W Philip Kegelmeyer. Smote: synthetic minority over-sampling technique. Journal of artificial intelligence research, 16:321–357, 2002.

Heng-Tze Cheng, Levent Koc, Jeremiah Harmsen, Tal Shaked, Tushar Chandra, Hrishi Aradhye, Glen Anderson, Greg Corrado, Wei Chai, Mustafa Ispir, et al. Wide & deep learning for recommender systems. In Proceedings of the 1st Workshop on Deep Learning for Recommender Systems, pp. 7–10. ACM, 2016. URL https://arxiv.org/pdf/1606.07792.pdf.

Ira Cohen and Moises Goldszmidt. Properties and benefits of calibrated classifiers. In European Conference on Principles of Data Mining and Knowledge Discovery, pp. 125–136. Springer, 2004.

Kristof Coussement, Dries F Benoit, and Dirk Van den Poel. Improved marketing decision making in a customer churn prediction context using generalized additive models. Expert Systems with Applications, 37(3):2132–2143, 2010.

Bas Donkers, Peter C Verhoef, and Martijn G de Jong. Modeling clv: A test of competing models in the insurance industry. Quantitative Marketing and Economics, 5(2):163–190, 2007.

Peter S Fader and Bruce GS Hardie. Probability models for customer-base analysis. Journal of interactive marketing, 23(1):61–69, 2009.

Peter S Fader, Bruce GS Hardie, and Ka Lok Lee. "counting your customers” the easy way: An alternative to the pareto/nbd model. Marketing science, 24(2):275–284, 2005a. URL http://brucehardie.com/papers/018/fader_et_al_mksc_05.pdf.

Peter S Fader, Bruce GS Hardie, and Ka Lok Lee. Rfm and clv: Using iso-value curves for customer base analysis. Journal of marketing research, 42(4):415–430, 2005b.

Peter S Fader, Bruce GS Hardie, and Jen Shang. Customer-base analysis in a discrete-time noncontractual setting. Marketing Science, 29(6):1086–1108, 2010.

DJ Finney. On the distribution of a variate whose logarithm is normally distributed. Supplement to the Journal of the Royal Statistical Society, 7(2):155–161, 1941.

Joseph L Gastwirth. The estimation of the lorenz curve and gini index. The review of economics and statistics, pp. 306–316, 1972.

Corrado Gini. Concentration and dependency ratios. Rivista di politica economica, 87:769–792, 1997.

Sunil Gupta, Dominique Hanssens, Bruce Hardie, Wiliam Kahn, V Kumar, Nathaniel Lin, Nalini Ravishanker, and S Sriram. Modeling customer lifetime value. Journal of service research, 9(2): 139–155, 2006.

Norman L Johnson, Samuel Kotz, and Narayanaswamy Balakrishnan. Lognormal distributions. Continuous univariate distributions, 1:207–227, 1994.

Mahboubeh Khajvand, Kiyana Zolfaghar, Sarah Ashoori, and Somayeh Alizadeh. Estimating customer lifetime value based on rfm analysis of customer purchase behavior: Case study.Procedia Computer Science, 3:57–63, 2011.

Diederik P Kingma and Jimmy Ba. Adam: A method for stochastic optimization. arXiv preprint arXiv:1412.6980, 2014.

Aurélie Lemmens and Christophe Croux. Bagging and boosting classification trees to predict churn. Journal of Marketing Research, 43(2):276–286, 2006.

Edward C Malthouse and Robert C Blattberg. Can we predict customer lifetime value? Journal of interactive marketing, 19(1):2–16, 2005.

Sebastian Ruder. An overview of multi-task learning in deep neural networks. arXiv preprint arXiv:1706.05098, 2017.

RM Sakia. The box-cox transformation technique: a review. Journal of the Royal Statistical Society: Series D (The Statistician), 41(2):169–178, 1992.

David C Schmittlein, Donald G Morrison, and Richard Colombo. Counting your customers: Who-are they and what will they do next? Management science, 33(1):1–24, 1987.

Rafet Sifa, Julian Runge, Christian Bauckhage, and Daniel Klapper. Customer lifetime value prediction in non-contractual freemium settings: Chasing high-value users using deep neural networks and smote. In Proceedings of the 51st Hawaii International Conference on System Sciences, 2018.

Richard L Trueswell. Some behavioral patterns of library users: The 80/20 rule. Wilson Libr Bull, 1969.

Ali Vanderveld, Addhyan Pandey, Angela Han, and Rajesh Parekh. An engagement-based customer lifetime value system for e-commerce. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 293–302. ACM, 2016. URL https://www.kdd.org/kdd2016/papers/files/adf0755-vanderveldAbr.pdf.

Rajkumar Venkatesan and Vita Kumar. A customer lifetime value framework for customer selection and resource allocation strategy. Journal of marketing, 68(4):106–125, 2004.

## 附录 A 对数正态分布均值估计的相对效率

若复购客户 LTV 确实服从对数正态分布，用对数正态损失估均值比用 MSE 更有效。设 $X_1,\ldots,X_n$ 独立同分布，且 $Y_i=\log X_i\sim\mathcal N(\mu,\sigma^2)$。由式（2），均值 $\theta$ 的最大似然估计为

$$
\hat\theta_{\mathrm{MLE}}=\exp\left(\bar Y+\frac{1}{2n}S_Y^2\right),
\tag{6}
$$

其中 $\bar Y=\sum_iY_i/n$，$S_Y^2=\sum_i(Y_i-\bar Y)^2$。样本量较大时，Finney（1941）给出的方差近似为

$$
\operatorname{Var}(\hat\theta_{\mathrm{MLE}})\approx\frac{1}{n}\left(\sigma^2+\frac12\sigma^4\right)\exp(2\mu+\sigma^2).
\tag{7}
$$

MSE 对应的算术均值估计为

$$
\hat\theta_{\mathrm{AVG}}=\frac1n\sum_{i=1}^n X_i.
\tag{8}
$$

由 Johnson et al.（1994）的方差公式与样本独立性得到

$$
\operatorname{Var}(X_i)=\left(\exp(\sigma^2)-1\right)\exp(2\mu+\sigma^2),
\tag{9}
$$

$$
\operatorname{Var}(\hat\theta_{\mathrm{AVG}})=\frac1n\left(\exp(\sigma^2)-1\right)\exp(2\mu+\sigma^2).
\tag{10}
$$

算术均值的方差更大，因为 MLE 方差只含 $\exp(\sigma^2)-1$ 的前两项 Taylor 展开。$\sigma$ 越大，效率差距越明显。可以将这一比较推广至 ZILN，因为正标签用对数正态损失，零值对应二元分类项。

每个 $\sigma$ 重复模拟 2,000 次。每次从 $\operatorname{Lognormal}(0,\sigma^2)$ 抽 10,000 个样本，随机等分为训练与测试集。比较算术均值（式 8）、最大似然（式 6）和 Finney（1941）的近似无偏估计：

$$
\hat\theta_{\mathrm{Finney}}=\exp\left(\hat\mu+\tfrac12\hat\sigma^2\right)\left[1-\frac{\hat\sigma^2(\hat\sigma^2+2)}{4n^2}+\frac{\hat\sigma^4(3\hat\sigma^4+44\hat\sigma^2+84)}{96n^2}\right].
\tag{11}
$$

在测试集上比较 MSE，MLE 和 Finney 的相对效率分别定义为 $\mathrm{MSE}_{\mathrm{AVG}}/\mathrm{MSE}_{\mathrm{MLE}}$ 与 $\mathrm{MSE}_{\mathrm{AVG}}/\mathrm{MSE}_{\mathrm{Finney}}$，越高越好。图 8 显示，当 $\sigma$ 较大时，MLE 的经验相对效率略高于 Finney。Finney（1941）式（27）给出的理论曲线与经验曲线吻合。

$$
\frac{\mathrm{MSE}_{\mathrm{AVG}}}{\mathrm{MSE}_{\mathrm{Finney}}}=\frac{\sigma^2+\frac{\sigma^4}{2}+\frac1{2n}\left(\sigma^6+\frac{\sigma^8}{4}\right)}{\exp(\sigma^2)-1}.
\tag{12}
$$

![图 8](A%20DEEP%20PROBABILISTIC%20MODEL%20FOR%20CUSTOMER%20LIFETIME%20VALUE%20PREDICTION_files/figure-8.png)

**图 8.** 相对于 MSE 算术均值估计的效率。比较 MLE（经验值）、Finney（经验和理论值）。式（12）按原文保留。
