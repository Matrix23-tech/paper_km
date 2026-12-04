# 延迟反馈建模中的点击后多次转化处理

*Handling Many Conversions Per Click in Modeling Delayed Feedback*

**Ashwinkumar Badanidiyuru、Andrew Evdokimov、Vinodh Krishnan、Pan Li、Wynn Vonnegut、Jayden Wang**

Ashwinkumar Badanidiyuru 隶属 Google Research，其余作者隶属 Google，机构均位于美国芒廷维尤。通讯作者为 Ashwinkumar Badanidiyuru（<ashwinkumarbv@google.com>）。

[本地原版 PDF](./Handling%20Many%20Conversions%20Per%20Click%20in%20Modeling%20Delayed%20Feedback.pdf) · [arXiv:2101.02284v1](https://arxiv.org/abs/2101.02284v1)（2021 年 1 月 6 日）

## 摘要

在按效果计费的数字广告中，预测点击后转化（购买或其他事件）的期望次数或价值是一项关键任务。训练转化优化模型时，如何处理转化的延迟反馈至关重要。一条点击可能带来多次转化，每次的延迟都不同。问题之所以难，是因为不同广告主的延迟分布各异，呈长尾，往往不服从某个特定的参数分布族，而且可能随时间变化。

我们用基于三个想法的无偏估计模型应对这些问题。第一，将标签拆为多个延迟时间桶中的标签之和，各桶仅在对应标签成熟后用于训练。第二，用温度计编码提高准确性、降低推理开销。第三，用辅助信息提高模型稳定性并处理分布漂移。

## 1 引言

几十年来，广告行业一直用触达人数，即看到广告的用户数，衡量广告效果并为广告机会定价。这适用于广告牌、报纸和电视等各类广告。在线广告最初也采用这种方式，按广告被看到的次数收费。时至今日，这在品牌广告中仍很常见。

随着在线广告平台日益成熟，广告主越来越能够自动瞄准更深层的目标。20 世纪 90 年代，按点击付费广告和更细粒度的定向开始出现。广告主仅在用户点击时付费，并能为不同用户群手动设定价值。结合决定展示哪条广告的实时竞价（RTB），平台需要构建点击率模型，预测某个广告主在特定曝光上获得点击的概率。

近年来，两种相互促进的趋势逐渐显现。首先，定向日益自动化。以往广告主必须明确指定希望触达的关键词或用户集合，如今平台越来越能够自动寻找有助于达成广告主目标的曝光，减少手工定向设置。同时，平台越来越允许广告主通过指定用户点击后有价值的事件（如购买），更详细地描述其目标。

一种简单的广告活动配置是由广告主指定关心的事件，并在总消耗上限和单次事件平均成本的约束下，尽可能多地促成点击广告的用户完成这些事件。更复杂的配置还为每次事件指定价值，将目标设为最大化广告活动带来的总价值。为了优化这些目标，平台除了像过去一样预估点击率，还需要预测点击后事件（通常称为「转化」）的次数或价值。

广告主可以将转化设置为**每次点击仅计一次**（Once Per Click，OPC）或**每次点击可计多次**（Many Per Click，MPC）。OPC 中，一次点击之后最多计一次转化。MPC 中，只要转化发生在点击后归因窗口内，同一次点击就可以计入任意多次转化。窗口由广告主设置，短至 2 小时，长至 90 天。

例如，网约车应用可以只针对点击后实际完成首次乘车的用户优化（OPC）。益智游戏可以在玩家达到第 20 关时报告一次转化（OPC），也可以在玩家每次进行应用内购买时都报告转化（MPC）。

针对 MPC 或 OPC 与 MPC 混合活动，构建模型来预测期望转化次数，比普通点击率预估或只计一次的转化预估多出几个难题。

1. 待预测的事件可能要等 90 天才会报告。
2. 单次点击或曝光可能关联多次事件，而且相当常见。归因窗口结束前无法确定该点击的所有事件是否都已观测到，因而延迟问题更加棘手。
3. 广告主可以按需定义事件，各种事件的发生频率和延迟分布差别很大。
4. 环境是非平稳的。广告主更新应用或网站会使用户行为变化，广告主有时会改变优化目标，也会创建目标各异的新活动。对新活动，模型很难泛化，因为事先不知道事件会如何定义。

为应对非平稳性，实践中常用在线训练，尽量让模型在接近实时的数据上更新。此时转化延迟尤其突出。越接近实时，模型越容易漏掉在训练等待时间之后才到达的转化，系统性地少看到一部分转化。批量训练同样会遇到部分样本标签尚未成熟的问题。本文关注在线训练，结果也可直接推广到批量训练。

本文构建了一个预估期望转化次数的模型。它能使用接近实时的数据训练，并使预测的长期偏差接近零，大幅缓解了缩短训练等待时间提高准确性与慢转化样本带来偏差之间的权衡。方法以非参数方式建模转化延迟的期望分布，并利用可取得的中间信息改善预测。

## 2 延迟建模的相关工作

延迟建模与删失反馈密切相关。已有大量工作，参见 Elkan 与 Noto（2008）及其参考文献。这些研究与本文问题相关，但其方法难以直接套用。Agarwal 等（2010）、Menon 等（2011）、Lee 等（2012）、Rosales 等（2012）研究了转化优化，但并未处理标签反馈延迟。

Chapelle（2014）首次形式化研究了转化优化中的延迟反馈。该工作及这一方向上随后的一批研究，均限于一次点击最多产生一次转化的特殊情形。Chapelle 的方法沿用生存分析的许多工具。它假设点击至转化的延迟服从指数分布，训练模型估计该分布，然后用贝叶斯法则，将给定点击已过去时长时观察到转化的概率表示为转化概率和延迟分布的函数，并用实际观测标签训练。

在同样的设定下，Hubbard 等（2019）用以 Beta 分布为先验的几何分布来建模延迟。Ktena 等（2019）研究逆倾向得分和重要性采样等损失。Yoshikawa 与 Imai（2018）用核函数值的加权和构造非参数延迟分布族。Mann 等（2019）在对抗式在线学习框架中研究这一问题。Ji 等（2017）使用 Weibull 分布族。Safari 等（2017）提出有偏估计量以提高效率。Vernade 等（2017）在多臂老虎机环境下研究。这些方法无法处理一次点击多次转化的更一般情形。

近期也有不预设参数化延迟分布的工作。Saito 等（2020）提出 CVR 预测器与偏差估计器的双重学习算法。Yasui 等（2020）采用常用于协变量偏移校正的重要性加权。Su 等（2020）利用点击后数据学习动态风险函数来校准延迟模型。Kato 与 Yasui（2020）根据样本构造无偏、凸的经验风险。这些工作也未扩展到 MPC。

Choi 等（2020）首次研究每次点击多次转化的延迟问题。他们扩展 Chapelle（2014），假设转化次数服从负二项分布，相邻转化之间的时间间隔服从指数分布。该方法有两个挑战。第一，它只适用于整数转化次数，难以推广到以实数为标签的期望价值预测。第二，如该文所指出，损失是非凸的，模型既可能给出高转化率、长延迟的解释，也可能给出低转化率、短延迟的解释。批量训练中，各批都有一些成熟数据帮助区分两种情形，实测可以正常工作。在线学习按时间训练越新的样本，就越难见到成熟数据。因此，本文提出的非参数方法在这类环境下更稳健。

## 3 预备知识

形式化地说，模型顺序训练时间范围 $[0,t)$ 内的样本，每个样本只访问一次。每个样本 $p$ 有两类特征。$X_p$ 是线上需要预测该样本时即可得到的特征。$L_p$ 是延迟出现的特征，可能从预测时刻 $t_p$ 持续更新到 $t_p+M$。$M$ 固定，窗口结束后忽略进一步更新。标签 $y_p\in[0,\infty)$ 可视为 $L_p$ 的一类。

为便于表述，将 $y_p$ 写成各事件的总次数或总价值。各事件对应 $\{y_{p,0},y_{p,1},\ldots\}$，分别在 $\{t_{p,0},t_{p,1},\ldots\}$ 变得可见。该方法也可用于完全连续的响应变量。

线上时刻 $t$，模型看到具有特征 $X_p$ 的新样本，用参数 $\theta$ 产生预测 $\bar y=f(X_p,\theta)$。我们希望在给定输入特征后、标签和延迟特征 $L_p$ 的时间分布相对平稳的假设下，预测既准确又无偏。

## 4 模型

### 4.1 核心思路

方法的基本目标是为每个样本建模其转化延迟分布。当标签仍不完整、其后可能随反馈到达而增加时，用子模型预测标签成熟后的数值，再用补全标签训练主模型。为此，我们提出由三项设计组成的模型结构。

#### 把标签拆成不同的延迟时间桶

设训练样本来自 $t_p$，希望在 $t_p+K$ 时训练它，且 $K<M$。此时已知 $[t_p,t_p+K)$ 内的标签部分。为了避免训练偏差，需要预测 $[t_p+K,t_p+M)$ 中剩余的标签。

一种做法是构建可对任意 $K$ 预测的模型，另一种是选取一组固定的预测边界。第一种要么假定参数化延迟分布，要么使用较复杂的时间序列模型。由于延迟分布异质性较强，我们选择固定边界的做法，以减少复杂度。

将最终标签拆成多个延迟桶内的转化之和，区间为 $[t_p,t_p+d_1)$、$[t_p+d_1,t_p+d_2)$、……、$[t_p+d_n,t_p+M)$。建立一组子模型 $f_i(X_p)$，分别预测 $[t_p+d_i,t_p+d_{i+1})$ 的标签，设 $d_0=0$，末桶的右边界为 $M$。为保证桶内标签已完整，子模型只使用样本年龄达到 $d_{i+1}$ 的样本，即观测时刻不早于 $t_p+d_{i+1}$。

如果要在 $t_k$ 为样本 $p$ 估计完整标签，找出起点不晚于 $t_k$ 的最新子模型 $f_m$。将已知标签截断至这个桶的左边界，再加上该桶与后面所有桶的预测，得到完整标签的估计。以转化次数为例，原文记作：

$$
y'_{p,t_k}
=\left|\{y_{p,i}:t_{p,i}<t_p+d_m\}\right|+\sum_{i\ge m}f_i(X_p).
$$

文中指出，单个子模型无偏估计其所在区间的标签，才能使这一分解在各个补全时点都得到无偏的完整标签估计。

#### 标签的温度计编码

上述方案在估计完整标签时，会丢弃 $t_p+d_m$ 之后、$t_k$ 之前的已观测事件。这些事件位于必须由子模型整体预测的桶内。要让这部分被丢弃的事件占比足够小，需要足够多的子模型。但是，随着桶划得更细，每个模型负责的时间段更短，非零标签也更少。

为缓解标签稀疏，引入**温度计编码**。将标签划入彼此重叠、右端点相同的时间桶：$[t_p,t_p+M)$、$[t_p+d_1,t_p+M)$、……、$[t_p+d_n,t_p+M)$。每个子模型学习从自己的起点到归因窗口结束之间的事件数。即使子模型较多，各子模型通常仍有足够长的预测区间，可缓解标签稀疏。

这种编码也降低推理开销。如果子模型分别只预测较短的桶，那么补全标签要运行覆盖其后各桶的子模型，预测完整窗口则要运行所有子模型。温度计编码只需要运行一个对应的模型。

#### 辅助信息

第三个想法是将延迟特征 $L_p$ 用作子模型输入，改善补全标签的准确性和偏差。具体而言，子模型 $f_i$ 接收**截至当前边界的标签**，即描述 $[t_p,t_p+d_i)$ 已发生标签的特征。按条件熵的关系 $H(Y\mid X)=H(Y)-I(X;Y)$，已观测标签和等待预测的标签互信息较高时，利用已观测标签可以降低预测目标的不确定性。图 1 反映了这一关系。

![图 1。不同延迟桶转化数量的相关系数矩阵。](./Handling%20Many%20Conversions%20Per%20Click%20in%20Modeling%20Delayed%20Feedback_files/figure-1.png)

**图 1**　不同延迟桶中的转化次数相关性。行列 $t_0$ 到 $t_5$ 表示不同的延迟桶，颜色表示皮尔逊相关系数。桶之间的高相关性表明，辅助信息能帮助子模型预测。

给子模型提供这些辅助信息，也使「给定模型输入后，延迟分布随时间保持平稳」这一假设更合理。例如，首次转化更晚的用户行为可能逐渐增多。即便这种变化未体现在常规输入特征上，子模型仍可在补全标签时根据辅助信息对漂移做出调整。

训练时使用的辅助信息，调用子模型推理时也必须能取得。温度计编码与这一要求相符。为 $f_i$ 提供截至 $t_p+d_i$ 的可用信息即可，因为只会在该边界到达后调用它。如果用互不重叠的桶，则可能在补全早期标签时调用所有后续模型。这会使可供所有模型使用的辅助信息限于 $t_p+d_1$ 之前。

### 4.2 训练设置

表 1 概括了实际训练的模型、训练标签、输入特征和可用于训练的样本。这种设置有几处细节。

首先，顺序训练中每个样本只访问一次。对在 $t_p+k$ 观测的样本，若 $k<d_i$，只会训练索引 $j<i$ 的子模型预测 $f_j$。如果所有预测来自同一个模型，正在训练的预测会影响当前未训练的预测，可能引起灾难性遗忘。独立训练各个预测对应的子模型有助于缓解这一问题。

其次，选择延迟桶数量也就是确定模型的预测数。桶太少时，训练会丢弃在桶内已发生的部分标签并用预测替代，从而损失信息。桶越多，整体训练开销越大。作者在实践中发现，**3 到 10 个桶**是较合理的选择。

![图 2。延迟校正模型的基本架构，包括主预测、辅助模型及各自的损失。](./Handling%20Many%20Conversions%20Per%20Click%20in%20Modeling%20Delayed%20Feedback_files/figure-2.png)

**图 2**　延迟校正预测模型的基本架构。$M$ 是该样本的归因窗口，$d_i$ 是调用相应辅助子模型做标签补全时样本已等待的时长。标签采用温度计编码。每个辅助模型把其起点之前已观测的标签用作辅助信息。对还未到归因窗口末尾的样本，使用子模型预测补全，主模型因而能在标签不完整时学习。

**表 1**　各子模型预测的目标、训练实际使用的标签、样本进入条件和特征。记 $y_p([a,b))$ 为样本 $p$ 在区间内的标签总量，$L_p([a,b))$ 为该区间提供的延迟特征，$t_k$ 为当前观测时刻。训练标签里的 $f_i$ 表示相应子模型的预测值。

| 模型 | 预测目标 | 训练标签 | 样本条件 | 特征 |
| --- | --- | --- | --- | --- |
| $f_n$ | $y_p([t_p+d_n,t_p+M))$ | $y_p([t_p+d_n,t_p+M))$ | $t_p+M\le t_k$ | $X_p\cup L_p([t_p,t_p+d_n))$ |
| $f_{n-1}$ | $y_p([t_p+d_{n-1},t_p+M))$ | $y_p([t_p+d_{n-1},t_p+d_n))+f_n$ | $t_p+d_n\le t_k$ | $X_p\cup L_p([t_p,t_p+d_{n-1}))$ |
| $f_{n-2}$ | $y_p([t_p+d_{n-2},t_p+M))$ | $y_p([t_p+d_{n-2},t_p+d_{n-1}))+f_{n-1}$ | $t_p+d_{n-1}\le t_k$ | $X_p\cup L_p([t_p,t_p+d_{n-2}))$ |
| … | … | … | … | … |
| $f_1$ | $y_p([t_p+d_1,t_p+M))$ | $y_p([t_p+d_1,t_p+d_2))+f_2$ | $t_p+d_2\le t_k$ | $X_p\cup L_p([t_p,t_p+d_1))$ |
| $f_0$ | $y_p([t_p,t_p+M))$ | $y_p([t_p,t_p+d_1))+f_1$ | $t_p+d_1\le t_k$ | $X_p$ |

> **译注**　图 2 和表 1 中，辅助模型的预测起点与其训练样本的最早可用时刻是不同概念。以 $f_1$ 为例，补全的是 $d_1$ 之后的转化；该行训练至少等到 $d_2$，因为要先观察 $[d_1,d_2)$ 内的转化，再用 $f_2$ 补齐更后面的部分。

## 5 实验评估

本节说明实验所用的具体设置。

**数据集。** 实验使用某商业移动应用商店的应用安装广告。每个样本是一条广告点击，标签是用户安装应用后在应用内发生的点击后事件。例如，对网约车应用，标签可以是在指定时间窗口内购买的乘车总次数。与 Chapelle（2014）一样，本文假设采用末次点击归因，各事件归给该用户最近一次广告点击。

**特征与模型。** 使用若干类别特征，将它们嵌入稠密向量空间，再将嵌入送入具有多个全连接层的深度神经网络。

**优化器与损失函数。** 使用 AdaGrad 优化器。回归任务采用泊松回归（Adrian Colin Cameron，1998），这是预估计数数据期望值的标准方法之一。作者认为结果也可推广到其他回归形式。所有超参数均以成熟标签训练时的似然最大化为目标调优。为使结果可复现，每种变体都采用模型集成（Shamir 与 Coviello，2020）。

**在线训练。** 这种模式在不少互联网企业中广泛使用（McMahan 等，2013），能够适应数据的非平稳性。训练从最早的样本开始，按时间戳顺序处理，直到遍历数据一遍。此后随新用户交互产生数据，可继续训练。训练期间评估时，先在每个样本上评估模型，再使用该样本训练。由此可估计，如果在任意时点将模型投入生产，它会表现如何。

### 5.1 对比模型

我们将所提算法与若干自然基线对比，并消融所提设计的不同部分。

- **M1，忽略延迟。** 在全部数据上训练，直接把最短等待时间内可观测的事件次数或价值作为标签，等待时间距点击不足 1 天。
- **M2，采用不同训练延迟。** 在全部数据上训练多个模型，每个模型从当前时刻往前等不同的时长。等得越久，观测到的标签越完整，样本也越旧。
- **M3，仅在成熟数据上训练。** 丢弃最近且标签尚未成熟的样本，只在标签完全成熟的样本上训练。
- **M4，去掉温度计编码。** 各子模型预测窗口 $(t_i,t_{i+1}]$ 内的标签，最终预测等于子模型预测之和。这会增加线上服务开销，实验也显示预测准确性下降。
- **M5，去掉辅助信息。** 子模型不使用预测区间之前观测到的标签，只使用线上预测时即可取得的特征。
- **Oracle，在完整标签上训练。** 假设没有延迟，在完整标签上训练泊松回归模型。实际中只有归因窗口结束后才取得完整标签，因此该模型用来表示此预测任务的性能上界。

### 5.2 结果

汇总所有广告主后，转化延迟看起来可能近似指数分布。但单个广告主的延迟未必服从任何特定分布族。图 3 展示了评估数据中某个广告主的延迟分布。纵轴为每个时间桶的转化数，横轴为距点击已经过去的时间。

![图 3。某广告主点击后转化次数随延迟变化的直方图。](./Handling%20Many%20Conversions%20Per%20Click%20in%20Modeling%20Delayed%20Feedback_files/figure-3.png)

**图 3**　数据的延迟分布。横轴为点击后的延迟天数，纵轴为桶内转化次数。横轴右端 `max_delay` 表示最大延迟。

我们在数据上评估各变体，从准确性和偏差两个维度比较。因为这些模型用泊松回归预测每次点击的转化数，所以用负泊松对数似然，即**泊松对数损失**，衡量准确性。损失越低，模型预测越接近真实的最终标签。偏差以模型预测除以安装后所有转化都到达时的真实观测标签来衡量。此时标签称为「成熟」。

训练时模型随数据到达更新，所以只看到在其训练延迟下已观测到的标签部分。评估则将预测与归因周期结束时归给该点击的真实成熟标签比较。

除全量数据外，我们还评估新广告活动和长延迟活动切片，以检验标签或数据有限时，本文模型是否优于基线。论文报告泊松对数损失的改善数值。由于数据为私有，偏差仅给出定性结果。作者指出，新模型偏差不超过 1%，说明校准良好。

> **译注**　正文用预测值与真实值之比描述偏差。图中的中性线标成 0%，对应这个比值等于 1。图中正值表示高估，负值表示低估。

![图 4。偏差和准确性曲线的模型图例。](./Handling%20Many%20Conversions%20Per%20Click%20in%20Modeling%20Delayed%20Feedback_files/figure-4.png)

**图 4**　偏差与准确性图共用的图例。`M2_delay_7d`、`M2_delay_15d` 为训练延迟 7 天和 15 天的 M2，`Proposed` 为本文方法，`Oracle` 为采用完整标签训练的参照。

图 5 展示全量数据上的预测偏差。M1 只在部分标签上训练，因此如预期出现明显的负偏差。其他模型的偏差都小于 M1，其中本文模型最接近中性偏差。在成熟数据上训练时，所有模型的表现一致。随着训练推进到更接近当前时刻的样本，顺序训练开始拉开各模型的表现。缺少辅助特征或温度计编码的变体由于缺乏中间信息，开始高估标签，出现正偏差。只在成熟数据上训练的 M3 在偏差上最接近本文模型，但仅使用成熟数据使其准确性明显更差（见图 6）。

![图 5。各模型在全量数据上的平均预测偏差曲线。](./Handling%20Many%20Conversions%20Per%20Click%20in%20Modeling%20Delayed%20Feedback_files/figure-5.png)

**图 5**　全量数据上各模型变体的平均预测偏差。横轴为评估日期，纵轴 0% 为无偏位置，颜色见图 4。

图 6 比较全量数据上的泊松对数损失。更准确的模型应有更低的泊松对数损失。本文模型相对于仅用成熟数据的基线 M3 降幅最大，所以在测试数据上准确性更高。去掉辅助特征（M5）或温度计编码（M4）的变体，损失比完整模型高。损失的改善也和训练延迟直接相关。如预期，训练延迟越短，模型使用的数据越新，准确性提升越大。M4、M5 的准确性收益接近本文模型，但二者出现正偏差，本文模型没有这种表现。

![图 6。全量数据上各模型相对于 M3 的泊松对数损失变化。](./Handling%20Many%20Conversions%20Per%20Click%20in%20Modeling%20Delayed%20Feedback_files/figure-6.png)

**图 6**　各变体相对于只使用成熟数据的 M3 的泊松对数损失变化。纵轴越低，损失下降越多。颜色见图 4。

图 7 和图 8 显示，差异在长延迟活动中更明显。本文模型能有效建模长尾延迟分布，并按数据不完整的情况补全标签，这与预期一致。采用较短训练延迟的其他模型（M1、延迟 7 天的 M2）在这些切片上准确性低得多，校准也明显更差。M4、M5 等相近的变体则因缺少中间信息，准确性更低，并有正偏差。

![图 7。长延迟样本上各模型相对于 M3 的泊松对数损失变化。](./Handling%20Many%20Conversions%20Per%20Click%20in%20Modeling%20Delayed%20Feedback_files/figure-7.png)

**图 7**　高延迟样本（第 90 百分位）上各模型相对于基线 M3 的泊松对数损失变化。横轴为评估日期，颜色见图 4。

![图 8。长延迟样本上各模型的平均预测偏差曲线。](./Handling%20Many%20Conversions%20Per%20Click%20in%20Modeling%20Delayed%20Feedback_files/figure-8.png)

**图 8**　高延迟样本（第 90 百分位）上各模型变体与基线 M3 的预测偏差对比。颜色见图 4。

另一个显著改进出现在上线仅几天的新活动中，这些活动的数据更加有限。通过辅助塔和辅助特征预测这些活动的延迟分布，本文模型能够快速适应和校准，准确性也高于其他变体（见图 9 和图 10）。温度计编码在这里更重要，可从表 2 中 M4 和本文模型在新广告主上的泊松对数损失差异看出。中间信息和辅助特征提供了准确预测新样本所需的信号。这也表明，与其他变体相比，本文模型对异常样本和有限数据更稳健。

![图 9。新活动上各模型的泊松对数损失变化。](./Handling%20Many%20Conversions%20Per%20Click%20in%20Modeling%20Delayed%20Feedback_files/figure-9.png)

**图 9**　评估开始时上线不足 10 天的活动中，各模型的泊松对数损失变化。颜色见图 4。

![图 10。新活动上各模型的平均预测偏差曲线。](./Handling%20Many%20Conversions%20Per%20Click%20in%20Modeling%20Delayed%20Feedback_files/figure-10.png)

**图 10**　评估开始时上线不足 10 天的活动中，各模型的预测偏差。颜色见图 4。

**表 2**　不同数据切片中各模型相对于 M3 的泊松对数损失变化。负数代表损失下降。粗体沿用原表，标出本文模型的结果。

| 模型 | 全量数据 | 长延迟广告主 | 新广告主 |
| --- | ---: | ---: | ---: |
| M3 | 0.0% | 0.0% | 0.0% |
| M1 | −6.6% | −7.68% | −0.32% |
| M2，延迟 7 天 | −6.8% | −7.97% | −0.6% |
| M2，延迟 15 天 | −5.9% | −7.1% | −1.13% |
| M4 | −7.7% | −9.13% | −0.4% |
| M5 | −7.92% | −9.3% | −1.7% |
| **本文模型** | **−8.6%** | **−10.16%** | **−1.81%** |
| Oracle | −9.1% | −10.87% | −2.0% |

## 6 扩展

下面说明如何将模型用于该问题的几种变体。

**转化价值。** 实验预测的是点击后的期望转化次数。业界还有一个重要变体，即每次转化可以有不同的价值，目标是预测点击后的期望总转化价值。将每桶标签从次数换成价值后，整体设计几乎无需改动，也可得到无偏估计。

**撤销与重报。** 以往处理转化延迟的研究假设已报告的转化不会改变。在实践中，广告主可能因顾客退货或发现转化欺诈，撤销或重报部分转化。只需把一次转化拆到不同时间桶，即在发生的桶记 $+1$，在撤销的桶记 $-1$，即可修改本文方法并保持无偏估计。这样定义的随机变量口径一致，但部分桶的标签可能为负，泊松回归无法直接处理。一种简单的做法是把桶的标签拆为正数部分和负数部分，让神经网络用独立的输出分别预测两部分。

## 7 结论

本文提出处理转化优化模型中点击后多次转化延迟反馈的方法。实验表明，该方法优于多种其他方案，消融结果显示各项设计均有作用。该方法在存在异常样本、数据量有限时也保持稳健，有望用于其他领域的延迟反馈问题。

## 8 致谢

作者感谢 Samuel Ieong、Eu-Jin Goh 和 Camille Wormser 的支持与宝贵意见。

## 参考文献

- Adrian Colin Cameron, P. K. T. *Regression analysis of count data*. Cambridge University Press, 1998.
- Agarwal, D., Agrawal, R., Khanna, R., and Kota, N. Estimating rates of rare events with multiple hierarchies through scalable log-linear models. In *Proceedings of the 16th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, KDD ’10, pp. 213–222, New York, NY, USA, 2010. ACM. ISBN 978-1-4503-0055-1. doi: 10.1145/1835804.1835834. URL <http://doi.acm.org/10.1145/1835804.1835834>.
- Chapelle, O. Modeling delayed feedback in display advertising. In *The 20th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, KDD ’14, New York, NY, USA - August 24 - 27, 2014*, pp. 1097–1105, 2014. doi: 10.1145/2623330.2623634. URL <https://doi.org/10.1145/2623330.2623634>.
- Choi, Y., Kwon, M., Park, Y., Oh, J., and Kim, S. Delayed feedback model with negative binomial regression for multiple conversions. In *Proceedings of the ADKDD’2020*, 08 2020.
- Elkan, C. and Noto, K. Learning classifiers from only positive and unlabeled data. In Li, Y., Liu, B., and Sarawagi, S. (eds.), *Proceedings of the 14th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, Las Vegas, Nevada, USA, August 24-27, 2008*, pp. 213–220. ACM, 2008. doi: 10.1145/1401890.1401920. URL <https://doi.org/10.1145/1401890.1401920>.
- Hubbard, D., Rostykus, B., Raimond, Y., and Jebara, T. Beta survival models. *CoRR*, abs/1905.03818, 2019. URL <http://arxiv.org/abs/1905.03818>.
- Ji, W., Wang, X., and Zhu, F. Time-aware conversion prediction. *Front. Comput. Sci.*, 11(4):702–716, August 2017. ISSN 2095-2228. doi: 10.1007/s11704-016-5546-y. URL <https://doi.org/10.1007/s11704-016-5546-y>.
- Kato, M. and Yasui, S. Learning classifiers under delayed feedback with a time window assumption. *CoRR*, abs/2009.13092, 2020. URL <https://arxiv.org/abs/2009.13092>.
- Ktena, S. I., Tejani, A., Theis, L., Myana, P. K., Dilipkumar, D., Huszár, F., Yoo, S., and Shi, W. Addressing delayed feedback for continuous training with neural networks in ctr prediction. In *Proceedings of the 13th ACM Conference on Recommender Systems*, RecSys ’19, pp. 187–195, New York, NY, USA, 2019. ACM. ISBN 978-1-4503-6243-6. doi: 10.1145/3298689.3347002. URL <http://doi.acm.org/10.1145/3298689.3347002>.
- Lee, K., Orten, B., Dasdan, A., and Li, W. Estimating conversion rate in display advertising from past performance data. In Yang, Q., Agarwal, D., and Pei, J. (eds.), *The 18th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, KDD ’12, Beijing, China, August 12-16, 2012*, pp. 768–776. ACM, 2012. doi: 10.1145/2339530.2339651. URL <https://doi.org/10.1145/2339530.2339651>.
- Mann, T. A., Gowal, S., György, A., Hu, H., Jiang, R., Lakshminarayanan, B., and Srinivasan, P. Learning from delayed outcomes via proxies with applications to recommender systems. In *Proceedings of the 36th International Conference on Machine Learning, ICML 2019, 9-15 June 2019, Long Beach, California, USA*, pp. 4324–4332, 2019. URL <http://proceedings.mlr.press/v97/mann19a.html>.
- McMahan, H. B., Holt, G., Sculley, D., Young, M., Ebner, D., Grady, J., Nie, L., Phillips, T., Davydov, E., Golovin, D., Chikkerur, S., Liu, D., Wattenberg, M., Hrafnkelsson, A. M., Boulos, T., and Kubica, J. Ad click prediction: a view from the trenches. In Dhillon, I. S., Koren, Y., Ghani, R., Senator, T. E., Bradley, P., Parekh, R., He, J., Grossman, R. L., and Uthurusamy, R. (eds.), *The 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, KDD 2013, Chicago, IL, USA, August 11-14, 2013*, pp. 1222–1230. ACM, 2013. doi: 10.1145/2487575.2488200. URL <https://doi.org/10.1145/2487575.2488200>.
- Menon, A. K., Chitrapura, K. P., Garg, S., Agarwal, D., and Kota, N. Response prediction using collaborative filtering with hierarchies and side-information. In Apté, C., Ghosh, J., and Smyth, P. (eds.), *Proceedings of the 17th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, San Diego, CA, USA, August 21-24, 2011, pp. 141–149. ACM, 2011. doi: 10.1145/2020408.2020436. URL <https://doi.org/10.1145/2020408.2020436>.
- Rosales, R., Cheng, H., and Manavoglu, E. Post-click conversion modeling and analysis for non-guaranteed delivery display advertising. *Proceedings of the fifth ACM international conference on Web search and data mining. 2012.*, pp. 293–302, 2012.
- Safari, A., Altman, R. M., and Loughin, T. M. Display advertising: Estimating conversion probability efficiently, 2017.
- Saito, Y., Morishita, G., and Yasui, S. Dual learning algorithm for delayed conversions. In Huang, J., Chang, Y., Cheng, X., Kamps, J., Murdock, V., Wen, J., and Liu, Y. (eds.), *Proceedings of the 43rd International ACM SIGIR conference on research and development in Information Retrieval, SIGIR 2020, Virtual Event, China, July 25-30, 2020*, pp. 1849–1852. ACM, 2020. doi: 10.1145/3397271.3401282. URL <https://doi.org/10.1145/3397271.3401282>.
- Shamir, G. I. and Coviello, L. Anti-distillation: Improving reproducibility of deep networks, 2020.
- Su, Y., Zhang, L., Dai, Q., Zhang, B., Yan, J., Wang, D., Bao, Y., Xu, S., He, Y., and Yan, W. An attention-based model for conversion rate prediction with delayed feedback via post-click calibration. In Bessiere, C. (ed.), *Proceedings of the Twenty-Ninth International Joint Conference on Artificial Intelligence, IJCAI 2020*, pp. 3522–3528. ijcai.org, 2020. doi: 10.24963/ijcai.2020/487. URL <https://doi.org/10.24963/ijcai.2020/487>.
- Vernade, C., Cappé, O., and Perchet, V. Stochastic bandit models for delayed conversions. In *Proceedings of the Thirty-Third Conference on Uncertainty in Artificial Intelligence, UAI 2017, Sydney, Australia, August 11-15, 2017*, 2017. URL <http://auai.org/uai2017/proceedings/papers/137.pdf>.
- Yasui, S., Morishita, G., Fujita, K., and Shibata, M. A feedback shift correction in predicting conversion rates under delayed feedback. In Huang, Y., King, I., Liu, T., and van Steen, M. (eds.), *WWW ’20: The Web Conference 2020, Taipei, Taiwan, April 20-24, 2020*, pp. 2740–2746. ACM / IW3C2, 2020. doi: 10.1145/3366423.3380032. URL <https://doi.org/10.1145/3366423.3380032>.
- Yoshikawa, Y. and Imai, Y. A nonparametric delayed feedback model for conversion rate prediction. *CoRR*, abs/1802.00255, 2018. URL <http://arxiv.org/abs/1802.00255>.
