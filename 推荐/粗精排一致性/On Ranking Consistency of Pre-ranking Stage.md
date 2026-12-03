# 粗排阶段的排序一致性研究

*On Ranking Consistency of Pre-ranking Stage*

**Siyu Gu、Xiangrong Sheng** · 中国北京 · <gusuperstar@gmail.com>

[本地原版 PDF](./On%20Ranking%20Consistency%20of%20Pre-ranking%20Stage.pdf) · [arXiv:2205.01289v5](https://arxiv.org/abs/2205.01289v5)（2022 年 11 月 3 日）

## 摘要

广告等工业排序系统会将多个目标融合为一个最终目标，据此给候选项排序，兼顾用户需求与商业目标。为降低计算开销，系统通常采用由召回、粗排和精排组成的级联架构。每个阶段可对不同目标采用不同模型，再融合这些模型的输出，计算最终目标的得分。多阶段排序带来了一个新问题：精排阶段的排序列表可能与前序阶段不一致。例如，一些本应在精排名列前茅的候选项，可能在前序阶段排在末尾。本文关注粗排和精排之间的排序一致性。

具体而言，我们形式化定义了排序一致性问题，并提出排序一致性分数（Ranking Consistency Score，RCS）作为评估指标。我们发现，排序一致性直接影响线上效果。传统评估主要关注各个目标各自的排序质量。RCS 考察的是融合后的最终目标在两个阶段之间的一致性，因此更适合评估这一问题。最后，我们从样本选择和学习算法两方面提出多种改进方法。在中国某大型电商平台上的实验验证了所提指标和方法的有效性。

**CCS 分类**　信息系统 → 信息检索\
**关键词**　排序一致性、多目标、排序系统

## 1 引言

大型广告和推荐等工业排序系统需要从通常包含数十亿个候选项的庞大候选库中，选出少量候选项 [3, 11, 21]。这类系统有两个主要特点。

- **级联架构。** 系统通常分为召回、粗排和精排三个阶段。如图 1(a) 所示，各阶段处理的候选量级不同。每个阶段先排序，再把排在前面的候选项交给下一阶段。在展示广告系统中，粗排接收数千个候选项，返回最优的数百个。精排使用复杂模型 [8, 19]，前序阶段采用较简单的模型 [3, 14]。级联架构使系统能够从庞大的候选库中完成排序，同时满足严格的延迟和计算成本约束。
- **多目标。** 为兼顾用户的多样化需求和商业目标，工业系统需要考虑有效千次展示成本（eCPM）、点击率（CTR）和商品交易总额（GMV）等多个目标。各阶段通常分别估计不同目标 [4, 19]，随后融合得到该阶段的最终得分，如图 1(b) 所示。

![图 1。左图展示由召回、粗排和精排组成的级联漏斗，右图展示广告系统从单目标估计到多目标融合的流程。](./On%20Ranking%20Consistency%20of%20Pre-ranking%20Stage_files/figure-1.png)

**图 1**　(a) 由召回、粗排和精排组成的级联架构示例。每个阶段逐步筛选上一阶段的结果。图中的量级示例依次为 $10^6$、$10^3$、$10^2$ 和 $10$，对应召回候选库、粗排候选集、入围集与最终曝光集。(b) 多目标排序系统（以广告系统为例）。CTR 模型输出 pCTR，CVR 模型输出 pCVR，出价模型可利用 pCVR 生成出价，融合模块将各目标合成为最终得分。

精排使用比粗排更复杂的模型，排序质量通常更高。因此，即使输入同一批候选项，粗排与精排也可能给出不同的顺序。我们将两个阶段排序结果的吻合程度称为**排序一致性**。表 1 用一个简化的广告示例说明多目标系统为何容易出现不一致。出价（bid）和预估点击率（pCTR）分别是两个单目标，融合目标为 $\mathrm{eCPM}=\mathrm{bid}\times\mathrm{pCTR}$。可以看到，即使 pCTR 和 bid 各自的顺序都一致，融合后的 eCPM 顺序也可能改变。

**表 1**　广告系统示例。两个阶段的单目标顺序一致，融合 pCTR 与 bid 后的排序却不同。

| 样本 | 粗排出价 | 粗排 pCTR | 粗排融合分 | 粗排名次 | 精排出价 | 精排 pCTR | 精排融合分 | 精排名次 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 0.4 | 3.2 | 1 | 8 | 0.2 | 1.6 | 3 |
| 2 | 6 | 0.5 | 3.0 | 2 | 6 | 0.5 | 3.0 | 2 |
| 3 | 4 | 0.6 | 2.4 | 3 | 4 | 0.8 | 3.2 | 1 |

排序不一致会损害系统表现。精排高分、粗排低分的候选项竞争力较弱，可能在进入精排之前就被淘汰，影响系统效果。粗排高分、精排低分的候选项进入精排后又无法获得曝光，消耗了精排算力，降低了系统效率。

理想情况下，粗排和精排都使用精排模型提供服务，两个阶段就能保持一致。我们据此定义排序一致性分数（RCS）。先在整个粗排候选集上直接用精排模型选出**理想曝光集**，模拟两个阶段都用精排模型的情形。然后，计算理想曝光集有多大比例被粗排模型所选的**入围集**命中，并在各请求上取平均。RCS 的计算过程见图 2。

计算 RCS 的难点在于，受线上延迟限制，生产系统无法在完整的粗排候选集上记录精排模型的预测。我们为此提出在**在线模拟器**中部署精排模型。模拟器不承担主流量的在线服务，因此不受主链路的延迟约束。每个请求同时发往生产系统和模拟器，模拟器负责记录精排模型在粗排候选集上的预测分数。

RCS 可以用于评估粗排模型，还可以帮助定位引起不一致的模型。为找出影响排序一致性的因素，我们在生产环境中以 RCS 为指标开展了大量实验。结果发现，**排序质量**和**代理校准**（粗排模型的输出与精排模型的输出对齐）都会影响排序一致性。常见做法主要看模型的排序质量，例如 CTR 模型的排序质量。选择粗排模型时，这两个方面都应纳入评估。

我们还发现，未曝光样本上的不一致更加严重。为缓解这一问题，我们从样本选择和学习算法两方面改进粗排。训练样本来自粗排候选集。学习算法有两种，一是蒸馏精排模型在粗排候选集上的预测分数，二是直接学习精排给出的顺序。所提方法提高了排序一致性，进而改善了线上系统表现。

本文的贡献如下。

- 我们发现粗排与精排的一致性对工业系统表现有显著影响，采用召回率来衡量这一点，并将该指标称为排序一致性分数（RCS）。RCS 既能评估粗排模型，也能定位粗排中引起不一致的模块。
- 我们在生产环境中以 RCS 为指标开展了大量实验，发现单目标模型的排序质量和代理校准都会影响排序一致性。
- 我们提出样本选择与学习算法，使粗排更好地对齐精排。实验结果显示，这些方法明显提高了排序一致性。写作时，所提方法已部署于中国某大型电商平台的展示广告系统，线上 A/B 实验验证了其有效性。

## 2 预备知识

本节简要介绍采用级联架构的多目标排序系统，并讨论粗排模型常用评估方式的问题。

### 2.1 采用级联架构的多目标排序系统

搜索引擎、推荐和广告等工业系统通常采用由召回、粗排和精排组成的级联架构。各阶段逐步筛选前一阶段的结果 [3, 7, 14]。

- **召回阶段**从通常含有数十亿甚至数万亿个候选项的大型召回候选库中检索一个较小的子集。常用方法包括最近邻搜索 [3] 和树模型 [22]。
- **粗排阶段**接收召回阶段的输出，本文称其为**粗排候选集**（pre-ranking set）。粗排输出**入围集**（competitive set），供精排使用。粗排可以采用深度神经网络，使用少量特征以及简化的模型结构 [14]。
- **精排阶段**通常只需处理数百个候选项，因此可以采用大量用户、候选项和上下文特征，使用复杂的模型结构 [1, 12, 20]。精排用不同模型给出各个目标的预测。

系统在取得各目标的预测分数后，将多个单目标融合成一个最终目标。例如，广告系统可以按 pCTR 与 bid 的乘积（即 eCPM）排序，返回融合分数最高的前 $k$ 个候选项，例如 $k=5$。这前 $k$ 个候选项组成**曝光集**（win set），会展示给用户。

本文研究粗排与精排之间的排序一致性。设粗排候选集为 $D=\{d_1,\ldots,d_n\}$，对应的特征为 $X=\{x_1,\ldots,x_n\}$。$f_i$ 为第 $i$ 个目标训练得到的粗排模型，$f_i(x_j)$ 为模型对第 $j$ 个候选项的预测。$F_i(X)=\{f_i(x_1),\ldots,f_i(x_n)\}$ 表示对 $X$ 中所有候选项在目标 $i$ 上的预测分数列表。得到全部 $M$ 个目标的预测 $F_1(X),\ldots,F_M(X)$ 后，系统将这些分数融合成最终排序分数。

$$
G(X)=g\bigl(F_1(X),\ldots,F_M(X)\bigr). \tag{1}
$$

其中 $g$ 是预定义的融合函数。以在线广告为例，$f_1$ 为 pCTR 模型，$f_2$ 给出出价，$g(F_1(X),F_2(X))=F_1(X)\odot F_2(X)$ 为逐元素相乘。

### 2.2 粗排模型常用评估方式的问题

一种常见的离线评估方式是使用 AUC 或分组 AUC（GAUC）[20, 21]，逐一衡量 pCTR 等粗排模型的排序质量，然后挑选排序质量最好的模型做线上实验。这样做评估的是各单目标模型各自的表现，无法衡量所有目标融合后粗排与精排的一致性。即使各个模型的排序质量都不错，融合以后也可能出现表 1 所示的不一致。

## 3 重新审视排序一致性

本节提出用召回率衡量粗排与精排之间的排序一致性，并介绍实现细节。

### 3.1 排序一致性分数

评估粗排与精排的一致性时，应考察融合所有目标之后的排序。我们先形式化定义**完全一致**。

$$
f_i(x)=\bar f_i(x),\qquad
\forall x\in\mathcal X,\quad \forall i\in\{1,\ldots,M\}. \tag{2}
$$

其中 $\mathcal X$ 表示粗排阶段的所有样本，$f_i$ 和 $\bar f_i$ 分别是第 $i$ 个目标的粗排模型和精排模型。式（2）要求两个阶段在所有样本上的预测值都相同。真实系统中，粗排与精排的模型容量不同，完全一致很难实现。排序一致性所需的条件更宽松。假设系统把两阶段合在一起，直接用精排模型从粗排候选集中选出曝光项，这批候选项称为**理想曝光集**。粗排负责从粗排候选集中选出入围集。只要入围集包含理想曝光集的所有候选项，即满足式（3），就认为两阶段排序一致。

$$
K_r\subseteq C_r,\qquad \forall r\in R. \tag{3}
$$

其中，$K_r$ 和 $C_r$ 分别表示请求 $r$ 的理想曝光集和入围集，$R$ 是全部用户请求的集合。

受式（3）启发，我们提出排序一致性分数（RCS）作为评估指标。

$$
\mathrm{RCS}=\frac{1}{|R|}\sum_{r\in R}
 \frac{|K_r\cap C_r|}{|K_r|}. \tag{4}
$$

该指标是入围集 $C_r$ 覆盖理想曝光集 $K_r$ 中候选项的比例在各请求上的平均值，属于文献 [9, 14] 所述的召回率指标。本文明确其计算过程，并说明如何用 RCS 评估粗排模型、定位粗排阶段不一致的模块。

RCS 的计算分三步。

1. 设 $X_r$ 为请求 $r$ 的粗排候选集。使用精排模型在整个 $X_r$ 上计算融合得分 $\bar G(X_r)=g(\bar F_1(X_r),\ldots,\bar F_M(X_r))$，取分数最高的前 $k$ 个候选项构成理想曝光集 $K_r$。
2. 对每个请求 $r\in R$，按粗排融合分数 $G(X_r)$ 选出最高的前 $c$ 个候选项，构成入围集 $C_r$。
3. 按式（4）计算 $C_r$ 对 $K_r$ 的覆盖比例，再对所有请求取平均。

![图 2。对每个请求，粗排和精排分别从同一个粗排候选集选出入围集与理想曝光集，再计算二者的交集。](./On%20Ranking%20Consistency%20of%20Pre-ranking%20Stage_files/figure-2.png)

**图 2**　排序一致性分数（RCS）的计算。粗排取前 $c$ 得到 $C_r$，精排取前 $k$ 得到 $K_r$。对每次请求，用交集的大小除以 $|K_r|$，然后对所有请求取平均。

RCS 可以看作粗排候选集上的召回率，衡量粗排为精排保留了多少高价值候选项，因而和粗排的任务目标一致。图 2 展示了计算过程。RCS 取决于入围集大小 $c$ 和曝光集大小 $k$。入围集扩大时，进入精排的候选项增加，RCS 也随之提高或保持不变。

计算 RCS 需要知道精排在整个粗排候选集上的融合分数。工业系统通常只记录入围集上的 pCTR 等预测。为获取粗排候选集的精排分数，我们将每个请求复制一份发送至在线模拟器，让它记录粗排候选集上的精排预测，如图 3 所示。模拟器独立于生产系统，不受生产延迟限制。采集的分数可供分析，也可以据此实时计算 RCS，监控线上系统的排序一致性。算法 1 给出了计算 RCS 的 SQL 风格伪代码。

**算法 1**　计算 RCS 的 SQL 风格伪代码。输入为 $k$、$c$、模拟器日志 `SIMULATOR_LOG` 和线上服务日志 `ONLINE_SERVICE_LOG`，输出为 RCS。

```sql
SELECT SUM(IF(C.pv IS NOT NULL, 1, 0)) / SUM(K.pv) AS RCS
FROM (
    SELECT *
    FROM (
        SELECT request_id, pv, item_id,
               ROW_NUMBER() OVER (
                   PARTITION BY request_id ORDER BY g_score DESC
               ) AS rank_pos
        FROM SIMULATOR_LOG
    )
    WHERE rank_pos <= k
) K -- 理想曝光集
LEFT JOIN (
    SELECT *
    FROM (
        SELECT request_id, pv, item_id,
               ROW_NUMBER() OVER (
                   PARTITION BY request_id ORDER BY g_prime_score DESC
               ) AS pre_rank_pos
        FROM ONLINE_SERVICE_LOG
    )
    WHERE pre_rank_pos <= c
) C -- 入围集
ON K.request_id = C.request_id AND K.item_id = C.item_id;
```

> **译注**　伪代码将原文的粗排得分字段 `g’_score` 写作 `g_prime_score`。式（4）定义的是请求级平均。若每个请求的理想曝光集大小相同，且每条理想曝光记录的 `pv` 为 1，伪代码的整体命中比率与请求级平均一致。若大小可变，按式（4）实现时需先算各请求的覆盖率，再取平均。

![图 3。用户请求送往生产系统，同时复制到在线模拟器。两条链路均有召回、粗排和精排，分别记录线上服务日志和模拟器日志。](./On%20Ranking%20Consistency%20of%20Pre-ranking%20Stage_files/figure-3.png)

**图 3**　在线模拟器记录精排模型在粗排候选集上的预测。生产链路处理用户请求并写入线上服务日志。复制请求进入模拟链路，后者不受生产延迟约束，生成模拟器日志。

### 3.2 评估单目标模型

优化粗排的常见做法是分别迭代 CTR、CVR 等不同目标的模型。由于各模型的输出会被融合为最终排序分，模型之间会相互影响。衡量某个单目标模型表现的一种方法是固定其他模型，只改动这个模型，观察 RCS 的变化。以 RCS 为指标，我们发现迭代单目标模型时，**排序质量**和**代理校准**都与排序一致性密切相关。

#### 3.2.1 代理校准

每个单目标的预测都会参与最终融合分的计算，因此预测分数的尺度也需要对齐。表 1 中的粗排 pCTR 排序质量与精排对齐，但 pCTR 的绝对数值不同，乘上出价后就改变了排序。为简化讨论，我们假定各模型都是概率模型，会对相应目标给出概率估计。根据式（2），我们将**代理校准**定义为使粗排模型的预测值与精排模型的预测值相匹配。

代理校准与通常所说的校准 [5] 类似。通常的校准衡量预测得分是否与真实概率相符，依赖点击等用户响应标签。粗排候选集中的大多数样本都未曝光，无法取得这类标签。代理校准把校准概念扩展到粗排候选集，用精排模型的输出作为代理真值。因此，期望校准误差（ECE）[5]、预估点击率与实际点击率之比（PCOC）[12] 等常用校准指标也可用于评估代理校准。

#### 3.2.2 排序质量

代理校准衡量的是粗排和精排预测数值的对齐程度。排序模型（如 CTR 模型）在实践中通常用曝光集上的排序质量来评估。对粗排 CTR 模型，我们发现使粗排与精排的排序顺序对齐，也有助于提升排序表现。衡量单目标粗排模型的一种做法是计算**单目标 RCS**。评估第 $i$ 个目标时，将融合函数 $g$ 设为恒等函数，即 $G(X)=g(F_i(X))=F_i(X)$。此时，单目标 RCS 衡量该目标的粗排模型和精排模型在排序质量上的对齐程度。

### 3.3 定位粗排不一致的原因

RCS 也能用来定位导致不一致的模块。先计算粗排与精排之间的 RCS，理想情况下应接近 1.0。随后用对应的精排模型逐个替换粗排模型，并重新计算 RCS。如果替换某个模型会明显提高 RCS，就可以据此定位造成不一致的粗排模型。全部替换时，RCS 为 1.0。以表 1 为例，用精排 pCTR 模型替换粗排 pCTR 模型后，RCS 升至 1.0，说明该例中造成不一致的是粗排 pCTR 模型。

找到问题模型后，可以通过提升它的排序质量和代理校准来改进它。第 4 节提出多种提高排序一致性的方法。

## 4 方法

本节从样本选择和学习算法两方面改进排序一致性。

### 4.1 样本选择

工业排序系统通常收集曝光集中的已曝光样本来训练模型。线上服务时，粗排模型要给整个粗排候选集打分，其中大部分样本从未曝光。训练样本与服务样本的这种差异称为**样本选择偏差**（Sample Selection Bias，SSB）[10]。我们发现，它也会导致排序不一致。具体而言，粗排与精排在曝光集上的预测分布相似，在粗排候选集上的分布则明显不同。第 5.4 节会讨论相应结果。这表明不一致在未曝光样本上更严重，因为这些样本没有进入训练集。

为了缓解样本选择偏差导致的不一致，我们用粗排候选集中的样本训练粗排模型。这里有两个困难。第一，未曝光样本没有用户互动标签。第二，粗排候选集通常是曝光集的数百倍，甚至上千倍，模型难以实时使用全部样本训练。为解决第一个问题，可以用精排模型的预测分数作为**代理标签**，因为一致性要求粗排对齐精排。对每个用户请求，在在线模拟器上运行的精排模型为粗排候选集中的每个候选项打分，以这些分数作为粗排训练标签。为解决第二个问题，可以采用降采样策略减少训练样本量，例如从粗排候选集均匀采样，或者从规模较小的入围集均匀采样。

### 4.2 学习算法

我们提出两种提高排序一致性的学习算法。第一种蒸馏精排模型的预测分数，以改进代理校准。第二种直接学习精排的排序顺序。

#### 4.2.1 蒸馏多个模型以改善代理校准

提高排序一致性的一种做法是改善各粗排模型的代理校准，使每个粗排单目标模型的预测值尽可能接近对应的精排模型。具体做法是对粗排候选集降采样，使用精排模型的预测结果作为代理标签，训练粗排模型拟合这些标签。这可以看成一种特定的知识蒸馏方法 [6]，将教师模型（精排模型）的知识传递给学生模型（粗排模型），蒸馏发生在粗排候选集上。已有推荐模型的蒸馏工作 [13, 16] 主要利用曝光集。本文在粗排候选集上蒸馏，目标是改善代理校准，从而提高排序一致性。

图 4(a) 展示了模型结构。精排模型的 logit 用作代理标签，均方误差用作损失函数。

$$
\frac{1}{N}\sum_i
 \bigl(\operatorname{logit}_{\text{精排},i}-\operatorname{logit}_{\text{粗排},i}\bigr)^2. \tag{5}
$$

其中 $N$ 是样本数。式（5）的训练目标是拟合精排模型的 logit。线上服务时，再通过激活层得到最终输出，例如 CTR 模型使用 sigmoid。

> **原文脚注 1**　logit 指模型最后一个激活层（例如 sigmoid 或 softmax）之前的输出。式（5）在两个 logit 上显式标注了样本下标 $i$。

这是一种用于粗排的端到端校准方法，目标是保持粗排与精排的一致性。还可以探索其他蒸馏目标或后校准方法，例如保序回归 [17]，以进一步改善代理校准。这有待后续研究。

#### 4.2.2 用单个模型学习排名顺序

粗排的常见做法和精排相似，为不同目标各建一个模型。多个模型的误差在融合时也会叠加、放大，使粗排顺序更容易与精排不一致。粗排的任务是尽可能多地为精排保留理想曝光集中的候选项。因此，可以降低学习任务的复杂度，用单个模型直接学习精排给出的顺序。

具体来说，先对粗排候选集降采样构造训练集，再用精排各模型的预测结果计算融合排序分。对每个请求，按融合分排列训练样本，将问题转化为**学习排序**（Learning to Rank，LTR）问题。粗排模型的目标是学会像精排一样给粗排候选集排序。

为进一步降低学习成本，可以将按融合分排好的列表切成若干连续分段，每段包含名次相邻的候选项。例如，可以把排在前面、获得曝光的候选项视为正样本（$y=1$），其余视为负样本（$y=0$）。更一般的做法是划成 $k$ 段，令 $y\in\{1,\ldots,k\}$，让模型学会区分不同分段的候选项。本文使用式（6）的成对 RankNet 损失 [2]。

$$
-\sum_{i\ne j}
 \mathbb{1}_{y_i>y_j}\log
 \frac{\exp(s_i-s_j)}{1+\exp(s_i-s_j)}. \tag{6}
$$

其中，$y_i$ 和 $y_j$ 分别是第 $i$、$j$ 个样本的分段标签，$s_i$ 和 $s_j$ 是模型给它们的分数。模型结构见图 4(b)。这样，一个模型就能直接拟合排序顺序。

![图 4。左图是各目标的精排、粗排模型之间的 logit 蒸馏。右图是单个粗排模型从精排的排名分段标签学习顺序。](./On%20Ranking%20Consistency%20of%20Pre-ranking%20Stage_files/figure-4.png)

**图 4**　(a) 蒸馏多个模型以改善代理校准。对 CTR、CVR 等目标分别蒸馏。以 CTR 为例，精排教师和粗排学生都将特征嵌入拼接、展平，再经过多层感知机（MLP）的全连接层（FC）产出 logit。蒸馏损失作用于两个 logit，sigmoid 将 logit 转为 pCTR。(b) 用单个模型学习精排的排名顺序。精排名次分段（图中为 $y=1$ 至 $5$）提供监督信号，单个 MLP 输出排序分。

## 5 实验

我们在真实的展示广告系统中开展实验，验证以下观点。

- 排序一致性影响线上表现。
- 单目标模型的代理校准和排序质量是影响排序一致性的重要因素。
- 用 RCS 可以定位粗排中导致不一致的模块。所提方法可以提高排序一致性和线上表现。

实验来自一个具体的广告系统，本文的分析方法也适用于其他排序系统及其各个阶段。

### 5.1 实验设置

该广告系统的最终目标为有效千次展示成本（eCPM），等于出价与 pCTR 的乘积。出价和 pCTR 是两个单目标。出价可以是初始出价（init-bid），也可以是优化出价（opt-bid）。

- **init-bid** 是广告主为某条广告给出的初始出价。
- **opt-bid** 是系统在初始出价基础上调整后的出价。在该广告系统中，系统可能根据当前流量质量帮助广告主提高或降低出价 [21]。具体来说，opt-bid 是 init-bid、pCVR 和广告主预算等信息的函数。

精排用一个复杂模型估计 pCTR，本文称之为 **Rank**。粗排比较五个模型：Logloss、Logloss-small、Logloss-med、Distill-Pre 和 LTR。为与原文记号一致，以下用 $|\mathrm{Rank}|$、$|\mathrm{Logloss}|$、$|\mathrm{Logloss\text{-}small}|$、$|\mathrm{Logloss\text{-}med}|$、$|\mathrm{Distill\text{-}Pre}|$ 和 $|\mathrm{LTR}|$ 表示对应模型的输出，竖线是模型输出记号。

- **Rank** 是精排的 pCTR 模型，采用 CAN [18] 架构。训练数据来自曝光集。用户点击广告时，样本标签为 1，否则为 0。
- **Logloss** 是 Rank 的简化版本，使用更少的特征，模型结构也更简单。它同样在曝光集上训练，采用对数损失。
- **Logloss-small** 使用的特征少于 Logloss，模型结构和训练方式与 Logloss 相同。
- **Logloss-med** 使用中等规模的特征集，特征多于 Logloss-small、少于 Logloss，模型结构和训练方式与 Logloss 相同。
- **Distill-Pre** 是本文提出的蒸馏模型，使用降采样后的粗排候选集训练。实验中直接选取入围集作为训练集。
- **LTR** 是本文提出的学习排名顺序的模型，也使用入围集训练。广告系统需要考虑激励相容性（IC）和个体理性（IR）。作者指出，广告主提高出价时，系统需要保证广告的胜出机会不会下降 [15]。为满足出价单调性，粗排分数写成 $\text{init-bid}\times|\mathrm{LTR}|$，其中 $|\mathrm{LTR}|$ 拟合 $|\mathrm{Rank}|\times\frac{\text{opt-bid}}{\text{init-bid}}$。线上推理时，粗排使用广告主提供的出价。

**实现细节。** 所有模型均用过去 60 天的数据训练。Logloss、Distill-Pre 和 LTR 使用相同的特征集和模型结构，模型容量可公平比较。

### 5.2 排序一致性

我们将这些模型部署到展示广告系统中做 A/B 实验，用三天的线上服务日志及模拟器日志计算 RCS。实验将精排固定为 opt-bid 与 Rank 的组合，并替换粗排模型，观察排序一致性与线上表现的关系。线上指标为 CTR 和千次展示收入（RPM），表中给出各模型相对生产基线 Logloss 的变化。

**表 2**　排序一致性与线上表现对比。

| 粗排打分规则 | 精排打分规则 | RCS | CTR 相对变化 | RPM 相对变化 |
| --- | --- | ---: | ---: | ---: |
| init-bid × Logloss-small 输出 | opt-bid × Rank 输出 | 60.4% | −2.0% | −0.7% |
| init-bid × Logloss-med 输出 | opt-bid × Rank 输出 | 63.1% | −0.2% | −0.1% |
| init-bid × Logloss 输出 | opt-bid × Rank 输出 | 64.1% | +0.0% | +0.0% |
| init-bid × LTR 输出 | opt-bid × Rank 输出 | 77.2% | +6.2% | +5.1% |
| init-bid × Distill-Pre 输出 | opt-bid × Rank 输出 | 79.7% | +6.7% | +5.5% |

首先，线上表现与排序一致性的变化方向相符。Logloss-small 和 Logloss-med 使用的特征较少，相比 Logloss，二者的 RCS 更低，线上表现也更差。LTR 和 Distill-Pre 与精排更一致，分别将 RCS 从 64.1% 提高到 77.2% 和 79.7%，线上 RPM 分别提高 5.1% 和 5.5%。这验证了第一点，即排序一致性影响线上表现。结果也说明 Distill-Pre 和 LTR 有效提高了排序一致性，支持第三点。

### 5.3 使用 RCS 定位不一致的模型

RCS 可以用来定位引起不一致的模型。基线粗排使用 init-bid 与 Logloss。如果粗排也使用 opt-bid 与 Rank，就达到了这一设置下的性能上界，此时 RCS 为 100%，两个阶段完全一致。

我们进行了两组替换实验。第一组将粗排的 Logloss 替换为 Rank。第二组将粗排的 init-bid 替换为 opt-bid。每次替换后重新计算 RCS，结果见表 3。

**表 3**　通过替换粗排模块定位排序不一致的来源。

| 粗排打分规则 | 精排打分规则 | RCS |
| --- | --- | ---: |
| init-bid × Logloss 输出 | opt-bid × Rank 输出 | 64.1% |
| init-bid × Rank 输出 | opt-bid × Rank 输出 | 95.6% |
| opt-bid × Logloss 输出 | opt-bid × Rank 输出 | 85.9% |
| opt-bid × Rank 输出 | opt-bid × Rank 输出 | 100.0% |

Logloss 和 init-bid 都会造成不一致。用 Rank 替换 Logloss 后，RCS 从 64.1% 提高到 95.6%。用 opt-bid 替换 init-bid 后，RCS 从 64.1% 提高到 85.9%。结果表明，在当前系统中，基线 CTR 模型 Logloss 是导致不一致的主要因素。优化 CTR 模型可以明显提高系统的一致性。

### 5.4 影响一致性的因素

我们考察迭代单目标模型时，哪些因素与排序一致性有关。

#### 5.4.1 排序质量

我们先研究单目标模型的排序质量与整体排序一致性的关系。本文用单目标 RCS 衡量各粗排 pCTR 模型的排序质量。式（4）通常按 eCPM（pCTR × bid）排序。在这里，粗排和精排各自只按其在粗排候选集上的单目标输出排序。单目标 RCS 衡量粗排 pCTR 模型与精排 pCTR 模型之间的排序质量对齐程度。

**表 4**　各模型的单目标 RCS 与融合目标 RCS。

| 粗排模型 | 单目标 RCS | RCS |
| --- | ---: | ---: |
| Logloss-small | 75.4% | 60.4% |
| Logloss-med | 78.7% | 63.1% |
| Logloss | 87.3% | 64.1% |
| LTR | 85.4% | 77.2% |
| Distill-Pre | 95.3% | 79.7% |

结果见表 4。pCTR 模型的排序质量与整体排序一致性密切相关。Logloss-small、Logloss-med、Logloss 和 Distill-Pre 的整体 RCS 随单目标 RCS 升高而升高。LTR 是例外。与 Logloss 相比，其单目标 RCS 从 87.3% 降到 85.4%，整体 RCS 却从 64.1% 提高到 77.2%。LTR 拟合的是 $|\mathrm{Rank}|\times\frac{\text{opt-bid}}{\text{init-bid}}$，因而它的排序与 pCTR 模型的顺序并不相同。

#### 5.4.2 代理校准

代理校准也与排序一致性有关，因为融合多个目标时，预测分数的尺度会影响融合结果。本文用期望校准误差（Expected Calibration Error，ECE）衡量代理校准。对于第 $i$ 条样本，$p_i$ 和 $\hat p_i$ 分别表示精排模型和粗排模型给出的 pCTR。计算 ECE 时，先把区间 $[0,1)$ 等分为 $K$ 个分桶（$K=50$）。$\mathbb{1}(\hat p_i\in B_k)$ 是指示函数，当粗排 pCTR 落在第 $k$ 桶 $B_k$ 时取 1，否则取 0。计算见式（7）。

$$
\mathrm{ECE}=\frac{1}{D}\sum_{k=1}^{K}
 \left|\sum_{i=1}^{D}(p_i-\hat p_i)\,\mathbb{1}(\hat p_i\in B_k)\right|. \tag{7}
$$

其中 $D$ 是样本数。ECE 越低，代理校准效果越好。表 5 列出 Logloss 和 Distill-Pre 的 ECE，结果表明 Distill-Pre 的代理校准明显优于 Logloss。

**表 5**　Logloss 和 Distill-Pre 的 ECE。

| 指标 | Logloss | Distill-Pre |
| --- | ---: | ---: |
| ECE | 0.3070 | 0.0318 |

为了解 Logloss 代理校准较差的原因，我们在曝光集和粗排候选集上分别绘制 Rank、Distill-Pre 和 Logloss 三个模型的 pCTR 分布。具体做法是将区间 $[0,1)$ 等分为 $K$ 个桶，按预测概率把各个样本放入对应的桶，再计算每个桶中的样本占比，如图 5 所示。Rank 与 Logloss 在粗排候选集上的分布曲线差别较大，在曝光集上相似得多。这表明 Logloss 代理校准较差的主要原因是未曝光样本没有进入训练集。Distill-Pre 使用来自粗排候选集的样本训练，并以 Rank 的 pCTR 作为代理标签，因此在粗排候选集上的代理校准更好。

![图 5。左图是曝光集，右图是粗排候选集。两个子图都比较 Rank、Distill-Pre 和 Logloss 的预测分数分布。](./On%20Ranking%20Consistency%20of%20Pre-ranking%20Stage_files/figure-5.png)

**图 5**　模型在曝光集 (a) 和粗排候选集 (b) 上的预测分数分布。横轴是分桶编号（Bucket），纵轴是样本占比。蓝线为 Rank，黄线为 Distill-Pre，橙线为 Logloss。

> **译注**　原文图 5(b) 及本段开头都标为粗排候选集（pre-ranking set），随后描述同一张图时写成入围集（competitive set）。此处按图注译为粗排候选集。第 5.1 节则明确，这次实验实际取入围集作为 Distill-Pre 的训练数据。

## 6 结论与未来工作

本文研究了粗排和精排之间的排序一致性，提出排序一致性分数（RCS）作为评估指标。我们发现，排序一致性对工业系统的表现有显著影响，单目标模型的排序质量和代理校准也都会影响排序一致性。本文从样本选择和学习算法两方面提出改进方法，实验验证了方法的有效性。写作时，所提方法已在展示广告系统上接受 A/B 实验检验，CTR 提高了 6.7%，RPM 提高了 5.5%。

结果也给出了后续研究方向。第一，各阶段都应考虑排序一致性，例如召回阶段。可以在召回与粗排之间定义 RCS。理想情况下，只要任意两个相邻阶段都保持一致，整个排序系统就能保持一致。第二，各阶段的一致性可以提高系统效用，也可能让排序系统偏向频繁曝光的候选项。为缓解这种偏差，还需研究探索策略，以保障长期收益。

## 参考文献

1. Weijie Bian, Kailun Wu, Lejian Ren, Qi Pi, Yujing Zhang, Can Xiao, Xiang-Rong Sheng, Yong-Nan Zhu, Zhangming Chan, Na Mou, Xinchen Luo, Shiming Xiang, Guorui Zhou, Xiaoqiang Zhu, and Hongbo Deng. 2022. CAN: Feature Co-Action Network for Click-Through Rate Prediction. *Proceedings of the Fifteenth ACM International Conference on Web Search and Data Mining*. ACM, 57–65.
2. Cjc Burges. 2010. From RankNet to LambdaRank to LambdaMART: An Overview. *learning* (2010).
3. Paul Covington, Jay Adams, and Emre Sargin. 2016. Deep Neural Networks for YouTube Recommendations. *Proceedings of the 10th ACM Conference on Recommender Systems*. 191–198.
4. Siyu Gu, Xiang-Rong Sheng, Ying Fan, Guorui Zhou, and Xiaoqiang Zhu. 2021. Real Negatives Matter: Continuous Training with Real Negatives for Delayed Feedback Modeling. *Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*. 2890–2898.
5. Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. 2017. On Calibration of Modern Neural Networks. *Proceedings of the 34th International Conference on Machine Learning*, Vol. 70. 1321–1330.
6. Geoffrey Hinton, Oriol Vinyals, and Jeff Dean. 2015. Distilling the Knowledge in a Neural Network. *Computer Science* 14, 7 (2015), 38–39.
7. Jui-Ting Huang, Ashish Sharma, Shuying Sun, Li Xia, David Zhang, Philip Pronin, Janani Padmanabhan, Giuseppe Ottaviano, and Linjun Yang. 2020. Embedding-based Retrieval in Facebook Search. *Proceedings of the 26th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*. 2553–2561.
8. Jiaqi Ma, Zhe Zhao, Xinyang Yi, Jilin Chen, Lichan Hong, and Ed H. Chi. 2018. Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts. *Knowledge Discovery and Data Mining*.
9. Xu Ma, Pengjie Wang, Hui Zhao, Shaoguo Liu, Chuhan Zhao, Wei Lin, Kuang-Chih Lee, Jian Xu, and Bo Zheng. 2021. Towards a Better Tradeoff between Effectiveness and Efficiency in Pre-Ranking: A Learnable Feature Selection based Approach. *International ACM SIGIR Conference on Research and Development in Information Retrieval*.
10. Xiao Ma, Liqin Zhao, Guan Huang, Zhi Wang, Zelin Hu, Xiaoqiang Zhu, and Kun Gai. 2018. Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate. *Proceedings of the 41st International ACM SIGIR Conference on Research & Development in Information Retrieval*. 1137–1140.
11. Ciara Pike-Burke, Shipra Agrawal, Csaba Szepesvári, and Steffen Grünewälder. 2018. Bandits with Delayed, Aggregated Anonymous Feedback. *Proceedings of the 35th International Conference on Machine Learning*, Vol. 80. 4102–4110.
12. Xiang-Rong Sheng, Liqin Zhao, Guorui Zhou, Xinyao Ding, Binding Dai, Qiang Luo, Siran Yang, Jingshan Lv, Chi Zhang, Hongbo Deng, and Xiaoqiang Zhu. 2021. One Model to Serve All: Star Topology Adaptive Recommender for Multi-Domain CTR Prediction. *Proceedings of the 30th ACM International Conference on Information and Knowledge Management*. 4104–4113.
13. Jiaxi Tang and Ke Wang. 2018. Ranking Distillation: Learning Compact Ranking Models With High Performance for Recommender System. *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*. 2289–2298.
14. Zhe Wang, Liqin Zhao, Biye Jiang, Guorui Zhou, Xiaoqiang Zhu, and Kun Gai. 2020. COLD: Towards the Next Generation of Pre-Ranking System. *CoRR* abs/2007.16122 (2020).
15. Christopher A. Wilkens, Ruggiero Cavallo, and Rad Niazadeh. 2017. GSP: the cinderella of mechanism design. *Proceedings of the 26th International Conference on World Wide Web*. 25–32.
16. Chen Xu, Quan Li, Junfeng Ge, Jinyang Gao, Xiaoyong Yang, Changhua Pei, Fei Sun, Jian Wu, Hanxiao Sun, and Wenwu Ou. 2020. Privileged Features Distillation at Taobao Recommendations. *Proceedings of the 26th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*. ACM, 2590–2598.
17. Bianca Zadrozny and Charles Elkan. 2002. Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. 694–699.
18. Guorui Zhou, Weijie Bian, Kailun Wu, Lejian Ren, Qi Pi, Yujing Zhang, Can Xiao, Xiang-Rong Sheng, Na Mou, Xinchen Luo, Chi Zhang, Xianjie Qiao, Shiming Xiang, Kun Gai, Xiaoqiang Zhu, and Jian Xu. 2020. CAN: Revisiting Feature Co-Action for Click-Through Rate Prediction. *CoRR* abs/2011.05625 (2020).
19. Guorui Zhou, Na Mou, Ying Fan, Qi Pi, Weijie Bian, Chang Zhou, Xiaoqiang Zhu, and Kun Gai. 2019. Deep Interest Evolution Network for Click-Through Rate Prediction. *Proceedings of the 33rd AAAI Conference on Artificial Intelligence*. Honolulu, Hawaii, USA, 5941–5948.
20. Guorui Zhou, Xiaoqiang Zhu, Chenru Song, Ying Fan, Han Zhu, Xiao Ma, Yanghui Yan, Junqi Jin, Han Li, and Kun Gai. 2018. Deep interest network for click-through rate prediction. *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*. ACM, 1059–1068.
21. Han Zhu, Junqi Jin, Chang Tan, Fei Pan, Yifan Zeng, Han Li, and Kun Gai. 2017. Optimized Cost per Click in Taobao Display Advertising. *Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. 2191–2200.
22. Han Zhu, Xiang Li, Pengye Zhang, Guozheng Li, Jie He, Han Li, and Kun Gai. 2018. Learning Tree-based Deep Model for Recommender Systems. *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*. London, UK, 1079–1088.

## 原文出处与版权

Siyu Gu、Xiangrong Sheng，2022，*On Ranking Consistency of Pre-ranking Stage*，共 9 页。[arXiv:2205.01289v5](https://arxiv.org/abs/2205.01289v5)

> 原 PDF 首页所列 ACM 引用格式中，会议名称、日期、地点和 DOI 含模板占位信息。此处用预印本编号标识版本。

原 PDF 所载版权声明允许免费制作本作品全部或部分的数字或纸质副本，供个人或课堂使用，条件是副本不得出于盈利或商业利益而制作或分发，且首页须带有版权声明及完整引文。作品中由 ACM 以外主体拥有版权的部分须遵守相应的版权规定。注明出处即可摘录摘要。其他形式的复制、再出版、发布到服务器或向邮件列表再分发，须事先获得特定许可及／或付费。许可联系邮箱为 <permissions@acm.org>。© 2022 Association for Computing Machinery。
