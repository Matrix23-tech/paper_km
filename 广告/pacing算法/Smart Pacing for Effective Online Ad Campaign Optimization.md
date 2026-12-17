# 用于优化在线广告活动的智能预算节奏控制

*Smart Pacing for Effective Online Ad Campaign Optimization*

Jian Xu、Kuang-chih Lee、Wentong Li、Hang Qi、Quan Lu，Yahoo。KDD 2015，悉尼。[原论文 PDF](Smart%20Pacing%20for%20Effective%20Online%20Ad%20Campaign%20Optimization.pdf) · [arXiv 预印本](https://arxiv.org/abs/1506.05851)

## 摘要

定向广告主希望在满足预算周期内投放约束的同时最大化活动效果。许多广告主希望平滑花费，从而覆盖更广的受众并保持持续影响。大量展示通过公开拍卖成交，需求和供给的价格弹性、出价分布都会动态变化，因此平滑预算消耗与提升活动效果很难兼顾。本文提出智能节奏控制，从离线和在线数据共同学习每个活动的投放节奏，以达到平滑投放和效果目标。文中介绍了在真实需求方平台（DSP）中的实现。真实线上活动和离线模拟的结果显示，方法能有效改善活动表现并达到投放目标。

**学科分类。** 信息系统的模型与原理，软件工程的性能度量。**关键词。** 广告活动优化、需求方平台、预算节奏控制。

## 1 引言

在线广告是规模达数十亿美元的产业，近年来保持两位数增长。市场先后出现搜索广告、上下文广告、保量展示广告及基于拍卖的广告交易所。本文关注流动性最高的一类市场，即每次展示分别通过公开拍卖定价的交易所。DSP 代表许多广告主管理活动，在直购广告网络或实时竞价交易所获取展示。DSP 上的广告主通常有三类目标：

- **达到投放量和效果目标。** 品牌活动希望花完预算，覆盖广泛受众，同时尽量提升效果。效果活动优先达到目标，例如有效单次点击成本（eCPC）不超过 2 美元，并尽可能多花预算。其他活动通常介于两者之间。eCPC 是活动花费除以点击数，有效单次转化成本（eCPA）定义类似。
- **执行预算消耗计划。** 广告主往往希望广告贯穿整个购买周期，既拓宽覆盖又维持影响，还能配合电视、杂志等媒体的宣传。预算计划可以按需定制。图 1 给出等速投放和按流量投放的例子。
- **减少素材服务成本。** 除 DSP 收费外，第三方素材服务器往往还收取服务费。视频和富媒体广告越来越多，服务费可能与优质媒体资源费用相当。广告主希望以有效、经济的方式把广告投给合适的人。

同时实现这些目标越来越难。单个活动的预算、计划、目标受众、效果目标、计费方式及素材服务成本各不相同；市场层面的多个 DSP 又在一个或多个交易所同时竞争，供需、价格弹性和出价分布都在变化。

移动应用、用户生成内容等行业快速增长，广告供给也显著增加。DSP 每天可收到来自数十家供应方平台（SSP）的数百亿广告请求，有更大灵活性挑选花费对象。问题是能否智能决定预算花在哪些广告资源上，让活动同时达到各项目标。本文基于一个真实 DSP，研究模型与算法。贡献包括：

1. 根据真实活动的设置描述这个多目标问题，并提出用智能节奏控制求解。
2. 开发结合离线、在线数据的控制方法，同时优化花费节奏和效果。
3. 在真实 DSP 实现该方法，以线上与离线实验验证效果和投放目标。

余下章节依次讨论相关工作、问题、模型与算法、实验、系统实现及结论。

![等速与按流量分配预算](Smart%20Pacing%20for%20Effective%20Online%20Ad%20Campaign%20Optimization_files/figure-1.png)

图 1. 两种预算消耗计划。（a）等速投放。（b）按流量投放。

## 2 相关工作

大部分活动优化研究估计点击率（CTR）、行为率（AR）或出价分布，用于确定展示级出价，综述见 [7]。平滑投放约束通常未进入这些方法的目标。

另一方向研究广告分配。Chen 等人 [8] 和 Bhalgat 等人 [4] 在全市场层面为多个活动做在线分配，目标偏向平台收入。本文从各活动的投放与效果出发。Bhalgat 等人 [5] 根据广告资源质量分配。两项工作都假设供给明显大于广告需求，因此关注优质资源的选择，不过其问题表述没有平滑投放约束。Zhang 等人 [13] 联合预算分配和出价优化。不同活动之间的预算分配可以作为本文方法的上游，分配后再由节奏控制优化展示级投放。

Mehta 等人 [12]、Abrams 等人 [1]、Borgs 等人 [6] 用出价修正做节奏控制，Agarwal 等人 [3] 与 Lee 等人 [10] 用概率限流。本文使用概率限流，理由如下：

1. 概率过滤直接改变参加拍卖的次数。出价修正通过胜率间接改变支出，出价与胜率关系往往不平滑，且真实日志显示出价分布随时间可能剧变。
2. SSP 多设有底价，需要调到比底价更低才能控速时，出价修正可能失效 [3]。
3. 如图 2，随机限流将节奏控制与出价计算解耦，因此可以独立开发，再和已有出价优化模块组合。下文假定拍卖出价已由上游模块给出。

![概率限流与修改出价的因素关系图](Smart%20Pacing%20for%20Effective%20Online%20Ad%20Campaign%20Optimization_files/figure-2.png)

图 2. 概率限流和出价修正的因素依赖图。灰色框参与节奏控制。本文在概率限流中引入响应率到放行率的依赖。

## 3 问题表述

我们关注品牌活动与效果活动。品牌活动往往以花完预算和广泛覆盖为先，效果活动有具体指标，如 eCPC 不超过 2 美元。其他类型介于其间。两类活动都可能有特定消耗计划。

### 3.1 预备知识

令 $\mathrm{Ad}$ 为活动，$B$ 为总预算，$G$ 为存在时的效果目标。把活动划分为 $K$ 个时段，计划为 $\mathbf B=(B(1),\ldots,B(K))$，要求 $B(t)\ge 0$、$\sum_t B(t)=B$。对 DSP 收到的第 $i$ 个请求 $\mathrm{Req}_i$：

- $s_i\sim\operatorname{Bern}(r_i)$ 表示活动是否参加拍卖，$r_i\in[0,1]$ 是该请求的放行概率。
- $w_i$ 表示参加后是否赢得请求，取决于上游出价 $\mathrm{bid}_i$。
- $c_i$ 是成功展示时对广告主产生的费用，包括媒体资源成本及素材服务成本。
- $q_i\sim\operatorname{Bern}(p_i)$ 表示用户是否发生所需行为，$p_i=P(\mathrm{respond}\mid\mathrm{Req}_i,\mathrm{Ad})$。
- 总花费为 $C=\sum_i s_iw_i c_i$，效果（例如 eCPC）为 $P=C/\sum_i s_iw_i q_i$。实际时段花费为 $\mathbf C=(C(1),\ldots,C(K))$，$C(t)\ge0$ 且 $\sum_t C(t)=C$。

用惩罚函数 $\Omega$ 衡量实际模式偏离计划的程度。越小越好。一个例子是均方根偏差：

$$
\Omega(\mathbf C,\mathbf B)=\sqrt{\frac1K\sum_{t=1}^K(C(t)-B(t))^2}.
\tag{1}
$$

### 3.2 广告活动智能节奏优化问题

广告主希望兼顾总花费、花费计划、投放效果。多目标问题可能有多个帕累托最优解，实际活动往往会排优先级。品牌活动通常先花完预算，其次跟随计划，对最低效果没有硬要求。投放时能控制的是 $r_i$。对没有特定效果目标的活动，问题写为

$$
\min_{r_i} P\quad\text{s.t.}\quad C=B,\quad \Omega(\mathbf C,\mathbf B)\le \epsilon.
\tag{2}
$$

其中 $\epsilon$ 是允许的计划偏差。效果活动一般先达到效果目标，贴合计划的优先级最低。问题写为

$$
\min_{r_i}\Omega(\mathbf C,\mathbf B)\quad\text{s.t.}\quad P\le G,\quad B-C\le\varepsilon.
\tag{3}
$$

其中 $\varepsilon$ 是允许未花完的预算。由于市场随时变化，这两个单目标问题也很难解。已有工业方案往往只顾其中一部分。例如一直接受触发重定向的请求可能保证效果，但不能保障花费；按全局概率过滤请求能做平滑节奏，但对请求质量不加区分。本文从常用计费方式出发观察到：

- **CPM 活动。** 广告主为每次展示支付固定价格。对于品牌活动，在满足花费和计划条件时，提高对高响应请求的放行概率可以改善效果；有 eCPC、eCPA 目标的活动则可以靠增加高响应请求来实现目标。
- **CPC、CPA 活动。** 广告主按实际点击或行为付费。DSP 代投时隐含效果目标，否则可能亏损，因此对应式（3）。提高优质请求通过率可以降低广告主的素材服务成本，DSP 也能将部分机会留给其他活动。
- **动态 CPM 活动。** DSP 为每次展示收取变化的金额。此类活动通常有效果目标，对应式（3）。偏好高响应请求可节约服务成本和广告机会。

### 3.3 方案概述

本文提出启发式，尝试取得满足式（2）或（3）约束的可行解，再通过反馈优化。先利用离线投放日志预测响应概率 $p_i$；再把响应概率相近的请求分层，同层共享放行率，高响应层的放行率更高；最后从在线反馈动态调节各层放行率。下文采用有或没有 eCPC 目标的 CPM 计费，方法也可用于其他计费、目标和分组方式，例如按预期单位成本响应 $p_i/c_i$ 分组。

## 4 响应预测

方法依赖准确的 $p_i$ 估计。本文在 [2, 11] 的做法上改进。先利用数据中不同粒度的层级收集响应反馈，例如从广告主类目到广告主、活动，再到单条广告。将各层历史响应率用作特征，用逻辑回归或梯度提升树等模型预测原始分数 $\hat p_i$。再使用年龄、性别等属性训练浅层树。叶节点定义互不相交的一组请求，继续细分也很难得到平均响应率显著不同的组。最后在请求所属的叶节点中用分段线性回归校准 $\hat p_i$，得到最终的 $p_i$。作者观察到这种方式能够获得较准确的响应预测。

## 5 基于控制的方法

线上难以精确求解式（2）与（3）。为了缩小搜索空间，将响应率相近的请求归到同一层，优化变量从每次请求的 $r_i$ 降为各层放行概率 $r_l$。高响应层得到更高放行率。控制器在整个活动周期内根据反馈实时调整。

### 5.1 分层表示

每个活动维护分层数据结构。每层保存预测平均响应率（如 CTR、AR）、优先级、放行率、最近时段的实际花费。较高的响应率对应较高优先级，放行率不低于低优先级层。DSP 收到合格请求后，找到该请求所在层，以层内放行率随机决定是否竞价，出价仍取自上游模块。

### 5.2 在线调节放行率

设有 $L$ 层，响应率为 $\mathbf p=(p_1,\ldots,p_L)$。若响应为点击，第 $l$ 层预估 eCPC 为 $e_l=\mathrm{CPM}/(1000p_l)$。已知上一时段各层放行率 $\mathbf r^{(t-1)}$ 与花费 $\mathbf c^{(t-1)}$，根据活动目标推导下一时段的 $\mathbf r^{(t)}$。

#### 5.2.1 无效果目标的活动

活动应花完预算并遵循计划。每个时段结束时，根据剩余预算规划剩余时段支出。若过去了 $m$ 个时段，剩余预算为 $B_m$，令未来花费为 $\hat C(t)$：

$$
\arg\min_{\hat C(m+1),\ldots,\hat C(K)}\Omega
\quad\text{s.t.}\quad \sum_{t=m+1}^K\hat C(t)=B_m.
\tag{4}
$$

当采用式（1）的定义时，原文给出以下解：

$$
\hat C(t)=B(t)+\frac{B_m-\sum_{u=m+1}^KB(u)}{K-m},\qquad t=m+1,\ldots,K.
\tag{5}
$$

作者因篇幅省略推导。用下一时段目标与刚结束时段的实际消耗之差 $R=\hat C(t)-C(t-1)$ 决定如何调节。

**算法 1. 无效果目标时调节放行率。** 输入上一期各层花费、放行率及差额 $R$，输出各层新概率。设 $L$ 最高、1 最低，$l'$ 为最低的仍有非零放行率的层。

1. 若 $R=0$，保持各层概率。
2. 若 $R>0$，从 $L$ 向 $l'$ 依优先级提高概率。每层先临时计算 $r_l^{(t-1)}(c_l^{(t-1)}+R)/c_l^{(t-1)}$，用 1 截断。把 $c_l^{(t-1)}(r_l^{(t)}-r_l^{(t-1)})/r_l^{(t-1)}$ 从 $R$ 中减去，再处理下一层。若 $l'\ne1$ 且调后的 $r_{l'}^{(t)}$ 超过试探概率，则给 $l'-1$ 设试探概率。
3. 若 $R<0$，从 $l'$ 向 $L$ 逐层降低概率。用上一步同样的比例计算目标概率，以 0 为下限，并按同样方法更新 $R$。抵消差额后结束。若最后处理层 $l\ne1$ 且更新后仍高于试探概率，给 $l-1$ 设试探概率。

这是一种在线贪心策略。它在给定总预算和节奏约束的情况下，在每个时段尽量优先投资效果较好的资源。

![从高优先级开始提高放行率](Smart%20Pacing%20for%20Effective%20Online%20Ad%20Campaign%20Optimization_files/figure-3.png)

图 3. 加快预算消耗的例子。

![从低优先级开始降低放行率](Smart%20Pacing%20for%20Effective%20Online%20Ad%20Campaign%20Optimization_files/figure-4.png)

图 4. 放缓预算消耗的例子。

#### 5.2.2 有效果目标的活动

例如要求 eCPC 不超过 2 美元时，需要额外考虑效果约束。很难提前知道未来时段的流量，而且质量分布会变化。在预算约束下，把当前时段所有表面上达标的请求都买下，未必是式（3）的最优解。算法 2 先运行算法 1，若预计表现不达标，则从低优先级开始逐层降速。对于从 $i$ 层到最高层，按放行率变化比例推算各层花费，再除以预计点击数以评估联合 eCPC。

$$
\operatorname{ExpPerf}(\mathbf c^{(t-1)},\mathbf r^{(t-1)},\mathbf r^{(t)},\mathbf e,i)
=
\frac{\sum_{j=i}^{L}c_j^{(t-1)}\,r_j^{(t)}/r_j^{(t-1)}}
     {\sum_{j=i}^{L}c_j^{(t-1)}\,r_j^{(t)}/(r_j^{(t-1)}e_j)}.
\tag{6}
$$

**算法 2. 有效果目标时调节放行率。**

1. 先执行算法 1。若全部层的预计联合 eCPC 已不高于 $\mathrm{goal}$，返回。
2. 从最低优先级 $l=1$ 向高优先级扫描。若只保留 $l+1$ 至 $L$ 仍不达标，令 $r_l=0$，继续检查下一层。
3. 若高优先级组可以满足目标，则求使整体预计 eCPC 达标的当前层概率。原算法第 7 行给出
   $$ 
   r_l^{(t)}=r_l^{(t-1)}
   \frac{\sum_{i=l+1}^L c_i^{(t-1)}(\mathrm{goal}/e_i-1)}
   {c_l^{(t-1)}(1-\mathrm{goal}/e_l)}.
   $$
   若 $l\ne1$，为下一低层 $l-1$ 设置试探概率，结束并返回新数组。

> 译注：第 7 行原式使用高优先级层的上一期花费。直接从式（6）按新概率推导时，应使用同比例调整后的高层预计花费。两者在这些高层放行率没有变化时一致。

### 5.3 层数、初始概率与试探概率

对没有数据的新活动，在平台中找最相近活动，估计能花完预算的全局放行概率 $r_G$。层数设为 $L=\lceil1/r_G\rceil$。层数过多会使单层数据太少，系统带宽与内存也会承压。

第一时段按 $r_G$ 投放，用于收集初始化数据。按预测响应率排序后，将等量展示分到各层以确定边界。下一时段根据计划预算重新分配放行率，让高响应层取 1、低响应层取 0。

为给下次提速准备数据，最近的下一低优先级层处于试探状态。为试探预留下一时段花费的比例 $\lambda$，例如 1%。若试探层为 $l$，历史有放行率 $r_l^{(*)}$ 和支出 $c_l^{(*)}$，则

$$
r_{\mathrm{trial}}=r_l^{(*)}\frac{\lambda\hat C(t)}{c_l^{(*)}}.
$$

总体来说，按响应率分层控制，各层下一时段的放行率同时依赖当期支出与剩余预算。我们也试验过对响应率设统一阈值。由于请求在响应分数轴上的分布不平滑，单一阈值很难做平滑控制，效果不理想。

## 6 实验评估

实验包括真实线上活动和离线模拟。无特别说明时，对照为单层全局放行率。周期为 24 小时，时段 15 分钟，预算等速分配，初始 $r_G=0.01$，试探预算比例 $\lambda=1\%$。评估效果、总支出及消耗模式。为便于解释式（1），报告 $\mathrm{AvgErr}=(B/K)^{-1}\Omega$，即实际支出相对于每时段平均计划支出的偏差。

### 6.1 真实活动结果

从线上 DSP 选 3 个 CPM 活动做 A/B，另选 4 个做前后两周对比，共有 2 个设置明确 eCPC 目标。A/B 中智能节奏有 8 层。活动 1 和 3 没有效果目标，活动 2 的 eCPC 目标为 2.5 美元。

活动 1、2、3 的 eCPC 相对对照分别下降 72%、67%、79%。对照未达到活动 2 的目标。智能节奏的总花费和模式与对照接近。两者的 AvgErr（对照与智能节奏）依次是 6.4% 与 6.8%、9.1% 与 9.2%、10.2% 与 9.8%。活动 3 在第 25 时段遇到竞品下线，它的胜率陡增，智能节奏随后很快恢复平滑消耗。

![三个真实广告活动的支出与点击成本](Smart%20Pacing%20for%20Effective%20Online%20Ad%20Campaign%20Optimization_files/figure-5.png)

图 5. 三个真实活动的线上 A/B，8 层。（a）活动 1，预算 3,000 美元、CPM 0.5 美元、等速。（b）活动 2，预算 3,800 美元、CPM 2.9 美元、等速、搜索重定向、目标 eCPC 2.5 美元。（c）活动 3，预算 1,000 美元、CPM 1.5 美元、等速、人口属性定向。

前后测试对 4 个活动运行两周，第一周对照，第二周三层智能节奏。只有活动 4 的 eCPC 有 7 美元目标。所有活动的 eCPC 下调，最大接近 50%。活动 7 的平均放行率（AvgPR）已约为 0.6，改善空间较小。对照未实现活动 4 的目标。真实应用中未达到效果目标可能使广告主流失，所以应优先避免。两种方法均可平滑花完预算，AvgErr 不超过 13.9%。

**表 1. 四个真实活动的前后一周测试，智能节奏为 3 层。** 每组数据依次为花费、$\Omega$、AvgErr、eCPC、AvgPR。单位为美元，K 代表千。

| 活动 | 预算 / CPM / eCPC 目标 | 对照 | 智能节奏 | eCPC 变化 |
| --- | --- | --- | --- | ---: |
| 4 | 35K / 3.10 / 7.00 | 35.2K / 20.43 / 5.6% / 10.20 / 0.0024 | 35.3K / 20.72 / 5.7% / 5.93 / 0.0026 | −41.9% |
| 5 | 20K / 3.00 / 无 | 20.4K / 12.21 / 5.9% / 14.78 / 0.019 | 20.2K / 12.32 / 5.9% / 7.51 / 0.017 | −49.19% |
| 6 | 2K / 3.35 / 无 | 1.97K / 2.89 / 13.9% / 10.56 / 0.017 | 2.01K / 2.79 / 13.4% / 8.61 / 0.015 | −18.47% |
| 7 | 7.5K / 3.00 / 无 | 7.37K / 9.08 / 11.6% / 9.90 / 0.59 | 7.58K / 9.19 / 11.8% / 9.02 / 0.65 | −8.89% |

### 6.2 离线模拟

从需求侧候选活动中随机选一个生成模拟数据，根据历史投放日志收集全天合格请求量、预估 CTR 下的请求分布及胜率分布。进一步假定请求总量为 1,000 万、计费 CPM 为 5 美元。对有无 eCPC 目标分别研究。

![离线回放的流量和胜率分布](Smart%20Pacing%20for%20Effective%20Online%20Ad%20Campaign%20Optimization_files/figure-6.png)

图 6. 离线模拟数据来自真实 DSP 日志。（a）各时段广告请求量。（b）各预估 CTR 下的请求分布和胜率。

首先和 Agarwal 等人 [3] 的方法比较。对方每分钟将全局放行率调高或调低 10%，使累计花费逼近根据累计预测流量给出的分配曲线。本文将模拟流量按分钟切分，使用前 7 天平均流量作预计值。图 7(a) 给出非等速计划。因对方不处理效果目标，本组未设 eCPC 目标。本文用 8 层。两种方法累计花费均贴合计划，但对照的曲线在目标附近波动。按分钟的 AvgErr 分别为 96% 和 18%。本文控制器根据本窗口实际花费和下一期计划调整参数，而对照为传统反馈控制器。对复杂且时变的 RTB 环境，自适应控制通常更有效 [9]。另外，由于本文使用请求质量，模拟中的 eCPC 相对低 70%。

![任意计划下的累计花费和点击成本对照](Smart%20Pacing%20for%20Effective%20Online%20Ad%20Campaign%20Optimization_files/figure-7.png)

图 7. 任意消耗计划下的比较。（a）累计预算和请求总量。（b）累计实际花费和 eCPC，后者每 15 分钟计算一次，保证足够点击。

未设置 eCPC 目标时，先固定预算 2,000 美元改变层数。除非层数过多（256），各方案均能基本花完预算且保持平滑，见图 8(a)。层过多时，逐层控制响应流量变化较慢。层数增加有助于区分并筛选高响应请求，尤其流量较大时，图 8(c) 表明 eCPC 得到改善。再固定 8 层改变预算。预算越大，相对可用供给越少，花费更易受流量起伏影响。预算较小时更易只买入表现最好的请求并完成花费，因而效果较好。

![无效果目标时层数和预算对结果的影响](Smart%20Pacing%20for%20Effective%20Online%20Ad%20Campaign%20Optimization_files/figure-8.png)

图 8. 无效果目标的模拟。（a）同预算下不同层数的花费。（b）同层数下不同预算的花费。（c）同预算下不同层数的 eCPC。（d）同层数下不同预算的 eCPC。

有明确 eCPC 约束时，首要任务是低于目标。图 9 将目标设为 0.8 美元。若各层放行率全被降为 0，说明估计下无达标解，则重置为只让最高优先级层继续试探。固定 2,000 美元时，1 层或 2 层反复重置、支出极少。图 9(c) 中，只有 4、8、256 层的平均 eCPC 低于 0.8。固定 8 层改变预算，支出曲线也和图 8(b) 不同。流量较低时，为了达到效果目标可能牺牲预算消耗，预算增大时更明显。这种结果符合效果优先的设计目标。

![有点击成本上限时的模拟](Smart%20Pacing%20for%20Effective%20Online%20Ad%20Campaign%20Optimization_files/figure-9.png)

图 9. eCPC 不超过 0.8 美元时的模拟，分图口径与图 8 对应。

## 7 系统实现

大规模投放还需处理一致性、可用性和容错。本文主要关注分层投放统计的快速反馈和防止超投。反馈统计是算法实时调节的输入，超过预算会损害广告主或 DSP，因此需要快速停投机制。

系统实现实时反馈流水线与内存数据源。展示服务节点收到展示、点击，将投放消息推入队列。内存数据源消费消息并聚合。控制器读内存源，向竞价节点推送更新后的放行率或快速停投通知。

![在线反馈、聚合与控制器架构](Smart%20Pacing%20for%20Effective%20Online%20Ad%20Campaign%20Optimization_files/figure-10.png)

图 10. 系统实现。展示服务节点推送消息，内存数据源拉取并聚合，控制器通过 RPC 通知竞价节点。

### 7.1 实时反馈

传统系统把请求、出价、展示和点击日志写进离线数据仓库，在离线处理。其延迟无法满足实时控制，需要独立反馈通路。展示服务与内存数据源之间用异步消息队列，生产方与消费方解耦，无需持续跟踪消息是否已被消费，只要不丢失即可，适于每天数十亿展示的吞吐。控制器和竞价节点之间用同步 RPC，调用方获得成功或失败返回，确认放行率和停投消息确实应用到各节点。

为了处理消息量，系统使用组批与微聚合。在展示侧，把数百条消息组成一次传输，压低网络和高延迟链路成本，例如数据中心间链路。在队列侧，把多个小 I/O 操作合并为一次。对于符合无损聚合条件的消息，可以先汇总，例如将一定时段同一活动、相同预测响应率的展示数聚合。

### 7.2 内存数据源

内存数据源保存各活动的分层投放数据，难点是故障恢复和内存开销。为避免丢失，采用快照与提交日志。只要消息队列保序，它就能充当提交日志，根据消息序号和快照恢复状态。为了控制内存，只有最近可配置时段保留原始消息。历史数据保存为聚合形式，因为第 5 节的概率调整主要依赖最近时段的投放统计。

## 8 结论

本文给出一种平滑控制广告活动节奏、同时提升投放效果的方法，并在真实 DSP 中实现。相对已有预算节奏方法，实验显示其可以明显提高活动表现，且满足平滑消耗目标。

未来研究包括结合流量和效果预测尝试按效果控制节奏、结合其他控制方法提升智能程度和稳健性，以及研究多个活动之间的竞争与相互作用。

## 9 参考文献


[1] Z. Abrams, O. Mendelevitch, and J. Tomlin. Optimal delivery of sponsored search advertisements subject to budget constraints. In Proceedings of the 8th ACM conference on Electronic commerce, pages 272–278. ACM, 2007.

[2] D. Agarwal, R. Agrawal, and R. Khanna. Estimating rates of rare events with multiple hierarchies through scalable log-linear models. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining , 2010.

[3] D. Agarwal, S. Ghosh, K. Wei, and S. You. Budget pacing for targeted online advertisements at linkedin. In Proceedings of the 20th ACM SIGKDD international conference on Knowledge discovery and data mining, pages 1613–1619. ACM, 2014.

[4] A. Bhalgat, J. Feldman, and V. Mirrokni. Online allocation of display ads with smooth delivery. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining, 2012.

[5] A. Bhalgat, N. Korula, H. Leontyev, M. Lin, and V. Mirrokni. Partner tiering in display advertising. The Eighth ACM International Conference on Web Search and Data Mining , 2014.

[6] C. Borgs, J. Chayes, N. Immorlica, K. Jain, O. Etesami, and M. Mahdian. Dynamics of bid optimization in online advertisement auctions. In Proceedings of the 16th international conference on World Wide Web , pages 531–540. ACM, 2007.

[7] O. Chapelle, E. Manavoglu, and R. Rosales. Simple and scalable response prediction for display advertising. ACM Transactions on Intelligent Systems and Technology, 2014.

[8] Y. Chen, P. Berkhin, B. Anderson, and N. R. Devanur. Real-time bidding algorithms for performance-based display ad allocation. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining , 2011.

[9] I. Landau, R. Lozano, M. M’Saad, and A. Karimi. Adaptive Control: Algorithms, Analysis and Applications. Communications and Control Engineering. Springer, 2011.

[10] K.-C. Lee, A. Jalali, and A. Dasdan. Real time bid optimization with smooth budget delivery in online advertising. The Seventh International Workshop on Data Mining for Online Advertising , 2013.

[11] K.-C. Lee, B. Orten, A. Dasdan, and W. Li. Estimating conversion rate in display advertising from past performance data. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining , 2012.

[12] A. Mehta, A. Saberi, U. Vazirani, and V. Vazirani. Adwords and generalized online matching. Journal of the ACM (JACM) , 54(5):22, 2007.

[13] W. Zhang, Y. Zhang, B. Gao, Y. Yu, X. Yuan, and T.-Y. Liu. Joint optimization of bid and budget allocation in sponsored search. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining , 2012.
