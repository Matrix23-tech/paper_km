# 在线广告中实现平滑预算投放的实时出价优化

*Real Time Bid Optimization with Smooth Budget Delivery in Online Advertising*

Kuang-Chih Lee、Ali Jalali、Ali Dasdan，Turn Inc。[原论文 PDF](Real%20Time%20Bid%20Optimization%20with%20Smooth%20Budget%20Delivery%20in%20Online%20Advertising.pdf) · [arXiv:1305.3011v1](https://arxiv.org/abs/1305.3011)

> 本地 PDF 首页标注 2024 年 11 月 27 日，同页 arXiv 页边标注 v1 提交日期 2013 年 5 月 14 日。译文保留两处来源信息。

## 摘要

每天有数十亿次展示广告通过实时竞价（RTB）交易所的公开拍卖售出。DSP 必须在毫秒内决定是否对选中的请求出价。在预算约束下，广告主希望买入一组展示来覆盖尽可能多的目标受众。不同广告主关注的转化行为包括购买、填写表单或邮件订阅等。广告主通常还希望预算均匀消耗，从而在不同时段覆盖更广的受众，维持宣传影响。转化事件稀少、反馈经常延迟，因此同时达成预算和效果目标很难。本文提出一种线上方案，在平滑投放的同时优化转化效果。算法根据历史表现自适应地选择高质量展示和调整出价，在各时段分配预算。真实广告活动的实验验证了方法的效果。

## 1 引言

近年来，实时竞价交易所出售的广告展示量迅速增长。RTB 允许广告主在公开拍卖中通过算法为单次展示出价，实现更经济的采购，并向适当用户在适当情境中展示广告。机会需要实时估值。需求方平台（DSP）提供实时出价优化 [13,16]，在毫秒内为单个请求确定价格，吞吐量接近每秒一百万次请求。

实时出价优化要在预算周期的投放约束下改善效果，例如降低点击成本（CPC）或行为成本（CPA），或提高点击率（CTR）和行为率（AR）。一种平滑投放约束是在指定时点之前不买入超过某个比例的目标展示，防止提前耗尽预算或突然大量花钱。这样可以维系广告影响力、避免在流量高峰投放过多导致效果下降，并覆盖不同时间段的受众。

实时出价优化面临三个主要困难。第一，每个请求的出价和决策必须在数毫秒内完成，大型 DSP 每秒可能收到约一百万次请求，并同时服务全球数亿用户。第二，需要决策时很多信息还未到，例如点击日志去重会带来延迟，浏览后转化往往在最多七天内发生并归因到对应展示。第三，非搜索广告的点击和转化相对少见，历史效果估计的方差较大。

我们的反馈回路迭代估计下一时段的投放速率，以维持预算节奏。再利用这个速率，按历史效果分布选高质量展示并调整出价。第 2 节说明问题和相关研究，第 3 节介绍方法，第 4 节讨论工程问题，第 5 节报告实验，第 6 节总结。

![五种预算消耗模式](Real%20Time%20Bid%20Optimization%20with%20Smooth%20Budget%20Delivery%20in%20Online%20Advertising_files/figure-1.png)

图 1. 不同节奏方案在各时段的预算支出。（a）过早停止。（b）波动支出。（c）等速支出。（d）按流量分配。（e）按效果分配。对各曲线积分可得从日初开始的累计消费比例。

## 2 背景与相关工作

### 2.1 问题设置

设 $n$ 个广告请求按序到达。广告主用 $x_i\in\{0,1\}$ 表示是否为第 $i$ 个请求出价，日预算为 $B$。平滑投放限制某时点前可买入的目标展示比例，主要防止两种情况：一是预算提前用完、错过余下机会，例如图 1(a) 提前六小时停止；二是花费剧烈波动，广告主难以在固定时间观察一致的活动表现。

图 1(c) 所示的等速节奏将预算均摊到一天。它有两个问题。其一，流量不均，在第一时段机会多、第二时段机会少时，按时间均摊可能花不完预算，或迫使平台低质量补量。图 1(d) 的按流量节奏可以部分缓解。其二，各时段的 CPC、CPA、CTR 或 AR 质量不同，效果好的时段应分到更多预算，但图 1(e) 一类有多个峰值的分配也可能造成剧烈波动。本文同时考虑流量与质量。

把日预算写为 $T$ 个时段的计划 $\{b_1,\ldots,b_T\}$，$\sum_t b_t=B$。每个请求有价值 $v_i$ 和成本 $c_i$。前者是把该展示给受众带给广告主的真实价值，后者是实际付给发布平台的费用。令 $I_t$ 为时段 $t$ 的请求集合：

$$
\max_{x_i\in\{0,1\}}\sum_{i=1}^n v_i x_i
\quad \text{s.t.}\quad \sum_{j\in I_t}c_jx_j\le b_t,\quad t=1,\ldots,T.
\tag{1}
$$

式（1）是离线表达。实时收到请求 $i$ 后，必须在看不到后续数据时决定 $x_i$。动态出价活动同一时刻还要估计出价 $\hat c_i$。第二价格拍卖里出价不同于成交费用 $c_i$。赢得机会可写为报出 $\hat c_i=c_i+\epsilon_i$ 并支付 $c_i$，但出价时不知道取决于拍卖性质的 $\epsilon_i$。

### 2.2 相关工作

在线出价 [8,19]、关键词匹配 [21]、装箱 [11] 与资源分配 [7] 都有在线线性规划的形式。已有综述见 [3,6]，下面只回顾代表性工作。

- Zhou 等人 [21] 将预算出价视为在线背包，按照与时间相关的指数函数，逐渐提高对广告质量的要求。该方法假定机会无限，窄定向活动往往难以满足这个条件。
- Babaioff 等人 [5] 使用多臂老虎机求动态价格，用置信上界探索在线交易的最优价格，无需已知先验分布。老虎机通常依赖迅速回传的效用，RTB 展示广告反馈较慢。
- Agrawal 等人 [3] 先用已观测数据求线性规划的最优对偶解，再按新增请求是否满足约束决策。新请求的真实价值与成本当时未知。若用模型的估值替代，为准确落实活动预算就需频繁重求对偶解，成本很高。

## 3 在线出价优化

先讨论如何随请求到达动态调节支出，再利用消耗信息筛选请求与调整出价。固定 CPM 活动提交固定出价，通常以 CTR 或 AR 衡量质量。动态 CPM（dCPM）逐次优化出价，通常看有效 CPC、有效 CPA。CPA 可作为业务目标，eCPA 是实际实现的成本。两类活动都要先决定是否参与拍卖。优化形式为：

$$
\begin{gathered}
\min\{-\mathrm{CTR},-\mathrm{AR},\mathrm{eCPC},\mathrm{eCPA}\},\\
\text{s.t.}\quad
\left|\sum_{t=1}^T s(t)-B\right|\le\epsilon,\quad
|s(t)-b_t|\le\delta_t,\quad \mathrm{eCPM}\le M.
\end{gathered}
\tag{2}
$$

第一项约束控制日预算，第二项使各时段实际花费 $s(t)$ 接近计划，第三项限制有效千次展示成本 $M$，使 dCPM 活动平均来看仍符合 CPM 上限。$B$ 与 $M$ 由广告主设定，因此计划量 $b_t$ 是需要决定的量之一。

### 3.1 平滑预算投放

把一天分为 $T$ 个窗口。窗口长度选择到使同一活动内单次展示价格的方差相对小。这样，窗口的花费可近似与赢得的展示数成比例。令 $\mathrm{reqs}(t)$ 为满足定向的请求数，$\mathrm{bids}(t)$ 为参加竞价的次数，$\mathrm{imps}(t)$ 为赢得并投放的展示数。定义放行率 $r(t)=\mathrm{bids}(t)/\mathrm{reqs}(t)$，胜率 $w(t)=\mathrm{imps}(t)/\mathrm{bids}(t)$。

$$
s(t)=\sum_{j\in I_t}c_j x_j
\ \propto\ \mathrm{imps}(t)
=\mathrm{reqs}(t)r(t)w(t).
\tag{3}
$$

若合格请求在全部请求中占近似恒定比例，可改用全量请求数乘比例，比例并入式（3）的常数。通过上一窗口消费反馈，得到下一窗口的放行率：

$$
r(t+1)=r(t)
\frac{b_{t+1}}{s(t)}
\frac{\mathrm{reqs}(t)}{\widehat{\mathrm{reqs}}(t+1)}
\frac{w(t)}{\hat w(t+1)}.
\tag{4}
$$

下期请求数与胜率可用历史数据预测。实际只需要它们相对于前一时段的比率。将期望的下期花费设为 $b_{t+1}$ 实现预算控制。不同的 $b_{t+1}$ 定义对应不同节奏。

等速节奏将剩余预算按剩余时间分配。设 $L(t)$ 为窗口长度：

$$
b^u_{t+1}=\left(B-\sum_{m=1}^t s(m)\right)
\frac{L(t+1)}{\sum_{m=t+1}^T L(m)}.
\tag{5}
$$

窗口等长时，

$$
b^u_{t+1}=\left(B-\sum_{m=1}^t s(m)\right)/(T-t).
\tag{6}
$$

等速未必最好。按效果分配时，从活动历史数据估计各时段的相对点击或转化概率 $p_t$（总和为 1），在更可能获得所需行为的时段多花预算：

$$
b^p_{t+1}=\left(B-\sum_{m=1}^t s(m)\right)
\frac{p_{t+1}L(t+1)}{\sum_{m=t+1}^T p_m L(m)}.
\tag{7}
$$

窗口等长时，

$$
b^p_{t+1}=\left(B-\sum_{m=1}^t s(m)\right)
\frac{p_{t+1}}{\sum_{m=t+1}^T p_m}.
\tag{8}
$$

任一时段 $p_j=0$，这个活动就永远不会在其中探索。实践中可把预算拆给等速和按效果两种策略，保证每个时段仍有探索机会。算出 $r(t)$ 后，各活动可以用它筛选高质量展示或调节出价。

### 3.2 为固定 CPM 活动筛选优质请求

固定 CPM 活动总是按预设价格 $c^*$ 出价，只需决定挑哪些请求。请求到达时点击或转化结果未发生，由第 3.4 节的模型用预估 CTR 或 AR 衡量价值。

为达到计划花费，需要大约 $\mathrm{imps}^*(t)=s(t)/c^*$ 次展示；所需的参与竞价数为 $\mathrm{bids}^*(t)=\mathrm{imps}^*(t)/w(t)$；对应的请求量为 $\mathrm{reqs}^*(t)=\mathrm{bids}^*(t)/r(t)$。用历史日志构造每期预测 CTR 或 AR 的经验直方图 $q_t(x)$，其中 $q_t(x)$ 表示评分为 $x$ 的请求量。以累计高分流量接近所需数量为准则选阈值：

$$
\tau(t)=\arg\min_x\left|\int_x^1q_t(u)\,du-\mathrm{reqs}^*(t)\right|.
\tag{9}
$$

![按 CTR 或 AR 阈值筛选曝光](Real%20Time%20Bid%20Optimization%20with%20Smooth%20Budget%20Delivery%20in%20Online%20Advertising_files/figure-2.png)

图 2. 固定 CPM 活动基于效果的节奏控制。阈值将高评分请求与其他请求分开。

历史直方图不会高频重算，因此与实时分布失配时，单一阈值在相邻时段可能剧烈变化。本文增量更新阈值序列的均值和方差：

$$
\begin{aligned}
\mu_t&=\mu_{t-1}+\frac{\tau(t)-\mu_{t-1}}{t},\\
\sigma_t^2&=\frac{t-1}{t}\sigma_{t-1}^2+
\frac{(\tau(t)-\mu_{t-1})(\tau(t)-\mu_t)}{t}.
\end{aligned}
\tag{10}
$$

假定 $\tau(t)$ 可用高斯分布近似，取上下界 $\mu_t\pm\gamma\sigma_t/\sqrt{d}$，其中 $d$ 是回顾历史数据的天数。作者用 $\gamma=1.96$ 对应 95% 置信水平，每个时段刷新。请求评分高于上界时按固定价格参与，低于下界时丢弃，两者之间以 $r(t)$ 随机参与。这样近似控制花费，并继续探索质量边界附近的展示。

### 3.3 为动态 CPM 活动筛选优质请求

dCPM 活动可为不同请求动态定价，希望低成本赢得足量优质展示。先按时段构建直方图，令 $c^*$ 为以往的平均成交成本，再依据当前放行率上调或下调基础出价。以下以 CPA 活动为例。

放行率控制参与频次，但出价不够高时参加也可能输，出价太高则可能推高行为成本。给定 $0\le\beta_1\le\beta_2\le1$，把活动分为安全区 $r(t)\le\beta_1$、正常区 $\beta_1\le r(t)\le\beta_2$ 与警戒区 $r(t)\ge\beta_2$。正常区可以满足投放，警戒区则难以找到或赢得足量机会。

设 CPA 目标为 $G$，对请求 $i$ 的基础出价 $u_i=\mathrm{AR}_iG$。正常区直接提交 $u_i$。安全区可以从第二价格拍卖学习降价空间：比较历史出价 $\hat c_i$ 与实付价 $c_i$。如果 AR 的估计能区分质量，预计高质量展示的 $u_i$ 更高，在竞争对手没有类似模型时，出价与实付的差距可能更大。对产生实际行为的历史展示构造 $\theta=c_i/\hat c_i$ 的直方图，取底部第 1 或 2 百分位 $\theta^*$，以 $\theta^*u_i$ 出价。这样一般会放慢花费，不过在安全区可以接受。

警戒区可能是定向过窄或出价不够。如合格请求供应不足，涨价也不能创造请求。如果是参与频繁却赢得少，可上调出价。设交易所给出报价上限 $C$，建议用随 $r(t)$ 线性增加的倍数：

$$
\rho^*=1+\frac{C/c^*-1}{1-\beta_2}(r(t)-\beta_2).
\tag{11}
$$

最终提交 $\hat c_i=\rho^*u_i$。这里 $c^*$ 是以往成交价平均值，随市场价值缓慢变化。

### 3.4 CTR 和 AR 估计

预估 AR 的一项用途是给请求打质量分，另一项是与 CPA 目标相乘以决定基础出价。转化是稀有事件，相关文献常用用户、发布平台、广告主三元组的层级，在转化极少的叶节点做平滑和插补 [1,2,13,14,20]。也有人基于行为及兴趣对用户聚类，再分别估计 AR [4,9,16]。逻辑回归 [13,17] 和协同过滤 [15] 等可进一步组合不同层级、分组的估计。

本文改进 [13] 的方案。广告主维度从根节点依次为类目、广告主、投放订单、组合、细分投放项、广告和实际素材。根据历史，把子节点的展示和转化汇总到父节点，获得原始 AR。发布平台和用户维度类比。再利用相邻层级与相似性按 [1,2] 平滑估计。对叶子三元组取从叶到根的路径，用逻辑回归合并各层估计，得到最终 AR。

## 4 实践问题

![广告请求从打分到竞价及反馈的流程](Real%20Time%20Bid%20Optimization%20with%20Smooth%20Budget%20Delivery%20in%20Online%20Advertising_files/figure-3.png)

图 3. 出价优化框架中的广告请求流程。分层估计及模型参数服务于实时打分，获胜展示日志回到节奏与离线训练流程。

### 4.1 冷启动

新活动的行为反馈尚未积累，无法可靠估计 CTR、AR 和优化出价。参照 [10,12,18]，先用用户、发布平台等内容属性找类似的历史活动，为新活动推荐优质网站或用户群。线上采用上下文相关的 $\epsilon$-greedy。在推荐集合内给更高出价，集合以外按默认价随机探索。积累更多数据后，降低探索频率并逐步让常规模型承担主要的出价决定。

### 4.2 防止超投

流量突发时，仅调节放行率可能使总消耗超过日预算。监控进程频繁检查日总花费和各时段花费。若总花费超过 $B$，彻底停止活动。若某时段花费超过 $b_t+\delta$，暂停到 $t+1$ 重新开始。

### 4.3 分布式架构

图 3 的出价流程需要在 50 毫秒内完成，并处理接近每秒一百万次的请求。系统在跨数据中心的多个集群上并行运行。离线利用 R、Pig 和 Hadoop 生成分层估计，并训练大量活动专用的预测模型。在线通过实时消息总线向多台服务器分发请求并评估出价。

## 5 实验结果

框架在 Turn 的 DSP 实现、测试和部署。本文既在预发布环境比较不同节奏，也用每日拥有大量展示的实际活动评估 CPC 和 CPA。

### 5.1 节奏策略比较

用固定 CPM 的模拟活动和固定日预算，在每时段随机生成请求。模拟服务器按当期放行率生成出价，并将赢得展示写入数据库，检验式（1）约束下的超前或滞后。图 4 的等速实验中，实际与理想累计线相近，作者报告各时段平均差为 0.56 美元，低于日预算的 1%。图 6 以图 5 的相对表现为分配依据，作者报告平均差为 0.17 美元，约占日预算的 2.3%。

![等速节奏下的理想与实际支出](Real%20Time%20Bid%20Optimization%20with%20Smooth%20Budget%20Delivery%20in%20Online%20Advertising_files/figure-4.png)

图 4. 等速实验。横轴为时段，纵轴为累计支出。蓝线为理想支出，红线为实际支出。

![各时段的行为成本倒数](Real%20Time%20Bid%20Optimization%20with%20Smooth%20Budget%20Delivery%20in%20Online%20Advertising_files/figure-5.png)

图 5. 各时段的相对效果，以 $1/\mathrm{eCPA}$ 表示。

![按效果节奏下的理想与实际支出](Real%20Time%20Bid%20Optimization%20with%20Smooth%20Budget%20Delivery%20in%20Online%20Advertising_files/figure-6.png)

图 6. 按效果分布分配预算的模拟。横轴为时段，纵轴为累计支出，蓝线为理想值，红线为实际值。

### 5.2 真实活动效果

固定 CPM 活动用 CTR 比较，越高越好。dCPM 活动使用 CPC 或 CPA，它们同时考虑花费和点击、行为数量，越低越好。

从不同广告主类目随机抽取七个正在运转的固定 CPM 活动。原策略和本文策略分别运行一周后比较。基线根据当期放行率，以一个常数因子调节 CTR 阈值。结果如表 1，作者报告平均相对改善 123%。

**表 1. 七个固定 CPM 活动的 CTR。**

| 方法 | FC1 | FC2 | FC3 | FC4 | FC5 | FC6 | FC7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 本文 | 0.0159 | 0.0008 | 0.0003 | 0.0009 | 0.0005 | 0.0008 | 0.0016 |
| 基线 | 0.0041 | 0.0005 | 0.0002 | 0.0003 | 0.0002 | 0.0005 | 0.0007 |
| 改善 | 286% | 59% | 63% | 155% | 132% | 47% | 124% |

dCPM 基线只用单一全局放行率均匀筛选请求，没有进一步调整出价。分别从 CPC 与 CPA 目标中，跨类别随机抽取各十个活动。表 2、3 给出数据。正文称所选活动整体改善，报告 CPC 平均改善 19.02%、CPA 平均改善 30.87%。

**表 2. 十个 dCPM 活动的 CPC，保留原表标注与数值。**

| 活动 | 本文 | 基线 | 原表改善 |
| --- | ---: | ---: | ---: |
| DC1a | 1.32 | 1.21 | 9.4% |
| DC2a | 1.29 | 1.12 | 14.73% |
| DC3a | 7.92 | 5.61 | 41.14% |
| DC4a | 1.30 | 0.80 | 62.89% |
| DC5a | 1.98 | 1.80 | 9.95% |
| DC6a | 0.22 | 0.21 | 6.31% |
| DC7a | 2.77 | 2.15 | 28.37% |
| DC8a | 0.58 | 0.53 | 10.82% |
| DC9a | 3.23 | 3.07 | 5.41% |
| DC10a | 1.18 | 1.16 | 1.14% |

**表 3. 十个 dCPM 活动的 CPA，保留原表标注与数值。**

| 活动 | 本文 | 基线 | 原表改善 |
| --- | ---: | ---: | ---: |
| DC1 | 148.03 | 206.39 | 39.43% |
| DC2 | 3.14 | 3.27 | 4.45% |
| DC3 | 1.37 | 1.34 | −2.23% |
| DC4 | 59.32 | 65.44 | 10.31% |
| DC5 | 68.70 | 72.95 | 6.2% |
| DC6 | 186.55 | 346.69 | 85.84% |
| DC7 | 16.64 | 22.93 | 37.78% |
| DC8 | 3.76 | 4.31 | 14.6% |
| DC9 | 115.72 | 204.62 | 76.82% |
| DC10 | 200.27 | 271.40 | 35.51% |

> 译注：原文把 CPC、CPA 定义为越低越好。表 2 按印刷的行名读，本文 CPC 在十组都高于基线，与正文的改善方向冲突。表 3 的 DC3 也有反例。表 3 多数改善百分比接近「基线除以本文后减 1」，与用基线作分母计算成本降幅的口径不同。这里不自行对调或重算原表。

## 6 结论

本文提出一种通用且直接的实时竞价框架，兼顾预算总额及平滑投放。算法简单，当前实现能处理每秒约一百万个请求，作者认为仍有扩展空间。模拟与真实活动的实验表明，方法能在控制节奏的同时改善 CPC 和 CPA。未来拟集成实时分析能力，覆盖更多用户、发布平台与广告主特征，开展在线优化。

## 致谢

感谢 Xi Yang 与 Changgull Song 在预发布环境测试整个出价框架。

## 参考文献


[1] D. Agarwal, R. Agrawal, and R. Khanna. Estimating rates of rare events with multiple hierarchies through scalable log-linear models. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining , 2010.

[2] D. Agarwal, A. Broder, D. Chakrabarti, D. Diklic, V. Josifovski, and M. Sayyadian. Estimating rates of rare events at multiple resolutions. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining , 2007.

[3] S. Agrawal, Z. Wang, and Y. Ye. A dynamic near-optimal algorithm for online linear programming. arXiv preprint arXiv:0911.2974 , 2009.

[4] A. Ahmed, Y. Low, M. Aly, V. Josifovski, and A. J. Smola. Scalable distributed inference of dynamic user interests for behavioral targeting. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining , 2011.

[5] M. Babaioff, S. Dughmi, R. Kleinberg, and A. Slivkins. Dynamic pricing with limited supply. The 13th ACM Conference on Electronic Commerce , 2012.

[6] M. Babaioff, N. Immorlica, D. Kempe, and R. Kleinberg. Online auctions and generalized secretary problems. ACM SIGecom Exchanges , 7(2):7, 2008.

[7] A. Bhalgat, J. Feldman, and V. Mirrokni. Online allocation of display ads with smooth delivery. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining , 2012.

[8] C. Borgs, J. Chayes, O. Etesami, N. Immorlica, K. Jain, and M. Mahdian. Dynamics of bid optimization in online advertisement aucions. Proceeding of the 16th international conference on World Wide Web , 2007.

[9] D. Cerrato, R. Jones, and A. Gupta. Classification of proxy labeled examples for marketing segment generation. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining , 2011.

[10] H. Cheng, R. Zwol, J. Azimi, E. Manavoglu, R. Zhang, Y. Zhou, and V. Navalpakkam. Multimedia features for click prediction of new ads in display advertising. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining , 2012.

[11] J. Feldman, M. Hezinger, N. Korula, and V. S. Mirrokni. Online stochastic packing applied to display ad allocation. ESA’10 Proceedings of the 18th annual European conference on Algorithms: Part I , 2010.

[12] B. Kanagal, A. Ahmed, S. Pandey, V. Josifovski, L. Garcia-Pueyo, and J. Yuan. Focused matrix factorization for audience selection in display advertising. 29th IEEE International Conference on Data Engineering, 2013.

[13] K.-C. Lee, B. Orten, A. Dasdan, and W. Li. Estimating conversion rate in display advertising from past performance data. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining , 2012.

[14] B. M. Marlin and R. S. Zemel. Collaborative prediction and ranking with non-random missing data. pages 5–12, 2009.

[15] A. Menon, K. Chitrapura, S. Garg, D. Agarwal, and N. Kota. Response prediction using collaborative filtering with hierarchies and side-information. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining, 2011.

[16] C. Perlich and B. Dalessandro. Bid optimizing and inventory scoring in targeted online advertising. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining , 2012.

[17] M. Richardson, E. Dominowska, and R. Ragno. Predicting clicks: estimating the click-through rate for new ads. pages 521–530, 2007.

[18] A. I. Schein, A. Popescul, L. H. Ungar, and D. Pennock. Methods and metrics for cold-start recommendations. ACM SIGIR Conf. on Information Retrieval , 2002.

[19] W. Zhanbg, Y. Zhang, B. Gao, Y. Yu, X. Yuan, and T.-Y. Liu. Joint optimization of bid and budget allocation in sponsored search. ACM SIGKDD Conf. on Knowledge Discovery and Data Mining , 2012.

[20] L. Zhang and D. Agarwal. Fast computation of posterior mode in multi-level hierarchical models. Neural Information Processing Systems Foundation , 2008.

[21] Y. Zhou, D. Chakrabarty, and R. Lukose. Budget constrained bidding in keyword auctions and online knapsack problems. Proceeding of the 17th international conference on World Wide Web , 2008.
