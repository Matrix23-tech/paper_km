# 面向展示广告的强化学习实时竞价

*Real-Time Bidding by Reinforcement Learning in Display Advertising*

**作者**　Han Cai、Kan Ren、Weinan Zhang（通讯作者）、Kleanthis Malialis、Jun Wang、Yong Yu、Defeng Guo

**机构**　上海交通大学、伦敦大学学院、MediaGamma Ltd、Vlion Inc.

**发表**　WSDM 2017，2017 年 2 月 6–10 日，英国剑桥。ACM ISBN 978-1-4503-4675-7/17/02。

[原论文 PDF](Real-time%20bidding%20by%20reinforcement%20learning%20in%20display%20advertising.pdf) · [论文详解](Real-time%20bidding%20by%20reinforcement%20learning%20in%20display%20advertising%20-%20%E8%AF%A6%E8%A7%A3.html) · [DOI](https://doi.org/10.1145/3018661.3018702)

## 摘要

线上展示广告大多通过实时竞价（RTB）投放。用户访问页面、产生一次广告展示机会时，这次展示即被实时拍卖。对广告主而言，要自动且高效地投放广告，就需要用学习算法实时决定每次展示的出价。过往研究大多把出价当成静态优化问题，独立处理每次展示的价值，或为每个流量分段设定出价。实际上，一个广告活动在预算耗尽前会不断参与竞价。预算约束将各次出价联系在一起，而活动的总体成效（例如点击带来的回报）要到活动结束后才能完全观察到。因此，值得研究如何制定最优序贯出价策略，根据即时和未来回报动态地将预算分配给所有可用展示。

本文把出价决策建模为强化学习问题。状态由拍卖信息及广告活动的实时参数表示，动作是设定出价。通过用拍卖竞争描述状态转移，我们构建马尔可夫决策过程（MDP），学习在动态 RTB 环境中优化广告成效的策略。为处理真实场景中的巨大拍卖量和活动预算，我们用神经网络近似状态价值。两份大规模真实数据上的实验和商业平台上的在线 A/B 测试表明，与先进方法相比，本文方法具有更好的成效和较高的效率。

**关键词**　出价优化、强化学习、展示广告

原文版权归 ACM（2017）所有。原文允许个人或课堂用途免费复制全部或部分内容，条件是复制件不以营利或商业利益为目的，且首页包含原版权声明和完整引文。其他权利方持有的组件版权须予以尊重。允许注明出处后摘录。其他复制、再出版、在服务器上发布或向邮件列表分发须事先获得具体许可，并可能支付费用。授权联系 permissions@acm.org。

## 1 引言

大数据更丰富、算力更强，机器学习与人工智能也在各类预测和决策任务中取得进展。强化学习在游戏控制等场景中的成功应用 [19] 表明，机器既能预测，也有潜力达到与人类相当的控制和决策水平。本文研究展示广告中的自动出价。拍卖，尤其是 RTB，已是线上展示广告的主要交易机制 [30, 7, 23]。与赞助搜索中的关键词级出价 [1] 不同，RTB 广告主需要在用户访问产生展示机会时，立即逐展示出价 [18, 30]。自动计算广告主愿为一次机会支付的金额，是影响活动 ROI 的关键环节 [11, 32]。广告主可以在计算每次拍卖的最优出价时考虑剩余预算及交易平台上未来的相关展示，再根据拍卖结果和用户反馈改进策略，在网页访问流量中更合理地分配预算。

RTB 展示广告的一种直接做法来自二价拍卖的诚实出价性质 [6]，即每次展示的出价等于真实价值，也就是行动价值（例如一次点击的价值）与行动概率（例如点击率）的乘积 [14]。但在有预算约束的重复拍卖中，最优出价可能偏离真实价值，取决于市场竞争、竞价量和活动预算 [31]。文献 [18, 32] 用静态输入数据分布和市场竞争模型，直接求使活动 KPI（例如总点击量或收入）最大的出价函数。实践中，市场竞争变化很快，实际分布与训练时的假设大幅偏离并不罕见 [4]，这些静态框架可能仍需要预算节奏控制等额外步骤 [28] 才能约束花费。

本文把出价视为序贯决策，建模为强化学习出价（RLB）问题。从广告主视角，广告市场与互联网用户构成环境。每一步，代理观察活动的当前状态（例如剩余竞价量和剩余预算）以及某次展示的请求（包括用户及上下文信息），随后出价。拍卖结束后，胜负、成本及对应的用户反馈返回给代理，形成动作的回报信号。目标是为每个收到的请求导出最优策略。

我们在这一设定下构建 MDP 优化广告成效，并用动态规划计算状态价值。为适应现实中的拍卖量与预算规模，我们用神经网络近似价值函数。除了直接推广神经网络价值函数，还提出了从粗到细的回合切分和状态映射两类方法，处理大规模状态的泛化问题。

在两份大规模真实数据上，相比先进方法，本文方案分别取得 16.7% 和 7.4% 的成效提升。系统还部署到商业 RTB 平台，在线 A/B 测试中，相比业界最常用的策略，点击量提升 44.7%。

## 2 背景与相关工作

**强化学习。** MDP 是常用的数学框架，用于描述环境在不同动作下的动态行为，也适用于求解强化学习问题 [21]。MDP 由元组 $\langle S,A,P,R\rangle$ 定义，$S$、$A$ 分别表示状态和动作集合，$R$ 是回报函数，$P$ 是转移概率。在环境动态（回报函数和转移概率）已知时，可以使用动态规划。常用算法有策略迭代和值迭代。规模很大时难以遍历全部状态，可用函数近似器拟合整个价值函数 [8, 22]。本文在小规模情形下使用值迭代，进一步用神经网络解决扩展性问题。

**RTB 策略。** 广告主先收到带实时信息的展示竞价请求 [32]，首先估计赢得展示后的效用，即用户对广告的反应。出价景观预测组件估计成本的分布，即市场价的分布 [1, 5]。市场价是其他竞价方的最高出价。取得效用和成本估计后，出价策略读取剩余预算和竞价量，再输出最终出价 [30]。因此，在预算约束下结合市场与请求信息优化最终出价是关键。文献 [24] 全面介绍了 RTB 展示广告中的数据科学。

**效用估计。** 广告主通常根据点击或转化等用户反应定义效用，可将其建模为概率估计问题 [14]。相关研究涵盖点击率（CTR）[16]、转化率（CVR）[14] 和点击后的转化延迟 [3]。实践中广泛使用逻辑回归 [14] 等线性模型，也用提升树 [10]、因子分解机 [17] 等非线性模型。此外，贝叶斯 probit 回归 [9] 和采用 FTRL 的逻辑回归 [16] 等在线模型可在每笔数据到来后立即更新。本文沿用文献 [14, 32] 的做法，用应用最广的逻辑回归估计效用，以此定义动作回报。

**出价景观预测。** 出价景观是特定广告库存的市场价分布，其累积分布函数给出各出价对应的胜率 [5]。文献 [15, 32, 5] 提出若干胜率函数形式，并从数据学习参数。例如文献 [5] 假定对数正态市场价，并用梯度提升决策树估计分布参数。广告主只能观测赢下的展示，因此删失数据是关键问题 [1, 33]。文献 [27] 通过删失线性回归联合建模赢标时观察到的市场价和输标时的删失市场价。文献 [25] 则结合生存分析与决策树，让每个叶子维护一个非参数生存模型来拟合删失市场价。本文沿用文献 [1, 33] 的非参数方法。

**出价优化。** 出价策略优化是广告主决策流程的核心 [18]。拍卖理论 [12] 已证明，在二价拍卖中诚实出价是最优策略，但考虑多次拍卖与预算约束时，其表现可能较差 [32]。实践中广泛使用线性出价函数 [18]。文献 [32] 通过实验发现，在不同预算条件下，存在优于线性函数的非线性策略。数据变化后，启发式方法 [18] 或预设函数形式 [31, 32] 可能难以准确描述真实分布。文献 [1, 29] 为赞助搜索中的出价或上下文广告的选择建立了基于模型的 MDP，决策在关键词粒度进行。本文研究 RTB 展示广告的逐展示出价，并解决文献 [1] 尚未解决的扩展性问题，在多组实验中检验方法的效率和成效。

## 3 问题与建模

在 RTB 广告拍卖中，每个代理代表广告主出价，以达到活动的特定目标。本文希望用强化学习求得最优策略。对于多数效果型活动，优化目标是在赢得拍卖并展示广告后，尽可能多地获得用户反馈。不失一般性，本文以点击为目标，其他 KPI 可以类似处理。图 1 给出代理与环境的交互。

![代理与环境的交互](Real-time%20bidding%20by%20reinforcement%20learning%20in%20display%20advertising_files/figure-01.png)

*图 1　强化学习出价的交互过程。环境提供剩余竞价量 $t$、请求 $x$ 和剩余预算 $b$，代理输出出价 $a$，再接收胜负、成本 $\delta$ 和用户点击。*

### 3.1 问题定义

数学上，把展示广告出价看成由多个回合组成的过程 [1]。每回合有 $T$ 次拍卖，依次发给代理。每次拍卖用高维、独热编码的特征向量 $x$ 表示。每一维对应一个字段的一个类别，例如城市字段中的伦敦、星期字段中的星期五。字段包括广告活动自身的信息（如创意 ID 和活动 ID），以及拍卖展示的上下文信息（如用户 Cookie ID、地理位置、时间、媒体域名及 URL）。

起始时，代理拥有预算 $B$，目标是在接下来的 $T$ 次拍卖中获得尽可能多的点击。代理考虑三项信息：剩余拍卖数 $t\in\{0,\ldots,T\}$、未花预算 $b\in\{0,\ldots,B\}$ 和特征向量 $x$。一回合内，每次收到请求都根据当前的 $t,b,x$ 定价。

代理维护 $t,b$。每步收到请求 $x\in\mathcal X$ 后，决定出价 $a$。设给定 $x$ 时市场价 $\delta$ 的概率质量为 $m(\delta,x)$。若 $a\ge \delta$，代理赢标并支付 $\delta$，剩余预算变成 $b-\delta$，随后可以观察到用户反馈和市场价。若输标，则没有回报。我们使用预估点击率（pCTR）$\theta(x)$ 表示动作的期望回报。每次拍卖后，不论胜负，剩余次数都变成 $t-1$。当前回合的拍卖流结束后，剩余次数与预算均重置。

### 3.2 RTB 的马尔可夫决策过程

MDP 广泛用于描述代理与环境的交互 [21]。表 1 汇总记号。

| 记号 | 含义 |
| --- | --- |
| $x$ | 请求特征向量 |
| $\mathcal X$ | 所有请求特征向量的空间 |
| $p_x(x)$ | $x$ 的概率密度 |
| $\theta(x)$ | 赢得 $x$ 的拍卖时，广告的 pCTR |
| $m(\delta,x)$ | 给定 $x$ 时市场价为 $\delta$ 的概率 |
| $m(\delta)$ | 市场价为 $\delta$ 的边际概率 |
| $V(t,b,x)$ | 从状态 $(t,b,x)$ 开始，按最优策略获得的期望总回报 |
| $V(t,b)$ | 从状态 $(t,b)$ 开始，按最优策略获得的期望总回报 |
| $a(t,b,x)$ | 状态 $(t,b,x)$ 下的最优动作 |

*表 1　本文的记号。*

MDP 可写作 $(S,\{A_s\},\{P^a_{ss'}\},\{R^a_{ss'}\})$。$S$ 是所有状态的集合，$A_s$ 是状态 $s$ 的可用动作集合。$P^a_{ss'}$ 是在状态 $s$ 采取动作 $a$ 后转到 $s'$ 的概率，记为 $\mu(a,s,s')$。$R^a_{ss'}$ 是这一转移得到的回报，记为 $r(a,s,s')$。

取 $(t,b,x_t)$ 为状态 $s$，将时间索引 $t$ 也纳入状态，并假设各步特征 $x_t$ 独立同分布于 $p_x(x)$。完整状态空间为 $S=\{0,\ldots,T\}\times\{0,\ldots,B\}\times\mathcal X$。$t=0$ 是回合的终止状态。当前可选出价为 $A_{(t,b,x_t)}=\{0,\ldots,b\}$。当 $t>0$、出价 $a$ 时，若市场价 $\delta\in\{0,\ldots,a\}$，代理赢标并得到回报 $\theta(x_t)$，以概率 $p_x(x_{t-1})m(\delta,x_t)$ 转到 $(t-1,b-\delta,x_{t-1})$。若输标，则以概率 $p_x(x_{t-1})\sum_{\delta=a+1}^{\infty}m(\delta,x_t)$ 转到 $(t-1,b,x_{t-1})$。拍卖机制排除了其他转移。

$$
\begin{aligned}
\mu(a,(t,b,x_t),(t-1,b-\delta,x_{t-1}))&=p_x(x_{t-1})m(\delta,x_t),\\
\mu(a,(t,b,x_t),(t-1,b,x_{t-1}))&=p_x(x_{t-1})\sum_{\delta=a+1}^{\infty}m(\delta,x_t),\\
r(a,(t,b,x_t),(t-1,b-\delta,x_{t-1}))&=\theta(x_t),\\
r(a,(t,b,x_t),(t-1,b,x_{t-1}))&=0.
\end{aligned}\tag{1}
$$

式中 $x_{t-1}\in\mathcal X$，$\delta$ 对应赢标时的成交价。第一式表示 $a\ge\delta$ 的赢标转移，第二式表示输标转移。两类事件各自计权，即使在成交价为零时到达相同预算状态。

确定性策略 $\pi$ 从每个 $s$ 映射到动作 $a=\pi(s)$，即 RTB 出价策略。$V^\pi(s)$ 是从 $s$ 出发遵循 $\pi$ 时的期望累计回报。本文只在意总点击量，点击的先后对目标没有影响，因此贝尔曼方程中的折扣因子取 $\gamma=1$。

$$
V^\pi(s)=\sum_{s'\in S}\mu(\pi(s),s,s')\left[r(\pi(s),s,s')+V^\pi(s')\right].\tag{2}
$$

最优价值函数为 $V^*(s)=\max_\pi V^\pi(s)$，最优策略为

$$
\pi^*(s)=\arg\max_{a\in A_s}\sum_{s'\in S}\mu(a,s,s')\left[r(a,s,s')+V^*(s')\right].\tag{3}
$$

它给出每个状态的最优动作，并满足 $V^*(s)=V^{\pi^*}(s)$。下文用 $V(s)$ 简写最优价值函数。也可以考虑直接从经验学习出价策略的无模型方法 [26, 20]，但状态空间很大、回报稀疏、环境随机性强，都会造成困难。第 2 节介绍的已有研究可用于估计效用（回报）和市场价分布（转移概率），本文利用这两者提出基于模型的解法。

## 4 动态规划解法

小规模时，式（3）可用动态规划求解。除已知请求特征时的最优价值 $V(t,b,x)$ 外，定义尚未看到当前请求时的最优价值 $V(t,b)=\int_{\mathcal X}p_x(x)V(t,b,x)\,dx$。最优动作用 $a(t,b,x)$ 表示。

没有剩余拍卖时，$V(0,b,x)=V(0,b)=0$。结合式（1）的转移和回报，可用上一层 $V(t-1,\cdot)$ 表示当前层。先对下一次请求 $x_{t-1}$ 积分，再用 $V(t-1,\cdot)$ 代替积分结果。

$$
\begin{aligned}
V(t,b,x)
&=\max_{0\le a\le b}\Bigg\{\sum_{\delta=0}^{a}\int_{\mathcal X}m(\delta,x)p_x(x')\left[\theta(x)+V(t-1,b-\delta,x')\right]dx'\\
&\hspace{5em}+\sum_{\delta=a+1}^{\infty}\int_{\mathcal X}m(\delta,x)p_x(x')V(t-1,b,x')\,dx'\Bigg\}\\
&=\max_{0\le a\le b}\Bigg\{\sum_{\delta=0}^{a}m(\delta,x)\left[\theta(x)+V(t-1,b-\delta)\right]\\
&\hspace{5em}+\sum_{\delta=a+1}^{\infty}m(\delta,x)V(t-1,b)\Bigg\}.
\end{aligned}\tag{4}
$$

第一个求和表示赢标，第二个表示输标。实际 RTB 平台通常要求出价为整数。对应的最优动作为

$$
\begin{aligned}
a(t,b,x)=\arg\max_{0\le a\le b}\Bigg\{&
\sum_{\delta=0}^{a}m(\delta,x)\left[\theta(x)+V(t-1,b-\delta)\right]\\
&+\sum_{\delta=a+1}^{\infty}m(\delta,x)V(t-1,b)\Bigg\}.
\end{aligned}\tag{5}
$$

最优出价涉及 $m(\delta,x)$、$\theta(x)$、$V(t-1,\cdot)$ 三项。计算 $V(t,b)$ 时对 $x$ 边际化。论文在式（6）中将对当前请求取期望的步骤移入 $\max$，得到下面的共同出价计算式。

$$
\begin{aligned}
V(t,b)
&=\int_{\mathcal X}p_x(x)V(t,b,x)\,dx\\
&\approx \max_{0\le a\le b}\Bigg\{
\sum_{\delta=0}^{a}\int_{\mathcal X}p_x(x)m(\delta,x)\theta(x)\,dx
+\sum_{\delta=0}^{a}m(\delta)V(t-1,b-\delta)
+V(t-1,b)\sum_{\delta=a+1}^{\infty}m(\delta)
\Bigg\}.
\end{aligned}\tag{6}
$$

> 译注：原式（6）将移动 $\max$ 写为等号。通常知道 $x$ 后再为每条请求择优，与用同一个出价最大化平均回报会给出不同的值。这里用近似号标出论文求解过程中的这一处简化。

为处理式（6）的积分，按照文献 [32] 的依赖假设 $x\to\theta\to a\to w$（胜率），用 $m(\delta,x)\approx m(\delta)$，于是

$$
\int_{\mathcal X}p_x(x)m(\delta,x)\theta(x)\,dx
\approx m(\delta)\int_{\mathcal X}p_x(x)\theta(x)\,dx
=m(\delta)\theta_{\mathrm{avg}}.\tag{7}
$$

$\theta_{\mathrm{avg}}$ 是 pCTR 的期望，可从历史数据计算。代入后得到价值函数的近似递推。

$$
\begin{aligned}
V(t,b)\approx\max_{0\le a\le b}\Bigg\{&
\sum_{\delta=0}^{a}m(\delta)\theta_{\mathrm{avg}}
+\sum_{\delta=0}^{a}m(\delta)V(t-1,b-\delta)\\
&+\sum_{\delta=a+1}^{\infty}m(\delta)V(t-1,b)\Bigg\}.
\end{aligned}\tag{8}
$$

由于 $\sum_{\delta=0}^{\infty}m(\delta,x)=1$，式（5）可减去与 $a$ 无关的 $V(t-1,b)$，改写为

$$
\begin{aligned}
a(t,b,x)
&=\arg\max_{0\le a\le b}\sum_{\delta=0}^{a}m(\delta,x)\big[\theta(x)+V(t-1,b-\delta)-V(t-1,b)\big]\\
&=\arg\max_{0\le a\le b}\sum_{\delta=0}^{a}m(\delta,x)g(\delta),\\
g(\delta)&=\theta(x)+V(t-1,b-\delta)-V(t-1,b).
\end{aligned}\tag{9}
$$

按定义，额外预算不会使最优价值下降，因此 $V(t-1,b)$ 随 $b$ 单调不减，$V(t-1,b-\delta)$ 随 $\delta$ 单调不增，$g(\delta)$ 也随 $\delta$ 单调不增。此外，$g(0)=\theta(x)\ge0$，且 $m(\delta,x)\ge0$。有两种情况。若 $g(b)\ge0$，则对所有 $\delta\in[0,b]$，$m(\delta,x)g(\delta)\ge0$，可出价 $b$。若 $g(b)<0$，必有整数 $0\le A<b$ 使 $g(A)\ge0$ 且 $g(A+1)<0$。此时将出价提高至 $A$ 仅加入非负项，超过 $A$ 只会加入非正项，可选 $A$ 为最优出价。

$$
a(t,b,x)=
\begin{cases}
b,&g(b)\ge0,\\
A,&g(b)<0,\quad g(A)\ge0,\quad g(A+1)<0.
\end{cases}\tag{10}
$$

![不同 pCTR 下的净回报](Real-time%20bidding%20by%20reinforcement%20learning%20in%20display%20advertising_files/figure-02.png)

*图 2　iPinYou 活动 2821 中 $g(\delta)$ 的示例。剩余预算与拍卖量同比扩大时，三档 pCTR 对应的出价仍分别为 15、30、61。*

市场通常还有最高价 $\delta_{\max}$，也就是允许的最高出价。算法 1 给出 RLB 的实现。

**算法 1　强化学习出价。**

离线输入市场价分布 $m(\delta)$、平均 CTR $\theta_{\mathrm{avg}}$、回合长度 $T$、预算 $B$，输出状态价值 $V(t,b)$。

1. 初始化所有 $V(0,b)=0$。
2. 对 $t=1,2,\ldots,T-1$ 和 $b=0,1,\ldots,B$，枚举从 $0$ 到 $\min(\delta_{\max},b)$ 的出价，按式（8）计算 $V(t,b)$。

在线输入 CTR 估计器 $\theta(x)$、价值函数 $V(t,b)$ 和当前状态 $(t_c,b_c,x_c)$，输出最优出价 $a_c$。

1. 计算本次请求的 pCTR，即 $\theta_c=\theta(x_c)$。
2. 从 $0$ 到 $\min(\delta_{\max},b_c)$ 遍历候选成交价 $\delta$。每当 $\theta_c+V(t_c-1,b_c-\delta)-V(t_c-1,b_c)\ge0$，将 $a_c$ 更新为 $\delta$。
3. 返回 $a_c$。

**导出策略的性质。** Mcpc 和 Lin 等策略 [18] 采用固定系数，出价与 pCTR 成线性关系（见第 5.3 节）。RLB 会根据当前 $t,b$ 调整出价函数。如图 3，在预算较大时其出价函数也呈线性形态，但剩余预算越少或剩余拍卖越多，斜率越小。预算较少（例如 $b<300$）时，函数呈非线性的凹形。

![不同预算与竞价量下的出价函数](Real-time%20bidding%20by%20reinforcement%20learning%20in%20display%20advertising_files/figure-03.png)

*图 3　导出的出价函数示例。左图固定剩余拍卖次数，右图固定剩余预算。*

**关于 $V(t,b)$ 的近似。** 式（7）使用 $m(\delta,x)\approx m(\delta)$，由此得到式（8）。在更一般的场景里，假设可能只在各个特征子集内成立。可按媒体、人口属性等把 $\mathcal X$ 划分成不相交的若干块 $\mathcal X_i$。若 $x\in\mathcal X_i$ 时有 $m(\delta,x)\approx m_i(\delta)$，则

$$
\begin{aligned}
\int_{\mathcal X}p_x(x)m(\delta,x)\theta(x)\,dx
&=\sum_i\int_{\mathcal X_i}p_x(x)m(\delta,x)\theta(x)\,dx\\
&\approx\sum_i m_i(\delta)\int_{\mathcal X_i}p_x(x)\theta(x)\,dx\\
&=\sum_i m_i(\delta)(\theta_{\mathrm{avg}})_iP(x\in\mathcal X_i).
\end{aligned}
$$

### 4.1 处理大规模状态

算法 1 分两步，先更新 $V(t,b)$，再据此选当前动作。主要复杂度在第一步，论文按两层状态循环计为时间 $O(TB)$，存储价值表的空间也为 $O(TB)$。逐状态枚举候选价的工作量还与价格上限有关，若将该上限视为变量，则不能略去。

现实中 $T,B$ 可能很大，资源不足以遍历 $\{0,\ldots,T\}\times\{0,\ldots,B\}$。因此，本文在小状态空间 $\{0,\ldots,T_0\}\times\{0,\ldots,B_0\}$ 上拟合参数模型，再推广到大状态空间。理想模型既要在训练数据上有较低的均方根误差（RMSE），也要能泛化到更大范围。

式（9）中，希望 $\theta(x)+V(t-1,b-\delta)-V(t-1,b)$ 的预测误差相对 $\theta_{\mathrm{avg}}$ 足够小。多数状态的 $V(t,b)$ 远大于 $\theta_{\mathrm{avg}}$。例如，预算足够时，价值量级是 $t\theta_{\mathrm{avg}}$，直接拟合绝对价值很难将偏差压至比平均 CTR 小。出价真正需要的是未来价值之差。定义多一单位预算带来的边际价值 $D(t,b)=V(t,b+1)-V(t,b)$，由相邻项相消得到

$$
V(t-1,b-\delta)-V(t-1,b)
=-\sum_{\delta'=1}^{\delta}D(t-1,b-\delta').\tag{11}
$$

![状态价值和边际价值](Real-time%20bidding%20by%20reinforcement%20learning%20in%20display%20advertising_files/figure-04.png)

*图 4　活动 3427 的 $D(t,b)$ 与 $V(t,b)$。*

![边际价值随预算和剩余次数的变化](Real-time%20bidding%20by%20reinforcement%20learning%20in%20display%20advertising_files/figure-05.png)

*图 5　iPinYou 活动 3386 的边际价值分析。*

图 4 展示同一活动的 $D(t,b)$ 和 $V(t,b)$，图 5 用活动 3386 分析 $D$ 的变化，其他活动规律类似。固定 $t$，把 $D(t,b)$ 写作 $D_t(b)$，预算极低时它波动明显，随后随 $b$ 增加，逐渐降至接近零。固定 $b$ 时，$D_b(t)$ 随 $t$ 增大而升高。两种关系均明显非线性，因此对较大的 $b,t$ 使用神经网络近似。本文采用多隐层的全连接网络 [2, 21]，输入两个节点 $t,b$，输出一个无激活函数的节点预测 $D(t,b)$，记为 $\mathrm{NN}(t,b)$。

**从粗到细的回合切分。** 神经网络可能过拟合，对超出训练范围的状态不一定泛化良好。本文探索如何把陌生的 $(t>T_0,b>B_0)$ 映射到已知范围 $(t\le T_0,b\le B_0)$。类似预算节奏控制，第一种隐式映射把长回合切成长度为 $T_0$ 的短回合，将整个长回合的剩余预算分给剩下的短回合。若某个短回合没有用完分配预算，余款可以留给后续短回合。

**状态映射。** 也可以显式映射。由于 $D_t(b)$ 整体下降而 $D_b(t)$ 上升，图 4 表明，对一些大的 $t,b$，存在小状态 $(t',b')$ 使 $D(t',b')=D(t,b)$。类似地，图 3 中 $a(t,b,x)$ 随 $t$ 变大而下降、随 $b$ 变大而上升，可以直接映射出价。实践中，当剩余请求都很多、预算宽松度相近时，同一个请求应获得相近的出价（参见图 2）。以 $b/t$ 表示每次剩余拍卖可分配的预算，有两个线性映射。其一，当 $t>T_0$ 时，用 $a(T_0,(b/t)T_0,x)$ 代替 $a(t,b,x)$。其二，用 $D(T_0,(b/t)T_0)$ 代替 $D(t,b)$。设

$$
\mathrm{Dev}(t,T_0,b)=\big|D(t,b)-D(T_0,(b/t)T_0)\big|.
$$

图 6 表明，在展示的案例中，上述线性映射的误差小于 $10^{-3}\theta_{\mathrm{avg}}$。

![线性映射误差](Real-time%20bidding%20by%20reinforcement%20learning%20in%20display%20advertising_files/figure-06.png)

*图 6　活动 3427 上的 $\mathrm{Dev}(t,T_0,b)$。*

## 5 实验设置

### 5.1 数据集

实验使用两份真实数据，即 iPinYou 和 YOYI。

- **iPinYou** 是中国的主流 RTB 广告公司之一。数据有 2013 年 10 天内 9 个活动的 1,950 万次展示、1.479 万次点击和 1.60 万元人民币花费。按文献 [31] 划分训练集、测试集并构造特征。
- **YOYI** 是中国一家侧重跨设备展示广告的 RTB 公司。数据包含 2016 年 1 月 8 天内的 4.417 亿次展示、41.69 万次点击和 31.95 万元人民币花费。前 7 天用作训练，最后一天用作测试。

为方便复现，作者公开了[实验代码](https://github.com/han-cai/rlb-dp)和 [iPinYou 数据集](http://data.computational-advertising.org)。正文主要报告 iPinYou 的结果，另外用 YOYI 数据验证算法。

### 5.2 评价方法

评价站在广告主的单个活动视角，预先给定预算和投放期限（回合长度）。

**指标。** 代理要在预算内优化 KPI，例如点击、转化或收入。本文以获得的点击数为主指标，同时分析胜率、千次展示成本（CPM）和有效单次点击成本（eCPC）。

**流程。** 基本沿用文献 [32]，额外把测试数据划分为回合。每条记录包含请求特征、市场价和点击标签，每回合有 $T$ 条记录及预算 $B$。给定 CTR 估计器和出价景观模型，策略按回合顺序处理数据，为每条请求输出不超过剩余预算的出价。当出价不低于市场价时，广告主赢标，支付市场价，得到该请求的点击回报。随后更新剩余拍卖次数和预算。

**预算。** 如果 $B$ 过高，策略可以每次出很高的价，轻易获得测试数据中的所有点击，因此预算不能高过测试集的历史总成本。实验设 $B=\mathrm{CPM}_{\mathrm{train}}\times10^{-3}\times T\times c_0$，其中 $\mathrm{CPM}_{\mathrm{train}}$ 为训练数据的千次展示成本，$c_0$ 为预算系数。沿用文献 [32, 31] 的取值 $1/32,1/16,1/8,1/4,1/2$。

**回合长度。** 每回合拍卖数 $T$ 影响算法复杂度。$T$ 较大时，算法 1 难以在有限资源内运行，因此要用大规模版本。大规模评价取 $T=100{,}000$，约相当于现实中一个中等规模 RTB 活动 10 分钟的竞价量。小规模评价取 $T=1{,}000$。另外固定 $c_0=0.2$，分别取 $T=200,400,600,800,1000$ 做补充比较。

### 5.3 对比方法

各方法使用同一个逻辑回归 CTR 估计器与同一个非参数出价景观组件（见第 2 节）。

- **SS-MDP** 基于文献 [1]。出价考虑市场价分布，忽略单个请求的特征。它原为赞助搜索的关键词级出价设计，是先进基线，但粒度比 RTB 展示广告粗。
- **Mcpc** 出价 $a_{\mathrm{Mcpc}}(t,b,x)=\mathrm{CPC}\times\theta(x)$，与部分广告主的最高 CPC 要求相符。
- **Lin** 按 pCTR 线性出价 $a_{\mathrm{Lin}}(t,b,x)=b_0\,\theta(x)/\theta_{\mathrm{avg}}$。基础出价 $b_0$ 在训练数据上调优 [18]。这是业界最常用的策略。
- **RLB** 为算法 1 所示的小规模策略。
- **RLB-NN** 用 $\mathrm{NN}(t,b)$ 近似 $D(t,b)$，适用于大规模问题。
- **RLB-NN-Seg** 将神经网络与回合切分结合。设长回合剩余预算为 $B_r$，剩余短回合数为 $N_r$，每个短回合预算取 $B_s=B_r/N_r$，在短回合内运行 RLB-NN。这对应第 4.1 节的粗到细方法。
- **RLB-NN-MapD** 将神经网络与 $D(t,b)$ 的映射结合。$t\le T_0$ 时，$D(t,b)=\mathrm{NN}(t,b)$。$t>T_0$ 时，$D(t,b)=\mathrm{NN}(T_0,(b/t)T_0)$。
- **RLB-NN-MapA** 将神经网络与出价动作的映射结合。$t>T_0$ 时，取 $a(t,b,x)=a(T_0,(b/t)T_0,x)$。MapD 和 MapA 都对应第 4.1 节的显式状态映射。

## 6 实验结果

本节分别报告小规模与大规模实验。

### 6.1 小规模评价

![小规模实验的点击、胜率、CPM 和 eCPC](Real-time%20bidding%20by%20reinforcement%20learning%20in%20display%20advertising_files/figure-07.png)

*图 7　iPinYou 在 $T=10^3$、不同预算下的整体表现。*

图 7 比较 $T=1000$ 时 iPinYou 在不同预算条件下的表现。在总点击数指标上，RLB 在每个预算条件下均居首，说明导出的策略能有效提高点击数。业界常用的 Lin [18] 居第二。Mcpc 与 RLB、Lin 不同，预算条件变动时策略不变，因此 $c_0\ge1/4$ 时表现较好，预算很紧时表现较差，与第 2 节的讨论一致。SS-MDP 不使用每个请求的特征，点击数表现最差，显示了逐展示出价的优势。

再看胜率、CPM 和 eCPC。SS-MDP 在所有预算条件下胜率最高，因为它对每条请求一视同仁，其优化目标等价于最大化展示数。Lin 和 RLB 的 CPM、eCPC 相近。RLB 能在可比的 CPM 和 eCPC 下获得更多点击，因为它会根据市场情况使用预算，而 Lin 没有这一机制。

| iPinYou 活动 | 1/32 | 1/16 | 1/8 | 1/4 | 1/2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1458 | 4.66% | 3.96% | 3.25% | 0.21% | 1.02% |
| 2259 | 114.29% | 35.29% | 9.09% | 32.56% | 22.22% |
| 2261 | 25.00% | 6.25% | −3.70% | 6.82% | 0.00% |
| 2821 | 20.00% | 11.86% | 27.27% | 29.36% | 12.97% |
| 2997 | 23.81% | 54.55% | 85.26% | 13.04% | 3.18% |
| 3358 | 2.42% | 3.30% | 0.87% | 3.02% | 0.40% |
| 3386 | 8.47% | 22.47% | 13.24% | 14.57% | 13.40% |
| 3427 | 7.58% | 10.04% | 12.28% | 6.88% | 5.34% |
| 3476 | −4.68% | −3.79% | 2.50% | 5.43% | 0.72% |
| 平均 | 22.39% | 15.99% | 16.67% | 12.43% | 6.58% |
| YOYI | 3.89% | 2.26% | 7.41% | 3.48% | 1.71% |

*表 2　$T=10^3$、不同预算下，RLB 相对 Lin 的点击数提升。*

表 2 给出各活动、各预算条件的详细结果。50 个设置中，RLB 胜出 46 次（92%）、持平 1 次（2%）、落后 3 次（6%），表明它在绝大多数设置下优于 Lin。预算系数为 $1/8$ 时，iPinYou 上提升 16.7%，YOYI 上提升 7.4%。

![不同回合长度下的点击与 eCPC](Real-time%20bidding%20by%20reinforcement%20learning%20in%20display%20advertising_files/figure-08.png)

*图 8　iPinYou 在 $c_0=0.2$、不同回合长度下的整体比较。*

图 8 固定 $c_0=0.2$、改变回合长度，得出相似结论。相比 Lin，RLB 能用近似的 eCPC 获得更多点击。离线评价的总拍卖数固定，回合越长，总回合数越少，因此总点击数没有随 $T$ 大幅增长。

| iPinYou 活动 | $\theta(x)$ 的 AUC | SS-MDP | Mcpc | Lin | RLB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1458 | 97.73% | 42 | 405 | 455 | 473 |
| 2259 | 67.90% | 13 | 11 | 17 | 23 |
| 2261 | 62.16% | 16 | 12 | 16 | 17 |
| 2821 | 62.95% | 49 | 38 | 59 | 66 |
| 2997 | 60.44% | 116 | 82 | 77 | 119 |
| 3358 | 97.58% | 15 | 144 | 212 | 219 |
| 3386 | 77.96% | 24 | 56 | 89 | 109 |
| 3427 | 97.41% | 20 | 178 | 279 | 307 |
| 3476 | 95.84% | 38 | 103 | 211 | 203 |
| 平均 | 80.00% | 37 | 114 | 157 | 170 |
| YOYI | 87.79% | 120 | 196 | 265 | 271 |

*表 3　$T=10^3$、$c_0=1/16$ 时的 CTR 估计 AUC 与各出价策略的点击数。*

SS-MDP 是唯一忽略请求特征的模型，总体表现较弱。表 3 同时给出逐活动的点击数和 CTR 估计器 AUC。当 CTR 估计效果较弱（AUC 低于 70%），例如活动 2259、2261、2821、2997，SS-MDP 与 Mcpc、Lin 相比仍有竞争力。当 CTR 估计效果较好，利用估计器的方法能获得比 SS-MDP 多得多的点击。

### 6.2 大规模评价

先在 $T_0=10{,}000$、$B_0=\mathrm{CPM}_{\mathrm{train}}\times10^{-3}\times T_0\times1/2$ 范围内运行算法 1 的价值更新，再用得到的 $(t,b,D(t,b))$ 数据训练神经网络。网络为两隐层的全连接结构，激活函数为 $\tanh$，第一、第二隐层有 30 和 15 个单元。接着在 $T=100{,}000$、$B=\mathrm{CPM}_{\mathrm{train}}\times10^{-3}\times T\times c_0$ 下用网络执行出价。SS-MDP 难以扩展到这一规模，预期表现与小规模中的弱势相似，本实验未比较它。

| 指标 | iPinYou | YOYI |
| --- | ---: | ---: |
| RMSE（$\times10^{-6}$） | 0.998 | 1.263 |
| RMSE / $\theta_{\mathrm{avg}}$（$\times10^{-4}$） | 9.404 | 11.954 |

*表 4　神经网络对边际价值的近似效果。*

表 4 报告了两个数据集的近似误差。相对于 $\theta_{\mathrm{avg}}$，RMSE 较低，说明当代理到达训练覆盖的 $(t,b)$ 范围内时，神经网络可较好近似动态规划结果。

![大规模实验的点击和 eCPC](Real-time%20bidding%20by%20reinforcement%20learning%20in%20display%20advertising_files/figure-09.png)

*图 9　iPinYou 在 $T=10^5$、不同预算下的整体表现。*

图 9 比较 iPinYou 在 $T=100{,}000$ 时不同预算下的表现。Mcpc 与小规模的表现类似。以点击数衡量，RLB-NN 在 $c_0=1/32,1/16,1/8$ 时超过 Lin，在 $c_0=1/2$ 时落后，说明直接外推神经网络的可靠性有限。RLB-NN-Seg、RLB-NN-MapD、RLB-NN-MapA 更稳健，在所有预算设置中均超过 Lin。这三种方法不依赖于逼近模型向训练范围之外直接泛化，表现相对稳定，实验验证了它们应对规模问题的效果。除 Mcpc 外，其他方法的 eCPC 均很接近，支持 RLB 在实践中的可行性。

## 7 在线部署与 A/B 测试

RLB 部署在 Vlion DSP 提供的线上环境，服务器是 HP ProLiant DL360p Gen8。出价代理运行在 5 节点集群，每个节点使用 CentOS 6.3、六核 2.10 GHz Intel Xeon E5-2620 CPU 和 64 GB 内存，模型通过 Lua 与 Nginx 实现。

对照策略是第 5.3 节的 Lin，优化目标为点击。两组预算相同，并进一步分配到各回合。与离线评测不同，在线评测到预算耗尽才停止。每回合为各策略设置最大出价次数 $T$，避免超支过多，主要按分给回合的预算 $B$、历史 CPM 和胜率计算：

$$
T=\frac{B}{\mathrm{CPM}\times \text{胜率}}\times10^3.
$$

确定 $T$ 时也考虑回合内可能收到的拍卖数。代理维护剩余出价次数 $t$ 和预算 $b$。延迟可能使预算读数存在偏差，延迟通常小于 100 毫秒，作者认为可以忽略。2016 年 7 月 25–28 日共测试 5 个活动。两组共享此前 7 天的训练数据以及用 FTRL 训练的逻辑回归 CTR 估计器。每个用户的请求随机发往其中一组。总体表现见图 10，点击和成本随时间的变化见图 11。

![Vlion 在线 A/B 实验](Real-time%20bidding%20by%20reinforcement%20learning%20in%20display%20advertising_files/figure-10.png)

*图 10　线上 A/B 测试结果，包括出价数、展示数、总点击数、CTR、CPM 和 eCPC。*

![按回合累计点击和成本](Real-time%20bidding%20by%20reinforcement%20learning%20in%20display%20advertising_files/figure-11.png)

*图 11　总点击和总成本随回合增加的变化。*

从比较中可以看到四点。第一，在花费相同的情况下，RLB 的 eCPC 低于 Lin，因此总点击更多，显示出成本效率。第二，RLB 的规划更好，累积点击和花费随时间增长较均匀。第三，得益于更好的规划，RLB 用更低的 CPM 获得了更多出价和赢标展示。第四，在成交较便宜、CPM 较低时，RLB 的 CTR 与 Lin 相近，综合效果更好。综上，在线测试验证了 RLB 增加点击并保持较好花费节奏的能力。

## 8 结论

本文提出一个基于模型的强化学习方法 RLB，为 RTB 展示广告学习出价策略。出价策略定义为根据活动状态和当前请求信息选择出价动作的策略。在 MDP 中分别用拍卖竞争和用户点击描述状态转移与回报，再通过动态规划导出最优出价。为处理大规模竞价量和预算，使用神经网络拟合相邻状态之间的价值差。两份真实大规模数据集和在线 A/B 测试表明，RLB 优于若干强基线和先进方法，也能高效处理大规模数据。

未来将研究 Q-learning 和策略梯度等无模型方法，把效用估计、出价景观预测与出价优化统一起来，以应对高度动态的环境。由于 RLB 本身会处理投放期间预算超支或欠花的问题，未来还会将它与显式预算节奏控制方法进行比较 [13, 28]。

## 致谢

感谢 YOYI DSP 工程师提供离线实验数据，感谢 Vlion DSP 工程师协助完成在线 A/B 测试。

## 9 参考文献

[1] K. Amin, M. Kearns, P. Key, and A. Schwaighofer. Budget optimization for sponsored search: Censored learning in mdps. UAI, 2012.

[2] J. Boyan and A. W. Moore. Generalization in reinforcement learning: Safely approximating the value function. NIPS, pages 369–376, 1995.

[3] O. Chapelle. Modeling delayed feedback in display advertising. In KDD, 2014.

[4] Y. Chen, P. Berkhin, B. Anderson, and N. R. Devanur. Real-time bidding algorithms for performance-based display ad allocation. In KDD, 2011.

[5] Y. Cui, R. Zhang, W. Li, and J. Mao. Bid landscape forecasting in online ad exchange marketplace. In KDD, 2011.

[6] B. Edelman, M. Ostrovsky, and M. Schwarz. Internet advertising and the generalized second price auction: Selling billions of dollars worth of keywords. Technical report, National Bureau of Economic Research, 2005.

[7] Google. The arrival of real-time bidding, 2011.

[8] G. J. Gordon. Stable function approximation in dynamic programming. In ICML, pages 261–268, 1995.

[9] T. Graepel, J. Q. Candela, T. Borchert, and R. Herbrich. Web-scale bayesian click-through rate prediction for sponsored search advertising in microsoft’s bing search engine. In ICML, 2010.

[10] X. He, J. Pan, O. Jin, T. Xu, B. Liu, T. Xu, Y. Shi, A. Atallah, R. Herbrich, S. Bowers, et al. Practical lessons from predicting clicks on ads at facebook. In ADKDD, 2014.

[11] K. Hosanagar and V. Cherepanov. Optimal bidding in stochastic budget constrained slot auctions. In EC, 2008.

[12] V. Krishna. Auction theory. Academic press, 2009.

[13] K.-C. Lee, A. Jalali, and A. Dasdan. Real time bid optimization with smooth budget delivery in online advertising. In ADKDD, 2013.

[14] K.-c. Lee, B. Orten, A. Dasdan, and W. Li. Estimating conversion rate in display advertising from past erformance data. In KDD, 2012.

[15] X. Li and D. Guan. Programmatic buying bidding strategies with win rate and winning price estimation in real time mobile advertising. In PAKDD. 2014.

[16] H. B. McMahan, G. Holt, D. Sculley, M. Young, D. Ebner, J. Grady, L. Nie, T. Phillips, E. Davydov, D. Golovin, et al. Ad click prediction: a view from the trenches. In KDD, 2013.

[17] R. J. Oentaryo, E.-P. Lim, J.-W. Low, D. Lo, and M. Finegold. Predicting response in mobile advertising with hierarchical importance-aware factorization machine. In WSDM, 2014.

[18] C. Perlich, B. Dalessandro, R. Hook, O. Stitelman, T. Raeder, and F. Provost. Bid optimizing and inventory scoring in targeted online advertising. In KDD, 2012.

[19] D. Silver, A. Huang, C. J. Maddison, A. Guez, L. Sifre, G. van den Driessche, J. Schrittwieser, I. Antonoglou, V. Panneershelvam, M. Lanctot, et al. Mastering the game of go with deep neural networks and tree search. Nature, 529(7587), 2016.

[20] A. L. Strehl, L. Li, E. Wiewiora, J. Langford, and M. L. Littman. Pac model-free reinforcement learning. In ICML, pages 881–888. ACM, 2006.

[21] R. S. Sutton and A. G. Barto. Introduction to reinforcement learning, volume 135. MIT Press Cambridge, 1998.

[22] G. Taylor and R. Parr. Kernelized value function approximation for reinforcement learning. In ICML, pages 1017–1024. ACM, 2009.

[23] J. Wang and S. Yuan. Real-time bidding: A new frontier of computational advertising research. In WSDM, 2015.

[24] J. Wang, W. Zhang, and S. Yuan. Display advertising with real-time bidding (RTB) and behavioural targeting. arXiv preprint arXiv:1610.03013 , 2016.

[25] Y. Wang, K. Ren, W. Zhang, J. Wang, and Y. Yu. Functional bid landscape forecasting for display advertising. In ECML-PKDD, pages 115–131, 2016.

[26] C. J. Watkins and P. Dayan. Q-learning. Machine learning, 8(3-4):279–292, 1992.

[27] W. C.-H. Wu, M.-Y. Yeh, and M.-S. Chen. Predicting winning price in real time bidding with censored data. In KDD, 2015.

[28] J. Xu, K.-c. Lee, W. Li, H. Qi, and Q. Lu. Smart pacing for effective online ad campaign optimization. In KDD, 2015.

[29] S. Yuan and J. Wang. Sequential selection of correlated ads by pomdps. In CIKM, 2012.

[30] S. Yuan, J. Wang, and X. Zhao. Real-time bidding for online advertising: measurement and analysis. In ADKDD, 2013.

[31] W. Zhang and J. Wang. Statistical arbitrage mining for display advertising. In KDD, 2015.

[32] W. Zhang, S. Yuan, and J. Wang. Optimal real-time bidding for display advertising. In KDD, 2014.

[33] W. Zhang, T. Zhou, J. Wang, and J. Xu. Bid-aware gradient descent for unbiased learning with censored data in display advertising. In KDD.
