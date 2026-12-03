<div class="paper-meta">全文中文译本 · arXiv:2408.07685v1 · 2024-08-14</div>

# 在线广告中的自动出价与拍卖：综述

<div class="original-title">Auto-bidding and Auctions in Online Advertising: A Survey</div>

<div class="lead">系统梳理自动出价算法、均衡与市场效率、无政府价格、最优拍卖设计及多渠道竞争的理论进展。</div>

<div class="editor-note">译文说明：依据用户提供的 27 页 PDF 完整翻译。数学符号、定理编号和文献作者-年份引用与原文对应；SPA、FPA、GSP、VCG、RoS、PoA 等常用缩写在首次出现时给出中文含义。</div>

<details class="publication"><summary>作者与版本信息</summary>

**作者：**Gagan Aggarwal、Ashwinkumar Badanidiyuru、Santiago R. Balseiro、Kshipra Bhawalkar、Yuan Deng、Zhe Feng、Gagan Goel、Christopher Liaw、Haihao Lu、Mohammad Mahdian、Jieming Mao、Aranyak Mehta、Vahab Mirrokni、Renato Paes Leme、Andres Perlroth、Georgios Piliouras、Jon Schneider、Ariel Schvartzman、Balasubramanian Sivan、Kelly Spendlove、Yifeng Teng、Di Wang、Hanrui Zhang、Mingfei Zhao、Wennan Zhu、Song Zuo。

**机构：**Google。

原文为 arXiv:2408.07685v1，提交于 2024 年 8 月 14 日。

</details>

## 摘要

本综述总结了在线广告中自动出价策略日益普及所推动的近期研究进展。我们探讨市场采用自动出价后出现的挑战与机遇，覆盖这一领域的一系列主题，包括出价算法、常见拍卖形式的均衡分析与效率，以及最优拍卖设计。

## 1 引言

自动出价系统在在线广告生态中发挥着越来越重要的作用，并已得到广告主的广泛采用。传统出价界面要求广告主提交细粒度出价，例如为每组关键词分别出价。采用自动出价后，广告主只需向出价平台提交高层目标和若干高层约束；自动出价代理会依据对每个潜在广告曝光效果的预测，在拍卖发生时把目标与约束转换成逐查询出价。这不仅大幅简化了广告主的操作，也因实时优化能够利用预测效果而提升了表现。因此，自动出价已经成为许多广告主使用的关键工具。

广告市场中存在多种自动出价产品。历史最久、研究最充分的是预算优化：广告主希望最大化广告活动获得的点击数，只需提供每日预算和目标关键词。较新的产品是目标每次获客成本（target cost per acquisition，tCPA）：广告主希望最大化点击后的转化（如购买或注册），同时满足广告支出回报（return on spend，RoS）约束，即平均每次转化成本不超过给定目标。目标广告支出回报率（target return on ad spend，tRoAS）进一步把一次转化的最终价值纳入考虑，从而推广了 tCPA。

对于每种产品，出价代理都会在拍卖时自动调整广告主的出价，以在给定约束下最大化广告活动表现，并应对查询量、查询构成或竞争程度等动态变化的环境。自动出价系统既可以由广告平台作为服务提供，也可以由第三方拥有。鉴于自动出价在广告生态中的重要性，近年来出现了大量研究，用于理解出价算法、自动出价与拍卖设计的相互作用、系统均衡（即多个广告主的多个自动出价代理之间的互动）以及机制设计等基本性质。本综述尝试覆盖这一快速增长且十分重要的文献领域中的大部分工作。

## 2 预备知识

本节使用统一记号定义自动出价代理与拍卖方所面对的问题。考虑一个包含 $n$ 个自动出价代理和 $m$ 场拍卖的环境，代理以 $i$ 编号，拍卖以 $j$ 编号。代理 $i$ 赢得拍卖 $j$ 的估值为 $v_{ij}\in\mathbb{R}_+$。一般而言，各场拍卖是异质的，因此 $v_{ij}$ 会随 $j$ 变化。在在线广告中，$v_{ij}$ 可以包含机器学习模型给出的预测，例如预测点击率或预测转化率；由于预测模型可使用的拍卖特征不同，这些预测也会随拍卖而变化。

**多广告位。**在多广告位环境中，每场拍卖最多有 $\ell\ge 1$ 个广告位，以 $k$ 编号。同一拍卖的 $\ell$ 个广告位对代理的重要程度依次下降，因为位置越靠后，越不容易引起终端用户注意。对此使用随 $k$ 递减的衰减因子 $\beta_{jk}\in[0,1]$ 建模：代理 $i$ 赢得拍卖 $j$ 的广告位 $k$ 时，获得价值 $\beta_{jk}v_{ij}$。第一广告位的衰减因子总被归一化为 $\beta_{j1}:=1$。不失一般性，还可以假设每场拍卖都有相同数量 $\ell$ 的广告位，因为广告位较少的拍卖总能加入衰减因子为 0 的虚拟广告位。在只有一个广告位时，为简化记号，省略 $\beta_{jk}$。

**出价与拍卖。**在每场拍卖 $j$ 中，每个代理提交出价 $b_{ij}\in\mathbb{R}_+$。拍卖以出价向量 $\mathbf b_j=(b_{1j},\ldots,b_{nj})$ 为输入，确定每个代理 $i$ 的分配 $x_{ij}(\mathbf b_j)\in[0,1]$ 和支付 $p_{ij}(\mathbf b_j)\in\mathbb{R}$。在多广告位环境中，分配变量变为 $x_{ijk}(\mathbf b_j)\in[0,1]$，表示拍卖 $j$ 的广告位 $k$ 以某种可能随机化的方式分配给代理 $i$。

### 2.1 出价代理的问题

在在线广告应用中，出价代理通常要在若干约束下最大化给定目标。两个广泛使用的目标是：

- **效用最大化目标：**$\sum_{j\in[m]}x_{ij}v_{ij}-p_{ij}$；
- **价值最大化目标：**$\sum_{j\in[m]}x_{ij}v_{ij}$。

价值最大化关注点击或转化的最大化而不直接计较成本，适合优先考虑这些指标的广告主；它通过支付或广告支出回报约束间接考虑成本。经济学中常见的效用最大化，则最大化价值与支付之差，因此要求以货币表示价值，而这对广告主而言可能很困难。某些设置还考虑二者的混合版本，以 $\lambda\in[0,1]$ 参数化：

- **混合目标：**$\sum_{j\in[m]}x_{ij}v_{ij}-\lambda p_{ij}$。

现实约束可以用于实现很多功能，例如保证获胜次数或限制最高出价。其中研究最多的是预算约束和 RoS 约束：

- **预算约束：**$\sum_{j\in[m]}p_{ij}\le B_i$；
- **RoS 约束：**$\sum_{j\in[m]}x_{ij}v_{ij}\ge\tau_i\sum_{j\in[m]}p_{ij}$。

预算约束为广告主控制支出提供了自然方式，因此在广告市场中非常普遍。RoS 约束有许多等价形式，包括目标 CPA、投资回报率（ROI）约束，以及对估值缩放后的个体理性（IR）约束等。全文统一使用 RoS 约束来表述这些等价结果。

利用混合目标的一般性，出价代理问题可写为：

$$
\begin{aligned}
\max\quad &\sum_{j\in[m]}x_{ij}v_{ij}-\lambda p_{ij} &&\text{（Bidding）}\\
\text{s.t.}\quad &\sum_{j\in[m]}p_{ij}\le B_i &&\text{（Budget）}\\
&\sum_{j\in[m]}x_{ij}v_{ij}\ge\tau_i\sum_{j\in[m]}p_{ij} &&\text{（RoS）}.
\end{aligned}
$$

通过选择参数 $(\lambda,B_i,\tau_i)$ 的不同组合，该模型能够覆盖本文关心的大多数设置：$\lambda=0$ 表示价值最大化；$\lambda=1$ 表示效用最大化；$\tau_i=0$ 表示没有 RoS 约束；$B_i=+\infty$ 表示没有预算约束。

**从竞价者视角出发的研究问题：**

1. **最优出价（第 3.1 节）：**在完全信息的真实拍卖中，最优出价策略是什么？
2. **真实拍卖中的在线出价（第 3.2 节）：**当竞争和估值不确定时，代理应如何在在线真实拍卖中出价？
3. **非真实拍卖中的在线出价（第 3.3 节）：**拍卖不具真实性会怎样影响代理的在线学习策略？

### 2.2 拍卖方的问题

与经典拍卖设计中关注福利（有预算时为流动性福利）和收入最大化类似，自动出价环境最常研究的性质也是（流动性）福利与收入。一个重要区别是：当出价代理采用带 RoS 约束的价值最大化目标时，只要预算约束或 RoS 约束达到紧约束，收入就等于（流动性）福利。具体定义为：

- **流动性福利：**$\mathrm{Lwel}=\sum_{i\in[n]}\min\{B_i,\sum_{j\in[m]}x_{ij}v_{ij}/\tau_i\}$；
- **收入：**$\mathrm{Rev}=\sum_{i\in[n]}\sum_{j\in[m]}p_{ij}$。

流动性福利是 Dobzinski 和 Leme（2014）引入的效率指标，刻画卖方在完全了解竞价者信息时能够获得的最高收入。文献使用流动性福利而非通常的社会福利来衡量效率，因为当竞价者受到约束时，后者无法得到良好近似。对每个 $i$ 都有

$$
\sum_{j\in[m]}p_{ij}\le \min\left\{B_i,\frac{\sum_{j\in[m]}x_{ij}v_{ij}}{\tau_i}\right\},
$$

因此 $\mathrm{Rev}\le\mathrm{Lwel}$。当每个代理的预算约束或 RoS 约束至少有一个达到紧约束时取等号。

对于价值最大化代理（$\lambda=0$），在其他代理固定且自身采用最优策略时，预算或 RoS 约束通常会达到紧约束，除非增加支出已不可能获得更多价值。因此，文献特别是在价值最大化代理环境下，对（流动性）福利给予了更多关注。

**表 1：两种模型的比较。**

| 要素 | $m$ 场拍卖模型 | 贝叶斯模型 |
|---|---|---|
| 混合目标 | $\sum_{j\in[m]}x_{ij}v_{ij}-\lambda p_{ij}$ | $\mathbb E[x_iv_i-\lambda p_i]$ |
| 预算约束 | $\sum_{j\in[m]}p_{ij}\le B_i$ | $\mathbb E[p_i]\le B_i/m$ |
| RoS 约束 | $\sum_{j\in[m]}x_{ij}v_{ij}\ge\tau_i\sum_{j\in[m]}p_{ij}$ | $\mathbb E[x_iv_i]\ge\tau_i\mathbb E[p_i]$ |
| 流动性福利 | $\sum_i\min\{B_i,\sum_jx_{ij}v_{ij}/\tau_i\}$ | $\sum_i\min\{B_i/m,\mathbb E[x_iv_i]/\tau_i\}$ |
| 收入 | $\sum_i\sum_jp_{ij}$ | $\sum_i\mathbb E[p_i]$ |

**从拍卖方视角出发的研究问题：**

1. **均衡（第 4.2 节）：**均衡是否存在？若存在，是否唯一、能否高效计算？不同动态过程下，竞价者是否会收敛到均衡？
2. **无政府价格（PoA，第 4.3 节给出正式定义）：**自动出价拍卖的均衡效率如何？拍卖设计会怎样影响 PoA？
3. **最优拍卖设计（第 5 节）：**如何设计拍卖以提高市场收入或效率？

### 2.3 贝叶斯拍卖模型

文献还广泛采用另一种模型：只有一场拍卖，竞价者估值从分布 $F\in\Delta(\mathbb R_+^n)$ 中抽取。为简化讨论，本节考虑单广告位拍卖。前述枚举模型可以表示成一个贝叶斯模型：随机估值 $\tilde{\mathbf v}=(\tilde v_1,\ldots,\tilde v_n)$ 服从分布 $F$，对每个 $j\in[m]$，它以概率 $1/m$ 取值 $(v_{1j},\ldots,v_{nj})$。贝叶斯模型能够编码不同的信息假设，并表示连续估值环境；后者有时更便于解析，因此在最优拍卖设计中尤为常见。

表 1 总结了两种模型的关键要素。在贝叶斯模型中，预算和 RoS 约束自然地写成对估值实现以及机制随机性的期望。它可解释为带期望价值约束的单期问题，而不是现实中多场拍卖、跨时间平均约束的复杂情形，因而更易处理，也经常允许显式解。

## 3 出价算法

### 3.1 真实拍卖中的最优出价

本节从单个广告主代理的角度，以线性规划（LP）表述自动出价问题，并在 Aggarwal 等（2019）的基础上稍作扩展，以涵盖混合目标。以下省略代理下标 $i$，从单一出价代理的角度讨论，并假定其他代理固定。令 $p_j$ 表示该广告主在查询 $j$ 中一个广告位的价格。显然，$p_j$ 取决于其他广告主（他们也可能使用出价代理）的出价和底层拍卖的定价规则。假设预先知道查询序列及所有 $p_j$，问题便成为第 2.1 节的选择问题：广告主应购买哪些查询，才能在满足约束的同时最大化目标？

下面同时给出原始 LP 和对偶 LP。这里考虑更一般的出价问题族，以 $c\in\mathcal C$ 表示多项预算或 RoS 约束，并用 $B^c$ 和 $w_j^c$ 参数化。RoS 约束（例如 tCPA）对应 $B^c=0$、$w_j^c=\tau v_j$；预算约束对应把 $B^c$ 设为预算并令 $w_j^c=0$。当查询流足够大时，LP 的极点解大多为整数。

$$
\begin{aligned}
\max_{x}\quad &\sum_jv_jx_j-\lambda p_jx_j &&\text{(1)}\\
\text{s.t.}\quad &\sum_jp_jx_j\le B^c+\sum_jw_j^cx_j,\quad\forall c\in\mathcal C,\\
&x_j\le1 &&\text{(2)}\\
&x_j\ge0,
\end{aligned}
\qquad
\begin{aligned}
\min_{\delta,\alpha}\quad &\sum_j\delta_j+\sum_c\alpha_cB^c &&\text{(3)}\\
\text{s.t.}\quad &\delta_j\ge\sum_c\alpha_c(w_j^c-p_j)+v_j-\lambda p_j,\quad\forall j &&\text{(4)}\\
&\delta_j\ge0,\quad \alpha_c\ge0.
\end{aligned}
$$

在对偶问题中，$\alpha_c$ 是约束 $c\in\mathcal C$ 的对偶变量，$\delta_j$ 是约束（2）的对偶变量。利用该 LP，可以构造一种出价公式，使其选择的查询与选择问题的最优解相同。对偶约束（4）可改写为

$$
\forall j:\quad \frac{\delta_j}{\lambda+\sum_c\alpha_c}\ge
\left(\frac{v_j+\sum_c\alpha_cw_j^c}{\lambda+\sum_c\alpha_c}-p_j\right). \tag{5}
$$

于是对查询 $j$ 采用如下出价：

$$
b_j:=\frac{v_j+\sum_c\alpha_cw_j^c}{\lambda+\sum_c\alpha_c}. \tag{6}
$$

**定理 3.1。**假设能够获得对偶变量 $\alpha_c$ 的最优值；若底层拍卖是真实的，则出价公式（6）得到的拍卖结果，与一个最优原始解 $x_j$ 完全相同。

对于价值最大化者（$\lambda=0$），若存在一个简单 RoS 约束和一个额外预算约束，其最优对偶变量分别为 $\alpha_T$ 和 $\alpha_B$，则

$$
b_j=\left(\frac{1+\tau\alpha_T}{\alpha_T+\alpha_B}\right)v_j. \tag{7}
$$

若只有 RoS 约束，则 $b_j=(1/\alpha_T+\tau)v_j$，即以适当的比例常数按价值出价。对于带预算约束的效用最大化者（$\lambda=1$），得到 Balseiro 等（2015）提出的公式

$$
b_j=\frac{v_j}{1+\alpha_B}. \tag{8}
$$

这些公式依赖最优对偶变量 $\alpha_c$。实践中可以利用历史数据通过机器学习估计它们，并通过控制回路更新。下一节讨论在线算法的设计。

### 3.2 真实拍卖中的在线出价学习

近期一系列工作研究不确定条件下在线学习算法的设计。大多数文献采用有限时域模型：竞价者依次参与 $m$ 场拍卖，约束跨拍卖、随时间统一执行。为简化讨论，考虑单广告位拍卖。第 $j$ 场拍卖公布时，平台向竞价者提供特征，竞价者估计赢得该拍卖的价值 $v_j$。$v_j$ 是外生给定的，通常由离线机器学习模型估计。估值模型往往随时间更加稳定，可使用许多广告主和较长时段的数据训练（He 等，2014；Juan 等，2016；Lu 等，2017；McMahan 等，2013；Zhou 等，2018）。拍卖结算后才能知道支付 $p_j$。虽然在第 $j$ 场拍卖出价前能知道 $v_j$，未来估值却不可预知。

在线学习问题已经在随机输入与对抗输入、真实拍卖与非真实拍卖等不同模型下得到研究。非真实拍卖尤其困难，因为支付取决于自身出价，式（7）的均匀出价公式不再最优；最优出价反而是价值的非线性函数。第 3.3 节讨论这种情形。另有一类工作研究所有代理同时采用学习算法时的出价动态和市场效率，第 4.4 节对此作总结。

**随机输入。**对于真实拍卖，通常假设 $(v_j,p_j)\sim\mathcal P$ 独立同分布，联合分布 $\mathcal P$ 对竞价者未知。也就是说，同一场拍卖中的价值和支付可以任意相关，但不同拍卖相互独立。在这种情况下，使用在线优化中的一阶方法更新预算与 RoS 约束对偶变量 $\alpha_B$、$\alpha_T$ 的对偶算法，相对于离线问题（Bidding）可以取得低遗憾。

Balseiro 和 Gur（2019）考虑只有预算约束（$\tau=0$）的效用最大化者（$\lambda=1$），提出对偶梯度下降：使用在线梯度下降迭代调整对偶变量。在第 $j$ 场拍卖开始时对偶变量为 $\alpha_{B,j}$，按式（8）设置 $b_j=v_j/(1+\alpha_{B,j})$。初始值为 $\alpha_{B,0}=0$，随后按下式更新：

$$
\alpha_{B,j+1}=\max\left(\alpha_{B,j}+\eta(B/m-p_j),0\right). \tag{9}
$$

步长通常取 $\eta\approx m^{-1/2}$。预算约束一般严格执行，预算耗尽后算法便停止出价。可以证明 $B/m-p_j$ 是对偶目标（3）中第 $j$ 项的一个次梯度，因此该算法相当于在对偶问题上执行梯度下降。它具有很有吸引力的自校正性质：通过调整对偶变量，使每场拍卖的支出接近平均支出 $B/m$。Balseiro 和 Gur（2019）证明

$$
\sup_{\mathcal P}\mathbb E_{(v_j,p_j)\sim\mathcal P}[\mathrm{OPT}-\mathrm{ALG}]=O(\sqrt m),
$$

其中 OPT 是离线出价问题（Bidding）的最优目标值。原证明对分布 $\mathcal P$ 有较严格的假设，后来由 Balseiro 等（2023c）放宽。

Feng 等（2023）针对同时带预算和 RoS 约束的价值最大化者给出对偶算法，证明其遗憾为 $O(\sqrt m)$，RoS 约束违背量最多为 $O(\sqrt{m\log m})$；他们还给出一个更精细、能严格满足两个约束的算法。

Feng 等的近最优算法要求预算节奏系统与 RoS 节奏系统协调确定出价。Balseiro 等（2023b）研究不同协调程度的算法，表明完全解耦的顺序算法可能导致表现不佳和约束违背，而一种服务独立运行、仅作最低程度耦合的算法可以达到与最优完全耦合算法相近的表现。

**对抗输入。**当价值和支付由对手选择时，通常无法获得固定竞争比，只能寻求数据依赖的竞争比。对于带预算约束的价值最大化者和效用最大化者，Zhou 等（2008）给出按式（8）出价、依据已花预算更新对偶变量的算法。其竞争比接近最优，为 $1+\log(U/L)$，其中 $L$ 和 $U$ 分别是价值（或效用）与支付比率的下界和上界。证明使用“小出价假设”，要求支付相对于预算足够小。后来 Balseiro 和 Gur（2019）证明，对于带预算约束的效用最大化者，对偶梯度下降获得 $\sup_jv_j/(B/m)$ 的竞争比，并且该界是紧的；因此它与 Zhou 等（2008）的算法不能直接比较。

### 3.3 非真实拍卖中的在线出价学习

当拍卖不具真实性时，定理 3.1 不再成立，最优出价可能是价值的复杂函数。一种朴素方法是把问题化为带背包约束的上下文老虎机：上下文是价值，每个臂是一种出价（Badanidiyuru 等，2014）。这种方法需要离散化，且没有利用问题结构，只能得到次优的 $O(m^{2/3})$ 遗憾界。

文献研究最多的非真实机制是一价拍卖：最高出价者获胜并支付自己的出价。近年来许多广告平台开始采用一价拍卖；Google 于 2019 年把广告交易平台切换为一价拍卖，Twitter 于 2020 年对移动应用采用一价拍卖。

**带预算约束的一价拍卖。**Wang 等（2023）考虑随机输入，价值与最高竞争出价分别来自两个相互独立的分布。在每次拍卖后都会公布最高竞争出价的完全反馈模型中，他们给出遗憾为 $\widetilde O(\sqrt m)$ 的原始-对偶算法。利用 Han 等（2024）指出的一价拍卖图反馈和偏序结构，他们还在单侧反馈模型中获得 $\widetilde O(\sqrt m)$ 遗憾；该模型只有竞价者输掉拍卖时才观察到最高竞争出价。Ai 等（2022）还在目标函数中加入折扣因子，完全反馈下的遗憾为 $\widetilde O(\sqrt m)$，单侧反馈下为 $\widetilde O(m^{7/12})$。Castiglioni 等（2022）为带多种资源约束的在线背包问题给出一般算法，在随机输入下能导出低遗憾保证；该算法基于 Immorlica 等（2022）的拉格朗日框架，并把带预算约束的一价拍卖出价作为一个应用。

**同时带预算与 RoS 约束的一价拍卖。**Castiglioni 等（2024）解决预算和 RoS 约束下的一般在线学习问题，在标准原始-对偶模板中加入弱自适应遗憾最小化器。其框架适用于估值集合与出价集合均有限的重复一价拍卖。Aggarwal 等（2024a）进一步处理连续估值：他们在完全信息反馈下设计一种算法，相对于从价值到出价的最佳 Lipschitz 函数取得 $\widetilde O(\sqrt m)$ 遗憾。该结果建立在 Castiglioni 等（2024）的原始-对偶框架上，并设计了专用的树结构原始遗憾最小化器以取得低区间遗憾。他们还证明老虎机反馈下存在 $\Omega(m^{2/3})$ 遗憾下界。Liang 等（2023）研究销售机制或自动出价算法为黑箱时，广告主与平台重复交互的学习问题；他们给出一个用于老虎机反馈的原始-对偶算法，在不同输入模型下均有良好表现。

## 4 均衡与无政府价格

本节的大多数结果只适用于价值最大化目标，因此若无特别说明，均假设 $\lambda=0$。

### 4.1 解概念

在定义代理的行动空间和目标函数后，一个自然问题是借助均衡及其他扩展解概念理解这场博弈。若预算或 RoS 约束被违反，代理的目标值定义为 $-\infty$，所以下列全部解概念都强制所有代理满足这两类约束。

- **纳什均衡（NE）：**任何代理都不能通过改用另一种随机出价行动 $\mathbf b_i'\in\Delta(\mathbb R_+^m)$ 提高目标值。
- **纯纳什均衡（PNE）：**任何代理都不能通过改用另一种确定性出价行动 $\mathbf b_i'\in\mathbb R_+^m$ 提高目标值。
- **非支配出价（UdB，Balseiro 等，2021a）：**任何代理都不选择被支配的行动。若对其他人的每一种出价剖面 $\mathbf b_{-i}$，行动 $\mathbf b_i$ 的目标值都不低于 $\mathbf b_i'$，且至少对某个 $\mathbf b_{-i}'$ 严格更高，则 $\mathbf b_i$ 支配 $\mathbf b_i'$。$\mathrm{UdB}_i$ 是不被任何其他行动支配的代理 $i$ 行动集合。
- **UdB 内的 PNE（PNE+UdB）：**所有代理选择非支配行动，且没有代理能改用另一非支配行动提高目标值，即 $\mathbf b_i'\in\mathbb R_+^m\cap\mathrm{UdB}_i$。
- **均匀出价内的 PNE（PNE+Uni）：**所有代理选择均匀出价行动，且没有代理能改用另一均匀出价提高目标值；$\mathrm{Uni}_i=\{\alpha_i\mathbf v_i:\alpha_i\in\mathbb R_+\}$。
- **优于直接按价值出价（BtV，Deng 等，2022）：**任何代理都不能通过直接按价值出价 $\mathbf b_i'=\mathbf v_i$ 提高目标值。
- **自动出价均衡（AbE，Li 和 Tang，2024，仅用于二价拍卖）：**AbE 由每个代理的均匀出价行动和拍卖分配构成，并满足：（i）每场拍卖只有最高出价代理能得到非零分配，且所有拍卖完全分配；（ii）采用二价规则时 RoS 约束均得到满足，而且除非相应的均匀出价倍数达到上限，否则该约束必须达到紧约束。

这些解概念之间的关系可能很复杂，有时还取决于拍卖形式。例如，PNE+UdB 按定义是 PNE 的子集，而 PNE+Uni 并不是；BtV 则是纳什均衡的必要条件。本节给出多个解概念下的 PoA 结果。由于有时加入了限制可能均衡集合的额外条件，这里的 PoA 定义或许不算“标准”，但 UdB、Uni 等假设在实践中较温和，结果仍有实际价值。

### 4.2 均衡的存在性与计算复杂度

Aggarwal 等（2019）在两个温和技术假设下证明，一般多广告位真实拍卖的自动出价代理之间存在 PNE。其中一个假设本质上要求价值分布没有点质量。把恰当的平局处理规则纳入解概念即可去掉该假设；这很重要，因为大量自动出价文献研究的是离散实例，即 $v_{ij}$ 确定且 $n,m$ 有限。

Conitzer 等（2022）在预算约束竞价者环境中引入这一思路，定义二价节奏均衡（second-price pacing equilibrium，SPPE）。SPPE 由一组节奏乘数以及对同价曝光的分数分配刻画，并满足全部预算约束。他们构造一系列收敛到原始节奏博弈的平滑博弈，证明每个平滑博弈都有 PNE，且这组 PNE 收敛到原博弈的 SPPE，从而证明包括离散、不连续博弈在内的每个节奏博弈都存在 SPPE。Li 和 Tang（2024）将该定义扩展到带 RoS 约束的竞价者，提出 AbE，并用类似构造证明其存在性。

证明均衡存在的另一种方法是假设估值构成连续统，使平局成为零概率事件。这已成功用于如下情形：估值独立，或相关但具有正密度时，带预算约束的效用最大化者参加真实拍卖；以及参加一价拍卖等非真实标准拍卖（参见 Balseiro 等，2021b、2023a、2015）。

Chen 等（2023）研究预算约束竞价者节奏博弈的均衡计算复杂度，证明该问题是 PPAD-hard。Aggarwal 等（2023）进一步证明，为 RoS 约束竞价者计算 AbE 也是 PPAD-hard；Li 和 Tang（2024）证明寻找近似 AbE 同样是 PPAD-hard。

### 4.3 不同逐项拍卖下的无政府价格

自 Aggarwal 等（2019）以来，多条研究线聚焦经典拍卖形式及其变体的 PoA。许多工作考虑 $\lambda=0$ 且带 RoS 约束的情形，一部分还加入预算约束。

设 $\mathcal I$ 为全部自动出价环境实例的集合，$I\in\mathcal I$ 是某一实例；$\mathcal A$ 是 VCG、一价拍卖等拍卖形式；$E$ 是某种解概念，$E(\mathcal A,I)$ 是在形式 $\mathcal A$、实例 $I$ 下满足 $E$ 的出价剖面集合。

**定义 4.1（无政府价格）。**拍卖 $\mathcal A$ 相对于解概念 $E$ 的无政府价格为

$$
\mathrm{PoA}_E(\mathcal A)=
\sup_{I\in\mathcal I,\,\mathbf b\in E(\mathcal A,I)}
\frac{\max_{x^*}\mathrm{Lwel}(x^*)}{\mathrm{Lwel}(x^{\mathcal A}(\mathbf b))},
$$

其中 $x^{\mathcal A}$ 是拍卖形式 $\mathcal A$ 的分配函数，最大值遍历满足约束的全部可行分配 $x^*$；$x^*$ 和流动性福利都依赖实例 $I$。直观上，PoA 衡量最坏均衡相对于最优集中式分配差多少。它总不小于 1，并且越接近 1 越好。这里“均衡”泛指第 4.1 节的解概念，具体采用哪一种将在相应上下文中说明。

#### 4.3.1 基本拍卖形式：SPA、VCG、FPA 与 GSP

Aggarwal 等（2019）的结果意味着二价拍卖（SPA）中 $\mathrm{PoA}_{\mathrm{PNE+Uni}}(\mathrm{SPA})\le2$，而且该界是紧的：任意 $\varepsilon>0$ 都存在实例使 $\mathrm{PoA}_{\mathrm{PNE+UdB+Uni}}(\mathrm{SPA})\ge2-\varepsilon$。原定理其实适用于更一般的环境，其中每个代理受到多项一般约束，预算和 RoS 只是特例。解概念是 PNE 加上基于约束对偶变量的最优出价；当约束只有预算和 RoS 时，它退化为均匀出价。定义 PoA 时也相应使用广义流动性福利。

Deng 等（2021）把上界 2 推广到多广告位环境，证明 $\mathrm{PoA}_{\mathrm{PNE+Uni}}(\mathrm{VCG})\le2$。SPA 是特殊单广告位实例上的 VCG，因此该界同样是紧的。他们还把结果扩展到带某些加性提升的 VCG，第 4.3.2 节将讨论。

对于非真实拍卖，若只有 RoS 而没有预算约束，Liaw 等（2023）证明 $\mathrm{PoA}_{\mathrm{PNE}}(\mathrm{FPA})=2$；Deng 等（2022）把它推广到随机策略：

$$
2\le\mathrm{PoA}_{\mathrm{NE}}(\mathrm{FPA})\le\mathrm{PoA}_{\mathrm{BtV}}(\mathrm{FPA})\le2.
$$

当环境中同时存在 $\lambda=0$ 和 $\lambda=1$ 的代理时，Deng 等（2022）进一步证明

$$
\mathrm{PoA}_{\mathrm{NE}}(\mathrm{FPA})=1+\max_{t\in[0,1]}\frac{1-t}{1+t\ln t}\approx2.188.
$$

采用恰当保留价可改进这一结果。广义二价拍卖（GSP）是 SPA 在多广告位情形下的一种非真实推广。Deng 等（2024b）给出依赖衰减因子 $\beta_{jk}$ 的 $\mathrm{PoA}_{\mathrm{BtV}}(\mathrm{GSP})$ 上界；对所有可能实例取上确界后一般无界，即 $\mathrm{PoA}_{\mathrm{BtV}}(\mathrm{GSP})=\infty$。Deng 等（2023b）还依据折扣因子，即每场拍卖中较低广告位与最高广告位点击概率之比，给出更细致的 PoA。

#### 4.3.2 带保留价与加性提升的基本拍卖

一系列工作研究拍卖方掌握代理价值的额外信息、并用它对基本拍卖形式做简单调整时，如何改善 PoA。

Deng 等（2021）证明：在带 RoS 约束（也可能同时带预算约束）的价值最大化者位置拍卖中，对任意常数 $c>0$，若拍卖方在 VCG 中为每个代理设置等于其价值 $c$ 倍的加性提升，则 $\mathrm{PoA}_{\mathrm{PNE+Uni}}\le(c+2)/(c+1)$。该值对所有 $c>0$ 都小于 2，因而严格优于普通 VCG，并在 $c\to\infty$ 时趋近 1。

Balseiro 等（2021a）主要从三方面扩展该工作：（1）允许拍卖方关于代理价值的额外信息（即机器学习建议）只是近似值；（2）除加性提升外也研究保留价；（3）考虑一般 $\lambda\in[0,1]$ 代理共存的混合环境。若拍卖方对每个代理都有信号 $s\in[\gamma v,v)$，则带保留价或加性提升的 VCG 在 UdB 下 PoA 至多为 $2-\gamma$，同时使用二者时至多为 $2/(1+\gamma)$。他们还以略弱的保证将结果从 VCG 扩展到 GSP。Deng 等（2022）进一步把带机器学习建议的结果扩展到带保留价的一价拍卖，得到

$$
\mathrm{PoA}_{\mathrm{NE}}=
\min_{t\in[0,1]}
\frac{2-t-\gamma+(1-\gamma)t\ln t}
{1+t\ln t-\gamma t(1+\ln t)}.
$$

在存在用户成本时，Deng 等（2023b）观察到 VCG 的 PoA 可能任意差，即 $\mathrm{PoA}_{\mathrm{PNE+UdB}}(\mathrm{VCG})=\infty$；引入随拍卖变化或随代理变化的保留价，都能恢复常数 PoA。

#### 4.3.3 基本拍卖的随机化变体

Mehta（2022）率先研究自动出价环境中的随机化拍卖。其 RAND 机制由间隔参数 $\alpha$ 和交换概率 $p\le1/2$ 定义：最高出价与第二高出价之差至少为 $\alpha$ 时，最高出价者获胜；否则最高出价者以概率 $p$ 获胜，剩余概率由第二高出价者获胜。支付按 Myerson 支付规则计算。在两名竞价者时，某个 $\alpha\ge1$ 与 $p$ 的选择可使 PoA 约为 1.9；作为比较，即使只有两名竞价者，Aggarwal 等（2019）的例子中 SPA 的 PoA 仍为 2。

Liaw 等（2023）随后研究同时具随机性和非真实性的机制，即支付不一定遵循 Myerson 规则。他们提出随机化一价拍卖（rFPA）：分配函数是 RAND 的推广，但每位获胜者支付自己的出价。适当选择参数 $\alpha$ 可把 PoA 进一步降至 1.8。由于拍卖不再真实，均匀出价不再是最佳响应，分析必须覆盖全部可能出价策略；这是该工作与 Aggarwal 等（2019）、Mehta（2022）的关键差别。

对任意固定竞价者数量 $n$，设计 PoA 严格小于 2 的随机机制仍是开放问题；更困难的问题是精确计算 PoA 关于 $n$ 的函数。这里假设拍卖只接收出价，对价值没有任何先验信息。Myerson 支付规则具体为：固定竞价者 $i$，若其出价为 $b_i$、其他出价为 $b_{-i}$，分配为 $x_i(b_i,b_{-i})$，则支付为

$$
b_ix_i(b_i,b_{-i})-\int_0^{b_i}x_i(t,b_{-i})\,dt.
$$

#### 4.3.4 存在预算约束时

Liaw 等（2024）研究同时带预算和 RoS 约束的自动出价环境。他们先证明最优确定性分配与最优随机分配之间的差距为 $n$；随后定义整数 PoA（I-PoA），即在定义 4.1 上增加 $x_{ij}^*\in\{0,1\}$ 的约束。他们证明 FPA 的 PoA 为 $n$；若作一个温和假设，即每名竞价者对任意查询的价值不超过其总预算，则降为 2。有趣的是，无论只有 RoS 约束，还是同时有预算和 RoS 约束，FPA 的 I-PoA 都是 2。这意味着在 RoS 约束上增加预算约束并不会恶化 I-PoA。

均匀出价在真实拍卖中接近最优（Aggarwal 等，2019），并在带 RoS 约束的 FPA 中达到最优 PoA 1（Deng 等，2021）。然而 Liaw 等（2024）证明，均匀出价 FPA 的 I-PoA 为 $n$，反而差于非均匀出价的 I-PoA 2。原因是竞价者可能陷入两难：要么一个查询也赢不到，要么对所有查询统一抬价就会违反预算。均匀出价却能改善 rFPA 的 PoA，因为竞价者可以平滑提高出价、获得更多分数价值，从而避开确定性拍卖的坏情形。作者最终提出一种“准比例”FPA，在同时带预算和 RoS 约束时达到 PoA 2。

### 4.4 出价动态

即使某些条件下均衡存在，出价代理依照自身算法运行最终是否会收敛到均衡，仍不清楚。Borgs 等（2007）研究带预算约束的代理采用均匀出价参加二价和一价拍卖的动态，证明出价受到随机扰动时一价拍卖收敛，并以数值方法探索二价拍卖动态。Balseiro 和 Gur（2019）研究带预算约束的效用最大化者参加二价拍卖，证明当竞价者预期支出满足强单调性条件时，动态收敛到唯一均衡。

Paes Leme 等（2024）表明，即使出价算法很简单，自动出价系统也可能出现复杂行为。两名竞价者的某个例子存在双稳态，即有两个稳定均衡，最终收敛到哪一个取决于乘数初始配置。三名竞价者时可能存在稳定周期轨道，这意味着某些初始条件下，即使均衡存在，系统也永不收敛。他们还证明自动出价系统能够模拟线性动力系统和逻辑布尔门。

Liu 和 Shen（2023）研究二价拍卖中，对手采用固定策略时的最优响应出价。所有代理都在预算和 RoS 约束下最大化效用；当所有代理采用所提出的响应策略时，他们给出出价动态收敛到均衡的一个充分条件。

Gaitonde 等（2023）开创的研究线考察出价代理同时采用学习算法时的市场效率。当所有自动出价者采用式（9）的梯度算法时，所获流动性福利至少是最优值的一半。值得注意的是，这一结论既不要求均衡存在，也不要求动态收敛。他们研究带预算约束、估值随机的效用最大化者参加二价拍卖，以及竞价者限于均匀出价时参加一价拍卖等其他形式。Lucier 等（2024）对同时带预算和 RoS 约束的价值最大化者证明了类似的 PoA 2 保证。

Fikioris 和 Tardos（2023）研究估值为对抗输入时，带预算约束的价值最大化者的效率。若每个代理的算法相对于最佳均匀出价策略都保证竞争比 $\gamma\ge1$，则流动性福利的 PoA 为 $\gamma+1/2+O(\gamma^{-1})$。其突出特点是允许各代理采用不同算法；当 $\gamma=1$ 时，分析得到 PoA 2.41。

## 5 拍卖设计

给定问题（Bidding）所定义的出价代理行为，一个自然问题是：什么拍卖是高效或最优的？第 4 节表明，大多数常见拍卖机制只能以至少 1.8 的常数近似效率。本节介绍代理遵循（Bidding）优化问题时，最优拍卖设计的近期研究。

### 5.1 贝叶斯拍卖设计

本节聚焦第 2.3 节的单场贝叶斯拍卖模型；该模型足够一般，能够涵盖离散的 $m$ 场拍卖模型。通常每个代理 $i$ 有三类私有信息：（i）价值 $v_i$；（ii）预算 $B_i$；（iii）RoS 目标 $\tau_i$。表 2 按这些信息是私有还是公开，以及混合参数 $\lambda$ 的取值，对近期工作进行分类。

自动出价拍卖设计文献的一个鲜明特点是：与机制设计通常把估值视为私有信息不同，这里经常假设估值公开。其依据是，广告主越来越依赖广告平台开发的机器学习算法来预测点击和转化。

#### 5.1.1 只有 RoS 约束

Golrezaei 等（2021）研究带 ROI 约束的效用最大化代理（$\lambda=1$）的收入最优拍卖；ROI 约束可等价写成 RoS 约束。他们通过实证发现，在线广告市场中的一些买方确实表现得像受到这种约束。在代理具有相同 RoS 目标的对称环境中，最优拍卖随 RoS 目标不同而是下列之一：（i）带 Myerson 保留价的二价拍卖；（ii）降低保留价的二价拍卖；（iii）无保留价、但带参与补贴的二价拍卖。在一般非对称环境中，最优拍卖更复杂，可以用修正后的虚拟价值解释。

**表 2：按价值、RoS 目标、预算的信息结构以及出价代理目标类型（由 $\lambda$ 参数化）分类的相关工作。**

| 价值 $v_i$ | RoS 目标 $\tau_i$ | 预算 $B_i$ | $\lambda$ | 文献 |
|---|---|---|---|---|
| 私有 | 公开 | $B_i=\infty$ | $\lambda=1$ | Golrezaei 等（2021） |
| 公开 | 私有 | $B_i=\infty$ | $\lambda=0$ 或 $1$ | Balseiro 等（2021c） |
| 私有 | 公开 | $B_i=\infty$ | $\lambda=0$ 或 $1$ | Balseiro 等（2021c） |
| 私有 | 公开 | $B_i=\infty$ | $\lambda\in(0,1)$，事后 RoS | Lv 等（2023a） |
| 私有 | 私有 | $B_i=\infty$ | $\lambda=0$，确定性 | Balseiro 等（2024） |
| 私有 | 公开 | 公开 | $\lambda=1$ | Goel 等（2014） |
| 公开 | 私有 | 公开 | $\lambda=0$ | Balseiro 等（2022） |
| 公开 | 私有 | 私有 | $\lambda=0$ | Xing 等（2023） |

Balseiro 等（2021c）在不同价值与 RoS 目标信息结构下，研究价值最大化（$\lambda=0$）或效用最大化（$\lambda=1$）代理的收入最优机制。价值最大化时，只要代理价值或 RoS 目标中有一项公开，他们就能构造达到第一最佳的最优机制，即达到所有代理类型都公开时的最优分配；价值和 RoS 目标都私有时，一般做不到。效用最大化时，只要二者之一公开，也能构造相应最优机制，但仍无法达到第一最佳。

Lv 等（2023a）考虑具有中间目标 $\lambda\in(0,1)$ 的出价代理，要求 RoS 约束事后而非事前满足；代理价值私有、RoS 目标公开。他们完整刻画了占优策略激励相容：（i）分配规则单调；（ii）给定任意单调分配，都有唯一支付规则。这可视为 Myerson 引理的推广，但支付规则与分配规则之间遵循不同关系。在某一正则条件（边际收入递减）下，他们得到单一竞价者（$n=1$）时的最优拍卖。

Balseiro 等（2024）证明：单一价值最大化代理（$n=1,\lambda=0$）的价值和 RoS 目标都为私有信息时，带确定性分配的收入最优机制可实现为两部收费，即购买物品支付一个固定价格，不购买则获得固定补贴。该最优结构的一个重要含义是，无需筛选代理的 RoS 目标。

#### 5.1.2 同时有 RoS 与预算约束

Goel 等（2014）提出同时涵盖预算与 RoS 约束的广义可接受集合。它可以写成 $p_i\le\alpha_i(x_i)$，其中 $\alpha_i$ 是递增函数：常数函数表示标准预算约束；关于 $x_i$ 的线性函数表示 RoS 约束；取二者最小值则同时表示两项约束。在这种模型中，他们研究效用最大化代理（$\lambda=1$）的拍卖设计，构造了一种激励相容、个体理性且帕累托有效的 Ausubel（2004）紧缩拍卖。

Balseiro 等（2022）在 RoS 之外加入预算约束，考虑价值最大化代理（$\lambda=0$）：价值与预算公开，RoS 目标私有。他们得到一般情况下 $n=1$、$n=2$ 的收入最优机制，以及特殊情况下 $n\ge3$ 的最优机制。该机制按照截断至阈值的 RoS 报告实施有效分配，而阈值取决于其他人的报告。

Xing 等（2023）聚焦价值最大化代理（$\lambda=0$）、价值公开但 RoS 目标和预算均私有的环境。他们给出任何能够导出真实拍卖的分配规则所需的充要条件，从而把设计空间缩小到满足这些条件的规则，并据此提出一族简单真实拍卖。尽管这些拍卖不一定最优，该刻画仍是研究“公共价值、私有预算与 RoS”环境的重要进展。

### 5.2 借助机器学习建议的拍卖设计

在在线广告中，拍卖方可通过各种机器学习技术获得竞价者价值的额外信息，即机器学习建议。在贝叶斯设置中，这类信息可以像第 5.1 节那样建模为先验。

另一条路线由 Balseiro 等（2021a）和 Deng 等（2022、2021）采用：不假设先验，而把机器学习建议建模为每个竞价者的近似信号 $s\in[\gamma v,v)$。他们证明，在 VCG 和 FPA 中把建议用作保留价或加性提升，可显著改善福利效率（详见第 4.3.2 节）。把建议用作保留价时，Deng 等（2024a）为广告主给出个体福利下界；该下界随广告主的均匀出价乘数、建议质量，以及相对于竞争者的市场份额而增加。结合 Balseiro 等（2021a）的结果，个性化保留价形式的机器学习建议能同时改善总体福利和个体福利，实现“两全其美”。

### 5.3 相互依赖的拍卖

Lu 等（2023）考虑一种与第 2 节略有不同的非贝叶斯模型：单场拍卖 $j$ 的分配和支付取决于所有拍卖上的出价 $\{\mathbf b_i\}_{i=1}^n$。各拍卖的分配与支付不再相互独立，而是彼此依赖。他们研究如何为价值最大化代理（$\lambda=0$）构造相互依赖的拍卖，使其相对于离线最优基准（不受激励约束）具有良好竞争比，并针对不同组合给出竞争比上界或下界：信息结构（完全私有或部分私有）、代理需求类型（单物品、多物品单位需求、多物品可加需求），以及物品是否可分。

### 5.4 使用另一种 RoS 约束的拍卖

Wilkens 等（2017、2016）开创了一条研究线，使用另一种 RoS 定义：约束分别在每场拍卖 $j$ 上执行，而不是对全部 $m$ 场拍卖汇总。对每个代理 $i$，定义为

$$
x_{ij}v_{ij}\ge\tau_ip_{ij},\qquad\forall j\in[m]. \tag{RoS'}
$$

在定义（RoS'）下，GSP 对出价代理激励相容；普通聚合 RoS 约束下一般并非如此。

Lv 等（2023b）研究同时存在效用最大化者和价值最大化者时，采用（RoS'）的机制设计问题。当目标类型公开时，所有代理都可以使用同一种有效分配规则（出价越高，广告位越靠前），并分别对效用最大化者采用 VCG 支付、对价值最大化者采用 GSP 支付。当目标类型私有时，他们提出一种新机制，使每个代理的支付取决于所分配广告位，却不取决于目标类型；该机制在流动性福利意义下达到 2-近似。

## 6 新兴主题

本节讨论超出出价算法、均衡与 PoA 分析、最优拍卖设计之外的一些新兴研究主题。

### 6.1 使用自动出价的广告主效用函数

此前讨论聚焦出价代理与平台（拍卖方）之间的互动，并把广告主输入视为固定。要完整理解拍卖形式的影响，还必须建模广告主如何反应。用博弈论语言说，大多数自动出价研究只关注出价代理子博弈，忽略了多阶段博弈：广告主先提交输入，之后才进入出价代理作出决策、产生分配和支付的子博弈。

广告主决策建模的关键问题是：广告主究竟最大化效用、最大化价值，还是追求其他目标？传统拍卖设计假设效用最大化，但目标导向出价策略的兴起对此提出挑战。效用最大化者为什么会使用价值最大化出价代理？反过来，若广告主目标是在约束下最大化价值，又是什么激励决定他们向代理提交怎样的输入？

对第一个问题，一种支持现实中偏好价值最大化代理的非正式解释是委托-代理模型（Bichler 和 Paulsen，2018；Fadaei 和 Bichler，2017）。每个广告主都有目标略不一致的决策部门（委托人）和执行部门（代理人）。为降低风险并保证表现，委托人常为执行部门设定带明确约束的价值最大化目标。

Perlroth 和 Mehta（2023）证明，当平台不能承诺遵守公布的拍卖规则时，效用最大化广告主更愿意通过目标导向代理而非边际导向代理出价。“不能承诺”指平台可在出价提交后重新调整拍卖规则，例如依据已提交的出价改变保留价。由于缺乏承诺，使用边际代理的广告主会极为激进地压低出价；若平台强制只能使用边际代理（例如取消目标导向自动出价选项），平台收入反而低于广告主使用目标导向代理时。

Bergemann 等（2023）研究利润最大化广告主使用自动出价系统、且缺少自动出价代理或平台掌握的用户数据时，对福利和定价的影响。与广告主直接逐场拍卖出价、掌握全部用户数据的情形相比，自动出价系统会在分配效率和消费者剩余两方面，对平台之外的外部广告渠道造成负外部性。

若广告主目标本身与价值最大化一致，Alimohammadi 等（2023）研究哪些拍卖具备自动出价激励相容性（AIC）：具有目标偏好或预算偏好的广告主，在什么拍卖下愿意把真实约束作为自动出价代理的输入？他们证明二价拍卖在目标和预算两种情形下都不具 AIC。一价拍卖中，若代理限于均匀策略，拍卖具 AIC；若也允许非均匀策略，则不具 AIC。Feng 等（2024）进一步研究预算约束由广告主策略性选择时，一价拍卖与预算约束自动出价者博弈的 PoA，并证明其为常数。

另一条文献研究多渠道拍卖：价值最大化广告主如何策略性地向多个自动出价代理提交输入，而每个代理代表广告主在一个特定渠道出价。下一节介绍其中最重要的结果。

### 6.2 多渠道

实践中，广告主可能同时从多个广告渠道采购曝光。这既可能是在同一平台的多个渠道间优化广告活动，例如 Google Ads 的 YouTube、展示广告、搜索、Discover、Gmail 与地图库存，也可能横跨 Google、Meta、Microsoft 等不同平台。当价值最大化广告主受到全局 RoS 与预算约束时，全局约束把各渠道的出价问题连在一起，也相应把拍卖设计问题连在一起，因此两个问题都远非平凡。以下分别从广告主跨渠道出价与渠道拍卖设计两个视角介绍近期研究。

#### 6.2.1 多渠道出价

Deng 等（2023a）研究多渠道出价：广告主在全部渠道上满足聚合 RoS 与预算约束，同时最大化总转化。广告主在每个渠道只有两个可用杠杆——设置渠道预算和渠道目标 RoS。他们把两种杠杆分别与广告主能逐曝光直接出价的全局最优比较，发现：若只优化各渠道 RoS，总转化可能比全局最优任意差；只使用渠道预算却能达到全局最优。在老虎机反馈下，他们还给出高效低遗憾学习算法，产生的各渠道预算可使转化量近似全局最优。

Susan 等（2023）针对渠道拍卖规则在预算约束下可能激励相容、也可能不相容的情形，给出多渠道出价策略。Aggarwal 等（2024b）刻画连续查询模型中的最优出价，其中每个查询的规模无穷小。他们证明，广告主的出价问题等价于寻找各渠道的均匀出价，使广告主在每个渠道的边际 CPA 相同。

#### 6.2.2 多渠道拍卖设计

Aggarwal 等（2023）率先研究多渠道自动出价拍卖设计，重点考虑一个平台拥有多个内部广告渠道的情形，例如 Google 的搜索、Play 与 YouTube，或 Meta 的 Instagram、Facebook 与 Messenger。他们允许广告生态中存在带全局 RoS 或预算约束的广告主，也允许利润最大化广告主，但要求渠道使用带保留价的 SPA 销售库存。研究比较每个渠道独立优化保留价（局部优化）与平台跨渠道采用全局保留价策略（全局优化）对收入的影响。

他们考虑两种模型：渠道可自由设置保留价；或渠道必须遵守发布商设定的底价。第一种模型中，局部优化造成的福利和收入损失由广告主输入的某个函数界定，与渠道数和竞价者数无关。第二种模型中，局部优化收入可能比全局优化任意小。

Aggarwal 等（2024b）研究多个平台（每个平台拥有一个渠道）竞争向同一批广告主销售库存时的拍卖设计。价值最大化广告主受到跨渠道 RoS 约束，并策略性地向各渠道代理报告目标 ROI；代理代表广告主在渠道拍卖中均匀出价。每个平台在一价与二价拍卖之间选择，以最大化自身收入。

结果表明，竞争是收入最大化平台设计拍卖时的关键因素。没有竞争时，一价拍卖在收入和福利上都最优（Deng 等，2021），但多渠道环境不再如此。对于两个竞争平台，他们证明存在很大一类广告主估值，使平台采用二价而非一价拍卖成为占优策略。他们还指出影响平台选择拍卖形式的关键因素：（i）广告主对价格变化的敏感度，即拍卖改变时所报告目标的变化幅度；（ii）广告主之间的竞争强度；（iii）二价拍卖相对于一价拍卖的效率损失。

### 6.3 实证研究

前文从多方面讨论了自动出价拍卖的理论认识。然而，不同拍卖形式的表现通常以 PoA 分析，本质上关注最坏情形的福利；真实实例的均衡福利可能好得多。作为理论分析的补充，Deng 等（2024c）使用合成数据集，实证研究广告主采用不同出价算法时 VCG、FPA 与 GSP 在自动出价环境中的表现。

**非均匀出价缩放。**Aggarwal 等（2019）证明，对准线性效用最大化者真实的拍卖中，均匀出价缩放是价值最大化者的最优策略，即竞价者价值为 $v$ 时总以统一缩放因子 $\kappa$ 出价 $\kappa v$。因此每个代理只需优化一个缩放因子。反之，在对准线性效用最大化者不真实的拍卖中，如 FPA 与 GSP，均匀缩放可能是次优策略；针对不同拍卖使用不同缩放因子的非均匀缩放，可能大幅改善出价表现。

**合成数据集与实验设置。**为模拟实际广告拍卖的数据结构，Deng 等（2024c）从多维高斯分布随机抽取查询特征和竞价者特征，并从由两类特征参数化的对数正态分布中抽取竞价者价值。为模拟非均匀缩放，他们按照多层层状结构把查询划分为不同类别。每个竞价者为不同查询簇选择不同出价乘数，并在每轮通过基于梯度下降的算法更新这些乘数。

**实证结果。**竞价者只采用均匀出价缩放时，无论福利还是利润，均观察到 FPA > GSP > VCG，这与一价拍卖具有更好福利和利润的理论发现一致（Deng 等，2021）。允许非均匀缩放后，FPA > GSP > VCG 的关系仍成立。

不同程度的非均匀缩放对不同拍卖形式呈现不同趋势；程度越高，使用不同乘数的查询簇越多。对 FPA，非均匀程度升高时利润与福利均下降；对 GSP，利润上升但福利下降；对 VCG，切换非均匀程度对福利和利润都没有影响。

## 7 结论

本综述覆盖了在线广告生态中自动出价近期研究的很大一部分。我们介绍了在 RoS 与预算约束下，真实及非真实拍卖的出价算法；讨论均衡存在性、不同解概念下的 PoA，以及若干出价动态的收敛性质；总结不同信息结构与不同基准下收入最优拍卖设计的近期进展；最后讨论广告主决策的作用、多渠道应用，以及理论结果与实证结果的比较等新兴主题。希望本综述能为希望了解这一快速演进领域最新进展的业界实践者和学术研究者提供有价值的资源。

## 脚注与补充说明

1. 关于广告交易平台采用一价拍卖，原文列出 [Google Ad Manager 说明](https://www.blog.google/products/admanager/rolling-out-first-price-auctions-google-ad-manager-partner) 与 [MoPub 说明](https://www.mopub.com/en/blog/first-price-auction)。
2. Myerson 支付规则的完整表达式已保留在第 4.3.3 节。
3. 只有一场拍卖（$m=1$）且约束为事后约束时，聚合 RoS 与逐场 RoS' 等价。
4. 单个渠道使用真实拍卖时，均匀出价是最优的；一价拍卖中一般并非如此。相关多渠道研究采用均匀出价，是为了刻画系统可能施加的现实限制。

## 参考文献

<div class="editor-note">以下完整保留原文 66 条书目。中文题名用于阅读，括号内英文题名与出版信息用于准确检索。</div>

<ol class="references">
<li><strong>带约束的自动出价。</strong> Aggarwal, G., Badanidiyuru, A., and Mehta, A. (2019). <span lang="en">Autobidding with constraints.</span> WINE 2019, 17-30. Springer.</li>
<li><strong>带预算与 ROI 约束的非真实拍卖无遗憾算法。</strong> Aggarwal, G., Fikioris, G., and Zhao, M. (2024a). <span lang="en">No-regret algorithms in non-truthful auctions with budget and ROI constraints.</span> arXiv:2404.09832.</li>
<li><strong>自动出价世界中的平台竞争。</strong> Aggarwal, G., Perlroth, A., Schvartzman, A., and Zhao, M. (2024b). <span lang="en">Platform competition in the autobidding world.</span> arXiv:2405.02699.</li>
<li><strong>自动出价世界中的多渠道拍卖设计。</strong> Aggarwal, G., Perlroth, A., and Zhao, J. (2023). <span lang="en">Multi-channel auction design in the autobidding world.</span> EC '23.</li>
<li><strong>带预算约束的重复一价拍卖无遗憾学习。</strong> Ai, R., Wang, C., Li, C., Zhang, J., Huang, W., and Deng, X. (2022). <span lang="en">No-regret learning in repeated first-price auctions with budget constraints.</span> arXiv:2205.14572.</li>
<li><strong>自动出价世界中的激励相容性。</strong> Alimohammadi, Y., Mehta, A., and Perlroth, A. (2023). <span lang="en">Incentive compatibility in the auto-bidding world.</span> EC '23.</li>
<li><strong>多物品高效升价拍卖。</strong> Ausubel, L. M. (2004). <span lang="en">An efficient ascending-bid auction for multiple objects.</span> American Economic Review 94(5), 1452-1475.</li>
<li><strong>资源约束型上下文老虎机。</strong> Badanidiyuru, A., Langford, J., and Slivkins, A. (2014). <span lang="en">Resourceful contextual bandits.</span> COLT, 1109-1134.</li>
<li><strong>自动出价世界中的稳健拍卖设计。</strong> Balseiro, S., Deng, Y., Mao, J., Mirrokni, V., and Zuo, S. (2021a). <span lang="en">Robust auction design in the auto-bidding world.</span> NeurIPS 34, 17777-17788.</li>
<li><strong>价值最大化者的最优机制：筛选目标的徒劳。</strong> Balseiro, S., Deng, Y., Mao, J., Mirrokni, V., and Zuo, S. (2024). <span lang="en">Optimal mechanisms for a value maximizer: The futility of screening targets.</span> EC 2024.</li>
<li><strong>重复拍卖中的预算管理策略。</strong> Balseiro, S., Kim, A., Mahdian, M., and Mirrokni, V. (2021b). <span lang="en">Budget-management strategies in repeated auctions.</span> Operations Research 69(3), 859-876.</li>
<li><strong>带预算的上下文标准拍卖：收入等价与效率保证。</strong> Balseiro, S., Kroer, C., and Kumar, R. (2023a). <span lang="en">Contextual standard auctions with budgets: Revenue equivalence and efficiency guarantees.</span> Management Science 69(11), 6837-6854.</li>
<li><strong>广告交易平台中带预算的重复拍卖：近似与设计。</strong> Balseiro, S. R., Besbes, O., and Weintraub, G. Y. (2015). <span lang="en">Repeated auctions with budgets in ad exchanges: Approximations and design.</span> Management Science 61(4), 864-884.</li>
<li><strong>支出与广告支出回报约束的联合反馈回路。</strong> Balseiro, S. R., Bhawalkar, K., Feng, Z., Lu, H., Mirrokni, V., Sivan, B., and Wang, D. (2023b). <span lang="en">Joint feedback loop for spend and return-on-spend constraints.</span> arXiv:2302.08530.</li>
<li><strong>通过目标截断为带预算约束的价值最大化者设计最优机制。</strong> Balseiro, S. R., Deng, Y., Mao, J., Mirrokni, V., and Zuo, S. (2022). <span lang="en">Optimal mechanisms for value maximizers with budget constraints via target clipping.</span> EC 2022.</li>
<li><strong>自动出价拍卖全景：价值最大化与效用最大化。</strong> Balseiro, S. R., Deng, Y., Mao, J., Mirrokni, V. S., and Zuo, S. (2021c). <span lang="en">The landscape of auto-bidding auctions: Value versus utility maximization.</span> EC 2021.</li>
<li><strong>带预算重复拍卖中的学习：遗憾最小化与均衡。</strong> Balseiro, S. R. and Gur, Y. (2019). <span lang="en">Learning in repeated auctions with budgets: Regret minimization and equilibrium.</span> Management Science 65(9), 3952-3968.</li>
<li><strong>多世界之最：在线分配问题的对偶镜像下降。</strong> Balseiro, S. R., Lu, H., and Mirrokni, V. (2023c). <span lang="en">The best of many worlds: Dual mirror descent for online allocation problems.</span> Operations Research 71(1), 101-119.</li>
<li><strong>数字广告的托管广告活动与数据增强拍卖。</strong> Bergemann, D., Bonatti, A., and Wu, N. (2023). <span lang="en">Managed campaigns and data-augmented auctions for digital advertising.</span> EC '23.</li>
<li><strong>多单位拍卖中出价企业的委托-代理模型。</strong> Bichler, M. and Paulsen, P. (2018). <span lang="en">A principal-agent model of bidding firms in multi-unit auctions.</span> Games and Economic Behavior 111, 20-40.</li>
<li><strong>在线广告拍卖中的出价优化动态。</strong> Borgs, C., Chayes, J., Immorlica, N., Jain, K., Etesami, O., and Mahdian, M. (2007). <span lang="en">Dynamics of bid optimization in online advertisement auctions.</span> WWW, 531-540.</li>
<li><strong>带背包约束的在线学习：两全其美。</strong> Castiglioni, M., Celli, A., and Kroer, C. (2022). <span lang="en">Online learning with knapsacks: The best of both worlds.</span> ICML, 2767-2783.</li>
<li><strong>通过弱自适应实现预算与 ROI 约束下的在线学习。</strong> Castiglioni, M., Celli, A., and Kroer, C. (2024). <span lang="en">Online learning under budget and ROI constraints via weak adaptivity.</span> ICML 2024.</li>
<li><strong>二价拍卖节奏控制的复杂度。</strong> Chen, X., Kroer, C., and Kumar, R. (2023). <span lang="en">The complexity of pacing for second-price auctions.</span> Mathematics of Operations Research.</li>
<li><strong>拍卖市场中的乘法节奏均衡。</strong> Conitzer, V., Kroer, C., Sodomka, E., and Stier-Moses, N. E. (2022). <span lang="en">Multiplicative pacing equilibria in auction markets.</span> Operations Research 70(2), 963-989.</li>
<li><strong>带预算和 ROI 约束的多渠道自动出价。</strong> Deng, Y., Golrezaei, N., Jaillet, P., Liang, J. C. N., and Mirrokni, V. (2023a). <span lang="en">Multi-channel autobidding with budget and ROI constraints.</span> ICML.</li>
<li><strong>带机器学习建议的自动出价世界中的个体福利保证。</strong> Deng, Y., Golrezaei, N., Jaillet, P., Liang, J. C. N., and Mirrokni, V. (2024a). <span lang="en">Individual welfare guarantees in the autobidding world with machine-learned advice.</span> WWW 2024, 267-275.</li>
<li><strong>面向价值最大化者的广义二价拍卖效率。</strong> Deng, Y., Mahdian, M., Mao, J., Mirrokni, V., Zhang, H., and Zuo, S. (2024b). <span lang="en">Efficiency of the generalized second-price auction for value maximizers.</span> WWW 2024, 46-56.</li>
<li><strong>不同拍卖的非均匀出价缩放与均衡：实证研究。</strong> Deng, Y., Mao, J., Mirrokni, V., Teng, Y., and Zuo, S. (2024c). <span lang="en">Non-uniform bid-scaling and equilibria for different auctions: An empirical study.</span> WWW 2024, 256-266.</li>
<li><strong>自动出价世界中一价拍卖的效率。</strong> Deng, Y., Mao, J., Mirrokni, V., Zhang, H., and Zuo, S. (2022). <span lang="en">Efficiency of the first-price auction in the autobidding world.</span> arXiv:2208.10650.</li>
<li><strong>存在用户成本时的自动出价拍卖。</strong> Deng, Y., Mao, J., Mirrokni, V., Zhang, H., and Zuo, S. (2023b). <span lang="en">Autobidding auctions in the presence of user costs.</span> WWW 2023, 3428-3435.</li>
<li><strong>迈向自动出价世界中的高效拍卖。</strong> Deng, Y., Mao, J., Mirrokni, V., and Zuo, S. (2021). <span lang="en">Towards efficient auctions in an auto-bidding world.</span> WWW 2021, 3965-3973.</li>
<li><strong>带预算拍卖中的效率保证。</strong> Dobzinski, S. and Leme, R. P. (2014). <span lang="en">Efficiency guarantees in auctions with budgets.</span> ICALP, 392-404.</li>
<li><strong>价值最大化竞价者下的真实性：组合市场近似的极限。</strong> Fadaei, S. and Bichler, M. (2017). <span lang="en">Truthfulness with value-maximizing bidders: On the limits of approximation in combinatorial markets.</span> European Journal of Operational Research 260(2), 767-777.</li>
<li><strong>竞争性自动出价世界中的策略预算选择。</strong> Feng, Y., Lucier, B., and Slivkins, A. (2024). <span lang="en">Strategic budget selection in a competitive autobidding world.</span> STOC, 213-224.</li>
<li><strong>面向广告支出回报约束广告主的在线出价算法。</strong> Feng, Z., Padmanabhan, S., and Wang, D. (2023). <span lang="en">Online bidding algorithms for return-on-spend constrained advertisers.</span> WWW 2023, 3550-3560.</li>
<li><strong>顺序预算拍卖中无遗憾学习的流动性福利保证。</strong> Fikioris, G. and Tardos, É. (2023). <span lang="en">Liquid welfare guarantees for no-regret learning in sequential budgeted auctions.</span> EC, 678-698.</li>
<li><strong>重复拍卖中的预算节奏：无需收敛的遗憾与效率。</strong> Gaitonde, J., Li, Y., Light, B., Lucier, B., and Slivkins, A. (2023). <span lang="en">Budget pacing in repeated auctions: Regret and efficiency without convergence.</span> ITCS.</li>
<li><strong>超越硬预算约束的紧缩拍卖。</strong> Goel, G., Mirrokni, V., and Paes Leme, R. (2014). <span lang="en">Clinching auctions beyond hard budget constraints.</span> EC, 167-184.</li>
<li><strong>面向 ROI 约束买方的拍卖设计。</strong> Golrezaei, N., Lobel, I., and Paes Leme, R. (2021). <span lang="en">Auction design for ROI-constrained buyers.</span> WWW 2021, 3941-3952.</li>
<li><strong>重复一价拍卖中的最优无遗憾学习。</strong> Han, Y., Zhou, Z., and Weissman, T. (2024). <span lang="en">Optimal no-regret learning in repeated first-price auctions.</span> Operations Research.</li>
<li><strong>Facebook 广告点击预测的实践经验。</strong> He, X. et al. (2014). <span lang="en">Practical lessons from predicting clicks on ads at Facebook.</span> ADKDD, 1-9.</li>
<li><strong>带背包约束的对抗老虎机。</strong> Immorlica, N., Sankararaman, K., Schapire, R., and Slivkins, A. (2022). <span lang="en">Adversarial bandits with knapsacks.</span> Journal of the ACM 69(6), 1-47.</li>
<li><strong>用于点击率预测的域感知因子分解机。</strong> Juan, Y., Zhuang, Y., Chin, W.-S., and Lin, C.-J. (2016). <span lang="en">Field-aware factorization machines for CTR prediction.</span> RecSys, 43-50.</li>
<li><strong>自动出价中单轮激励相容性的脆弱性：ROI 约束在线广告市场的理论与证据。</strong> Li, J. and Tang, P. (2024). <span lang="en">Vulnerabilities of single-round incentive compatibility in auto-bidding.</span> IJCAI-24.</li>
<li><strong>非平稳自动出价世界中的在线广告采购。</strong> Liang, J. C. N., Lu, H., and Zhou, B. (2023). <span lang="en">Online ad procurement in non-stationary autobidding worlds.</span> NeurIPS.</li>
<li><strong>自动出价中非真实拍卖的效率：随机化的力量。</strong> Liaw, C., Mehta, A., and Perlroth, A. (2023). <span lang="en">Efficiency of non-truthful auctions in auto-bidding: The power of randomization.</span> WWW '23, 3561-3571.</li>
<li><strong>带预算约束的自动出价中非真实拍卖的效率。</strong> Liaw, C., Mehta, A., and Zhu, W. (2024). <span lang="en">Efficiency of non-truthful auctions in auto-bidding with budget constraints.</span> WWW '24.</li>
<li><strong>面向预算和 ROI 约束买方的自动出价。</strong> Liu, X. and Shen, W. (2023). <span lang="en">Auto-bidding with budget and ROI constrained buyers.</span> IJCAI 2023.</li>
<li><strong>面向带预算与广告支出回报约束的价值最大化者的拍卖设计。</strong> Lu, P., Xu, C., and Zhang, R. (2023). <span lang="en">Auction design for value maximizers with budget and return-on-spend constraints.</span> WINE 2023.</li>
<li><strong>在线展示广告转化率预测的实用框架。</strong> Lu, Q., Pan, S., Wang, L., Pan, J., Wan, F., and Yang, H. (2017). <span lang="en">A practical framework of conversion rate prediction for online display advertising.</span> ADKDD'17.</li>
<li><strong>带预算和 ROI 约束的自动出价者：效率、遗憾与节奏动态。</strong> Lucier, B., Pattathil, S., Slivkins, A., and Zhang, M. (2024). <span lang="en">Autobidders with budget and ROI constraints: Efficiency, regret, and pacing dynamics.</span> COLT, 3642-3643.</li>
<li><strong>面向事后 ROI 约束竞价者的拍卖设计。</strong> Lv, H., Bei, X., Zheng, Z., and Wu, F. (2023a). <span lang="en">Auction design for bidders with ex post ROI constraints.</span> WINE 2023.</li>
<li><strong>效用最大化者还是价值最大化者：在线广告混合竞价者的机制设计。</strong> Lv, H. et al. (2023b). <span lang="en">Utility maximizer or value maximizer: Mechanism design for mixed bidders in online advertising.</span> AAAI'23.</li>
<li><strong>广告点击预测：来自一线的观察。</strong> McMahan, H. B. et al. (2013). <span lang="en">Ad click prediction: A view from the trenches.</span> KDD, 1222-1230.</li>
<li><strong>自动出价环境中的拍卖设计：随机化把效率提升到 VCG 之上。</strong> Mehta, A. (2022). <span lang="en">Auction design in an auto-bidding setting: Randomization improves efficiency beyond VCG.</span> WWW 2022, 173-181.</li>
<li><strong>最优拍卖设计。</strong> Myerson, R. B. (1981). <span lang="en">Optimal auction design.</span> Mathematics of Operations Research 6(1), 58-73.</li>
<li><strong>自动出价系统中的复杂动态。</strong> Paes Leme, R., Piliouras, G., Schneider, J., Spendlove, K., and Zuo, S. (2024). <span lang="en">Complex dynamics in autobidding systems.</span> EC 2024.</li>
<li><strong>自动出价世界中无法承诺的拍卖。</strong> Perlroth, A. and Mehta, A. (2023). <span lang="en">Auctions without commitment in the auto-bidding world.</span> WWW '23, 3478-3488.</li>
<li><strong>非激励相容拍卖广告市场中的多平台预算管理。</strong> Susan, F., Golrezaei, N., and Schrijvers, O. (2023). <span lang="en">Multi-platform budget management in ad markets with non-IC auctions.</span> arXiv:2306.07352.</li>
<li><strong>带预算的重复一价拍卖出价学习。</strong> Wang, Q., Yang, Z., Deng, X., and Kong, Y. (2023). <span lang="en">Learning to bid in repeated first-price auctions with budgets.</span> ICML, 36494-36513.</li>
<li><strong>GSP：机制设计中的灰姑娘。</strong> Wilkens, C. A., Cavallo, R., and Niazadeh, R. (2017). <span lang="en">GSP: The Cinderella of mechanism design.</span> WWW, 25-32.</li>
<li><strong>面向价值最大化者的机制设计。</strong> Wilkens, C. A., Cavallo, R., Niazadeh, R., and Taggart, S. (2016). <span lang="en">Mechanism design for value maximizers.</span> arXiv:1607.04362.</li>
<li><strong>在线广告自动出价的真实拍卖。</strong> Xing, Y., Zhang, Z., Zheng, Z., Yu, C., Xu, J., Wu, F., and Chen, G. (2023). <span lang="en">Truthful auctions for automated bidding in online advertising.</span> IJCAI-23, 2915-2922.</li>
<li><strong>点击率预测的深度兴趣网络。</strong> Zhou, G. et al. (2018). <span lang="en">Deep interest network for click-through rate prediction.</span> KDD, 1059-1068.</li>
<li><strong>关键词拍卖与在线背包问题中的预算约束出价。</strong> Zhou, Y., Chakrabarty, D., and Lukose, R. (2008). <span lang="en">Budget constrained bidding in keyword auctions and online knapsack problems.</span> WWW, 1243-1244.</li>
</ol>
