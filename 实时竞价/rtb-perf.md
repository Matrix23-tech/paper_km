# 面向效果展示广告分配的实时竞价算法

*Real-Time Bidding Algorithms for Performance-Based Display Ad Allocation*

**作者**　Ye Chen、Pavel Berkhin、Bo Anderson、Nikhil R. Devanur

**机构**　Microsoft、Microsoft Research

**发表**　KDD 2011，2011 年 8 月 21–24 日，美国圣迭戈。

[原论文 PDF](rtb-perf.pdf) · [论文详解](rtb-perf%20-%20%E8%AF%A6%E8%A7%A3.html)

## 摘要

本文介绍用于效果展示广告分配的实时竞价算法。核心是把活动匹配到展示，在预算和库存等约束下最大化收入。常见做法是在可处理的展示粒度（如广告位）离线优化，再以预计算的静态投放比例指导在线分配。离线法具有全局视角，但很难扩展到单展示级决策。本文的实时算法能做细粒度估值，例如使用实时转化信号，并根据约束状态（如预算消耗）调整出价。在原始—对偶线性规划框架中，把对偶最优解作为输入，实时算法能在线求解原始问题。在掌握与离线优化相同信息的条件下，在线算法具有离线最优性。为适应非平稳市场，本文还比较两种动态调价：一种用控制理论根据约束满足程度调节，另一种结合历史竞价景观模型调节。最后用真实投放日志实验验证。

## 1 引言

效果展示广告匹配需求方活动和供给方展示，以最大化媒体收入，同时满足活动预算、库存可用性等约束。主要计价方式有 CPC 和 CPA。广告主报出点击或行动的价格，投放系统结合报价、预估 CTR 或 CVR 与各项约束决定投放，发生点击或转化时广告主才付费。为便于说明，先讨论单媒体、无中介的单侧广告主市场，假设系统代表媒体优化收入，并以 CPC 活动为例。

无约束，特别是广告主预算充足时，将每条展示分给预期收入最高的活动即可。预期单次展示收入 eCPI 等于 CTR 乘以 CPC。存在需求侧约束时，这种逐展示做法可能次优。常见系统离线求带线性约束的收入最大化线性规划（LP），用静态分配指导在线投放（详见第 6 节）。它有全局视角，但有三项限制。

1. 求解规模限制展示粒度。一个大型展示网络在活动×广告位粒度已有约 100 万个变量与 50 万个约束。同组展示被看作同质，无法利用用户历史行为等有区分度的展示级信号 [5]。
2. 即使活动预算与广告位流量天然适合聚合，交易平台的规模仍会随广告主、媒体数量增加而很快超出离线求解能力 [14]。
3. 离线方案是静态的。赢标价分布变化、活动超投或欠投时，没有直接的响应机制 [7]。

受这些限制和展示广告交易平台兴起 [14] 的启发，本文开发了实时竞价算法，支持更细粒度乃至逐展示估值，同时保留离线最优性。算法依据对偶原理，以对偶最优值作为调价项求原始规划。对偶数值可理解为原始约束多一单位的影子价格。静态的数学基础需要两个实时组件配合。

**展示估值。** 给定活动及展示信息，每条展示对广告主的期望价值为

$$
\mathrm{eCPI}=\mathrm{CTR}\times\mathrm{CPC}.\tag{1}
$$

在无约束情形，这是该设定下的最优出价。活动 CPC 是常量，关键在于预测

$$
\mathrm{CTR}=p(\text{点击}\mid\text{活动},\text{展示}).\tag{2}
$$

条件包含需求侧信息及用户等展示特征。CTR 估计已有较丰富的研究 [1, 5, 8]。用于实时竞价的模型应利用高维稀疏的实时信号，并在几十毫秒内推断 [14]。本文采用常见的回归模型，不进一步展开其训练。

**实时调价。** 根据当前市场和约束满足程度，从估值中减去调价项。

$$
\mathrm{bid}=\mathrm{eCPI}-\alpha.\tag{3}
$$

市场更激烈、同样出价胜率更低、且需要更多展示以满足目标时，$\alpha$ 应降低，甚至取负，使出价提高。加性形式可从原始—对偶公式推导。第 5 节介绍两类更新：控制方法用误差函数调节（包括比例—积分和指数形式），统计方法学习赢标价分布，再按目标胜率和约束状态调价。

式（1）针对广告主估值；媒体的收入还与拍卖规则有关，例如二价拍卖。本文先用单侧一价拍卖来简化，令估值等于收入函数。第 6 节讨论广告网络及二价等更通用设定。标准单侧拍卖在贝叶斯均衡下满足收入等价定理，一价、二价与其他若干规则的预期收入相同 [10]。

## 2 基础知识

线上算法的理论基础是 LP 对偶。标准形式的原始规划为

$$
\max_{x}c^\top x,\qquad Ax\le b,\quad x\ge0.\tag{4}
$$

$x$ 与 $c$ 是 $n$ 维向量，$A$ 为 $m\times n$ 系数矩阵，$b$ 是 $m$ 维向量。满足约束的 $x$ 可行，在可行解中使目标最大的 $x$ 最优。每个不等式可用一个非负松弛量改写为等式；最优松弛量为零时，该约束达到上限。

对偶规划为

$$
\min_{y}b^\top y,\qquad A^\top y\ge c,\quad y\ge0.\tag{5}
$$

$y$ 是对应原始约束的 $m$ 维向量。弱对偶给出任意可行 $x,y$ 下 $c^\top x\le b^\top y$；强对偶给出当原始规划有最优解 $x^*$ 时，对偶也存在最优解 $y^*$，且 $c^\top x^*=b^\top y^*$。因此可以先求更适合离线求解的对偶，再据此在线恢复原始解。

**定理 1（互补松弛）。** 设 $x$ 和 $y$ 分别为原始及对偶可行解，$z=A^\top y-c$ 是对应对偶松弛向量，$w=b-Ax$ 是对应原始松弛向量。两个解分别最优，当且仅当对每个 $i$ 有 $x_i z_i=0$，对每个 $j$ 有 $y_jw_j=0$。这是凸优化 KKT 条件的特例。

## 3 效果展示广告优化的线性规划

基本情形中，每次展示单独估值和分配，需求约束用展示交付上限表示。第 6 节纳入实际预算、库存和成本。记 $i$ 为 $n$ 次展示的索引，$j$ 为 $m$ 项活动的索引。$p_{ij}$ 是给活动 $j$ 展示 $i$ 的 CTR，$q_j$ 是 CPC，$v_{ij}=p_{ij}q_j$ 是 eCPI。$g_j$ 是活动展示上限，$x_{ij}=1$ 表示分给活动 $j$，否则为零。

$$
\begin{aligned}
\max_x\quad&\sum_{i,j}v_{ij}x_{ij},\\
\text{约束}\quad&\sum_i x_{ij}\le g_j\quad(\forall j),\\
&\sum_jx_{ij}\le1\quad(\forall i),\qquad x_{ij}\ge0.
\end{aligned}\tag{6}
$$

对应的对偶是

$$
\begin{aligned}
\min_{\alpha,\beta}\quad&\sum_jg_j\alpha_j+\sum_i\beta_i,\\
\text{约束}\quad&\alpha_j+\beta_i\ge v_{ij}\quad(\forall i,j),\qquad\alpha_j,\beta_i\ge0.
\end{aligned}\tag{7}
$$

展示不可分，原始问题原则上还要约束 $x_{ij}\in\{0,1\}$。第 4 节说明，在基本设定中约束矩阵全幺模（TU），LP 存在整数最优解。如果直接使用预算而产生小数解，可以把 $x_{ij}$ 理解为向活动 $j$ 分配概率。可视为同类的展示数量足够时，随机分配的实际次数为整数，且总体分配比例可逼近 LP 结果。

$\alpha_j$ 可解释为给活动 $j$ 多放开一次展示限额的经济价值。$\beta_i$ 可解释为媒体额外得到一条展示的经济价值。直接求原始解需要 $nm$ 个变量，对偶变量只有 $n+m$ 个。接下来需要解决从对偶恢复在线分配，以及如何适应展示到达分布的非平稳性。第 4 节和第 5 节分别解决这两个问题。

## 4 实时竞价算法

展示 $i$ 逐条到达时，原始问题增加 $m$ 个分配变量及一条供给约束；对偶问题增加一个 $\beta_i$ 及对应的 $m$ 条约束。设最优 $\alpha_j$ 已知，可以用互补松弛在线恢复分配。

**算法 1　基本实时竞价。** 输入各活动的 $q_j,g_j,\alpha_j$，输出 $x_{ij},\beta_i$。

1. 将已达目标的活动集合 $G$ 初始化为空。
2. 每条展示到达时，计算 $p_{ij}=p(\text{点击}\mid i,j)$ 和 $v_{ij}=p_{ij}q_j$。
3. 对尚未完成的活动，找 $j^*=\arg\max_{j\notin G}(v_{ij}-\alpha_j)$。若最高值为正，令 $x_{ij^*}=1$，其余为 0，记录 $\beta_i=v_{ij^*}-\alpha_{j^*}$。否则可不分配。
4. 如果胜者已达到上限 $g_{j^*}$，将它加入 $G$。
5. 在需要更新时，对活动调用 $\alpha_j\gets\mathrm{UpdateAlpha}(\alpha_j)$。

$\beta_i$ 是展示经济价值的账面记录，不参与实际出价。平稳市场下，更新项保持 $\alpha_j$ 不变；第 5 节给出随市场及目标变化的版本。从拍卖角度，$\alpha_j$ 可理解为活动要求的最低边际利润，$\beta_i$ 与媒体对展示的底价相联系。

**定理 2。** 在最优 $\alpha_j$ 已知、赢家无并列的设定下，活动以 $v_{ij}-\alpha_j$ 出价；只有未达上限的活动能参与；最高出价为正时分配该展示。该一价排序规则实现离线最优。

证明：全零分配可行，且目标有上界，所以存在最优解。若一项活动的净出价为正，完全不分该展示会使其供给约束松弛，推出 $\beta_i=0$，违反该活动的对偶约束。若分给其他活动 $j'$，互补松弛要求 $\beta_i=v_{ij'}-\alpha_{j'}$，低于最高净价时同样违反约束。最高净价为负，分配给任一活动都会要求 $\beta_i<0$；最高为零，可能存在多个最优解。只允许尚未满额的活动参拍，可维护活动上限。若给输家分配哪怕一小部分，也会要求其净价等于 $\beta_i$，与最高净价唯一矛盾。

写成矩阵形式，

$$
\begin{bmatrix}
I_m&I_m&\cdots&I_m\\
U_1&U_2&\cdots&U_n
\end{bmatrix}
\begin{bmatrix}
x_{11}\\\vdots\\x_{1m}\\x_{21}\\\vdots\\x_{nm}
\end{bmatrix}
\le
\begin{bmatrix}
g_1\\\vdots\\g_m\\1\\\vdots\\1
\end{bmatrix}.\tag{8}
$$

横向并排有 $n$ 个 $m\times m$ 单位矩阵 $I_m$。$U_i$ 是第 $i$ 行全一、其余为零的 $n\times m$ 矩阵。每个变量在活动约束和展示约束中各出现一次，将一组约束乘以 −1 后得到二部图定向关联矩阵，因此全幺模。全幺模表示每个非奇异方子矩阵的行列式为 $\pm1$。右侧上限为整数时，线性规划存在整数最优解。存在并列或最高净价为零时，用一致的平局处理来满足互补松弛，才能复现某个原始最优分配。

## 5 出价调整

基础算法假设展示到达平稳，因此可用历史数据事先求最优 $\alpha_j$。现实中供给有季节性，活动也会新增或结束，需求估值随之变化，历史最优参数可能不再满足未来的互补松弛。作者先以历史数据的最优对偶值初始化，再用控制和统计方法根据实时状态更新。

### 5.1 基于控制理论的调整

先考虑比例—积分（PI）控制器 [2]，它是常用 PID 的一种形式。原文引用文献 [3] 讨论在未知系统下 PID 的作用。令 $r_j(t)$ 和 $r'_j(t)$ 分别为期望和实际胜率，误差 $e_j(t)=r_j(t)-r'_j(t)$。更新为

$$
\alpha_j(t+1)\gets\alpha_j(t)-k_1e_j(t)-k_2\int_0^t e_j(\tau)\,d\tau.\tag{9}
$$

$k_1,k_2$ 对应比例和积分增益。考虑效率和展示到达离散性，实际把期间分为 $T$ 个短区间，每个区间结束才更新。

另一种更简单的方法受原为预订展示资源分配设计的 Waterlevel [4] 启发。令 $x_j(t)$ 为活动 $j$ 在第 $t$ 个区间获得的展示数。

$$
\alpha_j(t+1)\gets\alpha_j(t)\exp\!\left[\gamma\left(\frac{x_j(t)}{g_j}-\frac1T\right)\right].\tag{10}
$$

$\gamma$ 决定响应速度。如果历史最优 $\alpha_j$ 对未来仍最优，可以取 $\gamma=0$。误差项假设展示均匀到达；加入随时间变化的参考比例即可放宽这一简化。连乘后可写成

$$
\alpha_j(t+1)=\alpha_j(1)\exp\!\left[\gamma\left(\sum_{\tau=1}^{t}\frac{x_j(\tau)}{g_j}-\frac tT\right)\right].\tag{11}
$$

因此调价相对于初始值的累计变化，取决于迄今的实际投放比例与计划比例的差。

### 5.2 基于模型的调整

现代控制理论 [9] 的一种做法是先建系统模型，再用它产生控制信号。对赢标价 $w$ 假设参数分布

$$
w\sim P(\theta).\tag{12}
$$

分布应由数据与领域决定。对数正态 [7] 或对赢标价开方后用高斯 [13] 都是候选，但难以自然容纳负出价。式（3）的内部净出价 $b_{ij}=v_{ij}-\alpha_j<0$ 表示这条展示达不到最低利润要求，反映了市场报价中平时看不到的估值部分。记密度 $f(w;\theta)$、累积分布 $F(w;\theta)$、逆累积分布 $F^{-1}(p;\theta)$。参数的极大似然估计可由历史赢标价的统计量求得，并在线更新，如跟踪一阶、二阶矩。

$$
P(w\le b_{ij})=\int_{-\infty}^{b_{ij}}f(w;\theta)\,dw=F(b_{ij};\theta).\tag{13}
$$

单个分布覆盖所有展示不现实，作者按相对同质的展示组（如广告位）拟合，每组与供需约束采用相同粒度。若达到目标要求剩余竞价有 $r_j$ 的胜率，可以按 $F^{-1}(r_j;\theta)$ 出价。但这样只用绝对目标，不利用以往胜率偏差，缺少闭环在稳定性及抗模型不确定性方面的优势。因此用实际胜率和目标胜率的分位数差来更新。

$$
\alpha_j(t+1)\gets\alpha_j(t)-\gamma[F^{-1}(r_j(t))-F^{-1}(r'_j(t))].\tag{14}
$$

$\gamma$ 控制误差对更新的影响。相比直接用胜率误差，模型法将它转换为价格尺度。若没有合适参数分布，可用经验 CDF 的双向查询表保存 $F(w;D)$ 与 $F^{-1}(p;D)$。

## 6 考虑实际预算和库存的效果广告优化

现在令 $i$ 索引 $n$ 个展示组（如广告位），同组展示对同一活动采用相同 CTR。$g_j$ 是活动 $j$ 的预算上限，$h_i$ 是组 $i$ 的可用库存预测，$x_{ij}$ 是组 $i$ 分给活动 $j$ 的展示数，$w_i$ 是每次展示的流量采购成本，例如维克里拍卖的次高价。

CTR 和库存约束采用相同分组粒度，可避免“撇脂”问题 [11]。若在同一供给组内使用更细的 CTR，而不细分库存约束，优化器会把这组的展示全当成更高 CTR 的那部分，结果脱离实际。成本项 $w_i$ 支持在二价拍卖中代表广告网络或 DSP 优化净收入。原始问题是

$$
\begin{aligned}
\max_x\quad&\sum_{i,j}(v_{ij}-w_i)x_{ij},\\
\text{约束}\quad&\sum_i v_{ij}x_{ij}\le g_j\quad(\forall j),\\
&\sum_jx_{ij}\le h_i\quad(\forall i),\qquad x_{ij}\ge0.
\end{aligned}\tag{15}
$$

$$
\begin{aligned}
\min_{\alpha,\beta}\quad&\sum_jg_j\alpha_j+\sum_i h_i\beta_i,\\
\text{约束}\quad&v_{ij}\alpha_j+\beta_i\ge v_{ij}-w_i\quad(\forall i,j),\qquad\alpha_j,\beta_i\ge0.
\end{aligned}\tag{16}
$$

与第 4 节类似，组 $i$ 的活动出价 $v_{ij}(1-\alpha_j)$，仅 $\sum_i v_{ij}x_{ij}<g_j$ 的活动可参加，最高价大于 $w_i$ 时才分配。若 $w_i$ 是二价拍卖的实际成交成本，后一个条件由拍卖实现。此时 $\alpha_j$ 对应活动所要求的最低利润率，$w_i$ 对同一次拍卖的各候选活动相同。

加入估值系数后，矩阵不再必然全幺模。可在解得 $x^*_{ij}$ 后按组随机分配，分给活动 $j$ 的条件比例是 $x^*_{ij}/\sum_{j'}x^*_{ij'}$，称比例分配 [4, 6]。细粒度下，直接求 $nm$ 个原始量规模过大。作者改为先离线求历史对偶，初始化 $\alpha_j$，再由中心化投放系统代表活动出价，并按第 5 节调节。对偶只有 $n+m$ 个变量，关心的 $\alpha_j$ 部分更少，近似解也可用于初始化。

实践需考虑以下问题。

1. **分组与目标协调。** 为避免多峰景观，对同质展示组拟合一个分布，例如用 $w\sim\mathcal N(\mu_i,\sigma_i^2)$ 容纳负内部出价。自然给定的预算是活动级的，可先用先验比例把目标分到各组，线上根据消耗再协调。$\beta_i$ 变大说明组 $i$ 的库存更稀缺，可向供给更宽松的组转目标，并减少该组竞价强度。本文评估预先分配的活动×展示组目标。
2. **观测范围。** 本文设每场拍卖后披露历史赢标价。若竞争价格只部分可见，学习其分布可能额外花费探索成本 [7]，应计入 $w_i$。
3. **实时效率。** 系统逐条接收展示，只实时更新分配、样本数、累计估值及统计矩。逆 CDF 等较贵计算在每个区间结束更新，实际系统的预算封顶也可在此时近实时刷新。
4. **随机化。** 可让单条展示 $s$ 的 $p_{sj}$、$v_{sj}$、$b_{sj}$ 变化以随机化出价，但使组内 $\mathbb E[p_{sj}]=p_{ij}$。随机出价有助于打破估值重叠时的并列，扩展最优拍卖理论 [15] 也支持某些广告网络在一定区间内随机出价 [14]。

## 7 实验

实验使用真实投放日志，研究效果展示广告的隐式定向 [1]。显式行为定向预先定义人群 [5]；隐式定向通过逐展示估值识别更有价值的受众。实际系统在广告位×活动层面离线求 LP，线上使用静态比例。本文细化到广告位×用户×活动，其中用户指包含点击相关信号的特征向量。区分同一广告位内的用户有望提高收入，并可通过在线竞价减少离线开销。实验的 LP 接近式（15），但把预算约束改成展示目标 $g_j$，展示组设为广告位×用户，按此组同时预测 CTR 和控制库存，库存自有，$w_i=0$。

### 7.1 数据、方法与指标

实验考察：已知最优 $\alpha_j$ 时能否复现离线收入；不同方法的收入近似度与稳定性；$\alpha_j$ 初始值及离线求它的价值。

数据来自某大型展示网络的高流量广告位，日均约 2,000 万展示，涉及 4 个 CPC 活动。日志包含时间戳、广告位、用户、活动、点击数、展示数。用 $t,i,j$ 分别表示时间、广告位×用户组和活动；$c_{ij}(t)$、$x_{ij}(t)$ 是点击和展示数。按秒处理，复合键 $(t,i,j)$ 唯一标识样本。原系统分配来自广告位×活动的 LP，按活动汇总 $g_j=\sum_{t,i}x_{ij}(t)$。以跨时间聚合的实际点击率 $p_{ij}=\sum_t c_{ij}(t)/\sum_t x_{ij}(t)$ 计算模拟收入，避免单时刻稀疏估计噪声。基线的实际收入 $y=\sum_{t,i,j}c_{ij}(t)q_j$。

按时间排序回放数据，用模型对每项活动预测 $p'_{ij}$，活跃活动出价 $p'_{ij}q_j-\alpha_j$。$\alpha$ 以历史估计初始化，随后在线更新。若最高出价为正，就把记录里的 $x_{ij}(t)$ 分给胜者，其余情况跳过。回放只重分现有展示，保证库存组约束。每次拍卖后检查活动目标，$\alpha_j$ 每小时更新一次（$T=24$）。按天得到模拟分配 $x'_{ij}(t)$，用实测聚合 CTR 而非模型预测算收入。收入与 CTR 的 lift 用相对倍数表示。

$$
\text{收入倍数}=\frac{y'}{y}=\frac{\sum_{t,i,j}x'_{ij}(t)p_{ij}q_j}{\sum_{t,i,j}c_{ij}(t)q_j}.\tag{17}
$$

$$
\text{CTR 倍数}=\frac{\mathrm{CTR}'}{\mathrm{CTR}}
=\frac{\sum_{t,i,j}x'_{ij}(t)p_{ij}/\sum_{t,i,j}x'_{ij}(t)}
{\sum_{t,i,j}c_{ij}(t)/\sum_{t,i,j}x_{ij}(t)}.\tag{18}
$$

有效的隐式定向应使收入倍数大于 1。同样数据与约束下，离线最优为线上算法提供上界。

### 7.2 结果

先用单日数据离线求原始和对偶规划，同一日回放使用最优且固定的 $\alpha_j$。表 1 中收入近似一致。作者将小差异归因于按同一复合键批处理展示，可能轻微超出约束。CTR 不是优化目标，但线上规则只分正净出价的展示，可能跳过低估值机会，从而有更高 CTR。

| 方法 | 收入倍数 | CTR 倍数 |
| --- | ---: | ---: |
| 离线最优 | 1.4811 | 1.3180 |
| 在线竞价 | 1.4821 | 1.4913 |

*表 1　在线竞价与离线最优。*

比较模型法（ModelBidder）和水位法（WaterlevelBidder）。分别用测试前一天的离线对偶值作初始参数，在连续四天测试。模型法的响应系数为 0.01，水位法为 $0.24=0.01T$。

| 收入倍数 | 第 1 天 | 第 2 天 | 第 3 天 | 第 4 天 |
| --- | ---: | ---: | ---: | ---: |
| 离线最优 | 1.3656 | 1.4243 | 1.3652 | 1.4811 |
| ModelBidder | 1.3598 | 1.3936 | 1.3683 | 1.4817 |
| WaterlevelBidder | 1.2460 | 1.3923 | 1.3675 | 1.4681 |

*表 2　模型法与水位法。*

两种方法均达到同日离线最优收入倍数的 90% 以上，模型法收入略好。看稳定性时，以每小时赢得的展示占该活动日目标的比例作为投放率，以每小时到达展示占全日流量的比例作为参考。图 1 展示一天中一项高交付目标活动。水位法直接对参考误差作反馈，波动较小；模型法波动更大；固定最优 $\alpha_j$ 无法响应参考变化。

![按小时统计的投放比例与参考比例](rtb-perf_files/figure-01.png)

*图 1　小时投放比与参考流量比。*

比较水位法的三种初始化：全零、历史离线最优、测试日离线最优。现实中无法提前知道测试日的最优参数。

| 收入倍数 | 第 1 天 | 第 2 天 | 第 3 天 | 第 4 天 |
| --- | ---: | ---: | ---: | ---: |
| 离线最优 | 1.3656 | 1.4243 | 1.3652 | 1.4811 |
| 零 $\alpha_j$ | 1.3652 | 1.3984 | 1.3696 | 1.4819 |
| 历史 $\alpha_j$ | 1.2460 | 1.3923 | 1.3675 | 1.4681 |
| 测试日最优 $\alpha_j$ | 1.3557 | 1.3973 | 1.3655 | 1.4638 |

*表 3　初始 $\alpha_j$ 的比较。*

原预算下各种初始值均接近离线最优。作者解释，日志已由原生产系统预筛选并执行约束，回放中早期的预算并不紧，各活动到快结束才达到目标。开放交易平台上可用展示相对更充足，预算紧时，初始值可能更重要。

为检验预选择偏差并说明初值作用，人工缩减预算，将展示目标替换成 $\lambda g_j$，$\lambda$ 取 90%、75%、50%。见表 4–6。预算越紧，零初始化明显下降，历史或当天最优参数通常保住大部分离线收益。剩原预算 50% 时，零初始化的收入低于原系统基准。实验支持在约束较紧的业务中先离线求对偶参数。由式（10）还能看出，全零初始值经乘法更新始终为零，相当于不施加这一影子价格修正。

| 收入倍数 | 第 1 天 | 第 2 天 | 第 3 天 | 第 4 天 |
| --- | ---: | ---: | ---: | ---: |
| 离线最优 | 1.3300 | 1.3930 | 1.3652 | 1.4814 |
| 零 $\alpha_j$ | 1.2587 | 1.2797 | 1.2562 | 1.3368 |
| 历史 $\alpha_j$ | 1.1123 | 1.3795 | 1.2536 | 1.4507 |
| 测试日最优 $\alpha_j$ | 1.3269 | 1.3824 | 1.3218 | 1.3406 |

*表 4　预算设为原来的 90%。*

| 收入倍数 | 第 1 天 | 第 2 天 | 第 3 天 | 第 4 天 |
| --- | ---: | ---: | ---: | ---: |
| 离线最优 | 1.2858 | 1.3540 | 1.3652 | 1.4813 |
| 零 $\alpha_j$ | 1.0796 | 1.0789 | 1.0671 | 1.0953 |
| 历史 $\alpha_j$ | 1.1092 | 1.3431 | 1.3380 | 1.4599 |
| 测试日最优 $\alpha_j$ | 1.2694 | 1.3526 | 1.3480 | 1.3658 |

*表 5　预算设为原来的 75%。*

| 收入倍数 | 第 1 天 | 第 2 天 | 第 3 天 | 第 4 天 |
| --- | ---: | ---: | ---: | ---: |
| 离线最优 | 1.2702 | 1.3248 | 1.3655 | 1.4815 |
| 零 $\alpha_j$ | 0.7315 | 0.7076 | 0.7300 | 0.7194 |
| 历史 $\alpha_j$ | 1.2252 | 1.3181 | 1.1330 | 1.4792 |
| 测试日最优 $\alpha_j$ | 1.2228 | 1.1277 | 1.3555 | 1.4425 |

*表 6　预算设为原来的 50%。*

## 8 结论

本文提出效果展示广告分配的实时竞价算法、收入最优性依据，以及适应市场动态的调价方法。框架同时考虑展示估值与约束，以得到合适的出价。后续需要做真实线上实验，以研究 CTR 估值和竞价景观等模型不确定性以及调价行为。还可考察交易平台中的竞价均衡，与异质估值下的其他拍卖机制比较 [12, 13]。

## 9 致谢

感谢 Paul Gorman、Peng Han、Marc Diamond、Asaf Aharoni、Ishai Oren 的技术讨论，以及 Padhraic Smyth 的科研指导。

## 10 参考文献

[1] D. Agarwal, R. Agrawal, R. Khanna, and N. Kota. Estimating rates of rare events with multiple hierarchies through scalable log-linear models. Proceedings of the 16th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD 2010) , pages 213–222, 2010.

[2] K. J. Astrom and R. M. Murray. Feedback Systems: An Introduction for Scientists and Engineers . Princeton University Press, 2008.

[3] S. Bennett. A History of Control Engineering, 1930-1955. IET, 1993.

[4] D. Charles, M. Chickering, N. R. Devanur, K. Jain, and M. Sanghi. Fast algorithms for finding matchings in lopsided bipartite graphs with applications to display ads. Proceedings of the 11th ACM Conference on Electronic Commerce (EC 2010) , 2010.

[5] Y. Chen, D. Pavlov, and J. F. Canny. Large-scale behavioral targeting. ACM Conference on Knowledge Discovery and Data Mining (KDD 2009) , pages 209–218, 2009.

[6] U. Feige, N. Immorlica, V. Mirrokni, and H. Nazerzadeh. A combinatorial allocation mechanism with penalties for banner advertising. Proceeding of the 17th International World Wide Web Conference (WWW 2008) , 2008.

[7] A. Ghosh, B. I. P. Rubinstein, S. Vassilvitskii, and M. Zinkevich. Adaptive bidding for display advertising. Proceedings of the 18th International World Wide Web Conference (WWW 2009) , pages 251–260, 2009.

[8] T. Graepel, J. Q. Candela, T. Borchert, and R. Herbrich. Web-scale Bayesian click-through rate prediction for sponsored search advertising in Microsoft’s Bing search engine. Proceedings of the 27th International Conference on Machine Learning (ICML 2010), pages 13–20, 2010.

[9] C. Kilian. Modern Control Technology. Delmar Cengage Learning, 2005.

[10] P. Klemperer. Auction theory: a guide to the literature. Journal of Economic Surveys , 13(3):227–286, 1999.

[11] J.-J. Laffont and J. Tirole. Optimal bypass and cream skimming. American Economic Review , 80(5):1042–1061, 1999.

[12] P. Lu, S. hua Teng, and C. Yu. Truthful auctions with optimal profit. Workshop on Internet and Network Economics (WINE 2006) , pages 27–36, 2006.

[13] V. Mirrokni, S. Muthukrishnan, and U. Nadav. Quasi-proportional mechanisms: prior-free revenue maximization. arXivs, 2009.

[14] S. Muthukrishnan. Ad exchanges: research issues. Workshop on Internet and Network Economics (WINE 2009) , pages 1–12, 2009.

[15] R. B. Myerson. Optimal auction design. Mathematics of Operations Research, 6(1):58–73, 1981.
