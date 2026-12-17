# Bidding Machine：直接优化展示广告利润的出价学习

*Bidding Machine: Learning to Bid for Directly Optimizing Profits in Display Advertising*

**作者**　Kan Ren、Weinan Zhang、Ke Chang、Yifei Rong、Yong Yu、Jun Wang

**机构**　上海交通大学、美团点评、伦敦大学学院。Yifei Rong 在 YOYI 任职期间完成本工作。

**发表**　IEEE Transactions on Knowledge and Data Engineering，30 卷 4 期，2018 年 4 月。本文对应 arXiv v2。

[原论文 PDF](Bidding%20Machine%E2%80%94Learning%20to%20Bid%20for%20Directly%20Optimizing%20Profits%20in%20Display%20Advertising.pdf) · [论文详解](Bidding%20Machine%E2%80%94Learning%20to%20Bid%20for%20Directly%20Optimizing%20Profits%20in%20Display%20Advertising%20-%20%E8%AF%A6%E8%A7%A3.html) · [arXiv:1803.02194](https://arxiv.org/abs/1803.02194)

## 摘要

基于实时竞价（RTB）的展示广告已成为计算广告的关键技术。RTB 让广告主通过实时拍卖购买单次广告展示，也让多方能够针对同一次展示估值并出价。优化出价时，广告主面临三项挑战：估计展示效用（如转化和点击），预测其市场价值与成本，以及结合前两者决定最优出价。以往方法通常先解决前两项，再优化出价。然而三项强相关，各自独立求解可能达不到全局最优。本文提出 Bidding Machine（BM），分别处理三项挑战并联合优化。联合优化能显著改善活动效果和利润。系统支持离线周期批训练和在线序贯更新。大量离线实验与在线 A/B 测试验证了方法的效果。

**索引词**　实时竞价、用户响应预测、出价景观预测、出价策略优化

## 1 引言

2009 年出现 [28]、2011 年起普及 [12] 的 RTB 展示广告，在计算广告的技术和商业层面都已成为主流。交易平台居中组织实时拍卖，媒体逐展示售卖，广告主则对每条展示机会估值并出价。

如图 1 所示，用户访问网页或移动应用时，展示机会触发广告请求，携带用户、媒体上下文及拍卖信息，经交易平台广播给成百上千位广告主 [39]。DSP 先估价值和成本，再决定最终出价。交易平台决定最高出价者胜出并展示广告。在二价拍卖中，胜者支付次高价，也称市场价 [3]。从请求到拍卖结束不到 100 毫秒。随后展示胜者的创意并记录点击或转化。普通平台每天运行数十亿次这样的闭环。部署本文算法的 YOYI DSP 在 2017 年每天处理超过 100 亿笔广告交易。

广告主希望把预算花在低成本且能带来更多点击或转化的机会，取得高利润。出价前先预测正反馈的概率，即 CTR 或 CVR。通常应对 CTR 或 CVR 高的库存出更高的价 [30]。还需估计竞价机会的市场价 [3]，辅助最终决策。

竞价流程有三个难点。第一，结合用户、广告、媒体与上下文估计每次展示的 CTR 或 CVR。第二，预测赢标后的实际支付金额；二价拍卖的胜者支付市场价。第三，在预算约束下利用合适的策略赢得高质量、低价格的展示，最大化利润。

常见做法分三步。先把 CTR 估计建模为二元回归问题，用逻辑回归 [25, 35]、贝叶斯 probit 回归 [13]、梯度提升回归树 [14] 或因子分解机 [29] 估计。该阶段通常最小化预测与实际响应间的交叉熵。然后预测市场价分布，即出价景观，或直接预测赢标价 [9, 41]。最后结合估计的 CTR、成本、活动预算和拍卖量求出价函数 [19, 22, 30, 47, 48]。本文重点研究 CTR，CVR 可用类似方法。

从贝叶斯决策理论 [4] 看，预测模型的学习应受到最终竞价效用的影响。文献 [33] 指出，CTR 预测在不同区间的准确度要求不一样。赢下一次非点击展示会发生成本，输标则没有成本。点击价值因活动而异，更高价值的请求值得投入更多预测精力。用户反馈与二价拍卖也相关：只有赢标才支付市场价，才能得到展示引出的用户反馈。

市场竞争会影响活动结果。如果出价恰好处在竞争激烈的价格附近，能否赢标更不确定，应更关注这类样本的 CTR 优化。反过来，出价策略也会影响效用和成本模块。文献 [22] 证明，在预算约束下结合 CTR 与赢标价估计可以改善竞价。因此有必要把三项任务共同建模。

![Bidding Machine 联合学习与投放](Bidding%20Machine%E2%80%94Learning%20to%20Bid%20for%20Directly%20Optimizing%20Profits%20in%20Display%20Advertising_files/figure-01.png)

*图 1　Bidding Machine 的联合学习框架。训练流连接用户响应预测、出价景观与出价优化，投放流收集请求特征 $x$、市场价 $z$ 和用户响应 $y$。*

本文提出图 1 的 Bidding Machine 框架，以综合效用目标联合优化三部分，使活动利润更高。我们纳入预算约束，证明二价条件下的最优策略，再利用泛函优化求解具体出价函数。周期性读取近期竞价日志，更新预测模块、优化出价策略、在线竞价并观察反馈，再进入下一轮，形成“更新—优化—执行”的闭环。

作者认为，这是首次把三项任务放在同一利润目标中优化。此前的研究 [33] 把效用估计和出价结合，市场价仍通过简单频数估计，未刻画不同上下文的成本变化。文献 [22] 同时使用 CTR 和赢标价两类模型，但分别学习。本文指出各模块的关联，提出联合优化方案，并在两份公开数据及商业平台的线上实验上与先进基线比较。

第 2 节回顾相关工作。第 3 节建模，第 4 节介绍 CTR 学习，第 5 节预测成本，第 6 节泛函优化出价，第 7 节实验，第 8 节结论。附录 A 给出在线学习，B 证明最优出价，C 分析多个使用同一策略的竞价者。

## 2 相关工作

**效用：用户响应预测。** CTR 或 CVR 估计是展示广告的关键 [19, 25, 38]。它把用户对媒体内容或广告的兴趣建模为概率 [27]，进而指导分预算 [35]。常用二元回归以预测似然为目标 [1, 13, 29, 35]，模型包括逻辑回归 [19]、树模型 [14]、因子分解机 [27, 29]，以及贝叶斯 probit [13]、FTRL 因子分解机 [36] 和神经网络 [31]。常用精度指标是 ROC 曲线下面积（AUC）与相对信息增益（RIG）[13]。文献 [7, 37] 指出这些指标可能不能反映随后的竞价。文献 [37] 为此用成本敏感目标，但受成本模型本身的限制。本文以逻辑回归为例，进一步把活动利润作为 CTR 学习目标。

**成本：出价景观预测。** 出价景观预测某类广告库存的市场价分布 [9]。广告主据此算给定出价的胜率，再决定最终出价。文献 [20, 48] 假定不同的胜率函数以导出出价；文献 [9] 用树模型预测活动级景观；文献 [17] 研究误差处理以提高效率和可靠性。市场价、点击等统计只能在赢标时看到，文献 [41] 处理了市场价的删失。下文说明市场价密度对 CTR 训练和利润优化均有重要影响。

**策略：出价优化。** 基于 CTR 或 CVR 可以估计展示价值。拍卖理论 [11] 表明二价拍卖中的诚实出价是行动价值乘以行动概率 [19]。预算和竞价量有约束时，诚实出价可能不再最优 [46]。业界常用线性出价 [30]，用随预算与效果调整的系数乘以预估 CTR/CVR。文献 [8] 从真实价值减去调优参数，文献 [43] 根据展示带来的 CVR 增量决定出价。

这些工作未共同优化市场价分布与活动最终效用，可能带来较高 eCPC 或较低 ROI。文献 [20] 结合胜率与赢标价预测支持不同业务需求，文献 [18] 在出价优化中加入预算平滑。文献 [47, 48] 用 pCTR 和泛函优化导出非线性出价。文献 [22] 结合两个预测器，但按预测赢标价加常量出价。本文把 CTR 学习与成本预测纳入利润最大化，统一优化三个组件。

## 3 Bidding Machine 的问题定义

当用户访问页面触发广告位拍卖时，广告主从交易平台收到请求 [45]，其中包括用户、页面与其他拍卖特征，DSP 代理代表某项活动决定是否参与及出价金额。已有研究考虑估值、市场价和预算节奏 [8, 22, 30, 48, 2]。文献 [33] 让 CTR 学习考虑市场和费用，文献 [48] 函数优化以预算、胜率和成本为约束最大化点击等 KPI。本框架则以总效用减去总成本为目标，把预测与策略放在同一个循环，每个模块能利用其他两个模块的更新结果。

### 3.1 问题定义

结合用户、地区、时间、浏览器、媒体上下文及活动自身特征，构造高维请求向量 $x$，用 $p_x(x)$ 表示符合定向规则的请求特征分布。以点击为用户反馈，$y\in\{0,1\}$ 表示是否发生，$f_\theta(x)=P(y=1\mid x)$ 为 CTR 估计器，$v$ 为广告主设定的一次点击价值。

沿用依赖关系 $x\to f_\theta(x)\to b$ [47, 48]，令 $b(f_\theta(x))$ 把 pCTR 转为出价 [19, 30, 48]。下文也用 $b$ 直接指价格。DSP 发出出价后，交易平台进行二价拍卖 [15]。市场价 $z$ 的密度为 $p_z(z)$，出价 $b$ 时的胜率是

$$
w_\phi(b)=\int_0^b p_z(z)\,dz.\tag{1}
$$

$\phi$ 是胜率模型参数，后文给出模型。赢标时支付市场价，因此**条件期望成交成本**为

$$
c(b)=\frac{\int_0^b z p_z(z)\,dz}{\int_0^b p_z(z)\,dz}.\tag{2}
$$

令 $D$ 为历史展示训练集，单条数据为 $(x,y)$。用 $R$ 表示效用，联合最大化广告主利润。

$$
(b(\cdot),\theta^*,\phi^*)=\arg\max_{b,\theta,\phi}\int_x R(x,y;b,v,c,w)p_x(x)\,dx.\tag{3}
$$

沿用文献 [7, 33] 的利润形式，赢标的单条利润是 $vy-c(b)$，按胜率加权。原文给出总体期望与经验总和的写法。

$$
\begin{aligned}
R(b,\theta,\phi)
&=\int_x[vy-c(b(f_\theta(x)))]\,w_\phi(b(f_\theta(x)))p_x(x)\,dx\\
&=\sum_{(x,y)\in D}[vy-c(b(f_\theta(x)))]\,w_\phi(b(f_\theta(x))).
\end{aligned}\tag{4}
$$

| 记号 | 定义 |
| --- | --- |
| $v$、$y$ | 正反馈的预设价值、实际反馈标签 |
| $x$、$p_x(x)$ | 请求特征及其分布 |
| $z$、$p_z(z)$ | 市场价及其概率密度 |
| $\theta$、$f_\theta(x)$、$r$ | CTR 参数、预测函数、预估 CTR |
| $b(f_\theta(x))$ | 根据预估 CTR 决定的出价，简写 $b$ |
| $D$、$R(\cdot)$ | 训练集、效用函数 |
| $w_\phi(b)$、$c(b)$ | 出价 $b$ 的赢标概率、赢标条件下的预期成本 |

*表 1　记号及其含义。*

下面分别讨论 CTR、胜率与出价三个组件的求解。

## 4 效用：学习用户响应

训练样本 $(x,y)$ 给出请求特征和点击标签。本节给出两种优化目标。

### 4.1 期望效用梯度

直接用期望利润作效用。未赢标时收益为零。

$$
R^{\mathrm{EU}}_\theta(x,y)=[vy-c(b(f_\theta(x)))]w(b(f_\theta(x))).\tag{5}
$$

代入式（1）、（2），成本条件期望的分母与胜率相消，得到总体期望利润。

$$
\sum_{(x,y)\in D}R^{\mathrm{EU}}_\theta(x,y)=
\sum_{(x,y)\in D}\int_0^{b(f_\theta(x))}(vy-z)p_z(z)\,dz.\tag{6}
$$

给最小化的负利润加 $\ell_2$ 正则。

$$
\theta_{\mathrm{EU}}=\arg\min_\theta
\left[-\sum_{(x,y)\in D}\int_0^{b(f_\theta(x))}(vy-z)p_z(z)\,dz+\frac{\lambda}{2}\theta^\top\theta\right].\tag{7}
$$

按积分上限求导并用链式法则。

$$
\frac{\partial R^{\mathrm{EU}}_\theta(x,y)}{\partial\theta}
=\underbrace{[vy-b(f_\theta(x))]}_{\text{出价误差}}\,
\underbrace{p_z(b(f_\theta(x)))}_{\text{市场敏感度}}\,
\frac{\partial b(f_\theta(x))}{\partial f_\theta(x)}
\frac{\partial f_\theta(x)}{\partial\theta}.\tag{8}
$$

用学习率 $\eta$ 做每样本更新 $\theta\gets\theta-\eta[-\partial R^{\mathrm{EU}}_\theta/\partial\theta+\lambda\theta]$。本文使用逻辑回归。

$$
f_\theta(x)=\sigma(\theta^\top x)=\frac{1}{1+\exp(-\theta^\top x)}.\tag{9}
$$

记 $r=f_\theta(x)$，导数为 $r(1-r)x$。式（8）把常规梯度换成由出价误差与市场密度重加权的形式。正样本推动出价向点击价值 $v$ 靠近，负样本推动出价向零靠近。价格密度大的地方，稍改出价就可能改变赢标结果，因此更值得修正。负样本在最小化负效用时的因子 $bp_z(b)$ 为非负，峰值可高于市场价众数。正样本的因子 $(b-v)p_z(b)$ 促使出价提高。论文将 $b$ 限制在 $[0,v]$，因为超过 $v$ 的成交对利润无益。

![期望效用中的出价误差与市场敏感度](Bidding%20Machine%E2%80%94Learning%20to%20Bid%20for%20Directly%20Optimizing%20Profits%20in%20Display%20Advertising_files/figure-02.png)

*图 2　点击价值为 300 时，出价误差、市场敏感度及联合权重对 EU 的影响。*

### 4.2 风险—回报梯度

风险—回报（RR）用交易回报和风险替换直接利润。市场价为 $z$ 时，点击的效用是回报与成本之比 $v/z$，未点击则惩罚 $-v/(v-z)$，即以潜在毛利为分母刻画低利润空间的风险。出价格外高、潜在边际利润很低时惩罚很大。

$$
R^{\mathrm{RR}}_\theta(x,y)=
\left(\underbrace{\frac{vy}{z}}_{\text{回报}}-\underbrace{\frac{v(1-y)}{v-z}}_{\text{风险}}\right)
w(b(f_\theta(x))).\tag{10}
$$

把赢标区域内的市场价密度积分得到训练目标。

$$
\theta_{\mathrm{RR}}=\arg\min_\theta
\left[-\sum_{(x,y)\in D}\int_0^{b(f_\theta(x))}
\left(\frac{vy}{z}-\frac{v(1-y)}{v-z}\right)p_z(z)\,dz+
\frac{\lambda}{2}\theta^\top\theta\right].\tag{11}
$$

$$
\begin{aligned}
\frac{\partial R^{\mathrm{RR}}_\theta}{\partial\theta}
={}&\left[\frac{vy}{b(f_\theta(x))}-\frac{v(1-y)}{v-b(f_\theta(x))}\right]
p_z(b(f_\theta(x)))\\
&\cdot\frac{\partial b(f_\theta(x))}{\partial f_\theta(x)}
\frac{\partial f_\theta(x)}{\partial\theta}.
\end{aligned}\tag{12}
$$

![风险—回报损失中的加权项](Bidding%20Machine%E2%80%94Learning%20to%20Bid%20for%20Directly%20Optimizing%20Profits%20in%20Display%20Advertising_files/figure-03.png)

*图 3　点击价值为 300 时，出价误差、市场敏感度与联合权重对 RR 的影响。*

图 3 中，正样本如果出价很低，增量回报很大，促使模型提高出价。负样本如果出价很高，风险项幅度很大，促使模型降低出价。这是对 EU 线性出价误差的另一种权衡。两个目标在给定出价函数和 CTR 模型时，都用市场价格密度 $p_z(z)$ 调整梯度。

> 译注：式（11）的连续形式在 $z=0$ 或 $z=v$ 附近可能出现奇异项。实际使用这一目标时需要明确市场价格的支持范围和边界处理。

### 4.3 模型实现

使用式（9）的逻辑回归和业界常见的线性出价 [30]，以 $\rho$ 调节出价系数。

$$
b(f_\theta(x))=\rho v f_\theta(x).\tag{13}
$$

将其代入式（8）、（12），得到两种目标的梯度。

$$
\frac{\partial R^{\mathrm{EU}}_\theta}{\partial\theta}
=\rho v^2(y-\rho r)\,p_z(b)\,r(1-r)x.\tag{14}
$$

$$
\frac{\partial R^{\mathrm{RR}}_\theta}{\partial\theta}
=\rho v\left(\frac{y}{\rho r}-\frac{1-y}{1-\rho r}\right)
p_z(b)\,r(1-r)x.\tag{15}
$$

$\rho$ 也负责校准出价修正。景观模型可用对数正态 [9]、Gamma [7] 或其他形式。本文先用赢标价频数得到非参数 $p_z(z)$ [3]，之后再讨论根据请求预测 $p_z(z,x;\phi)$ 的参数模型。

### 4.4 与既有模型的联系

逻辑回归可用平方误差（SE）或交叉熵（CE）训练。

$$
L^{\mathrm{SE}}_\theta=\tfrac12(y-r)^2,\qquad
\frac{\partial L^{\mathrm{SE}}_\theta}{\partial\theta}=(r-y)r(1-r)x.\tag{16}
$$

$$
L^{\mathrm{CE}}_\theta=-y\log r-(1-y)\log(1-r),\qquad
\frac{\partial L^{\mathrm{CE}}_\theta}{\partial\theta}=(r-y)x.\tag{17}
$$

EU、RR 用出价误差替换响应误差，并让市场竞争影响梯度。如果假设诚实出价 [19, 30] 与均匀市场价分布，

$$
b(f_\theta(x))=vf_\theta(x),\tag{18}
$$

$$
p_z(z)=l,\tag{19}
$$

则两种利润相关目标退化为常量缩放的原损失梯度。

$$
-\frac{\partial R^{\mathrm{EU}}_\theta}{\partial\theta}=v^2l(r-y)r(1-r)x,\qquad
-\frac{\partial R^{\mathrm{RR}}_\theta}{\partial\theta}=vl(r-y)x.\tag{20}
$$

| 模型 | EU 或 SE 的最小化梯度 | RR 或 CE 的最小化梯度 |
| --- | --- | --- |
| LR（基线） | $(r-y)r(1-r)x$ | $(r-y)x$ |
| LR + TB | $v^2(r-y)p_z(b)r(1-r)x$ | $v(r-y)p_z(b)x$ |
| LR + TB + UM | $v^2l(r-y)r(1-r)x$ | $vl(r-y)x$ |
| LR + LB | $\rho v^2(\rho r-y)p_z(b)r(1-r)x$ | $\rho v(-y/(\rho r)+(1-y)/(1-\rho r))p_z(b)r(1-r)x$ |

*表 2　无正则时的梯度。LR 是逻辑回归，TB 是诚实出价，LB 是线性出价，UM 是均匀市场价格。最后一行中的出价系数统一写作正文的 $\rho$，原表记为 $\phi$。*

表 2 表明在特例下，两类梯度与传统损失等效到一个正的缩放常量。采用更贴合事实的出价函数与市场价分布，可改善传统回归损失的实际竞价效果。

## 5 成本：市场竞争建模

市场价密度决定效用学习如何给样本加权。本文使用请求上下文 $x$ 学习 $p_z(z,x;\phi)$，目标是利润。附录 E 同时对比了分布预测精度。给定出价 $b$，期望效用对市场参数的梯度为

$$
\frac{\partial R}{\partial\phi}
=\frac{\partial}{\partial\phi}\left[vy\int_0^b p_z(z)\,dz-\int_0^b zp_z(z)\,dz\right].\tag{21}
$$

市场价 $z\ge0$ 的密度积分得到胜率。要求

$$
b\to0^+\Longrightarrow w\to0,\qquad b\to+\infty\Longrightarrow w\to1.\tag{22}
$$

第 7.6 节观察到市场价格存在长尾。本文提出三类景观函数。

![三个出价景观函数和密度](Bidding%20Machine%E2%80%94Learning%20to%20Bid%20for%20Directly%20Optimizing%20Profits%20in%20Display%20Advertising_files/figure-04.png)

*图 4　不同 $\alpha$ 下的景观和密度曲线，呼应第 7.6 节的市场数据。*

### 5.1 线性形式

假设市场价在 $[0,\alpha(x;\phi)]$ 均匀分布，$\alpha(x;\phi)=\exp(\phi^\top x)$ 保证上界为正。对 $0\le b\le\alpha$，

$$
w(b,x;\phi)=\frac{b}{\alpha(x;\phi)},\qquad p(z,x;\phi)=\frac{1}{\alpha(x;\phi)}.\tag{23}
$$

$$
\frac{\partial R}{\partial\phi}
=\left(\frac{b^2}{2}-vyb\right)\frac{x}{\exp(\phi^\top x)}.\tag{24}
$$

图 4 中的胜率在这一范围内随出价线性增加。市场价上限 $\alpha$ 随请求特征变化，由参数模型学习。

### 5.2 二次形式

继续用 $\alpha=\alpha(x;\phi)$ 表示上限，但用二次形式表示胜率。对 $0\le b,z\le\alpha$，

$$
w(b,x;\phi)=\frac{b}{\alpha}\left(2-\frac b\alpha\right),\qquad
p(z,x;\phi)=-\frac{2z}{\alpha^2}+\frac2\alpha.\tag{25}
$$

该胜率曲线单调上升，$w(0)=0$，$w(\alpha)=1$。期望利润对 $\phi$ 的梯度为

$$
\frac{\partial R}{\partial\phi}=
\left[vy\left(\frac{2b^2}{\alpha^3}-\frac{2b}{\alpha^2}\right)
-\left(\frac{4b^3}{3\alpha^3}-\frac{b^2}{\alpha^2}\right)\right]\frac{\partial\alpha}{\partial\phi}.\tag{26}
$$

$\alpha$ 可用第 5.1 节的参数化回归模型学习。

### 5.3 长尾形式

沿用一种常见的简洁胜率函数 [48]，用参数映射 $\alpha=\exp(\phi^\top x)$。

$$
w(b,x;\phi)=\frac{b}{b+\alpha}.\tag{27}
$$

$$
p_z(z,x;\phi)=\frac{\alpha}{(z+\alpha)^2}.\tag{28}
$$

根据式（21）与（28），令 $C(\alpha)=\alpha[\log(b+\alpha)-\log\alpha+\alpha/(b+\alpha)-1]$ 为赢标区域内的期望成本，梯度可写成

$$
\frac{\partial R}{\partial\phi}
=-\frac{vyb\alpha}{(b+\alpha)^2}x-\frac{\partial C(\alpha)}{\partial\phi}.\tag{29}
$$

> 译注：原式（29）最后一行把两项都写成正号。此处按式（21）、（27）、（28）重新求导，保留利润等于收益减成本的符号。

图 4 中的密度随 $z$ 单调下降，价格较高处呈长尾。胜率随出价增加趋近 1。

### 5.4 同时优化效用和市场

联合学习 $\theta,\phi$ 后，景观模型提供任意出价对应的胜率。它还把密度 $p_z(z,x;\phi)$ 送给式（8）、（12），直接改变 CTR 模型的更新权重。

**算法 1　利润双重优化。** 输入训练集 $D$，输出胜率函数 $w_\phi$ 与效用估计器 $f_\theta$。

1. 初始化 $\theta,\phi$。
2. 对每一轮和每条训练样本 $(x,y)$，按式（8）、（21）分别计算两组梯度。
3. 用梯度法更新两组参数。以最大化利润为目标时，等价于对负利润做梯度下降。

## 6 出价优化

给定 CTR 和胜率后，求预算约束下的利润最大化出价。适用于一价场景的成本上界处理 [48] 用的是出价本身。本文按二价成交价计算成本。附录 B 证明，在相应假设下出价与估计效用成正比。用 $r$ 简写预估 CTR，令

$$
u(r)=vr,\qquad b(r)=\gamma u(r)=\gamma vr.\tag{30}
$$

对 $T$ 条请求，预算是 $B$，目标和约束为

$$
\begin{aligned}
\arg\max_\gamma\quad&
T\int_r\int_0^{\gamma vr}(vr-z)p_z(z)\,dz\,p_r(r)\,dr,\\
\text{约束}\quad&
T\int_r\int_0^{\gamma vr}zp_z(z)\,dz\,p_r(r)\,dr=B.
\end{aligned}\tag{31}
$$

拉格朗日函数为

$$
L(\gamma,\lambda)=T\int_r\int_0^{\gamma vr}[vr-(1+\lambda)z]p_z(z)\,dz\,p_r(r)\,dr+\lambda B.\tag{32}
$$

由内点条件得到

$$
\frac{\partial L}{\partial\gamma}=0\ \Longrightarrow\ \gamma=\frac{1}{1+\lambda}.\tag{33}
$$

再令对预算乘子的偏导为零。

$$
T\int_r\int_0^{vr/(1+\lambda)}zp_z(z)\,dz\,p_r(r)\,dr=B.\tag{34}
$$

通常没有解析解。左边随 $\lambda$ 单调不增，可数值求解。更新 CTR 估计器会改变 $p_r(r)$，因而最优 $\lambda$ 也需要随之更新 [48]。

### 6.1 Bidding Machine 算法

代理先估效用、准备景观模型提供的概率，再按优化后的函数出价。赢标时，用真实点击与成交价作为反馈监督后续更新。离线联合训练轮流优化一个模块，固定另外两个。

**算法 2　周期性 Bidding Machine。** 输入训练集 $\{D_1,\ldots,D_n\}$ 及各自的总预算 $\{B_1,\ldots,B_n\}$，输出效用模型、胜率模型和出价策略。

1. 初始化 $\theta,\phi,\gamma$。
2. 对每份 $D_i$ 和其中每个样本 $(x,y)$，按式（8）、（21）求梯度并更新相应参数。
3. 一份数据处理完毕后，数值求解式（34），更新出价函数。

系统循环读取历史竞价信息，再一起更新各模块。附录 A 提供基于 FTRL [25] 的在线更新方式。为与早期研究 [33] 比较，离线实验用 SGD。

## 7 实验

先介绍数据、设置和指标，再给出响应估计、市场建模、整体框架及线上实验结果。

### 7.1 数据集

两份真实数据为 iPinYou 和 YOYI，作者提供[复现实验代码](https://goo.gl/uCmdLR)。

- **iPinYou** 是中国的主要 DSP 之一。公开[数据集](http://goo.gl/9r8DtM)含 2013 年 10 天内 9 项活动的 6,500 万次竞价、2,000 万次展示、约 1.5 万次点击、花费 1.6 万元。最后 3 天作测试，其余作训练。
- **YOYI** 是中国侧重跨设备展示广告的 DSP。[数据集](http://goo.gl/xaao4q)包括 2016 年 1 月连续 8 天的 4.02 亿次展示、50 万次点击，花费 42.8 万元。按时间顺序，前 7 天作训练，最后 1 天作测试。

复现实验以 iPinYou 为主，并以 YOYI 验证跨设备表现。由于正样本很少，沿用文献 [14] 的负样本下采样与对应校准。A/B 实验在 YOYI 实际运营的 RTB 平台上进行。

### 7.2 实验设置

**流程。** 将历史展示日志当成全部候选请求，记录中包含点击标签、市场价及请求特征。沿用文献 [48] 的特征工程和日志回放。按请求到达顺序生成出价，比日志市场价高时赢标。目标是尽量提高利润。市场建模帮助训练 CTR 模型，进而影响出价。正文比较不同 CTR 模型，附录 E 单独评估景观预测。赢下的历史展示沿用记录的点击标签作为反馈。这种评价方法已有研究及行业采用 [3, 48, 21]。

若每次出价都很高，花费与利润将与原测试日志相同，因此预算约束很重要 [48]。评估 CTR 与景观预测时不设预算；评估出价策略时，分别用原测试日志总花费的 $1/64,1/32,1/16,1/8,1/4,1/2$ [47, 48]。

### 7.3 评价指标

赢标时把市场价加到总成本，发生点击时把广告主定义的点击价值加到收入。实验令点击价值等于该活动历史日志的 eCPC，线上业务中由广告主设定。整体利润是累计收入减累计花费。用 $\mathrm{ROI}=\text{利润}/\text{成本}$ 衡量成本效率，它对单纯比较竞价量和成本提供补充。

投放指标还包括 eCPC、CPM、CTR 和胜率。CTR 估计用 AUC 与均方根误差（RMSE）。AUC 可解释为随机一对正负样本中正样本被正确排在前面的概率。景观预测用平均负对数概率（ANLP）[40]。详细结果与显著性检验分别见附录 D、E、F。

### 7.4 对比设置

**无预算约束。** 各模型共享诚实出价函数。CE、SE 分别是交叉熵和平方误差的逻辑回归，梯度见式（17）、（16）。EU 和 RR 是本文的期望效用和风险—回报模型，梯度见式（14）、（15）。这两个方案使用频数统计得到的市场价密度。BM(MKT) 是算法 1 的双优化，使用上下文条件参数模型 $p_z(z,x;\phi)$。

**有预算约束。**

- **CELIN**：交叉熵逻辑回归加线性出价，为业务中广泛使用的方法 [30, 48]。
- **ORTB**：用泛函优化求实时出价函数 [48]。
- **PRUD**：联合使用 CTR 与赢标价估计的稳健出价器 [22]。
- **BM(FULL)**：采用算法 2 进行三个模块的联合优化。

### 7.5 活动利润优化

附录 D 表明本文方法的 CTR 准确率至少与现有模型相近。这里先看无预算限制的利润优化，限额实验见第 7.7.2 节。图 5 给出 iPinYou 与 YOYI 的逐轮利润，每轮在全训练集上学习。曲线显示各模型逐步收敛。SE 在 iPinYou 的 CTR 拟合并未很好地转化为利润。相比 RR，EU 的预测更关注中等 CTR 请求，YOYI 的点击较多来自这一区域，因而 EU 在赢取高质量展示方面表现较好。

![iPinYou 与 YOYI 的训练利润曲线](Bidding%20Machine%E2%80%94Learning%20to%20Bid%20for%20Directly%20Optimizing%20Profits%20in%20Display%20Advertising_files/figure-05.png)

*图 5　iPinYou（左）和 YOYI（右）的训练利润。*

| 活动 | SE 利润 | CE 利润 | SE ROI | CE ROI |
| --- | ---: | ---: | ---: | ---: |
| 1458 | 3.2 | 3.6 | 4.2 | 6.6 |
| 2259 | -0.32 | 0.40 | -0.080 | 0.18 |
| 2261 | 0.29 | 0.63 | 0.26 | 0.40 |
| 2821 | 0.11 | 0.08 | 0.21 | 0.023 |
| 2997 | 0.11 | 0.14 | 0.42 | 0.71 |
| 3358 | 1.76 | 2.4 | 5.4 | 5.2 |
| 3386 | 0.51 | 1.6 | 0.16 | 1.2 |
| 3427 | 0.33 | 2.9 | 0.11 | 3.4 |
| 3476 | 0.65 | 3.1 | 0.36 | 3.5 |
| 平均 | 0.74 | 1.7 | 1.2 | 2.3 |
| YOYI | 665.6 | 669.5 | 1.8 | 1.9 |

*表 3　基线模型的直接利润（$\times 10^7$）和 ROI。*

表 3 比较 CE、SE，二者几乎在所有活动得到正 ROI。CE 在大多数活动的利润与 ROI 均领先 SE，与附录 D 的预测精度结果一致。

| 活动 | EU 利润提升 | RR 利润提升 | EU ROI 提升 | RR ROI 提升 |
| --- | ---: | ---: | ---: | ---: |
| 1458 | 7.10% | 9.00% | 233% | 267% |
| 2259 | 81.6% | 99.3% | 233% | 472% |
| 2261 | 26.3% | 31.1% | 44.4% | 91.2% |
| 2821 | 573% | 615% | 1334% | 943% |
| 2997 | 5.00% | 0.700% | -3.60% | -11.4% |
| 3358 | 1.70% | 6.70% | 77.1% | 77.7% |
| 3386 | -1.20% | 2.50% | 20.6% | 58.3% |
| 3427 | 5.50% | 8.70% | 52.0% | 175% |
| 3476 | 4.20% | 8.60% | 16.0% | 91.1% |
| YOYI | 9.04% | 0.600% | 14.8% | 2.11% |
| 平均 | +71.2% | +78.2% | +202% | +217% |

*表 4　相对 CE 的活动利润和 ROI 提升。*

以较好的基线 CE 进行比较，表 4 显示 EU、RR 在多数活动提高利润。EU 在 iPinYou 活动 3386 例外。平均而言，EU、RR 的利润分别增加 71.2%、78.2%，ROI 相对增加 202%、217%，说明成本效率改善。作者报告 RR 相比 EU 的平均收益进一步提高，利润多约 7.0%，ROI 多约 15%。

| 活动 | CTR SE | CTR CE | CTR EU | CTR RR | eCPC SE | eCPC CE | eCPC EU | eCPC RR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1458 | 34 | 33 | 59 | 190 | 17 | 11 | 4.3 | 3.4 |
| 2259 | 3.3 | 3.6 | 3.7 | 5.8 | 303 | 235 | 172 | 136 |
| 2261 | 2.4 | 2.7 | 3.0 | 2.8 | 234 | 212 | 188 | 168 |
| 2821 | 5.5 | 5.9 | 4.8 | 7.0 | 116 | 137 | 105 | 112 |
| 2997 | 31 | 25 | 26 | 27 | 9.8 | 8.2 | 8.3 | 8.6 |
| 3358 | 51 | 41 | 69 | 61 | 18 | 19 | 12 | 12 |
| 3386 | 7.8 | 11 | 13 | 15 | 90 | 48 | 43 | 36 |
| 3427 | 7.2 | 25 | 29 | 72.8 | 98 | 25 | 17.3 | 10 |
| 3476 | 6.4 | 16 | 17 | 33.1 | 111 | 34 | 30 | 20 |
| 平均 | 16 | 18 | 25 | 46 | 110 | 81 | 64 | 57 |
| YOYI | 16 | 18 | 26 | 24 | 12.9 | 12.4 | 11.3 | 12 |

| 活动 | CPM SE | CPM CE | CPM EU | CPM RR | 胜率 SE | 胜率 CE | 胜率 EU | 胜率 RR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1458 | 57 | 37 | 25 | 65 | 0.22 | 0.24 | 0.13 | .041 |
| 2259 | 100 | 84 | 64 | 78 | 0.89 | 0.63 | 0.44 | 0.24 |
| 2261 | 57 | 56 | 56 | 46 | 0.55 | 0.81 | 0.71 | 0.67 |
| 2821 | 63 | 80 | 50 | 78 | 0.12 | 0.63 | 0.48 | 0.45 |
| 2997 | 30 | 20 | 21 | 22 | 0.55 | 0.63 | 0.65 | 0.63 |
| 3358 | 92 | 77 | 80 | 70 | 0.11 | 0.20 | 0.11 | 0.13 |
| 3386 | 71 | 54 | 55 | 55 | 0.82 | 0.45 | 0.36 | 0.29 |
| 3427 | 70 | 60 | 49 | 75 | 0.75 | 0.26 | 0.22 | .082 |
| 3476 | 71 | 55 | 50 | 65 | 0.49 | 0.31 | 0.31 | 0.15 |
| 平均 | 68 | 58 | 50 | 62 | 0.50 | 0.46 | 0.38 | 0.30 |
| YOYI | 20 | 23 | 29 | 30 | 0.36 | 0.30 | 0.22 | 0.22 |

*表 5　离线投放统计。CTR 的单位为 $\times 10^{-4}$。*

表 5 汇总其他投放统计。CTR 和 eCPC 分别反映赢标展示的质量与成本效率。与基线相比，EU、RR 在相近 CPM 与相对较低胜率的情况下，取得更高 CTR 和较低 eCPC，说明预算更集中于效果好的库存。

### 7.6 竞价数据分析

市场价分布和出价效用共同影响 CTR 参数训练。以 iPinYou 活动 2259 为例，图 6 左图对比 CE、EU（RR 类似）的出价分布，并给总体市场价及点击样本的市场价。数据的市场价上限为 300，因此图中只画价格不超过 300 的部分。市场价密度在 0–30 附近达峰，50–300 区间的对数频数缓慢下降。CE 产生了大量偏高的出价；EU 通过强调出价接近市场价的样本，使二者分布更接近。EU 的出价也与点击展示的市场价分布更贴合，因此漏掉高质量机会的可能性较小。

![出价、市场价及价差分布](Bidding%20Machine%E2%80%94Learning%20to%20Bid%20for%20Directly%20Optimizing%20Profits%20in%20Display%20Advertising_files/figure-06.png)

*图 6　iPinYou 活动 2259 的出价及市场价分析。左图比较分布，右图比较出价减去市场价的差。*

右图进一步显示，CE 的许多出价远高于对应市场价，EU 的价差分布峰值接近零，多数出价位于对市场价格敏感的区域。现实中部分 RTB 拍卖采用一价或软底价 [44]，控制过高出价尤其重要。

| 模型 | 拍卖 | 预算 | 最高出价 |
| --- | ---: | ---: | ---: |
| CE | 92.5% | 14.0% | 37,795 |
| EU | 10.3% | 1.49% | 13,901 |

*表 6　出价超过 300 的情况，列名与口径沿用原表。*

表 6 中，“预算”这一列由 14.0% 降至 1.49%。原文正文同时用这两个百分比描述高价赢标比例，和表头的口径不同。两种呈现均表明 EU 减少了过高出价，但不能把这列无条件解释为赢标比例。

### 7.7 Bidding Machine

#### 7.7.1 带市场学习的利润优化

算法 1 同时学习条件密度 $p_z(z,x;\phi)$ 和胜率函数 $w(b,x;\phi)$，用它们改善 CTR 估计器 $f_\theta(x)$。对比只优化 CTR 与同时优化 CTR 和市场价的版本，检验双优化能否取得更高利润。

| 指标 | 模型 | 1458 | 2259 | 2261 | 2821 | 2997 | 3358 | 3386 | 3427 | 3476 | 平均 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AUC | EU | .987 | .674 | .622 | .608 | .606 | .970 | .761 | .976 | .954 | .795 |
| AUC | RR | .977 | .691 | .619 | .639 | .608 | .980 | .778 | .960 | .950 | .800 |
| AUC | BM(MKT) | .981 | .678 | .647 | .620 | .603 | .980 | .788 | .973 | .955 | .803 |
| 利润（$\times 10^7$） | EU | 3.91 | .732 | .797 | .539 | .147 | 2.42 | 1.58 | 3.05 | 3.25 | 1.82 |
| 利润（$\times 10^7$） | RR | 3.98 | .803 | .827 | .572 | .141 | 2.54 | 1.64 | 3.14 | 3.39 | 1.89 |
| 利润（$\times 10^7$） | BM(MKT) | 4.02 | .766 | .863 | .669 | .148 | 2.57 | 1.73 | 3.18 | 3.31 | 1.91 |
| ROI | EU | 19.2 | .607 | .582 | .333 | .679 | 9.26 | 1.46 | 5.30 | 4.02 | 4.60 |
| ROI | RR | 24.3 | 1.03 | .771 | .247 | .624 | 9.29 | 1.90 | 9.57 | 6.63 | 6.04 |
| ROI | BM(MKT) | 31.7 | .829 | .692 | .476 | .733 | 8.83 | 1.08 | 9.70 | 5.40 | 6.61 |
| eCPC | EU | 4.27 | 172 | 187 | 104 | 8.33 | 11.4 | 42.5 | 17.3 | 30.0 | 64.3 |
| eCPC | RR | 3.39 | 136 | 167 | 112 | 8.61 | 11.4 | 36.1 | 10.3 | 19.7 | 56.1 |
| eCPC | BM(MKT) | 2.62 | 151 | 175 | 94.7 | 8.07 | 11.9 | 50.2 | 10.1 | 23.5 | 58.7 |

*表 7　只进行 CTR 学习与同时学习景观模型时的活动表现。*

表 7 比较四个主要指标。BM(MKT) 的平均 AUC、利润和 ROI 最好，说明市场模型能通过式（8）的敏感度改善 CTR 学习，并进一步提高用 EU、RR 已经改善的利润和 ROI。平均 eCPC 最低的是 RR。利润、ANLP、AUC 各对应一个组件。图 7 显示利润约在第 8 轮收敛，AUC 和 ANLP 大约在第 6 轮收敛，体现出实验中的收敛性。

![Bidding Machine 的三类指标学习曲线](Bidding%20Machine%E2%80%94Learning%20to%20Bid%20for%20Directly%20Optimizing%20Profits%20in%20Display%20Advertising_files/figure-07.png)

*图 7　iPinYou 两项活动上的 AUC、利润和 ANLP 随训练轮数变化。*

#### 7.7.2 有预算限制的实验

保持两个组件固定并更新第三个，轮流优化 CTR、市场景观和出价函数。对比 CELIN、ORTB、PRUD 与 BM(FULL)。预算为原日志总花费的 $1/2,1/4,1/8,1/16,1/32,1/64$。

![不同预算下的利润、ROI、eCPC 与 CTR](Bidding%20Machine%E2%80%94Learning%20to%20Bid%20for%20Directly%20Optimizing%20Profits%20in%20Display%20Advertising_files/figure-08.png)

*图 8　iPinYou 在不同预算比例下的总体投放表现。*

图 8 的横轴为预算占原总费用的比例。在大多数设置及指标上 BM(FULL) 超过强基线。整体利润更高，放宽预算时基线的利润先上升、再快速下降，说明它们扩量时吸收了较多高价低回报的请求。预算更宽松时，基线 ROI 降至接近零，BM(FULL) 仍能过滤低收益流量，保持效率。严格预算下 PRUD 的 CTR 最高，宽松预算下 BM 更好。PRUD 的优化目标是点击，使其在部分设置里 CTR 较高，但 ROI 低于 BM。

![不同预算下各策略的分活动直接利润](Bidding%20Machine%E2%80%94Learning%20to%20Bid%20for%20Directly%20Optimizing%20Profits%20in%20Display%20Advertising_files/table-08.png)

*表 8　各活动和策略在三个预算比例下的直接利润（$\times10^6$）。原表最后一个比例为 1。*

表 8 给出三组预算下各活动的详细利润，趋势与图 8 一致。表中另外列出预算比例为 1 的情形。

### 7.8 在线 A/B 测试

BM 在中国 DSP YOYI PLUS（Programmatic Links Us）的商业平台部署。第一阶段用桌面流量比较 CTR 模型，第二阶段在仅面向移动库存的活动比较出价策略。按用户 Cookie ID 随机把请求发给各模型，平台为各组设置相同流量分配概率和相同预算上限，货币为人民币。

**第一阶段。** 2016 年 1 月 25–26 日测试 10 项活动。部署 EU、RR、CE 及因子分解机 FM [29]，FM 使用无层级的特征工程。各组共用同一线性出价函数，只更换预测模型。测试涉及超过 8,900 万次拍卖、330 万次展示、8,440 次点击，花费 1,403 元。

![YOYI 桌面流量线上测试](Bidding%20Machine%E2%80%94Learning%20to%20Bid%20for%20Directly%20Optimizing%20Profits%20in%20Display%20Advertising_files/figure-09.png)

*图 9　YOYI 第一阶段在线结果（2016 年）。*

EU、RR 的利润与 ROI 高于 CE、FM。EU 的 ROI 是 FM 的约两倍，RR 的 ROI 比 FM 高逾五成。EU 的利润分别比 CE、FM 高 25.5% 和 53.0%。eCPC 与 ROI 的趋势相反，EU、RR 的 eCPC 更低。EU 的 CTR 最高，RR 也高于 CE。FM 可用隐向量内积学习特征交互 [29]，CTR 高于 CE，但利润与 ROI 较低，作者解释为它对高回报拍卖关注不足。

**第二阶段。** 2017 年 4 月在移动平台进行 30 天、5 项活动的测试。CELIN、EULIN 分别使用 CE、EU 预测模型加线性出价，BM 同时优化三个组件。第一阶段 RR 落后于 EU，出于业务约束未在第二阶段部署。测试覆盖 2.24 亿次拍卖、2,300 万次展示、16.8 万次点击，总花费 5 万元。

![YOYI 移动流量线上测试](Bidding%20Machine%E2%80%94Learning%20to%20Bid%20for%20Directly%20Optimizing%20Profits%20in%20Display%20Advertising_files/figure-10.png)

*图 10　YOYI MOBILE 第二阶段在线结果（2017 年）。*

三个算法的利润都超过花费的 100%，其中 BM 的利润约为花费的两倍，利润与 ROI 最好。BM 进一步降低了 EULIN 的 eCPC，作者将其归因于动态学习市场竞争。EULIN 和 BM 的胜率比 CELIN 低，CTR 较高，与第一阶段的发现相符。BM 与 CELIN 更倾向于拿价格较低的展示，反映在较低 CPM。市场模型以利润为目标，进一步改善了仅优化 CTR 的方案。

A/B 结果说明该联合学习框架有助于提高广告主利润。线上线下结果的差异可能来自离线数据偏差和市场变化 [49]。

## 8 结论

Bidding Machine 是直接优化展示广告主利润的出价学习框架。系统消费近期竞价日志，把用户反馈、出价景观预测和出价策略放到一个目标中，推导表明各模块的梯度可利用其他模块的信息。多种市场设置下的离线实验与商业 RTB 平台在线测试支持该方法的实用性。

未来工作包括将删失学习 [3, 40] 纳入景观预测，把框架扩展到强化学习 [6]，以及研究多个 Bidding Machine 的交互与可能的均衡。

## 参考文献

[1] D. Agarwal, R. Agrawal, R. Khanna, and N. Kota. Estimating rates of rare events with multiple hierarchies through scalable loglinear models. In Proceedings of the 16th ACM SIGKDD international conference on Knowledge discovery and data mining , pages 213–222. ACM, 2010.

[2] D. Agarwal, S. Ghosh, K. Wei, and S. You. Budget pacing for targeted online advertisements at linkedin. In Proceedings of the 20th ACM SIGKDD international conference on Knowledge discovery and data mining, pages 1613–1619. ACM, 2014.

[3] K. Amin, M. Kearns, P . Key, and A. Schwaighofer. Budget optimization for sponsored search: Censored learning in MDPs. UAI, 2012.

[4] J. O. Berger. Statistical decision theory and Bayesian analysis. Springer Science & Business Media, 2013.

[5] B. Bhattacharya and D. Habtzghi. Median of the p value under the alternative hypothesis. The American Statistician, 56(3):202–206, 2002.

[6] H. Cai, K. Ren, W. Zhang, K. Malialis, J. Wang, Y. Yu, and D. Guo. Real-time bidding by reinforcement learning in display advertising. In The Tenth ACM International Conference on Web Search and Data Mining (WSDM) . Association for Computing Machinery (ACM), 2017.

[7] O. Chapelle. Offline evaluation of response prediction in online advertising auctions. In Proceedings of the 24th International Conference on World Wide Web Companion, pages 919–922. International World Wide Web Conferences Steering Committee, 2015.

[8] Y. Chen, P . Berkhin, B. Anderson, and N. R. Devanur. Real-time bidding algorithms for performance-based display ad allocation. In Proceedings of the 17th ACM SIGKDD international conference on Knowledge discovery and data mining, pages 1307–1315. ACM, 2011.

[9] Y. Cui, R. Zhang, W. Li, and J. Mao. Bid landscape forecasting in online ad exchange marketplace. In Proceedings of the 17th ACM SIGKDD international conference on Knowledge discovery and data mining, pages 265–273. ACM, 2011.

[10] J. Duchi and Y. Singer. Efficient online and batch learning using forward backward splitting. Journal of Machine Learning Research , 10(Dec):2899–2934, 2009.

[11] B. Edelman, M. Ostrovsky, and M. Schwarz. Internet advertising and the generalized second price auction: Selling billions of dollars worth of keywords. Technical report, National Bureau of Economic Research, 2005.

[12] Google. The arrival of real-time bidding and what it means for media buyers. Google White Paper, 2012.

[13] T. Graepel, J. Q. Candela, T. Borchert, and R. Herbrich. Webscale bayesian click-through rate prediction for sponsored search advertising in microsoft’s bing search engine. In Proceedings of the 27th International Conference on Machine Learning (ICML-10) , pages 13–20, 2010.

[14] X. He, J. Pan, O. Jin, T. Xu, B. Liu, T. Xu, Y. Shi, A. Atallah, R. Herbrich, S. Bowers, et al. Practical lessons from predicting clicks on ads at facebook. In Proceedings of the Eighth International Workshop on Data Mining for Online Advertising , pages 1–9. ACM, 2014.

[15] V . Krishna. Auction theory. Academic press, 2009.

[16] S. Kuhn. Prisoner’s dilemma. Stanford Encyclopedia of Philosophy , 2008.

[17] K. J. Lang, B. Moseley, and S. Vassilvitskii. Handling forecast errors while bidding for display advertising. In Proceedings of the 21st international conference on World Wide Web , pages 371–380. ACM, 2012.

[18] K.-C. Lee, A. Jalali, and A. Dasdan. Real time bid optimization with smooth budget delivery in online advertising. In Proceedings of the Seventh International Workshop on Data Mining for Online Advertising, page 1. ACM, 2013.

[19] K.-c. Lee, B. Orten, A. Dasdan, and W. Li. Estimating conversion rate in display advertising from past erformance data. In Proceedings of the 18th ACM SIGKDD international conference on Knowledge discovery and data mining, pages 768–776. ACM, 2012.

[20] X. Li and D. Guan. Programmatic buying bidding strategies with win rate and winning price estimation in real time mobile advertising. In Advances in Knowledge Discovery and Data Mining , pages 447–460. Springer, 2014.

[21] H. Liao, L. Peng, Z. Liu, and X. Shen. ipinyou global rtb bidding algorithm competition dataset. In Proceedings of the Eighth International Workshop on Data Mining for Online Advertising , pages 1–6. ACM, 2014.

[22] C.-C. Lin, K.-T. Chuang, W. C.-H. Wu, and M.-S. Chen. Combining powers of two predictors in optimizing real-time bidding strategy under constrained budget. In Proceedings of the 25th ACM International on Conference on Information and Knowledge Management , pages 2143–2148. ACM, 2016.

[23] S. J. Mason and N. E. Graham. Areas beneath the relative operating characteristics (roc) and relative operating levels (rol) curves: Statistical significance and interpretation. Quarterly Journal of the Royal Meteorological Society, 128(584):2145–2166, 2002.

[24] H. B. McMahan. Follow-the-regularized-leader and mirror descent: Equivalence theorems and l1 regularization. In AISTATS, pages 525–533, 2011.

[25] H. B. McMahan, G. Holt, D. Sculley, M. Young, D. Ebner, J. Grady, L. Nie, T. Phillips, E. Davydov, D. Golovin, et al. Ad click prediction: a view from the trenches. In Proceedings of the 19th REN ET AL.: BIDDING MACHINE: LEARNING TO BID FOR DIRECTL Y OPTIMIZING PROFITS IN DISPLAY ADVERTISING 15 ACM SIGKDD international conference on Knowledge discovery and data mining, pages 1222–1230. ACM, 2013.

[26] F. M. Menezes and P . K. Monteiro. An introduction to auction theory. OUP Oxford, 2005.

[27] A. K. Menon, K.-P . Chitrapura, S. Garg, D. Agarwal, and N. Kota. Response prediction using collaborative filtering with hierarchies and side-information. In Proceedings of the 17th ACM SIGKDD international conference on Knowledge discovery and data mining , pages 141–149. ACM, 2011.

[28] S. Muthukrishnan. Ad exchanges: Research issues. In Internet and network economics, pages 1–12. Springer, 2009.

[29] R. J. Oentaryo, E.-P . Lim, J.-W. Low, D. Lo, and M. Finegold. Predicting response in mobile advertising with hierarchical importance-aware factorization machine. In Proceedings of the 7th ACM international conference on Web search and data mining , pages 123–132. ACM, 2014.

[30] C. Perlich, B. Dalessandro, R. Hook, O. Stitelman, T. Raeder, and F. Provost. Bid optimizing and inventory scoring in targeted online advertising. In Proceedings of the 18th ACM SIGKDD international conference on Knowledge discovery and data mining , pages 804–812. ACM, 2012.

[31] Y. Qu, H. Cai, K. Ren, W. Zhang, Y. Yu, Y. Wen, and J. Wang. Product-based neural networks for user response prediction. In IEEE International Conference on Data Mining (ICDM) , 2016.

[32] A. Rapoport and A. M. Chammah. Prisoner’s dilemma: A study in conflict and cooperation, volume 165. University of Michigan press, 1965.

[33] K. Ren, W. Zhang, Y. Rong, H. Zhang, Y. Yu, and J. Wang. User response learning for directly optimizing campaign performance in display advertising. In Proceedings of the 25th ACM International on Conference on Information and Knowledge Management, pages 679– 688. ACM, 2016.

[34] S. Rendle. Factorization machines with libfm. ACM Transactions on Intelligent Systems and Technology (TIST), 3(3):57, 2012.

[35] M. Richardson, E. Dominowska, and R. Ragno. Predicting clicks: estimating the click-through rate for new ads. In Proceedings of the 16th international conference on World Wide Web , pages 521–530. ACM, 2007.

[36] A.-P . Ta. Factorization machines with follow-the-regularizedleader for ctr prediction in display advertising. In Big Data (Big Data), 2015 IEEE International Conference on, pages 2889–2891. IEEE, 2015.

[37] F. Vasile and D. Lefortier. Cost-sensitive learning for bidding in online advertising auctions. NIPS Workshop: Machine Learning for eCommerce, 2015.

[38] J. Wang and S. Yuan. Real-time bidding: A new frontier of computational advertising research. In CIKM Tutorial, 2013.

[39] J. Wang, W. Zhang, and S. Yuan. Display advertising with real-time bidding (rtb) and behavioural targeting. arXiv preprint arXiv:1610.03013, 2016.

[40] Y. Wang, K. Ren, W. Zhang, J. Wang, and Y. Yu. Functional bid landscape forecasting for display advertising. In Joint European Conference on Machine Learning and Knowledge Discovery in Databases, pages 115–131. Springer, 2016.

[41] W. C.-H. Wu, M.-Y. Yeh, and M.-S. Chen. Predicting winning price in real time bidding with censored data. In Proceedings of the 21th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pages 1305–1314. ACM, 2015.

[42] L. Xiao. Dual averaging methods for regularized stochastic learning and online optimization. Journal of Machine Learning Research , 11(Oct):2543–2596, 2010.

[43] J. Xu, X. Shao, J. Ma, K.-c. Lee, H. Qi, and Q. Lu. Lift-based bidding in ad selection. In Thirtieth AAAI Conference on Artificial Intelligence, 2016.

[44] S. Yuan, J. Wang, and X. Zhao. Real-time bidding for online advertising: measurement and analysis. In Proceedings of the Seventh International Workshop on Data Mining for Online Advertising , page 3. ACM, 2013.

[45] Y. Yuan, F. Wang, J. Li, and R. Qin. A survey on real time bidding advertising. In Service Operations and Logistics, and Informatics (SOLI), 2014 IEEE International Conference on, pages 418–423. IEEE, 2014.

[46] W. Zhang. Optimal Real-Time Bidding for Display Advertising . PhD thesis, UCL (University College London), 2016.

[47] W. Zhang and J. Wang. Statistical arbitrage mining for display advertising. In Proceedings of the 21th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining , pages 1465– 1474. ACM, 2015.

[48] W. Zhang, S. Yuan, and J. Wang. Optimal real-time bidding for display advertising. In Proceedings of the 20th ACM SIGKDD international conference on Knowledge discovery and data mining , pages 1077–1086. ACM, 2014.

[49] W. Zhang, T. Zhou, J. Wang, and J. Xu. Bid-aware gradient descent for unbiased learning with censored data in display advertising. In KDD, 2016.

## 附录 A 在线学习

竞价模型可用 SGD [34]、FOBOS [10]、RDA [42] 等求解。文献 [24] 描述 FTRL-Proximal 与镜像下降的关系，并指出前者有较好的稀疏性。本文用 FTRL-Proximal [25] 动态更新参数并保持稀疏权重。

记 $g_t$ 为第 $t$ 个样本的梯度。CTR 与胜率模型各有一组。

$$
g_t^\theta=\frac{\partial U_t}{\partial\theta},\qquad
g_t^\phi=\frac{\partial U_t}{\partial\phi},\qquad g_{1:t}=\sum_{s=1}^{t}g_s.\tag{35}
$$

在线梯度下降的更新为

$$
\theta_{t+1}=\theta_t-\eta_t^\theta g_t^\theta,\qquad
\phi_{t+1}=\phi_t-\eta_t^\phi g_t^\phi.\tag{36}
$$

$\eta_t$ 随时间不增加。FTRL-Proximal 使用累计损失线性项、相对历史权重的二次项和 $\ell_1$ 正则。当 $q$ 表示任一组参数 $\theta$ 或 $\phi$ 时，优化可统一写成

$$
q_{t+1}=\arg\min_q\left[g_{1:t}^q\cdot q+
\tfrac12\sum_{s=1}^t\delta_s\lVert q-q_s\rVert_2^2+\lambda_1\lVert q\rVert_1\right],
\qquad\sum_{s=1}^{t}\delta_s=\frac{1}{\eta_t}.\tag{37}
$$

每个系数只需保存线性项的累计值 [25]。忽略与 $q$ 无关的常量，目标为

$$
\frac{1}{2\eta_t}\lVert q\rVert_2^2+
\left(g_{1:t}^q-\sum_{s=1}^t\delta_s q_s\right)\cdot q
+\lambda_1\lVert q\rVert_1+\text{常量}.\tag{38}
$$

设 $z_{t-1}^q=g_{1:t-1}^q-\sum_{s=1}^{t-1}\delta_s q_s$，则按定义递推为

$$
z_t^q=z_{t-1}^q+g_t^q-\left(\frac1{\eta_t}-\frac1{\eta_{t-1}}\right)q_t.\tag{39}
$$

> 译注：式（37）原印作与优化变量无关的 $g_{1:t}^q\cdot q_t$，式（38）二次项少了 $1/2$，式（39）末项为加号。这里根据前后定义和式（40）的软阈值结果统一了写法。若用梯度下降最大化效用，梯度应取负效用的梯度。

每个坐标的更新为

$$
q_{t+1,i}=
\begin{cases}
0,&|z_{t,i}^q|\le\lambda_1,\\
-\eta_{t,i}^q[z_{t,i}^q-\operatorname{sgn}(z_{t,i}^q)\lambda_1],&\text{其余情况}.
\end{cases}\tag{40}
$$

每个坐标的自适应学习率为

$$
\eta_{t,i}=\frac{\alpha}{\beta+\sqrt{\sum_{s=1}^t g_{s,i}^2}}.\tag{41}
$$

## 附录 B 二价拍卖下的最优性

**定理 1。** 二价拍卖下，最优出价函数与估计效用成正比。

证明：出价 $b$ 时市场价小于 $b$ 即赢标。胜率和赢标条件成本为

$$
w(b)=\int_0^b p_z(z)\,dz,\tag{42}
$$

$$
c(b)=\frac{\int_0^b zp_z(z)\,dz}{\int_0^b p_z(z)\,dz}.\tag{43}
$$

令 $r$ 为请求的用户响应估计，$u(r)$ 为广告主设定的效用，$b(r)$ 为出价，$T$ 为总请求数。预算约束下最大化利润。

$$
\begin{aligned}
\max_{b(\cdot)}\quad&T\int_r[u(r)-c(b(r))]w(b(r))p_r(r)\,dr,\\
\text{约束}\quad&T\int_r c(b(r))w(b(r))p_r(r)\,dr=B.
\end{aligned}\tag{44}
$$

对每请求缩放后，拉格朗日函数为

$$
L(b(r),\lambda)=\int_r[u(r)-c(b(r))]w(b(r))p_r(r)\,dr
-\lambda\int_r c(b(r))w(b(r))p_r(r)\,dr+\frac{\lambda B}{T}.\tag{45}
$$

泛函优化的欧拉—拉格朗日条件为

$$
\frac{\partial L}{\partial b(r)}=0.\tag{46}
$$

写出导数后有

$$
(1+\lambda)p_r(r)c'(b(r))w(b(r))
=[u(r)-(1+\lambda)c(b(r))]p_r(r)w'(b(r)).\tag{47}
$$

两项导数是

$$
c'(b)=\frac{p_z(b)[b\int_0^b p_z(z)\,dz-\int_0^b zp_z(z)\,dz]}{w(b)^2},\tag{48}
$$

$$
w'(b)=p_z(b).\tag{49}
$$

在正密度的内点上，代入可约去相同因子，得到

$$
(1+\lambda)b(r)=u(r)\ \Longrightarrow\ b(r)=\frac{u(r)}{1+\lambda}.\tag{50}
$$

## 附录 C 博弈论分析

沿用文献 [46, 49]，分析有预算约束的对称重复拍卖，推导均衡出价，再讨论使用相同策略时的公地悲剧。本文附上这部分以保持自足性，该分析并非一定由本文首次提出。

### C.1 设置

**单调出价。** 设有 $n\ge2$ 个广告主 [26]，使用同一出价函数 $b(r)$。每个广告主的预估 CTR 独立同分布，假设出价函数随 CTR 严格递增，稍后导出与此一致的策略。

$$
b(r_1)>b(r_2)\ \Longleftrightarrow\ r_1>r_2.\tag{51}
$$

CTR 与出价的累积分布为

$$
F_r(r)=\int_0^r p_r(t)\,dt,\qquad F_r'(r)=p_r(r),\tag{52}
$$

$$
F_b(b)=\int_0^b p_b(a)\,da.\tag{53}
$$

因为出价关于 CTR 单调，

$$
F_b(b(r))=P(b(r)>b(r_2))=P(r>r_2)=F_r(r).\tag{54}
$$

市场价 $z$ 是 $n-1$ 名对手出价的最大值，故

$$
F_z(z)=F_b(z)^{n-1},\tag{55}
$$

$$
p_z(z)=(n-1)F_b(z)^{n-2}p_b(z).\tag{56}
$$

**胜率。** 广告主 1 的 CTR 大于其他所有 CTR 时赢标，

$$
w_r(r)=P(r>r_2,\ldots,r>r_n)=F_r(r)^{n-1}.\tag{57}
$$

出价视角得到同一胜率，

$$
w_b(b(r))=P(b(r)>b_2,\ldots,b(r)>b_n)=F_b(b(r))^{n-1}=F_r(r)^{n-1}=w_r(r).\tag{58}
$$

**赢标条件下的效用和成本。** 由式（43），赢标时的净效用为

$$
R(r,b)=u(r)-c(b)=u(r)-\frac{\int_0^b zp_z(z)\,dz}{\int_0^b p_z(z)\,dz}.\tag{59}
$$

### C.2 对称博弈的最优出价

**定理 2。** 在带预算约束的对称重复拍卖模型中，作者导出与效用成正比的出价，并讨论参与者数量增加时的均衡出价。

设用于出价的 CTR 信号是 $\tau$，实际效用由 $r$ 决定。各广告主求

$$
\begin{aligned}
\max_{b(\cdot)}\quad&T\int_r[u(r)-c(b(\tau))]w_b(b(\tau))p_r(r)\,dr,\\
\text{约束}\quad&T\int_r c(b(\tau))w_b(b(\tau))p_r(r)\,dr=B.
\end{aligned}\tag{60}
$$

拉格朗日函数可写为

$$
L(\tau,\lambda)=\frac{\lambda B}{T}+\int_r u(r)w_b(b(\tau))p_r(r)\,dr
-(1+\lambda)\int_r c(b(\tau))w_b(b(\tau))p_r(r)\,dr.\tag{61}
$$

用式（58）、（59）化简，

$$
L(\tau,\lambda)=\frac{\lambda B}{T}+\int_r
\left[u(r)F_r(\tau)^{n-1}-(1+\lambda)\int_0^{b(\tau)}zp_z(z)\,dz\right]p_r(r)\,dr.\tag{62}
$$

$$
\frac{\partial L}{\partial\tau}=\int_r
\left[u(r)(n-1)F_r(\tau)^{n-2}p_r(\tau)
-(1+\lambda)b(\tau)p_z(b(\tau))\frac{\partial b(\tau)}{\partial\tau}\right]p_r(r)\,dr.\tag{63}
$$

在对称均衡，真实信号 $\tau=r$ 是最优回应 [26]。逐类型的一阶条件是

$$
u(r)(n-1)F_r(r)^{n-2}p_r(r)=(1+\lambda)b(r)p_z(b(r))\frac{\partial b(r)}{\partial r}.\tag{64}
$$

单调变换给出

$$
p_r(r)=p_b(b(r))\frac{\partial b(r)}{\partial r}.\tag{65}
$$

用式（54）、（56）、（65）代入式（64），消去相同的因子可得

$$
b(r)=\frac{u(r)}{1+\lambda}.\tag{66}
$$

具体使用点击效用，

$$
u(r)=vr,\tag{67}
$$

$$
b(r)=\frac{vr}{1+\lambda}.\tag{68}
$$

形式与单一出价者一致，预算乘子 $\lambda$ 受竞价人数影响。对 $\lambda$ 求偏导，由预算约束、对手最高价分布及换元 $t=(1+\lambda)z/v$，

$$
\begin{aligned}
\frac BT&=\int_r\int_0^{vr/(1+\lambda)} zp_z(z)\,dz\,p_r(r)\,dr\\
&=\int_r\int_0^r \frac{vt}{1+\lambda}(n-1)F_r(t)^{n-2}p_r(t)\,dt\,p_r(r)\,dr.
\end{aligned}\tag{69}
$$

$$
b(r)=\frac{Br}{T\int_{r'}\int_0^{r'}t(n-1)F_r(t)^{n-2}p_r(t)\,dt\,p_r(r')\,dr'}.\tag{70}
$$

作者据此讨论人数增多时出价上升的情形。

**均匀分布特例。** 假设 CTR 在 $[0,1]$ 上均匀，

$$
p_r(r)=1,\qquad F_r(r)=r.\tag{71}
$$

$$
b(r)=\frac{Br}{T\int_0^1\int_0^{r'} (n-1)t^{n-1}\,dt\,dr'}
=\frac{Br\,n(n+1)}{T(n-1)}.\tag{72}
$$

这个特例的出价关于每次拍卖可用的平均预算 $B/T$ 成正比。作者报告竞争人数越多，最优出价越高的趋势。式（72）从 $n=2$ 到 $n=3$ 的系数均为 6，从 $n=3$ 继续增加才严格上升。

### C.3 公地悲剧

作者以点击等累计效用为首要比较指标，效用相同再比较成本。所有 $n$ 位出价者对称，各自获得 $1/n$ 的赢标概率。每个出价者力求用完预算来改善自己的效用，但共同提高出价不改变其对称份额，可能降低整体福利。

作者提出一种更节约的设想，各方将预算缩到 $B/n$，保持出价顺序因而保持展示分配。理想极端情况下，出价趋于零，随机打破平局，每人仍有 $1/n$ 的赢标概率。现实中竞价者可能通过单方提高出价抢占效用，使局面回到各自耗尽预算的竞争均衡。作者将其称为 RTB 中的公地悲剧 [16] 和囚徒困境 [32]，并认为这类现象适用于按效用单调出价的策略，详见 [46]。

## 附录 D CTR 估计精度

以 AUC 和 RMSE 衡量预测准确率，检验为利润优化的 CTR 模型是否仍具有可比精度。

| 活动 | AUC SE | AUC CE | AUC EU | AUC RR | RMSE SE | RMSE CE | RMSE EU | RMSE RR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1458 | .948 | .987 | .987 | .977 | 3.01 | 1.94 | 2.42 | 2.32 |
| 2259 | .542 | .692 | .674 | .691 | 2.01 | 1.77 | 1.76 | 1.79 |
| 2261 | .490 | .569 | .622 | .619 | 1.84 | 1.68 | 1.71 | 1.68 |
| 2821 | .511 | .620 | .608 | .639 | 2.56 | 2.43 | 2.39 | 2.46 |
| 2997 | .543 | .610 | .606 | .608 | 5.98 | 5.82 | 5.84 | 5.82 |
| 3358 | .863 | .974 | .970 | .980 | 3.07 | 2.47 | 3.32 | 2.67 |
| 3386 | .593 | .768 | .761 | .778 | 2.95 | 2.84 | 3.32 | 2.85 |
| 3427 | .634 | .976 | .976 | .960 | 2.78 | 2.20 | 2.61 | 2.34 |
| 3476 | .575 | .957 | .954 | .950 | 2.50 | 2.32 | 2.39 | 2.33 |
| 平均 | .633 | .794 | .795 | .800 | 2.97 | 2.61 | 2.86 | 2.69 |
| YOYI | .882 | .891 | .912 | .912 | 11.9 | 11.7 | 11.8 | 11.6 |

*表 9　分活动的用户响应估计性能。RMSE 的单位为 $\times 10^{-2}$。*

表 9 中基线 CE 在全部活动的 AUC 均优于 SE。EU 和 RR 的 AUC 与 CE 相近或更高，RMSE 大致可比。EU 的市场密度加权弥补了部分 SE 弱点，例如 iPinYou 活动 2261 和 YOYI。RR 在许多活动较稳定，例如 2821、3358、3386 与 YOYI，说明将交叉熵一类的梯度与市场价密度结合有价值。

## 附录 E 市场竞争建模结果

考察条件市场密度 $p_z(z,x;\phi)$。指标是平均负对数概率（ANLP）[40]，越低表示对测试市场价拟合越好。$i$ 为测试样本索引。

$$
\mathrm{ANLP}=-\frac1n\sum_{i=1}^n\log p_z(z_i,x_i;\phi).\tag{73}
$$

比较常规模型 NM [40] 与混合模型 MM [41]。NM 只用已观测市场价，MM 同时用线性回归与删失回归。本文报告线性、二次景观的结果。

| 模型 | 1458 | 2259 | 2261 | 2821 | 2997 | 3358 | 3386 | 3427 | 3476 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NM | 5.36 | 6.76 | 5.53 | 6.55 | 5.36 | 5.83 | 5.27 | 4.88 | 5.28 |
| MM | 5.78 | 7.32 | 7.02 | 7.26 | 6.70 | 7.17 | 6.14 | 6.18 | 6.02 |
| Linear | 7.54 | 7.38 | 7.28 | 7.27 | 7.28 | 7.54 | 7.50 | 7.66 | 8.01 |
| Quadratic | 6.56 | 9.18 | 9.15 | 11.4 | 6.48 | 8.50 | 6.84 | 6.95 | 6.64 |

*表 10　iPinYou 上出价景观模型的 ANLP。*

NM 的 ANLP 最优。MM 更重视输标时被删失的样本，而评价在可观测成交价上进行，因此有差异。论文据此认为，本框架优化利润时仍能学习到用于市场建模的信息。表 10 的 ANLP 数值也可直接比较各方法对已观测成交价的精度。

## 附录 F 显著性检验

对 AUC 采用单尾 Mann–Whitney U 检验 [23]。EU、RR、BM(MKT) 显著优于 SE；CE 与三者没有在 0.05 水平观察到显著差异。

| 基线 | EU | RR | BM(MKT) |
| --- | ---: | ---: | ---: |
| SE | $<10^{-6}$ | $<10^{-6}$ | $<10^{-6}$ |
| CE | 0.442676 | 0.192533 | 0.09581 |

*表 11　AUC 检验的 $p$ 值。*

RMSE 的检验见表 12 [5]。作者报告，预测值在检验中与基线显著不同。

| 基线 | EU | RR | BM(MKT) |
| --- | ---: | ---: | ---: |
| SE | $<10^{-6}$ | $<10^{-6}$ | $<10^{-6}$ |
| CE | $<10^{-6}$ | $<10^{-6}$ | $<10^{-6}$ |

*表 12　RMSE 评价的 $p$ 值。均值方向应结合表 9 的 RMSE 实际数值判断。*

| 基线 | 线性 | 二次 |
| --- | ---: | ---: |
| NM | $<10^{-6}$ | $<10^{-6}$ |
| MM | $<10^{-6}$ | $<10^{-6}$ |

*表 13　ANLP 度量下的 $p$ 值。*

ANLP 检验也显示方案与基线有显著差异。以较低为佳的绝对指标比较见表 10。

## 作者简介

- **Kan Ren** 当时为上海交通大学计算机科学系博士生，研究数据挖掘、机器学习、强化学习以及计算广告、序贯决策等应用，曾在 KDD、CIKM、ECML-PKDD、WSDM、ICDM 发表论文。
- **Weinan Zhang** 当时为上海交通大学计算机科学系助理教授，研究机器学习与数据挖掘，特别关注深度学习和强化学习在实际数据挖掘中的应用，在 KDD、SIGIR、AAAI、WWW、WSDM、ICDM、JMLR、IPM 等发表约 50 篇论文。
- **Ke Chang** 当时在卡内基梅隆大学计算机学院攻读计算数据科学硕士，获上海交通大学计算机科学学士学位，研究机器学习、数据挖掘与相关系统开发。
- **Yifei Rong** 在美团点评负责算法研发，曾在中国一家主要 DSP 领导在线广告研究，关注用户响应、画像和出价优化，在 WSDM、CIKM 等发表论文。
- **Yong Yu** 为上海交通大学计算机科学系教授，研究信息系统、网页搜索、数据挖掘和机器学习，发表论文两百余篇，曾任 WWW、RecSys、NIPS、ICML、SIGIR、ISWC 等会议程序委员会委员。
- **Jun Wang** 为伦敦大学学院信息系统与数据科学教授，在 TOIS、TKDE、WWW、CIKM、SIGIR、KDD、SIGMM、AAAI 等发表论文一百余篇，获 SIGIR 2006 博士论坛奖、ECIR 2009 和 2012、ADKDD 2014、SIGIR 2017 的最佳论文奖。
