# 展示广告中的实时竞价：多智能体强化学习方法

*Real-Time Bidding with Multi-Agent Reinforcement Learning in Display Advertising*

**Junqi Jin、Chengru Song、Han Li、Kun Gai**（阿里巴巴集团）、**Jun Wang**（伦敦大学学院）、**Weinan Zhang**（上海交通大学）

CIKM ’18，意大利都灵，2018 年 10 月。[arXiv:1802.09756v2](https://arxiv.org/abs/1802.09756v2)，2018 年 9 月 11 日。

> **版本说明**　PDF 文件名为 *Real-Time Bidding with Multi-Agent Reinforcement Learning in E-commerce Ads*。译文标题采用该 PDF 首页的 *Real-Time Bidding with Multi-Agent Reinforcement Learning in Display Advertising*。

## 摘要

实时广告允许广告主为到访用户的每次曝光出价。为最大化广告带来的收入、投资回报率（ROI）等目标，广告主既要估计广告与用户兴趣的相关性，也要根据市场上其他广告主的出价采取策略性响应。本文用多智能体强化学习建模出价优化。为处理大量广告主，先进行聚类，再为每个簇分配一个策略性出价智能体。我们提出并实现分布式协同多智能体竞价（DCMAB），平衡竞争和合作。工业规模真实数据上的实验表明，聚类出价大幅优于单智能体和老虎机方法，协同竞价取得的整体目标也优于只追求自身利益的智能体。

**关键词**　出价优化、实时竞价、多智能体强化学习、展示广告。

## 1 引言

在线广告 [5, 9] 通过互联网触达目标受众并驱动转化。实时竞价（RTB）[26] 允许广告主在曝光产生时逐次竞价。典型交易平台采用第二价格密封拍卖 [30]，在较强假设下能够激励真实出价。实践中，最优或均衡出价受可见市场出价、预算约束、绩效目标和对手是否理性等因素影响，往往未知。因此，如何从策略上优化出价成为 RTB 的核心问题 [31]。

以往多采用统计方法，假设市场平稳，即市场分布不会因竞价者行为而变化 [1, 21, 28, 32, 33]。Zhang et al. [32] 在环境及其他竞价者平稳时求解预算约束下的最优出价；Zhu et al. [33] 用两阶段老虎机，将各时刻的决策视为独立；Cai et al. [1] 和 Wang et al. [28] 用强化学习把出价视为序列决策。现实中，广告活动之间会相互影响 [25]。既有计算方法 [21, 32] 多为单一广告主或商家优化，可能忽略或损害他方利益，也未充分利用整个广告生态的动态来改善整体效益 [28, 33]。

本文采用博弈论 [20] 和多智能体强化学习（MARL）[12]，显式建模智能体间的互动。每个智能体致力于最大化自身回报，并针对其他竞价者的策略变化作出最佳响应，使策略趋向均衡。

研究在淘宝工业环境中开展。原文记载，淘宝活跃用户超过 4 亿，RTB 交易平台日服务活跃受众过亿。据作者所知，这是最早在此类真实大规模广告数据上评估 MARL 的工作之一。以往多智能体研究大多偏理论，实验多基于模拟博弈 [12, 17]。

由于为每个商家建立智能体成本过高，我们将消费者聚类为“超级消费者”，也将商家聚类，每个商家簇由同一竞价智能体代表。建模对象包括消费者簇与竞价智能体之间、以及智能体彼此之间的交互。多个智能体同时探索会使环境非平稳、噪声增加。受 MADDPG [17] 启发，DCMAB 让每个智能体的 $Q$ 函数根据所有智能体的动作评估未来价值，以提高学习稳定性。

方案集成到并行异步处理请求的淘宝分布式工作节点架构。真实工业日志实验显示，DCMAB 优于包括线上基线在内的多种方法。只追求自身利益的均衡未必达到社会最优 [14, 27]，因此另外设计了共享总体目标的完全协同竞价。实验显示智能体可以协同达到更好的整体结果。

## 2 相关工作

**RTB 出价优化。** 出价优化为每次曝光确定恰当价格，以最大化点击、利润等指标 [26]。Perlich et al. [21] 提出基于曝光评估的线性出价，并得到实际应用。Zhang et al. [32] 发现最优出价与曝光价值可能是非线性关系。这类方法从静态角度出发，难以处理动态市场和策略行为。

可实时调整的方案常用强化学习，在约束下优化 KPI。Cai et al. [1] 用马尔可夫决策过程（MDP）沿曝光序列分配预算；Du et al. [3] 使用带约束的 MDP；Wang et al. [28] 用 DQN，以较高层次的语义信息作为状态，未考虑预算约束。这些方案服务单个广告主，将对手视为环境的一部分。另一类常见方法是匀速投放（pacing）[13, 29]，根据流量强度波动平滑开销，同样没有显式建模其他智能体动作，也难以通过协作改善均衡。

淘宝广告系统平等对待广告主，同时考虑消费者、广告主和平台的利益。广告主争夺高质量曝光，也能为用户体验而协作。本文用 MARL 统一考虑这些目标。

**多智能体强化学习。** 多智能体领域关注如何设计协作机制。Tan [25] 比较协作与独立 Q-learning，发现合理使用其他智能体信息可改善集体收益。后续工作通过共享参数 [10] 或学习通信协议 [7, 19] 促进协作。一些研究 [7, 10] 采用集中训练、分散执行，训练时可引入更多信息。MADDPG [17] 在集中式 critic 中使用其他智能体的策略，但其模拟环境可以频繁更新状态并存储转移。

淘宝广告主规模超出大多数现有方法的处理能力，单商家智能体的奖励也会非常稀疏。实际系统采用分布式工作节点并行异步处理请求。为此，本文扩展确定性策略梯度（DPG）[16, 17, 22]，一是对大量商家聚类，二是用分布式架构支持并行异步处理。

## 3 淘宝展示广告系统

淘宝广告主大多也是销售商品的商家。系统如图 1 所示。首先，从行为数据挖掘兴趣，在匹配环节从全量广告中按相关性实时召回候选，通常为数百条。与推荐不同，广告召回还须反映广告主的出价意愿，即行为定向配置。然后实时预估引擎（RTP）为合格广告预测点击率 pCTR 和转化率 pCVR。得到各候选出价后，按 $bid\times pCTR$ 降序排序，即 eCPM 机制，最后展示广告。一般 RTB 设置见 [26]。

![图 1](Real-Time%20Bidding%20with%20Multi-Agent%20Reinforcement%20Learning%20in%20E-commerce%20Ads_files/figure-1.png)

**图 1.** 淘宝展示广告系统。匹配、RTP 和排序依次处理用户请求并返回规定数量的广告。广告出现在淘宝 App 的“猜你喜欢”中，有“Hot”标记，图中用红色虚框指出，周围为推荐结果。

出价改变候选排序，进而改变消费者与商家的匹配。理想匹配让用户找到想要的商品，让商家触达有购买意图的人。平台获授权在可接受范围内调节商家的手动出价。出价是系统的重要控制变量，恰当调整可同时改善消费者、商家和平台的收益。

每次拍卖由一名消费者发起。商家根据请求信息并在预算约束下出价。赢标后展示广告，用户以 CTR 点击进入落地页，再以 CVR 购买，商品价格 $ppb$ 为商家收入。预算花满时，更高收入对应更高 ROI。商家总收入也关系到用户体验和平台长期广告收入，因为更好的匹配带来更高的商品交易总额（GMV）。广告被点击后，按广义第二价格拍卖（GSP）和按点击付费机制扣除费用 [4]。没赢标就没有奖励或费用，预算耗尽后退出余下拍卖。

展示广告竞价可以视为分回合过程 [1]。每回合含许多按顺序到达的拍卖，各自拍卖对应特定情境下的一次页面浏览。商家要在合适时机把预算分配给合适的消费者，以最大化收入或 ROI。预算有限时，自利博弈可能导致次优均衡，例如早期竞争过度、许多商家过早退出，后期竞争深度下降、匹配效率降低。系统需要在适当时机根据不同竞争环境对不同消费者调整出价。

## 4 多智能体广告竞价

本节先将 RTB 表述为随机博弈，再介绍 MARL 方法和分布式实现。

### 4.1 将 RTB 建模为随机博弈

把 RTB 写成随机博弈或马尔可夫博弈 [6]。$N$ 个智能体代表商家竞价。状态空间 $S$ 描述全部智能体，动作空间为 $A_1,\dots,A_N$。动作是出价调整比例。时刻 $t$，智能体 $i$ 用策略 $\pi_i:S_i\to A_i$ 从局部状态选择动作。下一状态由 $T:S\times A_1\times\cdots\times A_N\to\Omega(S)$ 决定，$\Omega(S)$ 是状态空间上的概率分布集合。奖励函数 $r_i:S\times A_1\times\cdots\times A_N\to\mathbb R$ 依赖状态和所有动作。初始状态来自给定分布。第 $i$ 个智能体最大化总期望折扣回报 $R_i=\sum_{t=0}^{T}\gamma^t r_i^t$，其中 $\gamma$ 是折扣，$T$ 是时域。

**智能体聚类。** 记注册商家为 $m_1,\ldots,m_n$，消费者为 $c_1,\ldots,c_l$。请求的消费者特征为 $x$。商家商品价格记作 $ppb$。逐商家建模成本太高，特定消费者与商家的交互很稀疏，智能体增多也会使探索噪声难控。因此按一天收入把商家分成 $N$ 个簇 $M_i$，按一天贡献收入把消费者分成 $L$ 个簇 $C_j$。消费者聚类既用于构建状态、计算静态特征，也帮助智能体评估来自不同簇的请求。通常 $N\ll n$、$L\ll l$。簇越多越小，越接近逐实体建模。

![图 2](Real-Time%20Bidding%20with%20Multi-Agent%20Reinforcement%20Learning%20in%20E-commerce%20Ads_files/figure-2.png)

**图 2.** 商家和消费者分别聚类。每个商家簇是一个智能体，针对不同消费者簇调整簇内商家出价。$a_{ij}$ 中 $i$ 和 $j$ 分别索引两类簇，$bratio_k$ 是商家 $k$ 的基础调整比例。

**状态。** 用从回合开始到当前为止的簇对累计成本和收入 $g_{ij}=(cost_{ij},revenue_{ij})$ 表示总体信息。它反映已花预算以安排后续拍卖，区分不同消费者簇的质量，并体现当前竞合环境。附加缓慢变化的消费者特征 $x$，例如定期更新的累计成本和收入。拼接得到 $g=[g_{11},g_{12},\ldots,g_{NL}]$ 和状态 $s=[g,x]$。各商家预算预先给定，状态保留已用和未用预算信息。见图 3。

**动作。** 商家手工为不同人群设置固定出价。不失一般性，以 $bid_k$ 表示商家 $k$ 的原始出价。平台执行 $\widehat{bid}_k=bid_k(1+\alpha)$，其中 $\alpha\in[-range,range]$，$0<range<1$，实验取 0.9。调整量 $\alpha=a_i\,bratio_k$，$a_i$ 是簇 $i$ 的网络动作，$bratio_k$ 是曝光级价值特征，由特定消费者–商家组合的 pCVR 等计算。细节见第 4.3 节。

**奖励与转移。** 奖励在智能体层定义。各自使用自己的收入则竞争，奖励相同则合作。以竞争为例，若簇 $i$ 的商家 $k$ 赢得 $C_j$ 的请求，该广告直接带来的购买收入增加智能体奖励。点击后，GSP 计算成本 $cost=pCTR_{next(k)}bid_{next(k)}/pCTR_k$，其中 $next(k)$ 是按 eCPM 排序的下一位商家。$g_{ij}$ 累加收入和成本，其变化及 $x$ 的变化构成状态转移。未赢标的商家无贡献。

框架可使用收入、费用、ROI、点击等通用奖励。本文在固定预算且假设花满的设置下用收入作为奖励，此时最大化收入也最大化 ROI。只买高 ROI 曝光且预算有剩余，也可能取得更高 ROI 但收入较低，这不是本文考察的场景。

### 4.2 多智能体强化学习出价

动作是连续的，因此采用确定性策略梯度。联合策略 $\pi=\{\pi_1,\ldots,\pi_N\}$、联合动作 $a=[a_1,\ldots,a_N]$。智能体 $i$ 的动作价值为

$$
Q_i^\pi(s,a)=\mathbb E_{\pi,T}\!\left[\sum_{t=0}^{T}\gamma^t r_i^t\mid s_0=s,a\right].
\tag{1}
$$

时序差分采用下一状态 $s'$ 和联合动作 $a'$ 的 Bellman 递推：

$$
Q_i^\pi(s,a)=\mathbb E_{r,s'}[r(s,a)+\gamma\mathbb E_{a'\sim\pi}Q_i^\pi(s',a')].
\tag{2}
$$

确定性策略用参数为 $\theta_i^\mu$ 的 actor $\mu_i$ 从状态映射到动作：

$$
a_i=\mu_i(s)=\mu_i([g,x]).
\tag{3}
$$

代入式（2），联合确定性策略 $\mu=\{\mu_1,\ldots,\mu_N\}$ 满足

$$
Q_i^\mu(s,a_1,\ldots,a_N)=\mathbb E_{r,s'}[r(s,a_1,\ldots,a_N)+\gamma Q_i^\mu(s',\mu_1(s'),\ldots,\mu_N(s'))].
\tag{4}
$$

智能体可能有不同甚至冲突的目标。纳什均衡 [11] 要求当其他智能体遵循 $\mu_{-i}^*$ 时，$\mu_i^*$ 是最佳响应，对任意 $\mu_i$ 有

$$
Q_i^{\mu^*}(s,\mu_1^*(s),\ldots,\mu_N^*(s))=Q_i^{\mu^*}(s,\mu_i^*(s),\mu_{-i}^*(s))\ge Q_i^{\mu^*}(s,\mu_i(s),\mu_{-i}^*(s)).
\tag{5}
$$

$\mu_{-i}^*$ 表示除 $i$ 外的联合策略。采用类似 [17, 23] 的交替梯度更新，固定其他智能体的参数及输出，更新第 $i$ 个智能体的 $Q$ 和策略。critic 的损失及其目标为

$$
L(\theta_i^Q)=\mathbb E_{s,a,r,s'}[(Q_i^\mu(s,a_1,\ldots,a_N)-y)^2].
\tag{6}
$$

$$
y=r_i+\gamma Q_i^{\mu'}(s',\mu'_1(s'),\ldots,\mu'_N(s')).
\tag{7}
$$

$\mu'$ 及 $Q_i^{\mu'}$ 为延迟更新的目标策略和目标 critic。转移 $(s,a_1,\ldots,a_N,r_i,s')$ 存于经验回放池 $\mathcal D$。actor 的梯度为

$$
\nabla_{\theta_i^\mu}J(\mu_i)=\mathbb E_s\left[\nabla_{\theta_i^\mu}\mu_i(s)\nabla_{a_i}Q_i^\mu(s,a_1,\ldots,a_N)\big|_{a_i=\mu_i(s)}\right].
\tag{8}
$$

### 4.3 实现与分布式架构

![图 3](Real-Time%20Bidding%20with%20Multi-Agent%20Reinforcement%20Learning%20in%20E-commerce%20Ads_files/figure-3.png)

**图 3.** DCMAB。左：状态服务器维护总体信息 $g$、消费者分布 $d$ 和静态特征 $x^q$，每隔 $T_p$ 聚合状态并更新 actor。各簇对 $\mu_i([g,x_j])$ 乘曝光级 $bratio_k$ 得到调整比例。右：每个智能体有独立的 actor 和 $Q$ 网络。$Q$ 除了状态和联合动作还接收 $d$。

常规 DPG 在每次转移后存储经验，但实际 RTB 由多个工作节点并行异步处理请求，跨节点合并困难。状态变化很频繁，为每次曝光存经验也不必要。本文让状态/经验更新和动作执行采用不同频率。每隔 $T_p$ 跨节点聚合状态并存储转移，一周期内有很多请求，每次拍卖仍实时产生动作。这使工业计算资源足以完成周期级合并，critic 更新和 actor 执行采用不同粒度。

**计算效率与出价粒度。** 状态按周期更新。消费者特征 $x$ 的静态部分在周期开始前取得，实时 pCVR 等只有请求到达才能计算。最终调整量分解为周期级 $a_i=\mu_i([g,x])$ 和逐曝光的 $bratio_k=pCVR_k/pCVR_k^{avg}$。其中 $pCVR_k$ 在具体商家与消费者层计算，分母为商家过去七天平均 pCVR。这让高质量曝光获得细粒度调整 [33]。前者对簇内商家做粗调，后者区分同簇商家及实时价值。

周期开始前为每个消费者计算动作依然过于昂贵，因此用消费者簇。构建 $x^q=[x_1,\ldots,x_L]$，$x_j$ 包含维度为 $L$ 的簇独热编码和历史收入、成本，以增强区分能力。每周期为每个簇对预计算 $a_{ij}=\mu_i([g,x_j])$。周期内按请求的簇对选择 $a_{ij}$，与 $bratio_k$ 相乘，并裁剪为 $\alpha=\min\{\max\{a_{ij}bratio_k,-range\},range\}$。最后执行 $\widehat{bid}_k=bid_k(1+\alpha)$。式（3）相应以 $a_{ij}$ 和 $x_j$ 代替 $a_i$ 和 $x$。

**曝光级信息聚合。** 每隔 $T_p$ 写回放转移，故聚合周期内的所有曝光。记 $d_{ij}$ 为动作 $a_{ij}$ 的执行次数除以全部执行次数，把 $d=[d_{11},d_{12},\ldots,d_{NL}]$ 随转移保存。critic 扩展为 $Q(s^q,a_1^q,\ldots,a_N^q,d)$，其中 $s^q=[g,x^q]$、$a_i^q=[a_{i1},\ldots,a_{iL}]$。这样既基于消费者分布和特征进行周期级预算分配，又能利用各次曝光的实时 pCVR。更新规则如下：

$$
y=r_i+\gamma Q_i'(s^{q\prime},a_1^{q\prime},\ldots,a_N^{q\prime},d')\Big|_{a_o^{q\prime}=[\mu_o'([g',x_1']),\ldots,\mu_o'([g',x_L'])]}.
\tag{9}
$$

$$
L(\theta_i^Q)=(y-\gamma Q_i(s^q,a_1^q,\ldots,a_N^q,d))^2.
\tag{10}
$$

$$
\nabla_{\theta_i^\mu}J\approx\sum_j\nabla_{\theta_i^\mu}\mu_i([g,x_j])\nabla_{a_{ij}^q}Q_i(s^q,a_1^q,\ldots,a_N^q,d).
\tag{11}
$$

> **译注**　式（10）保留 PDF 中当前 $Q$ 项前的 $\gamma$。它与式（6）的写法不同。

#### 算法 1 DCMAB

1. 为每个智能体 $i$ 初始化 critic $Q_i$、actor $\mu_i$，将二者参数复制到各自的目标网络。初始化经验池 $\mathcal D$。
2. 对每个回合，初始化探索随机过程 $\mathcal N$，读取全部智能体的初始状态。
3. 对每个时步，计算各簇动作 $a_i^q$ 并加上探索噪声 $\mathcal N_t$。
4. 分布式节点并行处理本周期拍卖。逐曝光计算 $bratio$，与簇动作合成 $\alpha$ 并执行，记录奖励、费用及分布 $d$。
5. 聚合上一周期奖励和成本，得到 $r_i$ 和下一状态 $s^{q\prime}$，将转移存入回放池，推进到新状态。
6. 对各智能体随机抽取 $S$ 条转移。用式（9）和式（10）更新 critic，用式（11）更新 actor，以 $\theta'\leftarrow\tau\theta+(1-\tau)\theta'$ 软更新目标网络，返回步骤 3 直至回合结束。

**近似线上的离线模拟器。** 离线模拟可加快强化学习研究。为便于后续部署，作者按与线上相同的上下游数据流设计模拟器，分布式节点满足在线服务的工程需求。论文实验全部来自模拟器。作者当时正在向线上迁移，计划进行 A/B 测试。

## 5 实验

数据来自淘宝 App 首页“猜你喜欢”，其中有三个展示广告位和数百个推荐位。日志含市场实际出价、已展示广告的用户反馈与转化，可回放训练和测试 DCMAB。类似设置见 [1, 21, 28, 32, 33]。

### 5.1 数据集与评估设置

**数据。** 从生产日志回放请求流程，利用 pCTR、pCVR、ppb 模拟消费者行为，从而计算状态和奖励。训练集为 2018-01-10 前三小时均匀抽取的 1/20，测试集为 2018-01-11 对应抽样。反事实请求没有实际反馈，因此训练、测试均在模拟器进行，报告测试结果。

预算无限时商家只需把出价调到最高。为检验跨时段分配，先让商家按手动出价、无限预算参拍，累计成本 $CT$，再取其一定比例作为预算，设置类似 [32]。训练有 203,195 次曝光，在 $CT$ 和 $CT/3$ 下收入分别为 18,532 和 5,300 元。测试有 212,910 次曝光，分别为 18,984 和 5,347 元。数据涉及 150,134 名消费者及 294,768 名商家。预算耗尽的商家退出，市场深度随之下降。

**指标。** 比较固定预算下各智能体及整体的收入、ROI 和 CPA。本文定义 $CPA=cost/click$，实际是每点击成本。目标是给定预算下提高收入，并分析不同奖励对最终均衡的影响。

**评估流程。** 工作节点并行处理请求。按第 4.1 节，取 $range=0.9$，出价范围 $[0.1bid,1.9bid]$，通过算法 1 的式（9）至（11）寻找式（5）的策略。各拍卖 eCPM 前三名赢标。模型出价改变后，不能观测各广告在新排名下的实际反馈，因此用 $cost_kpCTR_k$ 作期望开销，用 $pCTR_kpCVR_kppb_k$ 作期望收入，$cost_k$ 按 GSP 计算。系统采用 40 节点集群，每节点配置 Intel Xeon E5-2682 v4 2.50 GHz、16 核、250 GB 内存和 CentOS，模型用分布式 TensorFlow 实现。线上部署只需用实际反馈取代期望奖励。

**回合长度。** 状态每小时更新，评估使用三小时拍卖，回合长度为三步。训练中的 203,195 次曝光对应曝光级动作执行。40 个分布式节点上每项训练约需四小时。

### 5.2 对比方法

在相同设置下比较下列方法。除人工出价外，均用神经网络作近似函数。上下文老虎机也有奖励估计 critic。各 critic 两层隐藏层均为 100 单元，将状态输入第一层、动作接入第一隐藏层。actor 各两层、每层 300 单元，从状态输出动作。隐藏层使用 ReLU，actor 输出 tanh，critic 输出线性。

- **Manual。** 人工凭经验设置的真实出价。
- **Contextual Bandit [15]。** 每步独立优化，使用曝光上下文调价。为公平也纳入其他智能体动作，但无法优化跨时段预算。
- **A2C [2, 18, 24]。** 无经验回放的同策略 actor–critic，critic 不接收其他智能体动作。
- **DDPG [16]。** 有经验回放的离策略方法，critic 不接收其他智能体动作。
- **DCMAB。** 扩展 MADDPG [17]，聚类智能体并改造 actor、critic 适配分布式平台。critic 接收全部智能体动作。

### 5.3 超参数调节

#### 5.3.1 聚类方法

请求按条件从 $n$ 家商家选出 $n_c\ll n$ 家参加拍卖，商家每出现一次记为一次参拍。按训练收入排序，将商家切分成参拍次数大致相等的簇，平衡簇间竞争。收入高的簇一般商家更少但贡献收入更多，因为高收入商家参拍更频繁。消费者同样按贡献收入排序，使每簇请求占比均衡。业务可加入其他特征，本文以收入示例。聚类在训练前用近期日志完成，以及时更新。

![图 4](Real-Time%20Bidding%20with%20Multi-Agent%20Reinforcement%20Learning%20in%20E-commerce%20Ads_files/figure-4.png)

**图 4.** 三个商家簇中的商家数量占比及总收入占比。

#### 5.3.2 簇数

理论上，增多簇数、缩小簇可提供更多调整组合。比较 $\{1,2,3,4,5,10,30\}$ 个簇。Coord 用流量总收入作为共同奖励，Self-Interest 用本簇收入。两者均用总收入评估。图 5(a) 横轴是簇数，纵轴是总收入，曲线为平均回合奖励，色带为标准差。三个或四个簇时表现较好。由一增至三时表现改善，由四增至三十时表现下降。许多智能体在早期激烈竞价、过早退出，容易陷入较差的均衡。本可在早期降低出价，等到后期参与更便宜的拍卖。后续固定为三个簇。

![图 5](Real-Time%20Bidding%20with%20Multi-Agent%20Reinforcement%20Learning%20in%20E-commerce%20Ads_files/figure-5.png)

**图 5.** 总收入（人民币）随智能体数（a）与预算比例（b）的变化。

#### 5.3.3 预算搜索

固定三个商家簇，比较共享奖励的 DCMAB 和人工出价。预算从无限预算参照支出的三分之一调到全量，各设置实际花费均超过给定预算的 99%，因此更高收入更好。协同 DCMAB 通过更好的预算分配，在低预算下仍保持更高收入。人工出价随预算提高而收入增加，因为更多商家可持续参拍并展示广告。

### 5.4 实验结果

#### 5.4.1 性能比较

固定三组商家和消费者、预算 $CT/3$。各簇用本回合自身收入作为奖励。表 2 给出收敛表现，最近 50 个回合无提升视为收敛。每种方法重复四次，报告各簇及总收入的均值、标准差。

**表 2.** 自利竞价智能体的收入（人民币）。

| 方法 | 簇 1 | 簇 2 | 簇 3 | 整体 |
| --- | --- | --- | --- | --- |
| Manual | 231 | 817 | 4299 | 5347 |
| Bandit | 281 ± 21 | 1300 ± 50 | 4422 ± 171 | 6003 ± 123 |
| A2C | 238 ± 7 | 872 ± 104 | 7365 ± 2387 | 8477 ± 2427 |
| DDPG | 1333 ± 1471 | 7938 ± 2538 | 7087 ± 4311 | 16359 ± 1818 |
| DCMAB | 1590 ± 891 | 4763 ± 721 | 11845 ± 1291 | 18199 ± 757 |

按帕累托改进 [8] 定义，某簇收益增加时不损害他簇收益。除 DDPG 外，DCMAB 相对其余方法实现了帕累托改进。DDPG 相对人工和老虎机实现帕累托改进。DDPG 和 DCMAB 表现优于同策略 A2C，说明经验回放有用。相比老虎机，A2C、DDPG 和 DCMAB 展示了跨小时分配预算的重要性。人工出价最差。

DCMAB 和 DDPG 收敛到不同均衡。DCMAB 中簇 1 和簇 3 收入更高，DDPG 则在簇 2 更好。DCMAB 总收入 18,199 元，高于 DDPG 的 16,359 元，对应更好的整体商品–消费者匹配效率。各簇和总收入的标准差也更低，说明把全部动作纳入 critic 有助于更稳定的均衡。

**表 1.** 自利竞价的 ROI、CPA 和成本率。

| 方法 | 簇 1 ROI | 簇 1 CPA | 簇 1 COST | 簇 2 ROI | 簇 2 CPA | 簇 2 COST | 簇 3 ROI | 簇 3 CPA | 簇 3 COST | 整体 ROI | 整体 CPA | 整体 COST |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Manual | 100.00% | 100.00% | 99.65% | 100.00% | 100.00% | 99.71% | 100.00% | 100.00% | 99.42% | 100.00% | 100.00% | 99.52% |
| Bandit | 121.38% | 82.43% | 99.87% | 159.41% | 62.73% | 99.53% | 102.63% | 97.39% | 99.64% | 112.14% | 84.23% | 99.63% |
| A2C | 103.30% | 96.57% | 99.39% | 106.85% | 93.58% | 99.60% | 170.91% | 58.55% | 99.66% | 158.38% | 68.09% | 99.62% |
| DDPG | 577.87% | 17.27% | 99.51% | 976.80% | 10.23% | 99.18% | 164.29% | 60.85% | 99.76% | 305.75% | 24.26% | 99.58% |
| DCMAB | 690.18% | 14.46% | 99.38% | 584.63% | 17.10% | 99.43% | 275.11% | 36.34% | 99.57% | 340.38% | 24.84% | 99.51% |

表 1 的 ROI 和 CPA 按人工出价归一化。ROI 是商家收入除以付给平台的费用。CPA 是费用除以点击，离线点击数用 $\sum pCTR$。COST 为实际成本占预算的比例，几乎所有预算均花满。DCMAB 在簇 1、簇 3 和整体的 ROI 最高，在簇 1 与簇 3 的 CPA 更低。原文另称整体 CPA 也更低，但表 1 中整体 DDPG 为 24.26%，DCMAB 为 24.84%。

![图 6](Real-Time%20Bidding%20with%20Multi-Agent%20Reinforcement%20Learning%20in%20E-commerce%20Ads_files/figure-6.png)

**图 6.** 各簇和整体的学习曲线，与基线对比。收入单位为人民币。

图 6 中 DCMAB 比 DDPG 收敛更稳定，表明在动作价值中考虑所有智能体动作有效。DCMAB 和 DDPG 学得比 A2C 与老虎机更快，体现确定性策略梯度结合经验回放的优点。

#### 5.4.2 协同与自利

研究预算花满时奖励设定对均衡的影响。Self-Interest 用各自收入，Coord 用相同的总收入，表示完全协同。表 3 和图 7(a) 表明完全协同总收入更高。簇 1、2 的收入减少，簇 3 大幅增加，整体收入提高。这显示了框架协调智能体实现更好整体效益的能力。

**表 3.** 自利与完全协同的收入（人民币）。

| 方法 | 簇 1 | 簇 2 | 簇 3 | 整体 |
| --- | --- | --- | --- | --- |
| Self-Interest | 1590 ± 891 | 4763 ± 721 | 11845 ± 1291 | 18199 ± 757 |
| Coord | 1185 ± 1359 | 698 ± 100 | 17617 ± 2583 | 19501 ± 1144 |

**表 4.** 不同协同范围的收入（人民币）。

| 方法 | 簇 1 | 簇 2 | 簇 3 | 整体 |
| --- | --- | --- | --- | --- |
| All Manual | 231 | 817 | 4299 | 5347 |
| 1 PartiallyCoord | 4040 ± 2732 | 806 ± 28 | 4157 ± 145 | 9004 ± 2728 |
| 2 PartiallyCoord | 3370 ± 218 | 7088 ± 395 | 4110 ± 16 | 14569 ± 195 |
| Fully Coord | 1185 ± 1359 | 698 ± 100 | 17617 ± 2583 | 19501 ± 1144 |

![图 7](Real-Time%20Bidding%20with%20Multi-Agent%20Reinforcement%20Learning%20in%20E-commerce%20Ads_files/figure-7.png)

**图 7.** （a）自利与完全协同对比。（b）逐步增加协同参与者。回合奖励为收入（人民币）。

再分析在其他簇保持人工出价时，逐步引入以总收入为奖励的学习智能体。Manual 表示都用人工出价，Coord1 只有簇 1 学习，Coord2 是簇 1、2 学习，Coord 为全部学习。Coord1 相对 Manual，总收入从 5,347 升至 9,004，主要来自簇 1 从 231 增至 4,040，而另外两簇分别从 817 到 806、从 4,299 到 4,157。这体现框架可按实际需要调节协同范围。

Coord2 的收入相比人工出价主要由簇 1 从 231 增至 3,370、簇 2 从 817 增至 7,088 带动，簇 3 略降。相比 Coord1，整体从 9,004 增至 14,569，簇 2 从 806 增至 7,088，但簇 1 从 4,040 降至 3,370，说明流量重分配带来整体收益时也可能影响个别智能体。

完全协同收入最高。簇 1、2 对此前的收益作出让步，流量重新分配释放了簇 3 的潜力，整体从 14,569 增至 19,501。逐步协同显示 DCMAB 可令智能体为预定义全局目标合作。从系统视角看，更高总收入体现了更好的用户–商品匹配。长期看，也会鼓励商家提高经营效率并提供更好的商品。

## 6 结论

本文为展示广告 RTB 提出分布式协同多智能体竞价 DCMAB。作者将联合竞价中的商家交互纳入优化，利用其他智能体动作、历史拍卖特征、用户反馈和预算约束。可灵活支持完全自利或完全协同。全平台可通过协同寻求更好的整体均衡，兼顾用户、商家和平台。方案在生产规模分布式工作架构中实现，可并行异步处理拍卖。离线实验优于采用单智能体强化学习的基线。共享完全协同奖励时，智能体可共同优化整体目标。作者当时正准备线上部署，并计划针对淘宝移动展示广告进行实时 A/B 测试。

## 致谢

感谢 Jian Xu、Qing Cui 和 Lvyin Niu 的帮助与建议。

## 参考文献

[1] Han Cai, Kan Ren, Weinan Zhang, Kleanthis Malialis, Jun Wang, Yong Yu, and Defeng Guo. 2017. Real-Time Bidding by Reinforcement Learning in Display Advertising. In 10th WSDM. ACM, 661–670.

[2] Thomas Degris, Patrick M Pilarski, and Richard S Sutton. 2012. Model-free reinforcement learning with continuous action in practice. In ACC, 2012. IEEE.

[3] Manxing Du, Redouane Sassioui, Georgios Varisteas, Mats Brorsson, Omar Cherkaoui, et al. 2017. Improving Real-Time Bidding Using a Constrained Markov Decision Process. In ICADMA. Springer, 711–726.

[4] Benjamin Edelman, Michael Ostrovsky, and Michael Schwarz. 2007. Internet advertising and the generalized second-price auction: Selling billions of dollars worth of keywords. American economic review 97, 1 (2007), 242–259.

[5] David S Evans. 2009. The online advertising industry: Economics, evolution, and privacy. Journal of Economic Perspectives 23, 3 (2009), 37–60.

[6] Arlington M Fink et al. 1964. Equilibrium in a stochastic n-person game. Journal of science of the hiroshima university, series ai (mathematics) 28, 1 (1964), 89–93.

[7] J. Foerster, I. A. Assael, N. de Freitas, and S. Whiteson. 2016. Learning to communicate with deep multi-agent reinforcement learning. In NIPS. 2137–2145.

[8] Drew Fudenberg and Jean Tirole. 1991. Game Theory Cambridge MA.

[9] Avi Goldfarb and Catherine Tucker. 2011. Online display advertising: Targeting and obtrusiveness. Marketing Science 30, 3 (2011), 389–404.

[10] Jayesh K Gupta, Maxim Egorov, and Mykel Kochenderfer. 2017. Cooperative multi-agent control using deep reinforcement learning. In AAMAS. Springer.

[11] Junling Hu and Michael P. Wellman. 2003. Nash Q-learning for general-sum stochastic games. In JMLR.., 1039–1069.

[12] Junling Hu, Michael P Wellman, et al. 1998. Multiagent reinforcement learning: theoretical framework and an algorithm.. In ICML, Vol. 98. Citeseer, 242–250.

[13] Kuang-Chih Lee, Ali Jalali, and Ali Dasdan. 2013. Real time bid optimization with smooth budget delivery in online advertising. In 7th ADKDD. ACM, 1.

[14] Joel Z Leibo, Vinicius Zambaldi, Marc Lanctot, Janusz Marecki, and Thore Graepel. 2017. Multi-agent Reinforcement Learning in Sequential Social Dilemmas. In 16th AAMAS. 464–473.

[15] Lihong Li, Wei Chu, John Langford, and Robert E Schapire. 2010. A contextualbandit approach to personalized news article recommendation. In 19th WWW.

[16] Timothy P Lillicrap, Jonathan J Hunt, Alexander Pritzel, Nicolas Heess, Tom Erez, Yuval Tassa, David Silver, and Daan Wierstra. 2015. Continuous control with deep reinforcement learning. arXiv preprint arXiv:1509.02971 (2015).

[17] Ryan Lowe, Yi Wu, Aviv Tamar, Jean Harb, OpenAI Pieter Abbeel, and Igor Mordatch. 2017. Multi-agent actor-critic for mixed cooperative-competitive environments. In NIPS. 6382–6393.

[18] Volodymyr Mnih, Adria Puigdomenech Badia, Mehdi Mirza, Alex Graves, Timothy Lillicrap, Tim Harley, David Silver, and Koray Kavukcuoglu. 2016. Asynchronous methods for deep reinforcement learning. In ICML. 1928–1937.

[19] Igor Mordatch and Pieter Abbeel. 2017. Emergence of grounded compositional language in multi-agent populations. arXiv preprint arXiv:1703.04908 (2017).

[20] Noam Nisan, Tim Roughgarden, Eva Tardos, and Vijay V Vazirani. 2007. Algorithmic game theory. Vol. 1. Cambridge University Press Cambridge.

[21] Claudia Perlich, Brian Dalessandro, Rod Hook, Ori Stitelman, Troy Raeder, and Foster Provost. 2012. Bid optimizing and inventory scoring in targeted online advertising. In 18th SIGKDD. ACM, 804–812.

[22] David Silver, Guy Lever, Nicolas Heess, Thomas Degris, Daan Wierstra, and Martin Riedmiller. 2014. Deterministic policy gradient algorithms. In ICML.

[23] S. Singh, M. Kearns, and Y. Mansour. 2000. Nash convergence of gradient dynamics in general-sum games. InProceedings of the Sixteenth conference on Uncertainty in artificial intelligence. Morgan Kaufmann Publishers Inc., 541–548.

[24] Richard S Sutton and Andrew G Barto. 1998. Reinforcement learning: An introduction. Vol. 1. MIT press Cambridge.

[25] Ming Tan. 1993. Multi-agent reinforcement learning: Independent vs. cooperative agents. In 10th ICML. 330–337.

[26] Jun Wang, Weinan Zhang, and Shuai Yuan. 2016. Display advertising with real-time bidding (RTB) and behavioural targeting. arXiv:1610.03013 (2016).

[27] Xiaofeng Wang and Tuomas Sandholm. 2003. Reinforcement learning to play an optimal Nash equilibrium in team Markov games. In NIPS. 1603–1610.

[28] Yu Wang, Jiayi Liu, Yuxiang Liu, Jun Hao, Yang He, Jinghe Hu, Weipeng Yan, and Mantian Li. 2017. LADDER: A Human-Level Bidding Agent for Large-Scale Real-Time Online Auctions. arXiv preprint arXiv:1708.05565 (2017).

[29] Jian Xu, Kuang-chih Lee, Wentong Li, Hang Qi, and Quan Lu. 2015. Smart pacing for effective online ad campaign optimization. In 21st SIGKDD. ACM, 2217–2226.

[30] Shuai Yuan, Jun Wang, Bowei Chen, Peter Mason, and Sam Seljan. 2014. An empirical study of reserve price optimisation in real-time bidding. In 20th SIGKDD.

[31] Shuai Yuan, Jun Wang, and Xiaoxue Zhao. 2013. Real-time bidding for online advertising: measurement and analysis. In 7th ADKDD. ACM, 3.

[32] Weinan Zhang, Shuai Yuan, and Jun Wang. 2014. Optimal real-time bidding for display advertising. In 20th SIGKDD. 1077–1086.

[33] Han Zhu, Junqi Jin, Chang Tan, Fei Pan, Yifan Zeng, Han Li, and Kun Gai. 2017. Optimized cost per click in taobao display advertising. In 23rd SIGKDD. ACM.
