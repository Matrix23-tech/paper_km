# 实时展示广告的反馈控制

*Feedback Control of Real-Time Display Advertising*

**作者**　Weinan Zhang、Yifei Rong、Jun Wang、Tianchi Zhu、Xiaofan Wang

**机构**　伦敦大学学院、YOYI Inc.、Big Tree Times Co.、上海交通大学

**发表**　WSDM 2016，2016 年 2 月 22–25 日，美国旧金山。本文对应 arXiv 版本。

[原论文 PDF](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising.pdf) · [论文详解](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising%20-%20%E8%AF%A6%E8%A7%A3.html) · [arXiv:1603.01055](https://arxiv.org/abs/1603.01055)

## 摘要

实时竞价（RTB）在每次广告展示机会产生时举行拍卖，改变了展示广告的采购方式。逐展示数据，例如用户 Cookie，使行为定向成为可能，大幅提高了广告活动的效果。但逐展示决策也带来一个根本问题，即关键绩效指标（KPI）波动很大，广告主难以控制投放效果和相关成本。本文提出一种 RTB 反馈控制机制，通过动态调整出价，有效控制竞价胜率和有效单次点击成本等 KPI。我们进一步给出优化框架，说明反馈机制还能优化投放。在预算约束下，将有效单次点击成本控制在最优目标值，可以最大化广告点击数。真实数据实验验证了机制在多种场景下的有效性与稳健性。该机制已部署到一个商业 RTB 平台，在线测试也表明它能够控制投放效果。

**关键词**　反馈控制、需求方平台、实时竞价、展示广告

## 1 引言

2009 年出现的实时竞价（RTB）成为展示广告的一种新模式 [22, 12]。传统流程由人工谈判或预先设定展示价格，RTB 则为每次展示举行拍卖，广告主通过需求方平台（DSP）的自动化算法出价 [33]。出价取决于每次展示的效用（例如点击或转化的可能性和经济价值）与成本（例如实际支付价格）。用户人口属性、兴趣分群和上下文等实时信息可以帮助算法评估单次机会。已有研究报告，采用实时决策的 RTB 可获得比其他线上广告形式更高的投资回报率 [31]。

RTB 能支持效果投放，但每千次展示成本（CPM）、竞价胜率（AWR）、有效单次点击成本（eCPC）和点击率（CTR）等主要 KPI 波动很大。图 1 展示两项真实活动在广泛采用的一种出价策略 [25] 下的四项指标。各指标随时间显著波动，导致广告主难以权衡成本与成效。

![两项活动的四项 KPI 波动](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-01.png)

*图 1　iPinYou 两项活动在 24 小时内的 CPM、AWR、eCPC 和 CTR。*

本文应用反馈控制理论 [2] 解决 RTB 的稳定性问题。反馈控制器广泛用于使动态变量跟踪预设目标，应用范围包括飞机方向控制 [23] 和机器人的人工智能 [26]。在 RTB 中，广告主依照需求设定 KPI 及其目标值。本文研究两类场景。效果广告关注获得一次点击的平均成本，用 eCPC 衡量。品牌广告关注目标展示的覆盖，用 AWR 作为指标。将指标测量值作为输入信号，用增益调整接下来请求的出价。我们测试常用的比例–积分–微分控制器（PID）[6] 和水位控制器（WL）[10]，在不同目标值和目标变化条件下做大规模实验。两种方法都具备控制能力，PID 的精度与稳健性更好。

我们继续研究反馈控制能否用于可控的出价优化。同一活动的 eCPC 等成效可能随广告交易平台、地理区域、PC 或移动端等渠道变化 [34]。如果从性价比低的渠道向性价比高的渠道调拨预算，就有机会改善活动整体成效 [35]。本文建立多渠道优化模型，算出各渠道的最优 eCPC 目标。实验显示，在相同预算下，活动的点击数与 eCPC 都显著改善。商业 DSP 上的现场测试也说明，该机制能在现实噪声环境中控制投放表现。

本文的贡献有三点。第一，研究 RTB 的不稳定性以及利用反馈控制的解决方法。第二，系统的离线和线上实验表明，PID 优于对照方法，几乎所有受测场景都能使指标稳定在目标附近。第三，利用本文的点击最大化模型计算 eCPC 目标，再用反馈控制跟踪，可以进一步优化出价。

第 2 节回顾 RTB 与反馈控制，第 3 节介绍方案，第 4 节报告实证研究，第 5 节讨论线上部署和测试，第 6 节讨论相关工作，第 7 节总结。

## 2 基础知识

### 2.1 实时竞价流程

RTB 生态中的主要组件按以下步骤交互，图 2 标注了对应流程。

0. 用户访问依靠广告变现的页面、视频或应用时，每个广告位向广告交易平台发出广告请求。
1. 交易平台把当前展示机会及已有的用户和上下文信息发送给广告主的 DSP 出价代理。
2. 代理结合请求信息和符合条件的广告计算出价，将广告及出价一起返回。
3. 交易平台举行拍卖，选择最高出价对应的广告。
4. 交易平台向胜出者发送赢标通知。
5. 与媒体的常规内容一起向访客展示胜出的广告。页面加载过慢会降低用户满意度 [22]，因此通常要求代理在很短时间内（例如 100 毫秒）返回出价。
6. 系统跟踪用户反馈（例如点击或转化），随后返回给赢标的广告主。RTB 生态的详细讨论见文献 [34, 31]。

### 2.2 出价策略

DSP 代理的基本任务是给收到的请求定价。决策考虑单次展示的效用（例如 CTR 或预期收入）和成本（预期成交金额）[33]。一种常见策略 [25] 用 CTR 估效用，根据出价景观 [9] 调整基础出价以反映成本，形式为

$$
b(t)=b_0\frac{\theta_t}{\theta_0}.\tag{1}
$$

其中 $\theta_t$ 是时刻 $t$ 的请求的预估 CTR，$\theta_0$ 是目标群体（如用户兴趣分群）的平均 CTR，$b_0$ 是为该群体调好的基础出价。本文采用这一策略，并用逻辑回归估计 CTR [27]。

### 2.3 反馈控制理论

反馈控制理论研究含噪动态系统的响应与调节 [2]。通常希望系统的输出跟踪一个固定或变化的参考信号。控制器监测输出并与参考值比较，把实际输出与目标之差作为误差信号反馈给控制函数。控制函数产生控制信号，执行器把它变成动态系统可以接收的输入。这样就形成闭环。飞机导航 [23] 和供水控制 [10] 等工程场景也采用这一技术跟踪固定或变化的目标。

## 3 RTB 反馈控制系统

![集成到 RTB 中的反馈控制器](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-02.png)

*图 2　RTB 系统中的反馈控制器。*

图 2 展示系统结构。DSP 代理中的出价计算器执行既有策略，控制器负责调整其计算出的出价。监测器接收交易平台的赢标通知和跟踪系统中的点击反馈，二者整体构成动态系统。监测器据此计算 AWR、eCPC 等 KPI。若目标是控制 eCPC，则将参考值与实测值之间的误差送入控制函数。输出控制信号送到执行器，用于调整原始出价。调整后的出价与广告打包为响应，发送给交易平台参加拍卖。

### 3.1 执行器

对 $t$ 时到达的请求，执行器使用当前信号 $\phi(t)$，把式（1）的基础出价 $b(t)$ 调整为 $b_a(t)$。控制信号表示出价增益，$\phi(t)=0$ 时应维持原价。本文采用指数执行器

$$
b_a(t)=b(t)\exp\{\phi(t)\}.\tag{2}
$$

这样 $\phi(t)=0$ 时 $b_a(t)=b(t)$。作者还研究了线性执行器 $b_a(t)=b(t)(1+\phi(t))$。较大的负控制信号会使线性执行器给出负价或零价，在本文场景下失去意义。指数形式能避免负价，后续实证主要报告这一形式。

### 3.2 PID 控制器

PID 控制器把误差的比例、积分和微分项线性组合 [6]。

$$
e(t_k)=x_r-x(t_k).\tag{3}
$$

$$
\phi(t_{k+1})\gets
\lambda_P e(t_k)+\lambda_I\sum_{j=1}^{k}e(t_j)\Delta t_j+
\lambda_D\frac{\Delta e(t_k)}{\Delta t_k}.\tag{4}
$$

$x_r$ 是参考值，$x(t_k)$ 是第 $k$ 次更新时的实测指标，$\Delta t_j=t_j-t_{j-1}$，$\Delta e(t_k)=e(t_k)-e(t_{k-1})$，$\lambda_P,\lambda_I,\lambda_D$ 分别是三项的权重。竞价事件是离散的，控制量适合定期更新。$\phi$、误差及参数在两次更新之间均保持不变，因而 $t_k$ 和 $t_{k+1}$ 之间式（2）使用 $\phi(t_k)$。比例项推动指标接近目标，积分项消除累积误差，微分项抑制波动。

### 3.3 水位控制器

水位控制器（WL）最初用于根据水位开关设备 [10]。

$$
\phi(t_{k+1})\gets\phi(t_k)+\gamma[x_r-x(t_k)].\tag{5}
$$

$\gamma$ 是在对数出价乘数尺度上更新 $\phi$ 的步长。WL 每轮依据当前误差调整上一轮信号，因此产生序贯控制信号。

### 3.4 为最大化点击设定参考值

反馈机制既能落实广告主的 KPI 目标，也可嵌入各种出价策略 [25, 33]，通过设定各渠道参考值自动分配预算 [17]。符合目标受众与上下文规则的请求会来自不同交易平台、用户地区或 PC 与移动设备。DSP 通常接入多个平台，在所有符合规则的库存上投放，但市场价可能显著不同 [1]。图 3 显示同一活动在多个交易平台上的 eCPC 差异。地区和设备之间也有类似差异 [34]。

![不同交易平台的有效单次点击成本](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-03.png)

*图 3　iPinYou 中不同广告交易平台的 eCPC。*

这些差异提供了优化机会。假设某 DSP 接入 A、B 两个平台，A 的 eCPC 较高，将一部分预算从 A 转向 B 可能降低活动整体 eCPC。实际可通过调低 A 的出价并调高 B 的出价来完成。下面求各平台的均衡 eCPC，作为反馈控制的参考值，使预算内的点击数最大。

设一项活动可在 $n$ 个渠道购买满足定向规则的展示。对交易平台 $i$，$\xi_i$ 是其 eCPC，$c_i(\xi_i)$ 是将该渠道的 eCPC 调至 $\xi_i$ 后，整个活动期间获得的点击数。以点击为目标，转化可以类似建模。在预算 $B$ 约束下，广告主最大化总点击 [33]。

$$
\max_{\xi_1,\ldots,\xi_n}\sum_i c_i(\xi_i).\tag{6}
$$

$$
\sum_i c_i(\xi_i)\xi_i=B.\tag{7}
$$

用 $\alpha$ 表示拉格朗日乘子。

$$
L(\xi_1,\ldots,\xi_n,\alpha)=\sum_i c_i(\xi_i)-\alpha\left[\sum_i c_i(\xi_i)\xi_i-B\right].\tag{8}
$$

对 $\xi_i$ 求偏导并令其为零。

$$
\frac{\partial L}{\partial \xi_i}=c'_i(\xi_i)-\alpha[c'_i(\xi_i)\xi_i+c_i(\xi_i)]=0.\tag{9}
$$

$$
\frac{1}{\alpha}=\frac{c'_i(\xi_i)\xi_i+c_i(\xi_i)}{c'_i(\xi_i)}
=\xi_i+\frac{c_i(\xi_i)}{c'_i(\xi_i)}.\tag{10}
$$

用 $\alpha$ 连接任意两个平台 $i,j$。

$$
\frac{1}{\alpha}=\xi_i+\frac{c_i(\xi_i)}{c'_i(\xi_i)}
=\xi_j+\frac{c_j(\xi_j)}{c'_j(\xi_j)}.\tag{11}
$$

最优条件为各渠道满足同一个边际条件，花费之和用尽预算。

$$
\frac{1}{\alpha}=\xi_1+\frac{c_1(\xi_1)}{c'_1(\xi_1)}
=\xi_2+\frac{c_2(\xi_2)}{c'_2(\xi_2)}
=\cdots=\xi_n+\frac{c_n(\xi_n)}{c'_n(\xi_n)}.\tag{12}
$$

$$
\sum_i c_i(\xi_i)\xi_i=B.\tag{13}
$$

![点击数随 eCPC 的变化](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-04.png)

*图 4　点击数与 eCPC 的关系。对各活动在完整 iPinYou 训练集上改变式（1）的 $b_0$，得到点击数和 eCPC 的配对数据。*

有足够数据时，观察发现 $c_i(\xi_i)$ 通常是平滑的凹函数。图 4 列出一些示例，基于此采用幂函数形式

$$
c_i(\xi_i)=c_i^* a_i\left(\frac{\xi_i}{\xi_i^*}\right)^{b_i}.\tag{14}
$$

$\xi_i^*$ 是训练期间活动在渠道 $i$ 的历史平均 eCPC，$c_i^*$ 是对应的历史点击数，两者直接从训练数据取得。参数 $a_i,b_i$ 拟合训练数据。把式（14）代入式（12）。

$$
\frac{1}{\alpha}=\xi_i+\frac{c_i(\xi_i)}{c'_i(\xi_i)}
=\xi_i+\frac{c_i^*a_i\xi_i^{b_i}/(\xi_i^*)^{b_i}}{c_i^*a_i b_i\xi_i^{b_i-1}/(\xi_i^*)^{b_i}}
=\left(1+\frac{1}{b_i}\right)\xi_i.\tag{15}
$$

$$
\frac{1}{\alpha}=\left(1+\frac{1}{b_1}\right)\xi_1
=\left(1+\frac{1}{b_2}\right)\xi_2=\cdots
=\left(1+\frac{1}{b_n}\right)\xi_n.\tag{16}
$$

$$
\xi_i=\frac{b_i}{\alpha(b_i+1)}.\tag{17}
$$

均衡时各渠道的平均 eCPC 可以不同。均衡的含义是调拨少量预算不会增加总点击。例如两个渠道之间转移预算，增加预算的渠道新增的点击，与减少预算的渠道损失的点击相抵（式（9））。若渠道 $i$ 的曲线较平，eCPC 增加时点击数增长缓慢，拟合出的 $b_i$ 较小。因 $b_i/(b_i+1)$ 也较小，式（17）给出相对低的最优 eCPC。

把式（14）、（17）代入预算约束（7）得到

$$
\sum_i\frac{c_i^*a_i}{(\xi_i^*)^{b_i}}
\left(\frac{b_i}{b_i+1}\right)^{b_i+1}\left(\frac{1}{\alpha}\right)^{b_i+1}=B.\tag{18}
$$

将渠道系数 $\frac{c_i^*a_i}{(\xi_i^*)^{b_i}}(\frac{b_i}{b_i+1})^{b_i+1}$ 记作 $\delta_i$ 后，简化为

$$
\sum_i\delta_i\left(\frac{1}{\alpha}\right)^{b_i+1}=B.\tag{19}
$$

该式对 $\alpha$ 没有一般闭式解。由于 $b_i$ 非负，左侧关于 $1/\alpha$ 单调递增，可用随机梯度下降或牛顿法等数值方法 [5] 求解。解出 $\alpha$ 后，使用式（17）计算各渠道的最优 eCPC $\xi_i$，并把它设为该渠道 PID 控制器在式（3）中的参考值，实现活动整体点击最大化。上述内点求导包含除以 $b_i$ 的步骤，因此需要该渠道的 $b_i>0$。

若把整个活动视为一个渠道，这套方案也可用于一般出价优化。历史数据给出最优 eCPC，再用控制器让实际 eCPC 稳定在目标附近。多渠道框架可以接入各种基础出价策略。

## 4 实证研究

本节用公开真实数据测试反馈控制机制。作者公开了[实验代码](https://github.com/wnzhang/rtbcontrol)。商业 DSP 的在线评估在第 5 节给出。

### 4.1 评价设置

**数据集。** 使用 iPinYou DSP 公开数据 [19]，包含 2013 年 10 天内的 9 个活动，共 6,475 万条竞价记录、1,950 万次展示、1.479 万次点击，花费 1.6 万元人民币。按发布者的设定，从每项活动取最后三天作测试，其余作训练。数据占用 35 GB，更多统计见文献 [34]。每一行包含拍卖特征（时间、位置、IP、媒体 URL 或域名、广告位尺寸、用户兴趣分群等）、赢标价和点击标签。拍卖特征用约 70 万维稀疏二元向量表示，作为式（1）的逻辑回归 CTR 估计器输入。赢标价是赢得拍卖的阈值，点击标签记录是否有用户反馈。

**评价流程。** 依照出价优化研究 [33, 34] 和 RTB 竞赛 [19] 的协议，把每条记录的特征发给代理，根据 pCTR 和式（1）的参数重新生成出价，与日志中的实际赢标价比较。若出价更高，代理获得展示并支付赢标价。日志中的一次点击记作回报一，未点击则支出没有带来点击。每轮两个小时，之后更新控制参数。

历史反馈广泛用于评估信息检索 [29] 与推荐系统 [13]，历史点击既是训练标签，也是评价时相关性的代理。类比到出价回放，保持用户上下文、广告创意、请求和拍卖环境固定，考察更换出价策略或加入反馈环路后，同等预算下能否获得更多点击。用户看到相同广告时，沿用历史点击标签。这一协议已用于研究与工业案例 [1, 33, 19]。

**评价指标。** 用控制系统中常见的指标 [3]。误差带为参考值上下各 10%；受控指标最终保持在此区间内即视为控制成功。上升时间（Rise）衡量首次进入误差带的速度，稳定时间（Settling）衡量从何时起持续留在带内。超调量（Overshoot）衡量超出参考值的比例；稳态均方根误差（RMSE-SS）衡量稳定后相对于目标的误差，稳态标准差（SD-SS）衡量稳定后的波动。出价优化主要看总点击数与 eCPC，同时监测展示数、AWR 与 CPM。

**实证组织。** 第 4.2 节比较指标的可控性，第 4.3 节研究参考取值对控制难度的影响，第 4.4 节分析 PID 的稳定过程和动态参考，第 4.5 节比较多交易平台的点击优化，第 4.6 节讨论 PID 调参与在线更新。

### 4.2 控制能力

对每个活动，先在训练数据上以最短稳定时间为目标调参，再到测试集评估两个控制器对两个 KPI 的控制结果。eCPC 和 AWR 的活动级结果分别见表 1、表 2，图 5 给出指标按轮次变化的曲线，水平虚线表示目标值。表中“—”表示由于未进入误差带或未稳定而无法给出结果。

| 活动 | 控制器 | 上升时间 | 稳定时间 | 超调（%） | 稳态 RMSE | 稳态标准差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1458 | PID | 1 | 5 | 7.73 | 0.0325 | 0.0313 |
| 1458 | WL | 6 | 36 | 0 | 0.0845 | 0.0103 |
| 2259 | PID | 7 | 7 | 8.03 | 0.0449 | 0.0411 |
| 2259 | WL | 6 | — | 0 | — | — |
| 2261 | PID | 3 | 23 | 17.66 | 0.0299 | 0.0294 |
| 2261 | WL | 5 | — | 0 | — | — |
| 2821 | PID | 17 | 22 | 14.47 | 0.0242 | 0.0216 |
| 2821 | WL | — | — | 0 | — | — |
| 2997 | PID | 17 | 17 | 0.75 | 0.0361 | 0.026 |
| 2997 | WL | — | — | 0 | — | — |
| 3358 | PID | 3 | 7 | 23.89 | 0.0337 | 0.0287 |
| 3358 | WL | — | — | 0 | — | — |
| 3386 | PID | 9 | 13 | 7.90 | 0.0341 | 0.0341 |
| 3386 | WL | — | — | 0 | — | — |
| 3427 | PID | 1 | 12 | 29.03 | 0.0396 | 0.0332 |
| 3427 | WL | — | — | 0 | — | — |
| 3476 | PID | 1 | 5 | 7.64 | 0.0327 | 0.031 |
| 3476 | WL | 1 | — | 17.11 | — | — |

*表 1　eCPC 的整体控制表现。按轮统计时间。*

| 活动 | 控制器 | 上升时间 | 稳定时间 | 超调（%） | 稳态 RMSE | 稳态标准差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1458 | PID | 4 | 10 | 16.86 | 0.0153 | 0.0093 |
| 1458 | WL | 3 | 7 | 0.00 | 0.0448 | 0.0231 |
| 2259 | PID | 4 | 6 | 17.08 | 0.0076 | 0.0072 |
| 2259 | WL | 1 | 13 | 3.91 | 0.0833 | 0.0113 |
| 2261 | PID | 1 | 4 | 16.39 | 0.0205 | 0.0203 |
| 2261 | WL | 1 | — | 2.02 | — | — |
| 2821 | PID | 6 | 8 | 16.44 | 0.0086 | 0.0086 |
| 2821 | WL | 1 | 3 | 5.77 | 0.0501 | 0.0332 |
| 2997 | PID | 1 | 8 | 13.68 | 0.0151 | 0.0151 |
| 2997 | WL | 1 | — | 0.00 | — | — |
| 3358 | PID | 2 | 8 | 22.08 | 0.0250 | 0.0213 |
| 3358 | WL | 1 | 7 | 0.13 | 0.0332 | 0.0211 |
| 3386 | PID | 4 | 8 | 18.85 | 0.0133 | 0.0118 |
| 3386 | WL | 1 | 5 | 2.95 | 0.0300 | 0.0291 |
| 3427 | PID | 2 | 6 | 26.63 | 0.0200 | 0.0179 |
| 3427 | WL | 3 | 13 | 0.24 | 0.0482 | 0.0257 |
| 3476 | PID | 2 | 6 | 27.15 | 0.0175 | 0.0161 |
| 3476 | WL | 1 | 7 | 1.49 | 0.0308 | 0.0271 |

*表 2　AWR 的整体控制表现。按轮统计时间。*

![eCPC 与胜率的控制曲线](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-05.png)

*图 5　eCPC 和 AWR 的控制表现。*

观察结果有五点。第一，PID 在 40 轮以内使所有活动的两项指标稳定在误差带内。第二，WL 对 eCPC 的表现较差，即便能在训练集选到合适的参数。WL 用瞬时表现反馈调整系统的平均行为，容易受到市场波动干扰。第三，WL 能控制多数活动的 AWR，但两项活动未达到目标。第四，在 AWR 上，WL 的稳态 RMSE 普遍比 PID 高、超调较小，稳态波动通常较大。较短的上升时间也常伴随较高超调。第五，CTR 估计器 AUC 较高的活动通常有较短稳定时间，AUC 的计算见文献 [34]。

> 译注：原文称 WL 的 AWR 稳态标准差总是更高。表 2 中活动 3358 是例外（WL 为 0.0211，PID 为 0.0213）。

总体上，PID 在受测 RTB 场景优于 WL。作者认为，PID 的积分项有助于减小累计误差，微分项能抑制 KPI 波动。AWR 比 eCPC 更易稳定，因为前者只取决于市场价，而后者还受 CTR 影响，用户反馈存在明显不确定性。

### 4.3 控制难度

我们在第 4.2 节基础上增加较高与较低的目标，考察参考值对难度的影响，训练和测试方法保持一致。重点是比较不同目标配置下的控制表现。

![不同目标水平下的 PID 控制难度](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-06.png)

*图 6　PID 控制难度的箱线图。*

图 6(a)、(b) 用箱线图 [20] 展示低、中、高三档 eCPC 和 AWR 参考下的稳定时间、稳态 RMSE 和标准差。目标较高时这三项指标的平均值降低。通常可以通过提高出价赢得更多展示并增加花费，从而达到较高的 eCPC 或 AWR。较高目标在这些实验中也更接近初始水平，因此调节信号带来的偏差和波动较小。WL 的结果与 PID 类似，限于篇幅未展示。

![活动 3386 在不同目标下的控制曲线](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-07.png)

*图 7　活动 3386 对 eCPC 和 AWR 设定不同参考值时的控制表现。*

图 7 给出活动 3386 在三档参考下的详细曲线。对 eCPC 和 AWR，偏离初值最远的目标最难稳定。过于激进的目标可能难以到达或导致较大波动。广告主需要在目标水平与实际控制表现之间权衡。

### 4.4 PID 稳定过程：静态与动态参考值

比例、积分、微分项可在控制周期内自动调整收敛过程 [7]。另一种经验做法是调整参考值，促使累计指标回归原始目标。例如，花掉一半预算后 eCPC 仍高于原目标，广告主可把余下阶段的目标调得更低，以便在预算耗尽前使总体 eCPC 达标。PID 的积分项能够处理这类累积偏差 [7, 28]。本节实验考察是否还有必要按实际表现显式改变参考值。

**动态参考值模型。** 为模拟广告主在预算约束下自适应设定 eCPC 和 AWR 的做法，论文提出在 $t_k$ 后更新参考值。

$$
x_r(t_{k+1})=\frac{[B-s(t_k)]x_r x(t_k)}{B x(t_k)-s(t_k)x_r}.\tag{20}
$$

$x_r$ 是原始参考值，$x(t_k)$ 是当前实际 KPI，$B$ 是总预算，$s(t_k)$ 是累计花费。在相关分母为正的可行情形下，若当前指标等于、超过或低于初始参考值，下轮目标分别维持、下调或上调。附录给出推导。把更新后的 $x_r(t_{k+1})$ 代入式（3），即可形成动态参考控制。

![动态参考下的 PID 控制轨迹](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-08.png)

*图 8　动态参考值下的 PID 控制。*

**结果与讨论。** 图 8 展示用式（20）的控制表现。活动在预算耗尽时终止。两项指标的动态参考都较激进，推动指标穿过原始目标（虚线）。这模拟了广告主在指标低于目标时提高短期目标，以便更快拉升累计表现的做法。AWR 控制接近预算耗尽时，动态参考波动尤其明显，因为剩余预算不足时，式（20）往往需要很高或很低的参考值去补偿累计差距，策略变得低效。

![动态与静态参考值的比较](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-09.png)

*图 9　PID 动态参考（dyn）与静态参考（st）的对比。*

图 9(a)、(b) 对所有活动比较两种参考值。除稳定时间，还比较稳定前已经花掉的预算。对 eCPC，动态参考没有改进控制表现。对 AWR，它能减少稳定时间和花费，但稳态精度与稳定性更差，原因是动态参考本身会引起波动。实验中的标准 PID 足以使指标趋向预设目标。其他动态参考模型可能有效，本文未作考察。

### 4.5 根据点击最大化设置参考值

第 3.4 节说明，来自各交易平台的请求面临不同竞争和 CPM。固定预算时，把各平台 eCPC 控制到各自的最优参考值，可最大化总点击。

对每个接入的交易平台建立一个 PID，按式（17）、（19）计算参考值。在每项活动的训练集上调参，用测试集评价。表 3 中所有被测试活动的各平台 eCPC 都在 40 轮内达到参考值。该方法记作 **multiple**。两种基线是给所有平台设置同一最优 eCPC 的 **uniform**，以及采用线性出价而无反馈控制的 **none** [25]。活动 2997 仅接入一个平台，因此排除。作者也测试了其他出价策略 [33, 17]，结果类似，省略这些组。

| 活动 | 交易平台 | 上升时间 | 稳定时间 |
| --- | ---: | ---: | ---: |
| 1458 | 1 | 13 | 26 |
| 1458 | 2 | 15 | 18 |
| 1458 | 3 | 13 | 13 |
| 2259 | 1 | 10 | 38 |
| 2259 | 2 | 3 | 14 |
| 2259 | 3 | 3 | 29 |
| 2261 | 1 | 3 | 30 |
| 2261 | 2 | 7 | 38 |
| 2261 | 3 | 0 | 35 |
| 2821 | 1 | 6 | 17 |
| 2821 | 2 | 3 | 10 |
| 2821 | 3 | 15 | 15 |
| 3358 | 1 | 9 | 20 |
| 3358 | 2 | 14 | 39 |
| 3358 | 3 | 26 | 26 |
| 3386 | 1 | 6 | 18 |
| 3386 | 2 | 12 | 12 |
| 3386 | 3 | 1 | 1 |
| 3427 | 1 | 16 | 16 |
| 3427 | 2 | 35 | 35 |
| 3427 | 3 | 23 | 23 |
| 3476 | 1 | 18 | 29 |
| 3476 | 2 | 22 | 28 |
| 3476 | 3 | 19 | 22 |
| 3476 | 4 | 4 | 38 |

*表 3　将各交易平台 eCPC 参考值设为点击最大化解时的控制结果。*

![出价优化的对比指标](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-10.png)

*图 10　出价优化表现。*

图 10 显示，uniform 和 multiple 的点击数与 eCPC 显著优于 none，表明控制 eCPC 可以改善预算内的点击表现。对不同平台分别设定参考值以重新分配预算后，multiple 在八项测试活动中的七项进一步超过 uniform。展示相关指标上，反馈策略主动降低出价和 CPM，尽管 AWR 下降，却可发出更多次出价，最终赢得更多展示。这说明把更多预算分给便宜的展示有机会带来更多点击，也印证了文献 [33] 的理论发现。

![多平台反馈控制的收敛过程](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-11.png)

*图 11　活动 1458 的多交易平台反馈控制。*

图 11 以活动 1458 为例给出三种方法的过程。三条水平虚线对应三个平台的目标 eCPC。各平台的 eCPC 均稳定在各自目标附近，同时 multiple 的活动整体 eCPC 低于 uniform 与 none。

### 4.6 PID 参数调节

**参数搜索。** 实验中 $\lambda_D$ 对控制结果影响较小，例如使用 $10^{-5}$ 可降低超调并略微缩短稳定时间。搜索集中在 $\lambda_P,\lambda_I$。为了避免昂贵的网格搜索，采用自适应坐标搜索。每轮固定一个参数，沿另一个参数搜索令稳定时间最短的值，每次搜索的步长按指数缩小。一般迭代三、四次即可到达局部最优，效果与网格搜索相近。

**控制量上下界。** 为 $\phi(t)$ 设定上下界有助于保持 KPI 可控。RTB 中 CTR 可能在某段时间下降，推高 eCPC。过大的负增益可能使出价进一步降到无胜出、无点击、无额外花费，后续轮次得不到反馈。实验取下界 $-2$，以免控制信号过负，取上界 $5$，以免指标过度高于参考值。

![在线重调与离线参数的对比](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-12.png)

*图 12　在线和离线更新参数时的控制。*

**在线参数更新。** DSP 运行期间，可以用刚收集的数据重新训练并替换原控制器。实验先在训练数据上初始化参数，随后在测试阶段每隔十轮更新一次（第 10、20、30 轮前），用此前全部数据和同样的搜索方法。一次重调约 10 分钟，远短于 2 小时的控制轮次。图 12 显示，从第一次在线调参后，在线版比离线版更有效地把 eCPC 控制在参考值周围，收敛更快、超调更小。切换参数时未见明显扰动或不稳定。这样可先用几小时的数据开始训练，随后根据新数据继续改善控制。

## 5 线上部署与测试

系统部署在中国的效果型移动广告平台 BigTree DSP，该平台专门做移动端程序化采买和效果优化。部署使用三台阿里云弹性计算服务器作为 DSP 出价代理，每台 Ubuntu 12.04，配有 8 核 2.30 GHz Intel Xeon E5-2630 和 8 GB 内存。控制模块用 Python、uWSGI 和 Nginx 实现。

部署 PID 控制函数并调参。取 2014 年末六周的竞价日志，做三折时间验证，每组用前一周作训练、后一周作验证，考察控制泛化。每 90 分钟更新式（4）中的控制信号和误差等控制量。取得有效、稳健的一组参数后，把含监测器和执行器的控制模块上线。

![线上 eCPC 控制和累计点击](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-13.png)

*图 13　BigTree DSP 一个移动游戏活动的线上 eCPC 和累计点击。*

图 13 显示 2015 年 1 月 7–10 日，一个 iOS 手游活动 84 小时的 eCPC 控制结果。广告主目标为 28 分人民币，约为上一周无控制的平均 eCPC 的 0.8 倍。按同样训练流程，每 90 分钟更新控制量。第一天 eCPC 由初始的 79 分降到 30 分，此后稳定在目标附近。

![线上 A/B 的相对指标](1_Feedback%20Control%20of%20Real-Time%20Display%20Advertising_files/figure-14.png)

*图 14　线上测试的相对表现。*

同期也与无反馈控制的出价代理做 A/B。两组采样率相同，竞价请求互不重叠，测试预算相同。图 14 显示，在较低的 eCPC 参考值附近稳定后，PID 获得了更多出价、更多展示（且 CTR 更高）和更多点击，表明反馈控制能改善成效。

线上比离线更具挑战。CTR 估计器更新、连接数据库的 KPI 监测、PID 控制等环节必须在市场扰动下连续运行；测试在年初进行，当时竞争变化明显；其他竞价方可以独立调整策略，也可能在受控策略改变市场后随之调整。但实际商业 DSP 成功控制住了 eCPC，验证了该反馈控制系统的效果。

## 6 相关工作

逐展示评估和出价催生了大量 RTB 研究，包括出价策略优化 [25, 33]、底价优化 [30]、交易平台拍卖设计 [4] 和广告跟踪 [11]。

为了优化出价，DSP 代理需要估计给定展示的效用和成本。逐展示 CTR 和 CVR 估计是基本组件。文献 [18] 在多个层级建模转化，缓解 CVR 的数据稀疏。文献 [24] 分析移动 RTB 的点击行为。成本侧需要建模出价景观和预测市场竞争，文献 [9] 将活动按定向规则拆为样本，再用对数正态混合模型构造活动景观。文献 [16] 通过更频繁地重建模型减少预测误差。

确定库存的价值和成本后，在预算内做出价优化。基于 CTR 或 CVR 预测，文献 [25, 18] 利用二价拍卖的诚实出价性质使用线性出价。有预算约束时，诚实出价不一定最优。文献 [33] 给出在预算内最大化 KPI（如总点击）的通用方法。文献 [31] 研究频次、最近一次展示间隔等显式规则。平滑地使用活动预算的预算节奏算法 [17] 也是 DSP 的重要问题。

部分推荐系统利用反馈维持或改善性能。文献 [21] 用 PID 更新评分，排除不公平评价，构建稳健声誉系统。文献 [32] 用自监测和自适应训练数据更新平衡计算成本与预测精度。文献 [14] 将 PID 用于推荐系统数据输入，验证了在其训练任务上的效果。

在 RTB 中，市场价、拍卖量和用户行为等动态因素同时变化，增加了反馈控制的难度。文献 [8] 讨论了效果导向的 RTB 系统，使用 WL 和基于模型的控制器调节时间区间内的展示数。文献 [15] 用反馈控制做预算节奏，以稳定转化量。本文进一步研究 PID 和 WL，覆盖效果活动重要的 eCPC 以及品牌活动重要的 AWR，并提出计算最优 eCPC 目标的模型，再用反馈控制实现活动点击最大化。

## 7 结论

本文提出 RTB 展示广告的反馈控制机制，旨在更稳健地达到广告主设定的 KPI。研究主要比较 PID 与 WL 对 eCPC、AWR 的控制。实证发现：第一，尽管 RTB 环境高度动态，两项指标均可通过反馈控制。第二，参考值影响控制速度、精度与稳定度。第三，PID 自身能使指标趋于稳定，实验所用的动态目标不需要作为提速手段。第四，通过让 eCPC 靠近优化求出的参考值，反馈控制可以实现出价优化。商业 DSP 的在线测试支持了这套机制的实用性。今后将继续研究其在预算节奏与重定向频次控制等方面的应用。

## 8 参考文献

[1] K. Amin, M. Kearns, P. Key, and A. Schwaighofer. Budget optimization for sponsored search: Censored learning in md ps. UAI, 2012.

[2] K. J. ˚ Astr¨om and P. Kumar. Control: A perspective. Automatica, 50(1):3–43, 2014.

[3] K. J. ˚ Astr¨om and R. M. Murray. Feedback systems: an introduction for scientists and engineers . Princeton university press, 2010.

[4] S. Balseiro, O. Besbes, and G. Y. Weintraub. Repeated auc tions with budgets in ad exchanges: Approximations and design. Columbia Business School Research Paper , (12/55), 2014.

[5] R. Battiti. First-and second-order methods for learnin g: between steepest descent and newton’s method. Neural computation, 4(2):141–166, 1992.

[6] S. Bennett. Development of the pid controller. Control Systems, 13(6):58–62, 1993.

[7] S. P. Bhattacharyya, H. Chapellat, and L. H. Keel. Robust control. The Parametric Approach, by Prentice Hall PTR , 1995.

[8] Y. Chen, P. Berkhin, B. Anderson, and N. R. Devanur. Real-time bidding algorithms for performance-based displ ay ad allocation. KDD, 2011.

[9] Y. Cui, R. Zhang, W. Li, and J. Mao. Bid landscape forecast ing in online ad exchange marketplace. In KDD, pages 265–273. ACM, 2011.

[10] B. W. Dezotell. Water level controller, June 9 1936. US P atent 2,043,530.

[11] R. Gomer, E. M. Rodrigues, N. Milic-Frayling, and M. Schraefel. Network analysis of third party tracking: Use r exposure to tracking cookies through search. In WI, 2013.

[12] Google. The arrival of real-time bidding. Technical re port, 2011.

[13] Y. Hu, Y. Koren, and C. Volinsky. Collaborative filterin g for implicit feedback datasets. In ICDM, 2008.

[14] T. Jambor, J. Wang, and N. Lathia. Using control theory f or stable and eﬃcient recommender systems. In WWW, 2012.

[15] N. Karlsson and J. Zhang. Applications of feedback cont rol in online advertising. In American Control Conference , 2013.

[16] K. J. Lang, B. Moseley, and S. Vassilvitskii. Handling f orecast errors while bidding for display advertising. In WWW, 2012.

[17] K.-C. Lee, A. Jalali, and A. Dasdan. Real time bid optimi zation with smooth budget delivery in online advertising. In ADKDD, 2013.

[18] K.-C. Lee, B. Orten, A. Dasdan, and W. Li. Estimating conversion rate in display advertising from past performan ce data. In KDD, 2012.

[19] H. Liao, L. Peng, Z. Liu, and X. Shen. ipinyou global rtb bidding algorithm competition dataset. In ADKDD, 2014.

[20] R. McGill, J. W. Tukey, and W. A. Larsen. Variations of bo x plots. The American Statistician , 32(1):12–16, 1978.

[21] K. Meng, Y. Wang, X. Zhang, X.-c. Xiao, et al. Control the ory based rating recommendation for reputation systems. In ICNSC, 2006.

[22] S. Muthukrishnan. Ad exchanges: Research issues. In Internet and network economics , pages 1–12. Springer, 2009.

[23] R. C. Nelson. Flight stability and automatic control , volume 2. WCB/McGraw Hill, 1998.

[24] R. J. Oentaryo, E. P. Lim, D. J. W. Low, D. Lo, and M. Finegold. Predicting response in mobile advertising wit h hierarchical importance-aware factorization machine. In WSDM, 2014.

[25] C. Perlich, B. Dalessandro, R. Hook, O. Stitelman, T. Ra eder, and F. Provost. Bid optimizing and inventory scoring in targeted online advertising. In KDD, pages 804–812, 2012.

[26] G. Peterson and D. J. Cook. Decision-theoretic layered robotic control architecture. In AAAI/IAAI, page 976, 1999.

[27] M. Richardson, E. Dominowska, and R. Ragno. Predicting clicks: estimating the click-through rate for new ads. In WWW, pages 521–530. ACM, 2007.

[28] D. E. Rivera, M. Morari, and S. Skogestad. Internal mode l control: Pid controller design. Industrial & engineering chemistry process design and development , 25(1), 1986.

[29] J. Xu, C. Chen, G. Xu, H. Li, and E. R. T. Abib. Improving quality of training data for learning to rank using click-th rough data. In WSDM, 2010.

[30] S. Yuan, B. Chen, J. Wang, P. Mason, and S. Seljan. An Empirical Study of Reserve Price Optimisation in Real-Time Bidding. In KDD, 2014.

[31] S. Yuan, J. Wang, and X. Zhao. Real-time bidding for onli ne advertising: measurement and analysis. In ADKDD, 2013.

[32] V. Zanardi and L. Capra. Dynamic updating of online recommender systems via feed-forward controllers. In SEAMS, 2011.

[33] W. Zhang, S. Yuan, and J. Wang. Optimal real-time biddin g for display advertising. In KDD, 2014.

[34] W. Zhang, S. Yuan, J. Wang, and X. Shen. Real-time biddin g benchmarking with ipinyou dataset. arXiv, 2014.

[35] W. Zhang, Y. Zhang, B. Gao, Y. Yu, X. Yuan, and T.-Y. Liu. Joint optimization of bid and budget allocation in sponsore d search. In KDD, 2012.

## 附录：动态参考值调整模型

下面推导第 4.4 节的式（20）。以 eCPC 为例，设 $\xi_r$ 是初始参考值，$\xi(t_k)$ 为 $t_k$ 前的实测 eCPC，$s(t_k)$ 为已花金额，$B$ 为总预算。当前累计点击为 $s(t_k)/\xi(t_k)$，目标点击为 $B/\xi_r$。要以总预算 $B$ 把全局 eCPC 控制在 $\xi_r$，即累计点击达到 $B/\xi_r$，剩余时间的参考值 $\xi_r(t_{k+1})$ 应满足

$$
\frac{s(t_k)}{\xi(t_k)}+\frac{B-s(t_k)}{\xi_r(t_{k+1})}=\frac{B}{\xi_r}.\tag{21}
$$

整理得到

$$
\xi_r(t_{k+1})=\frac{[B-s(t_k)]\xi_r\xi(t_k)}{B\xi(t_k)-s(t_k)\xi_r}.\tag{22}
$$

AWR 调整的推导类似，但还要用连接出价与赢标概率的胜率函数 [33]。结果形式与式（22）相同，以 $x$ 统一表示 eCPC 或 AWR 就得到第 4.4 节的式（20）。
