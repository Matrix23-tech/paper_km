# LinkedIn 定向在线广告的预算节奏控制

*Budget Pacing for Targeted Online Advertisements at LinkedIn*

Deepak Agarwal、Souvik Ghosh、Kai Wei、Siyu You，LinkedIn。KDD 2014，纽约，1613–1619 页。[论文 DOI](https://doi.org/10.1145/2623330.2623366) · [原论文 PDF](Budget%20Pacing%20for%20Targeted%20Online%20Advertisements%20at%20LinkedIn.pdf)

## 摘要

定向在线广告是许多互联网公司的主要收入来源。业界通常对每次展示机会使用广义第二价格拍卖（GSP），决定广告的排序。当广告主的预算有限时，这种逐场贪心的做法对广告主和发布平台都不是最优的。表现好的广告主往往很快退出拍卖市场，使广告主体验和发布平台收入都受到影响。本文介绍一种改进广告投放系统的方法，在系统中加入能够感知整体流量供给规律的预算节奏控制组件。这套系统使广告主和发布平台都受益。我们用在 LinkedIn 广告业务上开展的实验展示该组件的收益。

**分类。** H.1.0 信息系统，模型与原理（一般）。

**关键词。** 预算节奏控制、定向在线广告、广义第二价格拍卖。

## 1 引言

定向广告是许多互联网公司的重要收入来源。会员访问网站时会看到广告。会员资料可以包括地理位置、年龄、性别等人口属性。广告主可以指定一组属性，定向到符合这些属性的用户群。创建广告活动时，广告主需要设定广告素材、目标会员群、出价和每日预算。文献 [7, 18] 介绍了许多互联网公司用来决定展示哪些广告的广义第二价格拍卖（GSP）。每次有展示机会时，系统根据出价对有资格参与的广告活动排序，胜者按第二高出价支付。

独立执行的第二价格拍卖是一种贪心算法。广告活动参加每一次符合条件的拍卖，直到用完每日预算。所谓符合条件，是指这次展示机会对应的会员属于广告活动定向的群体。预算一旦用完，该活动当天余下时间便退出拍卖市场。这个机制试图独立地最大化每次展示带来的收入，因此存在几个实际问题。

- 表现好的活动往往很快耗尽预算，在一天开始不久就退出市场。
- 广告主实际覆盖的会员可能偏离其目标受众的构成。
- 随着活动退出，拍卖竞争减弱。在第二价格拍卖中，竞争减弱会降低平台收入。
- 广告投放系统收到最新花费数据有时存在延迟。消耗过快的活动可能超出预算。平台超额投放的展示本可以用于获得收入。

本文的预算节奏算法改善这些问题，目标是让各活动的展示在一个预算日内合理分布。为此，系统考虑整体流量的时间分布。对每个活动，先预测一天内符合条件的展示机会，再根据该预测制订分配计划，使计划花费与合格流量成比例。运行时持续监控各活动的支出。活动花费快于计划时，系统限制其参与部分拍卖。

算法会减慢超前消耗活动的支出速度，延长其在线时间，缓解上面的问题。许多广告主希望看到这种能力，因为它让活动覆盖更多样的目标受众。活动留在市场中的时间也变长，在 GSP 拍卖中为其他活动提供更高的竞争支持，从而改善平台收入指标。

下文介绍 LinkedIn 已实现和部署的系统，以及验证这些结论的实验。定向广告是 LinkedIn 的重要收入来源，详见 [2]。会员访问 LinkedIn.com 时会收到广告，广告主可以按展示（CPM）或按点击（CPC）付费。LinkedIn 有丰富的会员数据，支持按地理位置、行业、公司、教育经历、职业技能等属性定向，也支持按关注公司、加入群组等站内活动定向。广告主可以组合属性来定义会员群。广告以预期收入为排序依据执行 GSP，获胜者的支付使该展示的预期收入等于第二名广告对应的预期收入。

系统部署在 LinkedIn 的两种广告产品中。

- **Direct Ads。** 广告主通过网页界面自助创建活动。广告展示在 LinkedIn.com 的许多页面，例如首页顶部或侧栏、资料页与联系人页面。Direct Ads 只出现在桌面端。
- **Sponsored Status Update（SSU，赞助动态）。** 广告内容进入会员动态流。自然动态包括会员联系人发布的内容、其群组中的内容及其关注公司的更新。公司可以付费把动态推给尚未关注公司的目标会员。这些动态本来会自然出现在已关注该公司的会员动态流中。广告主可通过网页自助创建活动，也可与销售人员联系。动态流和其中的 SSU 覆盖桌面、手机及平板。

第 2 节详细介绍算法，第 3 节讨论 LinkedIn 的工程实现，第 4 节介绍实验设计和结果。Direct Ads 和 SSU 处在不同的发展阶段，市场情况也不同，因此预算节奏带来的收益有所区别。

### 1.1 相关文献

定向广告与 AdWords 问题有很多共通之处。AdWords 又称搜索广告，广告主针对搜索关键词投放。研究涵盖拍卖的博弈论性质 [7, 18, 4]、广告主如何优化预算 [9] 或挑选有利可图的关键词 [16]，以及搜索引擎平台如何最大化收入 [13, 10, 8, 12]。

AdWords 问题推广了在线二分图匹配。[13] 说明，贪心投放算法在最坏情况下的竞争比为 $1/2$。Goel 与 Mehta [10] 发现，在随机排列输入和独立同分布输入模型下，贪心算法的竞争比为 $1-1/e$。Mehta 等人 [13] 提出一个简单的确定性算法，达到最优竞争比 $1-1/e$。其他工作也研究了在搜索广告中最大化收入或相关性的实际问题，例如 [15, 11]。

基于会员人口属性的定向广告在许多方面与 AdWords 不同。AdWords 中，关键词是很细的定向单元，广告主能针对每个关键词设置不同出价。LinkedIn 一类定向广告的出价粒度更粗，广告主为同一目标群内的全部会员设置同一个出价。这增加了问题的复杂性，也使取得理论保证更困难。

Mehta 等人 [13, 6, 1] 建议每场拍卖都用调整后的活动出价。当市场竞争较弱时，接近耗尽预算的活动的折扣出价可能降到很低。拍卖往往设有底价 [14]，限制广告主的最低出价和支付。底价限制折扣能降到什么程度，因此调整出价可能起不到延长活动在线时间的作用。本文采用概率限流，随机选出部分场次，让消耗过快的活动在这些拍卖中暂停参与。

本文的主要贡献是开发并部署了一种简单的新算法，改善定向广告的广告主体验和平台收入，并通过真实环境的实验展示该算法的收益。

## 2 节奏控制算法

设 $S$ 为全体会员集合。活动 $i$ 定向于 $S$ 的子集 $S_i$，出价为 $b_i$，每日预算为 $d_i$。把一天等分为 $T$ 个时间窗口。对于 $0\le t<T$，$s_{i,t}$ 表示活动 $i$ 从当天开始到窗口 $t$ 起点的累计花费。先预测该活动在各窗口内符合条件的展示量，$f_{i,t}$ 表示截至窗口 $t$ 起点的累计预测展示量。根据各窗口预计的有效流量占比分配预算。因此，从当天开始到窗口 $t$ 起点的累计计划花费为

$$
a_{i,t}:=\frac{f_{i,t}}{f_{i,T}}d_i.
\tag{1}
$$

其中 $f_{i,T}$ 为活动 $i$ 全天符合条件的预测展示总量。每次拍卖执行一次过滤。对于一场符合条件的拍卖，活动以概率 $p_{i,t}$ 参加，该概率称为放行率（PTR）。每个窗口开始时更新 PTR：

$$
p_{i,t}=
\begin{cases}
\min\{p_{i,t-1}(1+r_t),1\}, & s_{i,t}\le a_{i,t},\\
\max\{p_{i,t-1}(1-r_t),0\}, & s_{i,t}>a_{i,t}.
\end{cases}
\tag{2}
$$

其中 $0<r_t<1$ 为调整率。每个活动的计划花费曲线 $a_{i,t}$ 在一天开始时确定。通过调节 $p_{i,t}$ 控制实际累计花费 $s_{i,t}$，使之贴近计划曲线。

Mehta 等人 [13] 提议每场拍卖使用修改后的出价 $b_i^*$，并指出以下选择最优：

$$
b_i^*=b_i\psi(s_{i,t}/d_i),\qquad \psi(x)=1-e^{x-1}.
\tag{3}
$$

第 1.1 节讨论了采用概率限流的原因。采用限流时，一个自然的选择是设置 $p_{i,t}^*=\psi(s_{i,t}/d_i)$。若系统是线性的，这会产生与 [13] 相同的期望收益。GSP 显然是非线性的。我们仍尝试了这个 PTR 设定，观察到收入增加，但活动在线时间没有显著增加。

这看起来有些反直觉，因为 $x\to 1$ 时 $\psi(x)\to 0$。原因有两个。首先，这种 PTR 与预算花费速度无关，反应可能偏慢。其次，系统自身的低效也会削弱方法的作用。在此基础上，我们开发了式（2）的动态做法，在上一个窗口的 PTR 基础上做小幅调整。采用该方法后，观察到了很好的效果。

### 2.1 实现细节

#### 2.1.1 更新频率

各活动的 PTR 每分钟更新一次。频繁更新让系统能快速响应，并较快进入稳定状态。

#### 2.1.2 预测

合格展示量预测是算法的重要环节，用于确定每个活动的预算计划曲线。预测失准可能导致不必要的限流，使某些表现良好的活动没有花完预算。

我们采用 LinkedIn 根据 [3] 构建的预测工具。预测活动 $i$ 的合格展示量，需要预测其目标受众 $S_i$ 所提供的展示机会。平台维护一组重要的会员群，称为基础人群画像。对每个基础人群，持续更新其广告展示机会数量的历史时间序列，每天用统计时间序列集成模型拟合最新数据。再通过 [3] 的相关性模型，得到各目标人群 $S_i$ 的预测值。

#### 2.1.3 调整率

我们把调整率 $r_t$ 固定为 10%。这个简单的设定容易实现，也相当稳健。理论上可以在计算 PTR 时使用导数 $\partial s_{i,t}/\partial t$，即预算花费速度。预算耗费很快的活动需要更强的限流，而仅略快于计划曲线的活动只需较小幅调整。

选择简单做法有两个原因。第一，$\partial s_{i,t}/\partial t$ 的估计容易受噪声影响。预算曲线并不平滑，尤其是按点击付费的活动，只有发生点击才改变花费，而点击次数远少于展示。第二，PTR 更新频繁，即使某个时点尚未达到合适的 PTR，系统也能较快调到位。

#### 2.1.4 慢启动

所有活动的初始 PTR 都设为 10%，我们称之为慢启动。这个起点对有些活动偏低，对另一些偏高。较低起点让系统有时间学习各活动的表现。如果活动消耗过慢，它可以在 25 分钟内完全放开。如果活动消耗过快，从 10% 起步可以给系统留下更多时间找到合适的 PTR。对这类活动，初始 PTR 太高，可能导致系统还没来得及判断需要低 PTR，预算就已经用完了。

按活动定制初始 PTR 是合理的。我们计划把初始值设为活动需求和预测供给的函数。需求是耗尽预算所需的展示数，供给是活动能够获得的展示总数。原文提出，需求供给比高的活动可以采用较低的初始 PTR。

#### 2.1.5 快结束

统计模型预测各活动未来的展示供给。预测通常准确度较高，仍会有误差。算法可能长时间给某个活动设置过低的 PTR。为缓解这个问题，我们略微调整分配曲线，在计划中假定当天最后两个小时没有流量，使节奏算法尝试在 22 小时内用完预算。这给当天早些时候被错误限流的活动留下了更多机会，在后续时段把预算花完。

## 3 工程设计

LinkedIn 的投放系统通过日志流水线，持续接收广告主事件和会员事件。广告主事件包括创建活动或修改已有活动，例如改出价或每日预算。会员事件包括引发广告请求或广告机会的页面访问、已经送达的广告展示，以及点击或分享等会员操作。系统将这些数据存入数据库。

![预算节奏组件与投放系统的数据流](Budget%20Pacing%20for%20Targeted%20Online%20Advertisements%20at%20LinkedIn_files/figure-1.png)

图 1. 工程设计。

广告服务器维护活动索引及各活动的当前状态。服务器上的节奏模块通过 Databus [5] 从数据库收到数据，并定期使用最新预算、花费和计划曲线重新计算各活动的 PTR，再推送到活动索引。系统在广告匹配或拍卖时读取索引，用一次概率检验判断活动能否进入拍卖。

各活动的合格展示供给预测由离线 Hadoop 系统 [17] 计算。预测数据每天推送到节奏模块。

每个活动的 PTR 平均每分钟更新一次。更新在一分钟内随机分散到各活动，约每 7 秒更新 12% 的活动。这种频率让系统能快速接近稳态，并把服务器负载均匀分摊到一分钟内。

## 4 实验

### 4.1 实验设计

我们在 LinkedIn 的广告产品上设计并运行线上实验，以衡量部署预算节奏算法的收益。

虽然实验设计已有长期研究，互联网行业改变了实验开展的方式。互联网公司通常使用 A/B 测试来验证系统变更。典型 A/B 测试把会员随机分成两组，一组使用对照方案 A，另一组使用处理方案 B。本实验无法直接套用这个办法。

节奏算法会影响活动一天的预算花费，同一活动一天内需要一直使用同一个方案，因此把流量随机切成两组还不够。也可以把活动随机分成两组分别使用不同算法。这个设计能估计广告主收益，例如活动在线时长，但由于两组活动会在同一场拍卖里竞争，它无法估计平台的总收入收益。

要观测完整效果，算法需要全天应用于所有活动。我们的设计是隔天启用节奏控制。实验至少持续两周，从而可以估计收益并控制特定星期日效应和一周内的季节性。表 1 展示设计。

**表 1. 实验设计。**

| 周次 | 日 | 一 | 二 | 三 | 四 | 五 | 六 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 第 0 周 | 关 | 开 | 关 | 开 | 关 | 开 | 关 |
| 第 1 周 | 开 | 关 | 开 | 关 | 开 | 关 | 开 |
| 第 2 周 | 关 | 开 | 关 | 开 | 关 | 开 | 关 |
| … | … | … | … | … | … | … | … |

我们也控制由趋势导致的偏差。按周变化的趋势远小于算法效果，不过控制它可以获得更精确的估计。

在持续两周的实验里，我们用 15 天的数据计算所需指标，从第 0 周的星期日开始，持续到第 2 周的星期日。取这段时间内算法开启的 7 天计算处理组均值。对照组使用剩余 8 天的数据，第 0 周与第 2 周的两个星期日先取平均，作为对照组的星期日结果。其他星期的各天各占 $1/7$ 的权重。这种机制有助于消除系统中的线性趋势。

另一种设计可以建两套独立投放系统，每套复制全部广告活动，每个活动划分一半的每日预算。把流量随机分配到两套系统，就无需担心每周季节性、趋势及其他日间变化。我们没有采用这个方案，一方面因为每日预算很小的活动将难以应用，另一方面因为建两套广告投放系统耗时费力，可能并不划算。

### 4.2 评估指标

以下是实验的主要指标。对多数指标，我们以节奏控制关闭为基线，报告开启后的百分比变化。指标在 LinkedIn 的全部数据上计算，没有采样。LinkedIn 经常有数千万次页面浏览，每天有数万广告主投放广告。作者基于数据规模对这些指标的统计显著性有信心。

- **广告主指标。** 活动在线时长以一个活动消耗 95% 的预算所用时间衡量，报告中位数，单位为小时。单位花费的去重展示数以看到广告的不同会员数除以花费衡量，指标上升表示同样预算可覆盖更多人。获量活动数指当天实际获得投放机会的活动总数。
- **发布平台指标。** 每请求收入为收入除以总广告请求数或机会数。超投是超过活动每日预算的投放金额，占总收入的百分比。
- **会员指标。** 会员看到的不同活动数是每个会员平均看到的去重活动数。它衡量广告素材的多样性，提升意味着会员体验得到改善。

### 4.3 Direct Ads

Direct Ads 在 LinkedIn 的多种网页上投放广告。实验时该产品已运营超过四年，广告主需求超过供给，大多数会员群都有较高的覆盖。

我们在 2013 年第四季度运行了两周实验，表 2 汇总关键结果。出于保密原因，多数指标只给出相对变化，基线为关闭节奏控制。

**表 2. Direct Ads 实验结果。**

| 指标 | 关闭 | 开启 |
| --- | ---: | ---: |
| 活动在线时长（小时） | 13.54 | 19.50 |
| 单位花费的去重展示数 | — | +7.74% |
| 获量活动数 | — | +4.74% |
| 每请求收入 | — | +5.67% |
| 超投占比 | 3.8% | 3.4% |
| 会员看到的不同活动数 | — | +0.15% |

这些指标显示算法使广告主和 LinkedIn 都受益。活动在线时长增加约 44%。在预算相同的情况下，广告主可以覆盖更广的受众，且有更多广告主获得了展示机会。

每次广告请求的收入增加，给 LinkedIn 带来收益。活动在预算日内保持可投放的时间更久，使后半日的竞争更充分。图 2 绘制了一天内每次点击费用（CPC）的变化。CPC 是广告主每次点击平均支付的费用，在第二价格拍卖中也反映平台获得的竞争支持价格。Direct Ads 以按点击付费活动为主。图 2 的实线是开启节奏控制时各小时的平均 CPC，虚线是关闭时的平均 CPC。启用节奏控制后，CPC 在一天前段较低，但下半天有更长的时段高于对照。前段 CPC 下降，是因为算法限制了消耗最强的一批活动。原本这些活动会同时竞争，很快花完预算。图由 LinkedIn 实验两周内收集的全部数据绘成。图 3 给出每请求收入随时段的变化。

超投造成的损失减少约 10%。LinkedIn 投放系统获得最新花费需要一定时间。关闭节奏控制时，表现好的活动消耗很快。受数据延迟影响，系统可能在这些活动已用完当日预算后继续展示。算法减缓消耗，降低超投概率。

我们没有观察到节奏控制对会员看到的广告内容多样性有统计显著影响。这可能是因为每个会员看到的不同活动数呈长尾分布。

![一天内平均 CPC 的相对变化](Budget%20Pacing%20for%20Targeted%20Online%20Advertisements%20at%20LinkedIn_files/figure-2.png)

图 2. Direct Ads 一天内的平均每次点击费用变化。对照组时点 0 的值缩放为 1。

![一天内每请求收入的相对变化](Budget%20Pacing%20for%20Targeted%20Online%20Advertisements%20at%20LinkedIn_files/figure-3.png)

图 3. Direct Ads 一天内的平均每请求收入变化。对照组时点 0 的值缩放为 1。

### 4.4 Sponsored Status Updates

SSU 是 LinkedIn 在 2013 年年中上线的广告产品。广告主可以赞助一条动态并向指定会员群推广。赞助内容会和自然动态混合，送达目标受众。

实验期间，SSU 市场和 Direct Ads 很不一样。SSU 是新产品，需求供给比更低但增长很快。赞助动态出现在网页、手机和平板应用中醒目的位置，因此活动可能很快花完当天预算，节奏控制尤为重要。在该产品上开展了两周实验，关键结果见表 3。

**表 3. Sponsored Status Updates 实验结果。**

| 指标 | 关闭 | 开启 |
| --- | ---: | ---: |
| 活动在线时长（小时） | 6.92 | 17.25 |
| 单位花费的去重展示数 | — | +10.52% |
| 获量活动数 | — | +0.25% |
| 每请求收入 | — | +0.96% |
| 超投占比 | 4.12% | 2.39% |
| 会员看到的不同活动数 | — | -0.04% |

算法响应的市场条件不同，因此 SSU 的结果有很大差异。首先，每请求收入的增长明显低于 Direct Ads。实验期间 SSU 的广告供给大于需求，收入主要受广告主需求制约。其次，活动在线时长中位数的增幅达到约 149%，明显高于 Direct Ads。

单位花费的去重展示平均增加 10.52%，广告主的受众覆盖改善。每日获量活动数略升，但这一变化并未达到统计显著。超投损失显著下降，幅度约为 42%。会员看到的不同活动数轻微降低，同样没有统计显著性。

### 4.5 实例

以下两个具体活动的表现说明算法在实验期间的运行情况。这两个实例与第 4.3、4.4 节的总体结果一起，进一步展示了算法效果。

图 4 展示了一项 SSU 活动在实验期间相邻两个工作日的表现。第 1 天关闭节奏控制（蓝色点线），第 2 天启用（红色实线）。第 1 天在当日前 30 分钟内就花完预算，超投损失超过 20%。第 2 天保持投放到当天第 20 小时，超投损失明显降低。

![同一 SSU 活动两天的累计花费](Budget%20Pacing%20for%20Targeted%20Online%20Advertisements%20at%20LinkedIn_files/figure-4.png)

图 4. SSU 某活动的累计预算消耗。每日总预算缩放为 1。

图 5 示范如何让一个指定活动的实际支出贴近计划支出。对每日预算较为充足的大多数活动，也稳定观察到类似情况。

![同一 SSU 活动计划与实际累计花费](Budget%20Pacing%20for%20Targeted%20Online%20Advertisements%20at%20LinkedIn_files/figure-5.png)

图 5. SSU 某活动的实际花费曲线和分配计划。总预算缩放为 1。图例将蓝色点线标为分配计划、绿色实线标为实际花费，原文正文对颜色的描述与图例有出入。

## 5 结论

我们开发了一种预算节奏算法，用于将广告活动的花费分配到一天之中。算法已实现，并部署到 LinkedIn 的两种广告产品。它同时改善广告主体验、给 LinkedIn 带来收入收益。我们在 LinkedIn 开展真实环境的实验，展示了使用算法的收益。根据实验结果，算法已在两个产品全面部署。

## 6 参考文献


[1] Z. Abrams, O. Mendelevitch, and J. Tomlin. Optimal delivery of sponsored search advertisements subject to budget constraints. In Proceedings of the 8th ACM Conference on Electronic Commerce , EC ’07, pages 272–278, New York, NY, USA, 2007. ACM.

[2] D. Agarwal. Computational advertising: The linkedin way. In Proceedings of the 22Nd ACM International Conference on Conference on Information & Knowledge Management , CIKM ’13, pages 1585–1586, New York, NY, USA, 2013. ACM.

[3] D. Agarwal, D. Chen, L.-j. Lin, J. Shanmugasundaram, and E. Vee. Forecasting high-dimensional data. In Proceedings of the 2010 ACM SIGMOD International Conference on Management of Data , SIGMOD ’10, pages 1003–1012, New York, NY, USA, 2010. ACM.

[4] G. Aggarwal, A. Goel, and R. Motwani. Truthful auctions for pricing search keywords. In 7th ACM Conference on Electronic Commerce , pages 1–7. ACM, 2006.

[5] A. Auradkar, C. Botev, S. Das, D. De Maagd, et al. Data infrastructure at LinkedIn. In Data Engineering (ICDE), 2012 IEEE 28th International Conference on , pages 1370–1381, April 2012.

[6] C. Borgs, J. Chayes, N. Immorlica, K. Jain, O. Etesami, and M. Mahdian. Dynamics of bid optimization in online advertisement auctions. In Proceedings of the 16th International Conference on World Wide Web , WWW ’07, pages 531–540, New York, NY, USA, 2007. ACM.

[7] B. Edelman, M. Ostrovsky, and M. Schwarz. Internet advertising and the generalized second price auction: Selling billions of dollars worth of keywords. American Economic Review, 97(1):242–259, March 2007.

[8] J. Feldman, A. Mehta, V. Mirrokni, and S. Muthukrishnan. Online stochastic matching: Beating 1-1/e. In 50th Annual IEEE Symposium on Foundations of Computer Science , pages 117–126. IEEE, 2009.

[9] J. Feldman, S. Muthukrishnan, M. Pal, and C. Stein. Budget optimization in search-based advertising auctions. In 8th ACM Conference on Electronic Commerce, pages 40–49. ACM, 2006.

[10] G. Goel and A. Mehta. Online budgeted matching in random input models with applications to adwords. In Proceedings of the 19th Annual ACM-SIAM Symposium on Discrete Algorithms , pages 982–991. ACM-SIAM, 2008.

[11] S. Lahaie and D. M. Pennock. Revenue analysis of a family of ranking rules for keyword auctions. In Proceedings of the 8th ACM Conference on Electronic Commerce, EC ’07, pages 50–56, New York, NY, USA, 2007. ACM.

[12] S. Lahaie, D. M. Pennock, A. Saberi, and R. V. Vohra. Algorithmic Game Theory, Chapter: Sponsored Search Auctions. Addison-Wesley Publishing Company, Reading, Massachusetts, 1986.

[13] A. Mehta, A. Saberi, U. Vazirani, and V. Vazirani. Adwords and generalized on-line matching. Journal of the ACM , 54(5):Article no. 22, October 2007.

[14] M. Ostrovsky and M. Schwarz. Reserve prices in internet advertising auctions: A field experiment. In Proceedings of the 12th ACM Conference on Electronic Commerce, EC ’11, pages 59–60, New York, NY, USA, 2011. ACM.

[15] F. Radlinski, A. Broder, P. Ciccolo, E. Gabrilovich, V. Josifovski, and L. Riedel. Optimizing relevance and revenue in ad search: A query substitution approach. In Proceedings of the 31st Annual International ACM SIGIR Conference on Research and Development in Information Retrieval , SIGIR ’08, pages 403–410, New York, NY, USA, 2008. ACM.

[16] P. Rusmevichientong and D. P. Williamson. An adaptive algorithm for selecting profitable keywords for search based advertising services. In 7th ACM Conference on Electronic Commerce , pages 260–269. ACM, 2006.

[17] R. Sumbaly, J. Kreps, and S. Shah. The big data ecosystem at LinkedIn. In Proceedings of the 2013 ACM SIGMOD International Conference on Management of Data , SIGMOD ’13, pages 1125–1134, New York, NY, USA, 2013. ACM.

[18] H. R. Varian. Position auctions. International Journal of Industrial Organization , 25(6):1163–1178, December 2007.
