# 基于多任务学习的在线促销销量预测

*Multi-task based Sales Predictions for Online Promotions*

SHEN Xin、Martin Ester、Jiajun Bu、Chengwei Yao、Zhao Li、Xun Zhou、Yizhou Ye、Can Wang。浙江大学、Simon Fraser University、阿里巴巴集团。CIKM 2019，北京，2823–2831 页。[论文 DOI](https://doi.org/10.1145/3357384.3357823) · [原论文 PDF](Multi-task%20based%20Sales%20Predictions%20for%20Online%20Promotions.pdf)

## 摘要

电子商务推动了黑色星期五、网络星期一、阿里巴巴双 11 等年度线上促销的发展。在线促销销量预测（SPOP）涵盖促销日的商品成交总额、销量、畅销品等预测，对平台组织商品和提高商业收益十分重要。不同场景的销售模式各异，通常为每项任务选用不同的静态或动态特征、训练专门模型。这些模型中的特征可能对其他任务有用，因此需要跨场景学习通用的商品表示。

本文提出在线促销深度商品网络（DINOP）。其中，目标用户控制的门控循环单元（TUC-GRU）处理动态特征，引入静态用户画像的注意力机制做汇聚。网络将用户属性用作控制信号，学习通用商品表示。在多任务监督下利用静态和动态信息，并可将已有表示迁移到新的销量相关问题。阿里巴巴全球购物节真实数据表明，方法在收敛速度和预测准确性方面优于对比方法。

**学科分类。** 电子商务、多任务学习、市场营销。**关键词。** 多任务学习、销量预测、在线促销、表示学习。

## 1 引言

阿里巴巴双 11 全球购物节每年 11 月 11 日举办，是全球最大的 24 小时网购活动之一。2009 年首次举办时成交 760 万美元，随后发展为覆盖 23 天的购物与娱乐活动，在 2018 年产生 308 亿美元 GMV。

22 天预售期内，平台和品牌组织多种互动促销，鼓励消费者提前把商品加入购物车。预定并付定金还可获得优惠。预售期的大量用户与商品交互蕴含影响 11 月 11 日交易的商品和用户信息。

商品成交总额（GMV）、销量（SV）、畅销商品（BSP）和销售档位（SS）预测对平台与卖家都重要。GMV 衡量特定市场和周期内商品成交总金额，是购物节关键评价指标，平台可据此调整活动。SV 预测某件商品在双 11 的售出数量，支持商家备货；BSP 表示商品热度，SS 表示商品市场份额排名。结合用户或活动特征，还能预测某用户是否购买某商品、某商品是否适合参加某活动，从而改善个性化推荐和促销组织。

表面上可以用多年促销日的历史销量训练各任务模型。回归、分类、聚类、时序预测以及较新的 DNN、RNN 都可以处理其中一部分。LSTM [23] 和 GRU [13] 在时序预测中有竞争力。不过促销销量预测有以下特征：

1. **往年数据有限，且活动发生变化。** 新平台缺乏历史。即使是已运行十年的阿里巴巴，海量用户商品交互也无法无限期保存。日表可近 300 TB，大多数表的生命周期不超过两年。活动主题、消费偏好和用户构成也年年变化。
2. **单一特征来源不足。** 促销日交易量可能是平日的 20 倍，仅用静态属性或一天的销售数据做回归、分类效果有限。只用预售序列也不够，统计发现促销日超过 50% 的交易没有对应的预订单。
3. **任务迭代快。** 为每个新需求单独设计并训练模型花费时间和资源。能跨任务复用的商品表示对紧急或实时需求更有价值。
4. **商品销量与用户特征的作用不同。** 目标用户特征间接影响交易，商品销售特征与任务更直接相关。LSTM、GRU 通常把所有输入同等送入门和隐状态，需要一种能区别处理异构输入的结构。

本文从多个任务学习通用、可迁移的商品表示。受数据保存条件限制，用 2017 年数据训练，以 2018 年数据测试。DINOP 统一建模静态与动态信息，并设计循环单元和注意力网络，使目标用户画像作为控制信号。双 11 实验表明该模型在对比中表现更好，迁移到未参与原训练的新相关任务时也有价值。

贡献包括提出由多种异构特征驱动的 SPOP 问题；提出融合静态属性与时序的多任务表示模型 DINOP；设计由目标用户控制的 TUC-GRU 与注意力；以及用真实产业数据比较效果和迁移性。第 2 节回顾相关工作，第 3 节定义问题，第 4 节说明网络，第 5 节报告实验，第 6 节总结。

## 2 相关工作

### 2.1 推荐系统

电商推荐通常分内容推荐和协同过滤（CF）。内容推荐用商品描述和用户偏好 [4]，CF 按历史交互推测特定用户的商品评分 [8]，是最普及的方案之一 [1]。已有研究用带行为信息的矩阵分解 [26]、兴趣点偏好 [28]、带回归先验的隐因子模型 [2]、移动访问记录聚类 [39] 和用户商品联合聚类 [9] 来刻画用户。一些工作也对商品特征做矩阵分解，例如以隐狄利克雷分配为基础、用类似词袋的表示预测二元关系 [3]。

深度网络被广泛用于改进推荐。受限玻尔兹曼机用神经网络表示用户商品交互 [36]，自编码器使用全连接层学习 CF [37]。Google 的 Wide & Deep 兼顾记忆稀疏特征交叉与推广到新交叉 [12]，LinkedIn 将变体引入职位分发 [6]，Microsoft 提出用于文档排序的深层隐语义模型 [24]，YouTube 用深度模型完成视频候选生成和排序 [15]。

### 2.2 时间序列预测

传统方法包括 AR、MA、ARMA、ARIMA [7] 与 GARCH [5]，通常基于序列本身预测。为处理非线性，人们使用神经网络 [34]、支持向量机 [38]，并用 RNN 改进序列建模 [27]。例如用 LSTM 预测超市销量 [30]，或根据已有行为序列推断未来意图 [22]。

### 2.3 多任务表示学习

多任务学习可用于样本有限而任务相关的情况 [10]。只训练一项任务，所得表示通常仅保留该任务的信息。共享训练可保留更多潜在结构并帮助迁移。它已用于自然语言处理 [14]、语音识别 [16] 和计算机视觉 [19,35]。Google 用多语种模型做零样本翻译 [25]，并用多门专家网络做推荐 [31]。Microsoft 用多任务深网学习语义分类与检索表示 [29]，阿里巴巴用用户行为序列训练共享用户表示 [33]。作者认为本文是首次用多任务方式学习促销预测的通用商品表示。

## 3 在线促销销量预测问题

黑色星期五、网络星期一自 2005 年以来在美国流行。阿里巴巴双 11 始于 2009 年，2018 年成交额达 308 亿美元。SPOP 面向平台与卖家，预测多个以商品为中心的销量任务，这与以用户为中心的个性化搜索、推荐、广告有所区别。

影响促销成交的特征分五类：

| 符号 | 含义 | 例子 |
| --- | --- | --- |
| $SII$ | 商品静态固有属性 | 商品、卖家、品牌、类目、卖家地址 |
| $SIS$ | 商品静态销售数据 | 平日 GMV、销量、价格 |
| $SU$ | 静态目标用户画像 | 长期购买者的年龄、性别、星座等分布 |
| $DIS_t$ | 商品动态销售数据 | 第 $t$ 个预售日的销售状态 |
| $DU_t$ | 动态目标用户画像 | 第 $t$ 个预售日的购买者特征分布 |

前三类反映较长期的稳定属性，后两类反映每日预售状态。实验使用预售前 90 天作为静态区间、10 月 20 日至 11 月 8 日的 20 天作为动态序列。

SPOP 包含以下真实业务问题：

1. **GMV 回归。** 预测商品在 11 月 11 日的成交金额。可以汇总到店铺、行业、平台，也可据此推算商品销量并指导备货。
2. **BSP 二分类。** 判断商品是否进入畅销名单。令 $G_i$ 是商品 $i$ 的 GMV，$G_T$ 是全平台 GMV。标签按成交额排序后的累计占比定义：
   
   $$
   y_i^{BSP}=\begin{cases}
   1,&\sum_{j:G_j\ge G_i}G_j/G_T<0.2,\\
   0,&\text{其他情况}.
   \end{cases}
   \tag{1}
   $$

3. **SS 十分类。** 在行业 $k$ 内，以行业总成交额 $G_{T_k}$ 为分母，将累积成交份额映射到第 $R$ 个档位：
   
   $$
   y_i^{SS}=R\in\{1,\ldots,10\},\qquad
   \frac{R-1}{10}<\sum_{j\in k:G_j\ge G_i}\frac{G_j}{G_{T_k}}\le\frac{R}{10}.
   \tag{2}
   $$

4. **BOP 二分类。** 预测某用户是否会在促销期间购买某商品，是一种特别的个性化推荐。
5. **JA 二分类。** 判断商品是否适合加入某项促销活动。

为处理这些问题，DINOP 用静态和动态信息学习共享商品表示，并让动态与静态目标用户画像作为 TUC-GRU 与注意力的控制信号。多个任务联合学习可为后续任务复用表示。

## 4 在线促销深度商品网络

DINOP 的概要见图 1。TUC-GRU 建模预售期动态数据，注意力池化用目标用户画像决定各日输出的权重，再与静态表示结合。下游任务共享最终商品表示。

![DINOP 的总体结构](Multi-task%20based%20Sales%20Predictions%20for%20Online%20Promotions_files/figure-1.png)

图 1. DINOP 总体架构。圆形是输入，黄色表示静态特征，红色表示动态用户信息的影响，蓝色表示每日销售数据对商品表示的贡献。

### 4.1 目标用户控制的 GRU

预售时序包含 $DIS_t$ 和 $DU_t$。将直接反映销售的 $DIS_t$ 当作普通输入；$DU_t$ 描述当天购买者属性，用它控制门，而不直接写入候选销售隐状态。模型为

$$
\begin{aligned}
z_t &= \sigma(W_{DIS,z} DIS_t+W_{DU,z}DU_t+W_{h,z}h_{t-1}+b_z),\\
r_t &= \sigma(W_{DIS,r} DIS_t+W_{DU,r}DU_t+W_{h,r}h_{t-1}+b_r),\\
\widetilde h_t &= \tanh(W_h(r_t\odot h_{t-1})+W_{DIS}DIS_t+b),\\
h_t &= (1-z_t)\odot h_{t-1}+z_t\odot\widetilde h_t .
\end{aligned}
\tag{3}
$$

$z_t$ 为更新门，$r_t$ 为重置门，$\widetilde h_t$ 是候选状态。输出序列中的每个 $h_t$ 表示某个预售日的销售相关商品状态。

![目标用户控制的循环单元](Multi-task%20based%20Sales%20Predictions%20for%20Online%20Promotions_files/figure-2.png)

图 2. TUC-GRU 单元。蓝线展示动态商品销量作为普通输入，红线展示动态目标用户属性作为门的控制量。

### 4.2 注意力池化

每日到访的目标用户容易受到当天活动影响，和商品通常的购买人群可能差别很大。所以在 TUC-GRU 上增加注意力机制，引入静态目标用户画像 $SU$。每个 $h_t$ 是商品表示的一部分，同时用当日和长期人群信息估计注意力权重：

$$
\mathrm{rep}_d=\sum_{t=1}^T a_t h_t,\qquad
a_t=\frac{\exp(\operatorname{attention}(h_t,DU_t,SU))}
{\sum_{j=1}^T\exp(\operatorname{attention}(h_j,DU_j,SU))}.
\tag{4}
$$

$T$ 为预售天数。最终商品向量为拼接的 256 维向量，其中动态表示 128 维，$SII$、$SIS$ 各经嵌入形成 64 维。

![注意力网络如何给不同预售日分配权重](Multi-task%20based%20Sales%20Predictions%20for%20Online%20Promotions_files/figure-3.png)

图 3. TUC-GRU 上的注意力网络。$h_t$ 是第 $t$ 天的销售状态，静态和动态目标用户画像共同决定其权重。

### 4.3 多任务网络

预售序列经注意力池化和静态信息拼接后得到通用表示，训练时多个任务共同使用。其他任务也可视为对单任务的约束。图 4 给出各预测头。

- GMV 是直接从商品表示学习实值的回归。令 $y_i$ 为标签，$N$ 为商品数，$f_{GMV}$ 为图 4(a) 的预测函数。

$$
L_{GMV}=N^{-1}\sum_{i=1}^N(y_i-f_{GMV}(\mathrm{rep}_i))^2.
\tag{5}
$$

- BSP 从商品表示预测是否为畅销品。$f_{BSP}$ 输出 $(0,1)$ 中的概率，按二元交叉熵学习。

$$
L_{BSP}=-N^{-1}\sum_i[y_i\log f_{BSP}(\mathrm{rep}_i)
+(1-y_i)\log(1-f_{BSP}(\mathrm{rep}_i))].
\tag{6}
$$

- SS 用行业内 GMV 排名划分十档，第一档最热门，经验上呈长尾。输出十个分数后做 softmax，再计算交叉熵。

$$
L_{SS}=-\sum_i\log \sigma_{y_i}(f_{SS}(\mathrm{rep}_i)),\qquad
\sigma_j(f_{SS}(\mathrm{rep}_i))=
\frac{\exp f_{SS}(\mathrm{rep}_i,j)}
{\sum_{k=1}^{10}\exp f_{SS}(\mathrm{rep}_i,k)}.
\tag{7}
$$

- BOP 预测某用户是否会在促销购买某商品。它输入用户特征与商品表示，采用类似 BSP 的二元交叉熵。
- JA 判断商品能否参加限时抢购、聚划算一类的活动。它结合商品表示与活动特征 $ACT$ 做二分类。

![五种任务头的结构](Multi-task%20based%20Sales%20Predictions%20for%20Online%20Promotions_files/figure-4.png)

图 4. 使用统一商品表示的多任务网络。（a）GMV。（b）BSP。（c）SS。（d）BOP。（e）JA。

## 5 实验与结果

本文用阿里巴巴真实促销日志进行实验。先介绍数据，再比较实用方法、单任务和多任务，并检验已有表示的迁移效果。

### 5.1 数据和实验设置

2017 年双 11 训练，2018 年双 11 测试。两年预售均在 10 月 20 日开启，时序自然对齐。静态数据取 7 月 22 日至 10 月 19 日的 90 天，例如用这段时间的平均价格作 $SIS$ 特征。动态数据用 10 月 20 日至 11 月 8 日共 20 天。清除不活跃用户和商品，选择相关特征，将类别或字符串用独热编码 [21] 后用多重对应分析 [20] 降维。

**表 1. 输入统计。**

| 特征 | 原始特征数 | 编码后维数 |
| --- | ---: | ---: |
| $SII$ | 84 | 128 |
| $SIS$ | 99 | 319 |
| $SU$ | 103 | 256 |
| $DIS$ | 99 | 128 |
| $DU$ | 103 | 256 |
| $ACT$ | 269 | 64 |

作者在含 800 个计算节点和 10 块 GPU 的阿里巴巴集群部署算法，预售期每天更新 GMV、BSP 和 SS。本文离线对比固定使用上述数据。训练用 L2 正则与 Adagrad [17]，试过 dropout 0.3、0.5、0.8，学习率 $10^{-1}$、$10^{-3}$、$10^{-6}$，最终用 0.5 和 $10^{-3}$。

### 5.2 单任务效果比较

没有已知统一结构可直接同时解各 SPOP 任务，因此本节分别训练。基线包括三层、宽度为 1024、512、256 的 DNN（Adagrad）；Wide & Deep [12]（深层同 DNN，用 Adagrad，宽层用 FTRL [32]）；适合处理事件滞后的 LSTM [23]；适合回归和分类的 GBDT [18]；以及工业应用和竞赛常用的 XGBoost [11]。还消融三种配置：DINOP-su 去静态目标用户特征，DINOP-du 去动态目标用户特征，DINOP-u 去两者。

**表 2. 单任务算法对比。**

| 方法 | GMV MAE | BSP AUC | SS ACC | BOP AUC | JA AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| DNN | 20375 | 0.7217 | 0.5912 | 0.8139 | 0.7184 |
| Wide & Deep | 20098 | 0.7924 | 0.6026 | 0.8243 | 0.7315 |
| LSTM | 16995 | 0.8617 | 0.6247 | 0.8313 | 0.7324 |
| GBDT | 28186 | 0.8774 | 0.6657 | 0.8351 | 0.7398 |
| XGBoost | 23960 | 0.8611 | 0.6472 | 0.8437 | 0.7412 |
| DINOP-su | 16876 | 0.8765 | 0.6963 | 0.8413 | 0.7432 |
| DINOP-du | 16962 | 0.8788 | 0.6862 | 0.8517 | 0.7396 |
| DINOP-u | 17002 | 0.8697 | 0.6548 | 0.8276 | 0.7317 |
| DINOP | 16219 | 0.8811 | 0.7140 | 0.8578 | 0.7513 |

DINOP 在五组比较中均取得最好结果，作者将其归因于 TUC-GRU 及用户控制信号。Wide & Deep 比纯 DNN 更好，LSTM 利用序列提升部分任务。树模型在分类任务上有竞争力，但 GMV 绝对金额依赖时序信息，在实验设置下这两个方法表现较弱。DINOP 各消融显示动态与静态用户信号有用。LSTM 在 GMV 上接近 DINOP，在 SS 和 BOP 上不如树模型和 DINOP。作者认为，将 $DIS$ 与 $DU$ 同样视为直接输入，使 LSTM 同时编码两种特征；DINOP 的门控分工更适合提取销量表示。

### 5.3 多任务学习评估

联合训练 GMV、BSP、BOP、JA 四个任务。图 5 中，训练初期损失迅速下降，随后逐渐放缓，作者将两阶段分别联系到常见特征易学以及稀疏特征学习困难。

相对于各自的单任务，四个头在多任务训练中都较快收敛。GMV、BSP 和 BOP 的预测结果改善。JA 则更依赖商品固有信息，与前三项直接受交易影响不同，联合训练没有进一步提升 JA。共用一个模型也比维护多个任务专用模型更经济。

![四项任务的单任务和多任务收敛对比](Multi-task%20based%20Sales%20Predictions%20for%20Online%20Promotions_files/figure-5.png)

图 5. GMV、BSP、BOP 与 JA 的单任务和联合训练。横轴为训练过程，纵轴包含评估指标和损失。GMV 用 MAE，其余三项用 AUC。

### 5.4 商品表示的迁移能力

用已训练四项任务的 DINOP 扩展 SS，有四种方式：

1. **表示迁移（RT）。** 将已学商品表示作为新模型输入，只训练新预测头。
2. **单任务重训（RS）。** 忽略已有结果，重新以 DINOP 训练 SS 单任务。
3. **全任务重训（RA）。** 在 DINOP 增加 SS 头，忽略已有结果，和其他任务一起重训。
4. **微调（FT）。** 在已有商品表示上增加 SS 头，用现有参数和表示初始化，再训练包含 SS 的多任务网络。

四种方法的比较见图 6。以准确率为指标，RA 比 FT 高 0.17%，FT 比 RS 高 0.24%，作者认为差异不显著。FT 用已有参数初始化，收敛快于 RS 与 RA。RT 的准确率比 RS 低 3.19%，只利用已学表示，最快收敛。由于不需要把各类原始输入及复杂网络带入新预测头，RT 的工业部署简单。两种迁移方法说明可以复用已学表示，FT 继续优化原网络，RT 保持其固定。

![四种商品表示迁移策略的准确率曲线](Multi-task%20based%20Sales%20Predictions%20for%20Online%20Promotions_files/figure-6.png)

图 6. 新任务 SS 的四种训练方式。横轴为训练过程，纵轴为准确率。

## 6 结论

本文提出 SPOP 问题与通过多任务学习获得通用商品表示的 DINOP。预售序列由 RNN 编码，TUC-GRU 和注意力以目标用户画像为控制信号，刻画用户对销售的影响。双 11 大规模真实数据验证了该方法的有效性、效率和迁移性。学到的商品表示也可用于搜索框推荐、CTR 预测、欺诈检测和优惠券发放等系统。

未来可在有明确静态、动态和控制信息的情况下，把 DINOP 推广到金融、市场营销等领域，检验泛化表现。BOP 在有预售行为时难度下降，更一般的问题是预测指定用户是否在给定日期购买某商品，解决后能使消费者、商家和平台都受益。

## 致谢

工作获阿里巴巴与浙江大学前沿技术联合研究机构及国家自然科学基金 U1866602 资助。SHEN Xin 感谢 Jingyi Zhang 的持续支持与鼓励。

## 参考文献


[1] Gediminas Adomavicius and Alexander Tuzhilin. 2005. Toward the next generation of recommender systems: A survey of the state-of-the-art and possible extensions. IEEE Transactions on Knowledge & Data Engineering6 (2005), 734–749.

[2] Deepak Agarwal and Bee-Chung Chen. 2009. Regression-based latent factor models. In Proceedings of the 15th ACM SIGKDD international conference on Knowledge discovery and data mining. ACM, 19–28.

[3] Deepak Agarwal and Bee-Chung Chen. 2010. fLDA: matrix factorization through latent dirichlet allocation. In Proceedings of the third ACM international conference on Web search and data mining. ACM, 91–100.

[4] Charu C Aggarwal et al. 2016. Recommender systems. Springer.

[5] Luc Bauwens, Sébastien Laurent, and Jeroen VK Rombouts. 2006. Multivariate GARCH models: a survey. Journal of applied econometrics 21, 1 (2006), 79–109.

[6] Fedor Borisyuk, Liang Zhang, and Krishnaram Kenthapadi. 2017. LiJAR: A system for job application redistribution towards efficient career marketplace. In Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. ACM, 1397–1406.

[7] George EP Box and David A Pierce. 1970. Distribution of residual autocorrelations in autoregressive-integrated moving average time series models. Journal of the American statistical Association 65, 332 (1970), 1509–1526.

[8] John S Breese, David Heckerman, and Carl Kadie. 1998. Empirical analysis of predictive algorithms for collaborative filtering. In Proceedings of the Fourteenth conference on Uncertainty in artificial intelligence. Morgan Kaufmann Publishers Inc., 43–52.

[9] Jiajun Bu, Xin Shen, Bin Xu, Chun Chen, Xiaofei He, and Deng Cai. 2016. Improving collaborative recommendation via user-item subgroups. IEEE Transactions on Knowledge and Data Engineering 28, 9 (2016), 2363–2375.

[10] Rich Caruana. 1997. Multitask learning. Machine learning 28, 1 (1997), 41–75.

[11] Tianqi Chen and Carlos Guestrin. 2016. Xgboost: A scalable tree boosting system. In Proceedings of the 22nd acm sigkdd international conference on knowledge discovery and data mining. ACM, 785–794.

[12] Heng-Tze Cheng, Levent Koc, Jeremiah Harmsen, Tal Shaked, Tushar Chandra, Hrishi Aradhye, Glen Anderson, Greg Corrado, Wei Chai, Mustafa Ispir, et al. 2016. Wide & deep learning for recommender systems. In Proceedings of the 1st Workshop on Deep Learning for Recommender Systems. ACM, 7–10.

[13] Kyunghyun Cho, Bart Van Merriënboer, Caglar Gulcehre, Dzmitry Bahdanau, Fethi Bougares, Holger Schwenk, and Yoshua Bengio. 2014. Learning phrase representations using RNN encoder-decoder for statistical machine translation. arXiv preprint arXiv:1406.1078 (2014).

[14] Ronan Collobert, Jason Weston, Léon Bottou, Michael Karlen, Koray Kavukcuoglu, and Pavel Kuksa. 2011. Natural language processing (almost) from scratch. Journal of Machine Learning Research 12, Aug (2011), 2493–2537.

[15] Paul Covington, Jay Adams, and Emre Sargin. 2016. Deep neural networks for youtube recommendations. In Proceedings of the 10th ACM Conference on Recommender Systems. ACM, 191–198.

[16] Li Deng, Geoffrey Hinton, and Brian Kingsbury. 2013. New types of deep neural network learning for speech recognition and related applications: An overview. In Acoustics, Speech and Signal Processing (ICASSP), 2013 IEEE International Conference on. IEEE, 8599–8603.

[17] John Duchi, Elad Hazan, and Yoram Singer. 2011. Adaptive subgradient methods for online learning and stochastic optimization. Journal of Machine Learning Research 12, Jul (2011), 2121–2159.

[18] Jerome H Friedman. 2001. Greedy function approximation: a gradient boosting machine. Annals of statistics (2001), 1189–1232.

[19] Ross Girshick. 2015. Fast r-cnn. In Proceedings of the IEEE international conference on computer vision. 1440–1448.

[20] Michael Greenacre. 2017. Correspondence analysis in practice. Chapman and Hall/CRC.

[21] David Harris and Sarah Harris. 2010. Digital design and computer architecture. Morgan Kaufmann.

[22] Balázs Hidasi and Alexandros Karatzoglou. 2018. Recurrent neural networks with top-k gains for session-based recommendations. In Proceedings of the 27th ACM International Conference on Information and Knowledge Management. ACM, 843–852.

[23] Sepp Hochreiter and Jürgen Schmidhuber. 1997. Long short-term memory.Neural computation 9, 8 (1997), 1735–1780.

[24] Po-Sen Huang, Xiaodong He, Jianfeng Gao, Li Deng, Alex Acero, and Larry Heck. 2013. Learning deep structured semantic models for web search using clickthrough data. In Proceedings of the 22nd ACM international conference on Conference on information & knowledge management. ACM, 2333–2338.

[25] Melvin Johnson, Mike Schuster, Quoc V Le, Maxim Krikun, Yonghui Wu, Zhifeng Chen, Nikhil Thorat, Fernanda Viégas, Martin Wattenberg, Greg Corrado, et al. 2017. Google’s multilingual neural machine translation system: Enabling zeroshot translation. Transactions of the Association for Computational Linguistics 5 (2017), 339–351.

[26] Yehuda Koren, Robert Bell, and Chris Volinsky. 2009. Matrix factorization techniques for recommender systems. Computer 8 (2009), 30–37.

[27] Yann LeCun, Yoshua Bengio, and Geoffrey Hinton. 2015. Deep learning. nature 521, 7553 (2015), 436.

[28] Bin Liu, Yanjie Fu, Zijun Yao, and Hui Xiong. 2013. Learning geographical preferences for point-of-interest recommendation. InProceedings of the 19th ACM SIGKDD international conference on Knowledge discovery and data mining. ACM, 1043–1051.

[29] Xiaodong Liu, Jianfeng Gao, Xiaodong He, Li Deng, Kevin Duh, and Ye-Yi Wang. 2015. Representation learning using multi-task deep neural networks for semantic classification and information retrieval. (2015).

[30] Xin Liu and Ryutaro Ichise. 2017. Food sales prediction with meteorological dataâĂŤa case study of a japanese chain supermarket. In International Conference on Data Mining and Big Data. Springer, 93–104.

[31] Jiaqi Ma, Zhe Zhao, Xinyang Yi, Jilin Chen, Lichan Hong, and Ed H Chi. 2018. Modeling task relationships in multi-task learning with multi-gate mixture-ofexperts. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. ACM, 1930–1939.

[32] H Brendan McMahan, Gary Holt, David Sculley, Michael Young, Dietmar Ebner, Julian Grady, Lan Nie, Todd Phillips, Eugene Davydov, Daniel Golovin, et al. 2013. Ad click prediction: a view from the trenches. In Proceedings of the 19th ACM SIGKDD international conference on Knowledge discovery and data mining. ACM, 1222–1230.

[33] Yabo Ni, Dan Ou, Shichen Liu, Xiang Li, Wenwu Ou, Anxiang Zeng, and Luo Si. 2018. Perceive Your Users in Depth: Learning Universal User Representations from Multiple E-commerce Tasks. arXiv preprint arXiv:1805.10727 (2018).

[34] Muhammad Qamar Raza and Abbas Khosravi. 2015. A review on artificial intelligence based load demand forecasting techniques for smart grid and buildings. Renewable and Sustainable Energy Reviews 50 (2015), 1352–1372.

[35] Sebastian Ruder. 2017. An overview of multi-task learning in deep neural networks. arXiv preprint arXiv:1706.05098 (2017).

[36] Ruslan Salakhutdinov, Andriy Mnih, and Geoffrey Hinton. 2007. Restricted Boltzmann machines for collaborative filtering. In Proceedings of the 24th international conference on Machine learning. ACM, 791–798.

[37] Suvash Sedhain, Aditya Krishna Menon, Scott Sanner, and Lexing Xie. 2015. Autorec: Autoencoders meet collaborative filtering. In Proceedings of the 24th International Conference on World Wide Web. ACM, 111–112.

[38] Nitin Anand Shrivastava, Abbas Khosravi, and Bijaya Ketan Panigrahi. 2015. Prediction interval estimation of electricity prices using PSO-tuned support vector machines. IEEE Transactions on Industrial Informatics 11, 2 (2015), 322– 331.

[39] SHEN Xin, Hongxia Yang, Weizhao Xian, Martin Ester, Jiajun Bu, Zhongyao Wang, and Can Wang. 2018. Mobile Access Record Resolution on Large-Scale Identifier-Linkage Graphs. In Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. ACM, 886–894.
