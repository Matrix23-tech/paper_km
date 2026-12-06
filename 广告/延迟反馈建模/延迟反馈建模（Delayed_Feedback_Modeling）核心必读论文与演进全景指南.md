> Note: the links and images in this document may point to external sources. Please review them before opening.

# 计算广告延迟反馈建模（Delayed Feedback Modeling）核心必读论文与演进全景指南

自 Criteo 的 Olivier Chapelle 在 KDD 2014 发表奠基之作 《Modeling Delayed Feedback in Display Advertising》（简称 DFM） 以来，延迟反馈建模已成为计算广告（oCPX / tROAS / VBB）与推荐系统转化率（CVR）及终身价值（LTV）预估领域最核心的研究分支之一。

在 Chapelle (2014) 之后，学术界与工业界围绕 “如何打破指数分布强假设”、 “如何在实时流式训练（Online Streaming Learning）中平衡样本新鲜度（Freshness）与标签准确性（Accuracy）” 以及 “如何从单次点击单次转化（OPC）扩展到多次转化 / 连续价值（MPC / LTV）” 展开了深度的技术演进。

## 1. 十年技术演进脉络全景图

后 DFM 时代的代表性研究可以清晰地划分为 五大技术流派：

**技术起点**　KDD 2014，Chapelle 的 DFM（生存分析 + 指数分布假设，离线批量训练）。

| 技术流派 | 研究重点 | 代表工作 |
| --- | --- | --- |
| 一、分布泛化 | 打破指数分布假设 | Weibull（2017）、NoDeF（2018）、Beta 生存（2019） |
| 二、流式重要性采样 | 实时样本回补 + IS 无偏纠偏 | FNW / FNC（RecSys 2019）、FSIW（WWW 2020）、ES-DFM（AAAI 2021）★、DEFER（KDD 2021）★、DEFUSE（WWW 2022）★ |
| 三、点击后辅助校准 | 引入中间行为与多窗口融合 | Post-Click（IJCAI 2020）、FTP（SIGIR 2021）、GDFM（NeurIPS 2022）、MISS（AAAI 2024） |
| 四、多次转化与 LTV | 解决 MPC 与长周期价值累加 | Neg-Binomial（KDD 2020）、Google 延迟分桶与温度计编码（2021）★ |
| 五、免重训参数更新 | 利用影响函数直接修正参数 | ULC（2023）、IF-DFM（AAAI 2025，见第 6 节） |

## 2. 第一阶段：打破 “指数分布” 假设（离线 / 参数与非参数演进）

Chapelle (2014) 的 DFM 模型借用生存分析（Survival Analysis），假设转化延迟时间 $D\sim\operatorname{Exponential}(\lambda(x))$（指数分布）。但在真实工业场景中，不同广告主、不同品类的延迟分布往往呈现多峰、长尾或非单调特性，指数分布假设会产生严重的模型设定偏差（Model Misspecification）。

### 必读论文 1：NoDeF — 非参数化延迟反馈模型的代表作

**论文标题**：A Nonparametric Delayed Feedback Model for Conversion Rate Prediction (arXiv 2018)

**作者团队**：Yuya Yoshikawa, Yusaku Imai

**核心思想**：彻底抛弃了指数分布或威布尔分布（Weibull Distribution）等参数化假设。将延迟时间分布表示为一组核函数（Kernel Functions）或时间分桶的加权和，通过神经网络直接从数据中非参数化地拟合任意形状的延迟分布曲线，奠定了后续工业界 “时间分桶（Delay Bucketing）” 的思想基础。

## 3. 第二阶段：流式训练与重要性采样（工业界精排 CVR 最核心的主战场）

随着工业界全面转向 实时流式学习（Online / Continual Learning），离线重训的 DFM 已无法满足毫秒级特征更新的需求。如果在流式训练中不等待直接拿实时样本训练，会产生大量 “假负样本（Fake Negatives，即最终会转化但当前时刻尚未转化的样本）”。

围绕 “样本何时入流 + 转化后如何回补（Duplication/Replay） + 如何用重要性采样（Importance Sampling, IS）消除分布偏移”，诞生了业界最著名的 “流式延迟反馈四部曲”（Twitter → CyberAgent → 阿里妈妈）：

### 必读论文 2：FNW / FNC — 开启深度流式延迟反馈与假负样本加权

**论文标题**：Addressing Delayed Feedback for Continuous Training with Neural Networks in CTR Prediction (RecSys 2019)

**作者团队**：Sofia Ira Ktena et al. (Twitter)

**数据流设计**：等待窗口 $w_o=0$（零等待）。所有点击样本产生后立即标为  负样本（$y=0$）送入模型训练以保证极致的时效性；一旦后续某时刻真正发生了转化，立刻复制（Duplicate）一条相同的样本并标为正样本（$y=1$）  重新打入实时训练流。

**核心公式与贡献**：

由于正样本被喂了两次（第一次当假负样本、第二次当正样本），导致观测分布 $q(x,y)$ 与真实分布 $p(x,y)$ 发生偏移。作者利用重要性采样（IS）推导出无偏损失函数 FNW （Fake Negative Weighted） 与 FNC（Fake Negative Calibration）：

$$
\begin{aligned}
\mathcal L_{\mathrm{FNW}}(x,y_{\mathrm{obs}})
={}&-y_{\mathrm{obs}}(1+f_\theta(x))\log f_\theta(x)\\
&-(1-y_{\mathrm{obs}})(1-f_\theta(x))(1+f_\theta(x))\log(1-f_\theta(x))
\end{aligned}
$$

**局限性**：零等待导致早期涌入海量的假负样本，且假设特征边缘分布 $p(x)=q(x)$（实际上因为正样本重复入流，$q(x)=p(x)(1+p(y=1\mid x))\ne p(x)$，存在理论近似误差）。

### 必读论文 3：FSIW — 不做样本回补的等待窗口重要性加权

**论文标题**：A Feedback Shift Correction in Predicting Conversion Rates under Delayed Feedback (WWW 2020)

**作者团队**：Shota Yasui et al. (CyberAgent)

**核心思想**：将延迟反馈视为一种协变量 / 反馈偏移（Feedback Shift）。不采用 FNW 的 “转化后再复制重放” 机制，而是设定一定的等待时间（Elapsed Time $e$），直接利用预训练的辅助延迟模型估算样本在已流逝时间 $e$ 内尚未转化的概率，通过逆倾向得分（IPS /Importance Weighting）对观测到的正负样本直接加权修正。同一团队同年还在 SIGIR 2020 发表了 Dual Learning Algorithm for Delayed Conversions (DLA-DF)，提出交替训练 CVR 预估器与偏差估计器的对偶学习框架。

### 必读论文 4：ES-DFM — 引入 “短期观察窗口” 平衡新鲜度与假负样本（高引必读 ★）

**论文标题**：Capturing Delayed Feedback in Conversion Rate Prediction via Elapsed-Time Sampling (AAAI 2021)

**作者团队**：即便在工业界也被广泛落地的 阿里巴巴（Alibaba） 团队（Yang et al.）

**核心痛点**：FNW 完全不等待（$w_o=0$），导致哪怕只延迟 5 分钟的转化也会先作为假负样本污染模型；而 FSIW 等待太久且不回补窗口外的慢转化。

**核心设计（Elapsed-Time Sampling）**：

1. 设置短期观察窗口 $w_o$（如 15 ～ 30 分钟）： 所有点击样本先在缓存池里等待 $w_o$ 时间。如果在这 30 分钟内转化了，直接作为真·正样本入流（彻底消除了占总转化 50% 以上的短延迟假负样本！）；如果满 30 分钟还没转化，作为负样本入流。
2. 窗口外延迟正样本回补： 如果某样本在超过 $w_o$ 后（例如第 3 天）发生了延迟转化，将其复制作为正样本重新回补进训练流。
3. 修正重要性采样： 引入辅助任务预测 “窗口外延迟转化概率 $p(d>w_o,y=1\mid x)$”，对观测损失进行重要性加权纠偏。

### 必读论文 5：DEFER — 真负样本同样重要！解决特征分布偏移（高引必读 ★）

**论文标题**：Real Negatives Matter: Continuous Training with Real Negatives for Delayed Feedback Modeling (KDD 2021)

**作者团队**：Siyu Gu, Xiang-Rong Sheng, Guorui Zhou, Xiaoqiang Zhu (阿里妈妈搜索广告团队 )

**一针见血的洞察**：在 FNW 和 ES-DFM 中，只有延迟转化的正样本会被复制重放（Duplicate）进模型，而真正的负样本（Real Negatives）永远只进模型一次！这导致两个严重后果：① 样本特征分布发生偏移（$q(x)\ne p(x)$），高转化人群的特征在流式训练中被重复曝光；② 模型在归因窗口结束时从未见过确定性的 “真负样本（Real Negatives）”。

**核心设计**：在 ES-DFM 的基础上，当完整的归因窗口 $M$（如 1 天或 7 天）结束时，将真正的负样本（Real Negatives）以及窗口内已转化的正样本（Immediate Positives）带着最终确定的真实标签再次回补（Duplicate）进训练流！配合时间敏感的深度网络结构，首次在流式训练中严格保证了 $q(x)$ 与真实特征分布对齐。

### 必读论文 6：DEFUSE & Bi-DEFUSE — 四象限细粒度无偏估计的集大成者（高引必读 ★）

**论文标题**：Asymptotically Unbiased Estimation for Delayed Feedback Modeling via Label Correction (WWW 2022)

**作者团队**：Yu Chen et al. (阿里妈妈淘宝搜索广告团队 )

**核心突破（为什么它是 IS 流派的天花板）**：作者指出，此前所有方法（FNW、 ES-DFM、 DEFER）在推导重要性权重时，都犯了一个隐蔽的数学错误：把实时流里观测到的负样本（Observed Negatives，实际上混杂了 “真负样本 RN” 和 “尚未转化的假负样本 FN”）一刀切地赋予了相同的权重，导致它们本质上都是有偏估计！

**四类样本精细拆解**：DEFUSE 将训练流中的样本严格拆解为四类：窗口内立即正样本（IP）、真负样本（RN）、假负样本（FN）、窗口外回补延迟正样本（DP）。

**两阶段无偏校准**：先推断观测负样本中属于 “假负样本（FN）” 的条件概率 $z(x)$，再代入重要性采样公式实现真正的渐近无偏估计。

**工程利器 Bi-DEFUSE**：针对窗口内立即成交（IP，无延迟偏差）和窗口外延迟成交（DP，有延迟偏差）分布差异大的特点，提出双分布多任务架构：窗口内成交分支直接用标准交叉熵无偏训练，仅对窗口外延迟分支使用 DEFUSE 纠偏，最终推理时将两分支相加，大幅降低了重要性采样权重的方差！

### 流式重要性采样四大数据管道横向对比表

| 模型名称 | 发表顶会与机构 | 初始等待窗口（$w_o$） | 哪些样本会在后续被复制重放（Duplicate）？ | 核心优势与历史地位 |
| --- | --- | --- | --- | --- |
| FNW / FNC | RecSys 2019（Twitter） | $w_o=0$（立即入流） | 所有发生转化的正样本 | 开创流式假负样本重放与 IS 加权范式，但假负样本噪声极大 |
| ES-DFM | AAAI 2021（Alibaba） | $w_o>0$（如 30 min） | 仅在 $w_o$ 窗口外才发生转化的延迟正样本（DP） | 用极短等待窗口过滤掉大半立即转化，大幅减少假负样本 |
| DEFER | KDD 2021（Alimama） | $w_o>0$ | 归因周期结束后，重放真负样本（RN）+ 全体正样本 | 强调“真负样本”价值，解决正样本单边重放导致的特征分布偏移 |
| DEFUSE | WWW 2022（Alimama） | 兼容任意窗口（$w_o\ge0$） | 兼容 FNW / ES-DFM / DEFER 所有重放机制 | 严格区分观测负样本中的 RN 与 FN，配合 Bi-DEFUSE 双分支实现低方差真无偏 |

## 4. 第三阶段：利用点击后中间行为与多窗口融合（辅助校准流派）

当归因窗口拉长到 7 天、 14 天甚至 30 天时，仅靠点击那一刻的静态特征 $x$ 去猜用户几天后转不转化，信息量太弱了。这一流派的核心思想与我们在前面讨论的 Google 论文中的 Auxiliary Information （Label so far） 异曲同工：把点击之后、最终转化之前产生的中间行为（加购、留存、早期付费）或多时间尺度的预测融合进来。

### 必读论文 7：Post-Click Calibration — 引入点击后序列行为动态校准风险函数

**论文标题**：An Attention-based Model for Conversion Rate Prediction with Delayed Feedback via Post-Click Calibration (IJCAI2020)

**作者团队**：Yumin Su et al.

**核心思想**：用户点击广告后在端内的停留时长、浏览深度、加购等 Post-Click Behaviors （点击后行为） 蕴含极强的转化意图。论文利用自注意力机制（Self-Attention）提取用户点击后行为特征，去动态校准生存分析中的风险函数（Dynamic Hazard Function），让延迟分布预测随用户的端内深度行为实时自适应调整。

### 必读论文 8：GDFM — 统一早期转化与点击后行为的信息论框架

**论文标题**：Generalized Delayed Feedback Model with Post-Click Information in Recommender Systems (NeurIPS 2022)

**作者团队**：Siyu Yang, De-Chuan Zhan ( 南京大学 LAMDA)

**核心思想**：将 “早期转化信号” 和 “点击后用户中间行为（如收藏、加购、早期留存）” 统一建模为随机点击后信息（Stochastic Post-Click Information），并从理论上证明了延迟反馈带来的性能损失可分解为时间分布差（Temporal Gap）与样本复杂度差（Sampling Gap），利用条件熵衡量不同中间行为的信息质量并对训练目标动态重加权。

### 必读论文 9：FTP 与 MISS — 多等待窗口子模型动态融合

论文标题 1 （FTP）： Follow the Prophet: Accurate Online Conversion Rate Prediction in the Face of Delayed Feedback (SIGIR2021, 腾讯 & 中科院 )论文标题 2 （MISS）： Online Conversion Rate Prediction via Multi-Interval Screening and Synthesizing under Delayed Feedback(AAAI 2024)

**核心思想**：单一的观察等待窗口 $w_o$ 永远无法完美兼顾 “新鲜度” 和 “准确率”。这两篇论文采用多任务共享底层（Shared-Bottom）、顶部挂载多个对应不同等待时间窗口（如 15min、 2h、 1d、 7d）的预测头（Multi-Interval Heads）。短窗口头负责捕捉最新实时趋势，长窗口头负责提供高准确率的无偏锚点，再通过在线专家聚合策略（Follow the Prophet / Synthesizing Aggregation）动态合成最终预估值。

## 5. 第四阶段：从 “单次转化（0/1）” 走向 “多次转化与连续价值（MPC / LTV）”

前面所有论文（Chapelle 2014、 FNW、 ES-DFM、 DEFUSE）解决的都是 OPC （Once-Per-Click，单次点击最多算一次转化，标签 $y\in\{0,1\}$）的二分类问题。而在游戏内购、混合变现、打车频次及 tROAS / VBB 价值出价 中，单次点击后在窗口期内会发生多次付费或天级增量价值回传（MPC， Many-Per-Click，标签 $y\in[0,\infty)$）。

### 必读论文 10：Negative Binomial DFM — 首个单次点击多次转化参数化延迟模型

**论文标题**：Delayed Feedback Model with Negative Binomial Regression for Multiple Conversions (AdKDD 2020)

**作者团队**：Y. Choi et al.

**核心思想**：将 Chapelle (2014) 扩展到多次转化场景，假设总转化次数服从负二项分布（Negative Binomial Distribution），且相邻两次转化之间的时间间隔服从指数分布，利用次序统计量（Order Statistics）联合训练。

**局限性**：仅适用于整数计数（Count），无法直接扩展到连续金额（Float Value / LTV），且损失函数非凸，在流式学习中容易陷入 “高转化率 + 长延迟” 或 “低转化率 + 短延迟” 的局部极值。

### 必读论文 11：Google Delay Buckets & Thermometer Encoding （即您刚精读的这篇 ★）

**论文标题**：Handling Many Conversions Per Click in Modeling Delayed Feedback (Google Research, 2021, arXiv:2101.02284)

**作者团队**：Ashwinkumar Badanidiyuru et al. (Google Ads 核心算法团队 )

**为什么它是做 LTV 与 tROAS 必读的圣经**：它是目前工业界唯一公开的、专门解决 “最长 90 天窗口 + 单次点击任意多次转化 / 连续价值累加（MPC & Value） + 实时在线流式训练”的非参数化完整工业方案。通过 延迟分桶（Delay Buckets） + 温度计后缀编码（Thermometer Encoding） + 已发生累计标签辅助特征（Label so far），完美解决了非参数化多次转化建模中的标签稀疏与非平稳漂移问题。

## 6. 第五阶段：最新前沿 —— 免辅助模型与影响函数参数直接修正（2023–2025）

传统的 IS 方法（ES-DFM、 DEFUSE）和分桶方法都依赖额外的辅助延迟模型（Auxiliary Delay Models）以及重复回放样本（Sample Duplication），这不仅增加了线上训练算力开销，而且辅助模型自身的预估误差会传导给主模型。

### 必读论文 12：IF-DFM — 利用影响函数（Influence Functions）实现免重训直接改参数

**论文标题**：Delayed Feedback Modeling with Influence Functions (AAAI 2025)

**作者团队**：Chenlu Ding, Jiancan Wu, Xiang Wang et al. (中科大 & 香港理工 & Upwork)

**核心颠覆思想**：当一条昨天被当作 “假负样本（$y=0$）” 训练过的点击，在今天收到了延迟回传变成了 “正样本（$y=1$）” 时，我们为什么非要把它复制一遍重新扔进梯度下降流里，或者去猜它的重要性权重呢？IF-DFM 引入统计学中的 影响函数（Influence Functions），直接从数学上推导出：“如果当初这条样本的标签从 0 翻转成 1，会对当前神经网络的参数 $\theta$ 产生多大的参数变化量 $\Delta\theta$”！通过将逆海森矩阵向量积（Inverse Hessian-Vector Product, iHVP）转化为高效的随机优化问题， IF-DFM 无需训练任何辅助延迟模型，即可在收到延迟转化回传和最新行为数据时，直接对模型参数进行精准的外科手术式修正。

## 7. 给算法工程师的阅读顺序与业务落地选型指南

如果您正在设计广告或推荐系统的延迟反馈模块，建议按照您的具体业务形态直接对号入座选择重点精读与复现的论文：

1. 场景 A：你在做媒体侧 / 推荐侧的实时 CVR 预估（0/1 二分类，如电商购买、表单提交、首充激活）

   **首选必读与落地组合**： 《ES-DFM》（AAAI'21） → 《DEFER》（KDD'21） → 《Bi-DEFUSE》（WWW'22）。

   **落地建议**： 直接采用 Bi-DEFUSE 架构 —— 设置 15 ～ 30 分钟短观察窗口，将模型拆分为 “窗口内立即转化塔（直接用标准 BCE Loss）” 与 “窗口外延迟转化塔（采用 DEFUSE 四类样本重要性加权）”，这是目前工业界二分类流式 CVR 延迟反馈公认的最强Baseline。

2. 场景 B：你在做长周期 ROAS 出价 / 用户 LTV 价值预估 / 混合变现天级增量回传（连续值 / 多次转化）

   **首选必读与落地组合**： 《Google: Handling Many Conversions Per Click》 (2021) + 《GDFM》 (NeurIPS'22)。

   **落地建议**： 二分类的 IS 权重公式（如 FNW/DEFUSE）无法直接处理连续金额的多次累加。在处理多天增量 LTV 时，应采用 Google论文的 “温度计剩余窗口分桶 + 截止当前累计真实收入（Label so far）作为强特征” 的递推补全范式，或结合我们在前文设计的统一水位线（High-Water Mark）差分回传机制。

## Sources

- [An Attention-based Model for Conversion Rate Prediction with Delayed Feedback via Post-click Calibration - IJCAI](https://ijcai.org/proceedings/2020/0487.pdf)
- [Addressing Delayed Feedback in Conversion Rate Prediction via Influence Functions - arXiv](https://arxiv.org/html/2502.01669v1)
- [Generalized Delayed Feedback Model with Post-Click Information in Recommender Systems - OpenReview](https://openreview.net/pdf?id=IvJj3CvjqHC)
- [Delayed Feedback Modeling with Influence Functions - AAAI Publications](https://ojs.aaai.org/index.php/AAAI/article/view/38483/42445)
- [Modeling delayed feedback in display advertising - Semantic Scholar](https://www.semanticscholar.org/paper/Modeling-delayed-feedback-in-display-advertising-Chapelle/9eed333dcaade2c1dd32590eff6b0c0e670a5674)
- [搜广推之延迟反馈建模 - TangShusen](https://tangshusen.me/2024/03/24/delay-feedback/)
- [Freshness or Accuracy, Why Not Both? Addressing Delayed Feedback via Dynamic Graph Neural Networks - arXiv](https://arxiv.org/html/2308.08071)
- [Asymptotically Unbiased Estimation for Delayed Feedback Modeling via Label Correction - arXiv](https://arxiv.org/pdf/2202.06472)
- [Online Conversion Rate Prediction via Multi-Interval Screening and Synthesizing under Delayed Feedback - AAAI Publications](https://ojs.aaai.org/index.php/AAAI/article/view/28726/29402)
- [Generalized Delayed Feedback Model with Post-Click Information in Recommender Systems Supplementary Material](https://proceedings.neurips.cc/paper_files/paper/2022/file/a7f90da65dd41d699d00e95700e6fa1e-Supplemental-Conference.pdf)
