# 追随先知：延迟反馈下的准确在线转化率预测

*Follow the Prophet: Accurate Online Conversion Rate Prediction in the Face of Delayed Feedback*

**作者**　Haoming Li、Feiyang Pan、Xiang Ao（通信作者）、Zhao Yang、Min Lu、Junwei Pan、Dapeng Liu、Lei Xiao、Qing He。

**机构**　中国科学院计算技术研究所智能信息处理重点实验室、中国科学院大学、腾讯。

**出处**　SIGIR ’21，2021 年 7 月 11–15 日，加拿大线上会议，5 页。译自 arXiv:2108.06167v1。[DOI](https://doi.org/10.1145/3404835.3463045)

**原文版权**　© 2021 ACM。个人或课堂用途可免费复制，条件是复制品不得用于营利或商业利益，并须在首页保留声明和完整引文。非 ACM 所有的内容须遵守各自版权。注明出处可作摘要。其他复制、再版、上传至服务器或列表再分发须另获许可及／或付费。联系 permissions@acm.org。

## 摘要

在线广告的转化反馈可能延迟几分钟到几天，不同广告和用户的延迟差异很大，给在线学习系统的设计带来困难。本文提出「追随先知」（Follow the Prophet，FTP）。如果所有已记录样本都能立即收到反馈，就能得到一个摆脱反馈延迟的理想模型，称为「先知」。虽然当前时点的在线学习无法获得这样的先知，但我们可以在多任务预测之上学习聚合策略，模仿先知的预测。每个任务刻画一个观察期限内的反馈规律。我们提出聚合策略的目标函数和优化方法，并用历史日志模仿先知。在三个真实广告数据集上的实验表明，所提方法优于已有基线。

**ACM CCS 分类**　计算方法 → 机器学习。  
**关键词**　在线广告、转化率预测、延迟反馈。

## 1 引言

转化率（CVR）预测是在线广告的重要任务之一，目标是估计用户在看到广告后完成指定行为（如下单）的概率 [1, 15, 17, 20]。广告被展示或点击后，即使发生了转化，反馈也可能晚几分钟到几天才送达 [10]。对还没有反馈的展示，系统无法确定它以后是否会转化。直接将这些样本标为负可能使 CVR 预测有偏。常见做法是等一段时间再打负标签 [5, 9, 14]，代价是模型滞后于最新数据。

由于始终有部分样本的标签未确定，难以直接用标准二元交叉熵训练在线 CVR 模型。我们关心两个问题：延迟反馈下应怎样定义学习目标，又应怎样学习满足这一目标的预测器。

本文提出通用方法 FTP。我们先构造一个知道如何充分使用数据的理想模型，以定义学习目标，再模仿该模型来学习实际预测器。这一「先知」在没有反馈延迟影响的理想化数据集上训练，可以利用具有完整反馈的历史子集构造。随后，我们针对不同反馈期限设置多个任务及各自的目标。先知的输出作为参照，用于为每条样本选择合适的任务。最后，在各任务预测之上学习聚合策略，通过训练流水线使聚合过程模仿构造出的先知。

FTP 无需假定特定的延迟分布或最终标签分布。它围绕模仿先知的目标直接优化，适用于在线训练，容易部署到实际广告系统。我们在两个公开数据集和一个大型内部数据集上开展流式模拟，以评估在线广告场景中的表现。实验表明，FTP 优于所比较的已有先进方法。

## 2 相关工作

已有多项工作研究广告转化预测中的反馈延迟 [1, 15, 17, 20]。Chapelle [5] 的 DFM 用生存分析估计延迟，假定延迟服从指数分布。Yoshikawa 和 Imai [26] 将其扩展为非参数模型 NoDeF。Yasui 等人 [25] 将延迟反馈视为数据偏移，提出 FSIW，通过重要性加权处理测试分布与观测分布之间的差异。

这些方法的一个缺点是难以应用于基于梯度下降的在线训练 [2, 16, 23]。Ktena 等人 [14] 提出「假负例」流式数据流水线，所有样本到达时先标为负，转化反馈到达后再复制并标为正。为了基于这种数据形式估计转化率，他们提出 PU 损失 [6, 13, 21]、假负例加权损失（FNW）和假负例校准方法（FNC）[14]。

## 3 问题定义

暂不考虑延迟时，CVR 预测可以写成数据集 $\mathcal D=\{(x_i,y_i)\}_{i=1}^N$ 上的二分类概率预测。$x$ 是广告和用户属性等特征，$y$ 表示是否转化 [15, 19]。

对于存在延迟的在线 CVR 预测，系统在时刻 $\tau$ 维护如下数据集。

$$
\mathcal D_\tau=\{(s_i,t_i,x_i,y_i,\tau-s_i)\}_{i=1}^{N_\tau}.
\tag{1}
$$

$s$ 是样本首次记录的时间，$t$ 为收到转化反馈的时间。在 $\tau$ 之前仍未收到反馈时暂记 $t=\infty$。对于观察期 $d=\tau-s$，观测标签为

$$
y_d=y_{\tau-s}=
\begin{cases}
1,&\tau\text{ 之前收到转化反馈},\\
0,&\text{其他情况}.
\end{cases}
\tag{2}
$$

定义最大反馈延迟 $d_{\max}$：如果到 $s+d_{\max}$ 仍未转化，系统便将该样本视为不转化。

$$
y_{d'}\equiv y_{d_{\max}},\qquad d'>d_{\max}.
\tag{3}
$$

因此，最终归因口径下的转化率定义为

$$
\Pr(\mathrm{conversion}\mid x):=\Pr(y_{d_{\max}}=1\mid x).
\tag{4}
$$

## 4 追随先知

FTP 的模型和数据流水线如图 1。它包含三个部分：给出理想预测的先知、刻画各观察期限反馈规律的多个任务，以及以先知为目标训练的聚合策略。

![FTP 的三个组成部分，分别为各期限任务的数据流水线、多任务预测架构和模仿先知的聚合策略](Follow%20the%20Prophet-%20Accurate%20Online%20Conversion%20Rate%20Prediction%20in%20the%20Face%20of%20Delayed%20Feedback_files/figure-1.png)

**图 1.** FTP 的模型与数据流水线设计。

### 4.1 构造先知

当一条新样本刚被记录时，系统只有它的特征 $x$，无法用尚未到达的反馈确定标签。具体而言，时刻 $\tau$ 的日志中只有 $y_{\tau-s}$，但式（4）的 CVR 目标需要 $y_{d_{\max}}$。若能获得覆盖全部反馈的理想数据，就可以用以下数据训练理想模型。

$$
\mathcal D_\tau^*=\{(s_i,t_i,x_i,y_{d_{\max}})\}_{i=1}^{N_\tau}.
\tag{5}
$$

我们称以 $\mathcal D_\tau^*$ 充分训练的 CVR 模型为时刻 $\tau$ 的「先知」，它的预测称为「预言」。真实时间为 $\tau$ 时，无法取得完整的 $\mathcal D_\tau^*$。但根据式（3），对于 $s_i<\tau-d_{\max}$ 的样本有

$$
\mathcal D_{\tau,d_{\max}}:=\left.\mathcal D_\tau\right|_{s_i<\tau-d_{\max}}
\equiv\mathcal D_{\tau-d_{\max}}^* .
\tag{6}
$$

因为这些点击在 $\tau$ 时均已跨过最大反馈期限，所有归因期内的反馈都已收齐。因此可以用这个历史子集构造截至 $\tau-d_{\max}$ 的先知。

### 4.2 面向延迟反馈的多任务学习

若不存在延迟，可以用标准二元交叉熵优化单个 CVR 模型。存在延迟时，这种做法无法妥善处理尚无反馈的样本。为此，我们设置多个预测任务，分别估计不同期限内的转化概率。第 $k$ 个任务的输出为 $\hat y_k=f_k(x)=\Pr(y_{d_k}=1\mid x)$，其中 $0<d_1<d_2<\cdots<d_K=d_{\max}$。与式（6）类似，对任务 $k$，可用的日志子集为

$$
\mathcal D_{\tau,d_k}:=\left.\mathcal D_\tau\right|_{s_i<\tau-d_k}.
\tag{7}
$$

各任务的二元交叉熵目标为

$$
\mathcal L_k=-y_{d_k}\log f_k(x)-(1-y_{d_k})\log(1-f_k(x)).
\tag{8}
$$

只用 $s_i<\tau-d_k$ 的样本，可保证 $y_{d_k}$ 到当前为止已经确定。每个任务的训练样本对于其自身期限都具有完整标签。这是本方法与已有方法的主要区别之一。这样的规则也方便搭建在线流水线，如图 1(a) 所示，每个任务可从自己的数据流持续获取刚刚成熟的样本，增量更新。

模型可以采用不同的深度多任务结构 [3, 22]，如共享底座 [4]、跨语言参数共享 [7]、混合专家（MoE）[8, 11, 24]、多门控混合专家（MMoE）[18] 或 MT-FwFM [20]。

### 4.3 模仿先知的聚合策略

聚合策略把不同任务组合为最终预测。对输入 $x$，通过 softmax 输出权重 $(g_1(x),\ldots,g_K(x))$。预测时取各任务输出的加权平均（图 1(b)）。

$$
\hat y_{\mathrm{FTP}}=\sum_{k=1}^K g_k(x)f_k(x).
\tag{9}
$$

#### 4.3.1 策略损失

策略模型按图 1(c) 的方式追随先知。已有各任务预测 $\hat y_k=f_k(x)$ 和先知预测 $\hat y^*=f^*(x)$ 时，找出最接近先知的任务 $k^*$。

$$
k^*=\arg\min_k|\hat y^*-\hat y_k|.
\tag{10}
$$

策略应把最大权重分给任务 $k^*$，因此采用普通多分类交叉熵。

$$
\mathcal L_{\mathrm{policy}}=-\sum_{k=1}^K \mathbb 1(k=k^*)\log g_k(x).
\tag{11}
$$

#### 4.3.2 训练数据流水线

为计算式（10），各任务在样本到达时的预测会写入在线日志。扩展日志记为

$$
\mathcal D'_\tau=\{(s_i,x_i,y_{\tau-s_i},\hat{\mathbf y}_{\mathrm{tasks},i})\}_{i=1}^{N_\tau}.
\tag{12}
$$

$\hat{\mathbf y}_{\mathrm{tasks},i}=(\hat y_{1,i},\ldots,\hat y_{K,i})$ 是当时各任务的在线输出。先知只能用 $\mathcal D_{\tau,d_{\max}}$ 构造，聚合策略也因此使用扩展日志中对应的成熟子集 $\mathcal D'_{\tau,d_{\max}}$ 训练。

## 5 实验

### 5.1 流式模拟

我们在离线评估中模拟在线流式学习。原始数据集为 $\mathcal D^*$，用模拟时钟 $\tau$ 控制可见信息。训练时只能访问 $\mathcal D_\tau$。每次更新后预测下一小时的样本并评估，再将 $\tau$ 向前移动一小时，重复以上过程。

### 5.2 数据集

- **Criteo 转化日志（Criteo-2014）**。常用的公开延迟反馈数据集 [5]，包含 60 天数据，$d_{\max}=30$ 天，最后 20 天用于评估。[数据集](https://labs.criteo.com/2013/12/conversion-logs-dataset/)
- **2017 腾讯广告算法大赛（Tencent-2017）**。包含 14 天点击与转化日志。根据竞赛讨论，将 $d_{\max}$ 设为 2 天并排除最后 2 天，剩余数据的最后 5 天用于评估。[竞赛页面](https://algo.qq.com/?lang=en)
- **腾讯广告转化日志（Tencent Ads）**。为检验生产数据上的效果，收集 3 个月的转化日志，采样后约 2 亿条样本，最后一个月用于评估。

### 5.3 对比方法

- **Prophet\***。直接在完整反馈数据 $\mathcal D^*$ 上构造的理想 CVR 模型，作为评估参照。
- **Waiting($d$)**。只以满足 $s<\tau-d$ 的样本更新模型，即只使用 $\mathcal D_{\tau,d}$。
- **FSIW**。反馈偏移重要性加权 [25]。其最初设计并非针对流式训练。
- **PU、FNW、FNC**。采用假负例流水线，分别使用 PU 损失、假负例加权损失和假负例校准 [14]。
- **FTP**。Criteo-2014 的任务期限为 1、7、14、21、30 天。Tencent-2017 为 1、6、24、48 小时。Tencent Ads 为 4 小时、1 天和 5 天。

所有方法均采用 DNN 作为基础模型。对两个公开数据集，先将各特征嵌入后拼接，再输入两个各含 128 单元的全连接层，激活函数为 Leaky ReLU。Criteo-2014 和 Tencent-2017 的 L2 正则化系数分别为 $10^{-6}$ 和 $10^{-7}$，模型由 Adam [12] 更新。在 FTP 中，各任务与策略网络共享嵌入层和底部第一个全连接层。[公开数据的实现代码](https://github.com/kmdict/FollowTheProphet)

### 5.4 结果

两个公开数据集各进行了 5 次随机运行，结果见图 2(a)(b)。图 2(c) 报告内部腾讯广告数据上相对于 Prophet* 的指标。图 2 显示，在三个数据集上，FTP 均稳定优于实际可用的对比方法。FSIW 的表现较弱。作者将其归因于 FSIW 并非为流式场景设计，难以直接利用最近的反馈。PU 损失在 Criteo-2014 和腾讯广告数据上较难收敛，[14] 也报告了类似问题。

![三个数据集上的对数损失与 ROC-AUC，内部数据集以 Prophet 星号为相对参照](Follow%20the%20Prophet-%20Accurate%20Online%20Conversion%20Rate%20Prediction%20in%20the%20Face%20of%20Delayed%20Feedback_files/figure-2.png)

**图 2.** 实验结果。「($d$)」为 Waiting($d$) 的缩写。上排为对数损失，下排为 ROC-AUC。腾讯广告一列以 Prophet* 为相对参照，叉号标记未给出可比结果的方法。

作者指出，调好等待期 $d$ 的 Waiting 在各数据集上也有较强表现，已有研究较少对这一基线加以讨论。在本文实验中，FTP 是唯一优于最佳 Waiting 配置的方法。

**表 1.** 各任务期限 $d_k$ 前收到的反馈比例（Feedback%），以及成为最接近先知的任务的频率（Best%）。

| 数据集 | 期限 | Feedback% | Best% |
| --- | ---: | ---: | ---: |
| Criteo-2014 | 1 天 | 60% | 9% |
| Criteo-2014 | 7 天 | 80% | 18% |
| Criteo-2014 | 14 天 | 90% | 24% |
| Criteo-2014 | 21 天 | 95% | 24% |
| Criteo-2014 | 30 天 | 100% | 25% |
| Tencent-2017 | 1 小时 | 73% | 23% |
| Tencent-2017 | 6 小时 | 83% | 23% |
| Tencent-2017 | 24 小时 | 95% | 26% |
| Tencent-2017 | 48 小时 | 100% | 28% |

表 1 用于分析 FTP 的表现。Feedback% 表示在相应任务期限内可收到的转化反馈比例，Best% 表示任务输出最接近先知预测的频率。作者强调两点。第一，每个任务均有相当机会成为最佳任务，说明不同期限的任务可以捕捉不同模式。第二，虽然 Criteo-2014 有 60% 的转化反馈在一天内到达，1 天任务的预测却不一定最优。FTP 以模仿先知为目标，无需直接学习未知的延迟时间分布。

## 6 结论

本文针对在线 CVR 预测提出 FTP 来缓解延迟反馈。我们构造多个任务以刻画不同期限的反馈模式，并在任务预测之上学习聚合策略。该策略以历史日志构造的理想「先知」为优化目标。三个真实广告数据集上的实验表明，FTP 优于所比较的先进方法。

## 致谢

本研究获 CCF–腾讯开放基金资助，并得到国家重点研发计划（2017YFB1002104）和国家自然科学基金（92046003、61976204、U1811461）支持。Xiang Ao 另获中国科学院青年创新促进会及北京市科技新星计划（Z201100006820062）支持。

## 参考文献

[1] Deepak Agarwal, Rahul Agrawal, Rajiv Khanna, and Nagaraj Kota. 2010. Estimating rates of rare events with multiple hierarchies through scalable log-linear models. In KDD. 213–222.

[2] Peter L Bartlett, Elad Hazan, and Alexander Rakhlin. 2007. Adaptive online gradient descent. In NeurIPS. 65–72.

[3] Jonathan Baxter. 2000. A model of inductive bias learning. JAIR 12 (2000), 149–198.

[4] Rich Caruana. 1997. Multitask learning. Machine learning 28, 1 (1997), 41–75.

[5] Olivier Chapelle. 2014. Modeling delayed feedback in display advertising. In KDD. 1097–1105.

[6] Marthinus Du Plessis, Gang Niu, and Masashi Sugiyama. 2015. Convex formulation for learning from positive and unlabeled data. In ICML. 1386–1394.

[7] Long Duong, Trevor Cohn, Steven Bird, and Paul Cook. 2015. Low resource dependency parsing: Cross-lingual parameter sharing in a neural network parser. In ACL. 845–850.

[8] David Eigen, Marc’Aurelio Ranzato, and Ilya Sutskever. 2013. Learning factored representations in a deep mixture of experts. In ICLR.

[9] Xinran He, Junfeng Pan, Ou Jin, Tianbing Xu, Bo Liu, Tao Xu, Yanxin Shi, Antoine Atallah, Ralf Herbrich, Stuart Bowers, et al. 2014. Practical lessons from predicting clicks on ads at facebook. In AdKDD. 1–9.

[10] Xiangnan He, Hanwang Zhang, Min-Yen Kan, and Tat-Seng Chua. 2016. Fast matrix factorization for online recommendation with implicit feedback. In SIGIR. 549–558.

[11] Robert A Jacobs, Michael I Jordan, Steven J Nowlan, and Geoffrey E Hinton. 1991. Adaptive mixtures of local experts. Neural computation 3, 1 (1991), 79–87.

[12] Diederik P Kingma and Jimmy Ba. 2015. Adam: A method for stochastic optimization. In ICLR.

[13] Ryuichi Kiryo, Gang Niu, Marthinus C du Plessis, and Masashi Sugiyama. 2017. Positive-unlabeled learning with non-negative risk estimator. In NeurIPS. 1674– 1684.

[14] Sofia Ira Ktena, Alykhan Tejani, Lucas Theis, Pranay Kumar Myana, Deepak Dilipkumar, Ferenc Huszár, Steven Yoo, and Wenzhe Shi. 2019. Addressing delayed feedback for continuous training with neural networks in CTR prediction. In RecSys. 187–195.

[15] Kuang-chih Lee, Burkay Orten, Ali Dasdan, and Wentong Li. 2012. Estimating conversion rate in display advertising from past erformance data. In KDD. 768– 776.

[16] Xun Liu, Wei Xue, Lei Xiao, and Bo Zhang. 2017. Pbodl: Parallel bayesian online deep learning for click-through rate prediction in tencent advertising system. arXiv preprint arXiv:1707.00802 (2017).

[17] Quan Lu, Shengjun Pan, Liang Wang, Junwei Pan, Fengdan Wan, and Hongxia Yang. 2017. A practical framework of conversion rate prediction for online display advertising. In AdKDD. 1–9.

[18] Jiaqi Ma, Zhe Zhao, Xinyang Yi, Jilin Chen, Lichan Hong, and Ed H Chi. 2018. Modeling task relationships in multi-task learning with multi-gate mixture-of-experts. In KDD. 1930–1939.

[19] Feiyang Pan, Xiang Ao, Pingzhong Tang, Min Lu, Dapeng Liu, Lei Xiao, and Qing He. 2020. Field-aware Calibration: A Simple and Empirically Strong Method for Reliable Probabilistic Predictions. In WWW. 729–739.

[20] Junwei Pan, Yizhi Mao, Alfonso Lobos Ruiz, Yu Sun, and Aaron Flores. 2019. Predicting different types of conversions with multi-task learning in online advertising. In KDD. 2689–2697.

[21] Marthinus C du Plessis, Gang Niu, and Masashi Sugiyama. 2014. Analysis of learning from positive and unlabeled data. In NeurIPS. 703–711.

[22] Sebastian Ruder. 2017. An overview of multi-task learning in deep neural networks. arXiv preprint arXiv:1706.05098 (2017).

[23] Doyen Sahoo, Quang Pham, Jing Lu, and Steven CH Hoi. 2018. Online deep learning: learning deep neural networks on the fly. In IJCAI. 2660–2666.

[24] Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. 2017. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. In ICLR.

[25] Shota Yasui, Gota Morishita, Fujita Komei, and Masashi Shibata. 2020. A Feedback Shift Correction in Predicting Conversion Rates under Delayed Feedback. In WWW. 2740–2746.

[26] Yuya Yoshikawa and Yusaku Imai. 2018. A nonparametric delayed feedback model for conversion rate prediction. arXiv preprint arXiv:1802.00255 (2018).
