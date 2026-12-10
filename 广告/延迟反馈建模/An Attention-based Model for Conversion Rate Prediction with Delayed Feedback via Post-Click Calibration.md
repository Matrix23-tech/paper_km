# 基于注意力与点击后校准的延迟反馈转化率预测模型

*An Attention-based Model for Conversion Rate Prediction with Delayed Feedback via Post-click Calibration*

**作者**　Yumin Su¹、Liang Zhang¹（通信作者）、Quanyu Dai²、Bo Zhang¹、Jinyao Yan³、Dan Wang²、Yongjun Bao¹、Sulong Xu¹、Yang He¹、Weipeng Yan¹。

**机构**　¹ 京东，² 香港理工大学，³ 中国传媒大学。

**作者邮箱**　suyumin@jd.com、zhangliangshuxue@gmail.com、quanyu.dai@connect.polyu.hk、zhangbo35@jd.com、jyan@cuc.edu.cn、csdwang@comp.polyu.edu.hk，及京东邮箱 {baoyongjun, xusulong, landy, Paul.yang}@jd.com。

**出处**　第二十九届国际人工智能联合会议论文集（IJCAI-20），第 3522–3528 页。

## 摘要

在规模达数十亿美元的在线展示广告行业，转化率（CVR）预测越来越重要。它面临两大挑战。首先，稀少的用户历史数据具有复杂的非线性关系。其次，点击与相应转化之间的时间延迟可能非常长，从几秒到几周都有可能。已有模型往往难以应对转化行为的稀疏和延迟。

本文提出一种新的深度学习框架来应对这两项挑战。具体来说，我们利用从曝光与点击数据中预训练得到的嵌入辅助转化模型，并提出结合候选商品与历史序列的注意力及自注意力机制，从用户的点击序列中提取细粒度的个性化购买兴趣。为解决时间延迟问题，我们还利用丰富的点击后数据学习动态风险函数，使延迟模型更贴近真实分布。真实用户行为数据上的实验验证了所提方法的有效性。

## 1 引言

在线展示广告是智能电商的一项重要应用。广告主通过在发布者的网页上投放图片广告或内容来推广商品，例如在 Amazon 的商品页投放广告。广告主希望通过手机或桌面端的广告展示触达最可能产生兴趣的用户，促使用户点击广告，并最终完成转化等目标操作。在线广告市场提供了不同的广告产品以帮助广告主实现目标，其中按转化计费的广告产品正在出现，例如 Google AdWords 的 OCPA。相比点击，广告主更看重转化，因为这种计费方式转移了展示成效不佳的风险，也更直接关联收入。因此，在规模达数十亿美元的在线展示广告行业，点击率（CTR）和转化率（CVR）预测变得越来越重要。

巨大的商业价值推动了大量 CTR 或 CVR 预测算法研究。已有工作大多使用深度学习技术估计 CTR。例如，[Zhou et al., 2018] 提出深度兴趣网络（DIN），用注意力机制从历史行为中学习用户兴趣表示。这类方法大多在训练时使用高维、极稀疏的 ID 特征，例如用户 ID 和商品 ID，因此对数据量要求很高。现实中曝光与点击量很大，CTR 预测通常能够满足这一数据需求。CVR 预测的情况则不同。由于转化本身比点击少得多，CVR 任务的正样本远少于 CTR 任务中的正点击样本。因此，如何使用深度学习对复杂的非线性行为数据建模，同时避免潜在过拟合，是 CVR 预测的一项重要挑战。

除了数据稀疏，显著的转化延迟也是 CVR 预测特有的难题。CTR 预测中，曝光后几乎可以立即收集点击反馈。转化却可能在点击数天甚至更久后才发生。例如，用户点击电商商品广告后，可能只是把商品加入购物车以便进一步比较，数天后才下单。这类延迟反馈会产生大量「假负例」，即最终会转化的样本，由于当前尚未观测到转化而被暂时当作负例。这样既会加剧正转化信号的稀疏性，也可能因训练样本分布偏差而低估 CVR。

为处理时间延迟，已有工作主要尝试刻画广告点击至转化的延迟分布。[Chapelle, 2014] 引入指数概率模型，用来判断尚未转化的样本有多大可能是真负例。[Yoshikawa and Imai, 2018] 提出非参数延迟反馈模型，在不假设特定参数分布的情况下估计延迟。这些方法可归为静态延迟模型，因为给定点击时已有的信息，时间延迟分布在点击发生时便已确定，之后保持不变。

我们认为，随着点击后积累更多用户行为，延迟分布也应相应更新。例如，用户点击某件商品并加入购物车，几天未买，之后又浏览了一系列相关商品。这些后续行为可能揭示用户近期的强购买意图。这个实际场景反映出已点击商品的转化概率会动态变化。静态延迟模型难以利用这类丰富而多样的行为数据。

因此，我们提出一个两阶段深度神经网络框架来解决 CVR 预测中的两项挑战。第一阶段从曝光数据中提取点击兴趣，用预训练的 Telepath [Wang et al., 2017] 从商品图像生成稠密商品嵌入。第二阶段用这些嵌入替换稀疏商品 ID 特征，缓解数据稀疏问题。

第二阶段还包含一个基于注意力的转化模型，用于从点击序列中提取细粒度的个性化购买兴趣。我们利用自注意力在各段用户交互之间提取全局、高层次的转化兴趣模式，从点击历史中识别潜在与转化相关的商品，并刻画这些商品之间的关系。为解决时间延迟，我们提出基于生存分析的延迟模型，利用点击后信息校准转化模型。为联合训练第二阶段的两个模型，我们进一步提出一种 EM 算法，分别更新转化模型和延迟模型。真实电商数据上的广泛实验验证了这一两阶段框架的有效性。

## 2 相关工作

已有 CVR 预测工作主要采用传统模型。例如，[Lee et al., 2012; Rosales et al., 2012; Chapelle, 2014] 基于逻辑回归。[Lu et al., 2017] 提出基于梯度提升决策树（GBDT）的方法。[Yang et al., 2016] 和 [Ji et al., 2017] 使用图模型处理这个问题。这些方法可能难以充分刻画高度非线性的用户行为，推动了深度学习框架的应用。较新的 ESMM [Xiao et al., 2018] 采用深度网络，直接从曝光样本空间提取转化信号。然而，极其稀疏的转化信号容易被点击信号淹没。

延迟建模是 CVR 预测的重要部分，已有若干工作重点研究反馈延迟 [Chapelle, 2014; Ji et al., 2017; Safari et al., 2017; Yoshikawa and Imai, 2018]。[Chapelle, 2014] 是展示广告延迟反馈的早期研究，假定转化延迟服从指数分布。后续工作采用其他分布，例如 Weibull 分布 [Ji et al., 2017]，或用非参数模型 [Yoshikawa and Imai, 2018] 学习延迟分布。这些方法都假设延迟分布是静态的，即依据广告点击前的用户历史确定，不随后续行为改变。本文使用丰富的点击后数据学习动态延迟分布。

## 3 模型

用于 CVR 预测的两阶段深度学习框架见图 1。第一阶段从曝光中提取点击兴趣，利用曝光和点击信息支持第二阶段的学习。具体而言，利用预训练 Telepath [Wang et al., 2017] 从图像数据生成稠密商品嵌入。转化模型可以用这些嵌入替换稀疏商品 ID 特征，缓解数据稀疏问题。

![两阶段模型架构。第一阶段由预训练 Telepath 生成表征，第二阶段联合训练注意力转化模型与点击后生存模型](An%20Attention-based%20Model%20for%20Conversion%20Rate%20Prediction%20with%20Delayed%20Feedback%20via%20Post-Click%20Calibration_files/figure-1.jpg)

**图 1.** 两阶段深度学习框架。第二阶段左侧为转化模型，右侧为延迟模型，通过 EM 交替更新。

第二阶段从点击中提取转化兴趣。框架包含两个概率模型，即转化模型和延迟模型。转化模型预测某位用户点击广告后最终发生转化的概率。延迟模型刻画最终发生转化的商品从点击到转化的时间。我们使用所提出的 EM 算法联合训练两者。下文介绍具体方法。

### 3.1 转化模型

转化模型用于预测真实转化率。设观测数据集为 $\mathcal D=\{(X_i,H_i,y_i,d_i,e_i)\}$。$X_i$ 是候选商品特征，$H_i$ 是用户历史点击商品，$y_i$ 表示候选商品是否已转化，$d_i$ 是候选商品从点击到转化的延迟，$e_i$ 是从点击到当前观测时点的已过时长。

$X_i$ 由两类特征构成。第一类是用 Telepath [Wang et al., 2017] 从商品图像学习的稠密嵌入 $\mathbf s\in\mathbb R^n$，第二类是编码商品类别的独热向量 $\mathbf o\in\mathbb R^m$。因此 $X_i=(\mathbf s_i,\mathbf o_i)$。$H_i=\{(\mathbf s_l,\mathbf o_l)\}_{l=1}^L$ 包含按时间顺序排列的最近 $L$ 个点击商品。$y_i\in\{0,1\}$ 表示候选商品是否已转化，$d_i\in[0,\infty]$ 表示点击到转化的时间间隔，未转化时记为 $d_i=\infty$。$e_i\in[0,\infty)$ 是从点击到观测时点的时间间隔。用 $(X,H,Y,D,E)$ 表示 $\mathcal D$ 中这些字段对应的随机变量。观测到 $Y=0$ 时，转化仍可能在未来发生。因此引入最终转化变量 $C\in\{0,1\}$，表示候选商品的转化最终能否被观测到。

和 [Chapelle, 2014] 一样，我们假设最终转化只与候选商品 $X$ 和用户行为 $H$ 有关，即

$$
\Pr(C\mid X,H,E)=\Pr(C\mid X,H).
\tag{1}
$$

已过时长 $E$ 可能改变能否观测到转化的状态 $Y$，但不改变最终转化结果 $C$。与 [Chapelle, 2014] 不同，我们不假设转化延迟变量 $D$ 与观测时长 $E$ 之间相互独立。

首先提取候选商品 $X_i$ 的特征。用变换矩阵 $W_o\in\mathbb R^{k\times m}$ 将类别表示投影到稠密空间，再与商品嵌入拼接，随后接一个全连接层。

$$
\mathbf h_c=\mathcal F\big(\operatorname{concat}(\mathbf s_i,W_o\mathbf o_i)\big).
\tag{2}
$$

其中 $\mathcal F(\cdot)$ 是使用 ReLU 的全连接层。

另外，转化模型还要从时间有序的点击历史 $H_i$ 中提取用户潜在的转化兴趣。对历史中的每个商品进行相同的投影与拼接，令 $\mathbf x_l=\operatorname{concat}(\mathbf s_l,W_o\mathbf o_l)$。为提取历史点击序列中的潜在兴趣并缓解梯度消失，我们采用单层门控循环单元（GRU）[Cho et al., 2014]。

$$
\mathbf h_l=\mathcal G(\mathbf x_l,\mathbf h_{l-1}),\qquad l\in\{1,\ldots,L\}.
\tag{3}
$$

$\mathcal G(\cdot)$ 是 GRU 层，$\mathbf h_l$ 为其隐状态。

GRU 从不同点击子序列提取的隐信息中可能包含更高层次的转化兴趣。用户历史中的一次转化可能影响下一次转化之前的点击子序列，不同转化前的这些子序列因而存在较强关联。为提取点击历史中不同潜在转化商品之间的全局兴趣，我们在 GRU 隐层之上使用自注意力 [Bahdanau et al., 2014]。自注意力通过让同一序列内部的元素互相匹配来改进表示，能够刻画序列中相距较远的元素间的关系。计算内部相似度之前，先通过不同的全连接层，将各历史商品的隐状态 $\mathbf h_l$ 变换为查询、键和值向量。

$$
\mathbf h_k^l=\mathcal F_k(\mathbf h_l),\qquad k\in\{Q,K,P\}.
\tag{4}
$$

以 $\mathbf h_*=(\mathbf h_*^1,\ldots,\mathbf h_*^L)$ 表示按顺序堆叠而成的矩阵。计算自相似矩阵并求得自注意力隐状态。

$$
\mathbf h_S=\operatorname{softmax}\big(\mathbf h_Q\mathbf h_K^\mathsf T\big)\mathbf h_P.
\tag{5}
$$

随后在自注意力层之上加入针对候选商品的注意力机制（原文称 inner-attention），提取加权后的历史行为与候选商品之间的关联。候选商品隐状态 $\mathbf h_c$ 与每个历史商品的加权隐状态 $\mathbf h_S^l$ 之间的相似度得分为

$$
s_I^l=\mathbf v^\mathsf T\tanh(W_c\mathbf h_c+W_S^l\mathbf h_S^l),\qquad l\in\{1,\ldots,L\}.
\tag{6}
$$

其中 $W_c\in\mathbb R^{s\times(k+n)}$、$W_S^l\in\mathbb R^{s\times(k+n)}$、$\mathbf v\in\mathbb R^s$ 是计算所需参数。将相似度归一化，用得到的权重汇总历史隐状态。

$$
\boldsymbol\alpha=\operatorname{softmax}(\mathbf s_I),\qquad
\mathbf u_a=\sum_{l=1}^L\alpha_l\mathbf h_S^l .
\tag{7}
$$

其中 $\boldsymbol\alpha=(\alpha_1,\ldots,\alpha_L)$，各 $\alpha_l$ 为归一化后的注意力权重。

为加强用户行为与候选商品的信息融合，我们拼接候选商品隐嵌入、注意力得到的历史表示，以及通过逐元素乘法和减法得到的增强匹配表示，再接一个全连接层。

$$
\mathbf h_a=\mathcal F\big(\operatorname{concat}(\mathbf h_c,\mathbf u_a,
\mathbf h_c\odot\mathbf u_a,\mathbf h_c-\mathbf u_a)\big).
\tag{8}
$$

由最后一层隐表示 $\mathbf h_a$ 得到商品的最终转化概率。

$$
\Pr(C=1\mid X_i,H_i)=\sigma(\mathbf h_a).
\tag{9}
$$

训练时，转化模型的参数与下节的延迟模型一起训练。训练完成后，在测试或线上任务中，仅用式（9）作为转化率预测器。

### 3.2 延迟模型

延迟模型利用额外的点击后商品信息来校准 CVR 预测。点击后商品是指用户点击当前候选商品之后又点击的商品。把含这些额外信息的数据集记为 $\mathcal D=\{(X_i,H_i,y_i,d_i,e_i,\mathcal S_{e_i})\}$。$\mathcal S_{e_i}=\{S_l\}_{l=1}^{e_i}$ 表示已过时段 $[0,e_i]$ 内点击的商品集合，其中 $S_l$ 包含第 $l$ 天点击的商品。用 $S_E$ 表示与特征 $\mathcal S_{e_i}$ 对应的随机变量。接下来先介绍加入点击后信息的生存分析框架，再说明如何从 $\mathcal S_{e_i}$ 提取重要信息。

#### 生存分析

生存分析 [Miller Jr, 2011] 通常用于分析事件发生前持续的时间，尤其适用于确切事件时间尚不可见的删失数据。例如，治疗研究中的患者可能中途退出。当前尚未观测到的转化也可以当作删失观测处理。这里用生存分析描述商品转化的延迟分布。

设生存时间 $T$ 为非负随机变量，其概率密度函数为 $f(t)$，描述事件发生时间的密度。生存时间的分布函数为 $F(t)=\int_0^t f(x)\,dx$，生存函数为 $S(t)=1-F(t)=\Pr(T>t)$。风险率 $h(t)=f(t)/S(t)$ 表示已持续到 $t$ 时的瞬时事件发生率。三者满足

$$
S(t)=\exp\left(-\int_0^t h(x)\,dx\right).
\tag{10}
$$

在本文模型中，将生存分析转为以天为单位的离散转化延迟分析。风险函数描述给定截至 $d_i$ 尚未转化、随后在该时点转化的风险。将延迟 $D$ 的风险函数记为 $h(D\mid X,H,S_E)$，为简洁省略了隐含条件 $C=1$。已有方法通常不使用观测时长内新增的点击，即假定 $h(D\mid X,H,S_E)=h(D\mid X,H)$。当风险率在 $[0,e_i]$ 内保持不变时，生存函数可简化为

$$
S(d_i\mid X_i,H_i,\mathcal S_{e_i})=
\exp\big(-h(d_i\mid X_i,H_i)d_i\big).
\tag{11}
$$

作者指出，在这种常数风险率设定下，延迟模型只能刻画转化密度随时间降低的场景。为此，我们用点击后商品推断风险率 $h(D\mid X_i,H_i,\mathcal S_{e_i})$，再按式（10）计算生存函数。

$$
S(d_i\mid X_i,H_i,\mathcal S_{e_i})
=\exp\left(-\sum_{d=1}^{d_i}h(d\mid X_i,H_i,\mathcal S_{e_i})\right).
\tag{12}
$$

若 $d_i>e_i$，就无法取得 $[e_i,d_i]$ 中的点击后商品。此时对任意 $d\in\{e_i,\ldots,d_i\}$，设 $h(d\mid X_i,H_i,\mathcal S_{e_i})=h(e_i\mid X_i,H_i,\mathcal S_{e_i})$。若 $d_i=0$，设 $S(d_i\mid X_i,H_i,\mathcal S_{e_i})=1$。

得到生存函数后，可用下式计算时点 $d_i$ 的转化延迟概率。

$$
\Pr(d_i\mid X_i,H_i,\mathcal S_{e_i})
=S(d_i\mid X_i,H_i,\mathcal S_{e_i})\,
 h(d_i\mid X_i,H_i,\mathcal S_{e_i}).
\tag{13}
$$

根据式（12）和式（13），估计 $d_i$ 处的延迟概率，需要利用点击前特征 $(X_i,H_i)$ 和点击后数据 $\mathcal S_{e_i}$，推断各天 $d\in\{0,\ldots,e_i\}$ 的风险率 $h(D=d\mid X_i,H_i,\mathcal S_{e_i})$。下面介绍推断方法。

> **译注**　原文式（12）在求和项里仍写 $d_i$，这里按上下文用求和索引 $d$ 表示逐日风险率。式（13）沿用连续时间中密度为 $S(t)h(t)$ 的关系。若实现时需要每个日区间的精确概率质量，应明确把模型输出当作风险率还是条件日转化概率，两种定义的离散计算见详解。

#### 点击后校准

在延迟模型中，我们加入点击后信息以学习动态风险函数。将点击至转化之间的点击后信息组织为两级用户行为序列，并使用两层 GRU 提取特征。第一层根据各天所点击的商品提取固定大小的隐向量，例如对于第 $l$ 天（$l\in\{0,\ldots,e_i\}$），从 $S_l$ 中的商品生成一个表示。第二层处理第一层得到的逐日表示序列。最多考虑 $N$ 个日时间段，其中 $N=\max_i e_i$。

把所有点击放进同一个序列的单层模型难以区分各天的行为。两级模型可以区分不同天的转化兴趣，也能更好地在较长的点击序列中捕捉长期兴趣。两层均采用式（3）的 GRU 结构。

将第 $l$ 天第 $j$ 个点击商品的特征记作 $(\mathbf s_j^l,\mathbf o_j^l)$。与前面的操作类似，拼接商品嵌入和类别独热向量的投影，得到 $\mathbf x_j^l=\operatorname{concat}(\mathbf s_j^l,W_o\mathbf o_j^l)$。第一层特征提取如下。

$$
\mathbf h_1^l(j)=\mathcal G\big(\mathbf x_j^l,\mathbf h_1^l(j-1)\big),
\qquad j\in\{1,\ldots,L\}.
\tag{14}
$$

取最后一个隐状态作为第 $l$ 天的表示，记为 $\mathbf h_1^l$。在此基础上，使用第二层 GRU 进一步提取跨天的点击后信息。

$$
\mathbf h_2(l)=\mathcal G\big(\mathbf h_1^l,\mathbf h_2(l-1)\big),
\qquad l\in\{1,\ldots,e_i\}.
\tag{15}
$$

如果某一天没有点击商品，就为该天分配零向量。记 $\mathbf h_p(e)=\mathbf h_2(e)$，表示截至日时间段 $e\in\{0,\ldots,e_i\}$ 的点击后隐表示。将其与候选商品嵌入 $\mathbf h_c$、从点击历史提取的隐表示 $\mathbf h_e$ 拼接，再用全连接层得到最终嵌入。

$$
\mathbf h_g(e)=\mathcal F\big(\operatorname{concat}(\mathbf h_c,\mathbf h_e,\mathbf h_p(e))\big),
\qquad e\in\{0,\ldots,e_i\}.
\tag{16}
$$

由此得到风险率。

$$
h(D=e\mid X_i,H_i,\mathcal S_{e_i})=\sigma(\mathbf h_g(e)),
\qquad e\in\{0,\ldots,e_i\}.
\tag{17}
$$

### 3.3 学习算法

由于存在时间延迟，变量 $Y$ 不能直接作为最终转化标签。我们使用期望最大化（EM）算法处理隐变量 $C$。EM 常用于求解依赖不可观测变量的概率模型的最大似然参数。本文做法是在 E 步用当前概率模型计算 $C$ 的期望，再在 M 步将这个期望当作新的标签进行训练。

#### E 步计算

把尚未看到转化的样本记为 $I_0=\{i:y_i=0\}$，已经看到转化的样本记为 $I_1=\{i:y_i=1\}$，记第 $i$ 条样本的期望值为 $w_i$。对于任意 $i\in I_1$，由已观测到转化，直接有 $C=1$，所以

$$
w_i=1,\qquad i\in I_1.
\tag{18}
$$

对于任意 $i\in I_0$，当前看不到转化，但以后可能看到。给定 $(X_i,H_i,\mathcal S_{e_i})$，可在 $Y=0$ 的条件下估计 $C$ 的期望。

$$
\begin{aligned}
w_i
&=\Pr(C=1\mid X_i,H_i,\mathcal S_{e_i},Y=0)\\
&=\frac{\Pr(C=1\mid X_i,H_i,\mathcal S_{e_i})\,
\Pr(Y=0\mid X_i,H_i,\mathcal S_{e_i},C=1)}
{\Pr(Y=0\mid X_i,H_i,\mathcal S_{e_i})}\\
&=\frac{\sigma(\mathbf h_a)
\exp\big(-\sum_{d=1}^{d_i}\sigma(\mathbf h_g(d))\big)}
{1-\sigma(\mathbf h_a)+\sigma(\mathbf h_a)
\exp\big(-\sum_{d=1}^{d_i}\sigma(\mathbf h_g(d))\big)},\qquad i\in I_0.
\end{aligned}
\tag{19}
$$

> **译注**　式（19）最后一行照录原文中的 $d_i$。对于 $Y=0$，实际转化日未观测到，已经知道的是截至观测时点 $e_i$ 尚无转化。计算该后验时应使用 $S(e_i\mid X_i,H_i,\mathcal S_{e_i})$，即求和到 $e_i$。式（22）及式（23）关于删失样本的时间定义也采用 $e_i$。

#### M 步优化

在 M 步分别讨论 $I_1$ 与 $I_0$ 的对数似然。先分析已转化事件。对特征为 $(X_i,H_i,\mathcal S_{e_i})$ 的样本 $i\in I_1$，有

$$
\begin{aligned}
\Pr(Y=1,d_i\mid X_i,H_i,\mathcal S_{e_i})
&=\Pr(C=1,d_i\mid X_i,H_i,\mathcal S_{e_i})\\
&=\Pr(C=1\mid X_i,H_i,\mathcal S_{e_i})
  \Pr(d_i\mid X_i,H_i,\mathcal S_{e_i},C=1)\\
&=\Pr(C=1\mid X_i,H_i)
  \Pr(d_i\mid X_i,H_i,\mathcal S_{e_i},C=1)\\
&=\sigma(\mathbf h_a)\sigma(\mathbf h_g(e_i))
   \exp\left(-\sum_{d=1}^{d_i}\sigma(\mathbf h_g(d))\right).
\end{aligned}
\tag{20}
$$

原文将第三个等号归因于式（1）的假设，最后一个等号利用了式（9）的转化概率和式（13）的延迟概率。对所有 $i\in I_1$，由于 $w_i=1$，可得到其对数似然。

$$
\mathcal L_1=\sum_{i\in I_1}\left[
\log\sigma(\mathbf h_a)+\log\sigma(\mathbf h_g(e_i))-
\sum_{d=1}^{e_i}\sigma(\mathbf h_g(d))\right].
\tag{21}
$$

对 $i\in I_0$，无法确定点击最终是否会转化，因此分 $C=1$ 和 $C=0$ 两种情况。类似式（20），可以求得 $\Pr(Y=0,C=1\mid X_i,H_i,\mathcal S_{e_i})$ 和 $\Pr(Y=0,C=0\mid X_i,H_i,\mathcal S_{e_i})$。代入 E 步得到的期望值 $w_i$，则 $I_0$ 的期望对数似然为

$$
\begin{aligned}
\mathcal L_0=\sum_{i\in I_0}\Big[&
 w_i\log \Pr(Y=0,C=1\mid X_i,H_i,\mathcal S_{e_i})\\
 &+\widetilde w_i\log\Pr(Y=0,C=0\mid X_i,H_i,\mathcal S_{e_i})\Big]\\
=\sum_{i\in I_0}\Big[&
 w_i\Big(\log\sigma(\mathbf h_a)-\sum_{d=1}^{e_i}\sigma(\mathbf h_g(d))\Big)
 +\widetilde w_i\log\big(1-\sigma(\mathbf h_a)\big)\Big].
\end{aligned}
\tag{22}
$$

其中 $\widetilde w_i=1-w_i$。最后将 $\mathcal L_0$ 与 $\mathcal L_1$ 相加并化简，可将总目标表示为

$$
\begin{aligned}
\mathcal L(\Theta;\mathcal D)
=&\sum_i\left[w_i\log\sigma(\mathbf h_a)+
\widetilde w_i\log\big(1-\sigma(\mathbf h_a)\big)\right]\\
&+\sum_i\left[y_i\log\sigma(\mathbf h_g(e_i))-
w_i\sum_{d=1}^{t_i}\sigma(\mathbf h_g(d))\right].
\end{aligned}
\tag{23}
$$

若 $y_i=0$，则 $t_i=e_i$，否则 $t_i=d_i$。作者将式（23）分为两部分，一部分仅包括转化模型参数 $\Theta_c$，另一部分仅包括延迟模型参数 $\Theta_t$，可以分别更新两部分参数的梯度。

> **译注**　式（20）、式（21）与式（23）中已发生转化样本的 $d_i$、$e_i$ 索引有出入，以上保留原式。若 $e_i$ 是抽取数据的时点而且晚于真实事件日 $d_i$，式（13）对应的事件风险与累计风险都应取到 $d_i$。式（22）与式（23）的首个 $\log$ 项在原文漏写 $\sigma$，这里按式（9）和式（20）补齐。

**复杂度分析。** GRU 层的复杂度为 $O((n+k)^2L)$，自注意力为 $O((n+k)sL^2)$，针对候选商品的注意力为 $O((n+k)sL)$，两层 GRU 为 $O((n+k)^2LN)$。原文将总体复杂度写为

$$
O\big((n+k)L\big(sL+(n+k)N^2\big)(|I_0|+|I_1|)\big),
$$

其中 $n,k,L,s$ 为前述结构中的常量，$N$ 是最大的点击后日时间段数。

## 4 实验

### 4.1 实验设置

**数据集。** 我们在京东广告平台的三个数据集上评估模型，汇总见表 1。前两个数据集来自微信的两个不同广告位（WP1、WP2）。第三个数据集来自京东中间页（JD-MP）。训练集均为 2018 年 9 月 4 日至 9 月 10 日共一周的数据，测试集为 2018 年 9 月 12 日的一天数据。我们还使用 2018 年 9 月 4 日至 9 月 10 日在京东 App 上发生的点击后数据。[京东广告平台](https://jzt.jd.com/gw/adsource.htm)

**表 1.** 数据结构汇总。

| 数据集 | 训练商品数 | 训练类别数 | 训练样本数 | 测试样本数 |
| --- | ---: | ---: | ---: | ---: |
| WP1 | 69,000 | 3,894 | 247,627 | 33,703 |
| WP2 | 26,467 | 3,691 | 73,952 | 11,202 |
| JD-MP | 110,445 | 3,999 | 415,270 | 68,415 |

**基线。** 为验证两阶段深度学习框架 TS-DL 的有效性，我们选择下列基线。为公平比较，基线使用 TS-DL 第一阶段生成的商品嵌入，移除该嵌入的消融版本除外。

- **DFM [Chapelle, 2014]**。展示广告延迟反馈领域的经典方法，假设转化延迟服从指数分布。
- **DIN [Zhou et al., 2018]**。用注意力提取用户长期兴趣，最初用于 CTR 预测。
- **Wide&Deep [Karatzoglou et al., 2016]**。原文将其描述为应用深度学习模型进行 YouTube 推荐的经典工作。
- **GRU+Att**。使用 GRU 对用户行为序列建模，用注意力模块从历史行为提取用户兴趣。
- **TS-DL/X**。通过移除 TS-DL 的某个组件得到的一系列基线。$X\in\{I,S,D\}$ 分别表示移除第一阶段的图像嵌入、自注意力和延迟模型。

**参数设置。** Telepath [Wang et al., 2017] 生成的稠密商品嵌入维度为 $n=50$，稀疏类别独热向量被压缩成 $k=8$ 维稠密向量。候选商品、历史点击商品和点击后商品各用自己的变换矩阵，维度设置相同。在用户点击历史中只考虑最近的 $L=10$ 条点击。每个模型最多训练 30 个轮次，选择 AUC 最高的轮次。训练批大小为 1,024。无特别说明时，学习率取 0.0001。TS-DL 和所有基线使用 TensorFlow [Abadi et al., 2016] 实现，并用 Adam 优化损失函数。

### 4.2 整体表现比较

本节将所提 TS-DL 与各基线比较。我们使用 AUC 衡量根据预测 CVR 对商品排序的质量 [Fawcett, 2005]，AUC 越高，排序表现越好。此外，以 DIN 为参照，采用 RelaImpr [Yan et al., 2014] 衡量相对 AUC 提升。

**表 2.** 真实数据集上的整体比较。RelaImpr 以 DIN 为基准。

| 模型 | WP1 AUC | WP1 RelaImpr | WP2 AUC | WP2 RelaImpr | JD-MP AUC | JD-MP RelaImpr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DFM | 0.6560 | −21.45% | 0.5795 | −22.14% | 0.6181 | −19.71% |
| DIN | 0.6986 | 0.00% | 0.6021 | 0.00% | 0.6471 | 0.00% |
| Wide&Deep | 0.6573 | −20.80% | 0.6020 | −0.10% | 0.5621 | −57.78% |
| GRU+Att | 0.6975 | −0.55% | 0.6205 | 18.02% | 0.6210 | −17.74% |
| TS-DL/I | 0.6618 | −18.53% | 0.5979 | −4.11% | 0.6287 | −12.51% |
| TS-DL/D | 0.7058 | 3.63% | 0.6284 | 25.76% | 0.6325 | −9.93% |
| TS-DL/S | 0.7060 | 3.73% | 0.6395 | 36.63% | 0.6567 | 6.53% |
| TS-DL | **0.7090** | **5.24%** | **0.6478** | **44.76%** | **0.6589** | **8.02%** |

表 2 给出三组数据上的比较。首先，TS-DL 在所有数据集上的 AUC 均优于所比对的已有方法。相比 DIN，TS-DL 在 JD-MP 数据上得到 8.02% 的相对 AUC 提升，在两个微信广告位分别为 5.24% 和 44.76%。其次，消融实验也验证了各组件的作用。例如，延迟模块对 CVR 预测很重要。相对于完整 TS-DL，移除延迟模块的 TS-DL/D 在三个广告位上的 RelaImpr 分别下降 1.61、19.00 和 17.95 个百分点。

> **译注**　根据表 2 复算，RelaImpr 使用的是 $\big(\mathrm{AUC}_{\mathrm{model}}-\mathrm{AUC}_{\mathrm{DIN}}\big)/\big(\mathrm{AUC}_{\mathrm{DIN}}-0.5\big)$。移除延迟模块的数字对应两列 RelaImpr 的差值，以百分点表达。

### 4.3 转化率的深入分析

本节试图回答两个问题。第一，模型能否准确校准 CVR 预测？第二，模型能否正确区分正负样本？

第一个问题用相对 CVR（rCVR）衡量，定义为给定样本的平均预测 CVR 与测试集真实平均 CVR 的比值。这个比值越接近 1，表现越好。第二个问题用正负分离度衡量，定义为正样本的 rCVR 与负样本的 rCVR 之差，记作 $\Delta\mathrm{rCVR}$。该值越大，代表模型越能区分正负样本。

**表 3.** 转化率的详细比较。

| 模型 | WP1 ΔrCVR | WP1 rCVR | WP2 ΔrCVR | WP2 rCVR | JD-MP ΔrCVR | JD-MP rCVR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DFM | 0.1317 | 0.7242 | 0.1321 | 0.8420 | 0.1150 | 0.8032 |
| DIN | 0.1391 | 0.6606 | 0.1335 | 0.7883 | 0.1091 | 0.5951 |
| Wide&Deep | 0.1048 | 0.6223 | 0.0861 | 0.6890 | 0.0269 | 0.5441 |
| GRU+Att | 0.1480 | 0.6546 | 0.1408 | 0.7856 | 0.0802 | 0.6084 |
| TS-DL/I | 0.0960 | **0.7974** | 0.1483 | 1.0461 | 0.1053 | 0.8511 |
| TS-DL/D | 0.1539 | 0.6556 | 0.1591 | 0.7813 | 0.0827 | 0.6070 |
| TS-DL/S | 0.2011 | 0.7751 | 0.2516 | 1.0275 | 0.1673 | **1.0275** |
| TS-DL | **0.2303** | 0.7945 | **0.3275** | **1.0035** | **0.2526** | 0.9459 |

根据表 3，TS-DL 在正负样本的分离能力上表现最好。例如，在多数数据集上，TS-DL 的正负分离度约为 DFM 的两倍。总体来看，多数模型的 rCVR 低于 1，平均 CVR 被低估。加入延迟模块的模型（例如 DFM 与 TS-DL）可以改善平均 CVR 的校准。作者据此认为，整体上 TS-DL 在平均 CVR 预测方面表现最好。

> **译注**　原文正文写的是所有 rCVR 都小于 1、完整 TS-DL 在所有数据集的平均 CVR 都最准确。表 3 有若干 rCVR 大于 1。按原文标准比较与 1 的距离，WP1 上 TS-DL/I 的 0.7974 比 TS-DL 的 0.7945 更近，JD-MP 上 TS-DL/S 的 1.0275 比 TS-DL 的 0.9459 更近。表内数值及粗体按原文保留。

### 4.4 延迟分析

本节评估 TS-DL 在三个数据集上的转化延迟预测表现，并与包含延迟模型的 DFM 和 TS-DL/S 比较。图 2 给出训练集和测试集的延迟分布。整体上，转化数随延迟增加而下降。

![三个广告位在测试集和训练集的逐日转化延迟分布，横轴为点击后天数](An%20Attention-based%20Model%20for%20Conversion%20Rate%20Prediction%20with%20Delayed%20Feedback%20via%20Post-Click%20Calibration_files/figure-2.png)

**图 2.** 转化时间延迟分布。左图为测试集，右图为训练集。横轴为天数，纵轴为各延迟日的转化占比。

用 Jensen–Shannon 散度 [Lin and Wong, 1990] 衡量模型预测的延迟分布与实际延迟分布之间的差异。该指标常用来量化两个概率分布的相似性，数值越小，两者越相似。表 4 报告测试和训练数据上的结果，TS-DL 在两类数据上的 Jensen–Shannon 散度均最小。相较 DFM，TS-DL 在 JD-MP 测试集与训练集上的散度分别降低约 23.9% 和 29.8%。

**表 4.** 转化延迟分布的 Jensen–Shannon 散度，单元格按「测试集／训练集」排列。

| 数据集 | DFM | TS-DL/S | TS-DL |
| --- | --- | --- | --- |
| WP1 | 0.1125 / 0.1071 | 0.1114 / 0.1033 | **0.1112 / 0.1028** |
| WP2 | 0.0632 / 0.0906 | 0.0620 / 0.0835 | **0.0619 / 0.0833** |
| JD-MP | 0.1614 / 0.1267 | 0.1231 / 0.0908 | **0.1229 / 0.0889** |

## 5 结论

本文提出两阶段深度学习框架来解决 CVR 预测问题。具体来说，我们从曝光和点击信息中提取预训练嵌入，以辅助转化模型。为解决时间延迟问题，我们采用生存分析，将点击后信息用于估计转化延迟。真实电商数据上的广泛实验验证了模型的表现。未来将探索价格和品牌等元数据的作用。

## 参考文献

[Abadi et al., 2016] Martín Abadi, Paul Barham, Jianmin Chen, Zhifeng Chen, Andy Davis, Jeffrey Dean, Matthieu Devin, Sanjay Ghemawat, Geoffrey Irving, Michael Isard, Manjunath Kudlur, Josh Levenberg, Rajat Monga, Sherry Moore, Derek Gordon Murray, Benoit Steiner, Paul A. Tucker, Vijay Vasudevan, Pete Warden, Martin Wicke, Yuan Yu, and Xiaoqiang Zheng. Tensorflow: A system for large-scale machine learning. In OSDI, pages 265–283. USENIX Association, 2016.

[Bahdanau et al., 2014] Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. Neural machine translation by jointly learning to align and translate. Computer Science, 2014.

[Chapelle, 2014] Olivier Chapelle. Modeling delayed feedback in display advertising. In KDD, pages 1097–1105, 2014.

[Cho et al., 2014] Kyunghyun Cho, Bart Van Merrienboer, Caglar Gulcehre, Dzmitry Bahdanau, Fethi Bougares, Holger Schwenk, and Yoshua Bengio. Learning phrase representations using rnn encoder-decoder for statistical machine translation. Computer Science, 2014.

[Fawcett, 2005] Tom Fawcett. An introduction to roc analysis. Pattern Recognition Letters, 27(8):861–874, 2005.

[Ji et al., 2017] Wendi Ji, Xiaoling Wang, and Feida Zhu. Time-aware conversion prediction. Frontiers Comput. Sci., 11(4):702–716, 2017.

[Karatzoglou et al., 2016] Alexandros Karatzoglou, Balázs Hidasi, Domonkos Tikk, Oren Sar Shalom, Haggai Roitman, Bracha Shapira, and Lior Rokach, editors. RecSys. ACM, 2016.

[Lee et al., 2012] Kuang-chih Lee, Burkay Orten, Ali Dasdan, and Wentong Li. Estimating conversion rate in display advertising from past erformance data. In KDD, pages 768–776, 2012.

[Lin and Wong, 1990] J Lin and SKM Wong. A new directed divergence measure and its characterization. International Journal Of General System, 17(1):73–81, 1990.

[Lu et al., 2017] Quan Lu, Shengjun Pan, Liang Wang, Junwei Pan, Fengdan Wan, and Hongxia Yang. A practical framework of conversion rate prediction for online display advertising. In ADKDD, pages 9:1–9:9, 2017.

[Miller Jr, 2011] Rupert G Miller Jr. Survival analysis, volume 66. John Wiley & Sons, 2011.

[Rosales et al., 2012] Rómer Rosales, Haibin Cheng, and Eren Manavoglu. Post-click conversion modeling and analysis for non-guaranteed delivery display advertising. In WSDM, pages 293–302. ACM, 2012.

[Safari et al., 2017] Abdollah Safari, Mac Kay Altman, and Thomas M. Loughin. Display advertising: Estimating conversion probability efficiently. 2017.

[Wang et al., 2017] Y. Wang, J. Xu, A. Wu, M. Li, Y. He, J. Hu, and W. P. Yan. Telepath: Understanding users from a human vision perspective in large-scale recommender systems. 2017.

[Xiao et al., 2018] Ma Xiao, Liqin Zhao, Huang Guan, Wang Zhi, Zelin Hu, Xiaoqiang Zhu, and Kun Gai. Entire space multi-task model: An effective approach for estimating post-click conversion rate. 2018.

[Yan et al., 2014] Ling Yan, Wu-Jun Li, Gui-Rong Xue, and Dingyi Han. Coupled group lasso for web-scale CTR prediction in display advertising. In Proceedings of the 31th International Conference on Machine Learning, ICML 2014, Beijing, China, 21-26 June 2014, pages 802–810, 2014.

[Yang et al., 2016] Hongxia Yang, Quan Lu, Angus Xianen Qiu, and Chun Han. Large scale CVR prediction through dynamic transfer learning of global and local features. In Proceedings of the 5th International Workshop on Big Data, Streams and Heterogeneous Source Mining: Algorithms, Systems, Programming Models and Applications, BigMine 2016, pages 103–119, 2016.

[Yoshikawa and Imai, 2018] Yuya Yoshikawa and Yusaku Imai. A nonparametric delayed feedback model for conversion rate prediction. Proc of Jsai, 2018, 2018.

[Zhou et al., 2018] Guorui Zhou, Xiaoqiang Zhu, Chengru Song, Ying Fan, Han Zhu, Xiao Ma, Yanghui Yan, Junqi Jin, Han Li, and Kun Gai. Deep interest network for click-through rate prediction. In KDD, pages 1059–1068, 2018.
