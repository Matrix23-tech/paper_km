# 用于转化率预测的非参数延迟反馈模型

*A Nonparametric Delayed Feedback Model for Conversion Rate Prediction*

**Yuya Yoshikawa**（千叶工业大学 STAIR Lab）、**Yusaku Imai**（CyberAgent, Inc.）

<yoshikawa@stair.center> · <y24twentyfour@gmail.com>

[原文 arXiv:1802.00255v1](https://arxiv.org/abs/1802.00255v1)（2018 年 2 月 1 日）

## 摘要

在展示广告中，预测转化率（CVR）有助于衡量广告对用户的影响并了解用户的兴趣。例如，我们想预测用户点击商品广告后购买该商品（即发生转化）的比例。广告点击与转化之间通常存在时间间隔，这就是延迟反馈。因此，观察期结束后才转化的样本可能会被当作负样本。以往有方法假设转化延迟服从指数分布，以解决这个问题。实际中，延迟并不一定服从指数分布，适合描述延迟的分布取决于数据。

本文提出用于 CVR 预测的非参数延迟反馈模型。该模型无须预先假设延迟服从指数分布、威布尔分布等参数分布，而是根据广告内容和用户特征对延迟分布建模，因而能够表达多种形状。合成数据实验显示，即便真实延迟分布十分复杂，所提模型也能捕捉其形状。真实数据实验显示，在转化率预测方面，该模型优于假设延迟服从指数分布的既有方法。

## 1 引言

在展示广告中，预测转化率（CVR）有助于衡量广告对用户的影响并了解用户的兴趣。例如，CVR 可以衡量用户点击商品广告后购买该商品的比例。因此，CVR 预测模型已得到了多年的研究 [Lee et al., 2012; Rosales et al., 2012; Ji et al., 2017]。

![图 1 转化日志数据库示例](A%20Nonparametric%20Delayed%20Feedback%20Model%20for%20Conversion%20Rate%20Prediction_files/figure-1.png)

**图 1.** 转化日志数据库示例。每行对应一条样本，包含点击时间、转化时间、广告特征和用户特征。若样本尚未转化，其转化时间记为“未观测”（unobserved）。

转化日志存储在图 1 所示的数据库中。点击广告和发生转化之间通常有一段时间，即延迟反馈。因此，到观察期结束仍未转化的样本，其转化时间在数据库中记为“未观测”。转化延迟可达数小时至数天，这类样本在数据库中的占比相对较高 [Chappelle et al., 2014]。

使用逻辑回归或支持向量机训练转化模型时，一种直接的做法是把这类样本视为负样本。然而，如果其中一些样本最终会转化，模型就会使用标签错误的样本学习，导致 CVR 预测效果较差。因此，实际建立 CVR 预测模型时需要考虑延迟反馈。

为解决这个问题，Chapelle 提出了考虑延迟反馈的 CVR 预测模型 [Chapelle, 2014]，其中假设转化延迟服从指数分布。不过，如该文图 5 所示，实际延迟分布往往不服从指数分布，可能具有周期性，并且会随样本变化。因此，更理想的做法是让分布形状随样本而变，无须预设为指数分布或威布尔分布。

本文提出一种用于 CVR 预测的**非参数延迟反馈模型**（NoDeF），无须假设延迟服从特定的参数分布。NoDeF 部分借鉴了核密度估计（KDE）的思想。具体来说，模型在时间轴上布置一组伪点，计算转化时刻与各伪点之间的核函数值，通过加权求和来刻画延迟分布，权重由数据学习得到。与 [Chapelle, 2014] 一样，NoDeF 假设每个样本都有一个隐变量，用来表示它最终是否会转化。估计参数时，模型用 EM 算法 [Dempster et al., 1977] 推断隐变量并学习 CVR 预测模型。NoDeF 是一个通用框架，既可用于展示广告的 CVR 预测，也适用于其他存在延迟反馈的场景。

我们通过合成数据和真实数据实验验证模型的效果。在合成数据上，NoDeF 能从数据中估计转化延迟分布的形状。在真实数据上，我们将 NoDeF 对测试样本的 CVR 预测表现与既有方法进行了比较。

## 2 相关工作

如第 1 节所述，NoDeF 扩展了 [Chapelle, 2014] 提出的延迟反馈模型。该模型假设延迟服从指数分布，其参数取决于输入样本。[Ji et al., 2017] 随后提出用威布尔混合分布建模，[Safari et al., 2017] 则为采用威布尔分布的延迟反馈模型提出了一种高效的求解方法。据我们所知，本文首次在 CVR 预测模型中以非参数方式表示延迟反馈的分布。

NoDeF 受到 [Du et al., 2012] 的启发，该工作用非参数分布表示社交网络中信息扩散的时间延迟。由于本文处理的是 CVR 预测，两项工作的数学建模有本质区别。此外，我们扩展了延迟分布的表达方式，以便为未见过的样本预测延迟分布。

展示广告近年来的另一项研究是多触点归因。它考虑到用户可能接触同一商品在多个渠道上的广告，例如展示广告、社交广告及付费搜索广告。已有模型尝试在考虑点击到转化的时间延迟时准确度量每个渠道的广告效果 [Zhang et al., 2015; Ji et al., 2016; Ji and Wang, 2017]，其中的延迟同样服从指数或威布尔分布。因此，NoDeF 的思路也有望用于多触点归因建模。

## 3 预备知识：生存分析

本节简要介绍解释 NoDeF 所需的生存分析理论。

生存分析最早用于研究一个或多个事件发生以前经历的时间，例如生物死亡或机械系统失效 [Kleinbaum and Klein, 2012]。近年来，它也被用于数据挖掘领域，例如社交网络中的用户观点形成 [Yu et al., 2017] 和信息传播现象 [Rodriguez et al., 2013]。

设随机变量 $T>0$ 表示事件发生的时间。记 $f(t)$ 为 $T$ 的概率密度，$F(t)=\int_0^t f(x)\,dx$ 为累积分布函数。到时刻 $t$ 为止事件尚未发生的概率由生存函数 $s(t)=1-F(t)$ 给出。在事件到时刻 $t$ 尚未发生的条件下，它在该时刻发生的瞬时速率由风险函数 $h(t)$ 给出。三者的关系为

$$
h(t)=\frac{f(t)}{s(t)}.
\tag{1}
$$

也可以用风险函数 $h(t)$ 推出生存函数 $s(t)$。

$$
s(t)=\exp\left(-\int_0^t h(x)\,dx\right).
\tag{2}
$$

## 4 所提模型

本节给出 NoDeF 的数学形式，并介绍基于 EM 算法的学习方法。

设我们观测到 $n$ 个四元组 $\mathcal D=\{(\mathbf x_i,y_i,d_i,e_i)\}_{i=1}^n$。其中，$\mathbf x_i\in\mathbb R^M$ 是第 $i$ 条样本的广告和用户特征向量，$M$ 为向量长度。$y_i\in\{0,1\}$ 表示是否已观测到样本转化。$d_i\in[0,\infty]$ 表示从点击到转化的延迟，若未观测到转化，则记 $d_i=\infty$。$e_i\in[0,\infty)$ 是自点击以来已经过的时间。表 1 汇总了 NoDeF 中使用的变量。

**表 1.** 符号说明。

| 符号 | 含义 |
| --- | --- |
| $\mathbf x_i\in\mathbb R^M$ | 第 $i$ 条样本的广告和用户特征向量，长度为 $M$。 |
| $y_i\in\{0,1\}$ | 观测标签，表示第 $i$ 条样本是否已转化。 |
| $d_i\in[0,\infty]$ | 第 $i$ 条样本从点击到转化的延迟。若未观测到转化，则记为 $\infty$。 |
| $e_i\in[0,\infty)$ | 第 $i$ 条样本自点击以来已经过的时间。 |
| $c_i\in\{0,1\}$ | 隐变量，表示第 $i$ 条样本最终是否会转化。 |
| $\mathbf V\in\mathbb R^{L\times M}$ | 延迟模型的参数矩阵。$L$ 为时间轴上的伪点数。 |
| $\mathbf w\in\mathbb R^M$ | 转化模型的参数向量。 |

### 4.1 模型

NoDeF 由两个概率模型组成。第一个是**延迟模型**，用来描述点击到转化之间的时间间隔。第二个是**转化模型**，用来预测新用户看到新展示的广告后是否会转化。NoDeF 将两者联合起来。

延迟模型采用第 3 节的生存分析框架。由于点击后的延迟分布取决于广告内容及广告受众的特征，NoDeF 并未假设延迟服从指数分布、威布尔分布等特定分布，而是让广告和用户特征决定分布的形状。

先定义 NoDeF 的风险函数。在时间轴上等距放置 $L\in\mathbb N_+$ 个伪点 $\{t_l\ge0\}_{l=1}^L$。风险函数描述第 $i$ 条样本到时刻 $d_i$ 尚未转化时，在该时刻发生转化的瞬时速率。

$$
h(d_i;\mathbf x_i,\mathbf V)=\sum_{l=1}^L\alpha_l(\mathbf x_i;\mathbf V)k(t_l,d_i).
\tag{3}
$$

其中，$k$ 是取正值的核函数。直观上，核函数值表示时间轴上两点的相似程度。可以选用使得 $k(t_l,\tau)$、$\int_0^a k(t_l,\tau)\,d\tau$ 和 $\int_a^\infty k(t_l,\tau)\,d\tau$ 都能解析计算的核函数，其中 $t_l,\tau,a\ge0$。例如，使用带宽参数为 $h>0$ 的高斯核时，这三项分别是

$$
k(t_l,\tau)=\exp\left(-\frac{(t_l-\tau)^2}{2h^2}\right).
\tag{4}
$$

$$
\int_0^a k(t_l,\tau)\,d\tau=-h\sqrt{\frac{\pi}{2}}\left[\operatorname{erf}\!\left(\frac{t_l-a}{\sqrt{2}h}\right)-\operatorname{erf}\!\left(\frac{t_l}{\sqrt{2}h}\right)\right].
\tag{5}
$$

$$
\int_a^\infty k(t_l,\tau)\,d\tau=h\sqrt{\frac{\pi}{2}}\left[1+\operatorname{erf}\!\left(\frac{t_l-a}{\sqrt{2}h}\right)\right].
\tag{6}
$$

强度函数 $\alpha_l$ 由参数 $\mathbf V\in\mathbb R^{L\times M}$ 决定，用于控制第 $l$ 个伪点 $t_l$ 对风险函数的贡献。

$$
\alpha_l(\mathbf x_i;\mathbf V)=\left(1+\exp(-\mathbf V_l^\top\mathbf x_i)\right)^{-1}.
\tag{7}
$$

![图 2 风险函数、强度函数与核函数的关系](A%20Nonparametric%20Delayed%20Feedback%20Model%20for%20Conversion%20Rate%20Prediction_files/figure-2.png)

**图 2.** NoDeF 中风险函数 $h$、强度函数 $\alpha_l$ 和核函数 $k$ 的关系。黄色虚线表示各个时刻 $t_l$ 对应的 $\alpha_l(\mathbf x;\mathbf V)$，浅蓝色曲线表示各个伪点的核函数 $k(t_l,d)$，深蓝色曲线是风险函数 $h(d;\mathbf x,\mathbf V)$。

风险函数（3）的形式借鉴了 KDE，但有两处区别。第一，风险函数用以特征向量 $\mathbf x_i$ 为输入的强度函数 $\alpha_l$ 来调节局部大小，KDE 则由数据点数量来反映密度大小。第二，计算风险函数只需计算输入时刻 $d_i$ 与 $L$ 个伪点 $\{t_l\}_{l=1}^L$ 之间的核值。KDE 则需使用输入时刻和所有观测时刻，后者数量通常大于 $L$。因此，新样本到来时，可以快速计算其风险函数。

根据式（2）和式（3），NoDeF 的生存函数为

$$
\begin{aligned}
s(d_i;\mathbf x_i,\mathbf V)
&=\exp\left(-\int_0^{d_i}h(\tau;\mathbf x_i,\mathbf V)\,d\tau\right)\\
&=\exp\left(-\sum_{l=1}^L\alpha_l(\mathbf x_i;\mathbf V)\int_0^{d_i}k(t_l,\tau)\,d\tau\right).
\end{aligned}
\tag{8}
$$

与 [Chapelle, 2014] 一样，我们为每条样本引入隐变量 $c_i\in\{0,1\}$，表示它最终会不会转化，无论转化需要等多久。若 $y_i=1$，即样本已转化，则 $c_i=1$。若 $y_i=0$，即到经过时间 $e_i$ 时还未观测到转化，则无法直接确定 $c_i$。因此，训练过程中需要推断这类样本的 $c_i$。

由风险函数（3）和生存函数（8），第 $i$ 条样本在时间 $d_i$ 转化的概率密度为

$$
p(d_i\mid\mathbf x_i,c_i=1)=s(d_i;\mathbf x_i,\mathbf V)h(d_i;\mathbf x_i,\mathbf V).
\tag{9}
$$

对 $c_i=0$ 的样本，式（9）不定义。

转化模型可以使用任何似然可微的二分类器，例如逻辑回归或神经网络分类器。本文使用逻辑回归。

$$
p(c_i=1\mid\mathbf x_i;\mathbf w)=\left(1+\exp(-\mathbf w^\top\mathbf x_i)\right)^{-1}.
\tag{10}
$$

$$
p(c_i=0\mid\mathbf x_i;\mathbf w)=1-p(c_i=1\mid\mathbf x_i).
\tag{11}
$$

其中 $\mathbf w\in\mathbb R^M$ 是转化分类器的权重向量。为定义 NoDeF 的似然，先定义两组样本索引。

$$
\mathcal I_1=\{i:y_i=1,\ i=1,2,\ldots,n\}.
\tag{12}
$$

$$
\mathcal I_0=\{i:y_i=0,\ i=1,2,\ldots,n\}.
\tag{13}
$$

下文分别称 $\mathcal I_1$ 和 $\mathcal I_0$ 为正样本集和负样本集。

参数为 $\Theta=\{\mathbf V,\mathbf w\}$ 时，观测集 $\mathcal D=\{(\mathbf x_i,y_i,d_i,e_i)\}_{i=1}^n$ 的似然可分解为

$$
p(\mathcal D;\Theta)=\prod_{i=1}^n\sum_{c_i\in\{0,1\}}
p(y_i\mid\mathbf x_i,c_i,e_i)p(c_i\mid\mathbf x_i)p(d_i\mid\mathbf x_i,c_i=1).
\tag{14}
$$

注意，如果 $c_i=0$，则必有 $y_i=0$。因此始终有

$$
p(y_i=0\mid\mathbf x_i,c_i=0,e_i)=1,
\tag{15}
$$

$$
p(y_i=1\mid\mathbf x_i,c_i=0,e_i)=0.
\tag{16}
$$

将式（15）和式（16）代入式（14），并把样本索引分为 $\mathcal I_1$ 和 $\mathcal I_0$，可得

$$
\begin{aligned}
p(\mathcal D;\Theta)
&=\prod_{i\in\mathcal I_1}p(c_i=1\mid\mathbf x_i)p(d_i\mid y_i=1,\mathbf x_i)\\
&\quad\times\prod_{i\in\mathcal I_0}\sum_{c_i\in\{0,1\}}p(y_i=0\mid\mathbf x_i,c_i,e_i)p(c_i\mid\mathbf x_i).
\end{aligned}
\tag{17}
$$

> **译注**　式（14）按原文转录。依照式（17）及下文 EM 推导，只有已观测到转化的样本才使用具体转化时间的密度项。对未观测到转化的样本，使用的是截至 $e_i$ 未转化的概率。

$p(y_i=0\mid\mathbf x_i,c_i=1,e_i)$ 表示第 $i$ 条样本最终会转化，但到 $e_i$ 为止尚未发生转化的条件概率。这个概率可以按以下各式求得。

$$
p(y_i=0\mid\mathbf x_i,c_i=1,e_i)
\tag{18}
$$

$$
{}=p(d_i>e_i\mid\mathbf x_i,c_i=1,e_i)
\tag{19}
$$

$$
{}=1-\int_0^{e_i}p(d_i=\tau\mid c_i=1,\mathbf x_i)\,d\tau
\tag{20}
$$

$$
{}=s(e_i;\mathbf x_i,\mathbf V).
\tag{21}
$$

式（20）到式（21）的转换使用了第 3 节中的关系 $s(t)=1-F(t)$。

### 4.2 学习算法

本节介绍基于 EM 的 NoDeF 学习算法。

先按 EM 算法的常规方法定义目标函数。根据 Jensen 不等式，可为式（14）的对数似然构造下界 $Q(\Theta;\bar\Theta)$。

$$
\begin{aligned}
\log p(\mathcal D;\Theta)&\ge Q(\Theta;\bar\Theta)\\
&=\sum_{i\in\mathcal I_1}\log\bigl[p(c_i=1\mid\mathbf x_i)p(d_i\mid\mathbf x_i,c_i=1)\bigr]\\
&\quad+\sum_{i\in\mathcal I_0}\sum_{c_i\in\{0,1\}}
\bar q_{ic_i}\log\bigl[p(y_i\mid\mathbf x_i,c_i,e_i)p(c_i\mid\mathbf x_i)\bigr].
\end{aligned}
\tag{22}
$$

其中，$\bar q_{ic_i}$ 是 $c_i$ 的后验概率。对任意 $c\in\{0,1\}$，有

$$
\begin{aligned}
\bar q_{ic}&=p(c_i=c\mid\mathbf x_i,y_i=0,e_i)\\
&\propto p(y_i=0\mid\mathbf x_i,c_i=c,e_i)p(c_i=c\mid\mathbf x_i).
\end{aligned}
\tag{23}
$$

若 $c=0$，则 $p(y_i=0\mid\mathbf x_i,c_i=c,e_i)=1$，因此

$$
\bar q_{i0}=p(c_i=0\mid\mathbf x_i,y_i=0,d_i,e_i)\propto p(c_i=0\mid\mathbf x_i).
\tag{24}
$$

右侧可用式（11）计算。若 $c=1$，后验概率为

$$
\begin{aligned}
\bar q_{i1}&=p(c_i=1\mid\mathbf x_i,y_i=0,d_i,e_i)\\
&\propto p(c_i=1\mid\mathbf x_i)p(y_i=0\mid\mathbf x_i,c_i=1,e_i).
\end{aligned}
\tag{25}
$$

其中 $p(c_i=1\mid\mathbf x_i)$ 和 $p(y_i=0\mid\mathbf x_i,c_i=1,e_i)$ 分别用式（10）和式（18）计算。需要将式（24）与式（25）得到的两项归一化，即令 $\bar q_{ic}\leftarrow\bar q_{ic}/(\bar q_{i0}+\bar q_{i1})$。E 步用参数 $\Theta$ 的当前估计值更新 $c_i$ 的后验概率。

M 步固定 $c_i$ 的后验概率，并用梯度下降、拟牛顿法等基于梯度的优化方法更新 $\Theta$。本文采用高效的拟牛顿法 L-BFGS [Liu and Nocedal, 1989]，需要计算目标函数（22）对 $\Theta$ 的一阶梯度。本文在式（22）中为 $\mathbf w$ 和 $\mathbf V$ 加入 $\ell_2$ 正则项，正则强度分别由 $\lambda_w,\lambda_V\ge0$ 控制。这等价于分别施加均值为零、精度为 $\lambda_w$ 和 $\lambda_V$ 的高斯先验。

首先，关于 $\mathbf w$ 的梯度为

$$
\begin{aligned}
\frac{\partial Q(\Theta;\bar\Theta)}{\partial\mathbf w}
&=\sum_{i\in\mathcal I_1}\frac{\partial}{\partial\mathbf w}\log p(c_i=1\mid\mathbf x_i)\\
&\quad+\sum_{i\in\mathcal I_0}\sum_{c_i\in\{0,1\}}\bar q_{ic}\frac{\partial}{\partial\mathbf w}\log p(c_i\mid\mathbf x_i)-\lambda_w\mathbf w.
\end{aligned}
\tag{26}
$$

其中

$$
\frac{\partial}{\partial\mathbf w}\log p(c_i=1\mid\mathbf x_i)=\mathbf x\bigl(1-p(c_i=1\mid\mathbf x_i)\bigr),
\tag{27}
$$

$$
\frac{\partial}{\partial\mathbf w}\log p(c_i=0\mid\mathbf x_i)=-\mathbf x\,p(c_i=1\mid\mathbf x_i).
\tag{28}
$$

其次，关于 $\mathbf V_l$ 的梯度为

$$
\begin{aligned}
\frac{\partial Q(\Theta;\bar\Theta)}{\partial\mathbf V_l}
&=\sum_{i\in\mathcal I_1}\frac{\partial}{\partial\mathbf V_l}\log p(d_i\mid\mathbf x_i,c_i=1)\\
&\quad+\sum_{i\in\mathcal I_0}\sum_{c_i\in\{0,1\}}\bar q_{ic}\frac{\partial}{\partial\mathbf V_l}\log p(y_i=0\mid\mathbf x_i,c_i,e_i)-\lambda_V\mathbf V_l.
\end{aligned}
\tag{29}
$$

其中

$$
\frac{\partial}{\partial\mathbf V_l}\log p(d_i\mid\mathbf x_i,c_i=1)=
\frac{\partial}{\partial\mathbf V_l}\log s(d_i;\mathbf x_i,\mathbf V)+
\frac{\partial}{\partial\mathbf V_l}\log h(d_i;\mathbf x_i,\mathbf V),
\tag{30}
$$

$$
\frac{\partial}{\partial\mathbf V_l}\log p(y_i=0\mid\mathbf x_i,c_i=1,e_i)=
\frac{\partial}{\partial\mathbf V_l}\log s(e_i;\mathbf x_i,\mathbf V),
\tag{31}
$$

$$
\frac{\partial}{\partial\mathbf V_l}\log s(d_i;\mathbf x_i,\mathbf V)=
-\mathbf x_i\alpha_l(\mathbf x;\mathbf V)\bigl(1-\alpha_l(\mathbf x;\mathbf V)\bigr)\int_0^{d_i}k(t_l,\tau)\,d\tau,
\tag{32}
$$

$$
\frac{\partial}{\partial\mathbf V_l}\log h(d_i;\mathbf x_i,\mathbf V)=
\frac{\mathbf x_i\alpha_l(\mathbf x;\mathbf V)\bigl(1-\alpha_l(\mathbf x;\mathbf V)\bigr)k(t_l,d_i)}{h(d_i;\mathbf x_i,\mathbf V)}.
\tag{33}
$$

交替执行 E 步和 M 步以迭代估计 $\Theta$，直到目标函数（22）收敛。算法 1 汇总了 NoDeF 的学习方法。其中，lbfgs_update_w 和 lbfgs_update_V 以参数初值和相应梯度为输入，返回使用 L-BFGS 更新后的 $\mathbf w$ 和 $\mathbf V$。

#### 算法 1：用 EM 估计 NoDeF 的参数

**输入**：训练集 $\mathcal D$、核函数 $k$、最大迭代次数 $N\in\mathbb N_+$、容差 $\epsilon>0$。

**初始化**：$\mathbf w^{(0)}\sim\mathcal N(0,1)$，$\mathbf V^{(0)}\sim\mathcal N(0,1)$，$\Theta^{(0)}=\{\mathbf w^{(0)},\mathbf V^{(0)}\}$。

对 $j=1,2,\ldots,N$ 依次执行：

1. **E 步。** 对每个 $i\in\mathcal I_0$ 和每个 $c\in\{0,1\}$，计算 $\bar q_{ic}=p(c_i=c\mid\mathbf x_i,y_i=0,e_i)$（原伪代码引用式（24））。
2. **M 步。** 分别调用 L-BFGS 更新两个参数块。

   $$
   \begin{aligned}
   \mathbf w^{(j)}&=\operatorname{lbfgs\_update\_w}\!\left(\mathbf w^{(j-1)},\frac{\partial}{\partial\mathbf w}Q(\Theta;\Theta^{(j-1)})\right),\\
   \mathbf V^{(j)}&=\operatorname{lbfgs\_update\_V}\!\left(\mathbf V^{(j-1)},\frac{\partial}{\partial\mathbf V}Q(\Theta;\Theta^{(j-1)})\right),\\
   \Theta^{(j)}&=\{\mathbf w^{(j)},\mathbf V^{(j)}\}.
   \end{aligned}
   $$

3. **检查停止条件。** 若 $Q(\Theta^{(j)};\Theta^{(j-1)})-Q(\Theta^{(j-1)};\Theta^{(j-2)})<\epsilon$，退出循环。

**输出**：$\Theta^{(j)}$。

> **译注**　原伪代码的 E 步仅标注式（24）。实际推导对两个类别分别使用式（24）和式（25），再归一化。停止条件引用了前两轮的参数，按所列初始化，比较从 $j=2$ 才有定义。

**超参数选择。** NoDeF 有四个超参数：伪点数量 $L$、高斯核带宽 $h$、精度参数 $\lambda_w$ 和 $\lambda_V$。可以通过交叉验证或验证集确定这些参数。如图 2 所示，伪点等距排列，所以也可以根据相邻伪点 $t_{i+1}$ 与 $t_i$ 的间距确定 $h$。为得到平滑的延迟分布，推荐令 $h=(t_{i+1}-t_i)/2$。第 5 节的实验均采用这一设置。

### 4.3 预测

参数估计完成后，NoDeF 可进行两类预测。第一类预测新样本最终是否会转化，无须给定等待多久。在这一场景下，直接用转化分类器（10）即可得到该样本的 CVR。

第二类预测新样本能否在指定时间内转化。给定观察时长 $E\ge0$，样本 $\mathbf x$ 在该时长内转化的概率为

$$
\begin{aligned}
p(y=1\mid\mathbf x,c=1,E)
&=p(c=1\mid\mathbf x)p(d<E\mid c=1,\mathbf x)\\
&=p(c=1\mid\mathbf x)\int_0^E p(t\mid c=1,\mathbf x)\,dt\\
&=p(c=1\mid\mathbf x)\bigl(1-s(E;\mathbf x,\mathbf V)\bigr).
\end{aligned}
\tag{34}
$$

原文指出，第一类预测对应式（34）中 $E=\infty$ 的情形，因为 $\int_0^\infty p(t\mid c=1,\mathbf x)\,dt=1$。

> **译注**　式（34）沿用原文记号。右侧的乘积是给定 $\mathbf x$ 和 $E$ 时、尚未给定 $c=1$ 的窗口内转化概率。此外，$E\to\infty$ 时要得到最终 CVR，需有 $s(\infty;\mathbf x,\mathbf V)=0$。按式（3）直接将有限个高斯核定义在无界时间轴上，累计风险的积分有限，因而不会自动满足这一条件。

## 5 实验

本节给出合成数据和真实数据的实验结果。

### 5.1 合成数据实验

本小节检验 NoDeF 能否准确估计形状复杂的转化延迟分布。

**生成数据。** 合成数据由三种不同分布混合生成，因此包含三种转化行为模式。每个样本的特征向量为 $\mathbf x\in\mathbb R^{10}$，延迟为 $d\ge0$。

- 第一种模式有 100 条样本。特征向量从正态分布 $\mathcal N(-3,1)$ 生成，延迟从截断正态分布 $\mathcal{TN}(1,1)$ 生成，截去小于 0 和大于 10 的值。
- 第二种模式有 70 条样本。特征向量从 $\mathcal N(0,1)$ 生成，延迟从 $\mathcal{TN}(4,1)$ 生成。
- 第三种模式有 30 条样本。特征向量从 $\mathcal N(3,1)$ 生成，延迟从 $\mathcal{TN}(7,1)$ 生成。

所有样本的已过时间 $e$ 都设为 10，标签 $y\in\{0,1\}$ 从均匀分布随机抽取。

![图 3 合成数据的延迟概率密度估计](A%20Nonparametric%20Delayed%20Feedback%20Model%20for%20Conversion%20Rate%20Prediction_files/figure-3.png)

**图 3.** 合成数据上的概率密度估计。横轴为归一化后的延迟，纵轴为密度。蓝色实线是 $L=40$、$\lambda_w=0.01$、$\lambda_V=0.01$ 的 NoDeF。红色虚线是用最大似然估计拟合的指数分布。绿色直方图是真实分布。各方法的密度值都归一化到最大值为 1。子图（a）为全部数据，（b）至（d）分别对应三种模式。

**结果。** 图 3 展示了合成数据上按式（9）估计的密度。作为对照，图中还给出了使用最大似然估计（MLE）拟合的指数分布。该分布用于 [Chapelle, 2014] 的延迟建模。图 3（a）显示，NoDeF 能重建真实分布的三个峰。图 3（b）至（d）展示给定三种模式各自的特征向量时得到的密度估计，可以看到 NoDeF 能利用输入特征估计对应模式的密度。

### 5.2 Criteo 数据实验

本小节评估 NoDeF 在 Criteo 转化日志数据集上的预测效果。[Chapelle, 2014] 也使用了这个常见的数据集。

**数据准备。** 与 [Chapelle, 2014] 一样，使用两种 Criteo 数据。第一种包括所有广告活动的转化日志，第二种只包括近期广告活动的日志。从每种数据中抽取六个时间段，再将每个时间段的样本划分为训练集、验证集和测试集。

训练集包含前 3 天内点击的 50,000 条样本。若转化发生在前 3 天之后，就把转化时间记为“未观测”。验证集包含从训练集最后一天到次日之间发生点击的 10,000 条样本。测试集包含从验证集最后一天到次日之间发生点击的 10,000 条样本。在验证集和测试集中，转化晚于各自截止日期的样本被视为负样本。

每条样本包含 8 个整数特征和 9 个类别特征。各类别特征先做独热编码，再把编码结果与整数特征拼接。得到的特征向量为 2,594 维，随后通过主成分分析（PCA）降至 100 维。

**NoDeF 设置。** 对各样本的延迟时间和已过时间使用归一化后的对数值。用验证集选择超参数 $L\in\{10,20,30\}$、$\lambda_w\in\{1.0,0.1,0.01\}$ 和 $\lambda_V\in\{1.0,0.1,0.01\}$。$h$ 按第 4.2 节最后一段所述的方法确定。

**对比方法设置。** 使用两个曾在 [Chapelle, 2014] 中使用的方法作为对照，分别记为 DFM 和 NAIVE。DFM 是该文提出的方法，用指数分布对转化延迟建模。NAIVE 是逻辑回归基线<sup><a id="fn-1-back" href="#fn-1">1</a></sup>，将未观测到转化的样本视为负样本。DFM 和 NAIVE 的超参数都用验证集确定。对 DFM，用训练集中观测到的最大延迟对各样本的延迟及已过时间做归一化。

**表 2.** Criteo 数据中所有广告活动的平均预测表现。粗体表示该指标的最优值。

| 方法 | 对数损失 | 准确率 | AUC |
| --- | ---: | ---: | ---: |
| NAIVE | 0.3571 ± 0.006 | 0.8714 ± 0.003 | 0.7349 ± 0.007 |
| DFM | 0.3450 ± 0.008 | 0.8702 ± 0.004 | **0.7423** ± 0.009 |
| NoDeF | **0.3438** ± 0.008 | **0.8725** ± 0.003 | 0.7387 ± 0.009 |

**表 3.** Criteo 数据中近期广告活动的平均预测表现。标记与表 2 相同。

| 方法 | 对数损失 | 准确率 | AUC |
| --- | ---: | ---: | ---: |
| NAIVE | 0.2818 ± 0.021 | 0.9124 ± 0.013 | 0.7187 ± 0.019 |
| DFM | 0.3689 ± 0.051 | 0.9151 ± 0.012 | 0.7213 ± 0.022 |
| NoDeF | **0.2575** ± 0.020 | **0.9157** ± 0.012 | **0.7242** ± 0.025 |

![图 4 Criteo 数据上不同伪点数的延迟密度估计](A%20Nonparametric%20Delayed%20Feedback%20Model%20for%20Conversion%20Rate%20Prediction_files/figure-4.png)

**图 4.** NoDeF 取不同 $L$ 时估计的延迟密度。横轴为归一化后的对数延迟，纵轴为归一化密度。蓝线是 NoDeF，绿色直方图是原始数据。子图（a）取 $L=10$，（b）取 $L=20$。其余超参数取 $\lambda_w=0.1$、$\lambda_V=0.1$。$h$ 按第 4.2 节所述方法自动确定。

**结果。** 表 2 和表 3 给出了两种 Criteo 数据上的预测表现。除全部广告活动的 AUC 外，NoDeF 在对数损失、准确率和 AUC 上均优于 NAIVE 和 DFM。图 4 展示了 NoDeF 在不同 $L$ 下估计的延迟密度。模型无需事先知道原始分布，就能捕捉原始数据中的两个峰。不同 $L$ 下的密度曲线都较平滑，表明自动确定 $h$ 的方法有效。

## 6 结论

本文提出用于展示广告转化率预测的非参数延迟反馈模型 NoDeF。与既有模型相比，NoDeF 可以用非参数方法估计从广告点击到转化的延迟分布，从而表达指数分布或威布尔分布等参数分布难以描述的复杂形状。实验中，NoDeF 在合成数据上对复杂分布的拟合优于假设延迟服从指数分布的既有模型，在 Criteo 数据上的整体预测表现也优于对照模型。

为尽快利用最新转化日志更新参数，未来将尝试基于随机 EM 算法 [Nielsen, 2000] 为 NoDeF 开发高效的学习方法。此外，还将把这一模型应用于多触点归因，以验证其思路的有效性。

## 原文脚注

<a id="fn-1"></a>**1.** 本文使用 Scikit-learn 0.19.0 的逻辑回归实现。<http://scikit-learn.org/> [↩](#fn-1-back)

## 参考文献

[Chapelle, 2014] Olivier Chapelle. Modeling Delayed Feedback in Display Advertising. Proceedings of the 20th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pages 1097–1105, 2014.

[Chappelle et al., 2014] Oliver Chappelle, Eren Manavoglu, and Romer Rosales. Simple and Scalable Response Prediction for Display Advertising. ACM Transactions on Intelligent Systems and Technology, 5(4):Article 61, 2014.

[Dempster et al., 1977] Arthur P Dempster, Nan M Laird, and Donald B Rubin. Maximum Likelihood from Incomplete Data via the EM Algorithm. Journal of the Royal Statistical Society. Series B (Methodological), 1977.

[Du et al., 2012] Nan Du, Le Song, Ming Yuan, and Alex J Smola. Learning Networks of Heterogeneous Influence. Advances in Neural Information Processing Systems 25, pages 2780–2788, 2012.

[Ji and Wang, 2017] Wendi Ji and Xiaoling Wang. Additional Multi-Touch Attribution for Online Advertising. Proceedings of the 31th Conference on Artificial Intelligence, pages 1360–1366, 2017.

[Ji et al., 2016] Ji, W Wang, X Zhang, and Dell. A Probabilistic Multi-Touch Attribution Model for Online Advertising. In International Conference on Information and Knowledge Management. Association for Computing Machinery, 2016.

[Ji et al., 2017] Wendi Ji, Xiaoling Wang, and Feida Zhu. Time-Aware Conversion Prediction. Frontiers of Computer Science, 11(4):702–716, 2017.

[Kleinbaum and Klein, 2012] David G. Kleinbaum and Mitchel Klein. Survival Analysis. Statistics for Biology and Health. Springer New York, New York, NY, 2012.

[Lee et al., 2012] Kuang-chih Lee, Burkay Orten, Ali Dasdan, and Wentong Li. Estimating Conversion Rate in Display Advertising from Past Erformance Data. In Proceedings of the 18th ACM SIGKDD International Conference on Knowledge Discovery and Data Miningg, page 768, New York, New York, USA, 2012. ACM Press.

[Liu and Nocedal, 1989] Dong C. Liu and Jorge Nocedal. On the Limited Memory BFGS Method for Large Scale Optimization. Mathematical Programming, 45(1-3):503– 528, aug 1989.

[Nielsen, 2000] Søren Feodor Nielsen. The Stochastic EM Algorithm: Estimation and Asymptotic Results. Bernoulli, 6(3):457, jun 2000.

[Rodriguez et al., 2013] Manuel Gomez Rodriguez, Jure Leskovec, and Bernhard Schoelkopf. Modeling Information Propagation with Survival Theory. In Proceedings of The 30th International Conference on Machine Learning, 2013.

[Rosales et al., 2012] R ́omer Rosales, Haibin Cheng, and Eren Manavoglu. Post-Click Conversion Modeling and Analysis for Non-Guaranteed Delivery Display Advertising. In Proceedings of the Fifth ACM International Conference on Web Search and Data Mining, page 293, New York, New York, USA, 2012. ACM Press.

[Safari et al., 2017] Abdollah Safari, Rachel MacKay Altman, and Thomas M. Loughin. Display Advertising: Estimating Conversion Probability Efficiently. arXiv preprint, oct 2017.

[Yu et al., 2017] Linyun Yu, Peng Cui, Chaoming Song, Tianyang Zhang, and Shiqiang Yang. A Temporally Heterogeneous Survival Framework with Application to Social Behavior Dynamics. In Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pages 1295–1304, 2017.

[Zhang et al., 2015] Ya Zhang, Yi Wei, and Jianbiao Ren. Multi-touch Attribution in Online Advertising with Survival Theory. In IEEE International Conference on Data Mining, number January, pages 687–696, 2015.
