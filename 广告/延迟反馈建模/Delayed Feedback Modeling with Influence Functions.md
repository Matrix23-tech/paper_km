# 基于影响函数的延迟反馈建模

*Delayed Feedback Modeling with Influence Functions*

**作者**　Chenlu Ding、Jiancan Wu、Yancheng Yuan、Cunchun Li、Xiang Wang、Dingxian Wang、Frank Yang、Andrew Rabinovich。机构为中国科学技术大学、香港理工大学、Upwork。

**版本**　译自 arXiv:2502.01669v2，2025 年 8 月 14 日。[原文记录](https://doi.org/10.48550/arXiv.2502.01669)

## 摘要

按转化付费（CPA）的在线广告需要准确预测转化率（CVR）。转化往往在用户交互很久后才发生，导致最新数据的反馈不完整，模型训练产生偏差。已有方案虽能部分缓解，但通常依赖辅助模型，计算开销较大，对用户兴趣变化的适应能力有限。本文提出 IF-DFM，使用影响函数估计迟到转化和新到达样本对模型参数的影响，无需从头重训。我们将逆 Hessian–向量积重写为优化问题，以兼顾扩展性和效果。基准数据实验表明，IF-DFM 的预测准确性和适应性优于所对比的方法。

## 引言

在 CPA 模式下，广告主只在用户完成指定操作后付费，准确预测 CVR 对收益优化很重要（Ma et al. 2018; Lu et al. 2017; Lee et al. 2012）。点击后数小时乃至数周才发生的转化带来了延迟反馈问题（Chapelle 2014; Ktena et al. 2019; Yang et al. 2021）。平台通常用固定窗口等待后再周期性更新模型（Dai et al. 2023）。窗口内转化的点击标为正，其余标为负，其中包括尚未反馈的延迟正例（Guo et al. 2022; Ktena et al. 2019; Li et al. 2021）。这样必须在标签准确性和模型时效性之间权衡。

已有方法大致分为离线与在线两类。离线方法在历史数据上训练（Yoshikawa and Imai 2018; Saito, Morishita, and Yasui 2020; Yasui et al. 2020），常增加延迟分布模型（Chapelle 2014）或标签校正模型（Wang et al. 2023），一般假设未来和历史数据同分布。在线方法近实时地收集新数据、修正标签或短暂等待（Chen et al. 2022; Gu et al. 2021; Li et al. 2021），通过复制并改标样本（Yang et al. 2021）或替代损失（Dai et al. 2023; Ktena et al. 2019）接近使用正确标签的理想模型。

现有方法有两个主要局限。第一，用户兴趣随时间变化，离线方法的独立同分布假设可能失效。在线方法利用新数据较快，但复制改标样本可能让模型同时看到矛盾标签，限制正确标签的作用。第二，主流方法依赖辅助模型估计当前负例将来转正的概率，或将假负例作为潜变量。辅助模型的构造可能与主模型一样复杂，效果也受历史数据质量和数量限制，增加了计算和工程成本。

![离线、在线与 IF-DFM 三种更新方式的对比](Delayed%20Feedback%20Modeling%20with%20Influence%20Functions_files/figure-1.png)

**图 1.** 离线 CVR 方法、在线 CVR 方法与 IF-DFM 的框架。

本文探索一种无需辅助模型、能纳入新数据的方法。使用正确标签重训虽然直接，但在大规模数据上成本过高。影响函数是稳健统计中的工具，可衡量数据扰动对模型参数的作用（Koh and Liang 2017）。例如，删除一个样本（Zhang et al. 2023）、更改特征（Wu et al. 2023），均可通过扰动样本权重来估计参数变化，计算涉及逆 Hessian–向量积。这为直接修改模型参数提供了途径，也带来了高维 Hessian 求逆的时间与空间挑战。

IF-DFM 对已部署模型估算标签校正造成的参数变化，逼近用校正后数据重训的模型。它也能并入新的行为数据，例如部署后发生的点击，以适应用户行为变化。为降低计算成本，我们把逆 Hessian–向量积化为有限和二次问题，以 SGD（Robbins and Monro 1951）及其变体（Duchi, Hazan, and Singer 2011; Kingma and Ba 2015）求解，避免全批量梯度。本文贡献为：提出同时处理标签反转和新行为的参数更新框架，提出求解影响函数的可扩展优化方法，并在两个基准数据集上进行实验验证。

## 预备知识

### 问题定义

给定历史数据，CVR 预测估计用户点击到购买的转换概率。训练样本写为 $z_i=(x_i,y_i^O)$，其中 $x_i$ 为特征，$y_i^O$ 为观测标签，训练时真正的归因标签 $y_i^T$ 不可见。特征通常包含点击时刻 $c_i$、支付时刻 $p_i$、从点击到模型开始训练的时长 $e_i$ 及用户、商品属性。没有在时刻 $T$ 前看到转化时，日志中的支付时刻默认填 $-1$。截至 $T$ 的训练集为 $\mathcal Z=\{z_i\}_{i=1}^n$。

如果转化在 $T$ 前发生，$y_i^O=y_i^T=1$。若 $T$ 时尚未观测到转化，$y_i^O=0$，但真实标签可能为 1，产生假负例。因此此设定只处理从负变正的标签反转。模型在 $T'$ 评估，测试样本以真实标签计算指标。

![时间线中的真负例、正例、假负例与训练截点后的新样本](Delayed%20Feedback%20Modeling%20with%20Influence%20Functions_files/figure-2.png)

**图 2.** CVR 预测中的延迟反馈示意图。

### Vanilla、Oracle 和 Retrain 损失

$f(x,\theta)$ 是参数为 $\theta$ 的二分类器。对任意 $z=(x,y)$，二元交叉熵为 $\mathcal L_{\mathrm{BCE}}(z,\theta)=-[y\log f(x,\theta)+(1-y)\log(1-f(x,\theta))]$。Vanilla 将训练时未转化样本都作为负例。

$$
\mathcal L_V(\theta)=\frac1n\sum_{i=1}^n \mathcal L_{\mathrm{BCE}}(z_i,\theta).
\tag{1}
$$

它直接使用观测标签，用作基准下界。Oracle 假定能得到所有真实标签 $y_i^T$，用作理想上界。

$$
\mathcal L_O(\theta)=\frac1n\sum_{i=1}^n \mathcal L_{\mathrm{BCE}}(z_i^T,\theta),\qquad z_i^T=(x_i,y_i^T).
\tag{2}
$$

真实标签通常不能在部署时全部获得。实用的 Retrain 使用截至评估已观察到的转化修正标签。

$$
\mathcal L_R(\theta)=\frac1n\sum_{i=1}^n\mathcal L_{\mathrm{BCE}}(\widetilde z_i,\theta).
\tag{3}
$$

其中 $\widetilde z_i=(x_i,\widetilde y_i)$。若样本在测试前已转化，取 $\widetilde y_i=y_i^T$；否则保留 $y_i^O$。因此 Retrain 代表按当前可用标签重训的实用参照。

### 影响函数

影响函数（Hampel 1974）衡量样本权重发生微小改变时模型参数的变化，近年来也用于解释机器学习预测（Koh and Liang 2017）。给定训练集 $\mathcal Z$，考虑经验风险最小化。

$$
\hat\theta\in\arg\min_\theta R(\theta),\qquad R(\theta)=\frac1n\sum_{i=1}^n\mathcal L(z_i,\theta).
\tag{4}
$$

将样本 $z_j$ 的损失权重增加 $\epsilon$，定义新最优参数为

$$
\hat\theta_{\mathrm{new}}(\epsilon)\in\arg\min_\theta
\big[R(\theta)+\epsilon\mathcal L(z_j,\theta)\big].
\tag{5}
$$

当 $\epsilon\approx0$ 时，参数变化 $\Delta\theta(\epsilon)=\hat\theta_{\mathrm{new}}(\epsilon)-\hat\theta$ 满足

$$
\Delta\theta(\epsilon)\approx-\epsilon H_{\hat\theta}^{-1}\nabla_\theta\mathcal L(z_j,\hat\theta),\qquad
\left.\frac{d\Delta\theta}{d\epsilon}\right|_{\epsilon=0}
=-H_{\hat\theta}^{-1}\nabla_\theta\mathcal L(z_j,\hat\theta).
\tag{6}
$$

$H_{\hat\theta}=\nabla_\theta^2R(\hat\theta)$，推导参见 Koh and Liang（2017）。实际瓶颈是模型维度和数据规模很大，难以计算式（6）右侧。下文用随机算法解决这一问题。

## 方法

### IF-DFM

我们统一将标签反转和新数据到达建模为数据扰动，无需重新训练完整模型。

#### 标签反转

将样本 $z_i$ 更正为 $z_i^\delta=(x_i,y_i^O+\delta)$。由于所观测的正例可靠，CVR 中只需要 $\delta=1$。考虑在经验风险中加上更正后的损失、去掉原有损失。

$$
\hat\theta^\delta(\epsilon)\in\arg\min_\theta
\big[\mathcal L_V(\theta)+\epsilon\mathcal L_{\mathrm{BCE}}(z_i^\delta,\theta)
-\epsilon\mathcal L_{\mathrm{BCE}}(z_i,\theta)\big].
\tag{7}
$$

对于单个改标样本， $\epsilon=1/n$ 恢复式（3）的重训目标。当 $n$ 足够大，沿用影响函数推导可得

$$
\left.\frac{d\hat\theta^\delta}{d\epsilon}\right|_{\epsilon=0}
=-\big(\nabla_\theta^2\mathcal L_V(\hat\theta)\big)^{-1}
\big[\nabla_\theta\mathcal L_{\mathrm{BCE}}(z_i^\delta,\hat\theta)-
\nabla_\theta\mathcal L_{\mathrm{BCE}}(z_i,\hat\theta)\big].
\tag{8}
$$

用已训练 Vanilla 模型的参数 $\hat\theta$，叠加所有反转样本的梯度差，得

$$
\Delta\theta_{\mathrm{delay}}\approx
\frac1n\big(\nabla_\theta^2\mathcal L_V(\hat\theta)\big)^{-1}
\left[\sum_{j\in J}\nabla_\theta\mathcal L_{\mathrm{BCE}}(z_j,\hat\theta)
-\sum_{j\in J}\nabla_\theta\mathcal L_{\mathrm{BCE}}(z_j^\delta,\hat\theta)\right].
\tag{9}
$$

$J$ 为在 $T$ 前点击、在 $[T,T']$ 内转化的样本集合。

#### 并入新到达的行为数据

对一条新记录 $z=(x,y)$，令 $0\le\epsilon<1$，构造

$$
\hat\theta_z(\epsilon)\in\arg\min_\theta
\big[(1-\epsilon)\mathcal L_V(\theta)+\epsilon\mathcal L_{\mathrm{BCE}}(z,\theta)\big].
\tag{10}
$$

当 $\epsilon=1/(n+1)$ 时恢复加入一条新记录的重训目标。原文称推导见附录，对足够小的正 $\epsilon$ 有

$$
\Delta_{z,\epsilon}\approx-\frac{\epsilon}{1-\epsilon}
\big(\nabla_\theta^2\mathcal L_V(\hat\theta)\big)^{-1}
\nabla_\theta\mathcal L_{\mathrm{BCE}}(z,\hat\theta).
\tag{11}
$$

因此，对足够大的 $n$，

$$
\Delta\theta_{\mathrm{add}}=\hat\theta_z(1/(n+1))-\hat\theta
\approx-\frac1n\big(\nabla_\theta^2\mathcal L_V(\hat\theta)\big)^{-1}
\nabla_\theta\mathcal L_{\mathrm{BCE}}(z,\hat\theta).
\tag{12}
$$

两种扰动的总参数变化为

$$
\Delta\theta_{\mathrm{total}}=\Delta\theta_{\mathrm{delay}}+\Delta\theta_{\mathrm{add}}.
\tag{13}
$$

将 $K$ 记为新到样本索引集，更具体地写作

$$
\begin{aligned}
\Delta\theta_{\mathrm{total}}\approx
\big(\nabla_\theta^2\mathcal L_V(\hat\theta)\big)^{-1}
\Big[ &\frac1n\sum_{j\in J}\nabla_\theta\mathcal L_V(z_j,\hat\theta)
-\frac1n\sum_{j\in J}\nabla_\theta\mathcal L_V(z_j^\delta,\hat\theta)\\
&-\frac1n\sum_{k\in K}\nabla_\theta\mathcal L_V(z_k,\hat\theta)\Big].
\end{aligned}
\tag{14}
$$

> **译注**　式（14）、（16）和（17）沿用原文的 $\nabla_\theta\mathcal L_V(z,\hat\theta)$ 记号。按式（1）、（9）和（12），括号内求的是单样本的 BCE 梯度。

Hessian 正定时，可用共轭梯度只计算 Hessian–向量积求解。在 $p$ 维参数空间最多需 $p$ 次迭代。条件数接近 1 时，通常远少于该次数（Nocedal and Wright）。但共轭梯度通常需要全批量运算，对大数据不切实际。截断幂级数也可近似计算逆 Hessian–向量积（Koh and Liang 2017），但可能牺牲精度。下面提出随机求解方案。

### 高效且可扩展的参数更新计算

式（14）给出的参数更新满足线性系统

$$
\nabla_\theta^2\mathcal L_V(\hat\theta)\Delta=b.
\tag{15}
$$

其中 $b$ 由以下两部分相加。

$$
b=\frac1n\sum_{j\in J}\nabla_\theta\mathcal L_V(z_j,\hat\theta)
-\frac1n\sum_{j\in J}\nabla_\theta\mathcal L_V(z_j^\delta,\hat\theta)
\tag{16}
$$

$$
\phantom{b=}-\frac1n\sum_{k\in K}\nabla_\theta\mathcal L_V(z_k,\hat\theta).
\tag{17}
$$

在二阶必要最优条件下，$\hat\theta$ 处 Hessian 对称半正定。因此可将问题写成凸二次优化。

$$
\min_\Delta F(\Delta)=\tfrac12\Delta^\top\nabla_\theta^2\mathcal L_V(\hat\theta)\Delta-\langle b,\Delta\rangle.
\tag{18}
$$

由 $\mathcal L_V$ 的有限和结构得到

$$
F(\Delta)=\frac1n\sum_{i=1}^n f_i(\Delta),
\tag{19}
$$

$$
f_i(\Delta)=\tfrac12\Delta^\top\nabla_\theta^2\mathcal L_{\mathrm{BCE}}(z_i,\hat\theta)\Delta-\langle b,\Delta\rangle.
\tag{20}
$$

借助 PyTorch 等框架的自动微分和 Hessian–向量积，可以计算每个 $f_i$ 的值与梯度，并用 SGD 或 Adam 等优化器求解。本文选用 Adam。

**算法 1　高效计算 $\Delta\theta_{\mathrm{total}}$。** 输入原训练数据、改标前后样本、新到样本与已训练 Vanilla 模型 $\hat\theta$。先根据式（16）和（17）构造 $b$，按式（20）构造 $f_i$。再调用 Adam 最小化式（19），返回最优近似 $\Delta^*$ 作为总参数变化。

## 实验

实验关注三个问题。RQ1，CVR 预测相对已有先进方法的表现如何？RQ2，能否适应随时间变化的用户兴趣？RQ3，计算模型参数变化的效率如何？

### 实验设置

**数据集。** 我们使用 Criteo 与淘宝两个大规模数据集。Criteo 是从实际流量收集的公开点击日志，含时间戳、转化标签、类别与连续特征。本文使用 14 天内约 300 万条样本训练。淘宝数据包含浏览、购买等用户行为及时间戳和关联特征。[Criteo](https://labs.criteo.com/2013/12/conversion-logs-dataset/) · [淘宝](https://tianchi.aliyun.com/dataset/dataDetail?dataId=649&userId=1&lang=en-us)

**表 1.** 数据集统计。

| 数据集 | 点击数 | CVR |
| --- | ---: | ---: |
| Criteo | 4,019,339 | 0.2227 |
| 淘宝 | 8,544,800 | 0.0100 |

沿用离线研究（Wang et al. 2023; Yasui et al. 2020）的时间切分，将 $[T'-d_{\mathrm{test}},T']$ 用于验证，$[T',T'+d_{\mathrm{test}}]$ 用于测试。$[T,T']$ 跨越 $c$ 天，下文研究不同 $c$ 值，观察模型能否捕捉兴趣变化。

**指标。** 使用 ROC-AUC 衡量正负样本排序，PRAUC 衡量精确率–召回率曲线下的面积，对数损失 LL 衡量预测概率误差（越低越好）。还报告相对改善 RI，用 Retrain 与 Vanilla 的差距做归一化。

$$
\mathrm{RI}_M=\frac{M(f)-M(\mathrm{Vanilla})}{M(\mathrm{Retrain})-M(\mathrm{Vanilla})}.
\tag{21}
$$

适用的指标有 RI-AUC、RI-PRAUC、RI-LL，反映各方法弥合了多少与 Retrain 的差距。

**对比方法。** 离线包括 Vanilla、Retrain、DFM（Chapelle 2014）、FSIW（Yasui et al. 2020）、nnDF（Yasui and Kato 2022）、ULC（Wang et al. 2023）。在线包括 Pretrain、Retrain-online、FNC、FNW（Ktena et al. 2019）、DDFM（Dai et al. 2023）、ES-DFM（Yang et al. 2021）、DEFUSE（Chen et al. 2022）。为公平比较，采用四个骨干 MLP、DeepFM（Guo et al. 2017）、AutoInt（Song et al. 2019）和 DCNV2（Wang et al. 2021）。

**实现。** 离线用影响函数估计 $\Delta\theta_{\mathrm{delay}}$ 调整 Vanilla 参数。在线用离线 Vanilla 作为预训练模型，对需要辅助模型的方法按其原有预训练方式训练，再用 $\Delta\theta_{\mathrm{total}}$ 更新。论文将更完整的说明指向附录，本地 v2 PDF 在参考文献结束处结尾，未附这些内容。

### 整体表现

Criteo 离线多骨干结果见表 2。Retrain 始终优于 Vanilla，验证了延迟反馈对模型表现的影响。DFM 和 FSIW 均优于 Vanilla，FSIW 借助预训练辅助模型表现较好。nnDF 依赖全局信息且更新需要完整数据，表现较弱。ULC 依赖高质量历史数据训练标签校正模型，适应变化的用户兴趣较困难。

**表 2.** Criteo 离线实验。原表中 IF-DFM 各项结果均标注 \*\*，表示与最强基线比较的 $t$ 检验达到 $p\le0.05$。RI 按原表照录。

| 骨干 | 方法 | AUC ↑ | PRAUC ↑ | LL ↓ | RI-AUC ↑ | RI-PRAUC ↑ | RI-LL ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | Vanilla | 0.8353 | 0.6398 | 0.4187 | 0.000 | 0.000 | 0.000 |
| MLP | Retrain | 0.8419 | 0.6513 | 0.3930 | 1.000 | 1.000 | 1.000 |
| MLP | DFM | 0.8355 | 0.6409 | 0.4152 | 0.0303 | 0.0957 | 0.1362 |
| MLP | FSIW | 0.8369 | 0.6433 | 0.4020 | 0.2424 | 0.3043 | 0.6498 |
| MLP | nnDF | 0.6887 | 0.4029 | 0.5639 | -22.21 | -20.60 | -5.670 |
| MLP | ULC | 0.8343 | 0.6412 | 0.3994 | -0.1515 | 0.1217 | 0.7510 |
| MLP | IF-DFM (Ours) | 0.8411\*\* | 0.6491\*\* | 0.3958\*\* | 0.8788\*\* | 0.8087\*\* | 0.9662\*\* |
| DeepFM | Vanilla | 0.8368 | 0.6411 | 0.4168 | 0.000 | 0.000 | 0.000 |
| DeepFM | Retrain | 0.8418 | 0.6509 | 0.3926 | 1.000 | 1.000 | 1.000 |
| DeepFM | DFM | 0.8381 | 0.6434 | 0.4065 | 0.260 | 0.2347 | 0.4256 |
| DeepFM | FSIW | 0.8378 | 0.6436 | 0.4023 | 0.200 | 0.2551 | 0.5992 |
| DeepFM | nnDF | 0.7025 | 0.4146 | 0.5651 | -26.86 | -23.11 | -6.128 |
| DeepFM | ULC | 0.8376 | 0.6446 | 0.3982 | 0.160 | 0.3571 | 0.7686 |
| DeepFM | IF-DFM (Ours) | 0.8412\*\* | 0.6492\*\* | 0.3962\*\* | 0.8800\*\* | 0.8265\*\* | 0.8512\*\* |
| AutoInt | Vanilla | 0.8361 | 0.6401 | 0.4174 | 0.000 | 0.000 | 0.000 |
| AutoInt | Retrain | 0.8415 | 0.6503 | 0.3929 | 1.000 | 1.000 | 1.000 |
| AutoInt | DFM | 0.8374 | 0.6426 | 0.4091 | 0.2407 | 0.2451 | 0.3388 |
| AutoInt | FSIW | 0.8376 | 0.6442 | 0.4026 | 0.2778 | 0.4020 | 0.6041 |
| AutoInt | nnDF | 0.6820 | 0.3770 | 0.5789 | -28.54 | -25.79 | -6.592 |
| AutoInt | ULC | 0.8374 | 0.6443 | 0.3987 | 0.2407 | 0.4118 | 0.7633 |
| AutoInt | IF-DFM (Ours) | 0.8404\*\* | 0.6475\*\* | 0.3965\*\* | 0.7963\*\* | 0.7255\*\* | 0.8530\*\* |
| DCNV2 | Vanilla | 0.8370 | 0.6418 | 0.4174 | 0.000 | 0.000 | 0.000 |
| DCNV2 | Retrain | 0.8417 | 0.6508 | 0.3927 | 1.000 | 1.000 | 1.000 |
| DCNV2 | DFM | 0.8372 | 0.6422 | 0.4087 | 0.0426 | 0.044 | 0.3522 |
| DCNV2 | FSIW | 0.8388 | 0.6456 | 0.3997 | 0.3830 | 0.422 | 0.6045 |
| DCNV2 | nnDF | 0.6850 | 0.3878 | 0.5728 | -32.34 | -28.22 | -6.291 |
| DCNV2 | ULC | 0.8368 | 0.6441 | 0.3989 | -0.0426 | 0.2556 | 0.7490 |
| DCNV2 | IF-DFM (Ours) | 0.8410\*\* | 0.6501\*\* | 0.3985\*\* | 0.8511\*\* | 0.9222\*\* | 0.7652\*\* |

作者报告，IF-DFM 在所测试的各个骨干和指标上优于实际基线，AUC、PRAUC 和 LL 的平均改善分别为 0.55%、1.29% 和 4.99%。此前来自 Google（Cheng et al. 2016; Wang et al. 2017）与 Microsoft（Ling et al. 2017）的工作指出，AUC 仅提高 0.1% 也可能带来实际收益。相对于 Retrain 与 Vanilla 的差距，作者报告 IF-DFM 分别弥合了约 85.16%、82.07% 和 85.89%。

> **译注**　原表某些 RI 与式（21）用同列原始数值复算不完全一致。例如 MLP 的 IF-DFM 的 RI-LL，原表为 0.9662，按 0.4187、0.3930、0.3958 复算约为 0.8911。

淘宝数据相比 Criteo 的转化率更低。如图 3，作者报告 IF-DFM 在多数情况下优于已有基线，AUC 与 PRAUC 分别改善约 0.28% 和 0.94%。FSIW 的预训练权重估计器有助于短期表现，IF-DFM 则利用真实到达的标签来逼近重训，在后续实验中对变化的兴趣更具适应性。

![淘宝离线 AUC 与 PRAUC 柱状图](Delayed%20Feedback%20Modeling%20with%20Influence%20Functions_files/figure-3.png)

**图 3.** 淘宝数据集的离线实验结果。

### 适应变化的用户兴趣

用户兴趣漂移会使旧模型无法捕捉新的偏好。表 3 比较训练和测试时间差 $c$ 不同的结果。作者报告，ULC 和 DFM 随时间明显退化，在 $c=14$ 时部分指标落后于 Vanilla。FSIW 的反馈重加权能一定程度缓解漂移，但时间差变大时效果有限。使用反事实截点的 ULC 泛化受限。IF-DFM 与基线的差距随 $c$ 增大，说明基于标签反转的影响估计可以在不付出完整重训代价的情况下逼近重训模型。

**表 3.** Criteo 上 MLP 骨干在不同时间差下的离线结果。

| 时间差 | 方法 | AUC ↑ | PRAUC ↑ | LL ↓ |
| --- | --- | ---: | ---: | ---: |
| 5 天 | Vanilla | 0.8427 | 0.6479 | 0.4085 |
| 5 天 | Retrain | 0.8464 | 0.6541 | 0.3879 |
| 5 天 | nnDF | 0.6840 | 0.3979 | 0.5565 |
| 5 天 | DFM | 0.8412 | 0.6469 | 0.4064 |
| 5 天 | FSIW | 0.8441 | 0.6508 | 0.3898 |
| 5 天 | ULC | 0.8445 | 0.6513 | 0.3894 |
| 5 天 | IF-DFM | 0.8452 | 0.6514 | 0.3883 |
| 14 天 | Vanilla | 0.8369 | 0.6385 | 0.4114 |
| 14 天 | Retrain | 0.8453 | 0.6529 | 0.3860 |
| 14 天 | nnDF | 0.7041 | 0.4116 | 0.5521 |
| 14 天 | DFM | 0.8351 | 0.6370 | 0.4076 |
| 14 天 | FSIW | 0.8385 | 0.6421 | 0.3965 |
| 14 天 | ULC | 0.8345 | 0.6385 | 0.3954 |
| 14 天 | IF-DFM | 0.8420 | 0.6463 | 0.3938 |

在线设定下，IF-DFM 同时估计假负例与新到数据的影响。消融版本 IF-DFM-w/o-add 去掉 $\Delta\theta_{\mathrm{add}}$，仅使用延迟转化的 $\Delta\theta_{\mathrm{delay}}$。

![Criteo 在线实验的 AUC 与 PRAUC 柱状图](Delayed%20Feedback%20Modeling%20with%20Influence%20Functions_files/figure-4.png)

**图 4.** Criteo 数据集的在线实验结果。

作者指出，相对于只预训练的模型，在线模型通过新数据和延迟转化做增量更新，可以在一定程度上缓解延迟反馈。加入新数据后，IF-DFM 比消融版的 AUC、PRAUC 分别改善约 0.36% 和 0.47%。完整 IF-DFM 超过基线并接近在线重训，表明它能综合利用迟到标签与新增行为。

### 参数变化的计算效率

及时更新参数对保持 CVR 模型的新鲜度很重要。受篇幅所限，论文只报告 Criteo 上 MLP 的一组运行时间。相比 Vanilla，ULC 需额外训练一个辅助模型并交替更新，时间接近翻倍。IF-DFM 在既有模型上仅需 14.8 秒更新参数，约为 Vanilla 训练时间的 1.1%。

**表 4.** 离线设定运行时间，MLP 骨干，$c=10$。

| 方法 | 时间（秒） |
| --- | ---: |
| Vanilla | 1,351.4 |
| ULC | 2,467.4 |
| DFM | 1,979.8 |
| FSIW | 1,018.5 |
| Vanilla + IF-DFM | 1,351.4 + 14.8 |

## 相关工作

### 延迟反馈

离线方法通常假定数据独立同分布，由历史样本预测未来转化。DFM（Chapelle 2014）用指数分布建模延迟，NoDeF（Yoshikawa and Imai 2018）使用非参数方法。FSIW（Yasui et al. 2020）、nnDF（Yasui and Kato 2022）和 ULC（Wang et al. 2023）通过重新加权或标签校正构造理想损失的无偏估计，但通常需要辅助模型，影响对用户兴趣变化的适应能力。

在线方法以实时反馈更新模型。ES-DFM（Yang et al. 2021）对延迟正例进行已过时长采样，DEFUSE（Chen et al. 2022）使用双分布策略，DDFM（Dai et al. 2023）针对不同数据阶段使用两个估计器。延迟转化的复制可能引入标签冲突，许多方法仍依赖辅助组件。

### 影响函数

Koh and Liang（2017）将估计单个训练样本影响的影响函数引入机器学习。它随后用于可解释性（Chhabra et al. 2024; Basu, You, and Feizi 2020）、公平性（Li and Liu 2022; Wang, Wu, and He 2024）、数据管理（Hara, Nitanda, and Maehara 2019）、机器遗忘（Chen et al. 2023; Liu et al. 2023）和推荐系统（Cheng et al. 2018; Guo et al. 2024; Li et al. 2023）。拓展工作包括组影响的鲁棒性研究（Koh et al. 2019）和沿训练梯度轨迹调试数据的 TracIn（Pruthi et al. 2020）。IF4URec（Yu et al. 2020）通过样本重加权改善推荐。Basu 等（2021）指出，在深度学习中扩展性仍是挑战。FastIF（Guo et al. 2021）提高了部分处理效率，但作者认为它没有从根本上解决逆 Hessian–向量积的扩展问题。

## 结论

本文提出影响函数驱动的 IF-DFM 框架，估计延迟转化和新数据导致的参数更新，以近似重训效果，无需复制样本或依赖辅助模型。我们设计可扩展的随机优化方法加速该计算，适用于在线和离线设置。实验验证了 IF-DFM 缓解延迟反馈、纳入新数据并适应变化兴趣的效果。

## 局限与未来工作

IF-DFM 依赖梯度信息，并假定仍能访问完整训练集。未来将通过更高阶 Taylor 展开改进组影响估计，探索无需辅助模型的因果推断方法来处理标签反转，并开展真实场景的线上 A/B 测试。此外，数据稀疏仍是一项重要挑战。

## 参考文献

Basu, S.; Pope, P.; and Feizi, S. 2021. Influence Functions in Deep Learning Are Fragile. In ICLR.

Basu, S.; You, X.; and Feizi, S. 2020. On Second-Order Group Influence Functions for Black-Box Predictions. In ICML, volume 119 ofProceedings of Machine Learning Research, 715–724.

Chapelle, O. 2014. Modeling delayed feedback in display advertising. In KDD, 1097–1105.

Chen, R.; Yang, J.; Xiong, H.; Bai, J.; Hu, T.; Hao, J.; Feng, Y .; Zhou, J. T.; Wu, J.; and Liu, Z. 2023. Fast Model DeBias with Machine Unlearning. In NeurIPS.

Chen, Y .; Jin, J.; Zhao, H.; Wang, P.; Liu, G.; Xu, J.; and Zheng, B. 2022. Asymptotically Unbiased Estimation for Delayed Feedback Modeling via Label Correction. In WWW, 369–379.

Cheng, H.-T.; Koc, L.; Harmsen, J.; Shaked, T.; Chandra, T.; Aradhye, H.; Anderson, G.; Corrado, G.; Chai, W.; Ispir, M.; et al. 2016. Wide & deep learning for recommender systems. In Proceedings of the 1st workshop on deep learning for recommender systems, 7–10.

Cheng, W.; Shen, Y .; Zhu, Y .; and Huang, L. 2018. Explaining latent factor models for recommendation with influence functions. arXiv preprint arXiv:1811.08120.

Chhabra, A.; Li, P.; Mohapatra, P.; and Liu, H. 2024. ”What Data Benefits My Classifier?” Enhancing Model Performance and Interpretability through Influence-Based Data Selection. In ICLR.

Dai, S.; Zhou, Y .; Xu, J.; and Wen, J. 2023. Dually Enhanced Delayed Feedback Modeling for Streaming Conversion Rate Prediction. In CIKM, 390–399.

Duchi, J.; Hazan, E.; and Singer, Y . 2011. Adaptive subgradient methods for online learning and stochastic optimization. Journal of machine learning research, 12(7).

Gu, S.; Sheng, X.; Fan, Y .; Zhou, G.; and Zhu, X. 2021. Real Negatives Matter: Continuous Training with Real Negatives for Delayed Feedback Modeling. In KDD, 2890–2898.

Guo, H.; Rajani, N.; Hase, P.; Bansal, M.; and Xiong, C. 2021. FastIF: Scalable Influence Functions for Efficient Model Interpretation and Debugging. In EMNLP (1), 10333–10350.

Guo, H.; Tang, R.; Ye, Y .; Li, Z.; and He, X. 2017. DeepFM: A Factorization-Machine based Neural Network for CTR Prediction. In IJCAI, 1725–1731.

Guo, Y .; Cai, F.; Pan, Z.; Shao, T.; Chen, H.; and Zhang, X. 2024. A counterfactual explanation method based on modified group influence function for recommendation.Complex & Intelligent Systems, 1–13.

Guo, Y .; Li, H.; Ao, X.; Lu, M.; Liu, D.; Xiao, L.; Jiang, J.; and He, Q. 2022. Calibrated Conversion Rate Prediction via Knowledge Distillation under Delayed Feedback in Online Advertising. In CIKM, 3983–3987.

Hampel, F. R. 1974. The influence curve and its role in robust estimation. Journal of the american statistical association, 69(346): 383–393.

Hara, S.; Nitanda, A.; and Maehara, T. 2019. Data Cleansing for Models Trained with SGD. In NeurIPS, 4215–4224.

Johnson, R.; and Zhang, T. 2013. Accelerating Stochastic Gradient Descent using Predictive Variance Reduction. In NIPS, 315–323.

Kingma, D. P.; and Ba, J. 2015. Adam: A Method for Stochastic Optimization. In ICLR (Poster).

Koh, P. W.; Ang, K.; Teo, H. H. K.; and Liang, P. 2019. On the Accuracy of Influence Functions for Measuring Group Effects. In NeurIPS, 5255–5265.

Koh, P. W.; and Liang, P. 2017. Understanding Black-box Predictions via Influence Functions. In ICML, volume 70 of Proceedings of Machine Learning Research, 1885–1894.

Ktena, S. I.; Tejani, A.; Theis, L.; Myana, P. K.; Dilipkumar, D.; Huszár, F.; Yoo, S.; and Shi, W. 2019. Addressing delayed feedback for continuous training with neural networks in CTR prediction. In RecSys, 187–195.

Lee, K.; Orten, B.; Dasdan, A.; and Li, W. 2012. Estimating conversion rate in display advertising from past erformance data. In KDD, 768–776.

Li, H.; Pan, F.; Ao, X.; Yang, Z.; Lu, M.; Pan, J.; Liu, D.; Xiao, L.; and He, Q. 2021. Follow the Prophet: Accurate Online Conversion Rate Prediction in the Face of Delayed Feedback. In SIGIR, 1915–1919.

Li, P.; and Liu, H. 2022. Achieving Fairness at No Utility Cost via Data Reweighing with Influence. In ICML, volume 162 of Proceedings of Machine Learning Research, 12917– 12930.

Li, Y .; Chen, C.; Zheng, X.; Zhang, Y .; Gong, B.; Wang, J.; and Chen, L. 2023. Selective and collaborative influence function for efficient recommendation unlearning. Expert Systems with Applications, 234: 121025.

Ling, X.; Deng, W.; Gu, C.; Zhou, H.; Li, C.; and Sun, F. 2017. Model ensemble for click prediction in bing search ads. In Proceedings of the 26th international conference on world wide web companion , 689–698.

Liu, J.; Xue, M.; Lou, J.; Zhang, X.; Xiong, L.; and Qin, Z. 2023. MUter: Machine Unlearning on Adversarially Trained Models. In ICCV, 4869–4879.

Lu, Q.; Pan, S.; Wang, L.; Pan, J.; Wan, F.; and Yang, H. 2017. A Practical Framework of Conversion Rate Prediction for Online Display Advertising. In ADKDD@KDD, 9:1– 9:9.

Ma, X.; Zhao, L.; Huang, G.; Wang, Z.; Hu, Z.; Zhu, X.; and Gai, K. 2018. Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate. In SIGIR, 1137–1140.

Nocedal, J.; and Wright, S. J. ???? Numerical optimization. Springer.

Pruthi, G.; Liu, F.; Kale, S.; and Sundararajan, M. 2020. Estimating Training Data Influence by Tracing Gradient Descent. In NeurIPS.

Robbins, H.; and Monro, S. 1951. A stochastic approximation method. The Annals of Mathematical Statistics , 400– 407.

Saito, Y .; Morishita, G.; and Yasui, S. 2020. Dual Learning Algorithm for Delayed Conversions. In SIGIR, 1849–1852.

Song, W.; Shi, C.; Xiao, Z.; Duan, Z.; Xu, Y .; Zhang, M.; and Tang, J. 2019. AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks. In CIKM, 1161–1170.

Wang, H.; Wu, Z.; and He, J. 2024. FairIF: Boosting Fairness in Deep Learning via Influence Functions with Validation Set Sensitive Attributes. In WSDM, 721–730.

Wang, R.; Fu, B.; Fu, G.; and Wang, M. 2017. Deep & cross network for ad click predictions. In Proceedings of the ADKDD’17, 1–7.

Wang, R.; Shivanna, R.; Cheng, D. Z.; Jain, S.; Lin, D.; Hong, L.; and Chi, E. H. 2021. DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems. In WWW, 1785–1797.

Wang, Y .; Sun, P.; Zhang, M.; Jia, Q.; Li, J.; and Ma, S. 2023. Unbiased Delayed Feedback Label Correction for Conversion Rate Prediction. In KDD, 2456–2466.

Wu, J.; Yang, Y .; Qian, Y .; Sui, Y .; Wang, X.; and He, X. 2023. GIF: A General Graph Unlearning Strategy via Influence Function. In WWW, 651–661.

Yang, J.; Li, X.; Han, S.; Zhuang, T.; Zhan, D.; Zeng, X.; and Tong, B. 2021. Capturing Delayed Feedback in Conversion Rate Prediction via Elapsed-Time Sampling. In AAAI, 4582–4589.

Yasui, S.; and Kato, M. 2022. Learning Classifiers under Delayed Feedback with a Time Window Assumption. In KDD, 2286–2295.

Yasui, S.; Morishita, G.; Fujita, K.; and Shibata, M. 2020. A Feedback Shift Correction in Predicting Conversion Rates under Delayed Feedback. In WWW, 2740–2746.

Yoshikawa, Y .; and Imai, Y . 2018. A Nonparametric Delayed Feedback Model for Conversion Rate Prediction. CoRR, abs/1802.00255.

Yu, J.; Zhu, H.; Chang, C.; Feng, X.; Yuan, B.; He, X.; and Dong, Z. 2020. Influence Function for Unbiased Recommendation. In SIGIR, 1929–1932.

Zhang, Y .; Hu, Z.; Bai, Y .; Feng, F.; Wu, J.; Wang, Q.; and He, X. 2023. Recommendation Unlearning via Influence Function. CoRR, abs/2307.02147.
