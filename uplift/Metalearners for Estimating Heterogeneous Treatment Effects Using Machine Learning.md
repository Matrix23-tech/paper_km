# 用机器学习元学习器估计异质性处理效应

*Meta-learners for Estimating Heterogeneous Treatment Effects using Machine Learning*

**Sören R. Künzel**ᵃ · **Jasjeet S. Sekhon**ᵃ˒ᵇ · **Peter J. Bickel**ᵃ · **Bin Yu**ᵃ˒ᶜ

ᵃ 加州大学伯克利分校统计系，美国加州伯克利 94720  
ᵇ 加州大学伯克利分校政治学系，美国加州伯克利 94720  
ᶜ 加州大学伯克利分校电气工程与计算机科学系，美国加州伯克利 94720

PDF 首页日期为 2019 年 4 月 25 日。[本地原文 PDF](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning.pdf) · [arXiv:1706.03461v6](https://arxiv.org/abs/1706.03461v6) · [PNAS 期刊版](https://doi.org/10.1073/pnas.1804597116)

## 摘要

在实验研究和观察性研究中，估计和分析异质性处理效应日益受到关注。本文介绍若干元算法，它们可以利用机器学习和统计中的任意监督学习或回归方法来估计条件平均处理效应（CATE）函数。元算法以随机森林（RF）、贝叶斯加性回归树（BART）或神经网络等基础算法为组件，估计这些算法本来不直接估计的 CATE。我们提出一种新的元算法 X-learner。当一个组的样本量远大于另一组时，可以证明它具有较高的估计效率，并能利用 CATE 函数的结构。例如，如果 CATE 是线性的，而处理组和对照组的响应函数是 Lipschitz 连续的，在一定正则条件下，X-learner 仍能达到参数速率。接着，我们介绍用 RF 和 BART 作为基学习器的 X-learner。在广泛的模拟中，X-learner 表现良好，但没有一种元学习器在所有场景中都最优。我们利用政治学领域的两个说服干预田野实验，展示如何用 X-learner 有针对性地实施处理，以及如何帮助理解作用机制。我们也提供了实现这些方法的软件包。

## 引言

随着包含个人及其行为的细粒度信息的大型数据集出现，研究者、企业和政策制定者越来越关心处理效应如何随个人和场景变化。他们希望获得随机实验与观察性研究中的平均处理效应（ATE）以外的信息。因此，人们常估计条件平均处理效应（CATE），以个性化地实施处理，并更好地理解因果机制。我们引入一种称为 X-learner 的新估计量，在统一的元学习器框架内刻画它和许多其他 CATE 估计量。我们通过广泛的模拟、理论和政治学领域两个随机田野实验的数据比较各方法。

在第一个随机实验中，我们估计邮寄材料对投票率的影响（1）。在第二个实验中，我们衡量上门交谈对针对性别不符合传统规范者的偏见有何影响（2）。两个实验的处理效应都显示出变化，我们通过估计 CATE 量化这种异质性。所得结果帮助我们理解背后的机制，也使干预能够更有针对性。

为了估计 CATE，我们借助已经在许多场景中成功应用的统计与机器学习回归或监督学习方法。具体而言，我们研究二元处理下估计 CATE 的元算法，也称元学习器。它们把 CATE 估计分解成若干回归子问题，每个子问题都可用任意回归或监督学习方法求解。

估计异质性处理效应的常见元算法包含两步。第一步用基学习器在对照组和处理组分别估计结果的条件期望。第二步取两项估计之差。已有工作分析过使用线性回归（3）或树方法（4）作为基学习器的做法。用树实现时，这种方法被称为双树估计量。因此，我们将分别估计响应函数的一般机制称为 T-learner，其中 T 取自「two」。

与 T-learner 密切相关的一种思路是把全部特征和处理指示变量一起输入一个结果模型，处理指示变量与其他特征地位相同。预测一个单位的 CATE 时，保持其余特征固定，把处理指示变量由对照改为处理，取两个预测结果之差。已有工作研究过用 BART（5、6）和回归树（4）作为基学习器的这种做法。我们称它为 S-learner，因为只使用一个估计量（single estimator）。

估计处理效应异质性的方法也包括元算法以外的途径。例如，一些研究通过估计有意义的子组内的平均处理效应来分析异质性（7），另一个例子是因果森林（8）。因果森林以随机森林为基础，可以在模拟中与使用 RF 的元学习器比较。两者表现相近，而采用其他基学习器的元学习器也可能明显优于因果森林。

本文的主要贡献是引入 X-learner。它在 T-learner 的基础上，以类似字母 X 的方式利用训练集中的各条观测。假设可以直接观察个体处理效应，便可对协变量回归这些效应，以估计 CATE 函数。若掌握关于 CATE 结构的知识，例如线性、稀疏性或平滑性，可以选择适合 CATE 的特定回归估计量，或使用能学习这些结构的自适应估计量。实际中，每个单位在处理与对照下的结果只能观察到一个，因此个体处理效应不可直接观察。X-learner 用已观察的结果估计未观察到的个体处理效应，再像它们已被观测到一样进行第二步估计。

X-learner 相比其他 CATE 估计量有两个主要优点。第一，在一定条件下，它可以适应 CATE 的稀疏性、平滑性等结构。由于 CATE 往往为零或近似线性（9、10），这尤其有用。第二，一个组通常是对照组，且样本量远大于另一组时，它尤其有效。行政机构、电子病历系统和线上平台所收集的数据，使得某些场景下的对照结果和协变量较易获得。我们的第一个例子就是如此，美国地方选举管理机构为所有登记者记录是否投票。

下文先形式化介绍元学习器，并说明当 CATE 比结果响应函数更平滑、或者两组样本量不相等时，X-learner 为什么可能有出色表现。之后汇报广泛的模拟结果，给出应用建议，并讨论各种元学习器的收敛速率。最后，用多种元算法分析两个田野实验，展示 X-learner 如何在观测数量较少时发现有用的异质性。

## 框架与定义

我们采用 Neyman–Rubin 潜在结果框架（11、12），假定训练数据来自超总体或分布 $\mathcal P$ 的 $N$ 个独立抽样单位。即 $(Y_i(0),Y_i(1),X_i,W_i)\sim\mathcal P$。其中 $X_i\in\mathbb R^d$ 是 $d$ 维协变量向量，$W_i\in\{0,1\}$ 表示处理指派，$Y_i(0)\in\mathbb R$ 是对照下的潜在结果，$Y_i(1)$ 是处理下的潜在结果。平均处理效应定义为

$$
\mathrm{ATE}:=\mathbb E[Y(1)-Y(0)].
$$

记对照响应为 $\mu_0(x):=\mathbb E[Y(0)\mid X=x]$，处理响应为 $\mu_1(x):=\mathbb E[Y(1)\mid X=x]$。我们用如下方式表示 $\mathcal P$。

$$
\begin{aligned}
X&\sim\Lambda,\\
W&\sim\operatorname{Bern}(e(X)),\\
Y(0)&=\mu_0(X)+\varepsilon(0),\\
Y(1)&=\mu_1(X)+\varepsilon(1).
\end{aligned}
\tag{1}
$$

其中 $\Lambda$ 是 $X$ 的边缘分布，$\varepsilon(0)$、$\varepsilon(1)$ 是均值为零且与 $X$ 和 $W$ 独立的随机变量，$e(x)=\mathbb P(W=1\mid X=x)$ 为倾向得分。

因果推断的基本问题是，对每个训练单位，只能观察对照下的潜在结果（$W_i=0$）或处理下的潜在结果（$W_i=1$）中的一个。因此记观测数据为 $\mathcal D=(Y_i,X_i,W_i)_{1\le i\le N}$，其中 $Y_i=Y_i(W_i)$。$\mathcal D$ 的分布由 $\mathcal P$ 确定。所有单位都进入同一组的概率很小，但可能非零。为避免这一问题，我们在给定处理单位数的条件下分析不同估计量。对固定的 $0<n<N$，以 $\sum_{i=1}^N W_i=n$ 为条件，这样可以用处理数 $n$、对照数 $m=N-n$ 表示估计量的表现。

对于协变量为 $x_i$ 的新单位 $i$，为了决定是否实施处理，我们希望估计其个体处理效应（ITE）$D_i:=Y_i(1)-Y_i(0)$。但任何单位的 $D_i$ 都不能直接观测。若没有较强的额外假设，$D_i$ 无法识别，因为可以构造观测数据分布相同而 $D_i$ 不同的数据生成过程（例 1）。我们转而估计 CATE 函数

$$
\tau(x):=\mathbb E[D\mid X=x]=\mathbb E[Y(1)-Y(0)\mid X=x].
$$

就均方误差（MSE）而言，CATE 的最优估计量也能使 ITE 的估计误差最小。设 $\widehat\tau_i$ 是 $D_i$ 的估计量，将 $x_i$ 处的 MSE 分解为

$$
\begin{aligned}
&\mathbb E[(D_i-\widehat\tau_i)^2\mid X_i=x_i]\\
&\quad=\mathbb E[(D_i-\tau(x_i))^2\mid X_i=x_i]
+\mathbb E[(\tau(x_i)-\widehat\tau_i)^2].
\end{aligned}
\tag{2}
$$

右侧第一项不受估计量影响，因此使单位 $i$ 的 ITE 均方误差最小的估计量，也使 $x_i$ 处 CATE 的均方误差最小。本文关注在估计 CATE 时具有较小期望均方误差（EMSE）的估计量。

$$
\operatorname{EMSE}(\mathcal P,\widehat\tau)
=\mathbb E[(\tau(\mathcal X)-\widehat\tau(\mathcal X))^2].
$$

这里的期望同时对 $\widehat\tau$ 和 $\mathcal X\sim\Lambda$ 计算，且 $\mathcal X$ 独立于 $\widehat\tau$。

为了能估计 $\tau$，我们假定不存在隐含混杂因素（13）。

**条件 1（可忽略性）。** $(\varepsilon(0),\varepsilon(1))\perp W\mid X$。

仅凭该假设仍不足以识别 CATE。为了在 $X$ 的支持集上获得可识别性，通常还要求倾向得分远离 0 和 1。

**条件 2（重叠性）。** 存在 $e_{\min}$ 和 $e_{\max}$，对 $X$ 支持集中的所有 $x$，有 $0<e_{\min}<e(x)<e_{\max}<1$。

## 元算法

CATE 元算法又称元学习器，形式上是把监督学习或回归估计量（基学习器）按某种方式组合起来，同时允许各个基学习器采取任意形式。因此，元算法可以在 CATE 估计的不同子问题中灵活利用各类先验信息。基学习器可以针对数据类型选择，也可以直接利用现有的数据分析流程。

我们先回顾 S-learner 和 T-learner，再提出 X-learner。新方法可以利用不均衡设计，即对照组或处理组远大于另一组，也能利用 CATE 已有的平滑性、稀疏性等结构。基学习器和数据特征、底层模型匹配良好时，这种灵活性才有益。

**T-learner。** 先使用对照组观测 $\{(X_i,Y_i)\colon W_i=0\}$，用任意监督学习或回归方法估计对照响应 $\mu_0(x)=\mathbb E[Y(0)\mid X=x]$，得到 $\widehat\mu_0$。再用处理组观测估计 $\mu_1(x)=\mathbb E[Y(1)\mid X=x]$，得到 $\widehat\mu_1$，可以选择不同的基学习器。因此 T-learner 为

$$
\widehat\tau_T(x)=\widehat\mu_1(x)-\widehat\mu_0(x).
\tag{3}
$$

伪代码见算法 1。

**S-learner。** 将处理指示变量和其他特征等同看待。在全体数据上用任意监督学习或回归算法估计合并响应函数 $\mu(x,w):=\mathbb E[Y_{\mathrm{obs}}\mid X=x,W=w]$，记为 $\widehat\mu$。CATE 估计量为

$$
\widehat\tau_S(x)=\widehat\mu(x,1)-\widehat\mu(x,0).
\tag{4}
$$

伪代码见算法 2。文献中还有其他元算法，限于篇幅，本文不再展开。例如，可以变换结果变量，从而用任意回归直接估计 CATE（算法 4）（4、14、15）。它在我们的模拟中表现较差，但在其他设置下仍可能有效。

### X-learner

我们提出 X-learner，并用示例说明动机。它的基本做法分三个阶段。

1. **估计两组响应。** 使用任意监督学习或回归算法，分别估计以下响应函数，记为 $\widehat\mu_0,\widehat\mu_1$。所用算法称为第一阶段基学习器。

$$
\mu_0(x)=\mathbb E[Y(0)\mid X=x],
\tag{5}
$$

$$
\mu_1(x)=\mathbb E[Y(1)\mid X=x].
\tag{6}
$$

2. **填补个体处理效应并拟合。** 用对照结果估计量填补处理组单位的反事实，用处理结果估计量填补对照组单位的反事实，再按处理减对照的方向构造填补处理效应。

$$
\widetilde D_i^1:=Y_i^1-\widehat\mu_0(X_i^1),
\tag{7}
$$

$$
\widetilde D_i^0:=\widehat\mu_1(X_i^0)-Y_i^0.
\tag{8}
$$

若 $\widehat\mu_0=\mu_0$ 且 $\widehat\mu_1=\mu_1$，则 $\tau(x)=\mathbb E[\widetilde D^1\mid X=x]=\mathbb E[\widetilde D^0\mid X=x]$。取填补效应作为响应变量，然后分别在处理组、对照组用任意监督学习或回归方法拟合，得到 $\widehat\tau_1(x)$ 和 $\widehat\tau_0(x)$。所用方法称为第二阶段基学习器。

3. **合并两项效应估计。** 用取值在 $[0,1]$ 的权重函数 $g$，对第二阶段的两个估计量加权平均。

$$
\widehat\tau(x)=g(x)\widehat\tau_0(x)+(1-g(x))\widehat\tau_1(x).
\tag{9}
$$

伪代码见算法 3。

**注 1。** $\widehat\tau_0$ 和 $\widehat\tau_1$ 都是 $\tau$ 的估计量，选择 $g$ 的目的是将二者组合成更好的 $\widehat\tau$。根据经验，用倾向得分的估计值作为 $g$，即 $g=\widehat e$，通常是合适的。当处理组人数相对于对照组非常多或非常少时，也可以分别取 $g=1$ 或 $g=0$。对一些估计量，甚至可以估计 $\widehat\tau_1$ 与 $\widehat\tau_0$ 的协方差矩阵，再选择使 $\widehat\tau$ 方差最小的 $g$。

![图 1 不均衡设计下 X-learner 的直观示例](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-01.png)

**图 1.** 不均衡设计下 X-learner 的直观原理。（a）观测结果和第一阶段基学习器。（b）填补处理效应和第二阶段基学习器。（c）个体处理效应和 CATE 估计量。

### 元学习器的直观原理

X-learner 可以用对照组的信息改善处理组的估计，反过来也一样。以下用一个简单例子说明。假设想研究某个处理，并将 CATE 估计为一个协变量 $x$ 的函数，但处理组的观测很少，对照组的观测很多。随着行政数据和线上数据源扩大，这种情况愈加常见，对照样本往往比处理样本丰富。图 1（a）用圆点表示处理组结果，用叉号表示对照组结果。在这个例子中，真实 CATE 处处等于 1。

先只看处理组结果。估计 $\mu_1(x)=\mathbb E[Y(1)\mid X=x]$ 时，只有 10 条数据，需注意过拟合。我们可能用线性模型 $\widehat\mu_1(x)$（虚线）。对照组中，$x\in[0,0.5]$ 的观测似乎不同，因此用在 0 和 0.5 处跳跃的分段线性函数（实线）拟合 $\mu_0(x)=\mathbb E[Y(0)\mid X=x]$。这个函数相对复杂，但因为观测多，一般无需为此担心过拟合。

T-learner 于是用 $\widehat\tau_T(x)=\widehat\mu_1(x)-\widehat\mu_0(x)$，即图 1（c）的实线。这个函数在 0 和 0.5 处有跳跃，而真实 $\tau(x)$ 为常数。问题在于，只有 10 条处理组观测，却得估计一个复杂的 CATE。

我们在选择处理组模型时合理地避免了过拟合，也找到了适用于处理响应函数的估计量，结果却选择了一个较复杂的 CATE 估计量。若只看处理组，在 0 和 0.5 处设置跳跃的分段线性模型欠妥。把对照组也纳入考虑时，这样的模型就成为自然选择。因此，需要改变拟合 $\widehat\mu_1$ 与 $\widehat\mu_0$ 的目标，使两项之差能较好估计 $\tau$。

X-learner 恰好能利用 CATE 的结构，高效使用不均衡的设计。它的第一阶段与 T-learner 相同。第二阶段，从观测处理结果中减去估计对照结果，再从估计处理结果中减去观测对照结果，分别得到 $\widetilde D_i^1=Y_i^1-\widehat\mu_0(X_i^1)$ 和 $\widetilde D_i^0=\widehat\mu_1(X_i^0)-Y_i^0$。$Y_i^0,Y_i^1$ 分别是对照组和处理组中第 $i$ 条观测结果，$X_i^0,X_i^1$ 是对应特征向量，图 1（b）展示了 $\widetilde D$。

若用简单函数估计 $\tau_1(x)=\mathbb E[\widetilde D^1\mid X^1=x]$，这里选择线性函数，相当于拟合一个与 $\widehat\mu_0$ 形状相似的 $\mu_1(x)=\mathbb E[Y^1\mid X^1=x]$ 模型。由于 $\mu_1$ 模型相对较差，$\widetilde D^0$（图 1（b）的红色叉号）往往偏离真实的常数 $\tau(x)=1$，因此对 $\tau_0(x)=\mathbb E[\widetilde D^0\mid X=x]$ 的拟合也较差。最终按式（9）合并。取 $g(x)=\widehat e(x)$ 时，由于对照组观测多得多，$\widehat e(x)$ 较小，$\widehat\tau$ 就会接近 $\widehat\tau_1(x)$。图 1（c）同时展示 T-learner 与 X-learner。

不先确定基学习器，就难以判断 S-learner 在这个例子中的一般行为。用 RF 时，模拟中 97.5% 的树在根节点按处理指示变量切分，因为处理指派对结果 $Y$ 有很强的预测能力（亦见图 14）。一旦这样切分，S-learner 和 T-learner 的做法相同，二者表现也相近，都较差。

## 模拟结果

我们开展广泛的模拟研究，比较不同的元学习器。这里概述发现，说明 S、T 和 X 各自的优势与弱点，详情放在补充材料。对于理论结果未覆盖的模型类，模拟是理解各方法表现的重要途径。

模拟涵盖多种情形，既包括 S-learner 或 T-learner 预计表现最佳的条件，也包括以往研究者提出的设置（8）。其中有全部单位处理效应均为零、合并两组有益的情形，也有两组响应函数完全不同、合并有害的情形。我们考察有无混杂<sup><a id="f1r" href="#f1">1</a></sup>、样本量均等和不均等的设计。本节模拟都用合成数据，详见附录 A。讨论应用时另给出基于真实数据构造的模拟。

我们分别用 RF 与 BART 作为基学习器比较 S、T 和 X。R 包 hte（16）实现了一种诚实随机森林（honest RF）。给定观测特征时，树结构与叶节点预测独立。这种 RF 在理论上较易分析，在有噪声的情形中表现良好，也更适于推断（8、17）。BART 则使用 dbarts（18）的实现。

比较多个基学习器能说明两件事。关于 S、T 和 X 的结论不会仅限于某一种基学习器，而基学习器的选择也可能极大地影响估计精度。这是元学习器的一项重要优势，因为可以借助领域知识选择适当的基学习器。例如，模拟 2 和 4 的响应函数在全局是线性的，在这种情况下，或者数据集较小时，具有全局性特点的 BART 优势明显。如果没有全局结构，或者数据量很大，RF 等更局部的估计器似乎有优势（模拟 3、5）。

元学习器的选择也有很大影响，每种方法都有表现最佳的场景。S-learner 将处理指示变量视为普通预测变量。对于 K 近邻等基学习器，这样做未必合理，但对其他算法可以有效。由于处理指示变量没有特殊地位，Lasso 和 RF 等算法可能通过不选中它或不在其上分裂来完全忽略处理指派。当 CATE 在许多区域为零时，这有益（模拟 4、5），但正如第二个数据例子所示，S-learner 可能向零偏移。

T-learner 分开使用处理组和对照组。当处理效应简单时，这可能是不利的，因为更难利用两组响应函数共有的模式（例如模拟 4）。如果处理效应很复杂，且 $\mu_0,\mu_1$ 没有共同趋势，T-learner 尤其有效（模拟 2、3）。

当 CATE 具有可利用的结构，或一组远大于另一组时，X-learner 表现尤其好（模拟 1、3）。CATE 为零时，通常不如 S-learner，但明显优于 T-learner（模拟 4、5、6）。CATE 很复杂时，它优于 S-learner，有时甚至优于 T-learner（模拟 2、3）。据此，作者给出的经验做法是，除非有充分理由认为 CATE 在大部分区域为零，否则小数据集可用搭配 BART 的 X-learner，大数据集可用搭配 RF 的 X-learner。下文再用理论结果、真实数据和依数据构造的模拟来支持这些判断。

## 收敛速率比较

本节给出可以证明 X-learner 在逐点估计速率上优于 T-learner 的条件。这些结果将何时适用 X-learner 的直觉形式化。它们支持如下判断，当一组远大于另一组，或者 CATE 比两个响应函数更简单时，X-learner 有机会取得优势。

先回顾非参数回归的极小极大理论（19–21、23）。在标准回归问题中，观测到分布 $\mathcal P$ 生成的 $N$ 个独立同分布样本 $(X_i,Y_i)$，全体样本属于 $\mathbb R^{d\times N}\times\mathbb R^N$。目标是估计给定特征 $x$ 的条件期望 $\mu(x)=\mathbb E[Y\mid X=x]$。估计量 $\widehat\mu_N$ 的误差用 $\operatorname{EMSE}(\mathcal P,\widehat\mu_N)=\mathbb E[(\widehat\mu_N(\mathcal X)-\mu(\mathcal X))^2]$ 度量。

固定 $\mathcal P$ 时，总有 EMSE 很小的估计量，例如令 $\widehat\mu_N\equiv\mu$ 可使误差为零。但 $\mathcal P$ 以及 $\mu$ 都未知。通常希望找到一个估计量，在一组相关分布上有较小 EMSE。分布类若能体现领域知识或先验信息，便与问题相关。一个常见的处理方式是采用极小极大准则，分析估计量在分布族 $\mathcal F$ 上的最坏表现（22）。目标是使该估计量在分布族中所有分布下都具有较小的 EMSE。

例如，令 $\mathcal F_0$ 为满足 $X\sim\operatorname{Unif}[0,1]$、$Y=\beta X+\varepsilon$、$\varepsilon\sim\mathcal N(0,1)$、$\beta\in\mathbb R$ 的分布族。已知 OLS 可达最优的参数速率，即存在常数 $C\in\mathbb R$，对所有 $\mathcal P\in\mathcal F_0$ 有 $\operatorname{EMSE}(\mathcal P,\widehat\mu_N^{\mathrm{OLS}})\le CN^{-1}$。

若 $\mathcal F_1$ 包括满足 $X\sim\operatorname{Unif}[0,1]$、$Y\sim\mu(X)+\varepsilon$，且 $\mu$ 为 Lipschitz 常数有上界的 Lipschitz 连续函数的所有分布，就没有估计量可以在 $\mathcal F_1$ 上一致达到参数速率。最快只能达到 $N^{-2/3}$，即存在常数 $C'$ 满足

$$
\liminf_{N\to\infty}\inf_{\widehat\mu_N}\sup_{\mathcal P\in\mathcal F_1}
\frac{\operatorname{EMSE}(\mathcal P,\widehat\mu_N)}{N^{-2/3}}>C'>0.
$$

Nadaraya–Watson 和 K 近邻估计等方法可以达到这个最优速率（21、23）。能够在一个分布族 $\mathcal F$ 上一致达到的最快收敛速率，取决于数据生成分布所在的分布族。以下定义能够达到指定收敛速率的分布族集合。

**定义 1（极小极大速率有界的分布族）。** 对 $a\in(0,1]$，定义 $S(a)$ 为极小极大速率至多为 $N^{-a}$ 的所有分布族 $\mathcal F$ 的集合。对任何 $\mathcal F\in S(a)$，都存在估计量 $\widehat\mu$ 和常数 $C$，使所有 $N\ge1$ 满足 $\sup_{\mathcal P\in\mathcal F}\operatorname{EMSE}(\mathcal P,\widehat\mu_N)\le CN^{-a}$。此前两个例子给出 $\mathcal F_0\in S(1)$ 和 $\mathcal F_1\in S(2/3)$。

现实中，我们通常不知道真实的数据生成过程是否属于某个合理的分布族，因此 EMSE 的极小极大速率难以直接用于实务选择。但它仍是少数可以比较不同非参数估计量的理论工具之一。如果对一个大的分布类，$\widehat\mu_A$ 的最坏 EMSE 小于 $\widehat\mu_B$ 的最坏 EMSE，可能会倾向使用前者。如果某估计量在领域知识提示可能相关的分布族上误差较大，它在真实数据中的误差也可能较大。

### CATE 估计的含义

现在对 CATE 估计应用极小极大准则。回顾超总体中的随机变量 $(Y(0),Y(1),X,W)$ 服从 $\mathcal P$。我们观察 $n$ 个处理单位与 $m$ 个对照单位，希望找到 EMSE 较小的 $\widehat\tau_{mn}$，即使 $\operatorname{EMSE}(\mathcal P,\widehat\tau_{mn})=\mathbb E[(\tau(\mathcal X)-\widehat\tau_{mn}(\mathcal X))^2]$ 较小。与回归类似，可以分析 $\mathcal P$ 在特定分布族中的表现。接下来介绍一类分布族，在其中可以证明某些 X-learner 估计量的 EMSE 比 T-learner 更小。

**定义 2（具有指定速率的超总体）。** 回顾式（1）的一般刻画。对 $a_\mu,a_\tau\in(0,1]$，定义 $S(a_\mu,a_\tau)$ 为满足下列条件的 $(Y(0),Y(1),X,W)$ 分布族的集合。

1. 可忽略性成立。
2. 在 $W=0$ 条件下，$(X,Y(0))$ 的分布属于某个 $\mathcal F_0\in S(a_\mu)$。
3. 在 $W=1$ 条件下，$(X,Y(1))$ 的分布属于某个 $\mathcal F_1\in S(a_\mu)$。
4. 在 $W=0$ 条件下，$(X,\mu_1(X)-Y(0))$ 的分布属于某个 $\mathcal F_{\tau0}\in S(a_\tau)$。
5. 在 $W=1$ 条件下，$(X,Y(1)-\mu_0(X))$ 的分布属于某个 $\mathcal F_{\tau1}\in S(a_\tau)$。

$S(2/3,1)$ 中的简单例子是所有满足下列条件的分布：$X\sim\operatorname{Unif}[0,1]$、$W\sim\operatorname{Bern}(1/2)$、$\mu_0$ 为任意 Lipschitz 连续函数、$\tau$ 为线性函数，且 $\varepsilon(0),\varepsilon(1)\sim\mathcal N(0,1)$。

T-learner 与 X-learner 的区别在于，T-learner 分别估计响应函数，因而不能利用 CATE 可能具有的平滑性。这给出如下定理。

**定理 1（T-learner 的极小极大速率）。** 对于 $S(a_\mu,a_\tau)$ 中的分布族，可以选择基学习器，使相应 T-learner 估计 CATE 的速率为 $O(m^{-a_\mu}+n^{-a_\mu})$。一般而言，不能期待更快的速率。

另一方面，X-learner 可以看作估计量 $\widehat\tau_0$ 与 $\widehat\tau_1$ 的加权平均（式（9））。暂以 $\widehat\tau_1$ 为例。其组成包括对照响应的估计量，误差速率的指数为 $a_\mu$，以及对填补效应的估计，直观上其指数可为 $a_\tau$。因此提出以下猜想。

**猜想 1（X-learner 的极小极大速率）。** 在 $S(a_\mu,a_\tau)$ 的某些附加条件下，存在基学习器，使 X-learner 的 $\widehat\tau_0,\widehat\tau_1$ 分别达到 $O(m^{-a_\tau}+n^{-a_\mu})$ 和 $O(m^{-a_\mu}+n^{-a_\tau})$ 的速率。

完整而令人满意地陈述 $\mathcal P$ 所需的附加条件很困难。我们因此讨论两个具体情形，同时认为猜想可能更广泛成立。第一种见定理 2，是 CATE 线性的情形。此时 $a_\tau=1$，可达到关于 $n$ 的参数速率。当对照数 $m$ 很大时，这尤其重要。附录 I.3 讨论另一端，即对 CATE 不加结构假设的情形。两组信息无法用于推断彼此的响应，T-learner 在某种意义上是最好的策略，可以达到极小极大最优速率 $O(m^{-a_\mu}+n^{-a_\mu})$。例如，当响应函数为 Lipschitz 连续时，我们证明 X-learner 可以达到同一速率，也具有极小极大最优性。

附录 A 进一步模拟用 RF 和 BART 实现的不同元学习器。没有一种学习器始终最好，但在这些模拟场景里 X-learner 从未表现最差，且在组间样本量严重不均衡、或 CATE 满足一定正则条件时尤其有效。

### CATE 的平滑性条件

理论上 $a_\tau$ 可以和 $a_\mu$ 接近，但真实数据的经验表明 $a_\tau$ 往往更大，亦即处理效应比潜在结果更容易估计。考虑一个满足 $a_\tau>a_\mu$ 的分布族 $\mathcal F\in S(a_\mu,a_\tau)$。T-learner 把 CATE 估计分成分别估计 $\mu_0$ 和 $\mu_1$ 的两个子问题。合适的基学习器可以实现指数为 $a_\mu$ 的极小极大最优速率。

$$
\begin{aligned}
\sup_{\mathcal P_0\in\mathcal F_0}\operatorname{EMSE}(\mathcal P_0,\widehat\mu_0^m)
&\le Cm^{-a_\mu},\\
\sup_{\mathcal P_1\in\mathcal F_1}\operatorname{EMSE}(\mathcal P_1,\widehat\mu_1^n)
&\le Cn^{-a_\mu}.
\end{aligned}
\tag{10}
$$

其中 $C$ 为常数。由此得到估计 $\tau$ 的速率。

$$
\begin{aligned}
\sup_{\mathcal P\in\mathcal F}\operatorname{EMSE}(\mathcal P,\widehat\tau_{nm}^T)
&\le 2\sup_{\mathcal P_0\in\mathcal F_0}\operatorname{EMSE}(\mathcal P_0,\widehat\mu_0^m)
+2\sup_{\mathcal P_1\in\mathcal F_1}\operatorname{EMSE}(\mathcal P_1,\widehat\mu_1^n)\\
&=2C(m^{-a_\mu}+n^{-a_\mu}).
\end{aligned}
$$

对于属于 T-learner 的估计策略，一般不能期待更快。式（10）的两个子问题完全独立，处理组无法帮助了解对照响应，对照组也无法帮助了解处理响应。

在一些情况下，对照数远大于处理数，即 $m\gg n$。例如，测试新干预时，大量既往未处理观测可以充当对照。此时 T-learner 的误差界由处理组回归主导。原文写为

$$
\sup_{\mathcal P\in\mathcal F}\operatorname{EMSE}(\mathcal P,\widehat\tau^T_{nm})
=\sup_{\mathcal P_1\in\mathcal F_1}\operatorname{EMSE}(\mathcal P_1,\widehat\mu_1^n)
\le Cn^{-a_\mu}.
\tag{11}
$$

> **译注**　式（11）的等号沿用原文。此处讨论 $m\gg n$ 时误差界的主导项，不能直接把有限 $m$ 时两种风险视为恒等。

误差仍未达到以 $a_\tau$ 为指数的快速度。X-learner 则可能做到。设对照样本足够多，几乎可以完美估计 $\mu_0$，且在式（9）取 $g=0$。第一阶段误差可忽略，处理组填补效应满足 $D_i^1=\tau(X_i(1))+\varepsilon_i$。根据定义 2 的第 5 条，可以用达到所需速率的估计量估计 $\mathbb E[D^1\mid X=x]$，得到 $\sup_{\mathcal P\in\mathcal F}\operatorname{EMSE}(\mathcal P,\widehat\tau^X_{nm})\le Cn^{-a_\tau}$。当 $a_\tau>a_\mu$ 时，这相对于式（11）是显著改进，说明 X-learner 能利用处理效应的结构。不过，即使 $m$ 很大，也不能假定 $\mu_0$ 的估计完全准确。下面的定理针对线性 $\tau$ 严格处理第一阶段估计误差，并允许响应函数以任一非参数速率估计。

**定理 2。** 设从满足式（1）的独立同分布超总体 $(Y(0),Y(1),X,W)$ 观测到 $m$ 个对照单位和 $n$ 个处理单位，并满足：

- **A1** 给定 $X$，误差项 $\varepsilon_i$ 相互独立，且 $\mathbb E[\varepsilon_i\mid X=x]=0$、$\operatorname{Var}(\varepsilon_i\mid X=x)\le\sigma^2$。
- **A2** $X$ 的二阶矩有限，即 $\mathbb E[\|X\|_2^2]\le C_X$。
- **A3** 可忽略性成立。
- **A4** 存在估计量 $\widehat\mu_0^m$ 和 $a>0$，使 $\operatorname{EMSE}(\mathcal P,\widehat\mu_0^m)=\mathbb E[(\mu_0(X)-\widehat\mu_0^m(X))^2]\le C_0m^{-a}$。
- **A5** 处理效应是参数线性的，$\tau(x)=x^\top\beta$，其中 $\beta\in\mathbb R^d$。
- **A6** 处理组 $X^1$ 的样本协方差矩阵条件良好，即存在 $n_0$，使

$$
\sup_{n>n_0}\gamma_{\min}^{-1}(\widehat\Sigma_n)\le C_\Sigma.
\tag{12}
$$

则第一阶段使用 $\widehat\mu_0^m$、第二阶段使用 OLS、$g\equiv0$ 的 X-learner，对所有 $n>n_0$ 都有

$$
\operatorname{EMSE}(\mathcal P,\widehat\tau_{mn})
=\mathbb E[\|\tau(X)-\widehat\tau_{mn}(X)\|^2]
\le C(m^{-a}+n^{-1}),
$$

其中 $C=\max(C_0,\sigma^2d)C_XC_\Sigma$。特别地，若对照数足够大，例如 $m\ge c_3n^{1/a}$，X-learner 就能达到关于 $n$ 的参数速率。原文写为 $\operatorname{EMSE}(\mathcal P,\widehat\tau_{mn})\le(1+c_3)Cn^{-1}$。对称地，处理组远大于对照组时有类似结果。逐点 MSE 也有相应结论，见定理 4。

> **译注**　按上界直接代入 $m\ge c_3n^{1/a}$，所得常数因子为 $1+c_3^{-a}$。正文保留原文写法。固定 $c_3>0$ 时，关于 $n$ 的 $O(n^{-1})$ 阶结论相同。

## 应用

我们考察两个数据实例。第一个是大规模的动员投票（Get-Out-The-Vote，GOTV）实验，考察能否通过社会压力提高美国选举的投票率（1）。第二个是在迈阿密进行的实验，研究上门宣传能否持久减少对跨性别者的偏见（2）。在两个例子里，原作者使用未经基函数扩展的简单线性模型，未找到异质性证据。后续研究者与政策制定者十分关注可以让干预更有针对性的异质性。由于在这些应用中取得有用的置信区间很重要，我们使用自己实现的诚实随机森林（16）。置信区间通过 Bootstrap （算法 6）获得。我们评估过若干种 Bootstrap 方案，结果都很相似。对为何使用该方法的详细说明见补充材料第 3 节，即附录 C。

### 社会压力与投票率

Gerber 等人的大型田野实验显示，登记选民收到一封承诺向邻居公布其投票记录的信件后，投票率明显提高（1）。在美国，是否登记以及过去是否参加投票属于公开记录，但投票选择属于隐私。这项实验在学术文献与政治实践中都很有影响。重新分析时，我们关注两个条件：191,243 人被分入对照组，38,218 人被分入「邻居」处理组，两组样本量并不相等。

实验在密歇根州 2006 年 8 月初选前开展。初选是全州性的，选票包括多种公职与提案。作者在登记选民所在家庭层面随机指派是否收信，随后观察每个人是否参加了初选。「邻居」信件以「履行你的公民义务——去投票！」开头，随后列出家庭成员及附近居民的投票记录，并告知读者，初选后「我们打算寄出一份更新后的表格」。

研究的七个关键个体协变量多为离散变量，包括性别、年龄，以及是否参加 2000、2002、2004 年初选和 2000、2002 年大选。样本只包括参加过 2004 年大选的选民。关注的结果是 2006 年初选投票与否，是一个指示变量。由于无法观测是否遵从干预，所有估计都是意向处理（ITT）效应，该效应由随机化识别。原作者估计平均处理效应为 0.081，标准误为 0.003。一封简单信件就能使投票率提高 8.1 个百分点，效应幅度可观，尤其考虑到许多受分配的选民可能没有看到信件。

图 2 用 X–RF 估计处理效应，并按过往参加选举的次数分组。上图给出 CATE 估计显著为正（蓝色）和显著为负（红色）的选民比例。在 2004 年大选以前的五次选举中只参加过一次的人里，少数人有出现负向反弹的迹象。应用研究者也观察过对这些信件的反弹，例如一些收件人致电州务卿办公室或当地选举登记办公室投诉（26、27）。下图给出各子组中 CATE 估计的分布。

![图 2 按过往投票次数分组的社会压力效应](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-02.png)

**图 2.** 社会压力与投票率。潜在选民按过去五次选举参加投票的次数分组，范围从 0（五次均未投票）到 5（五次均投票）。每组的宽度与人数成比例。上图的正值为 CATE 预测显著为正的选民比例，负值为 CATE 预测显著为负的选民比例。下图给出各组 CATE 估计值的分布。

估计异质性可以让下一轮邮寄更有针对性。例如，信件数量有限时，可以优先考虑过去五次选举投过三次票的人，因为其平均处理效应最高，且是人数很多的一组<sup><a id="f2r" href="#f2">2</a></sup>。

S–RF、T–RF 和 X–RF 的 CATE 估计相近。样本量很大，协变量较少，且这些特征的分布具有相应特点，因此这一结果不意外。例如，S–RF 与 T–RF 的 CATE 估计相关系数为 0.99，二者的结果可见图 13。

我们根据实际数据做了一组模拟，考察较小样本下各估计量的表现。将 T–RF 的 CATE 估计视为真值，为每条观测填补处理和对照下的潜在结果。随后从完整数据抽取训练样本，用 S–RF、T–RF 和 X–RF 对测试数据估计 CATE。保持全量数据的不均衡处理比例不变，即 $\mathbb P(W=1)=0.167$。图 3 表明，在小样本中 X–RF 和 S–RF 均优于 T–RF，X–RF 最好。这与两组样本量不等时的预期一致。

![图 3 社会压力实验启发模拟的误差、偏差和方差](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-03.png)

**图 3.** 由社会压力和投票率实验构造的模拟中的 RMSE、偏差与方差。

### 减少对跨性别者的偏见：上门宣传田野实验

Broockman 等人一项受到媒体广泛关注的实验显示，简短（约 10 分钟）但高质量的上门交谈，可以明显减少针对性别不符合传统规范者的偏见，效果至少持续三个月（2）。在此之前，《科学》撤回过一篇声称在同性恋权利实验中观察到相同现象的文章（28），随后发表了这次实验。Broockman 等人证明，先前发表的研究存在造假，并开展新实验，检验鼓励人们主动采纳他人视角的早期行为干预是否确实能减少偏见（29）。

这个例子与前一个有重要的方法学差异。该实验使用安慰剂对照和配套调查。调查所测量的态度是关注的结果。作者沿用文献（30）的设计，先通过邮件邀请 68,378 名登记选民参加一项无关的在线调查，测量基线结果，再把基线调查应答者随机分配到处理组（$n=913$）或安慰剂组（$n=912$）。安慰剂组接受的是有关回收利用的交谈。随机化在家庭层面进行（$n=1,295$）。采用安慰剂对照设计后，关注的估计目标是遵从者平均处理效应。上门交谈三天、三周、六周及三个月后，通过在线调查测量结果。我们分析首次随访。

最终实验样本只有 501 条观测。尽管样本不大，但该实验有较好的统计功效，因为同时有基线调查和处理后调查，且问题设计使测量结果在时间上较稳定。用 OLS 对安慰剂组的结果和基线协变量作回归，$R^2=0.77$，因此协变量调整可以大幅降低抽样波动。26 个基线协变量包括基本人口特征（性别、年龄、族裔），以及对政治和社会态度的一般测量和对偏见、尤其是迈阿密反歧视法规的看法。

原作者在跨性别包容度量表上估计 ATE 为 0.22（标准误 0.072，$t$ 统计量 3.1）<sup><a id="f3r" href="#f3">3</a></sup>。量表值越大，表示越包容。量表方差为 1.14，观测最小值为 −2.3、最大值为 2。对该量表而言，效应较大。例如，把变化都换算为各自量表的标准差时，该实验中跨性别偏见的估计降幅，大于 1998 至 2012 年美国社会同性恋偏见的平均降幅。

原作者称，没有找到可由已观察协变量解释的处理效应异质性。他们的分析使用无基函数扩展的线性模型（OLS、Lasso 与弹性网）<sup><a id="f4r" href="#f4">4</a></sup>。图 4（a）给出我们用 X–RF 得到的 CATE 估计。结果表明，原作者发现的正向效应主要集中于一个可按观测协变量定位的应答者子集，证据较强。我们估计的 CATE 均值与原作者报告的 ATE 之差小于半个标准差。

与前一个例子不同，三种学习器估计的处理效应相差明显。图 4（b）的 T–RF 估计与 X–RF 类似，但更分散。图 4（c）的 S–RF 估计均值，明显低于原作者报告的 ATE 和另外两种学习器的均值，几乎没有 CATE 估计显著异于零。这里原实验的 ATE 估计精确，在实质和统计意义上都较大（$t=3.1$）。

![图 4 减少对跨性别者偏见实验中的 CATE 分布](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-04.png)

**图 4.** 减少对跨性别者偏见实验的 CATE 估计分布直方图。原图注称横线标出 ATE 估计的位置。

在这份数据中，S–RF 的处理效应估计向零收缩。这三种估计量的分散程度与模拟中常见的顺序一致。S-learner 在零附近最集中，T-learner 最分散，X-learner 居中。与前一个例子不同，这里的协变量对结果预测力很强。S–RF 大多按特征来分裂，而较少按处理指示变量来分裂，因为特征对观测结果的预测力更强（参见图 14）。

## 结论

本文回顾了估计 CATE 的 S-learner 和 T-learner 等元算法，并提出 X-learner。它可以把任意监督学习或回归算法，或几种此类算法的组合，转化为 CATE 估计量。X-learner 能适应多种情形。理论和数据示例都表明，当一组远大于另一组时，或当各个组成部分能够利用响应函数与处理效应函数的结构时，它尤其有效。具体而言，如果 CATE 为线性、处理和对照响应函数仅有 Lipschitz 连续性，在一组远大于另一组且满足其他条件时，X-learner 仍能达到参数速率（定理 2）。对 CATE 不设正则条件、响应函数是 Lipschitz 连续时，X-learner 和 T-learner 达到相同的极小极大最优速率（定理 7）。我们猜测这些结果对定理所设范围以外的更一般模型类也成立。

我们用多组模拟研究不同实现的有限样本表现，特别关注理论没有覆盖的模型类。我们还分析了两个数据应用。所有元算法中没有一种始终最好，但 X-learner 整体表现良好，尤其在真实数据例子中。

在有限样本中，如果能正确判断底层数据生成过程，总可以借此改善估计。例如，处理效应简单甚至恒为零时，估计响应模型时合并处理和对照样本有益，此时 S-learner 表现好。若处理效应高度异质、两组响应曲面非常不同，合并样本会使有限样本效果更差，T-learner 便可能更好。其他设置也有各自适用的估计量。例如，可以略改 S-learner，使其向估计的 ATE 收缩而非向零收缩，当处理效应是非零常数时就可能更合适。理想情况下，X-learner 能适应这些不同设置。本文的模拟和真实数据分析展示了其自适应性，但仍需在更多真实数据集上进一步研究。

为了让实践者能在自己的数据上比较这些学习器，我们开发了易用的 hte 软件库。软件实现了多种选择最佳 CATE 估计量的方法，也实现了估计 CATE 置信区间的方法。后续研究继续考察其他监督学习算法。例如，我们正在构建基于 X-learner 的 CATE 深度学习架构，着重考察如何在不同数据集与处理组间传递信息。我们也在研究更好的 CATE 置信区间，以帮助实践者改进实验设计，并在实验前确定必要的样本量。

## 致谢

感谢 Rebecca Barter、David Broockman、Peng Ding、Avi Feller、Steve Howard、Josh Kalla、Fredrik Sävje、Yotam Shem-Tov、Allen Tang、Simon Walter，以及 Adobe、哥伦比亚大学、MIT 和斯坦福大学研讨会参加者的有益讨论。另感谢 Allen Tang 帮助开发软件。文中错误由作者负责。作者感谢美国海军研究办公室（ONR）资助 N00014-17-1-2176（联合）、N00014-15-1-2367（Sekhon）、N00014-16-1-2664（Yu），美国陆军研究办公室（ARO）资助 W911NF-17-10005，以及美国国家科学基金会的科学与技术中心 Center for Science of Information（CSoI）按协议 CCF-0939370 提供的资助（Yu）。

## 正文脚注

- <a id="f1"></a> **1.** 此处混杂指存在同时影响处理 $W$ 以及 $Y(0),Y(1)$ 中至少一个潜在结果的未观测协变量。[返回正文](#f1r)
- <a id="f2"></a> **2.** 实务中无需指出一个特定子组，直接定向至 CATE 预测较高的单位即可。若研究目的是寻找处理效应不同的子组，应验证相应子组的估计。可以拆分数据，一部分由 X-learner 发现子组，另一部分用于验证，或对建议的子组再开展实验。[返回正文](#f2r)
- <a id="f3"></a> **3.** 原作者的跨性别包容度量表是五项从 −3 到 +3 的 Likert 量表合并后取得的第一主成分，详见文献（2）。[返回正文](#f3r)
- <a id="f4"></a> **4.** 文献（2）用算法 4 估计 CATE。[返回正文](#f4r)

## 参考文献

[1] Gerber AS, Green DP, Larimer CW (2008) Social pressure and voter turnout: Evidence from a large-scale field experiment. American Political Science Review 102(1):33–48.

[2] Broockman D, Kalla J (2016) Durably reducing transphobia: A field experiment on door-to-door canvassing. Science 352(6282):220–224.

[3] Foster JC (2013) Ph.D. thesis (The University of Michigan).

[4] Athey S, Imbens GW (2015) Machine learning methods for estimating heterogeneous causal effects. stat 1050(5).

[5] Hill JL (2011) Bayesian nonparametric modeling for causal inference. Journal of Computational and Graphical Statistics 20(1):217–240.

[6] Green DP, Kern HL (2012) Modeling heterogeneous treatment effects in survey experiments with Bayesian additive regression trees. Public Opinion Quarterly 76(3):491–511.

[7] Hansen BB, Bowers J (2009) Attributing effects to a cluster-randomized get-out-the-vote campaign. Journal of the American Statistical Association 104(487):873–885.

[8] Wager S, Athey S (2017) Estimation and inference of heterogeneous treatment effects using random forests. Journal of the American Statistical Association.

[9] Kalla JL, Broockman DE (2018) The minimal persuasive effects of campaign contact in general elections: Evidence from 49 field experiments. American Political Science Review 112(1):148–166.

[10] Sekhon JS, Shem-Tov Y (2017) Inference on a new class of sample average treatment effects. arXiv preprint arXiv:1708.02140.

[11] Rubin DB (1974) Estimating causal effects of treatments in randomized and nonrandomized studies. Journal of Educational Psychology 66(5):688.

[12] Splawa-Neyman J, Dabrowska DM, Speed T (1990) On the application of probability theory to agricultural experiments. Statistical Science 5(4):465–472.

[13] Rosenbaum PR, Rubin DB (1983) The central role of the propensity score in observational studies for causal effects. Biometrika 70(1):41–55.

[14] Tian L, Alizadeh AA, Gentles AJ, Tibshirani R (2014) A simple method for estimating interactions between a treatment and a large number of covariates. Journal of the American Statistical Association 109(508):1517–1532.

[15] Powers S, et al. (2017) Some methods for heterogeneous treatment effect estimation in high-dimensions. arXiv preprint arXiv:1707.00102.

[16] Künzel S, Tang A, Bickel P, Yu B, Sekhon J (2017) hte: An implementation of heterogeneous treatment effect estimators and honest random forests in c++ and r. https://github.com/soerenkuenzel/hte.

[17] Scornet E, Biau G, Vert JP (2015) Consistency of random forests. The Annals of Statistics 43(4):1716–1741.

[18] Chipman HA, George EI, E. McCulloch R (2010) Bart: Bayesian additive regression trees. The Annals of Applied Statistics 4(1):266–298.

[19] Stone CJ (1982) Optimal global rates of convergence for nonparametric regression. The Annals of Statistics 10(4):1040–1053.

[20] Birgé L (1983) Approximation dans les espaces métriques et théorie de l'estimation. Probability Theory and Related Fields 65(2):181–237.

[21] Györfi L, Kohler M, Krzyzak A, Walk H (2006) A distribution-free theory of nonparametric regression. (Springer Science & Business Media).

[22] Tsybakov AB (2009) Introduction to nonparametric estimation. (Springer Series in Statistics).

[23] Bickel PJ, Doksum KA (2015) Mathematical statistics: Basic ideas and selected topics. (CRC Press) Vol. 2.

[24] Hájek J (1967) On basic concepts of statistics in Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probabilities. Vol. 1, pp. 139–162.

[25] Le Cam L (1956) On the asymptotic theory of estimation and testing hypotheses in Proceedings of the Third Berkeley Symposium on Mathematical Statistics and Probability. Vol. 1.

[26] Mann CB (2010) Is there backlash to social pressure? A large-scale field experiment on voter mobilization. Political Behavior 32(3):387–407.

[27] Michelson MR (2016) The risk of over-reliance on the institutional review board: An approved project is not always an ethical project. PS: Political Science & Politics 49(02):299–303.

[28] Bohannon J (2016) For real this time: Talking to people about gay and transgender issues can change their prejudices. Science.

[29] Broockman D, Kalla J, Aronow P (2015) Irregularities in LaCour (2014). Work. pap., Stanford Univ. http://stanford.edu/\ dbroock/broockman\_kalla\_aronow\_lg\_irregularities. pdf.

[30] Broockman DE, Kalla JL, Sekhon JS (2017) The design of field experiments with survey outcomes: A framework for selecting more efficient, robust, and ethical designs. Political Analysis 25:435–464.

[31] Breiman L (2001) Random forests. Machine Learning 45(1):5–32.

[32] Heckman JJ, Smith J, Clements N (1997) Making the most out of programme evaluations and social experiments: Accounting for heterogeneity in programme impacts. The Review of Economic Studies 64(4):487–535.

[33] Lewandowski D, Kurowicka D, Joe H (2009) Generating random correlation matrices based on vines and extended onion method. Journal of Multivariate Analysis 100(9):1989–2001.

[34] Dorie V, Hill J, Shalit U, Scott M, Cervone D (2017) Automated versus do-it-yourself methods for causal inference: Lessons learned from a data analysis competition. arXiv preprint arXiv:1707.02641.

[35] Liu H, Yu B (2013) Asymptotic properties of lasso+mls and lasso+ridge in sparse high-dimensional linear regression. Electronic Journal of Statistics 7:3124–3169.

[36] Efron B (2014) Estimation and accuracy after model selection. Journal of the American Statistical Association 109(507):991–1007.

[37] Putter H, Van Zwet WR (2012) Resampling: consistency of substitution estimators in Selected Works of Willem van Zwet. (Springer), pp. 245–266.

## 附录 A　模拟研究

本节在若干模拟中比较 S-learner、T-learner 和 X-learner，考察某种方法优于其他方法的典型情况。实际应用中，作者建议选择 BART（5）、神经网络或 RF（31）等能力较强的基学习器，因为它们在各类数据上表现良好。以下各基学习器采用 BART 或 hte R 包（16）实现的诚实 RF。使用 RF 的方法记为 S–RF、T–RF、X–RF，使用 BART 的记为 S–BART、T–BART、X–BART。比较两种基础算法，可以展示关于元学习器的性能判断往往不取决于某种特定的基学习器。例如，在这些模拟中，只要 X–RF 优于 T–RF，X–BART 也优于 T–BART。

**注 2（BART 与 RF）。** BART 和 RF 都基于回归树，每次预测可用到全部观测，因此从这个意义上讲都是全局方法。不过，BART 似乎更依赖全局信息，在数据生成过程存在全局结构（如全局稀疏性或线性）时表现尤其好。如果数据中有无法推广到整个特征空间的局部结构，RF 相对更好。

### 因果森林

与 T–RF 和 S–RF 密切相关的一种估计量是因果森林（CF）（8），因为三者都能表示成 $\widehat\tau(x)=\widehat\mu(x,w=1)-\widehat\mu(x,w=0)$。$\widehat\mu(x,w)$ 采用随机森林形式，区别在于如何约束基于处理指示变量 $W$ 的分裂。具体而言，S-learner 由标准平方误差损失决定在何处分裂 $W$，所以在树的任意位置都可能发生。T-learner 的分裂必须一开始便按 $W$ 进行<sup><a id="f5r" href="#f5">5</a></sup>。在因果森林中，按 $W$ 的分裂相当于放在终端叶节点正上方。为了实现这样的分裂，必须修改分裂准则，算法的准确说明见文献（8）。图 5 用各有 16 个叶节点的满树展示差异。

![图 5 T–RF、S–RF 与因果森林的树结构](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-05.png)

**图 5.** T–RF、S–RF 与因果森林中的树结构示意，从左到右分别对应三种方法。

CF 需要修改随机森林算法，因而不属于元学习器。它与 T–RF、S–RF 的相似之处使得比较其性能有意义。也可以设想将 CF 推广到 BART 等基于树的学习器，不过当时尚无这种实现。因此，下面用 S–RF、T–RF、X–RF 与 CF 比较。

### 模拟设置

先介绍后续模拟的一般框架。每组模拟指定倾向得分 $e$、响应函数 $\mu_0,\mu_1$、特征空间维数 $d\in\mathbb N$，以及控制特征混杂程度的参数 $\alpha$。每条训练观测 $i$ 的特征向量、处理指派和结果按以下步骤独立生成。

1. 模拟 $d$ 维特征向量

$$
X_i\overset{\mathrm{iid}}{\sim}\mathcal N(0,\Sigma),
\tag{13}
$$

其中 $\Sigma$ 是用藤结构（vine）方法（33）生成的相关矩阵。

2. 生成潜在结果 $Y_i(1)=\mu_1(X_i)+\varepsilon_i(1)$，$Y_i(0)=\mu_0(X_i)+\varepsilon_i(0)$。$\varepsilon_i(1),\varepsilon_i(0)\overset{\mathrm{iid}}{\sim}\mathcal N(0,1)$，且独立于 $X_i$。
3. 生成 $W_i\sim\operatorname{Bern}(e(X_i))$，令 $Y_i^{\mathrm{obs}}=Y_i(W_i)$，获得 $(X_i,W_i,Y_i^{\mathrm{obs}})$<sup><a id="f6r" href="#f6">6</a></sup>。

用 $N$ 个单位的训练集拟合每个 CATE 估计量，在包含 $10^5$ 个已知真实 CATE 的测试单位上评估。每个实验重复 30 次，报告平均值。

### A.1 简单 CATE 且处理分配不均衡

定理 2 表明，组大小很不均衡时 X-learner 尤其有效。以下予以验证。选择恒定且很小的倾向得分 $e(x)=0.01$，平均只有 1% 的单位接受处理。同时令 CATE 相对于响应函数较容易估计。

**模拟 1（不均衡处理分配）。**

$$
\begin{aligned}
e(x)&=0.01,\quad d=20,\\
\mu_0(x)&=x^\top\beta+5\mathbb I(x_1>0.5),
\quad \beta\sim\operatorname{Unif}([-5,5]^{20}),\\
\mu_1(x)&=\mu_0(x)+8\mathbb I(x_2>0.1).
\end{aligned}
$$

CATE 为 $\tau(x)=8\mathbb I(x_2>0.1)$，是一维指示函数，比 20 维响应函数 $\mu_0,\mu_1$ 简单。图 6 表明，在不均衡设置中，无论基学习器采用 BART 还是 RF，X-learner 的表现都好得多。

![图 6 不均衡设计的模拟结果](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-06.png)

**图 6.** 模拟 1 中 S–BART、T–BART、X–BART（左），以及 S–RF、T–RF、X–RF、CF（右）的比较。

### A.2 均衡且无混杂的情形

下面分析两种极端情况，一种 CATE 很复杂，另一种 CATE 处处为零。无处理效应时，S-learner 有时完全不按处理指示变量分裂，预测容易向零偏移，因此表现很好。对于所设的复杂 CATE 情形，一组数据不能帮助估计另一组响应函数，T-learner 表现很好，S-learner 则常向零偏移。X-learner 使用了两组信息，在简单情形中有效，而且没有 S-learner 那样的向零偏移倾向，因此两种情形下都表现不错。

#### A.2.1 复杂 CATE

先考虑处理效应与响应函数同样复杂的情形。这里的复杂是指 CATE 也没有响应函数本身不具备的正则性，例如额外的稀疏性或线性。两组模拟均设 $d=20$、$e(x)=0.5$。在第一种设置中，两组响应函数是定义于整个特征空间的不同线性函数。

**模拟 2（复杂线性）。**

$$
\begin{aligned}
e(x)&=0.5,\quad d=20,\\
\mu_1(x)&=x^\top\beta_1,\quad\beta_1\sim\operatorname{Unif}([1,30]^{20}),\\
\mu_0(x)&=x^\top\beta_0,\quad\beta_0\sim\operatorname{Unif}([1,30]^{20}).
\end{aligned}
$$

第二种设置受文献（8）启发，响应函数为非线性的。

**模拟 3（复杂非线性）。**

$$
\begin{aligned}
e(x)&=0.5,\quad d=20,\\
\mu_1(x)&=\tfrac12\varsigma(x_1)\varsigma(x_2),\\
\mu_0(x)&=-\tfrac12\varsigma(x_1)\varsigma(x_2),\qquad
\varsigma(x)=\frac{2}{1+e^{-12(x-1/2)}}.
\end{aligned}
$$

图 7 展示各学习器的 MSE。在这个问题中，将 CATE 估计分成分别估计 $\mu_0$ 和 $\mu_1$ 更合适，因为另一组数据无法对此提供信息。T-learner 正好采用此策略，应该表现良好。S-learner 合并数据，需要额外学出处理与对照响应很不同。不过，在本文的模拟中，这一点影响很小。

另一个有意思的发现是，选择 BART 或 RF 可能影响很大。响应曲面满足全局线性等全局性质时，BART 表现很好（模拟 2）。但模拟 3 的响应曲面不具备这些全局性质。不同区域的最优分裂方式不同，这种局部性使 BART 表现较差，用 RF 作基学习器则效果更好。研究者应利用领域知识选择基学习器。

![图 7 复杂线性和复杂非线性设置的模拟结果](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-07.png)

**图 7.** 模拟 2（上）和模拟 3（下）中，用 BART（左）与 RF（右）作基学习器的 S、T、X 比较。

#### A.2.2 没有处理效应

再考虑另一端，令两组响应函数完全相等。此时处理效应为零，非常有利于 S-learner。我们再做两组模拟，倾向得分均为 0.5。原文引入两组模拟时统称特征维数为 20，但模拟 4 实际指定 $d=5$，模拟 5 指定 $d=20$。

第一种设置的两条响应曲线均为全局线性（模拟 4）。模拟 5 按 $x_{20}<-0.4$、$-0.4<x_{20}<0.4$、$x_{20}>0.4$ 将空间分成三部分，每部分采用不同的线性响应函数，以构造交互。很多数据可能有只在部分空间出现的局部结构，因此引入这一设置。

**模拟 4（全局线性）。**

$$
\begin{aligned}
e(x)&=0.5,\quad d=5,\\
\mu_0(x)&=x^\top\beta,\quad\beta\sim\operatorname{Unif}([1,30]^5),\\
\mu_1(x)&=\mu_0(x).
\end{aligned}
$$

**模拟 5（分段线性）。**

$$
\begin{gathered}
e(x)=0.5,\quad d=20,\qquad \mu_1(x)=\mu_0(x),\\
\mu_0(x)=
\begin{cases}
x^\top\beta_l,&x_{20}<-0.4,\\
x^\top\beta_m,&-0.4\le x_{20}\le0.4,\\
x^\top\beta_u,&x_{20}>0.4,
\end{cases}\\
\beta_l(i)=
\begin{cases}\beta(i),&i\le5\\0,&\text{其他}\end{cases}
\qquad
\beta_m(i)=
\begin{cases}\beta(i),&6\le i\le10\\0,&\text{其他}\end{cases}
\qquad
\beta_u(i)=
\begin{cases}\beta(i),&11\le i\le15\\0,&\text{其他}\end{cases}\\
\beta\sim\operatorname{Unif}([-15,15]^d).
\end{gathered}
$$

图 8 给出结果。两组模拟的 CATE 在整个特征空间中均为零。如预期，处理指派对合并的响应曲面没有预测力，S-learner 经常忽略它，从而正确预测为零处理效应。再次可以看到，BART 的全局性对分段线性情形不利，因为特征重要性在不同区域不同。

![图 8 无处理效应的模拟结果](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-08.png)

**图 8.** 模拟 4（上）和模拟 5（下）中，用 BART（左）与 RF（右）作基学习器的 S、T、X 比较。

### A.3 混杂

此前例子中倾向得分处处为常数。许多观察性研究不能作这种假设。只要可忽略性成立，本文讨论的元学习器仍可处理混杂。我们在文献（8）也考察过的设置中检验这点，取 20 维特征为单位超立方体上的均匀分布，记 $\operatorname{Beta}(x_1,2,4)$ 为参数 2、4 的 Beta 分布在 $x_1$ 处的值。

**模拟 6（Beta 型混杂）。**

$$
e(x)=\tfrac14(1+\operatorname{Beta}(x_1,2,4)),\qquad
\mu_0(x)=2x_1-1,\qquad\mu_1(x)=\mu_0(x).
$$

图 9 显示，混杂并未使这些算法的表现显著变差。我们未展示因果森林的表现，因为其作者指出，这个版本的因果森林的设计目标未涵盖只满足条件无混杂的观察性研究，将它放在这里比较并不公平（8）。

![图 9 有混杂设置的模拟结果](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-09.png)

**图 9.** 模拟 6 中 S–BART、T–BART、X–BART（左）以及 S–RF、T–RF、X–RF（右）的比较。

### 附录 A 脚注

- <a id="f5"></a> **5.** 算法原来的表述是在两组分别训练 RF，两种方式等价。[返回正文](#f5r)
- <a id="f6"></a> **6.** 这里的数据生成过程与理论稍有不同，因为对照数 $m$ 和处理数 $n$ 都是随机的。设置中的 $N=m+n$ 很大，因此差异很小。[返回正文](#f6r)

## 附录 B　关于个体处理效应

下面用一个例子展示，没有更多假设时 ITE 不可识别。文献（32）已给出类似论证与例子，此处为完整起见列出。

**例 1（$D_i$ 不可识别）。** 假设观测到均匀分布的一维特征 $X\sim\operatorname{Unif}([0,1])$，独立于特征的处理指派 $W\sim\operatorname{Bern}(0.5)$，以及与特征和处理指派均独立的 Rademacher 分布对照结果 $\mathbb P(Y(0)=1)=\mathbb P(Y(0)=-1)=0.5$。考虑两个以处理结果定义的数据生成过程。

1. 第一个过程，处理结果和对照结果相等，$Y(1)=Y(0)$。
2. 第二个过程，处理结果是对照结果的相反数，$Y(1)=-Y(0)$。

观测数据 $\mathcal D=(Y_j^{\mathrm{obs}},X_j,W_j)_{1\le j\le N}$ 在两个过程中分布相同，但过程 1 中所有 $D_i=0$，过程 2 中所有 $D_i\in\{-2,2\}$。因此，任一基于观测数据 $\mathcal D$ 的估计量都无法一致估计所有 ITE $(D_i)_{1\le i\le n}$。不过，两个过程的 CATE $\tau(X_i)$ 都是 0，例如 $\widehat\tau\equiv0$ 就是一个一致的 CATE 估计量。

## 附录 C　社会压力分析的置信区间

本文研究一般的元学习器，对 CATE 不设参数形式。这样的广泛适用性使得提供具有严格保证的置信区间非常困难。正文的 GOTV 分析使用 Bootstrap 置信区间，这里说明为何选择 Bootstrap，以及选用了哪个版本。

Bootstrap 已在许多情形下表现良好（35），也容易应用于可写成独立同分布数据函数的估计量。构建 Bootstrap 置信区间有多种方式。我们选用算法 6，因其在大西洋因果推断会议（ACIC）挑战（34）的 X–RF 应用中表现良好。该挑战的目标之一是在各类 CATE 估计问题中构造区间。本文称算法 6 的区间为正态近似置信区间。

ACIC 挑战显示，得到达到名义覆盖率的 CATE 置信区间极为困难，所有方法都可能无法正确覆盖。为了说明文章结论并不特定于某个 Bootstrap 方法，我们还用文献（37、36）的另一种 Bootstrap 方法估计区间，称为平滑 Bootstrap，相应区间称平滑置信区间，伪代码见算法 7。

还有许多 Bootstrap 版本可选。我们关注在 ACIC 挑战中表现好的两种。为比较它们，用 GOTV 数据中的 50,000 个训练点为 2,000 个测试点估计置信区间。受计算成本限制，使用的是比全体数据小得多的子集。两种方法都使用 $B=10,000$ 个 Bootstrap 样本。重复数很大，但较小 $B$ 会令算法 7 的平滑区间不稳定，因此是必要的。

图 10 比较 T–RF 下两种方法的区间中心与长度。两种区间非常相近，正态近似的区间稍大，差别不大。考虑到数据量，这并不意外，也说明使用平滑区间分析 GOTV 数据应得出相同结论。然而，正态近似方法的计算成本小很多，因此将其作为默认方法。

![图 10 正态近似和平滑置信区间](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-10.png)

**图 10.** 比较正态近似（算法 6）与平滑置信区间（算法 7）。蓝线为恒等线。

### C.1 置信区间模拟 1：覆盖率比较

为分析不同 Bootstrap 方法的覆盖率，我们用 GOTV 数据构造模拟。

1. 在完整 GOTV 数据集上以 RF 训练 T-learner，得到 CATE 估计，作为真值 $\tau(x)$。
2. 计算各单位的缺失潜在结果。给对照单位的观测结果加上 $\tau(x_i)$ 得到处理结果，给处理单位的观测结果减去 $\tau(x_i)$ 得到对照结果。
3. 随机重排原有处理指派，确定新的观测结果。
4. 均匀、无放回地抽取 2,000 条测试观测和 50,000 条训练观测。

对测试集每个点，用正态和常规平滑 Bootstrap 分别结合 S、T、X，计算 95% 置信区间。图 11 左图比较六种方法。各方法均未达到正确的覆盖率。平滑区间的覆盖率略高于正态近似区间，差异不到 1 个百分点。T-learner 的覆盖率似乎最高，区间也最长。

据此，我们认为这组模拟中平滑置信区间覆盖率略高，但也略长。它计算开销更大，且需更多 Bootstrap 样本才能稳定，在全体数据上不切实际。因此我们倾向使用正态近似区间。

![图 11 三种模拟设置的区间覆盖与长度](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-11.png)

**图 11.** 三种元学习器采用正态近似区间（算法 6）和平滑区间（算法 7）时的覆盖率与平均区间长度。左图对应置信区间模拟 1，中图对应模拟 2 的有重叠区域，右图对应模拟 2 的无重叠区域。虚线表示 95% 的目标覆盖率。

总的来看，各方法均未达到预期的 95% 覆盖率。我们怀疑这是因为 CATE 估计量存在偏差，而 Bootstrap 未校正偏差项。为此，我们用算法 8 对 2,000 个测试点分别通过蒙特卡洛模拟近似偏差。图 12 的密度图表明，X–RF 在该样本的偏差不可忽略，与其置信区间长度处于同一数量级。例如，超过 11% 单位的偏差大于 0.15。

一个自然问题是能否校正偏差。我们尝试再用 Bootstrap 估计偏差，具体采用算法 9。图 12 上图对比蒙特卡洛近似的偏差与 Bootstrap 估计的偏差。两者的散点表明，Bootstrap 并未正确估计偏差。

![图 12 蒙特卡洛偏差与 Bootstrap 偏差比较](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-12.png)

**图 12.** 使用 X–RF 时，算法 8 近似的偏差与算法 9 估计的偏差。

### C.2 置信区间模拟 2：混杂且无重叠

在观察性研究中，研究者无法控制处理指派，重叠条件有时也不成立。即存在一个能通过观测特征定位的子组，其倾向得分为 0 或 1。结果是该组单位全部接受或全部未接受处理，缺少很强假设时无法估计 CATE。作者提示在观察性数据上使用这些方法时应格外谨慎。

本节考察重叠条件失效时估计置信区间的表现。理想中，无重叠区域的置信区间应非常宽。为测试不同方法，另用真实数据构造模拟，故意把所有 30 至 40 岁的单位分入对照组，破坏重叠条件，并将该组与满足重叠的其他单位比较。总体步骤与 C.1 相同，只改变第 3 步。

1. 在完整 GOTV 数据上以 RF 训练 T-learner，得到 CATE 估计，作为真值 $\tau(x)$。
2. 用 $\tau(x)$ 填补缺失的潜在结果，对照单位给观测结果加上 $\tau(x_i)$，处理单位给观测结果减去 $\tau(x_i)$。
3. 重排原有指派，并把 30 至 40 岁的单位全部设为对照，据此确定新的观测结果。
4. 均匀、无放回地抽取两个测试集和一个训练集。先抽 50,000 条训练观测，再从年龄不在 30 至 40 岁范围内的单位中抽 20,000 条，称有重叠测试集。最后从 30 至 40 岁的单位中抽 20,000 条，称无重叠测试集。

根据构造，30 至 40 岁的子组违反重叠，年龄范围外的单位满足重叠。我们在训练集拟合各方法，在两个测试集估计 CATE 区间。图 11 中图和右图分别展示有重叠与无重叠测试集的结果。有重叠测试集的覆盖率和平均长度与置信区间模拟 1 接近，因为实验设置和重叠条件类似。

无重叠测试集的结果很不同。对于这组样本，CATE 及其置信区间需要格外谨慎地估计。虽然期望区间更宽，但实际观察到的区间反而更窄，且覆盖率远低于有重叠的数据。这表明在观察性数据中估计置信区间十分困难，违反重叠会使推断失效。

## 附录 D　社会压力分析在不同元学习器间的稳定性

图 2 展示 CATE 如何随观测协变量变化。在 2004 年大选前投票三次或四次的潜在选民上，处理效应最大。五次都没投或五次都投的人，其效应明显较小。这一结论根据 X-learner 的输出得出。为说明用其他元学习器能得到类似结论，我们也用 S-learner 和 T-learner 重做分析（图 13）。两者输出几乎和 X-learner 一样。样本量很大，多数协变量是离散的，这样的结果不意外。

![图 13 S-learner 和 T-learner 的动员投票结果](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-13.png)

**图 13.** 动员投票实验中 S-learner（左）和 T-learner（右）的结果。

## 附录 E　减少对跨性别者偏见研究中 S-learner 的偏差

对许多基学习器，S-learner 可能完全忽略处理指派，因而预测零处理效应。这往往造成向零的偏差，如图 4。为进一步分析，我们在该研究的数据上训练了包含 100,000 棵树的 RF，并考察单棵树未在处理指示变量分裂而预测零效应的频率。图 14 显示，这些树很少按处理指派分裂。协变量对对照响应的预测力很强，处理指派相对较弱，因此这并不意外。

![图 14 S–RF 忽略处理指派的诊断](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-14.png)

**图 14.** 用 S–RF 生成，以说明 S-learner 经常忽略处理效应。依据 100,000 棵树，统计每棵树中 $X$ 的支持集有多大比例未按 $W$ 分裂，并画成直方图。

## 附录 F　跨设置适应性与调参

为了改进 CATE 估计量而调节基学习器，甚至只在一组有限的 CATE 估计量中选出最佳者，都很困难。近期的 hte R 包尝试实现若干调参与选择方法。前面的研究没有在给定数据集上调节 RF 或 BART，而是使用另一项模拟选出的固定超参数。下面展示调节基学习器、选择合适的元学习器对于改进 CATE 估计的潜在好处。

我们在模拟 4 与模拟 2 中评估 S–RF、T–RF 和 X–RF。对每种学习器抽取 1,000 套超参数，在两项模拟中分别评估，得到一对 MSE。图 15 显示这些 MSE 对。符合预期，效应复杂时 T-learner 通常很好，效应简单时较差，因为在处理效应简单或接近零时，T-learner 通常不及 S-learner。S-learner 在简单设置中有效，在复杂设置中相对不及 T-learner。X-learner 的适应性很强，依超参数而定，可以达到接近 T-learner 或 S-learner 的表现。但不存在一套在两种设置都最优的参数，最佳设置形成的边界近似一条权衡曲线。

![图 15 RF 超参数设置在两组模拟中的误差](Metalearners%20for%20Estimating%20Heterogeneous%20Treatment%20Effects%20Using%20Machine%20Learning_files/figure-15.png)

**图 15.** 每个点对应 S、T、X 中某种元学习器的 RF 基学习器的一套超参数。纵轴是模拟 4 的 MSE，横轴是模拟 2 的 MSE。两项误差都为零的完美估计量位于原点。训练集有 1,000 个单位，用来估计 MSE 的测试集有 10,000 个单位。

### F.1 选择调参值

逐个数据集为每个算法调参非常困难，因此我们为每个算法固定超参数。用 2016 年 ACIC 竞赛（34）选择预设值，使算法在竞赛中表现良好。具体而言，为每种算法随机生成 10,000 套超参数，在「Do it yourself!」挑战的 20 个数据集上评估，再选取在该挑战中表现最佳的组合。

## 附录 G　以处理单位数为条件

在理论分析中，假定存在超总体，并以处理单位数为条件。这样既能避免所有单位都进入同一组的低概率事件，又可以用处理数 $n$ 和对照数 $m$ 描述估计量的表现。但给定总人数会使样本不再独立。处理这种依赖结构的关键是进一步给定完整的处理指派向量 $W$。

这里需要考虑三种模型。

1. 式（1）指定 $(X,W,Y)$ 的分布 $\mathcal P$，假定从这一分布独立抽取 $N$ 个样本。

$$
\left(X_i, W_i, Y_i\right)_{i=1}^N \overset{iid}\sim \mathcal{P}.
$$

记这些样本的联合分布为 $\mathcal P^N$。

2. 理论结果针对一个条件分布。给定 $0<n<N$，考虑观测到 $n$ 个处理单位和 $m=N-n$ 个对照单位这一条件下的样本分布，记为 $\mathcal P^{nm}$。

$$
\left[\left(X_i, W_i, Y_i\right)_{i=1}^N \bigg | \sum_{i = 1}^N W_i = n \right] \sim \mathcal{P}^{nm}.
$$

在 $\mathcal P^{nm}$ 下，各 $(X_i,W_i,Y_i)$ 同分布，但不独立。

3. 为便于证明，引入第三个分布，仅在部分证明中使用。这次以完整的处理指派向量 $W$ 为条件。

$$
\left[\left(X_i, W_i, Y_i\right)_{i=1}^N \big | W = w \right] \sim \mathcal{P}^{w}.
$$

在此分布下，$W$ 不再随机，所有 $(X_i,Y_i)$ 未必同分布，但在各处理组内部，$(X_i,Y_i)$ 独立同分布。具体地，记给定 $W=1$ 时 $(X,Y)$ 的条件分布为 $\mathcal P_1$。在 $\mathcal P^w$ 下有

$$
\left(X_i, Y_i\right)_{W_i = 1} \overset{iid} \sim \mathcal{P}_1.
$$

下面证明这一点。

**定理 3。** 设 $0<n<N$，$w\in\{0,1\}^N$，且 $\sum_{i=1}^N w_i=n$。在分布 $\mathcal P^w$ 下，

$$
(X_k, Y_k)_{W_k = 1} \overset{iid}{\sim} \mathcal{P}_1.
$$

分两步证明。引理 1 证明相互独立，引理 2 证明同分布。

**引理 1（独立性）。** 设 $n,N,w$ 如定理 3，定义 $S=\{j\in\mathbb N:w_j=1\}$。对任意 $\varnothing\ne\mathcal I\subset S$ 和任意 $B_i\subset\mathbb R^p\times\mathbb R$，

$$
\mathbb{P}\left(\bigcap_{i \in \mathcal{I}} \{(X_i, Y_i) \in B_i \}\bigg | W = w\right) 
		= 
		\prod_{i \in \mathcal{I}} \mathbb{P}\left((X_i, Y_i) \in B_i  \bigg | W = w\right).
\tag{14}
$$

式（14）也可以写成

$$
\mathbb{P}^w\left(\bigcap_{i \in \mathcal{I}} \{(X_i, Y_i) \in B_i \}\right) 
	= 
	\prod_{i \in \mathcal{I}} \mathbb{P}^w\left((X_i, Y_i) \in B_i\right).
\tag{15}
$$

**引理 1 的证明。** 根据条件概率定义，将条件事件展开。

$$
\begin{aligned}
&\mathbb{P}\left(\bigcap_{i \in \mathcal{I}} \{(X_i, Y_i) \in B_i \} \bigg | W = w\right) 




	\\&=
	\mathbb{P}\left(\Big(\bigcap_{i \in \mathcal{I}} \{(X_i, Y_i) \in B_i \} \Big) 
	~  \cap ~ 
	\Big( \bigcap_{j \in S} \{W_j = 1\} \cap \bigcap_{k \in S^c} \{W_k = 0\} \Big) \right) 
	/~
	\mathbb{P}\Big(W = w \Big)
	\\&=
	\mathbb{P}\left(\Big(\bigcap_{i \in \mathcal{I}} \big\{(X_i, Y_i, W_i) \in B_i \times \{1\} \big\}\Big) 
	~  \cap ~ 
	\Big(\bigcap_{j \in S \setminus \mathcal{I}} \{W_j = 1\} \cap \bigcap_{k \in S^c} \{W_k = 0\} \Big) \right) 
	/
	\mathbb{P}\Big(W = w \Big)
	\\&=
	\prod_{i \in \mathcal{I}} \mathbb{P}\Big((X_i, Y_i, W_i) \in B_i \times \{1\}\Big) 
	\frac{
		\mathbb{P} \Big( \bigcap_{j \in S \setminus \mathcal{I}} \{W_j = 1\} \cap \bigcap_{k \in S^c} \{W_k = 0\} \Big)
	}{
		\mathbb{P}\Big(W = w \Big)
	} = (*).
\end{aligned}
$$

最后一个等号来自 $(X_i,Y_i,W_i)_{i=1}^N$ 相互独立。第二个因子可改写为

$$
\begin{aligned}
\frac{\mathbb{P} 
		\Big( \bigcap_{j \in S \setminus \mathcal{I}} \{W_j = 1\} \cap \bigcap_{k \in S^c} \{W_k = 0\} \Big)
	}{
		\mathbb{P}\Big(W = w \Big) 
	}
	&=
	\frac{
		\prod_{j \in S \setminus \mathcal{I}} \mathbb{P}(W_j = 1) \prod_{k \in S^c} \mathbb{P}(W_k = 0)
	}{\prod_{j \in S} \mathbb{P}(W_j = 1) \prod_{k \in S^c} \mathbb{P}(W_k = 0)}
	\\&=
	\prod_{j \in \mathcal{I}}
	\frac{1
	}{\mathbb{P}(W_j = 1)}
	\\&=
	\prod_{j \in \mathcal{I}}
	\frac{
		\prod_{j \in S \setminus \{j\}} \mathbb{P}(W_j = 1) \prod_{k \in S^c} \mathbb{P}(W_k = 0)
	}{\prod_{j \in S} \mathbb{P}(W_j = 1) \prod_{k \in S^c} \mathbb{P}(W_k = 0)}
	\\&=
	\prod_{i \in \mathcal{I}} 
	\frac{
		\mathbb{P} \bigg[
		\bigcap_{j \in S \setminus \{i \}} \{W_j = 1\} \cap \bigcap_{k \in S^c} \{W_k = 0\}
		\bigg]
	}{
		\mathbb{P}\Big[W = w \Big]
	}.
\end{aligned}
$$

因此

$$
\begin{aligned}
(*)&=
	\prod_{i \in \mathcal{I}} 
	\mathbb{P}\bigg[
	(X_i, Y_i, W_i) \in B_i \times \{1\}  
	\bigg]
	\prod_{i \in \mathcal{I}} 
	\frac{
		\mathbb{P} \bigg[
		\bigcap_{j \in S \setminus \{i \}} \{W_j = 1\} \cap \bigcap_{k \in S^c} \{W_k = 0\}
		\bigg]
	}{
		\mathbb{P}\Big[W = w \Big]
	}
	\\&=
	\prod_{i \in \mathcal{I}} 
	\bigg(
	\mathbb{P}\bigg[
	(X_i, Y_i, W_i) \in B_i \times \{1\}  
	~  \cap ~ 
	\Big( \bigcap_{j \in S \setminus \{i \}} \{W_j = 1\} \cap \bigcap_{k \in S^c} \{W_k = 0\} \Big)
	\bigg]
	/~
	\mathbb{P}\Big[W = w \Big]
	\bigg)
	\\&=
	\prod_{i \in \mathcal{I}} 
	\bigg(
	\mathbb{P}\left((X_i, Y_i) \in B_i  ~  \cap ~ \Big\{W = w \Big\}\right)
	/~
	\mathbb{P}\Big(W = w \Big)
	\bigg)
	\\&=
	\prod_{i \in \mathcal{I}} \mathbb{P}\left((X_i, Y_i) \in B_i  \bigg | W = w\right),
\end{aligned}
$$

证毕。

**引理 2（同分布）。** 采用与引理 1 相同的假设，令 $i\ne j$，$i,j\in S$。在给定 $W=w$ 的条件分布下，$(X_i,Y_i)$ 和 $(X_j,Y_j)$ 均服从 $\mathcal P_1$。

**证明。** 对任意 $B\subset\mathbb R^p\times\mathbb R$，

$$
\begin{aligned}
\mathbb{P}\left((X_i, Y_i) \in B \bigg| W = w\right) 
	&\overset{*}=
	\mathbb{P}\left((X_i, Y_i) \in B \big|W_i = 1\right) 
	\\&=
	\frac{
		\mathbb{P}\left((X_i, Y_i, W_i) \in B \times \{1\}\right) 
	}{
		\mathbb{P}(W_i = 1) 
	}
	\\&\overset{a}=
	\frac{
		\mathbb{P}\left((X_j, Y_j, W_j) \in B \times \{1\}\right) 
	}{
		\mathbb{P}(W_j = 1) 
	}
	\\& = 
	\mathbb{P}\left((X_j, Y_j) \in B \big|W_j = 1\right) 
	\\&\overset{*}=
	\mathbb{P}\left((X_j, Y_j) \in B \bigg| W = w\right).
\end{aligned}
$$

上标 $\ast$ 的等号来自各 $(X_i,Y_i,W_i)$ 相互独立，上标 $a$ 的等号来自这些变量在 $\mathcal P$ 下同分布。结合引理 1 就得到定理 3。

## 附录 H　T-learner 的收敛速率

本节证明

$$
\operatorname{EMSE}(\hat\tau_T^{mn}, \mathcal{P}) 
\le 
C(n^{-a_\mu} + m^{-a_\mu}).
$$

先给出一个证明中会用到的引理。

**引理 3。** 令 $\mathcal P$ 如式（1），并满足 $0<e_{\min}<e(x)<e_{\max}<1$。$X,W$ 按 $\mathcal P$ 分布，$g$ 为使下列期望存在的正函数，则

$$
\frac{e_{\min}}{e_{\max}}\mathbb{E}[g(X)] ~\le~  \mathbb{E}[g(X) | W = 1] ~\le~ \frac{e_{\max}}{e_{\min}}\mathbb{E}[g(X)],
\tag{16}
$$

$$
\frac{1 - e_{\max}}{1 - e_{\min}}\mathbb{E}[g(X)] ~\le~  \mathbb{E}[g(X) | W = 0]  ~\le~ \frac{1 - e_{\min}}{1-e_{\max}}\mathbb{E}[g(X)].
\tag{17}
$$

> **译注**　原文引理 3 的上界误印为第二个 $e_{\min}$。据条件 2 及式（16）、（17），此处译作 $e_{\max}$。

**引理 3 的证明。** 先证明式（16）。下界由以下不等式得到。

$$
\begin{aligned}
\mathbb{E}[g(X) | W = 1] 




	\ge 
	\mathbb{E}[g(X)] \frac{\inf_x e(x)}{E[W]} 
	\ge 
	\frac{e_{\min}}{E[W]} \mathbb{E}[g(X)] 
	\ge 
	\frac{e_{\min}}{e_{\max}} \mathbb{E}[g(X)],
\end{aligned}
$$

上界是

$$
\begin{aligned}
\mathbb{E}[g(X) | W = 1] 



		\le 
		\mathbb{E}[g(X)] \frac{\sup_x e(x)}{E[W]}
		\le 
		\frac{e_{\max}}{e_{\min}} \mathbb{E}[g(X)].
\end{aligned}
$$

对 $W=0$ 使用对称论证，即得式（17）。

取 $m,n\in\mathbb N^+$，$N=m+n$，并令 $\mathcal P$ 为式（1）定义的、倾向得分有界且远离 0、1 的 $(X,W,Y)$ 分布。也就是存在 $e_{\min}$ 和 $e_{\max}$，使 $0<e_{\min}<e(x)<e_{\max}<1$。设 $(X_i,W_i,Y_i)_{i=1}^N$ 独立同分布于 $\mathcal P$，$\mathcal P^{nm}$ 表示给定 $\sum_{i=1}^N W_i=n$ 时的联合分布。在该分布下，$m,n$ 并非随机。以 EMSE 衡量 T-learner $\widehat\tau_T^{mn}$ 的表现。

$$
\operatorname{EMSE}(\hat\tau_T^{mn}, \mathcal{P}^{nm}) 
	\overset{\text{定义}}=
	\mathbb{E} 
	\left[
	(\hat \tau_T^{mn}(\mathcal{X}) - \tau(\mathcal{X}))^2 \bigg| \sum_{i = 1}^N W_i = n
	\right].
$$

期望对训练数据及独立的 $\mathcal X$ 计算。训练数据服从 $\mathcal P^{nm}$，$\mathcal X$ 服从 $\mathcal P$ 下的特征边缘分布。对超总体分布族 $\mathcal F\in S(a_\mu,a_\tau)$，下面说明基学习器选得最优时，T-learner 可达

$$
\mathcal{O}(m^{-a_\mu} + n^{-a_\mu}).
$$

所谓最优基学习器，是指在 $\mathcal F$ 中达到两组极小极大速率 $n^{-a_\mu}$ 和 $m^{-a_\mu}$ 的估计量。

**T-learner 收敛速率的证明。** 以两个基学习器的误差作为 EMSE 的上界。

$$
\begin{aligned}
\operatorname{EMSE}(\hat\tau_T^{mn}, \mathcal{P}^{nm}) &=
	\mathbb{E} 
	\left[
	(\hat \tau_T^{mn}(\mathcal{X}) - \tau(\mathcal{X}))^2 \bigg| \sum_{i = 1}^N W_i = n
	\right]
	\\&\le
	2
	\underbrace{
		\mathbb{E} 
		\left[
		(\hat \mu^n_1(\mathcal{X}) - \mu_1(\mathcal{X}))^2 \bigg| \sum_{i = 1}^N W_i = n
		\right]
	}_A
	+ 
	2
	\underbrace{
		\mathbb{E} 
		\left[
		(\hat \mu^m_0(\mathcal{X}) - \mu_0(\mathcal{X}))^2 \bigg| \sum_{i = 1}^N W_i = n
		\right]
	}_B.
\end{aligned}
$$

这使用了不等式

$$
(\hat \tau_T^{mn}(\mathcal{X}) - \tau(\mathcal{X}))^2 \le 2 (\hat \mu^n_1(\mathcal{X}) - \mu_1(\mathcal{X}))^2 + 2(\hat \mu^m_0(\mathcal{X}) - \mu_0(\mathcal{X}))^2.
$$

只看第一项，可按全期望公式写为

$$
\begin{aligned}
A &= \mathbb{E} 
	\left[
	(\hat \mu^n_1(\mathcal{X}) - \mu_1(\mathcal{X}))^2 \bigg| \sum_{i = 1}^N W_i = n
	\right]
\\&=
	\mathbb{E} 
	\left[
	\mathbb{E} 
	\left[
	(\hat \mu^n_1(\mathcal{X}) - \mu_1(\mathcal{X}))^2 \bigg|  W, \sum_{i = 1}^N W_i = n
	\right]
	\bigg| \sum_{i = 1}^N W_i = n
	\right].
\end{aligned}
\tag{18}
$$

内层期望中给定 $W$ 后，其实无需再给定 $\sum_{i=1}^N W_i=n$。保留它仅为提醒处理组中有 $n$ 个单位。令 $q_i$ 为处理组指标集合 $\{k:W_k=1\}$ 的第 $i$ 小元素，$i=1,\ldots,n$。为了强调 $\widehat\mu_1^n(\mathcal X)$ 仅依赖处理组观测，写成 $\widehat\mu_1^n((X_{q_i},Y_{q_i})_{i=1}^n,\mathcal X)$。$\mathcal P_1$ 是给定 $W=1$ 的 $(X,Y)$ 条件分布。由定理 3，给定 $W$ 后，$(X_{q_i},Y_{q_i})_{i=1}^n$ 独立同分布于 $\mathcal P_1$。

令 $\widetilde{\mathcal X}$ 服从 $\mathcal P_1$ 的特征边缘分布。用引理 3 和 $S(a_\mu,a_\tau)$ 的定义，可知式（18）内层期望为 $O(n^{-a_\mu})$。

$$
\begin{aligned}
\mathbb{E} 
	&\left[
	(\hat \mu^n_1((X_{q_i}, Y_{q_i})_{i = 1}^n ,\mathcal{X})- \mu_1(\mathcal{X}))^2 \bigg| W, \sum_{i = 1}^N W_i = n
	\right]
	\\&\le 
	\frac{e_{\max}}{e_{\min}}
	\mathbb{E} 
	\left[
	(\hat \mu^n_1((X_{q_i}, Y_{q_i})_{i = 1}^n ,\tilde{\mathcal{X}}) - \mu_1(\tilde{\mathcal{X}}))^2 \bigg| W, \sum_{i = 1}^N W_i = n
	\right]
	\\&\le 
	\frac{e_{\max}}{e_{\min}} C n^{-a_\mu}.
\end{aligned}
$$

从而

$$
A \le 
	2\mathbb{E}
	\left[
	\frac{e_{\max}}{e_{\min}} C n^{-a_\mu}
	\bigg| \sum_{i = 1}^N W_i = n
	\right] \le 
	2\frac{e_{\max}}{e_{\min}} C n^{-a_\mu}.
$$

对称地有

$$
B \le 
	2\frac{1 - e_{\min}}{1 - e_{\max}} C m^{-a_\mu},
$$

因此

$$
\operatorname{EMSE}(\hat\tau_T^{mn}, \mathcal{P}) 
	\le 
	2 C 
	\left[\frac{1 - e_{\min}}{1 - e_{\max}} +  \frac{e_{\max}}{e_{\min}} \right](n^{-a_\mu} + m^{-a_\mu}).
$$

## 附录 I　X-learner 的收敛速率

根据正文的构造思路，我们认为 X-learner 的 $\widehat\tau_0$ 应达到 $O(m^{-a_\tau}+n^{-a_\mu})$，$\widehat\tau_1$ 应达到 $O(m^{-a_\mu}+n^{-a_\tau})$。下面针对两种情况证明并说明速率的最优性。

第一种假定 CATE 线性，因此 $a_\tau=1$。我们不给响应函数额外规定正则形式，并证明第一阶段用合适的估计量、第二阶段用 OLS 可以达到最优收敛速率。先说明逐点 MSE（定理 4），再说明 EMSE（定理 2）。其次，考察 CATE 不设额外正则条件、响应函数 Lipschitz 连续的情形（定理 7）。这种情形下最优速率不显然，先证明 EMSE 的极小极大下界，再说明 X-learner 用 KNN 可以达到最优表现。

### I.1 线性 CATE 的 MSE 与 EMSE 速率

**定理 4（逐点 MSE 速率）。** 设从式（1）的独立同分布超总体 $(Y(0),Y(1),X,W)$ 中观测到 $m$ 个对照单位和 $n$ 个处理单位，并满足下列假设。

- **B1** 可忽略性成立。
- **B2** 处理效应线性，$\tau(x)=x^\top\beta$，$\beta\in\mathbb R^d$。
- **B3** 存在估计量 $\widehat\mu_0$，使对所有 $x$ 有如下上界。

$$
\mathbb{E}\left[(\mu_0(x) - \hat \mu^m_0(x))^2 \bigg | \sum_{i=1}^N W_i = n \right] \le C^0 m^{-a}.
$$

- **B4** 给定 $X$，误差项 $\varepsilon_i$ 相互独立，$\mathbb E[\varepsilon_i\mid X=x]=0$，且 $\operatorname{Var}(\varepsilon_i\mid X=x)\le\sigma^2<\infty$。
- **B5** 处理组的特征样本协方差矩阵条件良好。存在 $n_0$，使

$$
\begin{aligned}
\sup_{n >n_0}\mathbb{E}\left[\gamma_{\min}^{-1}(\hat \Sigma_n)\bigg | \sum_{i=1}^N W_i = n\right]  < c_1& 
		&\text{且}& 
		&
		\sup_{n >n_0}
		\mathbb{E}\left[\gamma_{\max}(\hat \Sigma_n) / \gamma_{\min}^{2}(\hat \Sigma_n)\bigg | \sum_{i=1}^N W_i = n\right] < c_2,
\end{aligned}
\tag{19}
$$

这里 $\widehat\Sigma_n=(X^1)^\top X^1/n$，$X^1$ 是处理组特征矩阵。第一阶段用 $\widehat\mu_0$、第二阶段用 OLS、权重取 $g\equiv0$ 时，对所有 $x\in\mathbb R^d$ 和 $n>n_0$，X-learner 满足

$$
\mathbb{E}\left[\left(\tau(x) - \hat \tau_X(x)\right)^2 \bigg| \sum_{i=1}^N W_i = n\right] \le C_x \left(m^{-a} + n^{-1}\right)
\tag{20}
$$

其中 $C_x=\max(c_2C^0,\sigma^2dc_1)\|x\|^2$。

**定理 4 的证明。** 为简洁，以 $X$ 代替 $X^1$ 表示处理组特征矩阵。当正文式（9）中 $g\equiv0$ 时，X-learner 就是 $\widehat\tau_1$，只需分析它。处理组的填补效应可写为

$$
D_i^1 = Y_i - \hat \mu_0(X_i) =  X_i\beta + \delta_i + \epsilon_i,
$$

其中 $\delta_i=\mu_0(X_i)-\widehat\mu_0(X_i)$。第二阶段用 OLS 估计 $\beta$。

$$
\hat \beta = (X'X)^{-1} X' D^1.
$$

记事件 $E_n=\{\sum_{i=1}^NW_i=n\}$。把 $\widehat\tau(x)$ 的 MSE 分解为两个正交的误差项。

$$
\begin{aligned}
	\mathbb{E}\left[(\tau(x) - \hat \tau_X(x))^2\bigg | \sum_{i=1}^N W_i = n\right] 
	= 


	\mathbb{E}\left[(x' (\beta - \hat \beta))^2    \Big | E_n\right]
	&\le


	\|x\|^2 \mathbb{E} \left[
	\| (X' X)^{-1} X' \delta\|^2                
	+
	\| (X' X)^{-1} X' \varepsilon\|^2                
	\Big |  E_n\right]
	.
	\end{aligned}
\tag{21}
$$

在整个证明中假定 $n>n_0$，可以使用 B5。我们将说明第二项以参数速率 $n^{-1}$ 下降，第一项以 $m^{-a}$ 下降。

$$
\begin{aligned}
	\mathbb{E} \left[\|(X' X)^{-1} X' \varepsilon\|^2\Big |  E_n\right]
	&= 




	\mathbb{E}\left[
	tr\left( X (X' X)^{-1} (X' X)^{-1} X' \mathbb{E}\left[\varepsilon \varepsilon'\big |X, E_n\right]\right)                
	\Big |  E_n\right]            














	\\&\le 
	\sigma^2 
	d
	\mathbb{E}\left[
	\gamma_{\min}^{-1}(\hat \Sigma_n)
	\Big |  E_n\right]
	n^{-1}
	\\&\le 
	\sigma^2 d c_1 n^{-1}.
	
	\end{aligned}
\tag{22}
$$

最后一步用了 B5。接着为 $\mu_0$ 的估计误差给出上界。

$$
\begin{aligned}
	\mathbb{E}\left[   \|(X' X)^{-1} X' \delta\|_2^2 \Big |  E_n\right]   



	&\le




	\mathbb{E}\left[   \gamma_{\max}(\hat \Sigma_n)/ \gamma_{\min}^{2}(\hat \Sigma_n) \|\delta\|_2^2    \Big |  E_n\right]    n^{-1}


	\\&\le
	\mathbb{E}\left[\gamma_{\max}(\hat \Sigma_n)/ \gamma_{\min}^{2}(\hat \Sigma_n)\Big |  E_n\right]    C^0 m^{-a}
	\\&\le 
	c_2 C^0 m^{-a}.
	\end{aligned}
\tag{23}
$$

这里用到了 $\gamma_{\max}(\widehat\Sigma_n^{-2})=\gamma_{\min}^{-2}(\widehat\Sigma_n)$，以及 $\mathbb E[\|\delta\|_2^2\mid X,E_n]=\mathbb E[\sum_{i=1}^n\delta^2(X_i)\mid X,E_n]\le nC^0m^{-a}$。最后一步用到了 B5，于是得到式（20）。

#### EMSE 上界

**定理 2 的证明。** 证明与定理 4 类似。这里要为 EMSE 而非逐点 MSE 给出上界，对第一阶段误差的要求有所放宽。$\widehat\mu_0$ 只需达到给定的 EMSE 速率，无需在每个 $x$ 上达到同样的 MSE 速率。引入与特征分布一致的随机变量 $\mathcal X$，把 EMSE 写成 $\mathbb E[(\tau(\mathcal X)-\widehat\tau_X(\mathcal X))^2\mid E_n]$。事件 $E_n$ 表示恰好观测到 $n$ 个处理单位和 $m=N-n$ 个对照单位。

$$
E_n =\left\{\sum_{i = 1}^N W_i = n \right\}.
$$

先用与式（21）相似的分解。

$$
\begin{aligned}
			\mathbb{E}\left[(\tau(\mathcal{X}) - \hat \tau_X(\mathcal{X}))^2 \big | E_n \right] 




			&\le
			\mathbb{E}\left[ \|\mathcal{X}\|^2  \right]  
			\mathbb{E}\left[ \|\beta - \hat \beta\|^2 \big | E_n \right] 
			\\&=
			\mathbb{E}\left[ \|\mathcal{X}\|^2\right]  
			\mathbb{E} \left[\| (X' X)^{-1} X' \delta\|^2                
			+
			\| (X' X)^{-1} X' \varepsilon\|^2                
			\big | E_n \right].
		\end{aligned}
\tag{24}
$$

完全沿用式（22）的步骤，得到

$$
\mathbb{E} \left[\|(X' X)^{-1} X' \varepsilon\|^2\big | E_n \right]  \le \sigma^2 d C_\Sigma n^{-1}.
$$

对第一阶段误差项取界时，做法与式（23）稍有不同。

$$
\begin{aligned}
		\mathbb{E}\left[    \|(X' X)^{-1} X' \delta\|_2^2 \big | E_n \right] 
		&\le
		\mathbb{E}\left[ \gamma_{\min}^{-1}(X'X) \|X(X' X)^{-1} X' \delta\|_2^2 \big | E_n \right]             
		\\&\le
		\mathbb{E}\left[ \gamma_{\min}^{-1}(X'X) \|\delta\|_2^2 \big | E_n \right]         
		\\&\le
		\mathbb{E}\left[ \gamma_{\min}^{-1}(\Sigma_n) \frac1n \|\delta\|_2^2 \big | E_n \right]                     


        \\&\le
	    C_\Sigma \mathbb{E}\left[ \|\delta_1\|_2^2 \big | E_n \right].       



		\end{aligned}
\tag{25}
$$

最后一步来自 A6。再用式（16）、（17）及 A4 得到

$$
\begin{aligned}
\mathbb{E}\left[ \|\delta_1\|_2^2 \big | E_n \right] 
		&= 
		\mathbb{E}\left[ \|\mu_0(X_1) - \hat\mu_0(X_1)\|_2^2 \big | E_n, W_1 = 1\right] 
		\\&\le 
		\frac{e_{\max} - e_{\max}e_{\min}}{e_{\min} - e_{\max}e_{\min}} \mathbb{E}\left[ \|\mu_0(X_1) - \hat\mu_0(X_1)\|_2^2 \big | E_n, W_1 = 0\right]
		\\& \le 
		\frac{e_{\max} - e_{\max}e_{\min}}{e_{\min} - e_{\max}e_{\min}} C_0 m^{-a_\mu}.
\end{aligned}
$$

最后用 $\mathbb E[\|\mathcal X\|^2\mid E_n]\le C_{\mathcal X}$，得到

$$
\mathbb{E}\left[(\tau(\mathcal{X}) - \hat \tau_X(\mathcal{X}))^2\big | E_n \right]  
		\le
		C_\mathcal{X} \left(\frac{e_{\max} - e_{\max}e_{\min}}{e_{\min} - e_{\max}e_{\min}} C_\Sigma C_0 m^{-a} + \sigma^2 d C_\Sigma n^{-1}\right).
\tag{26}
$$

> **译注**　式（26）保留附录中的倾向得分常数。正文定理 2 列出的常数 $C$ 未显式包含这一因子。对固定重叠界而言，两种写法给出的 $m^{-a}+n^{-1}$ 阶相同。

### I.2 达到参数速率

已经看到，对照组样本足够多，满足 $m\ge n^{1/a}$ 时，X-learner 达到参数速率。有时即使两组样本数同阶，X-learner 也可以达到参数速率。我们用一个例子说明，此时 CATE 和响应函数分别依赖互不相交、相互独立的特征子集。

设按照式（1）观测到 $m$ 个对照单位和 $n$ 个处理单位，采用与定理 2 相同的设置和条件。特别地，假设存在只依赖对照观测的 $\widehat\mu_0^m$，它估计对照响应的速率至多为 $m^{-a}$。另作以下独立性假设。

**条件 7。** 存在 $S,\bar S\subset\{1,\ldots,d\}$，$S\cap\bar S=\varnothing$，且：

- $(X_i)_{i\in S}$ 与 $(X_i)_{i\in\bar S}$ 独立。
- 对 $i\in S$，在处理组中特征的均值为零。原文写为 $\mathbb E[X_i\mid W_i=1]=0$。
- 存在函数 $\widetilde\mu_0$ 和向量 $\widetilde\beta$，使 $\mu_0(x)=\widetilde\mu_0(x_{\bar S})$ 且 $\tau(x)=x_S^\top\widetilde\beta$。

出于技术原因，还需要约束特征向量和对照响应估计误差的四阶矩。

**条件 8。** 特征向量的四阶矩有界。

$$
\mathbb{E}[\|X\|_2^4| W = 1] \le C_X.
$$

**条件 9。** 存在 $m_0$，对所有 $m>m_0$ 有

$$
\mathbb{E}\left[(\mu_0(X) - \hat \mu^m_0(X))^4 \bigg| W = 1 \right] \le C_\delta.
$$

此处 $\widehat\mu_0^m$ 与 A4 相同。原文举例称 $\mu_0$ 有界时可满足该条件，例如估计量也保持有界时。

在这些额外假设下，只要 $m>m_0$，X-learner 的 EMSE 就能达到关于 $n$ 的参数速率。

**定理 5。** 假定从条件 1 到条件 9 的条件成立。第一阶段用 $\widehat\mu_0^m$、第二阶段用 OLS 的 X-learner 达到关于 $n$ 的参数速率。即存在常数 $C$，对所有 $m>m_0$ 和 $n>1$，

$$
\mathbb{E}\left[(\tau(\mathcal{X}) - \hat \tau_X^{mn}(\mathcal{X}))^2 \Big | \sum_i W_i = n \right]  \le C n^{-1}.
$$

先证明以下引理，供定理 5 使用。

**引理 4。** 在定理 5 的假设下，存在常数 $C$，对所有 $n>n_0$、$m>m_0$ 和 $s>0$，

$$
\mathbb{P}\left(n\|({X^1}' X^1)^{-1} {X^1}' \delta\|_2^2  \ge s \Big | \sum_i W_i = n \right) \le C\frac{1}{s^2},
$$

其中 $\delta_i=\mu_0(X_i^1)-\widehat\mu_0^m(X_i^1)$。

**引理 4 的证明。** 为简化记号，用 $X$ 表示处理组特征矩阵 $X^1$，并用 $E_n$ 表示恰有 $n$ 个处理单位的事件。原文此处把求和上限写成 $n$。

$$
E_n = \left\{\sum_{i = 1}^n W_i = n\right\}.
$$

利用 A6，然后应用切比雪夫不等式，原文对所有 $n>n_0$（$n_0$ 由 A6 决定）给出

$$
\begin{aligned}
\mathbb{P}\left(n \|(X' X)^{-1} X' \delta\|_2^2  \ge s \Big| E_n \right) 
		&=
		\mathbb{P}\left(\frac1n \|\Sigma_n^{-1} X' \delta\|_2^2 \ge s\Big| E_n \right) 
		\\&\le 
		\mathbb{P}\left(\frac1n \gamma^{-2}_{\min}(\Sigma_n)  \| X' \delta\|_2^2 \ge s\Big| E_n \right) 
		\\& \le
		\mathbb{E}\left[\mathbb{P}\left(\frac1n C_\Sigma^2  \| X' \delta\|_2^2 \ge s\Big| E_n, \delta \right) \Big| E_n\right]
		\\&\le     
		\mathbb{E}\left[        
		\frac{C_\Sigma^4}{s^2 n^2}
		\operatorname{Var}\left(\| X' \delta\|_2^2\Big| E_n, \delta \right) 
		\Big| E_n\right].
\end{aligned}
$$

接下来用 Efron–Stein 不等式约束方差项。

$$
\operatorname{Var}\left(\| X' \delta\|_2^2\Big| E_n, \delta \right) 
		\le 
		\frac{1}{2} \sum_{i=1}^{n} \mathbb{E}\left[(f(X)-f(X^{(i)}))^2\Big| E_n, \delta \right].
$$

这里 $f(x)=\|x^\top\delta\|_2^2$，$X^{(i)}=(X_1,\ldots,X_{i-1},\widetilde X_i,X_{i+1},\ldots,X_n)$，$\widetilde X$ 是 $X$ 的独立副本。下面对求和中的每项取界。

$$
\begin{aligned}
&\mathbb{E}\left[(f(X)-f(X^{(i)}))^2\Big| E_n, \delta \right]


		\\=
		&\mathbb{E}\left[\left(\| X' \delta\|_2^2 - \| X' \delta - (X_i - \tilde X_i) \delta_i\|_2^2 \right)^2\Big| E_n, \delta \right]





		\\=
		&\mathbb{E}\bigg[
		\underbrace{\left(2 \delta' X (X_i - \tilde X_i) \delta_i\right)^2}_{A}
		+ 
		\underbrace{\|(X_i - \tilde X_i) \delta_i\|_2^4}_{B}
		- 
		\underbrace{4 \delta' X (X_i - \tilde X_i) \delta_i \|(X_i - \tilde X_i) \delta_i\|_2^2}_C 
		\Big| E_n, \delta \bigg].
\end{aligned}
$$

先对 $\mathbb E[A\mid E_n,\delta]$ 取界。

$$
\begin{aligned}
\mathbb{E}\left[
		\left(2 \delta' X (X_i - \tilde X_i) \delta_i\right)^2
		\Big| E_n, \delta \right]
		&=




		\mathbb{E}\left[
		4 \sum_{j,k=1}^n 
		\delta_j X'_j (X_i - \tilde X_i) \delta_i
		\delta_k X'_k (X_i - \tilde X_i) \delta_i
		\Big| E_n, \delta \right]    
		\\& \overset{(a)}=
		\mathbb{E}\left[
		4 \sum_{j=1}^n 
		(\delta_j X'_j (X_i - \tilde X_i) \delta_i)^2
		\Big| E_n, \delta \right]    






		\\& \le
		4 \delta_i^4
		(n-1)
		\mathbb{E}\left[ 
		(X'_1 (X_2 - \tilde X_2))^2
		\Big| E_n, \delta 
		\right]    
		+
		4 \delta_i^4
		\mathbb{E}\left[ 
		(X'_1 (X_1 - \tilde X_1))^2
		\Big| E_n, \delta 
		\right]
		\\&\le C_A \delta_i^4 n.
\end{aligned}
$$

其中

$$
C_A = 4 \max\left(    \mathbb{E}\left[
		(X'_1 (X_2- \tilde X_2))^2
		\Big| E_n
		\right], \mathbb{E}\left[
		(X'_1 (X_1  - \tilde X_1))^2
		\Big| E_n
		\right]
		\right),
$$

该常数由条件 8 给出上界。式中（a）利用了 $k\ne j$ 时，$k$ 或 $j$ 至少有一个与 $i$ 不同。不失一般性，令 $j\ne i$。

$$
\begin{aligned}
		E&\left[
		\delta_j X'_j (X_i - \tilde X_i) \delta_i
		\delta_k X'_k (X_i - \tilde X_i) \delta_i
		\Big| E_n, \delta 
		\right]        









		\\&=
		\delta_j
		\mathbb{E}\left[
		\mathbb{E}\left[
		X'_j 
		\Big| W, E_n, \delta 
		\right]    
		\mathbb{E}\left[
		(X_i - \tilde X_i) \delta_i
		\delta_k X'_k (X_i - \tilde X_i) \delta_i
		\Big| W, E_n, \delta 
		\right]    
		\Big| E_n, \delta 
		\right]        
		\\& =0,
		\end{aligned}
\tag{27}
$$

根据假设，$\mathbb E[X_j^\top\mid W,E_n,\delta]=0$。对 $\mathbb E[B\mid E_n,\delta]$ 取界时，利用 $X$ 的所有四阶矩有界，因此

$$
\begin{aligned}
\mathbb{E}\left[
		\|(X_i - \tilde X_i) \delta_i\|_2^4
		\Big| E_n, \delta \right]
		&\le
		C_B    
		\delta_i^4.
\end{aligned}
$$

最后对 $\mathbb E[C\mid E_n,\delta]$ 取界。

$$
\begin{aligned}
\mathbb{E} \left[
		4 \delta' X (X_i - \tilde X_i) \delta_i \|(X_i - \tilde X_i) \delta_i\|_2^2 
		\Big| E_n, \delta 
		\right]
		& = 
		\mathbb{E} \left[
		\sum_{j=1}^n  \delta_j X'_{j} (X_i - \tilde X_i) \delta_i \|(X_i - \tilde X_i) \delta_i\|_2^2 
		\Big| E_n, \delta 
		\right]
		\\& = 
		\mathbb{E} \left[
		\delta_i^4 X'_{i} (X_i - \tilde X_i)  \|X_i - \tilde X_i\|_2^2 
		\Big| E_n, \delta 
		\Big| E_n, \delta 
		\right]
		\\&= C_C \delta_i^4,
\end{aligned}
$$

第二个等号沿用式（27）的论证，最后一个等号所需的有限矩由条件 8 保证。代入 $A,B,C$ 各项，对所有 $n>n_0$ 有

$$
\operatorname{Var}\left(\| X' \delta\|_2^2 \Big| E_n, \delta \right) 
		\le 
		\frac{1}{2} \sum_{i=1}^{n} E[(f(X, \delta)-f(X^{(i)}, \delta^{(i)}))^2]
		\le C \delta^4 n^2,
$$

其中 $C=C_A+C_B+C_C$。所以对 $n>n_0$，

$$
\begin{aligned}
\mathbb{P}\left(n \|(X' X)^{-1} X' \delta\|_2^2  \ge s \Big| E_n \right) 
		&\le





		\mathbb{E}\left[        
		\frac{C C_\Sigma^4}{s^2 }
		\delta^4
		\Big| E_n\right]
		\le 
		C C_\Sigma^4 C_\delta \frac{1}{s^2 }.
\end{aligned}
$$

**定理 5 的证明。** 先用式（24）的分解。

$$
\begin{aligned}
\mathbb{E}\left[(\tau(\mathcal{X}) - \hat \tau_X^{mn}(\mathcal{X}))^2 \big | E_n \right] 
		&\le
		\mathbb{E}\left[ \|\mathcal{X}\|^2\right]  
		\mathbb{E} \left[\| (X' X)^{-1} X' \delta\|^2                
		+
		\| (X' X)^{-1} X' \varepsilon\|^2                
		\big | E_n \right],
\end{aligned}
$$

沿用同样的步骤，得到

$$
\begin{aligned}
&\mathbb{E} \left[\|(X' X)^{-1} X' \varepsilon\|^2\big | E_n \right]  \le \sigma^2 d C_\Sigma n^{-1}&
		&\text{且}&
		&\mathbb{E}\left[ \|\mathcal{X}\|^2\right] \le C_\mathcal{X}.&
\end{aligned}
$$

由引理 4 可知，存在常数 $C$，使原文所列尾积分界为

$$
\begin{aligned}
\lim_{n \rightarrow \infty}
		\mathbb{E}\left[n \|(X' X)^{-1} X' \delta\|_2^2 \big | E_n \right] 
		&=
		\lim_{n \rightarrow \infty, n > n_0} 
		\int_{0}^\infty
		\mathbb{P}\left(n \|(X' X)^{-1} X' \delta\|_2^2  \ge s \Big| E_n \right) 
		ds
		\\&\le
		\lim_{n \rightarrow \infty, n > n_0} 
		\int_{0}^\infty
		\max(1, C\frac{1}{s^2 })
		ds
		\\&\le






		1 + C.
\end{aligned}
$$

因此存在 $\widetilde C$，对所有 $n>1$，

$$
\mathbb{E}\left[\|(X' X)^{-1} X' \delta\|_2^2 \big | E_n \right] \le \tilde C n^{-1}.
$$

> **译注**　上式尾积分在原文显示为 $\max(1,C/s^2)$，但据引理 4 和概率上界 1，应取 $\min(1,C/s^2)$。后者才可按 $s=1$ 分段积分得到 $1+C$。引理 4 前面的切比雪夫步骤也直接用方差约束未中心化的非负量，原文没有在该步骤说明如何处理其条件均值。此处保留原证明的推导与结论，便于查对。

### I.3 Lipschitz 响应函数的 EMSE 速率

I.1 考察 $(Y(0),Y(1),W,X)$ 的分布属于某个 $\mathcal F\in S(a_\mu,a_\tau)$ 且 $a_\tau>a_\mu$ 的例子，说明这时可以预期 X-learner 优于 T-learner。现在研究 $a_\tau\le a_\mu$ 的情形。

先看 $a_\tau<a_\mu$。这是一个有些人为的情况，因为两个响应函数都可以用 $N^{-a_\mu}$ 的速率估计，意味着 CATE 一般不会过于复杂。例如，$\mu_0,\mu_1$ 都 Lipschitz 连续时，CATE 也 Lipschitz 连续，故可预期 $a_\tau\approx a_\mu$。虽难以构造 $a_\tau<a_\mu$ 的情况，却不能排除它。如果出现，预计 T-learner 会优于 X-learner。

因此，比起 $a_\tau<a_\mu$，$a_\tau\approx a_\mu$ 更合理。尤其是，就最坏情形的收敛速率而言，预计 T、X 的表现相似。用一个具体例子支持这一判断。定理 2 已验证在线性 CATE 情况下，$\widehat\tau_1$ 达到预期速率

$$
\mathcal{O}\left( m^{-a_\mu} +n^{-a_\tau} \right),
$$

下面考察 CATE 与响应函数同样复杂的例子。固定噪声水平 $\sigma$，先介绍回归函数 Lipschitz 连续的分布族 $F^L$。

**定义 3（Lipschitz 连续回归函数）。** 令 $F^L$ 为满足下列条件的 $(X,Y)\in[0,1]^d\times\mathbb R$ 的分布类。

1. 特征 $X_i$ 独立同分布于 $[0,1]^d$ 的均匀分布。
2. 观测结果由下式给出。

$$
Y_i = \mu(X_i) + \varepsilon_i,
$$

其中 $\varepsilon_i$ 独立、服从均值为零且方差为 $\sigma^2$ 的正态分布。

3. $X_i$ 与 $\varepsilon_i$ 独立。
4. 回归函数 $\mu$ 为 Lipschitz 连续，常数为 $L$。

**注 3。** 定义 3 的回归问题，即估计 $x\mapsto\mathbb E[Y\mid X=x]$，最优收敛速率为 $N^{-2/(2+d)}$。合适近邻数的 KNN 和采用合适核的 Nadaraya–Watson 估计器可以达到该速率，因此在这一回归问题中极小极大最优。

接下来定义相关的 $(Y(0),Y(1),W,X)$ 分布。

**定义 4。** 令 $\mathcal D_{mn}^L$ 为满足下列条件的 $(Y(0),Y(1),W,X)\in\mathbb R^N\times\mathbb R^N\times\{0,1\}^N\times[0,1]^{d\times N}$ 分布族。

1. $N=m+n$。
2. 特征 $X_i$ 独立同分布于 $[0,1]^d$ 上的均匀分布。
3. 恰有 $n$ 个处理单位。

$$
\sum_i W_i = n.
$$

4. 结果由下式给出。

$$
Y_i(w) = \mu_w(X_i) + \varepsilon_{wi},
$$

其中 $(\varepsilon_{0i},\varepsilon_{1i})$ 跨单位独立且服从均值为零、边缘方差为 $\sigma^2$ 的正态分布<sup><a id="f7r" href="#f7">7</a></sup>。

5. $X,W$ 与误差 $\varepsilon=(\varepsilon_{0i},\varepsilon_{1i})$ 相互独立。
6. 响应函数 $\mu_0,\mu_1$ 以常数 $L$ 为 Lipschitz 连续。

在 $\mathcal D_{mn}^L$ 下，给定 $W=0$ 的 $(Y(0),X)$ 与给定 $W=1$ 的 $(Y(1),X)$ 的分布属于 $F^L$。给定 $W=0$ 的 $(X,\mu_1(X)-Y(0))$ 与给定 $W=1$ 的 $(X,Y(1)-\mu_0(X))$ 的分布属于 $F^{2L}$，故 $\mathcal D_{mn}^L\in S(2/(2+d),2/(2+d))$。

定理 6 首先证明，在该分布族上一致可达的最快误差速率为 $O(n^{-2/(2+d)}+m^{-2/(2+d)})$，这正是选择合适基学习器的 T-learner 达到的速率。随后，定理 7 将说明两个阶段都用 KNN 的 X-learner 也能达到这一速率。因此，两种方法对这个分布类都达到极小极大最优速率。

> **译注**　原文在引出定理 6 前把两个速率指数印为正号。定义 3 的注、定理 6 以及定理 7 的误差界均使用负指数，译文按这些上下文修正。

#### 极小极大下界

本小节为 $\mathcal D^L_{mn}$ 上最佳可能速率推导下界。

**定理 6（极小极大下界）。** 设 $\widehat\tau$ 是任意估计量，$a_0,a_1>0$。若存在 $c$ 使对所有 $n,m\ge1$ 有

$$
\sup_{\mathcal{P} \in \mathcal D^L_{mn}} \operatorname{EMSE}(\mathcal{P}, \hat \tau^{mn})		



	\le
	c (m^{-a_0} + n^{-a_1});
\tag{28}
$$

则

$$
a_0, a_1 \le 2/(2+d).
$$

**定理 6 的证明。** 为简洁，令 $a=2/(2+d)$。通过反证证明 $a_1\le a$，对 $a_0$ 的论证对称。假设 $a_1>a$，将说明这意味着存在一列 $\widehat\mu_1^n$ 满足

$$
\sup_{\mathcal{P}_1 \in F^L} 
		\mathbb{E}_{D_1^n \sim \mathcal{P}_1^n}\Big[
		(
		\mu_1(\mathcal{X}) - \hat \mu^n_{1}(\mathcal{X}; \mathcal D_1^n)
		)^2
		\Big]
		\le 2c n^ {-a_1},
$$

这与定义 3 的回归问题中估计 $\mu_1$ 无法快于 $n^{-a}$ 相矛盾（21）。写成 $\widehat\mu_1^n(\mathcal X;\mathcal D_1^n)$ 是为了明确该估计量仅依赖处理组。类似地，写 $\widehat\tau^{mn}(\mathcal X;\mathcal D_0^m,\mathcal D_1^n)$ 表示它依赖对照数据 $\mathcal D_0^m$ 和处理数据 $\mathcal D_1^n$。

在定义 4 中，任一 $\mathcal D_{mn}^L$ 中的分布由 $W$、$\varepsilon$ 的分布和两个响应函数确定。记 $C_L$ 为所有从 $[0,1]^d$ 到 $\mathbb R$ 且具有 Lipschitz 常数 $L$ 的函数。对 $f_1\in C_L$，取 $\mathbb D(f_1)\in\mathcal D_{mn}^L$，设 $\mu_0=0,\mu_1=f_1$，$\varepsilon_0\perp\varepsilon_1$，并逐项定义 $W$。

$$
W_i = \begin{cases}
					1 \text{若 } i \le n \\
					0 \text{其他情形}. 
				\end{cases}
$$

于是式（28）给出

$$
\begin{aligned}
c (m^{-a_0} + n^{-a_1}) 
		&\ge
		\sup_{\mathcal{P} \in \mathcal D^L_{mn}} \mathbb{E}_{(\mathcal D_0^m \times \mathcal D_1^n) \sim \mathcal{P}}
		\left[(\tau^\mathcal{P} (\mathcal{X}) - \hat \tau^{mn}(\mathcal{X};\mathcal D_0^m, \mathcal D_1^n))^2\right]
		\\&\ge



		\sup_{f_1 \in C_L} \mathbb{E}_{(\mathcal D_0^m \times \mathcal D_1^n) \sim \mathbb{D}(f_1)}
		\left[(\mu_1^{ \mathbb{D}(f_1)}(\mathcal{X}) - \hat \tau^{mn}(\mathcal{X};\mathcal D_0^m, \mathcal D_1^n))^2\right].
\end{aligned}
$$

因为在 $\mathbb D(f_1)$ 中，$\tau^{\mathbb D(f_1)}=\mu_1^{\mathbb D(f_1)}=f_1$。上标 $\mathcal P,\mathbb D(f_1)$ 强调 $\tau$ 与 $\mu_1$ 对所给分布的依赖。

令 $\mathcal P_0$ 为 $\mathbb D(f_1)$ 下 $\mathcal D_0^m$ 的分布。其中特征独立同分布于单位超立方体上的均匀分布，$Y^0$ 独立同分布于 $\mathcal N(0,\sigma^2)$，且 $X^0$ 与 $Y^0$ 独立，因而 $\mathcal P_0$ 与 $f_1$ 无关。于是

$$
\begin{aligned}
c (m^{-a_0} + n^{-a_1}) 
		&\ge
		\sup_{f_1 \in C_L} \mathbb{E}_{(\mathcal D_0^m \times \mathcal D_1^n) \sim \mathbb{D}(f_1)}
		\left[\left(\mu_1^{ \mathbb{D}(f_1)}(\mathcal{X}) - \hat \tau^{mn}(\mathcal{X};\mathcal D_0^m, \mathcal D_1^n)\right)^2\right]
		\\& =
		\sup_{f_1 \in C_L} \mathbb{E}_{\mathcal D_1^n \sim \mathbb{D}_1(f_1)}
		\mathbb{E}_{\mathcal D_0^n \sim \mathcal{P}_0}
		\left[\left(\mu_1^{ \mathbb{D}_1(f_1)}(\mathcal{X}) - \hat \tau^{mn}(\mathcal{X};\mathcal D_0^m, \mathcal D_1^n)\right)^2\right]
		\\& \ge
		\sup_{f_1 \in C_L} \mathbb{E}_{\mathcal D_1^n \sim \mathbb{D}_1(f_1)}
		\left[\left(\mu_1^{ \mathbb{D}_1(f_1)}(\mathcal{X}) - 	\mathbb{E}_{\mathcal D_0^n \sim \mathcal{P}_0} \hat \tau^{mn}(\mathcal{X};\mathcal D_0^m, \mathcal D_1^n)\right)^2\right].
\end{aligned}
$$

其中 $\mathbb D_1(f_1)$ 是 $\mathbb D(f_1)$ 下 $\mathcal D_1^n$ 的分布，最后一步由 Jensen 不等式得出。选择一列 $m_n$ 使 $m_n^{-a_0}+n^{-a_1}\le2n^{-a_1}$，并定义

$$
\hat \mu_{1}^n(x; \mathcal D_1^n) = 
		\mathbb{E}_{\mathcal D_0^{m_n} \sim \mathcal{P}_0^{m_n}} \left[\hat \tau^{mn}(x;\mathcal D_0^{m_n}, \mathcal D_1^n)\right].
$$

再注意

$$
\left\{\mathbb{D}_1(f_1) ~:~ f_1 \in C_L \right\} = \left\{\mathcal{P}_1 \in F^L\right\}
$$

即可推出

$$
\begin{aligned}
2 c n^{-a_1} 
		\ge 
		c (m_n^{-a_0} + n^{-a_1}) 
		&\ge
		\sup_{f_1 \in C_L} \mathbb{E}_{\mathcal D_1^n \sim \mathbb{D}_1(f_1)}
		\left[\left(\mu_1^{\mathbb{D}_1(f_1)}(\mathcal{X}) - 	\hat \mu_1^{nm}(D_1^n; \mathcal{X})\right)^2\right]
		\\&\ge
		 \sup_{\mathcal{P}_1 \in F^L} \mathbb{E}_{D_1^n \sim \mathcal{P}_1^n}
		\left[\left(\mu_1^{\mathcal{P}_1^n}(\mathcal{X}) - 	\hat \mu_1^{nm}(D_1^n; \mathcal{X})\right)^2\right].
\end{aligned}
$$

这与 $a_1>a$ 的假设相矛盾。证毕。

#### X-learner 的 EMSE 收敛

最后说明，选择合适基学习器的 X-learner 可以达到这一极小极大下界。

**定理 7。** 令 $d>2$ 且 $(X,W,Y(0),Y(1))\sim\mathcal P\in\mathcal D_{mn}^L$。特别地，$\mu_0,\mu_1$ 以常数 $L$ 为 Lipschitz 连续。

$$
|\mu_w(x)-\mu_w(z)|\le L\|x-z\|,\qquad w\in\{0,1\}.
$$

并且 $X\sim\operatorname{Unif}([0,1]^d)$。令 $\widehat\tau^{mn}$ 为按如下方式构造的 X-learner。

- $g\equiv0$。
- 第一阶段的对照基学习器 $\widehat\mu_0$ 是 KNN，近邻数 $k_0=\big\lceil(\sigma^2/L^2)^{d/(2+d)}m^{2/(d+2)}\big\rceil$。
- 第二阶段的处理组效应基学习器 $\widehat\tau_1$ 是 KNN，近邻数 $k_1=\big\lceil(\sigma^2/L^2)^{d/(2+d)}n^{2/(d+2)}\big\rceil$。

则 $\widehat\tau^{mn}$ 达到定理 6 给出的最优速率，即存在常数 $C$ 使

$$
\mathbb{E} \|  \tau  -   \widehat\tau^{mn}\|^2
	\le
	C 
	\sigma^{\frac4{d+2}} L^{\frac{2d}{2+d}}
	\left(m^{-2/ (2+d)} + n^{-2/ (2+d)} \right).
\tag{29}
$$

注意 X-learner 第三步（式（9））对 $\widehat\tau_0$ 与 $\widehat\tau_1$ 平均。

$$
\widehat\tau^{mn}(x) = g(x) \hat \tau_0^{mn}(x) + (1 - g(x)) \hat \tau_1^{mn}(x).
$$

取 $g\equiv0$ 是为了分析 $\widehat\tau_1^{mn}$。按对称论证，适当选择基学习器时，$\widehat\tau_0^{mn}$ 也达到 $O(m^{-2/(2+d)}+n^{-2/(2+d)})$。这样选择基学习器后，任取 $g$ 都可达到最优速率。

先给出证明需要的两个引理。

**引理 5。** 设 $\widehat\mu_0^m$ 仅基于对照组，$\widehat\mu_1^n$ 基于处理组，分别是近邻数为 $k_0,k_1$ 的 KNN 估计量。由定理 7 的假设，存在常数 $c$ 使

$$
\begin{aligned}
\mathbb{E} [\|\hat \mu_0^{m} - \mu_0\|^2]
	&\le 
	\frac{\sigma^2}{k_0} + c L^2 \left(\frac{k_0}{{m}}\right)^{2/d},
	\\
	\mathbb{E} [\|\hat \mu_1^{n} - \mu_1\|^2]
	&\le 
	\frac{\sigma^2}{k_1} + c L^2 \left(\frac{k_1}{{n}}\right)^{2/d},
\end{aligned}
$$

**证明。** 直接使用文献（21）的定理 6.2。

**引理 6。** 令 $x\in[0,1]^d$、$X_1,\ldots,X_n\overset{\mathrm{iid}}{\sim}\operatorname{Unif}([0,1]^d)$ 且 $d>2$。定义 $\widetilde X(x)$ 为 $x$ 的最近邻，存在常数 $c$，使任意 $n>0$ 满足

$$
\mathbb{E} \|\tilde{X}(x) - x\|^2 \le \frac{c}{n^{2/d}}.
$$

**证明。** 首先考察最近邻距离的尾概率。

$$
\begin{aligned}
\mathbb{P}( \| \tilde{X}(x) -  x \| \ge \delta ) 
	= (1 - \mathbb{P}(\|X_1 - x \| \le \delta)) ^ n \le (1 - \tilde c \delta^d) ^n
	\le e^{-\tilde c \delta^d n}.
\end{aligned}
$$

由此计算期望。

$$
\begin{aligned}
\mathbb{E} \|\tilde{X}(x)    & - x\|^2 
	=  
	\int_0^\infty  
	\mathbb{P}( \| \tilde{X}(x) -  x \| \ge \sqrt{\delta} ) 
	d\delta

	\le 
	\int_0^{d}
	e^{-\tilde c \delta^{d/2} {n}}
	d\delta    





















	\le 
	\frac{1 - \frac{1}{-d/2 + 1}}{(\tilde c{n})^{2/d}}.
\end{aligned}
$$

**定理 7 的证明。** 很多论证受文献（21、23）启发。这里仅分析 $\widehat\tau_1^{mn}$，$\widehat\tau_0^{mn}$ 的分析采用相同步骤。分解 $\widehat\tau_1^{mn}$ 得

$$
\begin{aligned}
\hat \tau_1^{mn}(x) 
	&= 
	\frac1{k_1}\sum_{i=1}^{k_1}
	\left[      
	Y^{1}_{(i,{n})}(x)
	- 
	\hat \mu^{m}_0 \left( X_{({i},{n})}^{1} (x) \right) 
	\right]

	=
	\hat\mu^{n}_1(x) - 
	\frac1{k_1}\sum_{i=1}^{k_1}
	\hat \mu^{m}_0 \left( X_{({i},{n})}^{1} (x) \right),
\end{aligned}
$$

其中 $(X^w_{(i,n_w)}(x),Y^w_{(i,n_w)}(x))_{i=1}^{n_w}$ 表示按 $\|X^w_{(i,n_w)}(x)-x\|$ 从小到大重排组 $w$ 的观测。于是第一阶段估计量可写为

$$
\begin{aligned}
\hat\mu_0^{m}(x) = \frac1{k_0}\sum_{i=1}^{k_0}Y^{0}_{(i,{m})}(x),
	\qquad\text{且}\qquad
	\hat\mu_1^{n}(x) = \frac1{k_1}\sum_{i=1}^{k_1}Y^{1}_{(i,{n})}(x),
\end{aligned}
$$

EMSE 可以用如下和式控制。

$$
\begin{aligned}
&\mathbb{E} [| \tau (\mathcal{X})- \hat \tau_1^{mn}(\mathcal{X}) |^2]
	\\=~&  
	\mathbb{E} \Big[\Big| 
	\mu_1(\mathcal{X}) 
	- \mu_0(\mathcal{X}) 
	- \hat \mu^{n}_1(\mathcal{X}) 
	+ \frac1{k_1}\sum_{i=1}^{k_1}\hat \mu^{m}_0(X^1_{(i,n)}(\mathcal{X})) 
	\Big|^2\Big]        
	\\\le~& 
	2\mathbb{E} \left[\left| 
	\mu_1(\mathcal{X}) 
	- \hat \mu^{n}_1(\mathcal{X})
	\right|^2\right]        
	+        
	2\mathbb{E} \Big[\Big| 
	\mu_0(\mathcal{X})  
	- \frac1{k_1}\sum_{i=1}^{k_1}\hat \mu^{m}_0(X^1_{(i,n)}(\mathcal{X})) 
	\Big|^2\Big].
\end{aligned}
$$

第一项对应第一阶段估计处理响应的回归问题，可以用引理 5 控制。

$$
\mathbb{E} [\|\mu_1 - \hat \mu_1^{n} \|^2]
	\le 
	\frac{\sigma^2}{k_1} + c_1 L^2 \left(\frac{k_1}{{n}}\right)^{2/d}.
$$

第二项更难处理，进一步拆分如下。

$$
  \frac12   \mathbb{E} \Big[\Big|
	\mu_0(\mathcal{X})  
	- \frac1{k_1}\sum_{i=1}^{k_1}\hat \mu^{m}_0(X^1_{(i,n)}(\mathcal{X})) 
	\Big|^2\Big]
$$

$$
\le~ 
	\mathbb{E} \Big[\Big|
	\mu_0(\mathcal{X})  
	-      \frac1{k_1k_0} \sum_{i=1}^{k_1} \sum_{j=1}^{k_0} \mu_0\Big(X^0_{(j,m)}(X^1_{(i,n)}(\mathcal{X}))\Big)
		\Big|^2\Big]
\tag{30}
$$

$$
+ ~ 
	\mathbb{E} \Big[\Big|
	\frac1{k_1k_0} \sum_{i=1}^{k_1} \sum_{j=1}^{k_0} \mu_0\Big(X^0_{(j,m)}(X^1_{(i,n)}(\mathcal{X}))\Big)
	- \frac1{k_1}\sum_{i=1}^{k_1}\hat \mu^{m}_0(X^1_{(i,n)}(\mathcal{X})) 
		\Big|^2\Big].
\tag{31}
$$

式（31）可如下取界。

$$
\begin{aligned}
[31] 
	= ~&
	\mathbb{E} \left(
	\frac1{k_1k_0} \sum_{i=1}^{k_1} \sum_{j=1}^{k_0} 
	\mu_0\Big(X^0_{(j,m)}(X^1_{(i,n)}(\mathcal{X}))\Big)
	- Y_{(j,m)}^0(X^1_{(i,n)}(\mathcal{X}))
	\right)^2
	\\ \le &
	\max_i \frac1{k^2_0} \sum_{j=1}^{k_0} \mathbb{E} \left(
	\mu_0\Big(X^0_{(j,m)}(X^1_{(i,n)}(\mathcal{X}))\Big)
	- Y_{(j,m)}^0(X^1_{(i,n)}(\mathcal{X}))
	\right)^2
	\\ = &
	\max_i \frac1{k^2_0} \sum_{j=1}^{k_0} \mathbb{E} \Bigg[ \mathbb{E} \bigg[\left( 
	\mu_0\Big(X^0_{(j,m)}(X^1_{(i,n)}(\mathcal{X}))\Big)
	- Y_{(j,m)}^0(X^1_{(i,n)}(\mathcal{X}))
	\right) ^2 \bigg\|\mathcal{D}, \mathcal{X}\bigg]\Bigg]

	\le 

	\frac{\sigma^2}{k_0}.
\end{aligned}
$$

最后的不等式来自在给定协变量后，最近邻的对照结果满足

$$
Y^0_{(j,m)}(x) \sim \mathcal{N}\left(\mu_0\left(X^0_{(j,m)}(x)\right), \sigma^2\right).
$$

接着为式（30）找上界。

$$
[30] 
	 \le          
	\mathbb{E} \Bigg( 
	\frac1{k_1k_0} \sum_{i=1}^{k_1} \sum_{j=1}^{k_0}
	\Big\|\mu_0(\mathcal{X})  
	-   \mu_0\Big(X^0_{(j,m)}(X^1_{(i,n)}(\mathcal{X}))\Big) 
	\Big\|
	\Bigg)^2
$$

$$
  \le 
	\mathbb{E} \Bigg(
	\frac1{k_1k_0} \sum_{i=1}^{k_1} \sum_{j=1}^{k_0} 
	L \Big\| \mathcal{X} - X^0_{(j,m)}(X^1_{(i,n)}(\mathcal{X})) 
	\Big\|    
	\Bigg)^2
$$

$$
  \le   
	L^2
	\frac1{k_1k_0} \sum_{i=1}^{k_1} \sum_{j=1}^{k_0} 
	\mathbb{E}  \Big\| \mathcal{X} - X^0_{(j,m)}(X^1_{(i,n)}(\mathcal{X})) 
	\Big\|^2
\tag{32}
$$

$$
  \le   
	L^2
	\frac1{k_1} \sum_{i=1}^{k_1} 
	\mathbb{E}  \Big\| 
	\mathcal{X} - X^1_{(i,n)}(\mathcal{X}) 
	\Big\|^2
\tag{33}
$$

$$
  +
	L^2
	\frac1{k_1k_0} \sum_{i=1}^{k_1} \sum_{j=1}^{k_0} 
	\mathbb{E}  \Big\| 
	X^1_{(i,n)}(\mathcal{X}) - X^0_{(j,m)}(X^1_{(i,n)}(\mathcal{X})) 
	\Big\|^2
\tag{34}
$$

式（32）由 Jensen 不等式得到。下面考察式（33）。把数据拆成 $A_1,\ldots,A_{k_1}$，前 $k_1-1$ 个集合各有 $\lfloor n/k_1\rfloor$ 条观测。令 $\widetilde X_{i,1}(x)$ 为 $A_i$ 中与 $x$ 最近的点，可以得出

$$
\begin{aligned}
\frac1{k_1} \sum_{i=1}^{k_1} 
	\mathbb{E}  \Big\| 
	\mathcal{X} - X^1_{(i,n)}(\mathcal{X}) 
	\Big\|^2 
	&\le
	\frac1{k_1} \sum_{i=1}^{k_1} 
	\mathbb{E}  \Big\| 
	\mathcal{X} - \tilde X_{i,1}(\mathcal{X}) 
	\Big\|^2 
	\\ & =
	\frac1{k_1} \sum_{i=1}^{k_1} 
	\mathbb{E} \bigg [ \mathbb{E}\Big[\Big\| 
	\mathcal{X} - \tilde X_{i,1}(\mathcal{X}) 
	\Big\|^2 \Big | \mathcal{X} \Big] \bigg]

	\le
	\frac{\tilde c}{\lfloor\frac{n}{k_1}\rfloor^{2/d}}.
\end{aligned}
$$

最后的不等式来自引理 6。用相同论证控制式（34），于是

$$
[30] 
	\le 
	L^2 \tilde c * 
	\left(
	\frac{1}{\lfloor\frac{n}{k_1}\rfloor^{2/d}} 
	+ 
	\frac{1}{\lfloor\frac{m}{k_0}\rfloor^{2/d}}
	\right) 
	\le
	2 \tilde c L^2 * 
	\left(
	\left(\frac{k_1}{n}\right)^{2/d} 
	+ 
	\left(\frac{k_0}{m}\right)^{2/d}
	\right).
$$

综合以上各项，

$$
\begin{aligned}
\mathbb{E} [| \tau (\mathcal{X})- \hat \tau_1^{mn}(\mathcal{X}) |^2] 
	
	
	
	
	
	
	
	
	
	
	
	&\le 
	2\frac{\sigma^2}{k_1} 
	+ 
	2(c_2 + 2\tilde c) L^2 \left(\frac{k_1}{{n}}\right)^{2/d}
	+
	2\frac{\sigma^2}{k_0} 
	+
	4 \tilde c  L^2  
	\left(\frac{k_0}{m}\right)^{2/d}
	\\&\le
	C\left(
	\frac{\sigma^2}{k_1} 
	+ 
	L^2 \left(\frac{k_1}{{n}}\right)^{2/d}
	+
	\frac{\sigma^2}{k_0} 
	+
	\left(\frac{k_0}{m}\right)^{2/d}
	\right)
\end{aligned}
$$

其中 $C=2\max(1,c_2+2\widetilde c,2\widetilde c)$。取定理 7 所给的 $k_0,k_1$，得到式（29）的速率。

> **译注**　原文式（33）、（34）分开约束两段距离时，在一般欧氏距离下使用 $(u+v)^2\le2u^2+2v^2$ 会多一个常数 2，速率不变。后续未编号式中的 $n_2,k_2$ 按上下文对应对照组的 $m,k_0$。

- <a id="f7"></a> **7.** 不假设同一单位的 $\varepsilon_{0i}$ 与 $\varepsilon_{1i}$ 独立。[返回定义 4](#f7r)

## 附录 J　伪代码

以下为本文算法的伪代码。$Y^0,Y^1$ 分别表示对照组与处理组的观测结果，例如 $Y_i^1$ 是处理组第 $i$ 个单位的观测结果。$X^0,X^1$ 分别是对照单位和处理单位的特征，$X_i^1$ 是处理组第 $i$ 个单位的特征向量。$M_k(Y\sim X)$ 表示估计 $x\mapsto\mathbb E[Y\mid X=x]$ 的回归估计量，可以是任意回归或机器学习估计器，也可以是黑盒算法。

### 算法 1　T-learner

输入 $X,Y,W$。

1. 拟合 $\widehat\mu_0=M_0(Y^0\sim X^0)$。
2. 拟合 $\widehat\mu_1=M_1(Y^1\sim X^1)$。
3. 输出 $\widehat\tau(x)=\widehat\mu_1(x)-\widehat\mu_0(x)$。

$M_0,M_1$ 为机器学习或回归算法，二者可以不同。

### 算法 2　S-learner

输入 $X,Y,W$。

1. 拟合 $\widehat\mu=M(Y\sim(X,W))$。
2. 输出 $\widehat\tau(x)=\widehat\mu(x,1)-\widehat\mu(x,0)$。

$M(Y\sim(X,W))$ 表示把 $W$ 当成 0–1 特征来估计 $(x,w)\mapsto\mathbb E[Y\mid X=x,W=w]$。

### 算法 3　X-learner

输入 $X,Y,W,g$。

1. 拟合响应函数 $\widehat\mu_0=M_1(Y^0\sim X^0)$、$\widehat\mu_1=M_2(Y^1\sim X^1)$。
2. 构造填补效应 $\widetilde D_i^1=Y_i^1-\widehat\mu_0(X_i^1)$、$\widetilde D_i^0=\widehat\mu_1(X_i^0)-Y_i^0$。
3. 分别拟合 $\widehat\tau_1=M_3(\widetilde D^1\sim X^1)$、$\widehat\tau_0=M_4(\widetilde D^0\sim X^0)$。
4. 加权平均并输出 $\widehat\tau(x)=g(x)\widehat\tau_0(x)+(1-g(x))\widehat\tau_1(x)$。

选择 $g(x)\in[0,1]$ 时可以使 $\widehat\tau(x)$ 的方差最小。有时可估计 $\operatorname{Cov}(\widehat\tau_0(x),\widehat\tau_1(x))$，据此计算最佳 $g$。作者实际使用倾向得分估计作为 $g$ 也有良好经验。

### 算法 4　F-learner

输入 $X,Y,W$。

1. 用 $\widehat e=M_e[W\sim X]$ 估计倾向得分。
2. 构造 $Y_i^*=Y_i\{W_i-\widehat e(X_i)\}/\{\widehat e(X_i)[1-\widehat e(X_i)]\}$。
3. 以 $Y_i^*$ 为目标拟合 $\widehat\tau=M_\tau(Y^*\sim X)$。

### 算法 5　U-learner

输入 $X,Y,W$。

1. 用 $\widehat\mu_{\mathrm{obs}}=M_{\mathrm{obs}}(Y^{\mathrm{obs}}\sim X)$ 估计观测结果模型。
2. 估计 $\widehat e=M_e[W\sim X]$。
3. 构造 $R_i=(Y_i-\widehat\mu_{\mathrm{obs}}(X_i))/(W_i-\widehat e(X_i))$。
4. 以 $R_i$ 为目标拟合 $\widehat\tau=M_\tau(R\sim X)$。

### 算法 6　Bootstrap 置信区间 1

输入训练数据特征 $x$、处理向量 $w$、观测结果 $y$ 与目标点 $p$。

1. 设 $S_0=\{i:w_i=0\}$、$S_1=\{i:w_i=1\}$、$n_0=\#S_0$、$n_1=\#S_1$。
2. 对 $b=1,\ldots,B$：
   1. 从 $S_0$ 有放回抽取 $n_0$ 个索引，从 $S_1$ 有放回抽取 $n_1$ 个索引，拼成向量 $s_b^*$。
   2. 取 $x_b^*=x[s_b^*]$、$w_b^*=w[s_b^*]$、$y_b^*=y[s_b^*]$。
   3. 在重抽样数据上训练学习器并预测 $\widehat\tau_b^*(p)=\operatorname{learner}(x_b^*,w_b^*,y_b^*)(p)$。
3. 在原数据上计算 $\widehat\tau(p)=\operatorname{learner}(x,w,y)(p)$。令 $\sigma=\operatorname{sd}(\{\widehat\tau_b^*(p)\}_{b=1}^B)$。
4. 返回 $(\widehat\tau(p)-q_{\alpha/2}\sigma,\ \widehat\tau(p)+q_{1-\alpha/2}\sigma)$。

原伪代码采用 R 记号，其中 $c()$ 表示将实参拼成向量。返回式沿用原文分位数标记。若 $q_u$ 用通常的标准正态下侧 $u$ 分位数，左端应为 $\widehat\tau(p)+q_{\alpha/2}\sigma$。

### 算法 7　Bootstrap 置信区间 2

输入训练数据特征 $x$、处理向量 $w$、观测结果 $y$ 与目标点 $p$。

1. 设 $S_0=\{i:w_i=0\}$、$S_1=\{i:w_i=1\}$、$n_0=\#S_0$、$n_1=\#S_1$。
2. 对 $b=1,\ldots,B$：
   1. 分别从 $S_0,S_1$ 有放回抽取 $n_0,n_1$ 个索引，拼成 $s_b^*$。
   2. 取 $x_b^*=x[s_b^*]$、$w_b^*=w[s_b^*]$、$y_b^*=y[s_b^*]$。
   3. 计算 $\widehat\tau_b^*(p)=\operatorname{learner}(x_b^*,w_b^*,y_b^*)(p)$。
3. 令 $\widetilde\tau(p)=B^{-1}\sum_{b=1}^B\widehat\tau_b^*(p)$。
4. 对每个 $b=1,\ldots,B$，$j=1,\ldots,n$，计算

$$
S^*_{bj}=\#\{k:s_b^*[k]=j\}.
$$

5. 对每个 $j$，设 $\overline{S^*_{\cdot j}}=B^{-1}\sum_{b=1}^B S^*_{bj}$，并计算

$$
\operatorname{Cov}_j=B^{-1}\sum_{b=1}^B
(\widehat\tau_b^*(p)-\widetilde\tau(p))(S^*_{bj}-\overline{S^*_{\cdot j}}).
$$

6. 令 $\sigma=(\sum_{j=1}^n\operatorname{Cov}_j^2)^{1/2}$。
7. 返回 $(\widetilde\tau(p)-q_{\alpha/2}\sigma,\ \widetilde\tau(p)+q_{1-\alpha/2}\sigma)$。

这一版 Bootstrap 由文献（36）提出。$j$ 遍历训练样本索引，分位数约定同算法 6。

### 算法 8　蒙特卡洛偏差近似

输入全体数据的特征 $x$、处理向量 $w$、对照潜在结果 $y(0)$ 和处理潜在结果 $y(1)$、测试集以外的索引 $S$、训练集索引 $S_T$、目标点 $p$ 与真实效应 $\tau(p)$。

1. 对 $i=1,\ldots,1000$：
   1. 无放回重排原指派得到 $w_i=\operatorname{sample}(w,\mathrm{replace}=F)$。
   2. 根据新指派确定观测结果 $y_i=y(1)w_i+y(0)(1-w_i)$。
   3. 从 $S$ 均匀无放回抽取 50,000 条训练观测。

$$
\begin{aligned}
s_i^*&=\operatorname{sample}(S,\mathrm{replace}=F,\mathrm{size}=50000),\\
w_i^*&=w_i[s_i^*],\quad x_i^*=x[s_i^*],\quad y_i^*=y_i[s_i^*].
\end{aligned}
$$

   4. 计算 $\widehat\tau_i^*(p)=\operatorname{learner}(x_i^*,w_i^*,y_i^*)(p)$。

2. 令 $\bar\tau^*(p)=1000^{-1}\sum_{i=1}^{1000}\widehat\tau_i^*(p)$。
3. 返回 $\bar\tau^*(p)-\tau(p)$。

该算法用于潜在结果和 CATE 函数已知的模拟。$S$ 和 $S_T$ 不同，因为训练集只是全部数据中的 50,000 条观测。

### 算法 9　Bootstrap 估计偏差

输入训练集特征 $x$、指派 $w$、观测结果 $y$ 与目标点 $p$。

1. 设 $S_0=\{i:w_i=0\}$、$S_1=\{i:w_i=1\}$、$n_0=\#S_0$、$n_1=\#S_1$。
2. 对 $b=1,\ldots,B$：
   1. 从两组分别有放回抽取 $n_0,n_1$ 个索引，拼成 $s_b^*$。
   2. 取 $x_b^*=x[s_b^*]$、$w_b^*=w[s_b^*]$、$y_b^*=y[s_b^*]$。
   3. 计算 $\widehat\tau_b^*(p)=\operatorname{learner}(x_b^*,w_b^*,y_b^*)(p)$。
3. 在原样本上计算 $\widehat\tau(p)=\operatorname{learner}(x,w,y)(p)$。
4. 令 $\bar\tau^*(p)=B^{-1}\sum_{i=1}^B\widehat\tau_i^*(p)$。
5. 返回 $\bar\tau^*(p)-\widehat\tau(p)$。
