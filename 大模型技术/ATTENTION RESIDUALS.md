# 注意力残差

*Attention Residuals*

**作者**　Kimi Team（完整贡献者见附录 A）。

**版本**　技术报告，arXiv:2603.15031v1，2026 年 3 月 16 日。

[原论文 PDF](ATTENTION%20RESIDUALS.pdf) · [论文详解](ATTENTION%20RESIDUALS%20-%20%E8%AF%A6%E8%A7%A3.html) · [项目代码](https://github.com/MoonshotAI/Attention-Residuals)

## 摘要

现代大语言模型普遍使用带 PreNorm [60] 的残差连接 [12]，以固定单位权重累加各层输出。这种均匀聚合使隐藏状态的幅度随深度增长，逐步稀释单层的贡献 [27]。本文提出注意力残差（Attention Residuals，AttnRes），在此前所有层输出上做 softmax 注意力，让各层用随内容变化的权重选择性地聚合表示。大规模训练时读取全部前置层会产生显存和通信开销，因此进一步提出 Block AttnRes，把层划分为块，改为对块级表示做注意力，在保留 Full AttnRes 大部分收益的同时降低内存需求。结合基于缓存的流水线通信和两阶段计算，Block AttnRes 可在开销很小的情况下替换标准残差。

缩放律实验表明，改进在不同模型规模上保持一致；消融结果支持沿深度按内容选择信息的价值。作者还把 AttnRes 用于 Kimi Linear [69]，模型共 480 亿参数、每 token 激活约 30 亿参数，在 1.4 万亿 token 上预训练。AttnRes 缓解了 PreNorm 的稀释效应，使各深度的输出幅度和梯度分布更均匀，并在评测任务中达到或超过基线。

![标准残差、Full AttnRes 与 Block AttnRes](ATTENTION%20RESIDUALS_files/figure-01.png)

*图 1　方案概览。（a）标准残差进行均匀累加。（b）Full AttnRes 选择性地混合前面所有层的输出。（c）Block AttnRes 以块为单位保存历史，把内存从 $O(Ld)$ 降到 $O(Nd)$。*

## 1 引言

标准残差是现代大语言模型的基本组件 [12, 35, 51, 9]。更新 $h_l=h_{l-1}+f_{l-1}(h_{l-1})$ 提供一条恒等映射，使梯度能够绕过变换，从而稳定训练深层网络。残差还定义跨层信息聚合。展开递推可见，每层接到前面全部层输出的单位权累加。序列混合与专家路由已采用可学习的输入依赖权重 [53, 20, 9]，但这个深度方向的聚合缺少选择或抑制特定层的机制。

采用 PreNorm [60] 后，不加权累加让隐藏状态的幅度随深度增长，论文讨论的尺度为 $O(L)$，单层贡献逐渐被稀释 [27]。早期信息埋在混合结果里，无法选择性取出；实证中剪掉相当比例的层也可能只损失很少能力 [11]。缩放残差通路 [54] 和多流递推 [72] 仍以加法递推为核心，而引入跨层直接访问 [36, 56] 面临扩展难题。这与注意力出现前 RNN 在序列上的局限类似。

本文利用深度累加与 RNN 时间递推的对偶关系，将 $h_l=\sum_i v_i$ 换成 $h_l=\sum_i\alpha_{i\to l}v_i$。各层仅增加一个可学习的 $d$ 维伪查询 $w_l$ 来产生 softmax 权重。这样可以按内容检索此前深度上的表示。第 6 节还表明，标准残差和以前的递推变体可解释为深度轴上的线性注意力，AttnRes 则推广到 softmax 注意力。

普通训练原本就会为了反向传播保留层输出，因此 Full AttnRes 增量开销很小。规模扩大后，激活重算和流水线并行要求保留原本可释放的激活，并跨阶段通信。Block AttnRes 将 $L$ 层分成 $N$ 块，块内求和得到摘要，只对块摘要使用跨块注意力，把存储和通信降至 $O(Nd)$。配套基础设施使该方案可作为标准残差的替换。

缩放律实验中，Block AttnRes 的损失可达到使用约 1.25 倍算力训练的基线水平。在 Kimi Linear 480 亿参数模型和 1.4 万亿 token 上，输出幅度不再持续随深度增长，梯度分布更均匀，下游任务表现达到或超过基线。本文的贡献包括 AttnRes 与块级变体、跨阶段缓存和采用在线 softmax [31] 的两阶段推理，以及缩放律、消融和大模型评测。典型推理负载测得额外延迟小于 2%。

## 2 研究动机

**记号。** 输入张量形状为 $B\times T\times d$，$B$ 是批大小，$T$ 是序列长，$d$ 是隐藏维度。公式按单个 token 表示，$h_l\in\mathbb R^d$ 是第 $l$ 层输入，$l=1,\ldots,L$，$h_1$ 为 token 嵌入，$f_l$ 为该层变换。Transformer 的自注意力与 MLP 分别计为一层。

### 2.1 通过残差训练深层网络

标准残差更新 $h_l=h_{l-1}+f_{l-1}(h_{l-1})$。展开后有 $h_l=h_1+\sum_{i=1}^{l-1}f_i(h_i)$。恒等映射为信息和梯度提供直接路径。反向传播的链式乘积为

$$
\frac{\partial\mathcal L}{\partial h_l}=
\frac{\partial\mathcal L}{\partial h_L}\cdot
\prod_{j=l}^{L-1}\left(I+\frac{\partial f_j}{\partial h_j}\right).
$$

乘积展开后包含恒等项和由雅可比矩阵组成的高阶项，所以无论深度如何都有直接梯度路径。

Highway [45] 加入可学习的逐元素门控，

$$
h_l=(1-g_l)\odot h_{l-1}+g_l\odot f_{l-1}(h_{l-1}),
\qquad g_l\in[0,1]^d.
$$

这和标准残差都可写成 $h_l=\alpha_l h_{l-1}+\beta_l f_{l-1}(h_{l-1})$，其中标准形式取双系数为 1，Highway 取 $\alpha_l=1-g_l,\ \beta_l=g_l$。

两类方法都只直接接收前一层压缩状态。其局限是：自注意力和 MLP 等层不能各自读取更适合的历史混合；聚合时丢失的信息之后无法单独恢复；较深层为了在已累加的残差中发挥作用，往往学出越来越大的输出，可能影响稳定性。这促使我们采用能选择先前层输出的机制。

## 3 注意力残差：统一看待时间与深度

RNN 把序列历史压进一个状态，残差递推则把先前深度压进 $h_l$。Transformer 用注意力替换时间递推，允许一个位置按内容读取前面位置 [3, 52]。沿深度引入同样的思路。

$$
h_l=\alpha_{0\to l}h_1+\sum_{i=1}^{l-1}\alpha_{i\to l}f_i(h_i),
\qquad \sum_{i=0}^{l-1}\alpha_{i\to l}=1.\tag{1}
$$

序列长度可达百万 token，而深度通常小于 1,000 层，因此在深度上做 $O(L^2)$ 注意力可行。本文称之为 AttnRes。

### 3.1 完整注意力残差

令非负核 $\phi$ 按查询 $q_l$ 与键 $k_i$ 生成权重 [23, 70]。不同核可恢复不同残差变体（第 6.2 节）。本文选择 $\phi(q,k)=\exp(q^\top\mathrm{RMSNorm}(k))$ [66]，归一化后是深度 softmax。

$$
\alpha_{i\to l}=\frac{\phi(q_l,k_i)}{\sum_{j=0}^{l-1}\phi(q_l,k_j)}.\tag{2}
$$

$$
q_l=w_l,\qquad k_i=v_i=\begin{cases}
h_1,&i=0,\\
f_i(h_i),&1\le i\le l-1.
\end{cases}\tag{3}
$$

$w_l$ 是该层独立的可学习向量。RMSNorm 对键做归一化，避免幅度大的层垄断权重，值仍用原来的向量。该层的输入为

$$
h_l=\sum_{i=0}^{l-1}\alpha_{i\to l}v_i.\tag{4}
$$

这是 Full AttnRes。每个 token 的算术量是 $O(L^2d)$，存储先前层输出用 $O(Ld)$。由于深度比序列长小得多，算术量相对有限。常规反向传播本就保留层激活；用激活重算与流水线并行时，原本能释放的层输出需要显式保留，且每个输出都要跨阶段传输。

关键设计是伪查询 $w_l$ 与当前层前向状态无关。把 $L$ 层分成 $N$ 个计算组，每组 $S$ 层，可提前批处理组内所有层与此前组的注意力，将每层推理的 I/O 从 $O(Ld)$ 降为 $O((S+N)d)$。本地批处理无法减少流水线仍需传输全部层输出的成本，由此引出使用块摘要的结构。作者预计互连改进后 Full AttnRes 的跨设备传输会更实用。

### 3.2 分块注意力残差

将 $L$ 层划为 $N$ 个块。假设能整除，每块有 $S=L/N$ 层；不整除时末块保留剩余层。块 $n$ 包含的层索引集为 $\mathcal B_n$，块表示由其中层输出相加。

$$
b_n=\sum_{j\in\mathcal B_n}f_j(h_j).\tag{5}
$$

记 $b_n^i$ 为其中前 $i$ 层的部分和。整块时 $b_n=b_n^S$，末块不完整则用其最后部分和。核中的 RMSNorm 同样防止完整块和部分和幅度不同而扭曲注意力权重。

令 $b_0=h_1$，始终保留 token 嵌入。块 $n$ 中第 $i$ 层的值矩阵为

$$
V=\begin{cases}
[b_0,b_1,\dots,b_{n-1}]^\top,&i=1,\\
[b_0,b_1,\dots,b_{n-1},b_n^{i-1}]^\top,&i\ge2.
\end{cases}\tag{6}
$$

键与权重仍按式（3）、（2）计算。全网首层接收 token 嵌入，每块首层只注意已完成块与嵌入，后续层同时可用当前块的部分和。末尾输出层聚合全部 $N$ 个块。

![Block AttnRes 的 PyTorch 风格伪代码](ATTENTION%20RESIDUALS_files/figure-02.png)

*图 2　分块注意力残差的 PyTorch 风格伪代码。block_attn_res 用学习到的 $w_l$ 对块表示做 softmax，forward 更新块内部分和与历史块列表。块的层数把自注意力、MLP 分开计数。*

伪代码先堆叠历史块与当前部分和，RMSNorm 得到键，伪查询与键点积并沿块维度 softmax，对原始值加权求和。每个 Transformer 块先算自注意力，再算 MLP；两种子层各有伪查询，输出相加进入当前部分和，完成一个 AttnRes 块时冻结该块表示并开始累加下一个块。

按 token 缓存的历史表示从 $O(L)$ 降为 $O(N)$。块与块之间的交互规模随 $N^2$ 增长，而逐层计算块级权重的直接实现仍需 $O(LN)$ 次匹配，见第 4.2 节与第 7 节。$N=L$ 恢复 Full AttnRes。$N=1$ 时各层只能读取嵌入和同块部分和，接近标准残差的访问结构，同时仍有注意力权重。经验上约 8 块能保留大部分收益。固定块数也限制了深度方向的缓存大小，两阶段计算可用在线 softmax 精确合并块间与块内结果。

## 4 基础设施设计

大规模训练中要将块表示沿流水线传播。推理时反复读历史块增加延迟，长上下文预填充放大缓存。作者采用跨阶段缓存、两阶段计算及按序列切分的预填充。

### 4.1 训练

小规模时，反传本就需要激活。大规模时的主要问题是流水线：标准残差在相邻阶段间只传一个固定大小的隐藏状态 [18]，Full AttnRes 需要传 $L$ 个层输出，Block AttnRes 将来源缩至 $N$ 个，但每次仍发送完整历史会重复通信。

在交错流水线 [33] 中，设 $P$ 为物理阶段数，每个有 $V$ 个虚拟阶段，平均每物理阶段的一个分块产生 $N_p$ 个 $d$ 维块表示。共有 $C=PV$ 个流水线分块。若第 $j$ 个分块每次都传累计 $jN_p$ 块，每 token 通信成本为

$$
\mathrm{Comm}_{\mathrm{naive}}=\sum_{j=1}^{C-1}jN_p d=\frac{C(C-1)}2 N_p d.\tag{7}
$$

每个物理阶段可缓存此前虚拟阶段已收到的块。首个虚拟阶段照常传输。后续仅传接收端上一次执行以来新增的约 $PN_p$ 个表示，通信变为

$$
\mathrm{Comm}_{\mathrm{cached}}=\frac{P(P-1)}2 N_p d+(V-1)P^2N_p d.\tag{8}
$$

阶段过渡的峰值成本从 $O(C)$ 降至 $O(P)$，改善因子为 $V$，稳态 1F1B 中可与计算重叠。反向传播可采用同样的优化。块边界不要求与物理阶段对齐。

![使用跨阶段缓存的交错流水线](ATTENTION%20RESIDUALS_files/figure-03.png)

*图 3　4 个物理 rank、每 rank 2 个虚拟阶段。斜线框是之前缓存的块。第二虚拟阶段仅传增量，示例省去 6 次冗余传输。*

跨阶段缓存让每个块在本地各虚拟阶段间只保存一次，相对标准逐层激活缓存较小。激活检查点可不保留跨块中间结果，保存的输入与被替换的隐藏状态大小相同。未开启流水线并行时训练额外耗时很小；开启时测得端到端开销低于 4%。

### 4.2 推理

Full 与 Block AttnRes 均可批处理块间查询，再顺序处理块内依赖。对 Full 方案，这仅改变执行调度，见附录 B；Block 还将实际保存的表示由 $L$ 个降到 $N$ 个。

**两阶段计算。** 对每层朴素扫描历史块会产生 $O(LN)$ 次读取。由于块内全部 $S$ 个伪查询提前已知，可以用一次矩阵乘法处理它们，复用已完成块。

1. 并行算当前块内所有层对前面已完成块的注意力。为每层保留以局部最大值平移后的未归一化加权值 $o^{(1)}$、最大分数 $m^{(1)}$ 和归一化和 $\ell^{(1)}$，即 softmax 的统计量。
2. 块内顺序执行，计算每层对当前部分和的对应统计量 $o^{(2)},m^{(2)},\ell^{(2)}$。令 $m=\max(m^{(1)},m^{(2)})$，把两部分重新缩放到同一数值基准，再一起归一化。

$$
h_l=\frac{e^{m^{(1)}-m}o^{(1)}+e^{m^{(2)}-m}o^{(2)}}
{e^{m^{(1)}-m}\ell^{(1)}+e^{m^{(2)}-m}\ell^{(2)}}.
$$

*算法 1　块 $n$ 的两阶段计算。输入该块全部查询和历史块表示。首层无部分和，用 $o^{(1)}/\ell^{(1)}$。处理第 $i$ 层后用 $b_n^{i+1}=b_n^i+f_l(h_l)$ 更新部分和，从 $b_n^0=0$ 开始。*

在线 softmax 合并是逐元素操作 [31]，可与周围算子融合。因为块间读取按 $S$ 层摊销，Block 每层读取 $(N/S+3)d$，写入 $2d$。第一阶段还可与块首层部分计算重叠，典型上线推理负载的整体延迟增量低于 2%。

| 方法 | 操作 | 读 | 写 | 总 I/O | 典型值 |
| --- | --- | --- | --- | --- | --- |
| 标准残差 | 合并残差 | $2d$ | $d$ | $3d$ | $3d$ |
| mHC（$m$ 流） | 计算 $\alpha_l,\beta_l,A_l$ | $md$ | $m^2+2m$ |  |  |
| mHC | 应用 $\alpha_l$ | $md+m$ | $d$ |  |  |
| mHC | 应用 $\beta_l$ | $d+m$ | $md$ |  |  |
| mHC | 应用 $A_l$ | $md+m^2$ | $md$ |  |  |
| mHC | 合并残差 | $2md$ | $md$ | $(8m+2)d+2m^2+4m$ | $34d$ |
| Full AttnRes | 阶段 1（摊销） | $(N-1)d$ | $d$ |  |  |
| Full AttnRes | 阶段 2 | $(S-1)d$ | $d$ | $(S+N)d$ | $24d$ |
| Block AttnRes | 阶段 1（摊销） | $(N/S)d$ | $d$ |  |  |
| Block AttnRes | 阶段 2 | $3d$ | $d$ | $(N/S+5)d$ | $5.5d$ |

*表 1　每 token、每层的残差机制内存访问，不含 $f_l$ 内部 I/O。典型设置 $L=128,N=8,S=16,m=4$。*

**节省内存的预填充。** 预填充需要缓存 $NTd$ 个元素。原文例子中 128K 序列、8 块需要 15 GB。作者在 $P$ 台张量并行设备间按序列维切分，第一阶段可在各自分片并行做。第二阶段将在线 softmax 合并放进标准 TP 集合通信路径，先 reduce-scatter，再本地合并，最后 all-gather 重建，也可与 RMSNorm 等算子融合。每台设备只保留 $N(T/P)d$，示例降至约 1.9 GB。加 16K 分段预填充，额外成本进一步降到每台低于 0.3 GB。

## 5 实验

**架构。** 基于 Kimi Linear [69]，是沿用 Moonlight [28] 与 DeepSeek-V3 [9] 设计的混合专家 Transformer，以 3∶1 交错使用 Kimi Delta Attention（KDA）与 Multi-Head Latent Attention（MLA），每个后面接 MoE 前馈层。对比只改变残差，各模型的深度、隐藏维度、专家路由和 MLP 相同。每层只新增一个 RMSNorm 和一个 $d$ 维向量。伪查询全部零初始化，使所有来源初始得分相等，结果为等权平均，作者观察到这样可避免训练波动。

### 5.1 缩放律

测试五种规模。每种规模有 PreNorm 基线、Full AttnRes 和约 8 块的 Block AttnRes，并列出 mHC(-lite) [64]。上下文 8,192 token，学习率余弦衰减。各规模共享按基线选定的超参，目的是公平对比，并保留基线原有调优优势。拟合 $\mathcal L=A C^{-\alpha}$ [22, 15]，$C$ 的单位为 PFLOP/s-days。

| 激活参数 | token 数 | $L_b$ | 头数 | $d_{\rm model}$ | $d_{\rm ff}$ | 学习率 | 批大小 | 基线 | Block | Full | mHC(-lite) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 194M | 38.7B | 12 | 12 | 896 | 400 | $2.99\times10^{-3}$ | 192 | 1.931 | 1.909 | 1.899 | 1.906 |
| 241M | 45.4B | 13 | 13 | 960 | 432 | $2.80\times10^{-3}$ | 256 | 1.895 | 1.875 | 1.874 | 1.869 |
| 296M | 62.1B | 14 | 14 | 1024 | 464 | $2.50\times10^{-3}$ | 320 | 1.829 | 1.809 | 1.804 | 1.807 |
| 436M | 87.9B | 16 | 16 | 1168 | 528 | $2.20\times10^{-3}$ | 384 | 1.766 | 1.746 | 1.737 | 1.747 |
| 528M | 119.0B | 17 | 17 | 1264 | 560 | $2.02\times10^{-3}$ | 432 | 1.719 | 1.693 | 1.692 | 1.694 |

*表 2　五种模型规模的配置、超参和验证损失。MoE 激活参数不含嵌入，$L_b=L/2$ 为 Transformer 块数。*

![注意力残差的缩放律](ATTENTION%20RESIDUALS_files/figure-04.png)

*图 4　基线、Full 与 Block 的验证损失拟合曲线。两种注意力残差在各规模均低于基线。*

拟合分别为 $\mathcal L_{\rm base}=1.891C^{-0.057}$、$\mathcal L_{\rm block}=1.870C^{-0.058}$、$\mathcal L_{\rm full}=1.865C^{-0.057}$。斜率相近，各预算下 AttnRes 的损失较低。以拟合曲线上的 5.6 PFLOP/s-days 为例，Block 为 1.692，基线为 1.714，可用约 1.25 倍基线算力解释这一差值。最大实测规模下 Block 与 Full 相差 0.001。mHC(-lite) 的损失接近 Block；典型逐层残差 I/O 却是 $34d$，Block 为 $5.5d$。

### 5.2 主实验结果

**训练配方。** 最大模型为 Kimi Linear 48B 配置，27 个 Transformer 块（54 个子层），每 token 从 256 个路由专家中激活 8 个，另有 1 个共享专家，共 480 亿参数及 30 亿激活参数。Block AttnRes 每块 6 个子层，产生 9 个块，加嵌入共 10 个深度来源。

沿用 Kimi Linear 的 1.4 万亿 token 方案 [69]。上下文为 4,096 token，采用 Muon [28] 和预热—稳定—衰减（WSD）[16]，全局批大小 800 万 token。先在 1 万亿 token 上做 WSD 预训练，再按 Moonlight 的退火配方 [28] 用约 4,000 亿高质量 token 进行中期训练。随后逐步加长到 32K。由于混合 KDA/MLA，其中 MLA 不使用位置编码（NoPE）[61]，扩长不需 YaRN [37] 或调整注意力温度。

![基线和 Block AttnRes 的训练动态](ATTENTION%20RESIDUALS_files/figure-05.png)

*图 5　（a）训练中的验证损失。（b）训练结束时各 Transformer 块的输出幅度。（c）梯度幅度。*

**训练动态。** 在 1 万亿 token 的对比上，AttnRes 的验证损失始终更低，衰减阶段差距扩大。基线较深层要用更大的输出抵抗累加幅度增长，体现 PreNorm 稀释 [60, 27]。块方案把增长限制在块内，跨块按权重聚合，呈有界的周期变化。基线的前层梯度明显偏大；Block 的 softmax 使各来源竞争概率质量，测得梯度分布更均匀。

| 类别 | 评测 | 基线 | AttnRes |
| --- | --- | ---: | ---: |
| 通用 | MMLU | 73.5 | **74.6** |
| 通用 | MMLU-Pro | 52.2 | 52.2 |
| 通用 | GPQA-Diamond | 36.9 | **44.4** |
| 通用 | BBH | 76.3 | **78.0** |
| 通用 | ARC-Challenge | 64.6 | **65.7** |
| 通用 | HellaSwag | 83.2 | **83.4** |
| 通用 | TriviaQA | 69.9 | **71.8** |
| 数学与代码 | GSM8K | 81.7 | **82.4** |
| 数学与代码 | MGSM | 64.9 | **66.1** |
| 数学与代码 | Math | 53.5 | **57.1** |
| 数学与代码 | CMath | 84.7 | **85.1** |
| 数学与代码 | HumanEval | 59.1 | **62.2** |
| 数学与代码 | MBPP | 72.0 | **73.9** |
| 中文 | CMMLU | 82.0 | **82.9** |
| 中文 | C-Eval | 79.6 | **82.5** |

*表 3　沿用同一预训练配方后的下游结果。*

按 Kimi Linear 的协议 [69] 测三个方向。通用理解与推理由 MMLU [13]、MMLU-Pro Hard [55]、GPQA-Diamond [41]、BBH [48]、ARC-Challenge [6]、HellaSwag [65]、TriviaQA [21] 评估。数学与代码包括 GSM8K [7]、MGSM [44]、Math [25]、CMath [14]、HumanEval [5]、MBPP [1]。中文包括 CMMLU [26] 和 C-Eval [19]。Block 持平或优于基线，较大的变化包括 GPQA-Diamond +7.5 分、数学 +3.6 分、HumanEval +3.1 分。MMLU 与 TriviaQA 分别高 1.1 和 1.9 分。作者据此认为，后层按需读取早期表示有助于组合式、多步任务。

### 5.3 消融

在表 2 的 16 头模型上，统一超参和预算。PreNorm 的损失为 1.766。DenseFormer [36] 直接读取前层，但使用训练后固定且与输入无关的系数，损失 1.767。mHC [59] 用多流学习混合矩阵，降至 1.747。Full 和 Block 各层仅加单个查询向量，结果为 1.737 和 1.746。

| 方案 | 验证损失 |
| --- | ---: |
| 基线（PreNorm） | 1.766 |
| DenseFormer [36] | 1.767 |
| mHC [59] | 1.747 |
| Full AttnRes | 1.737 |
| Full，查询依赖当前输入 | 1.731 |
| Full，输入无关的可学习权重 | 1.749 |
| Full，sigmoid | 1.741 |
| Full，移除键的 RMSNorm | 1.743 |
| SWA：嵌入 + 最近 8 层 | 1.764 |
| Block（$S=4$） | 1.746 |
| Block，16 头聚合 | 1.752 |
| Block，移除键的 RMSNorm | 1.750 |

*表 4　注意力残差的组件消融。原表标题中的 16 层对应 16 个 Transformer 块，每块含自注意力和 MLP。*

**跨层访问。** 滑动窗口只保留嵌入与最近 8 层，损失 1.764，改善小于 Full 与 Block，表明远距离深度来源也重要。Block 的 $S=2,4,8$ 约为 1.746，增至 $S=16,32$ 时逐步回到基线。实践固定约 8 块以控制基础设施开销。

![块大小对验证损失的影响](ATTENTION%20RESIDUALS_files/figure-06.png)

*图 6　改变块大小 $S$ 的验证损失。$S=1$ 即 Full AttnRes。*

**组件。** 由当前隐藏状态投影得到输入依赖的查询可进一步降至 1.731，但需要每层 $d\times d$ 投影且推理须顺序读，因此默认用静态可学习查询。把查询和键换成输入无关的可学习系数会把损失增至 1.749。换成 sigmoid 产生 1.741，作者将差异归于 softmax 强制各来源竞争。对 Block 使用 16 个深度聚合头使损失从 1.746 变为 1.752，说明这一实验中各通道可共享同一种深度混合。移除 RMSNorm 两种结构均退化；在块汇总尺度差异大的情况下，归一化能避免较大向量主导权重。

### 5.4 分析

#### 5.4.1 最优架构

固定训练算力约 $6.5\times10^{19}$ FLOPs、激活参数约 $2.3\times10^8$，按内部观察把每专家的 $d_{\rm ff}/d_{\rm model}$ 固定在约 0.45。对宽深比 $d_{\rm model}/L_b\in\{15,30,45,60,75\}$ 与头数深度比 $H/L_b\in\{0.3,0.4,0.5,0.6,0.7\}$ 做 25 点网格比较。

![固定算力下的架构网格](ATTENTION%20RESIDUALS_files/figure-07.png)

*图 7　各宽深比与注意力头数深度比下的验证损失，星号为图中标注的最优点。*

两种方法在测试区间较宽及头数深度比约 0.3 时损失较低。25 个配置中 AttnRes 都领先，幅度为 0.019–0.063。报告依据图中星号将基线最优概括为宽深比约 60、损失 1.847，AttnRes 最优为约 45、损失 1.802。固定预算下，较低宽深比意味着网络更深、更窄。作者据此认为 AttnRes 能更充分利用深度，但更深的网络也可能因逐层执行增加推理延迟 [39]，具体部署仍需要一起看成本。

#### 5.4.2 学到的注意力模式

![Full 与 Block 的跨深度注意力热图](ATTENTION%20RESIDUALS_files/figure-08.png)

*图 8　16 个自注意力层和 16 个 MLP 层的平均权重。上为 Full，下为 8 块的 Block；左侧为自注意力前的输入，右侧为 MLP 前的输入。*

每行代表一个查询层，各列为可读的前置来源。大部分权重集中在对角线附近，表明最近来源仍然重要。某些层同时跨得很远，例如第 4 层回看早期来源，Block 版本第 15–16 层回看此前块。嵌入在很多层仍有权重，尤以自注意力前为明显。MLP 前更依赖近邻，自注意力前可读的范围更广，符合前者做局部变换、后者路由信息的观察。Block 仍保有这些结构，且权重更集中，作者把块内压缩理解为一种隐式正则化。

## 6 讨论

### 6.1 序列与深度的对偶

标准残差沿深度递推，与 RNN 沿时间传播信息类似。测试时训练（TTT）[46] 和快权重编程 [43, 32] 把时间递推解释为对自监督损失做梯度下降。

$$
W_t=W_{t-1}-\eta\nabla\ell(W_{t-1};x_t).\tag{9}
$$

慢速网络定义 $\ell$，每个 token 更新一次状态 $W$。特定线性情形可还原到 $S_t=S_{t-1}+k_tv_t^\top$。标准残差是深度轴上的类似加法，$h_l$ 为状态，$f_l$ 像一次更新步。

这也适用于更丰富的变体 [4]。序列中的数据依赖门控 [47, 63] 对应深度中的 Highway [45]；序列 delta rule [42, 62, 69] 对应 DDL [67]；MRLA [10] 对应 GLA [63] 的门控线性注意力。它们都在改造递推。AttnRes 直接在深度上引入跨层注意力，与 Transformer 在时间上动用自注意力的做法类似。目前的深度允许使用 softmax，今后可研究更省内存且更有表达力的替代方案。

![残差更新机制的原文比较表](ATTENTION%20RESIDUALS_files/table-05.png)

*表 5　残差更新的系数及其可访问来源。Fixed 为架构固有，Static 为训练后固定，Dynamic 为输入依赖。Single-state 指输入只含上一层状态，Multi-state 指多个残差流，Cross-layer 指直接取前层输出。为了可读性，原表省略部分归一化，ConvPool 指池化后做通道投影。*

### 6.2 把残差连接看作结构矩阵

用深度混合矩阵 $M\in\mathbb R^{L\times L}$ 描述各层如何混合历史来源，$M_{i\to l}$ 是第 $l$ 层给来源 $i$ 的权重。令 $v_0=h_1,\ v_i=f_i(h_i)$，则 $h_l=\sum_{i=0}^{l-1}M_{i\to l}v_i$。权重可固定、可静态学习或依赖输入。半可分秩（semiseparable rank）[8] 用于比较递推压缩的程度。

![不同残差变体的深度混合矩阵](ATTENTION%20RESIDUALS_files/figure-09.png)

*图 9　四种更新的混合矩阵。$L=4$，Block 的 $S=2$，Highway 用标量门。AttnRes 方格写的是未归一化的 $\phi$ 分数，颜色标出共享来源。*

- **标准残差 [12]。** 展开后每个可访问来源权重都是 1，矩阵在对应的下三角全部填 1。其跨区间的历史影响可由一个累加状态表示。
- **Highway [45]。** 用标量门展示，逐元素门可类似扩展。定义 $\gamma^\times_{i\to l}=\prod_{j=i+1}^{l}(1-g_j)$。嵌入权重为 $\gamma^\times_{1\to l}$，第 $i\ge1$ 层输出的权重为 $g_{i+1}\gamma^\times_{i+1\to l}$。门的乘积使其为 1-半可分，权重随输入变化，且按构造和为 1，可视作不做 softmax 的深度 stick-breaking 注意力 [49]。
- **(m)HC [72, 59]。** 维护 $m$ 条流 $H_l\in\mathbb R^{d\times m}$，按 $H_l=H_{l-1}A_l+f_{l-1}(H_{l-1}\alpha_{l-1})\beta_{l-1}^{\top}$ 更新。$\alpha$ 把多流混成单输入，$\beta$ 将输出分配回多流。定义 $A^\times_{i\to j}=\prod_{k=i+1}^{j}A_k$，展开后的有效权重为

$$
M_{i\to l}=\beta_i^\top A^\times_{i+1\to l}\alpha_l.\tag{10}
$$

$m$ 维中间状态给出 $m$-半可分结构 [8]。mHC 对 $A_l$ 加双随机约束 [59, 64]，稳定长乘积。

- **Full AttnRes。** $\phi(w_l,k_i)$ 归一化后的 $\alpha_{i\to l}$ 就是 $M_{i\to l}$，键是各前层的输入依赖输出。可访问位置的系数由独立配对给出。原文描述其深度混合既稠密又可达满秩。
- **Block AttnRes。** 同一个已完成块里的来源共享 $b_n$，因而共享该块权重。当前块每个位置还可读不断变化的部分和。原文将有效混合秩描述为介于 $N$ 和 $N+S$，在单块与完整逐层访问之间插值。这里着眼的是跨深度的压缩结构，可区别于整个三角矩阵的普通代数秩。

结构矩阵能揭示特定跨深度来源长期得到高权重的现象，类似序列注意力的 attention sink [57]。它也可指导新核设计。如果 $\phi(q,k)$ 能分解成特征内积 $\varphi(q)^\top\varphi(k)$ [23]，就能把深度注意力化为递推。这对应 MRLA–GLA 与 DDL–DeltaNet 的关系。

式（10）可解释为第 $l$ 层的查询 $\alpha_l$、第 $i$ 层的键 $\beta_i$，以及作相对深度位置算子的中间变换 $A^\times_{i+1\to l}$ [69]。$m$ 条流是从 $d$ 扩到 $d\times m$ 的深度状态扩张 [40, 29]。文献 [58] 报告用恒等矩阵替换中间变换仍有竞争力，表明扩张状态本身有作用。由此，(m)HC 可视为使用矩阵状态的深度线性注意力，AttnRes 是深度 softmax 注意力。

## 7 相关工作

**归一化、缩放和深层稳定性。** 标准残差 [12] 要兼顾归一化位置与梯度传播。PostNorm [52] 的幅度有界，但反复归一化可累积成梯度消失 [60]。PreNorm [34, 60] 保留恒等路径，却有深度幅度增长与单层稀释 [27]。相关方法包括缩放路径 [54]、混合归一化 [73]、强化跳连 [4]、学习逐元素门 [45]。AttnRes 通过选择聚合前层输出缓解两类问题。

**多状态递推。** 单状态将历史压到上一层，无法单独取出早期表示。HC 和 mHC [72, 59] 用多流混合，DDL [67] 用 delta rule 擦写矩阵状态，SiameseNorm [27] 用共享参数的 PreNorm 与 PostNorm 两路保留梯度和幅度。多流缓解压缩，但仍接收前一层状态。AttnRes 可与归一化或门控方案结合。

**跨层连接。** DenseNet [17] 拼接历史特征，ELMo [38] 对各层表示用可学习标量作 softmax 加权，DenseFormer [36] 和 ANCRe [68] 使用训练后固定的标量。MUDDFormer [56] 通过小 MLP 为四条解耦的流产生随位置变化的系数，MRLA [10] 使用逐元素 sigmoid 门，键查询的可分解性使它更接近线性注意力。另一些方法限制访问范围：Value Residual Learning [71] 只读取一个早期层，LAuReL [30] 将之前 $k$ 个激活的低秩投影加入残差，Dreamer [24] 结合序列注意力、深度注意力与稀疏专家。AttnRes 用每层一个 $d$ 维伪查询选择历史输出，并用块方案将逐层匹配的复杂度从 $O(L^2)$ 降至 $O(LN)$。

## 结论

借鉴时间与深度的对偶，AttnRes 用随内容改变的深度注意力替换均匀累加。在不同规模和消融实验中都有收益。Full 需要存储、访问全部前层输出，额外需求随 $L$ 增长。Block 按块保存和检索，约 8 块就获得 Full 的大部分收益。更细的划分可在硬件容量充足时进一步研究。跨阶段缓存与两阶段计算使 Block 可用于大规模训练和推理，实测开销有限。

## 参考文献

[1] Jacob Austin et al.Program Synthesis with Large Language Models. 2021. arXiv: 2108.07732 [cs.PL].URL: https://arxiv.org/abs/2108.07732.

[2] Thomas Bachlechner et al.ReZero is All You Need: Fast Convergence at Large Depth. 2020. arXiv:2003.04887 [cs.LG].URL:https://arxiv.org/abs/2003.04887.

[3] Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio.Neural Machine Translation by Jointly Learning to Align and Translate. 2016. arXiv:1409.0473 [cs.CL].URL:https://arxiv.org/abs/1409.0473.

[4] Chen Chen and Lai Wei.Post-LayerNorm Is Back: Stable, ExpressivE, and Deep. 2026. arXiv: 2601.19895 [cs.LG].URL:https://arxiv.org/abs/2601.19895.

[5] Mark Chen et al.Evaluating Large Language Models Trained on Code. 2021. arXiv: 2107.03374 [cs.LG]. URL:https://arxiv.org/abs/2107.03374.

[6] Peter Clark et al. “Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge”. In: arXiv:1803.05457v1(2018).

[7] Karl Cobbe et al.Training Verifiers to Solve Math Word Problems. 2021. arXiv:2110.14168 [cs.LG].URL: https://arxiv.org/abs/2110.14168.

[8] Tri Dao and Albert Gu. “Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality”. In:CoRRabs/2405.21060 (2024).DOI: 10.48550/ARXIV.2405.21060. arXiv: 2405.21060.URL:https://doi.org/10.48550/arXiv.2405.21060.

[9] DeepSeek-AI et al.DeepSeek-V3 Technical Report. 2025. arXiv: 2412.19437 [cs.CL].URL: https://arxiv. org/abs/2412.19437.

[10] Yanwen Fang et al.Cross-Layer Retrospective Retrieving via Layer Attention. 2023. arXiv: 2302 . 03985 [cs.CV].URL:https://arxiv.org/abs/2302.03985.

[11] Andrey Gromov et al.The Unreasonable Ineffectiveness of the Deeper Layers. 2025. arXiv: 2403 . 17887 [cs.CL].URL:https://arxiv.org/abs/2403.17887.

[12] Kaiming He et al.Deep Residual Learning for Image Recognition. 2015. arXiv: 1512.03385 [cs.CV].URL: https://arxiv.org/abs/1512.03385.

[13] Dan Hendrycks et al.Measuring Massive Multitask Language Understanding. 2021. arXiv: 2009 . 03300 [cs.CY].URL:https://arxiv.org/abs/2009.03300.

[14] Dan Hendrycks et al.Measuring Mathematical Problem Solving With the MATH Dataset. 2021. arXiv: 2103. 03874 [cs.LG].URL:https://arxiv.org/abs/2103.03874.

[15] Jordan Hoffmann et al.Training Compute-Optimal Large Language Models. 2022. arXiv:2203.15556 [cs.CL]. URL:https://arxiv.org/abs/2203.15556.

[16] Shengding Hu et al.MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies. 2024. arXiv:2404.06395 [cs.CL].URL:https://arxiv.org/abs/2404.06395.

[17] Gao Huang et al.Densely Connected Convolutional Networks. 2018. arXiv: 1608 . 06993 [cs.CV].URL: https://arxiv.org/abs/1608.06993.

[18] Yanping Huang et al. “GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism”. In: Advances in NeurIPS. 2019.

[19] Yuzhen Huang et al. “C-eval: A multi-level multi-discipline chinese evaluation suite for foundation models”. In: Advances in NeurIPS36 (2023), pp. 62991–63010.

[20] Robert A. Jacobs et al. “Adaptive Mixtures of Local Experts”. In:Neural Computation3.1 (1991), pp. 79–87. DOI:10.1162/neco.1991.3.1.79.

[21] Mandar Joshi et al. “Triviaqa: A large scale distantly supervised challenge dataset for reading comprehension”. In:arXiv preprint arXiv:1705.03551(2017).

[22] Jared Kaplan et al.Scaling Laws for Neural Language Models. 2020. arXiv: 2001 . 08361 [cs.LG].URL: https://arxiv.org/abs/2001.08361.

[23] Angelos Katharopoulos et al. “Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention”. In:Proceedings of ICML. Ed. by Hal Daumé III and Aarti Singh. PMLR, 2020, pp. 5156–5165.URL: https: //proceedings.mlr.press/v119/katharopoulos20a.html.

[24] Jonas Knupp et al.Depth-Recurrent Attention Mixtures: Giving Latent Reasoning the Attention it Deserves. 2026. arXiv:2601.21582 [cs.AI].URL:https://arxiv.org/abs/2601.21582.

[25] Aitor Lewkowycz et al.Solving Quantitative Reasoning Problems with Language Models. 2022. arXiv: 2206. 14858 [cs.CL].URL:https://arxiv.org/abs/2206.14858.

[26] Haonan Li et al. “CMMLU: Measuring massive multitask language understanding in Chinese”. In:Findings of the Association for Computational Linguistics: ACL 2024. Ed. by Lun-Wei Ku, Andre Martins, and Vivek Srikumar. Bangkok, Thailand: Association for Computational Linguistics, Aug. 2024, pp. 11260–11285.DOI: 10 . 18653 / v1 / 2024 . findings - acl . 671.URL: https : / / aclanthology . org / 2024 . findings - acl.671/.

[27] Tianyu Li et al.SiameseNorm: Breaking the Barrier to Reconciling Pre/Post-Norm. 2026. arXiv: 2602.08064 [cs.LG].URL:https://arxiv.org/abs/2602.08064.

[28] Jingyuan Liu et al.Muon is Scalable for LLM Training. 2025. arXiv: 2502.16982 [cs.LG] .URL: https: //arxiv.org/abs/2502.16982.

[29] Brian Mak and Jeffrey Flanigan.Residual Matrix Transformers: Scaling the Size of the Residual Stream. 2025. arXiv:2506.22696 [cs.LG].URL:https://arxiv.org/abs/2506.22696.

[30] Gaurav Menghani, Ravi Kumar, and Sanjiv Kumar.LAuReL: Learned Augmented Residual Layer. 2025. arXiv: 2411.07501 [cs.LG].URL:https://arxiv.org/abs/2411.07501.

[31] Maxim Milakov and Natalia Gimelshein.Online normalizer calculation for softmax. 2018. arXiv: 1805.02867 [cs.PF].URL:https://arxiv.org/abs/1805.02867.

[32] Tsendsuren Munkhdalai et al. “Metalearned Neural Memory”. In:ArXivabs/1907.09720 (2019).URL: https: //api.semanticscholar.org/CorpusID:198179407.

[33] Deepak Narayanan et al.Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. 2021. arXiv:2104.04473 [cs.CL].URL:https://arxiv.org/abs/2104.04473.

[34] Toan Q. Nguyen and Julian Salazar. “Transformers without Tears: Improving the Normalization of Self- Attention”. In:Proceedings of IWSLT. Ed. by Jan Niehues et al. 2019.URL: https : / / aclanthology . org/2019.iwslt-1.17/.

[35] OpenAI et al.GPT-4 Technical Report. 2024. arXiv: 2303.08774 [cs.CL].URL: https://arxiv.org/abs/ 2303.08774.

[36] Matteo Pagliardini et al.DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging. 2024. arXiv:2402.02622 [cs.CL].URL:https://arxiv.org/abs/2402.02622.

[37] Bowen Peng et al. “Yarn: Efficient context window extension of large language models”. In:arXiv preprint arXiv:2309.00071(2023).

[38] Matthew E. Peters et al. “Deep Contextualized Word Representations”. In:Proceedings of NAACL. 2018, pp. 2227–2237.URL:https://aclanthology.org/N18-1202/.

[39] Reiner Pope et al.Efficiently Scaling Transformer Inference. 2022. arXiv:2211.05102 [cs.LG].

[40] Zhen Qin et al.HGRN2: Gated Linear RNNs with State Expansion. 2024. arXiv:2404.07904 [cs.CL].

[41] David Rein et al. “Gpqa: A graduate-level google-proof q&a benchmark”. In:First Conference on Language Modeling. 2024.

[42] Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. “Linear Transformers Are Secretly Fast Weight Program- mers”. In:Proceedings of ICML. Ed. by Marina Meila and Tong Zhang. PMLR, 2021, pp. 9355–9366.URL: https://proceedings.mlr.press/v139/schlag21a.html.

[43] Jürgen Schmidhuber. “Learning to control fast-weight memories: An alternative to dynamic recurrent networks”. In:Neural Computation4.1 (1992), pp. 131–139.

[44] Freda Shi et al.Language Models are Multilingual Chain-of-Thought Reasoners. 2022. arXiv: 2210.03057 [cs.CL].URL:https://arxiv.org/abs/2210.03057.

[45] Rupesh Kumar Srivastava, Klaus Greff, and Jürgen Schmidhuber.Highway Networks. 2015. arXiv: 1505.00387 [cs.LG].URL:https://arxiv.org/abs/1505.00387.

[46] Yu Sun et al. “Learning to (Learn at Test Time): RNNs with Expressive Hidden States”. In:ArXivabs/2407.04620 (2024).URL:https://api.semanticscholar.org/CorpusID:271039606.

[47] Yutao Sun et al.Retentive Network: A Successor to Transformer for Large Language Models. 2023. arXiv: 2307.08621 [cs.CL].

[48] Mirac Suzgun et al. “Challenging big-bench tasks and whether chain-of-thought can solve them”. In:arXiv preprint arXiv:2210.09261(2022).

[49] Shawn Tan et al. “Scaling Stick-Breaking Attention: An Efficient Implementation and In-depth Study”. In: Proceedings of ICLR. 2025.

[50] Hugo Touvron et al.Going deeper with Image Transformers. 2021. arXiv: 2103.17239 [cs.CV].URL: https: //arxiv.org/abs/2103.17239.

[51] Hugo Touvron et al.LLaMA: Open and Efficient Foundation Language Models. 2023. arXiv: 2302.13971 [cs.CL].

[52] Ashish Vaswani et al. “Attention is All you Need”. In:Advances in NeurIPS. Ed. by I. Guyon et al. Curran Associates, Inc., 2017.URL: https://proceedings.neurips.cc/paper_files/paper/2017/file/ 3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf.

[53] Ashish Vaswani et al. “Attention is All you Need”. In:Advances in NeurIPS. Ed. by I. Guyon et al. V ol. 30. Curran Associates, Inc., 2017.URL: https://proceedings.neurips.cc/paper_files/paper/2017/ file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf.

[54] Hongyu Wang et al.DeepNet: Scaling Transformers to 1,000 Layers. 2022. arXiv: 2203.00555 [cs.CL].URL: https://arxiv.org/abs/2203.00555.

[55] Yubo Wang et al. “Mmlu-pro: A more robust and challenging multi-task language understanding benchmark”. In: Advances in NeurIPS37 (2024), pp. 95266–95290.

[56] Da Xiao et al. “MUDDFormer: Breaking Residual Bottlenecks in Transformers via Multiway Dynamic Dense Connections”. In:Proceedings of ICML. 2025.

[57] Guangxuan Xiao et al. “Efficient streaming language models with attention sinks”. In:arXiv preprint arXiv:2309.17453(2023).

[58] Tian Xie.Your DeepSeek mHC Might Not Need the “m”. Zhihu blog post. 2026.URL: https://zhuanlan. zhihu.com/p/2010852389670908320.

[59] Zhenda Xie et al.mHC: Manifold-Constrained Hyper-Connections. 2026. arXiv: 2512.24880 [cs.CL].URL: https://arxiv.org/abs/2512.24880.

[60] Ruibin Xiong et al.On Layer Normalization in the Transformer Architecture. 2020. arXiv:2002.04745 [cs.LG]. URL:https://arxiv.org/abs/2002.04745.

[61] Bowen Yang et al.Rope to Nope and Back Again: A New Hybrid Attention Strategy. 2025. arXiv: 2501.18795 [cs.CL].URL:https://arxiv.org/abs/2501.18795.

[62] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. “Gated Delta Networks: Improving Mamba2 with Delta Rule”. In:Proceedings of ICLR. 2025.URL:https://openreview.net/forum?id=r8H7xhYPwz.

[63] Songlin Yang et al. “Gated Linear Attention Transformers with Hardware-Efficient Training”. In:Proceedings of ICML. PMLR, 2024.

[64] Yongyi Yang and Jianyang Gao.mHC-lite: You Don’t Need 20 Sinkhorn-Knopp Iterations. 2026. arXiv:2601. 05732 [cs.LG].URL:https://arxiv.org/abs/2601.05732.

[65] Rowan Zellers et al. “HellaSwag: Can a Machine Really Finish Your Sentence?” In:Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics. 2019.

[66] Biao Zhang and Rico Sennrich. “Root mean square layer normalization”. In:Advances in NeurIPS32 (2019).

[67] Yifan Zhang et al.Deep Delta Learning. 2026. arXiv: 2601.00417 [cs.LG] .URL: https://arxiv.org/ abs/2601.00417.

[68] Yilang Zhang et al.ANCRe: Adaptive Neural Connection Reassignment for Efficient Depth Scaling. 2026. arXiv: 2602.09009 [cs.LG].URL:https://arxiv.org/abs/2602.09009.

[69] Yu Zhang et al.Kimi Linear: An Expressive, Efficient Attention Architecture. 2025. arXiv:2510.26692 [cs.CL].

[70] Shu Zhong et al.Understanding Transformer from the Perspective of Associative Memory. 2025. arXiv: 2505. 19488 [cs.LG].URL:https://arxiv.org/abs/2505.19488.

[71] Zhanchao Zhou et al. “Value Residual Learning”. In:Proceedings of ACL. Ed. by Wanxiang Che et al. Vienna, Austria, 2025, pp. 28341–28356.URL:https://aclanthology.org/2025.acl-long.1375/.

[72] Defa Zhu et al.Hyper-Connections. 2025. arXiv: 2409.19606 [cs.LG] .URL: https://arxiv.org/abs/ 2409.19606.

[73] Zhijian Zhuo et al.HybridNorm: Towards Stable and Efficient Transformer Training via Hybrid Normalization. 2025. arXiv:2503.04598 [cs.CL].URL:https://arxiv.org/abs/2503.04598.

## 附录 A 贡献者

原报告按贡献重要性排列，负责项目领导的作者列在最后。星号表示同等贡献。

Guangyu Chen*、Yu Zhang*、Jianlin Su*、Weixin Xu、Siyuan Pan、Yaoyu Wang、Yucheng Wang、Guanduo Chen、Bohong Yin、Yutian Chen、Junjie Yan、Ming Wei、Y. Zhang、Fanqing Meng、Chao Hong、Xiaotong Xie、Shaowei Liu、Enzhe Lu、Yunpeng Tai、Yanru Chen、Xin Men、Haiqing Guo、Y. Charles、Haoyu Lu、Lin Sui、Jinguo Zhu、Zaida Zhou、Weiran He、Weixiao Huang、Xinran Xu、Yuzhi Wang、Guokun Lai、Yulun Du、Yuxin Wu、Zhilin Yang、Xinyu Zhou。

## 附录 B Full AttnRes 的推理 I/O 优化

朴素 Full AttnRes 每层扫描全部前置层输出，I/O 随深度线性增长。伪查询 $w_l$ 独立于输入和隐藏状态，因而可在块内批量查询前面层。本附录的块只用于调度，不把来源聚合成块摘要，模型仍使用 Full AttnRes。

设 $L$ 层、隐藏维度 $d$，排成 $N$ 个大小 $S=L/N$ 的连续块。每块先并行处理外部历史，再顺序处理块内依赖。

### B.1 块间批量注意力

对块 $n$，所有 $S$ 个查询已就绪。前面 $(n-1)S$ 对键和值从 HBM 各读一次，由所有查询共享。读成本为

$$
\mathrm{Read}^{(n)}_{\rm inter}=2(n-1)Sd.\tag{11}
$$

所有块的总读取为

$$
\mathrm{Read}_{\rm inter}=\sum_{n=1}^N 2(n-1)Sd=dL(N-1).\tag{12}
$$

每层写出一个 $d$ 维结果。

$$
\mathrm{Write}_{\rm inter}=Ld.\tag{13}
$$

### B.2 顺序块内注意力

第 $t$ 个块内位置读 $t-1$ 对历史键值，读入 $2(t-1)d$。单块合计

$$
\mathrm{Read}^{(n)}_{\rm intra}=\sum_{t=1}^{S}2(t-1)d=S(S-1)d.\tag{14}
$$

每块写入 $Sd$。

### B.3 逐层摊销

把两个阶段加总，

$$
\mathrm{Read}_{\rm total}=dL(N-1)+NS(S-1)d,\qquad
\mathrm{Write}_{\rm total}=2Ld.\tag{15}
$$

$$
\mathrm{Read}_{\rm per\ layer}=(S+N-2)d,\qquad
\mathrm{Write}_{\rm per\ layer}=2d.\tag{16}
$$

$$
\mathrm{I/O}_{\rm per\ layer}=(S+N)d.\tag{17}
$$

与每层全扫描相比，批处理使逐层 I/O 的量级由 $O(L)$ 变为 $O(S+N)$。块间注意力处理大部分流量，顺序计算局限在当前块内。
