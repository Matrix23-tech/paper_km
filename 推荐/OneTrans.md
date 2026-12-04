# OneTrans：用单个 Transformer 统一工业推荐的特征交互与序列建模

*OneTrans: Unified Feature Interaction and Sequence Modeling with One Transformer in Industrial Recommender*

**Zhaoqi Zhang、Haolei Pei、Jun Guo、Tianyu Wang、Yufei Feng、Hui Sun、Shaowei Liu、Aixin Sun**

[本地原版 PDF](./OneTrans.pdf) · [arXiv:2510.26104v3](https://arxiv.org/abs/2510.26104v3)（2026 年 2 月 2 日）

Zhaoqi Zhang 同时隶属南洋理工大学和字节跳动，所在地为新加坡。Haolei Pei、Jun Guo、Tianyu Wang、Shaowei Liu 隶属字节跳动，所在地为新加坡。Yufei Feng、Hui Sun 隶属字节跳动，所在地为中国杭州。Aixin Sun 隶属南洋理工大学，所在地为新加坡。Zhaoqi Zhang、Haolei Pei 和 Jun Guo 贡献相同。通讯作者为 Shaowei Liu（<liushaowei.nphard@bytedance.com>）和 Aixin Sun（<axsun@ntu.edu.sg>）。

## 摘要

在推荐系统中，扩大特征交互模块（如 Wukong、RankMixer）或用户行为序列模块（如 LONGER）的规模，均已取得显著成效。然而，这两条路线通常独立推进，既阻碍双向信息交互，也难以统一优化和扩展规模。本文提出 **OneTrans**，一个统一的 Transformer 主干，可同时进行用户行为序列建模和特征交互。OneTrans 使用统一的分词机制，将序列属性与非序列属性转换成一条 token 序列。堆叠的 OneTrans 块让相似的序列 token 共享参数，同时给非序列 token 分配各自的参数。借助因果注意力和跨请求 KV 缓存，OneTrans 可以预计算并缓存中间表示，显著降低训练与推理的计算成本。工业级数据集上的实验表明，OneTrans 随参数增加能够有效扩展，表现持续优于强基线；线上 A/B 实验中，人均 GMV 提升 5.68%。

**CCS 分类**　信息系统 → 信息检索、推荐系统。\
**关键词**　推荐系统、排序模型、规模定律。

## 1 引言

推荐系统（RecSys）在电子商务 [9, 35]、流媒体 [2, 20, 28]、社交网络 [31, 32] 等信息服务中发挥基础作用。工业推荐系统通常采用级联排序架构 [6, 16, 22]。召回先从十亿量级的候选库选出数百个候选项 [13, 36]，排序再给每个候选项打分并返回前 $k$ 个 [11, 27, 28, 32, 37]。工业推荐的排序阶段广泛采用深度学习推荐模型（DLRM）[19]。

本文关注传统 DLRM 范式下的排序阶段。主流方案通常分别迭代两类模块。

- **序列建模**使用局部注意力或 Transformer 编码器，将用户的多种行为序列编码成感知候选项的表示 [1, 14, 25, 35]。
- **特征交互**通过因子分解、显式交叉网络或特征组注意力，学习用户画像、商品画像、上下文等非序列特征的高阶交叉 [11, 12, 27, 37]。

如图 1(a) 所示，这些方案一般先将用户行为编码为压缩后的序列表示，再拼接非序列特征，最后经由特征交互模块学习高阶交互。我们称之为**先编码、后交互**的流程。

![图 1。传统流程与 OneTrans 的架构对比。](./OneTrans_files/figure-1.png)

**图 1**　(a) 传统的先编码、后交互流程先编码序列特征，将所得表示与非序列特征合并，再进入独立的特征交互块。(b) OneTrans 在单个 Transformer 式堆栈中联合建模序列与非序列特征。两种架构最终都连接多任务塔。

大语言模型（LLM）的成功表明，扩大模型和数据规模可以带来可预测的性能收益 [15]。这也推动了推荐系统的类似研究 [1, 32, 37]。在特征交互方面，Wukong [32] 堆叠带线性压缩的因子分解机模块，捕捉高阶特征交互并建立规模定律。RankMixer [37] 通过对硬件友好的 token 混合和 token 专用的前馈网络（FFN），取得良好的扩展效果。在序列建模方面，LONGER [1] 将因果 Transformer 用于长用户历史，并发现扩大深度和宽度能持续提升效果。

将两类建模分为独立模块虽已在实践中取得成效，但存在两个主要限制。第一，先编码、后交互的流程限制双向信息流动，削弱静态特征和上下文对序列表示的影响 [30]。第二，模块拆分使执行碎片化、延迟增大；单个 Transformer 式主干可复用 KV 缓存、节省显存的注意力和混合精度等 LLM 优化，因此更有利于扩大规模 [11]。

本文提出 **OneTrans**，用统一的 Transformer 主干联合建模用户行为序列和特征交互。如图 1(b) 所示，统一主干让两类信息可以在同一个计算图中交换。统一分词机制把多种行为序列等**序列特征**，以及静态用户、商品和上下文等**非序列特征**，合为一条 token 序列。再用为工业推荐定制的 OneTrans 块按金字塔结构堆叠处理。相较于只接收文本 token 的 LLM，推荐中的 token 来源更多样。因此，每个块采用类似 HiFormer [11] 的**混合参数化**。所有序列 token 共享一套 Q/K/V 和 FFN 权重，每个非序列 token 则分配各自的一套参数，以保留不同的语义。

OneTrans 通过统一的因果 Transformer 主干消除了两类特征之间的架构隔离，使推荐模型可以像 LLM 一样统一扩展主干的宽度和深度，并沿用 FlashAttention [7]、混合精度训练 [17] 等成熟优化。其中，跨候选和跨请求 KV 缓存 [1] 将含 $C$ 个候选的会话中可共享的用户侧计算由 $O(C)$ 降到 $O(1)$，使大规模部署成为可能。

本文的主要贡献有四点。

1. **统一框架。** OneTrans 用单个 Transformer 主干做排序。统一分词机制把序列及非序列特征编码为一条序列，统一的 Transformer 块同时处理序列建模和特征交互。
2. **为推荐定制。** 混合参数化让不同的非序列 token 使用专用参数，序列 token 共享参数，以适配推荐与语言建模的差异。
3. **高效训练和服务。** 金字塔策略逐步裁剪序列 token，跨请求 KV 缓存在候选间复用用户侧计算。FlashAttention、混合精度训练和半精度推理进一步减少显存与计算。
4. **扩展与部署。** 在真实生产数据上，性能随模型规模增加呈近似对数线性增长。线上部署在保持生产延迟要求的同时，带来统计显著的业务指标增长。

## 2 相关工作

DIN [35] 和其感知会话的变体 DSIN [9] 等早期推荐模型，使用局部注意力学习依赖候选的用户历史摘要。对每个候选，行为被压缩成定长向量，这限制了长程依赖建模 [34]。SASRec [14]、BERT4Rec [25] 和 BST [4] 等自注意力方案通过让各位置关注更完整的历史缓解这一瓶颈，其中采用双向掩码的方案还能提高样本利用效率。随着推荐领域对规模定律 [15] 的研究增多，LONGER [1] 用高效注意力和便于服务的设计，将超长行为序列建模推进到工业规模。但是在主流系统中，序列编码器通常与特征交互堆栈分开，静态及上下文特征要到后期才融合，很难参与联合优化 [30]。

在特征交互方面，早期推荐系统依赖手工交叉特征或自动的乘性交互层。Wide & Deep [5]、FM/DeepFM [3, 12] 和 DCN/DCNv2 [26, 27] 等经典模型可以高效学习低阶或有阶数上限的交互。近期扩展实验 [32] 发现，交叉层堆叠到一定数量后，继续加层不再带来明显收益。为了摆脱预设交叉形式的限制，注意力方案自动学习高阶交互。AutoInt [24] 学习任意阶关系，HiFormer [11] 采用特征组专用投影，更好地捕捉异构和非对称交互。随着特征交互模块扩大规模，Wukong [32] 通过堆叠带线性压缩的 FM 式交互块获得可预测增益；RankMixer [37] 通过并行 token 混合和稀疏专家混合（MoE），在严格延迟预算内也取得良好的扩展效果。但这些模块通常延续独立交互阶段的范式，难以与用户序列建模统一优化 [30]。

迄今，序列建模与特征交互多沿两条独立路线演进。InterFormer [30] 用基于摘要的双向交叉结构，让两类模块相互传递信号。它仍保留两个模块，交叉结构带来了额外复杂度和碎片化执行。缺乏可以联合建模和优化的主干，整个系统仍难以统一扩展。

近期的生成式推荐系统（GR）将推荐表述为序列转导，并提出 HSTU [31] 等高效长上下文主干。这条路线与依赖丰富非序列特征的 DLRM 互补。

## 3 方法

先说明任务设置。在级联式工业推荐系统中，召回阶段每次为用户 $u$ 返回候选集，通常包含数百个商品。排序模型为每个候选商品 $i$ 预测得分。

$$
\hat y_{u,i}=f(i\mid\mathcal{NS},\mathcal S;\Theta). \tag{1}
$$

$\mathcal{NS}$ 是从用户、候选项和上下文得到的非序列特征集合，$\mathcal S$ 是用户历史行为序列集合，$\Theta$ 是可训练参数。常见目标包括点击率（CTR）和点击后转化率（CVR）。

$$
\begin{aligned}
\mathrm{CTR}_{u,i}&=P(\mathrm{click}=1\mid\mathcal{NS},\mathcal S;\Theta),\\
\mathrm{CVR}_{u,i}&=P(\mathrm{conv}=1\mid\mathrm{click}=1,\mathcal{NS},\mathcal S;\Theta).
\end{aligned}\tag{2}
$$

### 3.1 OneTrans 框架概览

![图 2。统一 token 化、金字塔堆栈、混合因果注意力与混合前馈网络。](./OneTrans_files/figure-2.png)

**图 2**　(a) OneTrans 分别转换序列（S，蓝色）和非序列（NS，橙色）特征，在用户行为序列之间插入 [SEP]。金字塔堆栈逐渐缩短统一 token 序列，直至只剩 NS token。(b) OneTrans 块为采用 RMSNorm 的预归一化因果 Transformer，包含混合因果注意力和混合 FFN。(c) 混合参数化让 S token 共享一套 Q/K/V 和 FFN 权重，每个 NS token 有各自的权重。

如图 2(a)，统一分词机制将序列特征 $\mathcal S$ 变为 S token，非序列特征 $\mathcal{NS}$ 变为 NS token。金字塔式 Transformer 在同一个计算图中处理拼接后的统一序列。

$$
\mathbf X^{(0)}=[\text{S-tokens};\text{NS-tokens}]\in\mathbb R^{(L_S+L_{\mathrm{NS}})\times d}. \tag{3}
$$

序列由 $L_S$ 个 S token 与 $L_{\mathrm{NS}}$ 个 NS token 拼接，所有 token 的维度均为 $d$。S token 中包括可学习的 [SEP]，用于标记不同用户行为序列之间的边界。如图 2(b)，每个 OneTrans 块按下列方式逐步更新 token 状态。

$$
\mathbf Z^{(n)}=\operatorname{MixedMHA}(\operatorname{Norm}(\mathbf X^{(n-1)}))+\mathbf X^{(n-1)}. \tag{4}
$$

$$
\mathbf X^{(n)}=\operatorname{MixedFFN}(\operatorname{Norm}(\mathbf Z^{(n)}))+\mathbf Z^{(n)}. \tag{5}
$$

MixedMHA 是混合多头注意力，MixedFFN 是混合前馈网络。二者均采用图 2(c) 的混合参数化策略，在注意力层与前馈层都令序列 token 共享权重，为非序列 token 分配专用参数。

统一的因果掩码施加自回归约束，每个位置只能关注其前文。NS token 位于 S token 之后，可以关注整个 S 历史，实现充分的跨 token 交互。堆叠上述块并对 S token 施加金字塔式裁剪，将紧凑的高阶信息逐步提炼到 NS token 中。最后将 token 状态传给各任务的预测头。

统一 token 序列和因果 Transformer 使 OneTrans 在同一个堆栈中自然支持四种交互。第一，同一行为序列内的交互。第二，不同行为序列之间的交互。第三，商品、用户和上下文等多源特征间的交互。第四，行为序列与其他特征之间的交互。统一架构也使模型可以直接吸收 KV 缓存、节省显存的注意力等成熟 LLM 工程优化，显著降低推理延迟。作者认为，该方式适合用一个可扩展架构处理多序列、跨域推荐问题。

### 3.2 特征与 token 化

为构造 $\mathbf X^{(0)}$，OneTrans 先将原始特征预处理为嵌入向量，再划分为多行为序列子集与表示用户、商品或上下文信息的非序列子集。两个子集分别使用各自的分词机制。

#### 3.2.1 非序列特征

$\mathcal{NS}$ 既可包含价格、CTR 等数值输入，也可包含用户 ID 和商品类目等类别输入。特征经分桶或独热编码后再嵌入。工业系统通常包含数百个重要性不同的特征，因此论文提出两种控制非序列 token 数 $L_{\mathrm{NS}}$ 的方式。

**按组分词（Group-wise Tokenizer）。** 方法与 RankMixer [37] 一致。手工把特征划分为语义组 $\{\mathbf g_1,\ldots,\mathbf g_{L_{\mathrm{NS}}}\}$，拼接组内特征，再通过该组专用的 MLP。

$$
\text{NS-tokens}=[\operatorname{MLP}_1(\operatorname{concat}(\mathbf g_1)),\ldots,\operatorname{MLP}_{L_{\mathrm{NS}}}(\operatorname{concat}(\mathbf g_{L_{\mathrm{NS}}}))]. \tag{6}
$$

**自动切分分词（Auto-Split Tokenizer）。** 将全部特征拼接，通过单个 MLP 做一次投影，再切分为多个 token。

$$
\text{NS-tokens}=\operatorname{split}(\operatorname{MLP}(\operatorname{concat}(\mathcal{NS})),L_{\mathrm{NS}}). \tag{7}
$$

自动切分只需一次稠密投影，能降低内核启动开销。实验比较这两种方式。两者均输出 $L_{\mathrm{NS}}$ 个 $d$ 维的非序列 token。

#### 3.2.2 序列特征

OneTrans 接收多种行为序列。

$$
\mathcal S=\{\mathcal S_1,\ldots,\mathcal S_n\},\qquad \mathcal S_i=[\mathbf e_{i1},\ldots,\mathbf e_{iL_i}]. \tag{8}
$$

$\mathcal S_i$ 包含 $L_i$ 个事件嵌入。每个事件将商品 ID 与商品类目、价格等侧信息拼接。不同类型行为序列的原始维度可以不同。对每条 $\mathcal S_i$，用一个共享投影 $\operatorname{MLP}_i$ 将其中所有事件 $\mathbf e_{ij}$ 转为同一维度 $d$。

$$
\tilde{\mathcal S}_i=[\operatorname{MLP}_i(\mathbf e_{i1}),\ldots,\operatorname{MLP}_i(\mathbf e_{iL_i})]\in\mathbb R^{L_i\times d}. \tag{9}
$$

用以下两种规则之一将对齐后的 $\tilde{\mathcal S}_i$ 合并成一条序列。

1. **感知时间戳。** 将所有事件按时间交错合并，加入序列类型标识。
2. **忽略时间戳。** 将序列按行为影响力拼接，例如购买 → 加购 → 点击，在不同序列之间插入可学习的 [SEP]。代表较强用户意图的行为排在前面。

消融实验显示，能够取得时间戳时，按时间合并优于按行为影响力排序。形式化写作如下。

$$
\text{S-tokens}=\operatorname{Merge}(\tilde{\mathcal S}_1,\ldots,\tilde{\mathcal S}_n)\in\mathbb R^{L_S\times d},\qquad L_S=\sum_{i=1}^{n}L_i+L_{\mathrm{SEP}}. \tag{10}
$$

### 3.3 OneTrans 块

每个 OneTrans 块是预归一化的因果 Transformer，处理由 $L_S$ 个 S token 和随后 $L_{\mathrm{NS}}$ 个 NS token 构成的、经归一化的序列，如图 2(b)。受异构特征组研究 [11] 启发，模型以轻量改动支持混合参数化。语义相近的 S token 共享参数，来源或语义不同的 NS token 使用各自的参数（图 2(c)）。

推荐系统输入混有 S token 与数值范围和统计特性差异很大的 NS token。后归一化会因这种差异导致注意力塌缩和训练不稳定。对所有 token 使用 RMSNorm [33] 作为预归一化，能对齐不同类型的尺度、稳定优化。

#### 3.3.1 混合因果注意力

OneTrans 使用带因果掩码的标准多头注意力（MHA），改动在于 Q/K/V 的参数化。设 $\mathbf x_i\in\mathbb R^d$ 为第 $i$ 个 token。S token（$i\le L_S$）共享投影，NS token（$i>L_S$）使用 $L_{\mathrm{NS}}$ 套 token 专用投影。

$$
(\mathbf q_i,\mathbf k_i,\mathbf v_i)=(\mathbf W_i^Q\mathbf x_i,\mathbf W_i^K\mathbf x_i,\mathbf W_i^V\mathbf x_i). \tag{11}
$$

对 $\Psi\in\{Q,K,V\}$，投影矩阵为

$$
\mathbf W_i^\Psi=
 \begin{cases}
 \mathbf W_S^\Psi & i\le L_S,\\
 \mathbf W_{\mathrm{NS},i}^\Psi & i>L_S.
 \end{cases} \tag{12}
$$

标准因果掩码与「先 S、后 NS」的顺序带来三点效果。

1. **S 侧。** 每个 S token 只能关注更早的 S 位置。按时间合并时，各事件取决于它的历史。按意图合并时，高意图信号可用于解释或过滤后面的低意图行为，例如购买、加购之后的点击或曝光。
2. **NS 侧。** 每个 NS token 可以关注完整的 S 历史，相当于用目标注意力汇总序列证据；也能关注前面的 NS token，丰富跨 token 交互。
3. **支持金字塔。** 因果掩码使 S 与 NS 两侧的信息都逐渐集中到序列靠后的位置，从而支持接下来讨论的逐层裁剪。

#### 3.3.2 混合前馈网络

前馈网络也采用同一策略，即给每个 NS token 专用的 FFN，给 S token 一个共享 FFN。

$$
\operatorname{MixedFFN}(\mathbf x_i)=\mathbf W_i^2\,\phi(\mathbf W_i^1\mathbf x_i). \tag{13}
$$

$\mathbf W_i^1$ 和 $\mathbf W_i^2$ 按式（12）做混合参数化，$i\le L_S$ 时共享，$i>L_S$ 时各 token 专用。相对于标准因果 Transformer，这里的改动集中在参数化。NS token 在 Q/K/V 投影和 FFN 中使用专用参数，S token 共享参数。一个统一的因果掩码连接整条序列，让 NS token 聚合完整行为历史，并维持 Transformer 式计算的效率。

### 3.4 金字塔堆栈

如第 3.3 节所述，因果掩码让信息向较晚的位置集中。因此采用金字塔调度。在每层 OneTrans 块中，只有部分最近的 S token 发出查询，键和值仍在该层的全部输入上计算。随着深度增加，查询集合逐层缩小。

设输入 token 列表为 $\mathbf X=\{\mathbf x_i\}_{i=1}^L$，尾部索引集为 $\mathcal Q=\{L-L'+1,\ldots,L\}$，其中 $L'\le L$。按式（12），查询只在 $\mathcal Q$ 中计算。

$$
\mathbf q_i=\mathbf W_i^Q\mathbf x_i,\quad i\in\mathcal Q. \tag{14}
$$

键和值照常在全部 $\{1,\ldots,L\}$ 位置上计算。注意力结束后只保留 $\mathcal Q$ 中位置的输出，序列长度缩短到 $L'$，在层间形成金字塔。

这一设计有两个好处。**逐步提炼信息**时，长行为历史被汇聚到少量尾部查询，把模型容量集中到信息量大的事件，并将信息最终归入 NS token。**提高计算效率**方面，注意力成本变为 $O(LL'd)$，FFN 计算量随 $L'$ 线性变化。缩小查询集可直接减少浮点运算和激活显存。

### 3.5 训练和部署优化

#### 3.5.1 跨请求 KV 缓存

工业推荐在训练和服务时通常连续处理同一请求的样本，其中候选项之间 S token 相同、NS token 随候选改变。OneTrans 利用这一结构，将常见的 KV 缓存 [1] 纳入统一的两阶段方案。

1. **阶段 I，S 侧，每个请求一次。** 用因果掩码处理所有 S token，缓存其键值对和注意力输出。
2. **阶段 II，NS 侧，每个候选项一次。** 计算该候选的 NS token，对已缓存的 S 侧键值做交叉注意力，再经 token 专用 FFN。SIM [21] 等因候选而异的序列无法共用 S 侧缓存，因此预先池化成 NS token。

KV 缓存把 S 侧计算摊到多个候选项上，使每个候选的独立计算较轻。用户行为序列仅追加，因此还可**跨请求**复用上一次缓存，只计算新增行为的键值。论文把每个请求要处理的序列范围由 $O(L)$ 记为 $O(\Delta L)$，其中 $\Delta L$ 是自上次请求以来新增的行为数。

#### 3.5.2 统一采用 LLM 优化

模型使用 FlashAttention-2 [8] 通过分块和内核融合减少注意力的 I/O 开销及原始注意力的二次方激活空间，降低训练和推理的显存占用、提高吞吐量。为进一步节省显存，将 BF16/FP16 混合精度训练 [18] 与激活重计算 [10] 结合，丢弃选定的前向激活并在反向传播时重新计算。以少量额外计算换取较大的显存节省，因此无需改变架构即可使用更大的批次和更深的模型。

## 4 实验

离线评估和线上测试回答以下研究问题。

1. **RQ1：统一堆栈与先编码、后交互。** 计算开销相近时，单一 Transformer 堆栈是否能稳定带来收益？
2. **RQ2：哪些设计重要？** 对分词机制、序列融合等输入设计，以及参数共享、注意力类型和金字塔堆栈等模块设计进行消融，衡量其对效果和效率的影响。
3. **RQ3：系统效率。** 在同一 OneTrans 计算图下，金字塔堆栈、跨请求 KV 缓存、FlashAttention-2、混合精度与重计算能否降低运算量、显存占用和延迟？
4. **RQ4：规模定律。** 改变序列长度、模型宽度和层数时，损失及效果是否表现出预期的对数线性趋势？
5. **RQ5：线上 A/B 实验。** 在生产延迟限制下，OneTrans 上线能否在用户人均订单等关键业务指标上带来统计显著的增益？

### 4.1 实验设置

#### 4.1.1 数据集

离线评估在大规模工业排序场景下使用生产日志，严格遵循隐私规范，个人身份信息均已匿名化和哈希。数据按时间切分，所有特征取曝光时点的快照，防止时间泄露并确保线上线下一致。点击、订单等标签在与生产设置一致的固定窗口内汇总。数据统计见表 1。

**表 1**　OneTrans 实验数据概况。

| 指标 | 数值 |
| --- | ---: |
| 曝光量（样本数） | 29.1B |
| 去重用户数 | 27.9M |
| 去重商品数 | 10.2M |
| 日均曝光量（均值 ± 标准差） | 118.2M ± 14.3M |
| 日活跃用户（均值 ± 标准差） | 2.3M ± 0.3M |

#### 4.1.2 任务与指标

评估式（2）的两个二分类排序任务，即 CTR 和 CVR。指标是 AUC 和 UAUC，后者按曝光数对用户级 AUC 加权。

**下一批次评估。** 按时间处理数据。每个小批次先在评估模式下记录预测，再用同一批次训练。先按日计算 AUC 和 UAUC，再对各日结果做宏平均。

**效率指标。** 报告模型参数量 Params（不含稀疏嵌入），以及批大小为 2048 时的训练计算量（TFLOPs）。

#### 4.1.3 基线

使用行业常见的模型组合，保证相同特征和相匹配的计算预算。从广泛使用的生产基线 DCNv2+DIN [27, 35] 出发，依次增强先编码、后交互范式下的交互模块，即 DCNv2 → Wukong [32] → HiFormer [11] → RankMixer [37]。固定 RankMixer，再改变序列建模模块，比较 StackDIN、Transformer [4] 和 LONGER [1]。

#### 4.1.4 超参数

OneTrans S 堆叠 6 个块，宽度 $d=256$、头数 $H=4$，目标参数量约为 100M。OneTrans L 扩展至 8 层、宽度 $d=384$。

多行为序列采用感知时间戳的融合，非序列特征采用自动切分。金字塔使用启发式调度，让序列查询逐层线性缩减，S 型从 1190 到 12，L 型从 1500 到 16。具体地，中间各层把 token 数取到最接近的 32 的倍数，顶层设置为与非序列 token 数相同。

**优化与基础设施。** 采用不带权重衰减的双优化器。稀疏嵌入用 Adagrad（$\beta_1=0.1,\ \beta_2=1.0$），稠密参数用 RMSProp（学习率 0.005、alpha 0.99999、momentum 0）。采用大规模 Transformer 训练常用的预归一化 [29] 和全局梯度范数裁剪 [23]。训练时每张 GPU 批大小 2048，稠密层和稀疏层的梯度裁剪阈值分别为 90 和 120。线上推理时每张 GPU 的批大小为 100，以兼顾吞吐量和延迟。训练在 16 张 H100 上采用数据并行 all-reduce。

### 4.2 RQ1：性能评估

以扩展前的生产基线 DCNv2+DIN 作比较基准（表 2）。在先编码、后交互范式下，分别扩展特征交互或序列建模模块都有收益，CTR AUC/UAUC 和 CVR AUC 整体稳定改善。在该系统中，这些指标增益超过 0.1% 即具有实际意义，超过 0.3% 通常对应线上 A/B 实验中的统计显著效果。由于单用户 CVR 样本更少，CVR UAUC 波动较大，解读时需更谨慎。

**表 2**　离线 CTR/CVR 效果及效率。AUC/UAUC 越高越好。† 表示曾线上部署，先后为 DCNv2+DIN → RankMixer+DIN → RankMixer+Transformer → OneTrans S → OneTrans L。除基线外，效果列给出相对提升。

| 类型 | 模型 | CTR AUC | CTR UAUC | CVR AUC | CVR UAUC | 参数量（M） | TFLOPs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线 | DCNv2 + DIN † | 0.79623 | 0.71927 | 0.90361 | 0.71955 | 10 | 0.06 |
| 特征交互 | Wukong + DIN | +0.08% | +0.11% | +0.14% | +0.11% | 28 | 0.54 |
| 特征交互 | HiFormer + DIN | +0.11% | +0.18% | +0.23% | −0.20% | 108 | 1.35 |
| 特征交互 | RankMixer + DIN † | +0.27% | +0.36% | +0.43% | +0.19% | 107 | 1.31 |
| 序列建模 | RankMixer + StackDIN | +0.40% | +0.37% | +0.63% | −1.28% | 108 | 1.43 |
| 序列建模 | RankMixer + LONGER | +0.49% | +0.59% | +0.47% | +0.44% | 109 | 1.87 |
| 序列建模 | RankMixer + Transformer † | +0.57% | +0.90% | +0.52% | +0.75% | 109 | 2.51 |
| 统一框架 | OneTrans S † | +1.13% | +1.77% | +0.90% | +1.66% | 91 | 2.64 |
| 统一框架 | OneTrans L（默认）† | +1.53% | +2.79% | +1.14% | +3.23% | 330 | 8.62 |

换用统一设计后，OneTrans S 相对基线的 CTR AUC/UAUC 提高 1.13%/1.77%，CVR AUC/UAUC 提高 0.90%/1.66%。在参数量相近且训练计算开销相似时，它也优于 RankMixer+Transformer（2.64T 对 2.51T），显示统一建模的收益。进一步扩展到 OneTrans L，CTR AUC/UAUC 提升 1.53%/2.79%，CVR AUC/UAUC 提升 1.14%/3.23%，整体效果最好，随模型容量增加的收益具有可预测性。把序列建模和特征交互统一到单个 Transformer 中，能够比独立扩展某个模块更可靠、更高效地改善效果。

### 4.3 RQ2：设计选择的消融

以 OneTrans S 为参照，消融关键输入设计与模块设计。输入侧比较按组分词、忽略时间戳的融合，以及去除 [SEP]。模块侧比较所有 token 共用 Q/K/V 和 FFN、全注意力替代因果注意力，以及所有层保持完整 token 序列（关闭金字塔）。

**表 3**　相对于 OneTrans S 的消融结果。

| 类别 | 变体 | CTR AUC | CTR UAUC | CVR AUC | CVR UAUC | 参数量（M） | TFLOPs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 输入 | 按组分词 | −0.10% | −0.30% | −0.12% | −0.10% | 78 | 2.35 |
| 输入 | 忽略时间戳 | −0.09% | −0.22% | −0.20% | −0.21% | 91 | 2.64 |
| 输入 | 忽略时间戳，移除 [SEP] | −0.13% | −0.32% | −0.29% | −0.33% | 91 | 2.62 |
| OneTrans 块 | 全部共享参数 | −0.15% | −0.29% | −0.14% | −0.29% | 24 | 2.64 |
| OneTrans 块 | 全注意力 | +0.00% | +0.01% | −0.03% | +0.06% | 91 | 2.64 |
| OneTrans 块 | 移除金字塔堆栈 | −0.05% | +0.06% | −0.04% | −0.42% | 92 | 8.08 |

> **译注**　第 4.3 节开头将去除 [SEP] 的对照写成感知时间戳，但表 3 第 3 行和本节结论均写作忽略时间戳。此处按表格保留该实验名称。

1. 自动切分优于手工把非序列特征分组，说明模型自动构造非序列 token 比人工分组更有效。
2. 有时间戳时，按时间融合优于按意图排序，应优先使用时间顺序。
3. 忽略时间戳的融合中，可学习的 [SEP] 有助于区分行为序列。
4. NS token 专用参数优于共享投影，更能区分异构特征。
5. 因果注意力和全注意力表现近似，但全注意力不能采用标准 KV 缓存等优化。
6. 所有层都保留全长 token 未见收益。OneTrans 能把信息有效汇总到较短的尾部，金字塔可以通过裁剪查询节省计算。在相同 TFLOPs 预算下，金字塔支持接近 1.75 倍的序列长度，更好地利用长序列带来的收益。

### 4.4 RQ3：系统效率

以未经优化的 OneTrans S 为参照，对第 3.5 节的优化做消融，训练和推理指标见表 4。

**表 4**　各变体相对于未优化 OneTrans S 的效率变化。显存按 GPU 使用峰值计。

| 变体 | 训练耗时（ms） | 训练显存（GB） | 推理 p99 延迟（ms） | 推理显存（GB） |
| --- | ---: | ---: | ---: | ---: |
| 未优化 OneTrans S | 407 | 53.13 | 54.00 | 1.70 |
| 加入金字塔堆栈 | −28.7% | −42.6% | −8.4% | −6.9% |
| 加入跨请求 KV 缓存 | −30.2% | −58.4% | −29.6% | −52.9% |
| 加入 FlashAttention | −50.1% | −58.9% | −12.3% | −11.6% |
| 加入混合精度与重计算 | −32.9% | −49.0% | −69.1% | −30.0% |

金字塔裁剪序列查询，训练耗时和显存、服务 p99 延迟和显存均下降。跨请求 KV 缓存消除重复的序列计算，在训练和服务中同时改善耗时和显存。FlashAttention 的训练收益显著，服务侧提升较温和。混合精度结合重计算改善训练效率，并使服务侧 p99 延迟和显存获得最大的综合收益。

这些结果显示 LLM 优化可以有效迁移到大规模推荐。进一步扩大到 OneTrans L 后，线上效率仍与小得多的 DCNv2+DIN 基线相近（表 5）。统一的 Transformer 主干让模型可以直接采用这些优化。

**表 5**　OneTrans L 和 DCNv2+DIN 的效率对比。

| 指标 | DCNv2+DIN | OneTrans L |
| --- | ---: | ---: |
| TFLOPs | 0.06 | 8.62 |
| 参数量（M） | 10 | 330 |
| 模型浮点运算利用率（MFU，原表刻度） | 13.4 | 30.8 |
| 推理 p99 延迟（ms） | 13.6 | 13.2 |
| 训练显存（GB） | 20 | 32 |
| 推理显存（GB） | 1.8 | 0.8 |

### 4.5 RQ4：验证规模定律

我们沿三个方向探索 OneTrans 的规模定律：输入 token 序列长度、堆叠块深度和隐藏状态宽度。

![图 3。OneTrans 的长度、深度、宽度权衡及与 RankMixer 的规模增长比较。](./OneTrans_files/figure-3.png)

**图 3**　(a) 长度、深度和宽度的计算开销与 CTR UAUC 增益。(b) OneTrans 与 RankMixer 基线在对数计算轴上的 CTR UAUC 增益。

如图 3(a)，增加长度引入更多行为证据，收益最大。加深模型通常比单纯加宽带来更大的改善，更深的堆栈能抽取更高阶的交互与更丰富的抽象表示。深度也会增加串行计算，宽度则较易并行。因此，需要在目标硬件预算内权衡模型效果与系统效率。

进一步同时加宽和加深 OneTrans；作为对照，将 RankMixer+Transformer 的 RankMixer 部分扩展至 1B 参数，再比较 $\Delta\mathrm{UAUC}$ 与对数刻度下的训练 FLOPs。图 3(b) 显示两者均有明显的对数线性趋势，OneTrans 的斜率更陡。可能原因是 RankMixer 的扩展缺少统一主干，基于 MoE 的扩展主要扩大 FFN 的隐藏维度。总体来看，OneTrans 在参数和计算利用上更高效，为工业部署提供了更理想的效果与开销权衡。

尽管 OneTrans L 可以在严格的线上 p99 延迟约束下部署，进一步大幅扩展仍受线上效率制约。更深入的系统与模型协同优化留待未来研究。

### 4.6 RQ5：线上 A/B 实验

在两个大规模工业场景评估业务影响。**Feeds** 指首页信息流，**Mall** 指包含 Feeds 和其他子场景的整体商城。按用户或账号哈希分流，在用户层面随机化。对照和实验模型都使用过去 1.5 年的生产数据训练与部署，保证对比公平。

此前的线上基线 **RankMixer+Transformer** 为对照，约有 100M 神经网络参数，未使用序列 KV 缓存。实验组使用 **OneTrans L**，带上第 3.5 节的服务优化。

报告相对于对照组的人均点击（click/u）、人均订单（order/u）、人均 GMV（gmv/u）的相对变化，以及用户级分层自助法计算的双侧 95% 置信区间。延迟使用端到端单次曝光的 p99 时间，从接收请求到发出响应，报告相对变化，越低越好。

**表 6**　线上 A/B 结果。星号 `*` 表示 $p<0.05$，`**` 表示 $p<0.01$。

| 场景 | 人均点击 | 人均订单 | 人均 GMV | p99 延迟 |
| --- | ---: | ---: | ---: | ---: |
| Feeds | +7.737% ``**`` | +4.351% ``*`` | +5.685% ``*`` | −3.91% |
| Mall | +5.143% ``**`` | +2.577% ``**`` | +3.670% ``*`` | −3.26% |

OneTrans L 在两个场景均有收益。Feeds 的人均点击提高 7.737%，人均订单提高 4.3510%，人均 GMV 提高 5.6848%，延迟下降 3.91%。Mall 的人均点击提高 5.143%，人均订单提高 2.5772%，人均 GMV 提高 3.6696%，延迟下降 3.26%。与强的非统一基线相比，统一建模提高业务指标并缩短服务时间。此外，用户活跃天数提高 0.7478%，冷启动商品人均订单显著提高 13.59%，显示出较强的泛化能力。

## 5 结论

本文提出用于个性化排序的统一 Transformer 主干 OneTrans，将此前先编码、后交互的流程合为一个模型。统一分词机制将序列与非序列特征转换成同一条 token 序列。统一 Transformer 块对同质的序列 token 共享参数，对异构非序列 token 使用专用参数，从而联合进行序列建模与特征交互。为维持大规模训练和服务的效率，金字塔调度逐步裁剪序列 token，跨请求 KV 缓存复用用户侧计算，FlashAttention 和混合精度等 LLM 工程优化进一步提高效率。大规模评估结果表明，OneTrans 的效果随宽度和深度增加呈近似对数线性增长，并在保持生产级延迟的同时带来统计显著的业务收益。这种统一设计为扩大推荐模型规模提供了一条可行路径，同时重用已在 LLM 中成熟的系统优化。

原 PDF 标注 © 2025 权利人或作者，采用 [CC BY 4.0 许可](https://creativecommons.org/licenses/by/4.0/)。本稿依据论文的 arXiv v3 预印本，正文标注已被 The Web Conference 2026 接收，正式定稿待发布。其 ACM 引用模板中的会议占位字段以预印本标识为准。

## 参考文献

1. Zheng Chai, Qin Ren, Xijun Xiao, Huizhi Yang, Bo Han, Sijun Zhang, Di Chen, Hui Lu, Wenlin Zhao, Lele Yu, et al. 2025. LONGER: Scaling Up Long Sequence Modeling in Industrial Recommenders. arXiv preprint arXiv:2505.04421 (2025).
2. Jianxin Chang, Chenbin Zhang, Yiqun Hui, Dewei Leng, Yanan Niu, Yang Song, and Kun Gai. 2023. Pepnet: Parameter and embedding personalized network for infusing with personalized prior information. In Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 3795–3804.
3. Yin-Wen Chang, Cho-Jui Hsieh, Kai-Wei Chang, Chih-Jen Lin, et al. 2010. Training and testing low-degree polynomial data mappings via linear svm. Journal of Machine Learning Research 11, 4 (2010).
4. Qiwei Chen, Huan Zhao, Wei Li, Pipei Huang, and Wenwu Ou. 2019. Behavior Sequence Transformer for E-commerce Recommendation in Alibaba. arXiv:1905.06874 [cs.IR] https://arxiv.org/abs/1905.06874
5. Heng-Tze Cheng, Levent Koc, Jeremiah Harmsen, Tal Shaked, Tushar Chandra, Hrishi Aradhye, Glen Anderson, Greg Corrado, Wei Chai, Mustafa Ispir, Rohan Anil, Zakaria Haque, Lichan Hong, Vihan Jain, Xiaobing Liu, and Hemal Shah. 2016. Wide & Deep Learning for Recommender Systems. arXiv:1606.07792 [cs.LG] https://arxiv.org/abs/1606.07792
6. Paul Covington, Jay Adams, and Emre Sargin. 2016. Deep neural networks for youtube recommendations. In Proceedings of the 10th ACM conference on recommender systems. 191–198.
7. Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. 2022. Flashattention: Fast and memory-efficient exact attention with io-awareness. Advances in neural information processing systems 35 (2022), 16344–16359.
8. Tri Dao, Aleksander Thomas, Anima Anandkumar, Matei Zaharia, and Christopher Re. 2023. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. arXiv preprint arXiv:2307.08691 (2023).
9. Yufei Feng, Fuyu Lv, Weichen Shen, Menghan Wang, Fei Sun, Yu Zhu, and Keping Yang. 2019. Deep Session Interest Network for Click-Through Rate Prediction. arXiv:1905.06482 [cs.IR] https://arxiv.org/abs/1905.06482
10. Audrunas Gruslys, Remi Munos, Ivo Daniel, Oriol Vinyals, and Koray Kavukcuoglu. 2016. Memory-Efficient Backpropagation through Time. In Advances in Neural Information Processing Systems (NeurIPS).
11. Huan Gui, Ruoxi Wang, Ke Yin, Long Jin, Maciej Kula, Taibai Xu, Lichan Hong, and Ed H. Chi. 2023. Hiformer: Heterogeneous Feature Interactions Learning with Transformers for Recommender Systems. arXiv:2311.05884 [cs.IR] https://arxiv.org/abs/2311.05884
12. Huifeng Guo, Ruiming Tang, Yunming Ye, Zhenguo Li, Xiuqiang He, and Zhenhua Dong. 2018. DeepFM: An End-to-End Wide & Deep Learning Framework for CTR Prediction. arXiv:1804.04950 [cs.IR] https://arxiv.org/abs/1804.04950
13. Junjie Huang, Jizheng Chen, Jianghao Lin, Jiarui Qin, Ziming Feng, Weinan Zhang, and Yong Yu. 2024. A comprehensive survey on retrieval methods in recommender systems. arXiv preprint arXiv:2407.21022 (2024).
14. Wang-Cheng Kang and Julian McAuley. 2018. Self-Attentive Sequential Recommendation. arXiv:1808.09781 [cs.IR] https://arxiv.org/abs/1808.09781
15. Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. 2020. Scaling laws for neural language models. arXiv preprint arXiv:2001.08361 (2020).
16. Shichen Liu, Fei Xiao, Wenwu Ou, and Luo Si. 2017. Cascade ranking for operational e-commerce search. In Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 1557–1565.
17. Paulius Micikevicius, Sharan Narang, Jonah Alben, Gregory Diamos, Erich Elsen, David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh Venkatesh, et al. 2017. Mixed precision training. arXiv preprint arXiv:1710.03740 (2017).
18. Paulius Micikevicius, Sharan Narang, Jonah Alben, Greg Diamos, Erich Elsen, David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh Venkatesh, and Hao Wu. 2018. Mixed Precision Training. In International Conference on Learning Representations (ICLR).
19. Maxim Naumov, Dheevatsa Mudigere, Hao-Jun Michael Shi, Jianyu Huang, Narayanan Sundaraman, Jongsoo Park, Xiaodong Wang, Udit Gupta, Carole-Jean Wu, Alisson G Azzolini, et al. 2019. Deep learning recommendation model for personalization and recommendation systems. arXiv preprint arXiv:1906.00091 (2019).
20. Nikil Pancha, Andrew Zhai, Jure Leskovec, and Charles Rosenberg. 2022. Pinnerformer: Sequence modeling for user representation at pinterest. In Proceedings of the 28th ACM SIGKDD conference on knowledge discovery and data mining. 3702–3712.
21. Qi Pi, Guorui Zhou, Yujing Zhang, Zhe Wang, Lejian Ren, Ying Fan, Xiaoqiang Zhu, and Kun Gai. 2020. Search-based user interest modeling with lifelong sequential behavior data for click-through rate prediction. In Proceedings of the 29th ACM International Conference on Information & Knowledge Management. 2685–2692.
22. Jiarui Qin, Jiachen Zhu, Bo Chen, Zhirong Liu, Weiwen Liu, Ruiming Tang, Rui Zhang, Yong Yu, and Weinan Zhang. 2022. Rankflow: Joint optimization of multistage cascade ranking systems as flows. In Proceedings of the 45th International ACM SIGIR Conference on Research and Development in Information Retrieval. 814–824.
23. Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. 2019. Megatron-lm: Training multi-billion parameter language models using model parallelism. arXiv preprint arXiv:1909.08053 (2019).
24. Weiping Song, Chence Shi, Zhiping Xiao, Zhijian Duan, Yewen Xu, Ming Zhang, and Jian Tang. 2019. AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks. In Proceedings of the 28th ACM International Conference on Information and Knowledge Management (CIKM ’19). ACM, 1161–1170. doi:10.1145/3357384.3357925
25. Fei Sun, Jun Liu, Jian Wu, Changhua Pei, Xiao Lin, Wenwu Ou, and Peng Jiang. 2019. BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer. arXiv:1904.06690 [cs.IR] https://arxiv.org/abs/ 1904.06690
26. Ruoxi Wang, Bin Fu, Gang Fu, and Mingliang Wang. 2017. Deep & Cross Network for Ad Click Predictions. arXiv:1708.05123 [cs.LG] https://arxiv.org/abs/1708. 05123
27. Ruoxi Wang, Rakesh Shivanna, Derek Cheng, Sagar Jain, Dong Lin, Lichan Hong, and Ed Chi. 2021. DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems. In Proceedings of the Web Conference 2021 (WWW ’21). ACM, 1785–1797. doi:10.1145/3442381.3450078
28. Xue Xia, Pong Eksombatchai, Nikil Pancha, Dhruvil Deven Badani, Po-Wei Wang, Neng Gu, Saurabh Vishwas Joshi, Nazanin Farahpour, Zhiyuan Zhang, and Andrew Zhai. 2023. Transact: Transformer-based realtime user action model for recommendation at pinterest. In Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 5249–5259.
29. Ruibin Xiong, Yunchang Yang, Di He, Kai Zheng, Shuxin Zheng, Chen Xing, Huishuai Zhang, Yanyan Lan, Liwei Wang, and Tieyan Liu. 2020. On layer normalization in the transformer architecture. In International conference on machine learning. PMLR, 10524–10533.
30. Zhichen Zeng, Xiaolong Liu, Mengyue Hang, Xiaoyi Liu, Qinghai Zhou, Chaofei Yang, Yiqun Liu, Yichen Ruan, Laming Chen, Yuxin Chen, et al. 2024. Interformer: Towards effective heterogeneous interaction learning for click-through rate prediction. arXiv preprint arXiv:2411.09852 (2024).
31. Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li, Xuan Cao, Leon Gao, Zhaojie Gong, Fangda Gu, Michael He, et al. 2024. Actions speak louder than words: Trillion-parameter sequential transducers for generative recommendations. arXiv preprint arXiv:2402.17152 (2024).
32. Buyun Zhang, Liang Luo, Yuxin Chen, Jade Nie, Xi Liu, Daifeng Guo, Yanli Zhao, Shen Li, Yuchen Hao, Yantao Yao, et al. 2024. Wukong: Towards a scaling law for large-scale recommendation. arXiv preprint arXiv:2403.02545 (2024).
33. Biao Zhang and Rico Sennrich. 2019. Root mean square layer normalization. Advances in neural information processing systems32 (2019).
34. Guorui Zhou, Na Mou, Ying Fan, Qi Pi, Weijie Bian, Chang Zhou, Xiaoqiang Zhu, and Kun Gai. 2018. Deep Interest Evolution Network for Click-Through Rate Prediction. arXiv:1809.03672 [stat.ML] https://arxiv.org/abs/1809.03672
35. Guorui Zhou, Chengru Song, Xiaoqiang Zhu, Ying Fan, Han Zhu, Xiao Ma, Yanghui Yan, Junqi Jin, Han Li, and Kun Gai. 2018. Deep Interest Network for Click-Through Rate Prediction. arXiv:1706.06978 [stat.ML] https://arxiv.org/abs/ 1706.06978
36. Han Zhu, Xiang Li, Pengye Zhang, Guozheng Li, Jie He, Han Li, and Kun Gai. 2018. Learning tree-based deep model for recommender systems. In Proceedings of the 24th ACM SIGKDD international conference on knowledge discovery & data mining. 1079–1088.
37. Jie Zhu, Zhifang Fan, Xiaoxie Zhu, Yuchen Jiang, Hangyu Wang, Xintian Han, Haoran Ding, Xinmin Wang, Wenlin Zhao, Zhen Gong, Huizhi Yang, Zheng Chai, Zhe Chen, Yuchao Zheng, Qiwei Chen, Feng Zhang, Xun Zhou, Peng Xu, Xiao Yang, Di Wu, and Zuotao Liu. 2025. RankMixer: Scaling Up Ranking Models in Industrial Recommenders. arXiv:2507.15551 [cs.IR] https://arxiv.org/abs/2507. 15551
