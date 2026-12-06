<h1 align="center">Paper KM</h1>

<p align="center"><strong>广告、推荐与搜索论文知识库</strong><br>
从候选召回、粗排与精排，到转化率预估、自动出价与拍卖。</p>

<p align="center">
  <a href="#阅读路线">阅读路线</a> ·
  <a href="#按方向浏览">按方向浏览</a> ·
  <a href="#用-codex-翻译论文">用 Codex 翻译论文</a>
</p>

![米白纸上的三张研究图，依次表现候选召回、多阶段排序和延迟转化](./assets/readme/paper-km-research-cover.webp)

## 阅读路线

**第一次读延迟反馈？** 先看[核心论文与演进全景指南](./广告/延迟反馈建模/延迟反馈建模（Delayed_Feedback_Modeling）核心必读论文与演进全景指南.md)，再沿着下面的顺序看各篇论文解决了什么问题。

### 广告转化 · 从最终会不会转化，到什么时候转化

1. **DFM · 展示广告中的延迟反馈建模**\
   从点击后的最终转化概率和延迟分布入手，理解模型怎么使用暂未转化的样本。[白话笔记](./广告/延迟反馈建模/展示广告中的延迟反馈建模.md) · [HTML 译文](./广告/延迟反馈建模/Modeling%20Delayed%20Feedback%20in%20Display%20Advertising.html)
2. **NoDeF · 非参数延迟反馈模型**\
   看模型如何用核函数表示随广告和用户特征变化的延迟分布。[Markdown 译文](./广告/延迟反馈建模/A%20Nonparametric%20Delayed%20Feedback%20Model%20for%20Conversion%20Rate%20Prediction.md) · [HTML 译文](./广告/延迟反馈建模/A%20Nonparametric%20Delayed%20Feedback%20Model%20for%20Conversion%20Rate%20Prediction.html)
3. **Defer · 真实负样本很重要**\
   看持续训练如何补入真实负样本，并通过重要性加权修正训练分布。[Markdown 译文](./广告/延迟反馈建模/Real%20Negatives%20Matter-%20Continuous%20Training%20with%20Real%20Negatives%20for%20Delayed%20Feedback%20Modeling.md) · [HTML 译文](./广告/延迟反馈建模/Real%20Negatives%20Matter-%20Continuous%20Training%20with%20Real%20Negatives%20for%20Delayed%20Feedback%20Modeling.html)
4. **点击后多次转化**\
   看延迟分桶和温度计编码如何处理同一次点击产生的多次转化。[Markdown 译文](./广告/延迟反馈建模/Handling%20Many%20Conversions%20Per%20Click%20in%20Modeling%20Delayed%20Feedback.md) · [HTML 译文](./广告/延迟反馈建模/Handling%20Many%20Conversions%20Per%20Click%20in%20Modeling%20Delayed%20Feedback.html)

### 推荐排序 · 从阶段间一致性，到统一建模

- **粗排阶段的排序一致性**　用 RCS 衡量粗排保留了多少精排原本会选中的候选，再看蒸馏和排序学习如何改善一致性。[Markdown 译文](./推荐/粗精排一致性/On%20Ranking%20Consistency%20of%20Pre-ranking%20Stage.md) · [HTML 译文](./推荐/粗精排一致性/On%20Ranking%20Consistency%20of%20Pre-ranking%20Stage.html)
- **OneTrans 系列**　先看如何统一特征交互与序列建模，再看统一模型如何延伸到召回、粗排与精排。[OneTrans](./推荐/OneTrans.md) · [OneTrans-V2](./推荐/onetrans_v2.md)

### 竞价与拍卖 · 从出价策略，到市场机制

- **在线广告中的自动出价与拍卖综述**　串起自动出价策略、拍卖机制、市场均衡和效率。[Markdown 译文](./强化学习/autobidding-survey-zh-web/content/translation.md) · [逐章白话导读](./强化学习/自动出价综述｜逐章白话导读.html)
- **搜索广告的通用拍卖机制**　从搜索广告场景理解拍卖机制。[HTML 译文](./强化学习/搜索广告的通用拍卖机制｜全文中文翻译.html)

## 按方向浏览

- **广告**　[转化与延迟反馈](./广告/延迟反馈建模/) · [实时竞价](./实时竞价/) · [强化学习与出价](./强化学习/)
- **推荐**　[推荐论文](./推荐/) · [粗排与精排一致性](./推荐/粗精排一致性/)
- **搜索**　[搜索广告拍卖机制](./强化学习/搜索广告的通用拍卖机制｜全文中文翻译.html)

Markdown 在 GitHub 上可以直接阅读。HTML 版可下载后用浏览器打开。

## 用 Codex 翻译论文

在 Codex 中打开本仓库，输入技能名和 PDF 路径。

```text
用 $paper-translation 把「你的论文.pdf」翻译成中文
```

默认在原 PDF 同目录生成同名的 Markdown 源稿和 HTML 阅读版。参考文献与编号保留原文，也可以指定目标语言、章节或输出目录。[查看技能说明](./.agents/skills/paper-translation/SKILL.md)
