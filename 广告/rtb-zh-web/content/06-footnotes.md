## 脚注

<p class="footnote" id="fn1"><strong>1.</strong> 参见 Google DoubleClick 的 RTB 介绍：<a href="https://static.googleusercontent.com/media/74.125.224.88/en/88/doubleclick/pdfs/what-is-rtb.pdf">What is RTB?</a></p>

<p class="footnote" id="fn2"><strong>2.</strong> 参见 <a href="https://adexchanger.com/publishers/year-header-bidding-went-mainstream/">The Year Header Bidding Went Mainstream</a>。</p>

<p class="footnote" id="fn3"><strong>3.</strong> 在头部竞价中，媒体在网页的头部加入 JavaScript 代码。用户请求网页时，这段代码会在媒体处理自己的预约库存之前，先联系支持这种机制的广告交易平台和广告主，请求其出价。参见 <a href="https://martechtoday.com/martech-landscape-what-is-header-bidding-and-why-should-publishers-care-157065">MarTech 对头部竞价的介绍</a>。</p>

<p class="footnote" id="fn4"><strong>4.</strong> 例如，参见 <a href="https://www.exchangewire.com/blog/2012/01/31/to-rtb-or-not-rtb/">To RTB or Not RTB</a>，以及 <a href="http://blog.retargeter.com/general/why-publishers-shouldnt-be-afraid-real-time-bidding">Why Publishers Shouldn’t Be Afraid of Real-Time Bidding</a>。</p>

<p class="footnote" id="fn5"><strong>5.</strong> Chen 等（2014）研究的广告平台拥有 374 位活跃广告主，但每次 RTB 曝光平均只收到 5 个出价。</p>

<p class="footnote" id="fn6"><strong>6.</strong> 参见 <a href="http://digiday.com/platforms/what-is-real-time-bidding/">Digiday：What Is Real-Time Bidding?</a></p>

<p class="footnote" id="fn7"><strong>7.</strong> 参见 <a href="http://rubiconproject.com/blog/using-dynamic-price-floors-to-protect-publisher-value/">Using Dynamic Price Floors to Protect Publisher Value</a>。</p>

<p class="footnote" id="fn8"><strong>8.</strong> 参见 <a href="https://adexchanger.com/publishers/year-header-bidding-went-mainstream/">The Year Header Bidding Went Mainstream</a>。</p>

<p class="footnote" id="fn9"><strong>9.</strong> 参见 <a href="http://www.businessinsider.com/header-bidding-gains-momentum-drives-up-publisher-ad-revenue-2016-5">Business Insider 关于头部竞价增长及媒体广告收入的报道</a>。</p>

<p class="footnote" id="fn10"><strong>10.</strong> 参见 <a href="http://www.slideshare.net/SearchLaboratory/the-future-of-display-advertising-31126811">The Future of Display Advertising</a>。</p>

<p class="footnote" id="fn11"><strong>11.</strong> 如果媒体对消费者拥有部分信息，也能得到类似结果。例如，假设媒体知道每位消费者位于 $[0,1/3)$、$[1/3,2/3]$ 或 $(2/3,1]$ 中的哪一个区间，但不知道其精确位置。媒体会通过预约合同，将第一个区间的消费者全部以单价 $5/6$ 卖给广告主 1，将第三个区间的消费者全部以同样的价格卖给广告主 2。中间区间的结果类似于命题 3：位于 $[5/9,2/3]$ 的消费者通过 RTB 卖给广告主 2，位于 $[1/3,5/9]$ 的消费者通过预约合同卖给广告主 1。</p>

<p class="footnote" id="fn12"><strong>12.</strong> 固定价格是预约合同中常见的定价方式。不过，第 4.4 节将讨论可提高媒体收入的其他机制。</p>

<p class="footnote" id="fn13"><strong>13.</strong> 其他配给规则，例如随机确定优先购买的广告主，或按需求比例分配，即 $s_i=Ud_i/(d_1+d_2)$，都会产生相同的均衡结果。</p>

<p class="footnote" id="fn14"><strong>14.</strong> 实际 RTB 拍卖中有一种变体，会设置两个底价：硬底价 $R$ 和软底价 $R'>R$。如果最高出价低于 $R$，曝光不成交；如果最高出价超过 $R'$，赢家支付 $R'$ 和第二高出价中较大者；如果最高出价介于 $R$ 和 $R'$ 之间，赢家按自己的出价支付，即采用第一价格规则。在本文中，广告主知道彼此对曝光的估值，所以软底价 $R'$ 不影响均衡收益。Zeithammer（2017）表明，即使广告主不知道彼此的估值，也能得到同样的结论。</p>

<p class="footnote" id="fn15"><strong>15.</strong> 现实中，媒体会在消费者到达后实时设置底价，因此我们把底价决策放在第 3 阶段，而不是第 1 阶段。在第 4.1 节中，第 1、2 阶段尚未确定实际到访消费者数量；这一不确定性会影响均衡底价。</p>

<p class="footnote" id="fn16"><strong>16.</strong> 实际上，媒体并不一定承诺把曝光分配给出价最高的 RTB 广告主。它可以先观察出价，再把曝光分配给预约合同，即便最高出价已超过底价。可以证明，在最优底价下，即使没有这样的承诺，媒体也不会采取这种做法。因此，这一假设简化了分析，但不改变均衡结果。正式证明可向作者索取。</p>

<p class="footnote" id="fn17"><strong>17.</strong> 命题 2 的证明也包含 $s_1=s_2=0$ 的情形。</p>

<p class="footnote" id="fn18"><strong>18.</strong> 附录证明了这里关于底价足够高的条件。</p>

<p class="footnote" id="fn19"><strong>19.</strong> Ghosh 等（2009）研究媒体如何代表签订预约合同的广告主在 RTB 中竞价。他们通过随机化出价，使分配结果更具有代表性，或者说更加公平。</p>

<p class="footnote" id="fn20"><strong>20.</strong> 如果两位广告主对消费者的估值相互独立，并且分别服从 $[0,1]$ 上的均匀分布，也会得到类似于命题 3 的结果。媒体设定预约价格 $p=(11-\sqrt{5})/24\approx0.365$，低于没有 RTB 时的价格 $0.5$；设定预约供给 $U=(\sqrt{5}-1)/2\approx0.618$；设定 RTB 底价 $R=(\sqrt{5}-1)/2\approx0.618$，高于仅使用 RTB 时的最优底价 $0.5$。广告主 1 买下全部 $U$ 次预约曝光，并且不参与 RTB；广告主 2 对估值不低于 $R$ 的曝光竞价，并按价格 $R$ 获得这些曝光。</p>

<p class="footnote" id="fn21"><strong>21.</strong> 由媒体拥有的私有广告交易平台的发展，可能缓解固定费用方面的限制。例如，媒体可以通过按月收取订阅费，允许广告主访问其私有交易平台。</p>

<p class="footnote" id="fn22"><strong>22.</strong> Varian 和 Harris（2014）指出，这也是 Google 没有把广义第二价格拍卖（GSP）改为 VCG 拍卖的一个原因。</p>

以上链接按原文保留，内容及可访问性可能随时间变化。
