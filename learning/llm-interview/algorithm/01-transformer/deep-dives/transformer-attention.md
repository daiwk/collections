# B1 Transformer 与手写注意力

从一个 token 的前向计算走到交叉熵梯度，能写、能测，也能解释每个维度。

[交互版与调参实验](transformer-attention.html)　·　[目录](../../../deep-dives.md)

用户昨天看过一台相机，今天要从几十支镜头里挑一支。历史里有三条信息可能重要，机身卡口、价格和近一周摄影兴趣。若先把所有行为平均成一个向量，同一位用户面对不同镜头只能交出同一份摘要。能否等看到候选，再决定去历史中的哪个位置取什么信息？从这个问题可以推导出注意力，也能看清它为什么昂贵。

## 一个因果注意力头怎样写回残差流

![一个因果注意力头怎样写回残差流](transformer-attention.svg)

1. **分头**　图里展开一个头。若采用 Pre-LN，Q、K、V 都由归一化后的 X 投影得到，残差支路直接保留 X。
2. **寻址**　先做点积，再屏蔽未来，最后逐行归一化。P 的第 i 行只决定第 i 个查询怎样读历史。
3. **写回**　每个头都用自己的 P 混合 V，合头投影到 D 维后才与 X 相加。后续 FFN 子层另有一条残差。

## 调参实验

[缓存前缀以后，因果掩码该从哪一列开始？](transformer-attention.html#try)

每个新查询都偏好第 0 列。改变缓存长度，观察真实可见范围、概率和错误掩码漏掉的位置。格内数字是百分比。

- 已缓存的位置数 C　初值 3，范围 0 至 5，步长 1
- 新查询数 T　初值 3，范围 1 至 5，步长 1
- 第 0 列的缩放后分数　初值 1.5，范围 0 至 4，步长 0.5

## 发展脉络

**2017**　Transformer 用注意力直接连接远处位置。训练可以并行处理整段已知文本，自回归生成仍按步推进。

**2019–2020**　RMSNorm 简化归一化，Pre-LN 研究解释残差路径对训练的影响，GLU 系列给前馈层增加乘性门控。

## 先画一个头，区分寻址与取值

把候选放在历史之后。在一个头里，候选位置的查询向量提出问题，所有可见位置的键向量用来匹配，值向量承载取回的内容。一个商品的标题可以很适合做匹配，但打分时可能还需要它的价格、购买次数等信息。键和值来自同一份输入，却通过不同的线性层产生，给两项工作留出不同的表示空间。

$$
\begin{aligned}
Q_h&=XW^Q_h,\quad K_h=XW^K_h,\quad V_h=XW^V_h\\
S_h&=Q_hK_h^\top/\sqrt d+M\\
P_h&=\operatorname{softmax}_{\rm row}(S_h),\quad O_h=P_hV_h\\
Y&=[O_1\mid\cdots\mid O_H]W^O
\end{aligned}
$$

省略批维。$X$ 有 $T$ 行，每行是宽度 $D$ 的位置表示。设 $H$ 个头等宽，$d=D/H$。每头三块权重都是 $D\times d$，所以 $Q_h,K_h,V_h$ 为 $T\times d$。$S_h$ 的第 $i$ 行、第 $j$ 列表示位置 $i$ 对位置 $j$ 的匹配。掩码 $M$ 对可见项加零，对不可见项加负无穷。按行归一化后，$O_h$ 恢复为 $T\times d$。竖线表示沿特征维拼接，$W^O$ 是 $D\times D$ 的跨头混合矩阵。

例如某行只允许看两条行为，一个头得到 $[0,\ln 3]$，权重是 $[1/4,3/4]$，若两个值在某通道分别为 2 和 6，就读出 5。另一个头可以把权重颠倒，读出 3。单头即使把值向量加宽，这次聚合仍然让所有通道共用同一组位置权重。多头允许同时存在不同分布，但没有机制保证第一头一定表示卡口、第二头一定表示价格。

## 缩放、掩码与训练目标，一行分数的三道检查

假设初始化时查询和键各维独立、均值零、方差一。每个乘积的方差为一，$d$ 项相加的标准差变成 $\sqrt d$。若不缩放，增大头维会推高分数差，softmax 更容易饱和。行内减去最大值可以防溢出，却不能缩小分数差。训练后分量可能相关，这时应该检查各头分数、范数和熵。

$$
\begin{aligned}
M_{ij}=0&\ \Longleftrightarrow\ j\le C+i\ \land\ j\text{ valid}\\
p_a&=\frac{\exp(z_a-m)}{\sum_b\exp(z_b-m)},\quad m=\max_b z_b\\
\ell&=-\log p_y,\qquad \partial\ell/\partial z_a=p_a-\mathbf1_{a=y}
\end{aligned}
$$

第一行用从零开始的位置，$C$ 是已经缓存的连续有效前缀长度，$i$ 是新片段内的查询序号，$j$ 是整个序列的键序号。其余掩码项取负无穷。若前缀有四个位置，两个新查询能看到五个和六个键。直接构造左上角下三角矩阵会误删四列。遇到左填充应使用真实位置号，全屏蔽行要显式跳过，避免负无穷减负无穷。

后两行转向最后的词表预测。$z_a$ 是词 $a$ 的未归一化分数，$y$ 是下一词的真值。把损失展开为对数指数和减去 $z_y$ 再求导，就得到预测分布减独热标签。输入“开始、机身、镜头”时，第二个位置预测镜头，所以它能看机身自身。若标签没有错一位，模型可能只学会抄写当前词。

## 跨位置读取之后，为什么还要前馈层

注意力已经读出了若干特征，下一步还要判断它们组合起来意味着什么。例如卡口相同且价格接近时才提高候选得分。前馈层对每个位置独立应用同一组非线性函数。把注意力和前馈层串起来，后续层可以继续读取这些新算出的组合特征。

$$
\begin{aligned}
R(x)&=\gamma\odot x/\sqrt{D^{-1}\sum_{i=1}^{D}x_i^2+\epsilon}\\
u&=x+\operatorname{Attn}(R(x))\\
y&=u+\left[\operatorname{SiLU}(R(u)W_g)\odot R(u)W_u\right]W_d
\end{aligned}
$$

这里 $R$ 是逐行计算的 RMSNorm，$\gamma$ 是可学习缩放，$\epsilon$ 防止除零。为简洁将两个子层各自的归一化都记作 $R$。Pre-LN 描述归一化放在哪里，RMSNorm 描述怎样算。若给每维同时加 10，LayerNorm 会先减去均值，RMSNorm 则通常改变输出方向。残差外侧保留恒等通路，让梯度可直接穿过子层。

SwiGLU 的 $W_g,W_u$ 把宽度从 $D$ 扩至 $F$，$W_d$ 再降回 $D$。$\odot$ 表示逐元素相乘，$\operatorname{SiLU}(a)=a\,\sigma(a)$，这个门可以输出负数。若和传统中间宽度 $4D$ 的两层网络等参数比较，忽略偏置要令 $3DF=8D^2$，解出 $F=8D/3$。固定相同的中间宽度会多给门控版一半参数。

## 白板推导，反向为什么无须保存整个雅可比

先只看一个头，略去头标。令 $G=\partial L/\partial O$ 为后续网络送回的梯度，矩阵名前的 $\mathrm d$ 表示损失对它的梯度。对一行概率 $p$，softmax 的雅可比是 $\operatorname{diag}(p)-pp^\top$。它乘以一个向量，只需逐项相乘再减去按概率加权的均值。

$$
\begin{aligned}
\mathrm dV&=P^\top G,\quad \mathrm dP=GV^\top\\
r_i&=\sum_j P_{ij}\,\mathrm dP_{ij}=\sum_c O_{ic}G_{ic}\\
\mathrm dS_{ij}&=P_{ij}(\mathrm dP_{ij}-r_i)\\
\mathrm dQ&=\mathrm dS K/\sqrt d,\quad \mathrm dK=\mathrm dS^\top Q/\sqrt d
\end{aligned}
$$

第二行的等号来自交换求和次序。把 $\mathrm dP_{ij}$ 展成 $G_i$ 与 $V_j$ 的点积，先对位置 $j$ 按 $P_{ij}$ 加权，就得到 $O_i$，剩下沿通道 $c$ 做点积。于是每行只要一个数 $r_i$。若还保留前向每行的对数归一化常数，反向就能按块重建概率。带 dropout 时还需复现同一批随机掩码。

验收时先用双精度、小矩阵、关闭随机性，对比独立实现的输出和三个输入的梯度。再修改最后一个值向量，检查此前各位置输出完全不变。第一组查微积分和布局，第二组查未来泄漏。

## 把历史压成状态，线性注意力为什么能递推

换一个相似度定义。若查询和键的匹配可写成有限维非负特征向量的内积，就能把求和移到查询之前。这里改用列向量，$\phi(q),\phi(k)\in\mathbb R^r$，值 $v\in\mathbb R^{d_v}$。从零矩阵和零向量出发，有

$$
\begin{aligned}
A_t&=A_{t-1}+v_t\phi(k_t)^\top,\quad z_t=z_{t-1}+\phi(k_t)\\
o_t&=\frac{A_t\phi(q_t)}{z_t^\top\phi(q_t)}
\end{aligned}
$$

分子展开后恰好是历史各值乘以对应的核相似度之和，分母把这些权重归一化，需保证分母正。每头状态由 $d_v\times r$ 的 $A$ 和长度 $r$ 的 $z$ 构成，长度翻倍时不必再给这个状态增容。固定维度下，每步更新代价为 $O(rd_v)$。标准 softmax 的指数内积一般不能靠有限维特征精确表示，直接换成这套公式会改变模型函数。

代价可以手算。假设两次用完全相同的键记录同一件商品，值先是 2 后是 6，归一化读取会得到 4。如果第二次写入是纠正旧价格，我们希望读出 6。固定状态中的加法没有提供这种覆盖语义。

## 门控 Delta 更新，何时忘掉、何时改写

考虑另一类递推层，让状态 $S$ 直接充当从键到值的线性映射。读出旧预测，与当前真值做差，只把这部分误差写回相应方向。以下采用 Gated DeltaNet 的列向量约定，省略短卷积、投影和输出门。

$$
\begin{aligned}
U_t&=\alpha_t S_{t-1}\\
S_t&=U_t+\beta_t(v_t-U_tk_t)k_t^\top\\
o_t&=S_tq_t
\end{aligned}
$$

$k_t,q_t$ 是 $d_k$ 维向量，$S_t$ 的形状为 $d_v\times d_k$。衰减因子 $\alpha_t$ 控制全局保留，写入系数 $\beta_t$ 控制纠正幅度。对单位长度的键，更新后再读该键得到 $(1-\beta_t)U_t k_t+\beta_t v_t$。令两个系数都趋于 1，旧值 2 就能被新值 6 覆盖。与当前键正交的方向只受整体衰减影响，非正交的旧记忆却可能被顺带改写。

这给混合架构提供了动机。Qwen3-Next 的公开模型卡列出每三层 Gated DeltaNet 配一层 Gated Attention。递推层控制状态规模，保留的注意力层仍能逐位置检索。评估时应把重复改写、相似键干扰、久远证据找回分开测，也要单独核算保留注意力层的缓存。

## 本章要点

若需要完整保留任意位置间的相互作用，下一步要解决距离怎样影响打分，以及长序列的中间结果怎样放得下。若任务更依赖持续更新少数状态，递推可能更划算，可以用同键改写和相邻键干扰实验检验。

**一次前向**　设批量 B、长度 T、宽度 D、头数 H、头维 d=D/H。经典多头注意力把 [B,T,D] 投影并转置为三组 [B,H,T,d]。S=QKᵀ/√d + mask，P=softmax(S)，O=PV。沿最后一维归一化，再合头、输出投影。

**残差支路**　常见解码块先算 u=x+Attention(Norm(x))，再算 y=u+FFN(Norm(u))。注意力在位置之间搬运信息，FFN 在各位置独立做特征变换，两个子层的输出宽度都要回到 D。

**监督信号**　输入 [BOS,甲,乙] 对齐目标 [甲,乙,EOS]。单位置损失为 logsumexp(z)−z_y，梯度为 softmax(z)−onehot(y)。按有效 token 求均值时还要除以有效数。

## 动手验证

限时 20 分钟，写出单个多头注意力核心。取 B=2、H=4、T=5、d=8，用双精度比较参考实现的输出和 Q/K/V 梯度，误差应小于 1e−8。再改最后一个 V，验证前四个输出不变。

## 自测与解答

### 1. 注意力为什么除以 √d？减去行最大值可以替代吗？

在每个分量独立、零均值、单位方差的近似下，点积是 d 个乘积的和，方差约为 d。除以 √d 把尺度拉回常数量级，减轻 softmax 过早饱和。减行最大值只平移 logits，概率完全不变，作用是防止指数溢出。

**追问**　训练后分量有相关性怎么办？

这个推导只给初始化附近的量级。我会按层看 Q、K 范数、最大 logit 和注意力熵，定位个别头的异常，再对照 QK 归一化或限制投影权重的方案。

**易错点**　缩放看每头参与点积的维数，不能直接套模型宽度 D。

### 2. 手写 PyTorch 因果自注意力，假设 Q、K、V 已经分头且等长。

输入为 [B,H,T,d]，无 padding、无 dropout。核心代码如下。

~~~python
T = q.size(-2)
s = (q @ k.transpose(-2, -1)) / q.size(-1)**0.5
keep = torch.ones(T, T, device=q.device, dtype=torch.bool).tril()
p = s.masked_fill(~keep, -torch.inf).softmax(dim=-1)
out = (p @ v).transpose(1, 2).reshape(q.size(0), T, -1)
~~~

合头后再接输出线性层。低精度实现需额外考虑分数与 softmax 的计算精度。

**追问**　如果有左填充或者 KV cache，mask 要改哪里？

比较两个位置的真实序号，允许 key_pos ≤ query_pos 且 key 有效。缓存长度为 C 时，新查询 i 可见到 C+i。无效查询若整行都被屏蔽，先给它安全的占位项，算完再置零，避免全负无穷产生 NaN。

**易错点**　直接对 1×(C+1) 的解码分数做左上角 tril，只能看到首个 key。

### 3. Pre-LN 为什么往往更好训练？它与 RMSNorm 是同一件事吗？

Pre-LN 在子层前归一化，y=x+F(Norm(x))，雅可比含直接的恒等项。Post-LN 则连残差一起经过归一化，深层堆叠时初始化附近的梯度尺度更敏感。RMSNorm 讨论的是算子本身，计算 γ⊙x/√(mean(x²)+ε)，不去均值。两项设计可以独立选择。

**追问**　把输入所有维度加 10，LayerNorm 和 RMSNorm 怎样变化？

忽略浮点误差，LayerNorm 减均值后不变。RMSNorm 的分子、分母都会改变，输出方向通常也变。判断实现是否混淆时可以用这个小测试。

**易错点**　Pre-LN 仍可能需要 warmup，特别是大批量和较高峰值学习率。

### 4. 把标准 FFN 换成 SwiGLU，参数量不变时中间维度该怎么定？

标准 D→4D→D 有约 8D² 个参数。SwiGLU 算 (SiLU(xWg)⊙xWu)Wd，两个升维矩阵和一个降维矩阵共 3DF 个参数，因此 F≈8D/3。实现会结合张量并行度和硬件对齐取整。

**追问**　门控值为什么不一定落在 0 到 1 之间？

SiLU(z)=z·sigmoid(z)，输出可以为负或超过 1。它逐维调制另一个投影分支，可以放大、压小或改变符号。收益要在等参数量、等 token 或等算力的受控实验里核验。

**易错点**　若保留 4D 中间宽度，前馈参数量会从 8D² 增至 12D²。

### 5. 不用构造完整 softmax 雅可比，如何推导注意力反向？

令 G=∂L/∂O。由 O=PV 得 dV=PᵀG，dP=GVᵀ。每行 softmax 的雅可比是 diag(p)−ppᵀ，因此 dS=P⊙(dP−rowsum(P⊙dP))，求和结果按行广播。最后 dQ=dS·K/√d，dK=dSᵀ·Q/√d。

**追问**　为什么高效实现可以在反向时重算概率？

存每行的 logsumexp 值 ℓ 后，局部块上可重算 P=exp(S−ℓ)。rowsum(P⊙dP) 又等于对应行 O 与 G 的内积。这样能在片上分块计算，省去把完整概率矩阵写回显存的开销。

**易错点**　该推导假设无 dropout。训练时若使用 dropout，重算必须复现前向随机掩码。

### 6. 标准注意力、线性注意力、FlashAttention 的“快”分别来自哪里？

标准因果注意力按查询对历史做 softmax 加权。核特征线性注意力把相似度写成 φ(q)ᵀφ(k)，先累积 S=Σφ(k)vᵀ 和 z=Σφ(k)，输出 φ(q)ᵀS / (φ(q)ᵀz)。固定特征维度和头维，递推状态大小与序列长度无关。FlashAttention 保留稠密 softmax 语义，以分块和在线归一化减少显存读写。

**追问**　可以把标准 softmax 的 QKᵀV 直接改成 Q(KᵀV) 吗？

不能跨过 softmax 换结合顺序。有限维核映射通常换了相似度或在近似原核。线性版本还要比较状态更新开销、长历史信息压缩和逐条精准回忆能力。

**易错点**　把线性空间、线性算术量和实际速度当成同一件事。

## 关联章节

[指令微调与 LoRA](../../04-posttraining/deep-dives/sft-lora.md)

## 延伸阅读

- [因果注意力与 QKV](../causal-attention.html)
- [LayerNorm、RMSNorm 与残差](../norm-residual.html)
- [SwiGLU 与 FFN 宽度](../swiglu-ffn.html)
- [线性注意力与状态递推](../../02-architectures/linear-attention.html)
- [DeltaNet 与 Gated DeltaNet](../../02-architectures/gated-delta-net.html)
- [线性注意力与递推状态](https://arxiv.org/abs/2006.16236)
- [Transformer 原论文](https://arxiv.org/abs/1706.03762)
- [Pre-LN 与 Post-LN](https://arxiv.org/abs/2002.04745)
- [RMSNorm](https://arxiv.org/abs/1910.07467)
- [GLU Variants](https://arxiv.org/abs/2002.05202)
- [FlashAttention 算法与反向推导](https://arxiv.org/abs/2205.14135)
- [线性注意力的递推形式](https://arxiv.org/abs/2006.16236)
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- [Qwen3-Next 架构及混合布局](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)
