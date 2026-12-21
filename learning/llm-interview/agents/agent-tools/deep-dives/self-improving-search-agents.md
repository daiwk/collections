# 自我提升搜索 Agent：Policy-Guided Task Synthesis

这页整理论文 [Training at the Capability Frontier: Self-Improving Search Agents via Policy-Guided Task Synthesis](https://arxiv.org/abs/2612.28290)。论文的核心不是“让 Agent 多搜几次”，而是让**当前策略的失败轨迹反过来决定下一轮训练题目**，并用证据图监督最终报告与上下文压缩。

- [论文 HTML](https://arxiv.org/html/2612.28290)
- [论文 PDF](https://arxiv.org/pdf/2612.28290)
- [后训练与强化学习：从 next-token 到 RLVR](../../../algorithm/04-posttraining/deep-dives/post-training-rl-from-ground-up.md)
- [RAG 与证据归因](../../../algorithm/05-evaluation/deep-dives/rag-evidence-attribution.md)
- [Agent 工具与可靠性](agent-tools-reliability.md)

## 1. 论文解决什么问题

长程搜索 Agent 的训练有三个互相牵制的问题：

1. 真实 Web 搜索昂贵、慢，难以支持大量 rollout。
2. 训练题目要有唯一可验证答案，又要对当前策略保持足够难度。
3. 搜索轨迹长度差异巨大，严格同步的 RL 会被最慢轨迹拖住，长上下文还需要不断压缩。

论文训练 Cirrus-Search-35B，底座是 Qwen3.5-35B-A3B。策略每提升一轮，就用它作为 blind solver 去筛选、修订下一轮问题，使训练数据靠近 capability frontier。

## 2. 先造一个可负担的搜索环境

作者建立本地 search/visit 环境来替代训练期间的 live web：

- 语料约 6.45 亿文档，由 FineWeb snapshot 和英文 Wikipedia 组成。
- 标题、全文和重叠 passage 各建 BM25 索引，再用加权 Reciprocal Rank Fusion 合并排序。
- `search` 返回标题、URL、snippet 和 reference ID，`visit` 根据 ID 读取页面，并用辅助 LLM 提取与当前目标相关的证据。
- 在 3,923 个 held-out query 上，本地检索 top-10 找回 live search 标注支持页的比例为 73.9%，BM25 全文单索引为 67.1%。
- 部署约需 5 TB 存储，RL 搜索调用的中位延迟约 2.5 秒。作者估算 50,000 条、每条 200 步的 rollout，仅搜索 API 费就可能超过 10,000 美元。

本地环境的目标是**保留工具接口和检索分布的关键性质**，而不是复制真实 Web 的全部动态。训练后仍需在 live search 上验证迁移。

## 3. 用证据图合成多跳问题

### 从链接到事实图

1. 以一个 anchor page 为中心，收集若干跳内的合格页面和超链接。
2. 读取超链接附近的 passage，用 LLM 抽取 subject–relation–object 事实三元组。
3. 只保留 passage 真正支持关系的有向边。
4. 选择被多个不同页面指向的实体作为 reference answer。
5. 从不同起点回溯到答案，偏好共享边少、长度不同的多条证据路径。

图的作用是把“问题为什么唯一指向这个答案”显式化。它同时为题目生成和 reward 评估提供可追溯的 claims。

### 两个合成循环

| 循环 | 适合阶段 | 做法 | 取舍 |
| --- | --- | --- | --- |
| High-throughput | SFT 冷启动 | 批量生成问题，路径存在性检查，BM25 shortcut 筛选，critic 排序，盲搜一次 | 每小时接受题目约多 10 倍，但质量较低 |
| Verification-guided | RL | 逐条检查 clue 是否有来源支持，搜索验证是否存在另一答案，盲搜多次，最终独立审计 | 计算更贵，但盲评中 94.1% 的时候优于原始高吞吐题 |

题目不能只凭措辞和 reference answer 判断难度。策略可能找到另一个同样满足线索的答案，也可能绕过一条错误 clue 仍然答对。必须把搜索行为纳入题目验收。

## 4. Policy-guided self-improvement loop

训练循环可以写成：

```text
evidence graphs
      ↓
task synthesis loop → candidate questions
      ↓
current policy as blind solver
      ↓
search attempts reveal difficulty, shortcuts, ambiguity
      ↓
filter / revise / verify questions
      ↓
SFT or asynchronous RL
      ↺ updated policy guides the next synthesis round
```

SFT 阶段优先规模和多样性，用 high-throughput loop 生成成功 teacher trajectories。RL 阶段优先训练信号可信，用 verification-guided loop 刷新未解决题目并生成新证据图。

## 5. SFT 不只学习“搜到答案”

每个问题从 teacher 采多条独立轨迹，只保留最终正确且错误恢复不过度的轨迹。偶发错误后成功纠正的轨迹可以保留错误动作和环境反馈，但把错误动作 mask 出 SFT loss，让模型看见恢复过程而不模仿错误。

### Context compaction

当搜索结果和页面摘要快填满上下文时，环境发出 compaction 指令。压缩笔记需要能够支持新 context 继续搜索，至少保留：

- 已证实事实及来源。
- 候选答案与已核对的约束。
- 已经发过的 query 和未解决的缺口。
- 下一步计划。

SFT 阶段可以用更详细的提示塑造高质量示范。RL 阶段只保留“写进度笔记”的一般要求，让模型自己发展压缩策略，避免把固定格式当成唯一解法。

## 6. 用 claim checklist 设计 outcome-gated reward

单纯奖励“最终答案正确”会鼓励找到第一个看似合理的候选，也不会告诉模型 compaction 是否丢失了关键证据。论文从生成问题所用的 evidence graph 中提取私有 claim checklist (C)。

### Final report coverage

LLM judge 检查最终报告漏掉的 claims (M\subseteq C)，定义缺失比例：

$$
Q=\frac{|M|}{|C|}
$$

### Compaction retention

第 (t) 次压缩前理论上可建立的 claims 为 (E_t)，新笔记保留的为 (N_t)。若共有 (T) 次压缩：

$$
L=\begin{cases}
\frac1T\sum_{t=1}^{T}\frac{|E_t\setminus N_t|}{|C|},&T>0\\
0,&T=0
\end{cases}
$$

### 只给答对轨迹辅助奖励

令 (Y) 是答案是否正确的二元结果，轨迹奖励为：

$$
R=Y\left(1-\lambda_QQ-\lambda_LL\right)
$$

这样错误答案无论 coverage 多高都拿 0 分，避免模型通过写得更像证据报告来掩盖答案错误。取 (lambda_Q+lambda_L<1/2) 时，任意正确与错误之间的奖励差，大于两个正确答案之间的辅助分差，正确性仍是第一目标。

这是一个很值得迁移的 reward 设计：**先用 outcome gate 保证主目标，再用过程信号改善“怎样做对”**。

## 7. 异步 GRPO 处理长搜索

每道题采样 (K) 条轨迹，完成一整组后才能计算组内相对优势。不同题目的组彼此独立，因此不必等所有题目都完成。

### rollout buffer

- 生成器和训练器使用不同 GPU 池并行运行。
- 一道题的 (K) 条轨迹完成并打分后，只有 reward 有差异的组进入共享 buffer。
- 固定当前 policy 权重累积梯度，凑足训练 batch 后做一次 optimizer step。
- 未完成的长搜索继续运行，后续按新 policy 版本恢复。

### 控制 policy staleness

每个 token 记录生成它时的 policy version (v_b)，当前版本为 (v)，token age 是 (v-v_b)。超过年龄阈值的 token 留在历史里，但不进入 loss。

仅看 age 还不够。对剩余 token 计算：

$$
\rho_t=\frac{\pi_\theta(a_t\mid h_t)}{\pi_b(a_t\mid h_t)}
$$

IcePop 在预设区间内保留 (w_t=\rho_t)，超出区间则 (w_t=0)。组内优势采用不除标准差的 centered reward：

$$
A_i=R_i-\frac1K\sum_{j=1}^{K}R_j
$$

最终策略损失为：

$$
\mathcal L(\theta)=-\frac1{|\mathcal T|}\sum_{t\in\mathcal T}
\operatorname{sg}(w_t)A_t\log\pi_\theta(a_t\mid h_t)
$$

与普通二元 GRPO 不同，即使一组轨迹都答对，coverage 和 retention 的差异也能产生非零优势。

## 8. 结果与解读

内部评测集的准确率：

| 阶段 | 准确率 |
| --- | ---: |
| Qwen3.5-35B-A3B base | 17.5% |
| SFT | 46.8% |
| 第 1 轮 RL | 69.6% |
| 刷新题目后的第 2 轮 RL | 73.1% |

公开评测中，单 Agent Cirrus-Search-35B 达到 BrowseComp 85.6%、工具版 HLE 55.4%、DeepSearchQA 88.0%、WideSearch item F1 79.5%。固定语料 BrowseComp-Plus 为 95.54%。两名 searcher 加一名 verifier 的多 Agent 配置达到 BrowseComp 89.1%、HLE 59.4%、DeepSearchQA 90.9%。

这些数字应连同评测设置一起读：训练任务是 single-answer，WideSearch 包含大量中文和 multi-answer 任务，因此中文 item F1 比英文低约 9.97 个百分点。训练环境迁移到 live search 的结果不错，但不能据此证明本地 corpus 完全等价于 Web。

## 9. 可以迁移到其他 Agent 项目的设计原则

1. **题目难度由当前 policy 测出来**，不要只靠人工猜测。
2. **题目生成要有证据图**，使答案唯一性和 reward 可追溯。
3. **SFT 负责学会接口和基本恢复**，RL 负责逼近当前能力边界。
4. **长轨迹的压缩笔记是训练对象**，不是只为省 token 的工程补丁。
5. **过程奖励必须被 outcome gate**，否则模型可能优化“报告看起来完整”而不是任务正确。
6. **异步 RL 要把速度和偏差同时记录**，包括短轨迹偏置、token age、重要性比、丢弃比例。

## 10. 落地时的最小指标集

| 层级 | 指标 |
| --- | --- |
| 任务 | 最终正确率、候选唯一性、shortcut 命中率、题目难度分桶 |
| 证据 | claim coverage、错误引用率、未核对约束数 |
| 压缩 | 每轮 compaction 次数、claim retention、重复搜索率 |
| RL | mixed group 比例、reward 分布、token age、IcePop 保留率 |
| 系统 | search latency、rollout GPU 小时、训练吞吐、live/local 检索差异 |
| 泛化 | single/multi-answer、英文/中文、固定语料/live web 分层成绩 |

## 11. 进一步思考

- 若 verifier 也由模型生成，怎样防止 checklist 被同一个生成器和 judge 共同污染？
- 证据图覆盖越完整，是否会把 Agent 训练成过度引用、牺牲搜索成本？
- 异步 RL 中更快完成的短轨迹是否需要显式重加权，而不是只做 token age 过滤？
- 当任务从 single-answer 扩展到 multi-answer 时，claim checklist 和 outcome gate 怎样改写？
- 本地环境与 live search 的差异应在训练中作为 domain randomization，还是只在评测阶段修正？
