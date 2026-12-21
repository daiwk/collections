# 大模型交互讲义

24 章　/　128 节推导与案例　/　135 道自测题

[打开交互目录](deep-dives.html)

## 技术演进 · 从并行训练到可验证的多步任务

- **2017–20**　自注意力让整段训练并行化。数据与算力怎样分配，直接影响可训练的规模。 [B1　Transformer 与手写注意力](algorithm/01-transformer/deep-dives/transformer-attention.md)
- **2020–22**　RAG 引入外部证据，SFT 与偏好反馈调整回答。更长输入又带来位置和访存问题。 [B2　RoPE 与长上下文](algorithm/01-transformer/deep-dives/rope-long-context.md)
- **2023–24**　DPO 把偏好拟合改写成关于参考模型的分类问题。稀疏专家与分页缓存分别扩展模型容量和服务并发。 [P4　DPO 与离线偏好](algorithm/04-posttraining/deep-dives/dpo-offline-preference.md)
- **2025–26**　可验证反馈进入多步工具环境。自我改进需要同时度量题目质量、中途证据、最终结果和调用成本。 [A7　自我提升搜索 Agent：Policy-Guided Task Synthesis](agents/agent-tools/deep-dives/self-improving-search-agents.md)

## 按方向阅读

- **基模与训练系统**　[B1　Transformer 与手写注意力](algorithm/01-transformer/deep-dives/transformer-attention.md) → [B2　RoPE 与长上下文](algorithm/01-transformer/deep-dives/rope-long-context.md) → [B3　预训练数据与 Scaling Laws](algorithm/03-pretraining/deep-dives/pretraining-data-scaling.md) → [B4　训练优化与稳定性](algorithm/03-pretraining/deep-dives/optimization-stability.md) → [B5　分布式训练与显存预算](training/distributed-training/deep-dives/distributed-training-memory.md) → [B6　MoE 路由与专家并行](algorithm/02-architectures/deep-dives/moe-routing-expert-parallel.md) → [B7　推理、缓存与部署](serving/serving-execution/deep-dives/inference-cache-deployment.md)
- **领域后训练与评测**　[P7　后训练与强化学习：从 next-token 到 RLVR](algorithm/04-posttraining/deep-dives/post-training-rl-from-ground-up.md) → [P1　指令微调与 LoRA](algorithm/04-posttraining/deep-dives/sft-lora.md) → [P2　奖励建模与验证器](algorithm/04-posttraining/deep-dives/reward-modeling-verifiers.md) → [P4　DPO 与离线偏好](algorithm/04-posttraining/deep-dives/dpo-offline-preference.md) → [P3　策略梯度与 PPO](algorithm/04-posttraining/deep-dives/policy-gradient-ppo.md) → [P5　GRPO 与推理强化学习](algorithm/04-posttraining/deep-dives/grpo-reasoning-rl.md) → [P6　训练系统与评测诊断](training/training-systems/deep-dives/rl-training-evaluation.md) → [P8　强化学习训练诊断：更新稀疏、遗忘与异步系统](training/training-systems/deep-dives/rl-systems-and-experiments.md)
- **应用与在线推理**　[A1　向量检索与重排](algorithm/05-evaluation/deep-dives/vector-retrieval-reranking.md) → [A6　搜索推荐与生成式推荐](algorithm/05-evaluation/deep-dives/generative-recommendation.md) → [A2　RAG 与证据归因](algorithm/05-evaluation/deep-dives/rag-evidence-attribution.md) → [A3　Agent 工具与可靠性](agents/agent-tools/deep-dives/agent-tools-reliability.md) → [A4　评测与在线实验](algorithm/05-evaluation/deep-dives/evaluation-online-experiments.md) → [S1　在线推理与编译排障](serving/serving-operations/deep-dives/inference-compilation-debugging.md) → [A5　推理服务与成本](serving/serving-scheduler/deep-dives/serving-cost.md) → [S2　资深岗位的判断与协作](practice/design-debug/deep-dives/technical-decisions-collaboration.md)
- **从检索到搜索智能体**　[A1　向量检索与重排](algorithm/05-evaluation/deep-dives/vector-retrieval-reranking.md) → [A2　RAG 与证据归因](algorithm/05-evaluation/deep-dives/rag-evidence-attribution.md) → [A3　Agent 工具与可靠性](agents/agent-tools/deep-dives/agent-tools-reliability.md) → [P5　GRPO 与推理强化学习](algorithm/04-posttraining/deep-dives/grpo-reasoning-rl.md) → [A7　自我提升搜索 Agent：Policy-Guided Task Synthesis](agents/agent-tools/deep-dives/self-improving-search-agents.md) → [A4　评测与在线实验](algorithm/05-evaluation/deep-dives/evaluation-online-experiments.md)
- **长上下文与推理成本**　[B1　Transformer 与手写注意力](algorithm/01-transformer/deep-dives/transformer-attention.md) → [B2　RoPE 与长上下文](algorithm/01-transformer/deep-dives/rope-long-context.md) → [B7　推理、缓存与部署](serving/serving-execution/deep-dives/inference-cache-deployment.md) → [A5　推理服务与成本](serving/serving-scheduler/deep-dives/serving-cost.md) → [S1　在线推理与编译排障](serving/serving-operations/deep-dives/inference-compilation-debugging.md)

## 研究进展

截至 2026-12-21，选读 auto-research 收录的 54 篇工作。[本批新增 9 篇](https://github.com/daiwk/auto-research/compare/167d7f7dce53230b18f6d589c1ba21da8106ead3...fb77e0f2bfc71820ac46a3b007cdd7ad0f36cd4f)，下列链接直达分步算例、变种对照和论文中的实验结果。

**交互推演**　[DARS](algorithm/04-posttraining/deep-dives/grpo-reasoning-rl.html#lab-density) · [动态难度课程](algorithm/04-posttraining/deep-dives/grpo-reasoning-rl.html#lab-curriculum) · [ArtRL](algorithm/04-posttraining/deep-dives/grpo-reasoning-rl.html#lab-rewrite)

- [A3　独立前向验证 · 能重现观测的候选，为什么还不一定是真解？](agents/agent-tools/deep-dives/agent-tools-reliability.html#work-2612-28288-google-nmr) · [论文](https://arxiv.org/abs/2612.28288v1) · [研读记录](https://github.com/daiwk/auto-research/blob/fb77e0f2bfc71820ac46a3b007cdd7ad0f36cd4f/docs/agent-research/2612.28288-google-nmr/README.md)
- [A3　上下文活锁 · 两份文件明明都放得下，为什么读了上千遍还不能写？](agents/agent-tools/deep-dives/agent-tools-reliability.html#work-2612-29384-livelock-governor) · [论文](https://arxiv.org/abs/2612.29384v1) · [研读记录](https://github.com/daiwk/auto-research/blob/fb77e0f2bfc71820ac46a3b007cdd7ad0f36cd4f/docs/agent-research/2612.29384-livelock-governor/README.md)
- [A3　VAM · 使用记忆的订单成功率高 36 个百分点，这条记忆有用吗？](agents/agent-tools/deep-dives/agent-tools-reliability.html#work-2612-29081-vam-memory-selection) · [论文](https://arxiv.org/abs/2612.29081v1) · [研读记录](https://github.com/daiwk/auto-research/blob/fb77e0f2bfc71820ac46a3b007cdd7ad0f36cd4f/docs/agent-research/2612.29081-vam-memory-selection/README.md)
- [B2　Closed-Book Thinking · 证据抄下来以后，还要反复读原文吗？](algorithm/01-transformer/deep-dives/rope-long-context.html#work-2612-28085-closed-book-thinking) · [论文](https://arxiv.org/abs/2612.28085v1) · [研读记录](https://github.com/daiwk/auto-research/blob/fb77e0f2bfc71820ac46a3b007cdd7ad0f36cd4f/docs/foundation-models/2612.28085-closed-book-thinking/README.md)
- [B7　ARGUS · 同样只能留四分之一 KV，为什么还要现场挑策略？](serving/serving-execution/deep-dives/inference-cache-deployment.html#work-2612-27983-contention-aware-kv) · [论文](https://arxiv.org/abs/2612.27983v1) · [研读记录](https://github.com/daiwk/auto-research/blob/fb77e0f2bfc71820ac46a3b007cdd7ad0f36cd4f/docs/foundation-models/2612.27983-contention-aware-kv/README.md)
- [B1　ReBasis · 为什么新方向只活一个词元也有价值？](algorithm/01-transformer/deep-dives/transformer-attention.html#work-2612-27979-rebasis-compression) · [论文](https://arxiv.org/abs/2612.27979v1) · [研读记录](https://github.com/daiwk/auto-research/blob/fb77e0f2bfc71820ac46a3b007cdd7ad0f36cd4f/docs/foundation-models/2612.27979-rebasis-compression/README.md)
- [P4　APEX · 一题有两种正确解，离线训练应该把概率怎样分给它们？](algorithm/04-posttraining/deep-dives/dpo-offline-preference.html#work-2612-28864-apex-projection) · [论文](https://arxiv.org/abs/2612.28864v1) · [研读记录](https://github.com/daiwk/auto-research/blob/fb77e0f2bfc71820ac46a3b007cdd7ad0f36cd4f/docs/post-training/2612.28864-apex-projection/README.md)
- [P2　Curse of Corpus · 一个完全不读文字的评分器怎样拿到 0.90 的 AUROC？](algorithm/04-posttraining/deep-dives/reward-modeling-verifiers.html#work-2612-29403-curse-corpus) · [论文](https://arxiv.org/abs/2612.29403v1) · [研读记录](https://github.com/daiwk/auto-research/blob/fb77e0f2bfc71820ac46a3b007cdd7ad0f36cd4f/docs/post-training/2612.29403-curse-corpus/README.md)
- [A1　AgreRank · 扩展查询找到了同义词，也带偏了方向，怎样拉回来？](algorithm/05-evaluation/deep-dives/vector-retrieval-reranking.html#work-2612-27849-agre-rank) · [论文](https://arxiv.org/abs/2612.27849v1) · [研读记录](https://github.com/daiwk/auto-research/blob/fb77e0f2bfc71820ac46a3b007cdd7ad0f36cd4f/docs/recommendation-components/2612.27849-agre-rank/README.md)

## 章节目录

### 基模训练

- [B1　Transformer 与手写注意力](algorithm/01-transformer/deep-dives/transformer-attention.md) · [7 种方法对照](algorithm/01-transformer/deep-dives/transformer-attention.md#变种对照) · [研究进展](algorithm/01-transformer/deep-dives/transformer-attention.md#研究进展)
- [B2　RoPE 与长上下文](algorithm/01-transformer/deep-dives/rope-long-context.md) · [7 种方法对照](algorithm/01-transformer/deep-dives/rope-long-context.md#变种对照) · [研究进展](algorithm/01-transformer/deep-dives/rope-long-context.md#研究进展)
- [B3　预训练数据与 Scaling Laws](algorithm/03-pretraining/deep-dives/pretraining-data-scaling.md) · [6 种方法对照](algorithm/03-pretraining/deep-dives/pretraining-data-scaling.md#变种对照) · [研究进展](algorithm/03-pretraining/deep-dives/pretraining-data-scaling.md#研究进展)
- [B4　训练优化与稳定性](algorithm/03-pretraining/deep-dives/optimization-stability.md) · [7 种方法对照](algorithm/03-pretraining/deep-dives/optimization-stability.md#变种对照) · [研究进展](algorithm/03-pretraining/deep-dives/optimization-stability.md#研究进展)
- [B5　分布式训练与显存预算](training/distributed-training/deep-dives/distributed-training-memory.md) · [8 种方法对照](training/distributed-training/deep-dives/distributed-training-memory.md#变种对照) · [研究进展](training/distributed-training/deep-dives/distributed-training-memory.md#研究进展)
- [B6　MoE 路由与专家并行](algorithm/02-architectures/deep-dives/moe-routing-expert-parallel.md) · [7 种方法对照](algorithm/02-architectures/deep-dives/moe-routing-expert-parallel.md#变种对照) · [研究进展](algorithm/02-architectures/deep-dives/moe-routing-expert-parallel.md#研究进展)
- [B7　推理、缓存与部署](serving/serving-execution/deep-dives/inference-cache-deployment.md) · [7 种方法对照](serving/serving-execution/deep-dives/inference-cache-deployment.md#变种对照) · [研究进展](serving/serving-execution/deep-dives/inference-cache-deployment.md#研究进展)

### 后训练

- [P1　指令微调与 LoRA](algorithm/04-posttraining/deep-dives/sft-lora.md) · [7 种方法对照](algorithm/04-posttraining/deep-dives/sft-lora.md#变种对照) · [研究进展](algorithm/04-posttraining/deep-dives/sft-lora.md#研究进展)
- [P2　奖励建模与验证器](algorithm/04-posttraining/deep-dives/reward-modeling-verifiers.md) · [6 种方法对照](algorithm/04-posttraining/deep-dives/reward-modeling-verifiers.md#变种对照) · [研究进展](algorithm/04-posttraining/deep-dives/reward-modeling-verifiers.md#研究进展)
- [P3　策略梯度与 PPO](algorithm/04-posttraining/deep-dives/policy-gradient-ppo.md) · [7 种方法对照](algorithm/04-posttraining/deep-dives/policy-gradient-ppo.md#变种对照) · [研究进展](algorithm/04-posttraining/deep-dives/policy-gradient-ppo.md#研究进展)
- [P4　DPO 与离线偏好](algorithm/04-posttraining/deep-dives/dpo-offline-preference.md) · [7 种方法对照](algorithm/04-posttraining/deep-dives/dpo-offline-preference.md#变种对照) · [研究进展](algorithm/04-posttraining/deep-dives/dpo-offline-preference.md#研究进展)
- [P5　GRPO 与推理强化学习](algorithm/04-posttraining/deep-dives/grpo-reasoning-rl.md) · [7 种方法对照](algorithm/04-posttraining/deep-dives/grpo-reasoning-rl.md#变种对照) · [研究进展](algorithm/04-posttraining/deep-dives/grpo-reasoning-rl.md#研究进展)
- [P6　训练系统与评测诊断](training/training-systems/deep-dives/rl-training-evaluation.md) · [7 种方法对照](training/training-systems/deep-dives/rl-training-evaluation.md#变种对照) · [研究进展](training/training-systems/deep-dives/rl-training-evaluation.md#研究进展)
- [P7　后训练与强化学习：从 next-token 到 RLVR](algorithm/04-posttraining/deep-dives/post-training-rl-from-ground-up.md) · [7 种方法对照](algorithm/04-posttraining/deep-dives/post-training-rl-from-ground-up.md#变种对照) · [研究进展](algorithm/04-posttraining/deep-dives/post-training-rl-from-ground-up.md#研究进展)
- [P8　强化学习训练诊断：更新稀疏、遗忘与异步系统](training/training-systems/deep-dives/rl-systems-and-experiments.md) · [7 种方法对照](training/training-systems/deep-dives/rl-systems-and-experiments.md#变种对照) · [研究进展](training/training-systems/deep-dives/rl-systems-and-experiments.md#研究进展)

### 应用算法

- [A1　向量检索与重排](algorithm/05-evaluation/deep-dives/vector-retrieval-reranking.md) · [7 种方法对照](algorithm/05-evaluation/deep-dives/vector-retrieval-reranking.md#变种对照) · [研究进展](algorithm/05-evaluation/deep-dives/vector-retrieval-reranking.md#研究进展)
- [A2　RAG 与证据归因](algorithm/05-evaluation/deep-dives/rag-evidence-attribution.md) · [7 种方法对照](algorithm/05-evaluation/deep-dives/rag-evidence-attribution.md#变种对照) · [研究进展](algorithm/05-evaluation/deep-dives/rag-evidence-attribution.md#研究进展)
- [A3　Agent 工具与可靠性](agents/agent-tools/deep-dives/agent-tools-reliability.md) · [7 种方法对照](agents/agent-tools/deep-dives/agent-tools-reliability.md#变种对照) · [研究进展](agents/agent-tools/deep-dives/agent-tools-reliability.md#研究进展)
- [A4　评测与在线实验](algorithm/05-evaluation/deep-dives/evaluation-online-experiments.md) · [7 种方法对照](algorithm/05-evaluation/deep-dives/evaluation-online-experiments.md#变种对照) · [研究进展](algorithm/05-evaluation/deep-dives/evaluation-online-experiments.md#研究进展)
- [A5　推理服务与成本](serving/serving-scheduler/deep-dives/serving-cost.md) · [7 种方法对照](serving/serving-scheduler/deep-dives/serving-cost.md#变种对照) · [研究进展](serving/serving-scheduler/deep-dives/serving-cost.md#研究进展)
- [A6　搜索推荐与生成式推荐](algorithm/05-evaluation/deep-dives/generative-recommendation.md) · [7 种方法对照](algorithm/05-evaluation/deep-dives/generative-recommendation.md#变种对照) · [研究进展](algorithm/05-evaluation/deep-dives/generative-recommendation.md#研究进展)
- [A7　自我提升搜索 Agent：Policy-Guided Task Synthesis](agents/agent-tools/deep-dives/self-improving-search-agents.md) · [7 种方法对照](agents/agent-tools/deep-dives/self-improving-search-agents.md#变种对照) · [研究进展](agents/agent-tools/deep-dives/self-improving-search-agents.md#研究进展)

### 系统与综合面

- [S1　在线推理与编译排障](serving/serving-operations/deep-dives/inference-compilation-debugging.md) · [7 种方法对照](serving/serving-operations/deep-dives/inference-compilation-debugging.md#变种对照) · [研究进展](serving/serving-operations/deep-dives/inference-compilation-debugging.md#研究进展)
- [S2　资深岗位的判断与协作](practice/design-debug/deep-dives/technical-decisions-collaboration.md) · [6 种方法对照](practice/design-debug/deep-dives/technical-decisions-collaboration.md#变种对照) · [研究进展](practice/design-debug/deep-dives/technical-decisions-collaboration.md#研究进展)
