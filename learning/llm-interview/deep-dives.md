# 大模型交互讲义

21 章　/　108 节推导与案例　/　117 道自测题

[打开交互目录](deep-dives.html)

## 新增专题 · 后训练与自我提升搜索

这组讲义整理了一篇从零讲解后训练与 RL 的长文，以及一篇关于搜索 Agent 自我提升的论文。建议先读 RL 主线，再读训练诊断，最后看搜索 Agent 如何把任务合成、证据和异步 GRPO 串起来。

- [后训练与强化学习：从 next-token 到 RLVR](algorithm/04-posttraining/deep-dives/post-training-rl-from-ground-up.md)
- [强化学习训练诊断：更新稀疏、遗忘与异步系统](training/training-systems/deep-dives/rl-systems-and-experiments.md)
- [自我提升搜索 Agent：Policy-Guided Task Synthesis](agents/agent-tools/deep-dives/self-improving-search-agents.md)

## 技术演进 · 从并行训练到可验证的多步任务

- **2017–20**　注意力缩短了远距离信息的传递路径，大规模自回归预训练可以复用同一种预测目标。数据与算力的分配随之成为主要问题。 [Transformer 与手写注意力](algorithm/01-transformer/deep-dives/transformer-attention.md)
- **2020–22**　增加参数并不能直接解决新知识、指令偏差和上下文开销。RAG 外接证据，SFT 与偏好反馈改变行为，FlashAttention 降低显存读写。 [RoPE 与长上下文](algorithm/01-transformer/deep-dives/rope-long-context.md)
- **2023–24**　DPO 将成对偏好转成相对参考模型的分类目标。长上下文、稀疏专家和分页 KV 分别处理可见信息、激活计算和并发内存。 [DPO 与离线偏好](algorithm/04-posttraining/deep-dives/dpo-offline-preference.md)
- **2025–26**　可验证奖励与组采样推动推理强化学习。工具环境把单次回答变成多步决策，评测要覆盖轨迹、终态与调用成本。 [GRPO 与推理强化学习](algorithm/04-posttraining/deep-dives/grpo-reasoning-rl.md)

## 按方向阅读

- **应用与在线推理**　[向量检索与重排](algorithm/05-evaluation/deep-dives/vector-retrieval-reranking.md) → [搜索推荐与生成式推荐](algorithm/05-evaluation/deep-dives/generative-recommendation.md) → [RAG 与证据归因](algorithm/05-evaluation/deep-dives/rag-evidence-attribution.md) → [Agent 工具与可靠性](agents/agent-tools/deep-dives/agent-tools-reliability.md) → [评测与在线实验](algorithm/05-evaluation/deep-dives/evaluation-online-experiments.md) → [在线推理与编译排障](serving/serving-operations/deep-dives/inference-compilation-debugging.md) → [推理服务与成本](serving/serving-scheduler/deep-dives/serving-cost.md)
- **领域后训练与评测**　[指令微调与 LoRA](algorithm/04-posttraining/deep-dives/sft-lora.md) → [奖励建模与验证器](algorithm/04-posttraining/deep-dives/reward-modeling-verifiers.md) → [DPO 与离线偏好](algorithm/04-posttraining/deep-dives/dpo-offline-preference.md) → [策略梯度与 PPO](algorithm/04-posttraining/deep-dives/policy-gradient-ppo.md) → [GRPO 与推理强化学习](algorithm/04-posttraining/deep-dives/grpo-reasoning-rl.md) → [训练系统与评测诊断](training/training-systems/deep-dives/rl-training-evaluation.md)
- **基模与训练系统**　[Transformer 与手写注意力](algorithm/01-transformer/deep-dives/transformer-attention.md) → [RoPE 与长上下文](algorithm/01-transformer/deep-dives/rope-long-context.md) → [预训练数据与 Scaling Laws](algorithm/03-pretraining/deep-dives/pretraining-data-scaling.md) → [训练优化与稳定性](algorithm/03-pretraining/deep-dives/optimization-stability.md) → [分布式训练与显存预算](training/distributed-training/deep-dives/distributed-training-memory.md) → [MoE 路由与专家并行](algorithm/02-architectures/deep-dives/moe-routing-expert-parallel.md) → [推理、缓存与部署](serving/serving-execution/deep-dives/inference-cache-deployment.md)

## 章节目录

### 基模训练

- [B1　Transformer 与手写注意力](algorithm/01-transformer/deep-dives/transformer-attention.md)
- [B2　RoPE 与长上下文](algorithm/01-transformer/deep-dives/rope-long-context.md)
- [B3　预训练数据与 Scaling Laws](algorithm/03-pretraining/deep-dives/pretraining-data-scaling.md)
- [B4　训练优化与稳定性](algorithm/03-pretraining/deep-dives/optimization-stability.md)
- [B5　分布式训练与显存预算](training/distributed-training/deep-dives/distributed-training-memory.md)
- [B6　MoE 路由与专家并行](algorithm/02-architectures/deep-dives/moe-routing-expert-parallel.md)
- [B7　推理、缓存与部署](serving/serving-execution/deep-dives/inference-cache-deployment.md)

### 后训练

- [P1　指令微调与 LoRA](algorithm/04-posttraining/deep-dives/sft-lora.md)
- [P2　奖励建模与验证器](algorithm/04-posttraining/deep-dives/reward-modeling-verifiers.md)
- [P3　策略梯度与 PPO](algorithm/04-posttraining/deep-dives/policy-gradient-ppo.md)
- [P4　DPO 与离线偏好](algorithm/04-posttraining/deep-dives/dpo-offline-preference.md)
- [P5　GRPO 与推理强化学习](algorithm/04-posttraining/deep-dives/grpo-reasoning-rl.md)
- [P6　训练系统与评测诊断](training/training-systems/deep-dives/rl-training-evaluation.md)

### 应用算法

- [A1　向量检索与重排](algorithm/05-evaluation/deep-dives/vector-retrieval-reranking.md)
- [A2　RAG 与证据归因](algorithm/05-evaluation/deep-dives/rag-evidence-attribution.md)
- [A3　Agent 工具与可靠性](agents/agent-tools/deep-dives/agent-tools-reliability.md)
- [A4　评测与在线实验](algorithm/05-evaluation/deep-dives/evaluation-online-experiments.md)
- [A5　推理服务与成本](serving/serving-scheduler/deep-dives/serving-cost.md)
- [A6　搜索推荐与生成式推荐](algorithm/05-evaluation/deep-dives/generative-recommendation.md)

### 系统与综合面

- [S1　在线推理与编译排障](serving/serving-operations/deep-dives/inference-compilation-debugging.md)
- [S2　资深岗位的判断与协作](practice/design-debug/deep-dives/technical-decisions-collaboration.md)
