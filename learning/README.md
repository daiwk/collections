# 大模型学习与社招面试

本地阅读时，用浏览器打开 [交互目录](llm-interview/index.html)。保留整个 `learning` 目录即可离线运行实验和公式排版。

| 想做什么 | 从这里开始 |
| --- | --- |
| 按岗位查漏补缺 | [全部专题](llm-interview/index.html#catalog) 中选择「岗位重点」，再按优先级或阅读深度缩小范围 |
| 模拟一轮社招面试 | [实战题单](llm-interview/practice/interview.html) 中先讲一个项目，再选岗位题、技术追问和手写题。独立作答后展开参考解法 |
| 补公式推导和工程案例 | [深入讲义](llm-interview/deep-dives.html) 或 [Markdown 版目录](llm-interview/deep-dives.md) |
| 练代码、系统设计和故障诊断 | [交互练习](llm-interview/index.html#practice) 中调参数，检查极端输入下的行为 |
| 复习线性注意力 | [成本与状态](Linear%20Attention交互讲解.html)、[商品历史](linear-attention-interactive.html)、[Gated DeltaNet 更新](Gated%20DeltaNet%20交互讲解.html) |

## 本次整理

- [后训练与强化学习：从 next-token 到 RLVR](llm-interview/algorithm/04-posttraining/deep-dives/post-training-rl-from-ground-up.md)　覆盖 SFT、Reward Model、RLHF、RLVR、PPO、GRPO、二元奖励、token 级信用分配、长度偏差与 pass@k。
- [强化学习训练诊断：更新稀疏、遗忘与异步系统](llm-interview/training/training-systems/deep-dives/rl-systems-and-experiments.md)　覆盖 bf16 舍入、RL/SFT 更新抵消、AdamW/SGD/Muon、遗忘、异步 rollout、policy staleness、sampler/trainer 与 MoE 路由一致性。
- [自我提升搜索 Agent：Policy-Guided Task Synthesis](llm-interview/agents/agent-tools/deep-dives/self-improving-search-agents.md)　覆盖本地搜索环境、证据图、两种任务合成循环、SFT 冷启动、outcome-gated reward、compaction retention 与异步 GRPO。

## 更新讲义

- [实战题源文件](llm-interview/_source/interview.json) 同时生成网页和社招 PDF。每题的 `lessons` 关联专题，岗位题的 `lessons` 也是目录中对应岗位的重点清单。`next` 指向接下来可练的题。
- [专题源文件](llm-interview/_source/) 按方向维护。合并的上下篇仍各自保存原题、图和实验，由 [生成器](../gen_learning.py) 中的 `CHAPTERS` 组合，旧网址自动跳转到下篇。
- [深入讲义](llm-interview/_source/deep-dives-README.md) 另有独立的 HTML、Markdown 和配图。修改这部分时同步更新各版本。

在仓库根目录执行 `python3 gen_learning.py` 可更新网页和 GitBook 目录。生成全套 PDF 还需安装 Pandoc、XeLaTeX 和脚本所用字体。在本机可运行以下命令。

```bash
source ~/envtest/bin/activate
SKIP_GIT=1 bash gen_pdfs.sh
```

社招题单输出为 `learning.pdf`，默认与其他 PDF 一起写入 `~/Downloads/同步空间/daiwk_llm_pdfs/`。可用 `PDF_OUTPUT_DIR` 更改目录。`SKIP_GIT=1` 会跳过脚本末尾的提交和推送。
