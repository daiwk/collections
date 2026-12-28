# 大模型学习与社招面试

本地阅读时，用浏览器打开 [交互目录](llm-interview/index.html)。保留整个 `learning` 目录即可离线运行实验和公式排版。

| 想做什么 | 从这里开始 |
| --- | --- |
| 按岗位查漏补缺 | [全部专题](llm-interview/index.html#catalog) 中选择「岗位重点」，再按优先级或阅读深度缩小范围 |
| 模拟一轮社招面试 | [实战题单](llm-interview/practice/interview.html) 中先讲一个项目，再选岗位题、技术追问和手写题。独立作答后展开参考解法 |
| 补公式推导和工程案例 | [深入讲义](llm-interview/deep-dives.html) 或 [Markdown 版目录](llm-interview/deep-dives.md)。每章按时间线、变种对照、图解、实验、推导和自测展开 |
| 跟进研究 | [最新选读](llm-interview/deep-dives.html#recent) 或[按论文跳到对应章节](llm-interview/deep-dives.html#papers)。每篇都附原文、固定版本的研读笔记和验证思路 |
| 练代码、系统设计和故障诊断 | [交互练习](llm-interview/index.html#practice) 中调参数，检查极端输入下的行为 |
| 复习线性注意力 | [成本与状态](Linear%20Attention交互讲解.html)、[商品历史](linear-attention-interactive.html)、[Gated DeltaNet 更新](Gated%20DeltaNet%20交互讲解.html) |

## 从反馈信号到搜索智能体

- [后训练与强化学习：从 next-token 到 RLVR](llm-interview/algorithm/04-posttraining/deep-dives/post-training-rl-from-ground-up.md)　覆盖 SFT、Reward Model、RLHF、RLVR、PPO、GRPO、二元奖励、token 级信用分配、长度偏差与 pass@k。
- [强化学习训练诊断：更新稀疏、遗忘与异步系统](llm-interview/training/training-systems/deep-dives/rl-systems-and-experiments.md)　覆盖 bf16 舍入、RL/SFT 更新抵消、AdamW/SGD/Muon、遗忘、异步 rollout、policy staleness、sampler/trainer 与 MoE 路由一致性。
- [自我提升搜索 Agent：Policy-Guided Task Synthesis](llm-interview/agents/agent-tools/deep-dives/self-improving-search-agents.md)　覆盖本地搜索环境、证据图、两种任务合成循环、SFT 冷启动、outcome-gated reward、compaction retention 与异步 GRPO。

## 更新讲义

- [实战题源文件](llm-interview/_source/interview.json) 同时生成网页和社招 PDF。每题的 `lessons` 关联专题，岗位题的 `lessons` 也是目录中对应岗位的重点清单。`next` 指向接下来可练的题。
- [专题源文件](llm-interview/_source/) 按方向维护。合并的上下篇仍各自保存原题、图和实验，由 [生成器](../gen_learning.py) 中的 `CHAPTERS` 组合，旧网址自动跳转到下篇。
- [深入讲义维护说明](llm-interview/_source/deep-dives-README.md) 介绍如何从章节 Markdown、图表配置与实验脚本生成网页，并核对 [auto-research](https://github.com/daiwk/auto-research) 的新增工作。

只检查上次研读以来的清单变化，可在仓库根目录执行 `python3 learning/check_research.py`。检查只读，推荐的章节需要结合论文内容确认。

只构建学习资料时，以下原命令会更新讲义网页并导出完整的 `deep-dives.pdf` 与社招题单 `learning.pdf`，自动保留“查看对应代码”和逐题关联，不需额外运行导航修复命令。需要原有 Node.js、Python Playwright、pypdf、本机 Chrome 或 Chromium，以及社招 PDF 使用的 Pandoc、XeLaTeX 和脚本所用字体。

```bash
source ~/envtest/bin/activate
LEARNING_ONLY=1 SKIP_GIT=1 bash gen_pdfs.sh
```

在仓库根目录执行 `python3 gen_learning.py` 可更新网页和 GitBook 目录，并自动接入对应代码导航；直接生成 `--interview-pdf-input` 时也会在每题保留代码与实现边界链接。生成全套 PDF 仍使用原入口，保留其他文章、Graphviz 与格式转换流程。在本机可运行以下命令。

```bash
source ~/envtest/bin/activate
SKIP_GIT=1 bash gen_pdfs.sh
```

社招题单输出为 `learning.pdf`，默认与其他 PDF 一起写入 `~/Downloads/同步空间/daiwk_llm_pdfs/`。可用 `PDF_OUTPUT_DIR` 更改目录。`SKIP_GIT=1` 会跳过脚本末尾的提交和推送。

不设置 `SKIP_GIT=1` 时，仍按原脚本的范围暂存、提交并推送当前分支；此行为未改变。导航在 Node 打印前准备共享资源，在网页重新生成后、社招 PDF 输入与 Git 暂存前自动恢复。两个纯阅读专题不挂运行链接，无 JS 时原讲义仍可阅读；PDF 内的代码链接是普通可点击链接。离线回归与完整边界见 [CODE_LINKS](CODE_LINKS.md)。
