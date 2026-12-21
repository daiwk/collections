# 深入讲义的维护

[网页目录](../deep-dives.html) 和 [Markdown 目录](../deep-dives.md) 共用一份章节清单。章节正文、发展脉络、四列对照表、算例、自测与论文解读写在各自的 `deep-dives/*.md`。保留最初导入的章节编号、路径和 `part0`、`try`、`q1` 等网页锚点，方便旧书签继续使用。

## 修改讲义

| 改动 | 维护位置 | 检查事项 |
| --- | --- | --- |
| 编号、排序、导读和对应知识点 | [deep-dives.json](deep-dives.json) | `lessons` 第一项决定章节目录，标题、摘要与 Markdown 开头一致 |
| 时间线、对照表与推导 | 各章 Markdown | 沿用二级标题顺序，时间和解读之间放一个全角空格。表格为四列，列名会在手机上逐项显示 |
| 对比图 | [comparisons.json](comparisons.json) | `bar` 从零起算，`grid` 的数值对应列标题，`flow` 每行三个环节，以星号标出重点。写清单位、前提和图注 |
| 分步流程图 | [figures.js](../_assets/deep-dives/figures.js) | 节点、连线、分步说明和 Markdown 文字保持一致 |
| 调参实验 | [labs.js](../_assets/deep-dives/labs.js) | 修改标题、简介、滑块或默认值时同步更新 Markdown。测试端点、零分母、初值和复位 |
| 研究快照 | [research.json](research.json) | 记录实际审读的提交与日期。本批选入的每个条目都须在正文中有对应的研读记录 |

生成器只解析讲义使用的 Markdown 子集。段落、标题、表格和公式块之间各空一行。行内数学使用 `$...$`，公式块的两行 `$$` 各自独占一行，代码用三条波浪线围住。正文的章节交叉链接写相对 `.md` 路径，网页构建会转成 `.html`。普通专题链接仍用 `.html`。请勿直接修改生成的 HTML、两份目录或 SVG。

在仓库根目录运行以下命令。网页构建使用 Node.js 18 或更新版本，KaTeX 已随仓库提供。`gen_learning.py` 负责验证讲义与主知识点的对应关系，并更新知识点正文、总目录和 `posts/7.learning.md`。

```bash
node learning/render_dives.js
python3 gen_learning.py
node learning/render_dives.js --check
```

## 核对新增研究

[一次性检查工具](../../check_research.py) 用上次审读的 Git 提交作基线，读取 [auto-research 主分支](https://github.com/daiwk/auto-research/tree/main) 对应的 `docs/research-manifest.json`。按领域和条目标识配对，列出新增、修改和移除。这样也能发现最近才入库的旧论文。只更新文档而清单字段和摘要哈希都未改变的改动，需要另查 Git 差异。

```bash
python3 learning/check_research.py
python3 learning/check_research.py --json
```

检查工具只读，不定时运行，不写入正文，不改变基线。建议每两天核对一次。离线时可以指定本地仓库，目标引用需包含已审读的版本。

```bash
python3 learning/check_research.py --repo ../auto-research --ref origin/main
```

1. 先看差异清单和对应提交。章节推荐只按关键词匹配，未匹配的记录也要读。对改版或移除的论文，先核对现有结论是否需要修订。
2. 读原文的算法、指标及限制，并核对上游研读记录。先回答“它改了旧方法的哪一步，旧方法在哪个条件下失败”。机制小实验与论文报告的完整训练、实机性能、线上收益分开写。
3. 把有教学价值的内容放回章节。按需修改历史、变种表与图，在“研究进展”下添加三级标题，格式为 `### [方法 · 问题](论文地址)`。下一段沿用 `首发日期 · [auto-research 研读记录](固定提交的 README 地址) · 证据范围`。再写机制说明与一个“如何检验”的对照。旧论文的研读链接保留当时的提交，方便追溯。
4. 审读完毕后才更新 `research.json`。`previous` 为上一次提交，`commit` 为审读到的完整 SHA，`reviewed` 为本次审读日期。`additions` 只列本批选入且已写进讲义的条目标识。生成器检查它们均可跳转。检查工具比较全部记录，目录只呈现选读内容。
5. 重新生成网页，对比目录、正文、纸面公式和手机布局。确认没有夹带无关修改再发布。

## 生成 PDF 和发布

原有 `learning.pdf` 保留社招实战题单。只构建学习资料时，脚本还会将全部讲义、初始实验状态和展开的自测答案排成 `deep-dives.pdf`。后者使用 Python 的 Playwright、pypdf 和本地 Chrome 或 Chromium。目录页码按实际排版填入并二次核验。外部论文链接仅写入 PDF，打印时不访问网络。

```bash
source ~/envtest/bin/activate
LEARNING_ONLY=1 SKIP_GIT=1 bash gen_pdfs.sh
```

默认输出目录为 `~/Downloads/同步空间/daiwk_llm_pdfs/`，可用 `PDF_OUTPUT_DIR` 改写。去掉 `SKIP_GIT=1` 会提交 `learning/`、`posts/7.learning.md` 和 `gen_pdfs.sh` 并推送当前分支。未指定 `LEARNING_ONLY` 时，脚本仍按全书流程处理其它文章。
