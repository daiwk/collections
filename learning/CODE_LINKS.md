# 对应代码导航与原 PDF 生成入口

以公开 master `b58da553d69289b293397d508300c2f636d96c68` 为基线，保留原目录、正文、公式、交互实验、课件、别名和锚点。不改 Pages、安全设置或原流程的自动提交/推送选择。

## 日常用法不变

仓库实际入口为 **`gen_pdfs.sh`**（复数）。激活原来的构建环境后，仍只执行原命令：

```bash
# 只生成学习资料，不提交/推送
LEARNING_ONLY=1 SKIP_GIT=1 bash gen_pdfs.sh

# 原全书流程，不提交/推送
SKIP_GIT=1 bash gen_pdfs.sh

# 只更新网页和 GitBook 目录
python3 gen_learning.py
```

无需另跑 `learning/link_code.py` 或手补生成结果。`PYTHON`、`PDF_OUTPUT_DIR`、`LEARNING_ONLY`、`SKIP_GIT`、`COMMIT_MESSAGE` 与原工作目录语义保持不变：脚本先切到自身所在仓库。去掉 `SKIP_GIT=1` **仍会按原范围暂存、提交并推送当前分支**；本次没有悄悄打开或关闭发布。输出仍为原目录的 `learning.pdf`、学习模式的 `deep-dives.pdf` 及原有其他 PDF；手改笔记的额外构建和 scoped commit 不变。

PDF 使用原有 Pandoc、XeLaTeX、字体、Playwright、pypdf 和 Chrome/Chromium；全书还使用原 Graphviz/文章转换流程。本次没有增加依赖。

## 自动接入位置

- `gen_pdfs.sh` 在 Node 深读渲染/打印前准备共享资源，避免 `study.js` 的浏览器导航 loader 破坏 Node 的 `require`。
- `gen_learning.py` 独立运行也会在 HTML 的资产摘要生成前准备资源；重写社招页后自动恢复脚本标签，然后才输出社招 PDF Markdown。这样第一次与第二次构建的资源摘要一致，链接不会被再生成覆盖。
- 社招 PDF 输入中25题各带一条普通的“查看本题代码与实现边界”链接；深读打印稿中23个可运行章节各有一条普通代码链接，纯阅读章不挂假入口。PDF 链接不依赖 JavaScript，也不在打印时访问网络。
- 两个既有共享 loader 加载同一份本地 `code-links.js`，为173篇可运行文章及4个历史别名提供稳定专题入口。两个纯阅读页面不挂运行链接；25个社招原锚点关联同一份按命题说明。7道手写有精确命令，其余18题明确列出机制子集与缺口。
- 浏览器导航使用安全 DOM `textContent`，重复加载不重复插入。无 JS 时原讲义阅读不变，但网页不会额外显示动态入口。根生成器现在已自动接入；不再要求用户另跑收尾命令。

## 检查与回归

下面是维护者检查命令，不是日常生成必需的附加步骤：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 learning/link_code.py --check
PYTHONDONTWRITEBYTECODE=1 python3 learning/test_code_links.py
PYTHONDONTWRITEBYTECODE=1 python3 learning/test_code_generation.py
node learning/test_code_links.cjs
node learning/render_dives.js --check
node --test learning/test_research_labs.js
bash -n gen_pdfs.sh
```

- 4项 Python 静态检查：真实文章脚本路径、阅读例外、社招实际HTML锚点、快照与资源新鲜度。
- 208个 Node DOM/loader 场景：177条文章/别名映射、阅读/非文章例外、25题、两个共享loader；还检查无 `document` 的 Node 环境与重复装载。
- 8项原生成链集成回归：在一次性副本执行真实 `gen_pdfs.sh` 和生成器，覆盖外部工作目录、学习/全书分支、被覆盖/被删除的生成页与loader、重复运行零内容差异、PDF输入25条关联、原Git调用范围、手改笔记、无关暂存保护、错误退出与临时构建目录清理。
- 集成回归只对 Pandoc/XeLaTeX、可选深读PDF运行时、Graphviz/其他文章转换和Git写操作使用显式边界替身；真实执行HTML/Node生成和PDF Markdown生成。替身产生的文件**不是真正渲染的PDF**，不能拿来声称字体、版式、页码或全书PDF已经复验。

PR 的 `Learning code links` 只读 CI 同时运行以上检查与原研究练习测试，在临时副本中生成，不写源工作区、不使用密钥或 `pull_request_target`、不依赖另一仓库或尚未部署的网址，末尾验证 Git 工作区未变化。路径过滤覆盖实际入口、生成器和相关学习站文件；原合入 master 后的传统 Pages 流程不变。

更新对应快照仍必须由维护者主动审阅本地 `topic-map.json` 并给出准确 `--codebook-commit`；正常生成只读本地快照，不拉取另一仓库，不构成跨站构建依赖。先发布 coding-practice 对应 PR、核实稳定地址，再合入讲义导航 PR，避免公开链接提前指向尚不存在的页面。
