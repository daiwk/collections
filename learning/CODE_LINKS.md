# 对应代码导航：独立审阅补丁

本补丁以公开 master `b58da553d69289b293397d508300c2f636d96c68` 的干净稀疏副本为基线，只修改 `learning/`，没有推送、发布或修改仓库设置。

## 改动范围

- 保留原有目录、讲义正文、公式、实验和旧重定向。
- 常规文章沿用 `_assets/lesson.js`，深入讲义沿用 `_assets/deep-dives/study.js`；两者加载同一份本地 `code-links.js`。
- 快照 `_source/code-links.json` 只存审核过的文章路径与代码 ID，不复制题目或长文；173 篇可运行文章进入 `https://daiwk.github.io/coding-practice/topics/<id>/`，4 个旧重定向复用合篇的代码，不计新文章。
- 提示词与资深协作两篇纯阅读不挂运行链接；不是因为有 URL 就声称有实现。
- 社招页 25 个原锚点进入代码站的按命题说明，其中七道手写题有精确的标准库命令，十八题明确列出机制子集及未覆盖部分，不替主观题硬写脚本。

## 生成与校验

在已有原站生成流程之后运行：

```bash
python learning/link_code.py
python learning/link_code.py --check
PYTHONDONTWRITEBYTECODE=1 python learning/test_code_links.py
node --check learning/llm-interview/_assets/code-links.js
```

`link_code.py` 幂等恢复两个共享 loader 和唯一社招 HTML 的脚本标签，生成的 JS 用快照摘要作为缓存键。不要逐篇手改 173 个页面。`--check` 能发现脚本标签被原生成器重写丢失；四项标准库测试核对所有来源文件、共享加载器、两个阅读例外、25 个题目锚点与产物新鲜度。

更新对应代码快照必须由维护者主动审阅本地导出的 `topic-map.json` 并传 `--import-map` 与准确的 `--codebook-commit`。正常生成不读取其他检出、不运行其他仓库的脚本、不联网、不使用跨站 fetch；两个站互不构成构建依赖。这里没有运行或修改仓库根的外部生成器。

## 验收与边界

独立双站预览中，Chromium 桌面 1440×1000 和手机 390×844 完成 127 项断言：注意力、DPO、工具重试、分页 KV 和两篇深入讲义，从原文到精确代码入口、复制运行命令、函数行锚点、返回原文；两个阅读例外不出现假链接；七个手写命题锚点有效；预览不暴露 `.git` 或仓库根。检查阻止对公开新 Pages 路径的请求，没有误用尚未发布的新链接。手机检查是浏览器视口模拟，不是实体设备或 Safari。

新增导航依赖原站已有 JavaScript；无 JS 时原讲义不受影响，但新增入口不出现。若未来获准修改仓库根生成器，建议用同一份快照在构建期输出普通链接，补足无 JS 入口；本次不越过“只改 learning”的边界。改动仍需维护者独立审阅并接入自己的生成流程，绝不能把本地补丁当作已经上线。
