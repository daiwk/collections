# 深入讲义的维护

本次从 `llm-learning.zip` 归档了 21 篇讲义。每篇的 HTML、Markdown 与 SVG
保存在主要知识点所属章节的 `deep-dives/` 中；公共样式、交互脚本、KaTeX
及其许可证保存在 `../_assets/deep-dives/`。讲义保留原有完整推导、自测和实验。

`deep-dives.json` 维护讲义与已有知识点的对应关系：

- `id`：唯一英文标识。
- `title`、`summary`：讲义名称和简介。
- `path`、`markdown`：相对于 `learning/llm-interview/` 的文件路径。
- `lessons`：相关知识点 ID；第一项为主要知识点，决定讲义所在章节。

运行仓库根目录的 `python gen_learning.py`，会校验文件和对应关系，更新知识点
正文、总目录和 `posts/7.learning.md` 中的讲义入口。不要手动修改带生成标记的
知识点 HTML；重新生成会覆盖这些页面。导入的讲义 HTML 不带该标记，不会被覆盖。

`../deep-dives.html` 和 `../deep-dives.md` 保留整套讲义的原始阅读路线，链接已改为
归档后的相对路径。各章 HTML 和 Markdown 是独立快照，修改正文时应同时维护两份；
SVG 是 Markdown 的静态配图。修改位置时还须更新目录、跨章链接和元数据。

HTML 内的 `data-lab`、`data-figure` 以及脚本对象仍使用原编码（例如 `b1`、`p2`），
这些值与文件名无关，修改文件名时请保留它们。

“奖励建模与验证器”归入后训练；“搜索推荐与生成式推荐”作为检索应用的深入讲义，
与检索、解码、偏好训练等知识点关联；“资深岗位的判断与协作”归入系统设计与诊断。
