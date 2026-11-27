#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
from pathlib import Path
from urllib.parse import quote

# 你的 GitHub Pages 基础地址（开启 GitHub Pages 后生效）
PAGES_BASE = "https://daiwk.github.io/collections"
REPO_BLOB_BASE = "https://github.com/daiwk/collections/blob/master"

LEARNING_DIR = Path("learning")
OUT_MD = Path("posts/7.learning.md")
SUMMARY_MD = Path("posts/SUMMARY.md")


def generate_learning_md():
    if not LEARNING_DIR.exists():
        return

    # 递归收集所有 .html 文件
    html_files = sorted(LEARNING_DIR.rglob("*.html"))

    lines = [
        "# 7.learning (交互式图解与讲义)\n",
        "> 本章节汇总了 `learning/` 目录下的所有**交互式 HTML 算法讲义**。你可以直接在下方交互框内拖动滑块/点击按钮体验，也可以点击「↗ 全屏打开」获得最佳阅读视野。\n",
    ]

    # 按子目录分组
    groups = {}
    for file_path in html_files:
        rel_path = file_path.relative_to(LEARNING_DIR)
        parent = str(rel_path.parent) if str(rel_path.parent) != "." else "默认分类"
        groups.setdefault(parent, []).append(file_path)

    # 1. 先输出顶部总目录
    lines.append("## 目录索引\n")
    for group_name, files in groups.items():
        lines.append(f"### 📁 {group_name}\n")
        for f in files:
            title = f.stem
            rel_posix = f.as_posix()
            encoded_path = "/".join(quote(part) for part in f.parts)
            live_url = f"{PAGES_BASE}/{encoded_path}"
            source_url = f"{REPO_BLOB_BASE}/{encoded_path}"
            lines.append(
                f"* **{title}** — [↗ 全屏交互打开]({live_url}) ｜ [源码]({source_url})"
            )
        lines.append("")

    lines.append("---\n")

    # 2. 在 GitBook 页面内直接用 embed 内嵌展示每一个交互网页
    lines.append("## 在线交互预览\n")
    for group_name, files in groups.items():
        if group_name != "默认分类":
            lines.append(f"## 📁 {group_name}\n")
        for f in files:
            title = f.stem
            encoded_path = "/".join(quote(part) for part in f.parts)
            live_url = f"{PAGES_BASE}/{encoded_path}"
            lines.append(f"### {title}\n")
            lines.append(f"👉 **[点击此处在新标签页全屏打开 `{title}`]({live_url})**\n")
            # GitBook 原生交互内嵌语法
            lines.append(f'{{% embed url="{live_url}" %}}')
            lines.append(f"{title} 交互式讲义")
            lines.append("{% endembed %}\n")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated {OUT_MD} with {len(html_files)} HTML files.")

    # 3. 确保 posts/SUMMARY.md 中注册了 7.learning.md
    if SUMMARY_MD.exists():
        summary_text = SUMMARY_MD.read_text(encoding="utf-8")
        entry = "* [7.learning](7.learning.md)"
        if "7.learning.md" not in summary_text:
            target = "* [6.llm\\_math](6.llm_math.md)"
            if target in summary_text:
                summary_text = summary_text.replace(target, f"{target}\n{entry}")
            else:
                summary_text = summary_text.rstrip() + f"\n{entry}\n"
            SUMMARY_MD.write_text(summary_text, encoding="utf-8")
            print("Updated posts/SUMMARY.md with 7.learning.md")


if __name__ == "__main__":
    generate_learning_md()
