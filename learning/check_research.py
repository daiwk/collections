#!/usr/bin/env python3
"""Compare the last manually reviewed lecture snapshot with auto-research.

Read-only. Standard library only. Do not use a date filter: old papers can
enter the catalog later and a revised paper can keep the same publication date.
"""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from urllib.request import Request, urlopen

SOURCE = Path(__file__).resolve().parent / "llm-interview" / "_source"
REPO = "daiwk/auto-research"
MANIFEST = "docs/research-manifest.json"
GITHUB = "https://github.com/" + REPO
HEX = re.compile("[0-9a-f]{40}")

# Suggestions only. Keep unmatched work in the report for human review.
RULES = [
    ("B1", r"linear attention|delta.?net|recurrent state|hybrid llm|state compression|核化"),
    ("B2", r"rope|long.context|longce|context extension|closed.book|长上下文"),
    ("B3", r"scaling|pretrain|predicting final model|预训练"),
    ("B4", r"optimizer|muon|rounding|precision|优化器|舍入"),
    ("B5", r"sharding|parallelism|distributed training|tensor compression|并行训练"),
    ("B6", r"\bmoe\b|expert (parallel|routing|reuse)|专家路由"),
    ("B7", r"kv.?cache|kv compression|contention-aware|speculative|decode|推测解码"),
    ("P1", r"fine.tun|lora|distill|蒸馏|微调"),
    ("P2", r"reward model|\bprm\b|verifier|curse.corpus|过程奖励|验证器"),
    ("P3", r"ppo\b|policy optimization|policy gradient|策略梯度"),
    ("P4", r"dpo\b|preference|offline rl|apex|偏好"),
    ("P5", r"grpo|group.relative|reward scaling|curriculum|组相对"),
    ("P6", r"rollout|sampler|self.training|entropy|采样效率"),
    ("P7", r"rlvr|verifiable reward|trait selection|可验证奖励"),
    ("P8", r"bf16|staleness|forgetting|rounding|sampler.replay|遗忘"),
    ("A1", r"retriev|ranking|rerank|agre.rank|检索|重排"),
    ("A2", r"\brag\b|evidence|rubric|grounding|证据"),
    ("A3", r"memory.selection|memory valuation|livelock|google.nmr|agentic|tool.use|tool.call|智能体|记忆"),
    ("A4", r"evalua|benchmark|leaderboard|judg(e|ing)|评测|评估"),
    ("A5", r"routing|serving|cache tier|latency|成本|调度"),
    ("A6", r"recommend|semantic id|rationale alignment|推荐|广告"),
    ("A7", r"compaction|search agents?|search.augmented|task synthesis|压缩笔记"),
    ("S1", r"xla|compil|fusion|kernel|编译|算子"),
    ("S2", r"acceptance|governance|deployment|service level|sla\b|上线"),
]


def suggest(paper):
    fields = [paper["key"], paper["title"], *paper.get("topic", [])]
    words = " ".join(fields)
    return [code for code, pattern in RULES if re.search(pattern, words, re.I)]


def fetch(url):
    request = Request(url, headers={"User-Agent": "collections-lecture-check", "Accept": "application/json"})
    with urlopen(request, timeout=45) as stream:
        return json.load(stream)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True)


def resolve(ref, repo):
    if not re.fullmatch(r"[A-Za-z0-9][\w./-]*", ref) or ".." in ref:
        raise ValueError("无效的 Git 引用")
    if repo:
        sha = git(repo, "rev-parse", "--verify", ref + "^{commit}").strip()
    elif HEX.fullmatch(ref):
        return ref
    else:
        output = subprocess.check_output(["git", "ls-remote", "--exit-code", "--heads",
                                          GITHUB + ".git", ref], text=True)
        sha = output.split("\t", 1)[0]
    if not HEX.fullmatch(sha):
        raise ValueError("无法解析上游版本")
    return sha


def index(manifest):
    if manifest.get("schema_version") != 1 or not manifest.get("papers"):
        raise ValueError("上游清单为空或格式已改变，停止比较")
    entries = {}
    for row in manifest["papers"]:
        identity = (row["domain"], row["key"])
        detail = PurePosixPath(row["detail_path"])
        if identity in entries or detail.is_absolute() or ".." in detail.parts:
            raise ValueError(f"重复记录或非法路径 {identity}")
        entries[identity] = row
    return entries


def load(sha, repo):
    if repo:
        return index(json.loads(git(repo, "show", f"{sha}:{MANIFEST}")))
    return index(fetch(f"https://raw.githubusercontent.com/{REPO}/{sha}/{MANIFEST}"))


def compare(before, after, base, head):
    report = {"base": base, "head": head, "total": len(after),
              "added": [], "changed": [], "removed": []}
    for key in sorted(set(before) | set(after)):
        old, new = before.get(key), after.get(key)
        if old == new:
            continue
        field = "added" if old is None else "removed" if new is None else "changed"
        doc, rev = (new, head) if new else (old, base)
        result = {k: doc.get(k) for k in ("domain", "key", "title", "published", "paper_url",
                                           "implementation_status", "evaluation_tier")}
        result["note"] = f"{GITHUB}/blob/{rev}/docs/{doc['detail_path']}"
        result["chapters"] = suggest(doc)
        if old and new:
            result["changed_fields"] = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
        report[field].append(result)
    return report


def display(report):
    print(f"{GITHUB}/compare/{report['base']}...{report['head']}")
    print(f"当前清单共 {report['total']} 项。候选章节按关键词推荐，未匹配的记录仍保留。")
    for key, name in (("added", "新增"), ("changed", "修改"), ("removed", "移除")):
        print(f"\n{name} {len(report[key])} 项")
        for item in report[key]:
            targets = "、".join(item["chapters"]) or "待判断"
            print(f"- [{targets}] {item['title']} ({item['domain']}/{item['key']})")
            print(f"  {item['paper_url']}\n  {item['note']}")
            if item.get("changed_fields"):
                print("  变化字段 " + ", ".join(item["changed_fields"]))
    print("\n仅比较清单，未修改讲义或推进研读版本。")


def main():
    parser = argparse.ArgumentParser(description="一次性检查 auto-research 的论文清单差异")
    parser.add_argument("--repo", type=Path, help="改用含两个版本的本地 Git 仓库，完全离线")
    parser.add_argument("--ref", help="目标引用，默认线上 main，本地 HEAD")
    parser.add_argument("--base", help="对照版本，默认读取上次研读快照")
    parser.add_argument("--json", action="store_true", help="输出结构化差异")
    args = parser.parse_args()
    reviewed = json.loads((SOURCE / "research.json").read_text(encoding="utf-8"))
    base = resolve(args.base or reviewed["commit"], args.repo)
    head = resolve(args.ref or ("HEAD" if args.repo else "main"), args.repo)
    if args.repo and subprocess.run(["git", "-C", str(args.repo), "merge-base",
                                      "--is-ancestor", base, head]).returncode:
        raise ValueError("目标版本未包含已读基线，请核对本地分支是否落后")
    before = load(base, args.repo)
    after = before if head == base else load(head, args.repo)
    report = compare(before, after, base, head)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        display(report)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"检查失败，未变更基线。{exc}")
