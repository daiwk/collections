#!/usr/bin/env python3
"""Print the complete lecture reader using local KaTeX, SVG and the exercise defaults.

Only needed for the dedicated PDF build. Requires Playwright, pypdf and
installed Chrome (or Playwright Chromium). No web requests are needed.
"""

import argparse
from html import escape
from io import BytesIO
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
from link_code import source_url

from playwright.sync_api import Error, sync_playwright
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent / "llm-interview"
ASSETS = ROOT / "_assets" / "deep-dives"
PUBLIC = "https://daiwk.github.io/collections/learning/llm-interview/"


def manuscript(entries, revision):
    items, chapters = [], []
    for row in entries:
        key, title, file = row["code"], escape(row["title"]), row["path"]
        content = (ROOT / file).read_text(encoding="utf-8")
        article = content.split('<article class="panel">', 1)[1].split("</article>", 1)[0]
        # The print reader does not run study.js: retain a real, clickable link
        # in the PDF as well. Reading-only chapters intentionally have no link.
        if counterpart := source_url(file):
            article = article.replace('</h1>', '</h1><p class="code-counterpart"><a href="'
                                      + escape(counterpart, quote=True) + '">查看对应代码</a></p>', 1)
        items.append(f'<a href="#{key}"><b>{key}</b>{title}<i></i><span></span></a>')
        base = (ROOT / file).parent.as_uri() + "/"
        chapters.append(f'<article id="{key}" data-base="{base}">{article}</article>')
    return f"""<!doctype html><html lang="zh-CN">
<head><meta charset="utf-8"><title>大模型交互讲义 · 从注意力到在线决策</title>
<link rel="stylesheet" href="{ASSETS.as_uri()}/katex/dist/katex.min.css">
<link rel="stylesheet" href="{ASSETS.as_uri()}/research-labs.css">
<link rel="stylesheet" href="{ASSETS.as_uri()}/print.css">
<script src="{ASSETS.as_uri()}/figures.js"></script>
</head><body>
<main class="contents"><span class="eyebrow">大模型交互讲义　/　{len(entries)} 章　/　{revision}</span>
<h1>从注意力到在线决策</h1>
<p>每章从发展脉络和变种对照开始，接着读图、验算、推导，再用研究进展与自测题复习。点击章名跳转，调参实验保留初始状态。</p>
<section>{''.join(items)}</section>
<a class="web" href="{PUBLIC}deep-dives.html">打开在线目录与交互实验 ↗</a></main>
{''.join(chapters)}</body></html>"""


PREPARE = r"""
async ({root, publicURL, ids}) => {
  for (const article of document.querySelectorAll('article')) {
    const code = article.id, base = article.dataset.base
    const select = s => article.querySelector(s)
    const all = s => article.querySelectorAll(s)
    for (const e of all('[id]')) if (e.id !== code) e.id = code + '-' + e.id
    for (const e of all('[marker-end]')) {
      e.setAttribute('marker-end',e.getAttribute('marker-end').replace('url(#', 'url(#'+code+'-'))
    }
    for (const img of all('img')) img.src = new URL(img.getAttribute('src'),base).href
    for (const el of all('.turn,.compare-controls,.jumpbar,.opening,button')) el.remove()
    for (const a of all('a')) {
      const u = new URL(a.getAttribute('href'), base)
      if (u.protocol !== 'file:') continue
      const key = u.href.slice(root.length).split('#')[0]
      a.href = ids[key] && !a.classList.contains('online') ? '#' + ids[key] + (u.hash ? '-' + u.hash.slice(1) : '') :
        new URL(key + u.hash, publicURL).href
    }
    const home = document.createElement('a')
    home.href = new URL(Object.keys(ids).find(p => ids[p] === code)+'#try',publicURL).href
    home.textContent = '打开本章调参实验 ↗'
    select('.heading').prepend(home)
    const caption = select('.diagram figcaption')
    caption.replaceChildren()
    for (const [title,,body] of window.figures[code.toLowerCase()][3]) {
      const p = document.createElement('p'), b = document.createElement('b')
      b.textContent = title + '　'
      p.append(b,body)
      caption.append(p)
    }
    for (const label of all('.controls label')) {
      label.textContent = label.querySelector('span').firstChild.textContent + ' ' + label.querySelector('input').value
    }
    for (const detail of all('.qa')) detail.open = true
    for (const h of all('.heading h1')) h.prepend(code + '　')
  }
  await Promise.all(Array.from(document.images,i => i.decode()))
  await document.fonts.ready
  for (const el of document.querySelectorAll('.equation,pre,.labresult')) {
    const width = el.clientWidth
    for(let i=0; i<12 && el.scrollWidth>width+2; i++) {
      el.style.fontSize = parseFloat(getComputedStyle(el).fontSize)*.94+'px'
    }
  }
  const bad = Array.from(document.querySelectorAll('article,.equation,pre,.labresult,table,.comparison-plot'))
    .filter(el => el.scrollWidth > el.clientWidth+4).map(el => [el.closest('article').id,el.className,el.scrollWidth,el.clientWidth])
  if (bad.length) throw Error('Print overflow '+JSON.stringify(bad))
}
"""


def chapter_pages(pdf, entries):
    reader = PdfReader(BytesIO(pdf))
    headings = [item for item in reader.outline if not isinstance(item, list)][1:]
    if [h.title.split()[0] for h in headings] != [row["code"] for row in entries]:
        raise ValueError("Missing PDF chapter bookmarks")
    return [reader.get_destination_page_number(item) + 1 for item in headings]


def print_book(output):
    entries = json.loads((ROOT / "_source/deep-dives.json").read_text(encoding="utf-8"))
    revision = json.loads((ROOT / "_source/research.json").read_text(encoding="utf-8"))["reviewed"]
    with TemporaryDirectory() as temp, sync_playwright() as playwright:
        html = Path(temp) / "reader.html"
        html.write_text(manuscript(entries, revision), encoding="utf-8")
        try:
            browser = playwright.chromium.launch(channel="chrome")
        except Error:
            browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 658, "height": 975})
        page.route("https://**/*", lambda route: route.abort())
        page.route("http://**/*", lambda route: route.abort())
        page.emulate_media(media="print")
        page.goto(html.as_uri())
        page.evaluate(PREPARE, {"root": ROOT.as_uri() + "/", "publicURL": PUBLIC,
                                "ids": {entry["path"]: entry["code"] for entry in entries}})
        options = dict(format="A4", prefer_css_page_size=True, print_background=True,
                       outline=True, tagged=True)
        pages = chapter_pages(page.pdf(**options), entries)
        page.locator(".contents section span").evaluate_all(
            "(spans, pages) => spans.forEach((e,i) => e.textContent = pages[i])", pages)
        result = page.pdf(**options)
        if chapter_pages(result, entries) != pages:
            raise ValueError("PDF pagination moved after inserting the contents")
        output.write_bytes(result)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="打印深入讲义与解答")
    parser.add_argument("pdf", type=Path)
    print_book(parser.parse_args().pdf)
