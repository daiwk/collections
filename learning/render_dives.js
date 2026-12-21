#!/usr/bin/env node
'use strict'

// Build static lecture pages from the Markdown beside them. Only bundled KaTeX
// and Node built-ins are needed. Run with --check to detect stale outputs.
const fs = require('node:fs')
const path = require('node:path')
const chart = require('./render_comparison.js')
const root = path.join(__dirname, 'llm-interview')
const asset = path.join(root, '_assets/deep-dives')
const practice = require(path.join(asset, 'research-labs.js'))
global.window = {}
global.katex = require(path.join(asset, 'katex/dist/katex.min.js'))
const {icon, esc, pad, diagram, typeset, labMath, labBars} = require(path.join(asset, 'study.js'))
Object.assign(global, {labMath, labBars})
require(path.join(asset, 'figures.js'))
require(path.join(asset, 'labs.js'))

const read = file => fs.readFileSync(path.join(root, file), 'utf8')
const data = key => JSON.parse(read(`_source/${key}.json`))
const chapters = data('deep-dives')
const charts = data('comparisons')
const snapshot = data('research')
const upstream = 'https://github.com/daiwk/auto-research'
const changes = `${upstream}/compare/${snapshot.previous}...${snapshot.commit}`
const sections = {
  B: ['base', '基模训练', '从一次注意力读写，到训练并行和逐字解码。先认出瓶颈，再算资源。'],
  P: ['post', '后训练', '从示范与偏好推导策略更新，用同一批轨迹分开检查奖励、优化器和采样。'],
  A: ['app', '应用算法', '沿检索、证据、工具和业务结果逐段定位误差，衡量成本与收益。'],
  S: ['prod', '系统与综合面', '从结果对齐到线上验收，把模型选择、成本、风险和回退条件写清楚。']
}
const routes = [
  ['基模与训练系统', 'B1 B2 B3 B4 B5 B6 B7'],
  ['领域后训练与评测', 'P7 P1 P2 P4 P3 P5 P6 P8'],
  ['应用与在线推理', 'A1 A6 A2 A3 A4 S1 A5 S2'],
  ['从检索到搜索智能体', 'A1 A2 A3 P5 A7 A4'],
  ['长上下文与推理成本', 'B1 B2 B7 A5 S1']
]
const evolution = [
  ['2017–20', 'B1', '自注意力让整段训练并行化。数据与算力怎样分配，直接影响可训练的规模。'],
  ['2020–22', 'B2', 'RAG 引入外部证据，SFT 与偏好反馈调整回答。更长输入又带来位置和访存问题。'],
  ['2023–24', 'P4', 'DPO 把偏好拟合改写成关于参考模型的分类问题。稀疏专家与分页缓存分别扩展模型容量和服务并发。'],
  ['2025–26', 'A7', '可验证反馈进入多步工具环境。自我改进需要同时度量题目质量、中途证据、最终结果和调用成本。']
]
const localLessons = new Map()
for (const track of ['foundations', 'algorithm', 'models', 'training', 'serving', 'agents', 'practice']) {
  for (const section of data(track).sections) for (const row of section.lessons) {
    localLessons.set(row.id, {title: row.title, path: `${track}/${section.id}/${row.id}.html`})
  }
}
const relative = (from, to) => path.posix.relative(path.posix.dirname(from), to)
const byCode = code => chapters.find(c => c.code === code)
const output = new Map()
function put(file, content) {
  if (path.isAbsolute(file) || file.split('/').includes('..') || output.has(file)) throw Error(file)
  output.set(file, content.replace(/[ \t]+$/gm, ''))
}

// Supported lecture markup is deliberately small. Escape prose, leave fenced
// code alone, and throw on TeX errors instead of publishing broken formulas.
function link(target, label, cls = '') {
  if (/^[a-z][a-z\d+.-]*:/i.test(target) && !/^https?:\/\//.test(target)) throw Error(target)
  return `<a href="${esc(target)}"${cls ? ` class="${cls}"` : ''}>${esc(label)}</a>`
}
function inline(s) {
  const pattern = /\$([^$\n]+)\$|\[([^\]\n]+)\]\(([^)\n]+)\)|\*\*([^*\n]+)\*\*|`([^`\n]+)`/g
  let result = '', start = 0
  for (const token of s.matchAll(pattern)) {
    const [match, tex, name, target, strong, code] = token
    result += esc(s.slice(start, token.index))
    if (tex) result += typeset(tex)
    else if (name) result += link(target.replace(/\.md(?=#|$)/, '.html'), name)
    else if (strong) result += `<strong>${inline(strong)}</strong>`
    else result += `<code>${esc(code)}</code>`
    start = token.index + match.length
  }
  return result + esc(s.slice(start))
}
function blocks(s) {
  return s.trim().split(/\n{2,}/).map(part => {
    if (part.startsWith('$$\n') && part.endsWith('\n$$')) return labMath(part.slice(3, -3))
    if (/^~~~\w*\n[^]*\n~~~$/.test(part)) return `<pre tabindex="0"><code>${esc(part.slice(part.indexOf('\n') + 1, -4))}</code></pre>`
    if (part.startsWith('#### ')) return `<h4>${inline(part.slice(5))}</h4>`
    if (part.startsWith('### ')) return `<h3>${inline(part.slice(4))}</h3>`
    const lab = part.match(/^\[交互推演 · (.+?)\]\(([\w-]+\.html#lab-([a-z-]+))\)$/)
    if (lab) return practice.panel(lab[3],esc(lab[1]),lab[2])
    if (part.startsWith('| ')) {
      const rows = parseTable(part)
      return table({table: rows,title: rows[0].join('、')},false)
    }
    if (part.startsWith('- ')) return `<ul>${part.split('\n').map(t => `<li>${inline(t.slice(2))}</li>`).join('')}</ul>`
    if (/^(~~~|\$\$|#|\||!\[)/.test(part)) throw Error(`Unknown block: ${part.slice(0, 90)}`)
    const cls = part.startsWith('**易错点**') ? ' class="warning"' : ''
    return `<p${cls}>${inline(part)}</p>`
  }).join('\n')
}
function parseTable(markdown) {
  const lines = markdown.split('\n')
  const cells = s => s.slice(1, -1).split('|').map(x => x.trim())
  const header = cells(lines[0])
  if (header.length !== 4 || !cells(lines[1]).every(x => /^:?-{3,}:?$/.test(x)) ||
      !lines.every(s => s.startsWith('|') && s.endsWith('|') && cells(s).length === header.length && cells(s).every(Boolean))) {
    throw Error('Invalid table ' + lines[0])
  }
  return [header,...lines.slice(2).map(cells)]
}
function splitSections(md, tag) {
  return md.trim().split(new RegExp(`^${tag} `, 'm')).slice(1).map(raw => {
    const n = raw.indexOf('\n')
    return {title: raw.slice(0, n), body: raw.slice(n).trim()}
  })
}
function parse(c) {
  const md = read(c.markdown)
  if (!md.startsWith(`# ${c.code} ${c.title}\n\n${c.summary}\n`)) throw Error('Check title and summary for ' + c.id)
  c.opening = md.split('\n## ')[0].split('\n\n').slice(3).join('\n\n')
  const parts = splitSections(md, '##')
  const get = name => {
    const selected = parts.filter(p => p.title === name)
    if (selected.length !== 1) throw Error(`${c.code} / ${name}`)
    return selected[0].body
  }
  c.timeline = get('发展脉络').split('\n\n').map(item => {
    const [,year,reason] = item.match(/^\*\*(.+?)\*\*　(.+)$/)
    return [year, reason]
  })
  c.comparison = get('变种对照').split('\n\n')
  const [lead, image, caption, table] = c.comparison
  if (image !== `![${charts[c.code].title}](${c.id}-compare.svg)` || !lead || !caption) throw Error('Figure mismatch ' + c.code)
  c.table = parseTable(table)
  if (c.table.length < 4) throw Error(c.code + ' table')
  c.methods = c.table.slice(1).map(r => r[0])
  const id = c.code.toLowerCase()
  const [title,,,frames] = window.figures[id]
  const lab = window.labsByChapter[id]
  const labText = get('调参实验')
  if (parts[2].title !== title || parts[3].title !== '调参实验' ||
      frames.some(([label,,body]) => !parts[2].body.includes(label) || !parts[2].body.includes(body)) ||
      ![lab.title,lab.intro,...lab.inputs.map(r => r[0])].every(t => labText.includes(t))) {
    throw Error('Check Markdown against figures.js and labs.js for ' + c.code)
  }
  c.analysis = parts.find(p => p.title === '分析路径')?.body
  c.topics = parts.slice(4, parts.findIndex(p => p.title === '研究进展')).filter(p => p.title !== '分析路径')
  const research = get('研究进展')
  c.researchIntro = research.split(/^### /m)[0].trim()
  c.papers = splitSections(research, '###').map(p => {
    const [, name, url] = p.title.match(/^\[(.+?)\]\((.+?)\)$/)
    const [meta, ...detail] = p.body.split('\n\n')
    const [, date, note, tier] = meta.match(/^([\d-]+) · \[auto-research 研读记录\]\((https:\/\/[^)]+)\) · (.+)$/)
    if (!note.startsWith(upstream + '/blob/') || !/\/blob\/[\da-f]{40}\/docs\//.test(note) ||
        !url.startsWith('https://')) throw Error(p.title)
    const headings = detail.filter(t => t.startsWith('#### ')).map(t => t.slice(5))
    if (!headings.length || !detail.some(t => t.startsWith('| ') && parseTable(t).length >= 3) ||
        !detail.some(t => /\]\(https:\/\/[^)]+#[^)]+\)/.test(t))) {
      throw Error(`${c.code} / ${name} 缺少分步讲解、对照表或直达原文证据的链接`)
    }
    const folder = note.split('/').at(-2)
    const key = snapshot.additions.find(k => folder.endsWith('-' + k))
    const label = name.split(' · ')[0]
    const lab = detail.find(t => t.startsWith('[交互推演 · '))?.match(/#(lab-[a-z-]+)\)$/)?.[1]
    const search = [folder, url.split('/').at(-1), ...headings].join(' ')
    return {name, label, url, date, note, tier, detail, key, lab, search, anchor: 'work-' + folder.replaceAll('.', '-')}
  })
  c.recap = get('本章要点')
  c.exercise = get('动手验证')
  c.quiz = splitSections(get('自测与解答'), '###')
  c.related = get('关联章节')
  c.reading = get('延伸阅读')
  if (!c.topics.length || !c.papers.length || !c.quiz.length) throw Error(c.id)
  c.group = c.code[0]
}
chapters.forEach(parse)
const papers = [...new Map(chapters.flatMap(c => c.papers.map(p => [p.url,p]))).values()]
const experiments = chapters.flatMap(c => c.papers.filter(p => p.lab).map(p => [c,p]))
const stats = `${chapters.length} 章　/　${chapters.reduce((n,c) => n + c.topics.length, 0)} 节推导与案例　/　${chapters.reduce((n,c) => n + c.quiz.length, 0)} 道自测题`
const highlights = snapshot.additions.map(key => {
  const c = chapters.find(ch => ch.papers.some(p => p.key === key))
  if (!c) throw Error('Unlinked recent paper: ' + key)
  return [c, c.papers.find(p => p.key === key)]
})

function layout(c, main) {
  const prefix = c ? '../../../' : '', deep = prefix + 'deep-dives.html'
  const nav = Object.entries(sections).map(([id, [anchor,title]]) =>
    link(deep + '#' + anchor, title, c?.group === id ? 'here' : '')).join('')
  const assets = prefix + '_assets/deep-dives/'
  const scripts = c ? ['katex/dist/katex.min.js', 'figures.js', 'labs.js', 'study.js'] : []
  if (c?.papers.some(p => p.lab)) scripts.push('research-labs.js')
  return `<!doctype html>
<!-- Built by learning/render_dives.js. Edit lecture Markdown and _source. -->
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer"><meta name="description" content="${esc(c?.summary || stats)}">
<title>${esc(c?.title || '目录')} · 大模型交互讲义</title>
${c ? `<link rel="stylesheet" href="${assets}katex/dist/katex.min.css">` : ''}
<link rel="stylesheet" href="${assets}style.css">${scripts.includes('research-labs.js') ? `<link rel="stylesheet" href="${assets}research-labs.css">` : ''}</head>
<body><header><div class="wrap bar"><a href="${deep}" class="logo"><svg width="35" height="36" viewBox="0 0 36 36" aria-hidden="true"><path fill="#1745c0" d="M1 23l17 9 17-9-6-3-11 6-11-6z"/><path fill="#3974fa" d="M1 16l17 9 17-9-6-3-11 6-11-6z"/><path fill="#245df2" d="M1 9L18 0l17 9-17 9z"/><path fill="#86adff" d="M18 0v18l17-9z"/></svg>大模型交互讲义</a>
<nav>${nav}</nav><a class="link external" href="${prefix}index.html">Learning ${icon('up',16)}</a></div></header>
<main class="wrap">${main}</main>
<footer class="wrap"><span>大模型交互讲义　/　${chapters.length} 章</span><a href="${deep}" class="link">全部章节 ${icon('go',16)}</a></footer>
${c ? '<dialog id="modal"></dialog>' : ''}
${[...scripts, 'explore.js'].map(file => `<script src="${assets}${file}"></script>`).join('\n')}
</body></html>
`
}
function table(c, selectable = true) {
  const [header, ...rows] = c.table
  const controls = `<div class="compare-controls" hidden>
  <label>对比 <select aria-label="第一种方法"></select></label>
  <label>和 <select aria-label="第二种方法"></select></label>
  <button type="button" class="link" data-all>显示全部 ${rows.length} 项</button>
  </div>`
  return `${selectable ? controls : ''}<div class="comparison-table" tabindex="0" role="region" aria-label="${esc(c.title)}">
  <table><thead><tr>${header.map(label => `<th scope="col">${esc(label)}</th>`).join('')}</tr></thead>
  <tbody>${rows.map(([name,...cells]) => `<tr><th scope="row">${esc(name)}</th>${cells.map((v,i) => `<td data-label="${esc(header[i+1])}"><span>${inline(v)}</span></td>`).join('')}</tr>`).join('\n')}</tbody></table></div>`
}
function comparison(c) {
  const [lead, , caption, , ...example] = c.comparison, file = c.id + '-compare.svg'
  const figure = charts[c.code]
  put(relativeToRoot(c,file), chart(figure))
  return `<section id="compare" class="compare">
  <h2>变种对照</h2>${blocks(lead)}
  <figure class="comparison-plot"><a href="${file}" aria-label="打开矢量图 · ${esc(figure.title)}"><img alt="${esc(figure.title)}" src="${file}"></a><figcaption>${inline(caption)}</figcaption></figure>
  ${table(c)}
  <div class="case">${blocks(example.join('\n\n'))}</div>
  </section>`
}
function relativeToRoot(c,file) {
  return path.posix.join(path.posix.dirname(c.path), file)
}
function paperSection(c) {
  return `<section id="research"><h2>研究进展</h2>
  <div class="research-links">${c.papers.map(p => link(c.id+'.html#'+p.anchor,p.name)).join('')}</div>
  ${c.researchIntro ? `<div class="research-intro">${blocks(c.researchIntro)}</div>` : ''}
  <p class="hint">日期为首次公开时间。标签说明 auto-research 验证到哪一步，论文作者的实验结果另列出处。</p>
  ${c.papers.map(p => `<section class="paper" id="${esc(p.anchor)}">
    <h3>${link(c.id+'.html#'+p.anchor,p.name)}</h3><div class="paper-meta"><time>${esc(p.date)}</time><span class="tag ${p.tier === '机制小实验' ? 't2' : 't3'}">${esc(p.tier)}</span>${link(p.url,'论文原文','link')}${link(p.note,'auto-research 研读记录','link')}</div>
    ${blocks(p.detail.join('\n\n'))}
  </section>`).join('\n')}</section>`
}
function labPanel(id) {
  const lab = window.labsByChapter[id]
  const controls = lab.inputs.map(([label,min,max,step,initial]) =>
    `<label><span>${esc(label)}<output>${initial}</output></span><input type="range" min="${min}" max="${max}" step="${step}" value="${initial}" aria-label="${esc(label)}"></label>`).join('')
  return `<section class="experiment" id="try" data-lab="${id}">
    <div class="row"><span class="eyebrow">调参实验</span><button class="link" data-reset>${icon('repeat',15)} 恢复初值</button></div>
    <h3>${esc(lab.title)}</h3><p>${esc(lab.intro)}</p><div class="controls">${controls}</div>
    <div class="labresult" aria-live="polite">${lab.render(lab.inputs.map(input => input[4]))}</div>
  </section>`
}
function structure(c, id) {
  const interactive = diagram(id)
  const svg = interactive.match(/<svg role="img"[^]*?<\/svg>/)[0]
  const css = '.block rect{fill:#fff;stroke:#9eb4d7;stroke-width:1.4px}.block text{fill:#203963;font-weight:600}.block .tensor{fill:#50678d;font-size:13px;font-weight:450}.block.lit rect{fill:#2258d5;stroke:#164abe}.block.lit text{fill:white}'
  put(relativeToRoot(c,c.id+'.svg'), svg.replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="16" ')
    .replace('<defs>', `<style>${css}</style><defs>`).replace('</defs>', '</defs><rect width="100%" height="100%" fill="#f6f9ff"/>') + '\n')
  return interactive
}

const jump = (id,label) => `<button data-jump="${id}">${esc(label)}</button>`
const grouped = group => chapters.filter(c => c.group === group)
function lecture(c, index) {
  const [part, title] = sections[c.group]
  const id = c.code.toLowerCase()
  const lessons = c.lessons.map(key => {
    const m = localLessons.get(key)
    if (!m) throw Error('Unknown lesson ' + key)
    return link(relative(c.path,m.path), m.title)
  }).join(' · ')
  const top = jump('history','发展脉络') + jump('compare','变种对照') + jump('structure','结构图解') + jump('try','调参实验')
  const end = jump('research','研究进展') + jump('interview','自测与解答')
  const aside = `<aside>${link('../../../deep-dives.html#' + part,'← 返回目录','link')}
  <div class="outline"><strong>本章目录</strong><div class="inpage">${top}${c.topics.map((p,i) => jump('part'+i,p.title)).join('')}${jump('research','研究进展')}
  <div class="work-links">${c.papers.map(p => link('#'+p.anchor,p.label)).join('')}</div>${jump('interview','自测与解答')}${jump('materials','延伸阅读')}</div></div>
  ${Object.entries(sections).map(([group,[,name]]) => `<details${c.group === group ? ' open' : ''}><summary>${name}</summary>${grouped(group).map(ch => link(relative(c.path,ch.path),ch.code + '　' + ch.title, ch === c ? 'selected' : '')).join('')}</details>`).join('\n')}
  </aside>`
  const turn = (ch, label) => `<a href="${ch ? relative(c.path,ch.path) : '../../../deep-dives.html'}">${label}<br>${ch ? esc(ch.title) : '全部章节'}</a>`
  const main = `<div class="reader">${aside}<article class="panel">
  <div class="heading"><span class="eyebrow">${title}　/　${c.code}</span><h1>${esc(c.title)}</h1><p>${esc(c.summary)}</p></div>
  <p class="opening">${lessons}<br>${link(c.id+'.md','Markdown 与 TeX 源码')} · ${link('../../../index.html','全部知识点')}</p>
  <div class="jumpbar">${top}${jump('part0','原理推导')}${end}</div>
  <div class="intro">${blocks(c.opening)}</div>
  <section id="history"><h2>发展脉络</h2><div class="timeline">${c.timeline.map(([year,reason]) => `<div><b>${esc(year)}</b><p>${inline(reason)}</p></div>`).join('\n')}</div></section>
  ${comparison(c)}
  ${structure(c,id)}
  ${labPanel(id)}
  ${c.analysis ? '<h2>分析路径</h2>' + blocks(c.analysis) : ''}
  ${c.topics.map((t,i) => `<section class="topic" id="part${i}"><h2><small>${pad(i+1)}</small>${inline(t.title)}</h2>\n${blocks(t.body)}</section>`).join('\n')}
  ${paperSection(c)}
  <h2>本章要点</h2><div class="recap">${blocks(c.recap)}</div>
  <div class="drill"><strong>动手验证</strong>${blocks(c.exercise)}</div>
  <h2 id="interview">自测与解答</h2>
  ${c.quiz.map((q,i) => `<details class="qa" id="q${i+1}"><summary>${inline(q.title)}</summary><div class="solution">${blocks(q.body)}</div></details>`).join('\n')}
  <h2>关联章节</h2><div class="sources">${blocks(c.related)}</div>
  <h2 id="materials">延伸阅读</h2><div class="sources">${blocks(c.reading)}</div>
  <div class="turn">${turn(chapters[index-1],'← 上一章')}${turn(chapters[index+1],'下一章 →')}</div>
  </article></div>`
  put(c.path, layout(c, main))
}
function entry(c) {
  const words = [...c.methods, ...c.topics.map(t => t.title),
    ...c.timeline.map(t => t[1].replace(/\]\([^)]+\)/g, ']'))].join(' ')
  return `<div class="chapter-row" data-words="${esc(words)}">
    <a class="entry" href="${c.path}"><b>${c.code}</b><div><h3>${esc(c.title)}</h3><p>${esc(c.summary)}</p></div>${icon('go',19)}</a>
    <div class="entry-links">${link(c.path+'#compare', c.methods.length+' 种方法对照')}${link(c.path+'#try','调参实验')}${link(c.path+'#research',c.papers.length+' 篇研究')}${link(c.path+'#interview', c.quiz.length+' 道自测')}</div>
    <div class="work-matches">${c.papers.map(p => `<a hidden data-words="${esc(p.search)}" href="${c.path}#${esc(p.anchor)}">${esc(p.name)}</a>`).join('')}</div>
  </div>`
}
function paperIndex() {
  const sorted = [...papers].sort((a,b) => b.date.localeCompare(a.date))
  return sorted.map(p => {
    const readers = chapters.filter(c => c.papers.some(r => r.url === p.url))
    const refs = readers.map(c => link(c.path+'#'+c.papers.find(r => r.url === p.url).anchor,
      c.code+' '+c.title, 'link')).join('　')
    return `<li><time>${esc(p.date)}</time><div><b>${esc(p.name)}</b> · ${link(p.url,'原文','link')}<br>${refs}</div></li>`
  }).join('\n')
}
function catalog() {
  const links = codes => codes.split(' ').map(code => byCode(code))
  const page = `<div class="cover"><div><b class="eyebrow">大模型交互讲义　/　目录</b><h1>从注意力到在线决策</h1><p>${stats}</p></div><a class="start" href="${chapters[0].path}">从第一章开始 ${icon('go',17)}</a></div>
  <div class="overview">
  <details><summary>技术演进 · 从并行训练到可验证的多步任务</summary><div class="timeline">${evolution.map(([year,code,text]) => `<div><b>${year}</b><p>${text} ${link(byCode(code).path,byCode(code).title,'chip')}</p></div>`).join('')}</div></details>
  <details><summary>按方向阅读 · ${routes.length} 条学习路线</summary>${routes.map(([name,codes]) => `<h3>${name}</h3><div class="chips">${links(codes).map(c => link(c.path,c.code+' '+c.title,'chip')).join(' → ')}</div>`).join('')}</details>
  </div>
  <section class="updates" id="recent"><div class="row"><h2>研究进展</h2>${link(changes, '核对本次变更 ↗','link')}</div>
    <p>截至 ${esc(snapshot.reviewed)}，选读 auto-research 收录的 ${papers.length} 篇工作。本次新增 ${highlights.length} 篇，点标题可看分步算例、变种对照和论文中的实验结果。</p>
    <div class="latest">${highlights.map(([c,p]) => `<a href="${c.path}#${esc(p.anchor)}"><b>${c.code}</b> ${esc(p.label)}</a>`).join('')}</div>
    <div class="demo-links"><b>交互推演</b>${experiments.map(([c,p])=>link(c.path+'#'+p.lab,p.label)).join('')}</div>
    <details class="paper-index" id="papers"><summary>全部 ${papers.length} 篇研究与对应章节</summary><ol>${paperIndex()}</ol></details>
  </section>
  <div class="find" hidden><label for="lookup">查找章节</label><input id="lookup" type="search" placeholder="试试 GQA、DAPO、RAG 或 ReBasis" autocomplete="off">
  <output id="matches" aria-live="polite"></output><button class="link" data-clear>清空</button></div>
  ${Object.keys(sections).map((group,i) => {
    const [part,title,desc] = sections[group]
    return `<section class="book" id="${part}"><div class="bookhead"><small>PART ${pad(i+1)}</small><h2>${title}</h2><p>${desc}</p></div><div class="rows">${grouped(group).map(entry).join('\n')}</div></section>`
  }).join('\n')}`
  put('deep-dives.html', layout(null,page))

  const mdLink = c => `[${c.code}　${c.title}](${c.markdown})`
  const lines = ['# 大模型交互讲义',stats,'[打开交互目录](deep-dives.html)','## 技术演进 · 从并行训练到可验证的多步任务',
    evolution.map(([year,code,text]) => `- **${year}**　${text} ${mdLink(byCode(code))}`).join('\n'),
    '## 按方向阅读',routes.map(([name,codes]) => `- **${name}**　${links(codes).map(mdLink).join(' → ')}`).join('\n'),
    '## 研究进展',`截至 ${snapshot.reviewed}，选读 auto-research 收录的 ${papers.length} 篇工作。[本批新增 ${highlights.length} 篇](${changes})，下列链接直达分步算例、变种对照和论文中的实验结果。`,
    '**交互推演**　'+experiments.map(([c,p])=>`[${p.label}](${c.path}#${p.lab})`).join(' · '),
    highlights.map(([c,p]) => `- [${c.code}　${p.name}](${c.path}#${p.anchor}) · [论文](${p.url}) · [研读记录](${p.note})`).join('\n'),
    '## 章节目录']
  for (const group of Object.keys(sections)) lines.push('### '+sections[group][1],
    grouped(group).map(c => `- ${mdLink(c)} · [${c.methods.length} 种方法对照](${c.markdown}#变种对照) · [研究进展](${c.markdown}#研究进展)`).join('\n'))
  put('deep-dives.md', lines.join('\n\n') + '\n')
}

chapters.forEach(lecture)
catalog()
for (const [file, text] of output) {
  const dest = path.join(root,file)
  if (fs.existsSync(dest) && read(file) === text) continue
  if (process.argv.includes('--check')) {
    console.error('Stale output: ' + file)
    process.exitCode = 1
  } else fs.writeFileSync(dest,text)
}
console.log(`${stats}　/　${papers.length} 篇研究`)
