'use strict'

// Standalone vector figures are shared by GitHub Markdown, the offline pages and print.
const xml = s => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
const ink = '#142440', blue = '#245ae0', muted = '#455a7c', pale = '#edf4ff'
const text = (x, y, label, color = ink, anchor = 'start', weight = 500, size = 16) =>
  `<text x="${x}" y="${y}" fill="${color}" text-anchor="${anchor}" font-size="${size}" font-weight="${weight}">${xml(label)}</text>`
const rect = (x, y, w, h, fill) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="5" fill="${fill}"/>`

function bar(rows, axis) {
  const values = rows.map(r => Number(r[1]))
  const max = Math.max(...values)
  if (!(max > 0 && values.every(v => v >= 0 && Number.isFinite(v)))) throw Error(axis)
  // All bars start at zero. The tracks end at the largest observation in this example.
  let body = text(212, 63, '0', muted, 'middle', 500, 14) +
    text(460, 63, axis, muted, 'middle', 500, 15) +
    text(642, 63, max, muted, 'middle', 500, 14)
  rows.forEach(([name, number], i) => {
    const y = 80 + i * 46
    body += text(22, y + 19, name) + rect(212, y, 430, 26, pale) +
      rect(212, y, 430 * values[i] / max, 26, values[i] === max ? blue : '#6694e4') +
      text(722, y + 19, number, ink, 'end', 650)
  })
  return [body, 80 + rows.length * 46]
}

function grid(rows, axis) {
  const labels = axis.split('/'), step = 526 / labels.length
  if (rows.some(r => r.length !== labels.length + 1)) throw Error(axis)
  const values = rows.flatMap(r => r.slice(1)).map(Number)
  const max = Math.max(...values.map(Math.abs))
  if (!Number.isFinite(max) || !max) throw Error(axis)
  let body = labels.map((s, i) => text(202 + step * (i + .5), 66, s, muted, 'middle', 600, 15)).join('')
  rows.forEach(([name, ...cells], i) => {
    const y = 80 + i * 48
    body += text(22, y + 26, name)
    cells.forEach((v, j) => {
      const x = 202 + step * j, t = Math.abs(+v / max)
      const palette = +v < 0 ? ['#fff3e7', '#ffe0bc', '#ffc28c', '#a64e09'] : [pale, '#d5e4ff', '#a9c6ff', blue]
      const fill = +v === 0 ? '#f2f4f8' : palette[Math.min(3, Math.floor(t * 4))]
      body += rect(x + 3, y, step - 6, 41, fill) + text(x + step / 2, y + 26, v, t >= .75 ? '#fff' : ink, 'middle', 600)
    })
  })
  return [body, 92 + rows.length * 48]
}

function flow(rows, axis) {
  const labels = axis.split('/')
  if (labels.length !== 3 || rows.some(r => r.length !== 4)) throw Error(axis)
  let body = labels.map((s, i) => text(249 + 192 * i, 65, s, muted, 'middle', 600, 15)).join('')
  rows.forEach(([name, ...steps], i) => {
    const y = 80 + i * 68
    body += text(20, y + 30, name, ink, 'start', 600)
    steps.forEach((s, j) => {
      const x = 168 + j * 192, focus = s.startsWith('*')
      body += rect(x, y, 162, 50, focus ? blue : pale) +
        text(x + 81, y + 30, focus ? s.slice(1) : s, focus ? '#fff' : ink, 'middle', 550, 15)
      if (j < 2) body += `<path d="M${x+167} ${y+25}h19l-6 -6m6 6l-6 6" fill="none" stroke="#5374a3" stroke-width="2"/>`
    })
  })
  return [body, 84 + rows.length * 68]
}

module.exports = ({type, title, axis, rows}) => {
  const [body, height] = ({bar, grid, flow})[type](rows, axis)
  const desc = axis + '。' + rows.map(([name, ...values]) => name + ' ' + values.join(' / ').replaceAll('*', '')).join('。')
  return `<svg xmlns="http://www.w3.org/2000/svg" width="748" height="${height}" viewBox="0 0 748 ${height}" role="img" aria-labelledby="chart-title chart-desc" font-family="system-ui, PingFang SC, Microsoft YaHei, sans-serif">
<title id="chart-title">${xml(title)}</title><desc id="chart-desc">${xml(desc)}</desc>
${rect(0, 0, 748, height, 'white')}${text(20, 33, title, ink, 'start', 650, 19)}
${body}
</svg>\n`
}
