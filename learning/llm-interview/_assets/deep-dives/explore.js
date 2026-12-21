'use strict'
;(() => {
  const normalize = text => text.normalize('NFKC').toLowerCase().replace(/[\s·−–—-]+/g, '')
  const find = document.querySelector('.find')
  if (find) {
    const input = find.querySelector('input')
    const index = Array.from(document.querySelectorAll('.chapter-row'), row => {
      const works = Array.from(row.querySelectorAll('.work-matches a'), a =>
        [a, normalize(a.textContent + ' ' + a.dataset.words)])
      return [row, normalize(row.textContent + ' ' + row.dataset.words) + works.map(w => w[1]).join(' '), works]
    })
    const show = () => {
      const terms = input.value.trim().split(/\s+/).map(normalize).filter(Boolean)
      let count = 0
      for (const [row, words, works] of index) {
        row.hidden = !terms.every(w => words.includes(w))
        for (const [link, title] of works) link.hidden = row.hidden || !terms.some(w => title.includes(w))
        if (!row.hidden) count++
      }
      for (const section of document.querySelectorAll('.book')) {
        section.hidden = !section.querySelector('.chapter-row:not([hidden])')
      }
      find.querySelector('output').value = count ? count + ' / ' + index.length + ' 章' : '未找到，试试方法简称'
    }
    const clear = () => { input.value = ''; show() }
    find.querySelector('button').addEventListener('click', () => { clear(); input.focus() })
    for (const item of document.querySelectorAll('header nav a')) item.addEventListener('click', clear)
    input.addEventListener('input', show)
    window.addEventListener('pageshow',show)
    find.hidden = false
    show()
  }
  const box = document.querySelector('#compare')
  if (box) {
    const controls = box.querySelector('.compare-controls')
    const rows = Array.from(box.querySelectorAll('tbody tr'))
    const pickers = Array.from(controls.querySelectorAll('select'))
    pickers.forEach((picker,i) => {
      picker.add(new Option('全部方法',''))
      rows.forEach((row,n) => picker.add(new Option(row.cells[0].textContent, n)))
      picker.addEventListener('change', () => {
        const other = pickers[1-i]
        if (!picker.value) return reset()
        if (!other.value || other.value === picker.value) other.value = picker.value === '0' ? '1' : '0'
        const selected = pickers.map(p => Number(p.value))
        rows.forEach((row,n) => { row.hidden = !selected.includes(n) })
      })
    })
    function reset() {
      pickers.forEach(p => { p.value = '' })
      rows.forEach(row => { row.hidden = false })
    }
    controls.querySelector('[data-all]').addEventListener('click',reset)
    controls.hidden = false
    reset()
  }
  function reveal() {
    const target = document.getElementById(location.hash.slice(1))
    if (target?.matches('details')) target.open = true
  }
  reveal()
  window.addEventListener('hashchange',reveal)
})()
