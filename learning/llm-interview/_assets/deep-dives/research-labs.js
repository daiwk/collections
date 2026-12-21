'use strict'

// The generator embeds the same calculations used on screen. Initial results
// remain readable in the printed lecture and in browsers without scripts.
;(() => {
  const fixed = (n, places=3) => n.toFixed(places).replace(/^-0\.0+$/, x => x.slice(1)).replace('-', '−')
  const signed = n => (n > 0 ? '+' : '') + fixed(n)
  const pct = n => fixed(100*n, 2) + '%'
  const mean = values => values.reduce((a,b) => a+b,0)/values.length
  const range = (name,label,min,max,step,value) =>
    `<label><span>${label}</span><input name="${name}" type="range" min="${min}" max="${max}" step="${step}" value="${value}"></label>`
  const check = (name,label,on=false) =>
    `<label><input type="checkbox" name="${name}"${on?' checked':''}>${label}</label>`

  function density(points,rewards,h) {
    const kernel = points.map(y => points.map(z => Math.exp(-0.5*((y-z)/h)**2)))
    const rho = kernel.map(row => row.reduce((a,b) => a+b,0))
    const u = rewards.map((r,i) => r/rho[i])
    const mu = mean(u)
    const sigma = Math.sqrt(mean(u.map(v => (v-mu)**2)))
    const a = u.map(v => sigma ? (v-mu)/sigma : 0)
    return {kernel,rho,u,mu,sigma,a}
  }

  function densityView({width,coincide,miss}) {
    const y = [0,0,coincide ? 0 : 1,3]
    const r = [1,1,1,miss ? 0 : 1]
    const {kernel,rho,u,mu,sigma,a} = density(y,r,width)
    const rows = y.map((v,i) => {
      const size = Math.abs(a[i])/4*100
      const offset = a[i]<0 ? 50-size : 50
      return `<tr><th scope="row">${i+1} · ${v}</th><td>${fixed(rho[i])}</td><td>${fixed(u[i])}</td>
        <td><div class="signed-value"><span aria-hidden="true"><i class="${a[i]<0?'minus':''}" style="left:${offset}%;width:${size}%"></i></span>${signed(a[i])}</div></td></tr>`
    }).join('')
    const note = miss ? '第 4 条原分为 0，孤立也不能把它变成正例。' :
      coincide ? '前三条得分相同。此时带宽会改变 u，但四个优势值保持不变。' :
      `第 3 条的 u ${u[2]>mu ? '高于' : u[2]<mu ? '低于' : '等于'}组均值。试着对照 h = 0.50 和 h = 1.00。`
    return `<div>带宽 h = <b>${width.toFixed(2)}</b>　原分 [${r.join(', ')}]　均值 ${fixed(mu,4)}　标准差 ${fixed(sigma,4)}</div>
      <table aria-label="同一组内从邻居计数到优势的计算"><thead><tr><th scope="col">序号 · 坐标</th><th scope="col">密度 ρ</th><th scope="col">得分 u</th><th scope="col">优势 A</th></tr></thead>
      <tbody>${rows}</tbody></table>
      <div>第 3 条的邻居贡献　${kernel[2].map(v=>fixed(v,4)).join(' + ')} ≈ ${fixed(rho[2],4)}</div>
      <div class="observation">${note}</div>`
  }

  // Distribution of the number of correct answers in eight independent trials.
  function bands(p) {
    const pmf = [1,8,28,56,70,56,28,8,1].map((b,k) => b*p**k*(1-p)**(8-k))
    const prob = (lo,hi) => pmf.slice(lo,hi+1).reduce((a,b)=>a+b,0)
    return [[1,7],[5,7],[4,6],[3,5],[2,4],[1,3]].map(([lo,hi],i) => {
      const chance = prob(lo,hi)
      return {name:i?'B'+i:'混合',lo,hi,chance,draws:chance ? 800/chance : null}
    })
  }

  function bandView({rate}) {
    const rows = bands(rate/100).map(({name,lo,hi,chance,draws}) =>
      `<tr><th scope="row">${name}</th><td>${lo}–${hi}</td>
        <td><div class="band-value"><span aria-hidden="true"><i style="width:${100*chance}%"></i></span>${pct(chance)}</div></td>
        <td>${draws===null?'无可用组':Math.round(draws).toLocaleString('en-US')}</td></tr>`
    ).join('')
    return `<div>单次成功率 p = <b>${rate}%</b>　每题独立抽 8 条</div>
      <table aria-label="收集一百个题组的预期采样成本"><thead><tr><th scope="col">筛选</th><th scope="col">答对数</th><th scope="col">入选概率</th><th scope="col">回答条数</th></tr></thead>
      <tbody>${rows}</tbody></table>
      <div class="observation">${rate===0||rate===100?'所有组都同分，再多采样也无法集齐混合组。':'最后一列是集齐 100 组预计生成的回答总数，约为 800 除以入选概率。'} 五档可以重叠，概率不能相加。</div>`
  }
  function rewriteView({wins,reference,blank}) {
    const mixed = wins>0 && wins<12
    const valid = reference && !blank
    const signal = mixed ? '关闭待处理信号' : wins ? '提高难度' : '定位失败并降难'
    const observed = Array.from({length:12},(_,i) =>
      `<i class="${i<wins?'pass':''}">${i<wins?'✓':'×'}</i>`).join('')
    const advantages = mixed ? `通过者 ${signed(Math.sqrt((12-wins)/wins))}，失败者 ${signed(-Math.sqrt(wins/(12-wins)))}` : '12 个优势均为 0'
    const acceptance = mixed ? '没有候选，无需验收' :
      `参考解${reference?'通过':'失败'}，空工作区${blank?'通过':'失败'}`
    const next = mixed ? '继续使用 v1' : valid ? '发布 v2' : '退回修复，保留 v1'
    const note = mixed ? '本轮直接用混合组更新，两个验收开关不参与判定。' :
      valid ? '新版本通过了两项检查。要知道难度是否合适，需要在新版本上重新采样。' :
      `${reference?'':'参考解尚不能证明可解。'}${blank?'什么都不做也能通过。':''}两轮修复仍不合格就丢弃候选。`
    return `<div>v1 通过 <b>${wins} / 12</b>　${advantages}</div>
      <div class="attempts" aria-hidden="true">${observed}</div>
      <ol class="revision-flow"><li>① 当前信号<b>${signal}</b></li><li>② 两次检查<b>${acceptance}</b></li><li>③ 任务库<b>${next}</b></li></ol>
      <div class="observation">${note}</div>`
  }

  const labs = {
    density: {
      start:{width:1,coincide:false,miss:false},
      controls:range('width','带宽 h',0.25,3,0.05,1)+check('coincide','前三点重合')+check('miss','第 4 条判错'),
      view:densityView
    },
    curriculum: {
      start:{rate:25},
      controls:range('rate','单次成功率（%）',0,100,1,25),
      view:bandView
    },
    rewrite: {
      start:{wins:0,reference:true,blank:false},
      controls:range('wins','本次通过数',0,12,1,0)+check('reference','参考解通过',true)+check('blank','空工作区通过'),
      view:rewriteView
    }
  }

  function panel(key,title,href) {
    const lab = labs[key]
    if (!lab) throw Error('Unknown research lab '+key)
    return `<figure class="research-lab" id="lab-${key}" data-research="${key}">
      <figcaption>${title} <a class="online" href="${href}">在线推演 ↗</a></figcaption>
      <div class="lab-inputs" hidden>${lab.controls}<button type="button" class="link">复位</button></div>
      <div class="lab-state" aria-live="polite">${lab.view(lab.start)}</div>
    </figure>`
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {panel,density,bands,rewriteView}
    return
  }
  for (const el of document.querySelectorAll('.research-lab')) {
    const lab = labs[el.dataset.research]
    const controls = el.querySelector('.lab-inputs')
    const inputs = [...controls.querySelectorAll('input')]
    const render = () => {
      const v = Object.fromEntries(inputs.map(i => [i.name,i.type==='checkbox' ? i.checked : i.valueAsNumber]))
      el.querySelector('.lab-state').innerHTML = lab.view(v)
      if ('wins' in v) {
        for (const i of inputs) if (i.type==='checkbox') i.disabled = v.wins>0 && v.wins<12
      }
    }
    controls.querySelector('button').addEventListener('click', () => {
      for (const i of inputs) i[i.type==='checkbox'?'checked':'value'] = lab.start[i.name]
      render()
    })
    controls.addEventListener('input',render)
    controls.hidden = false
    render()
  }
})()
