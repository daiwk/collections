'use strict'
const $=s=>document.querySelector(s)
const paths={
  search:'M17 17l5 5 M19 11a8 8 0 1 1-16 0 8 8 0 1 1 16 0',
  prefs:'M4 7h7m4 0h5M4 17h3m4 0h9M15 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0M11 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  go:'M5 12h14m-6-6 6 6-6 6',next:'M9 6l6 6-6 6',back:'M15 6l-6 6 6 6',up:'M6 18 18 6M7 6h11v11',
  book:'M12 20Q7 17 2 19V5q5-2 10 1 5-3 10-1v14q-5-2-10 1V6',
  list:'M4 6l1 1 3-3M11 6h9M4 13l1 1 3-3m3 2h9M4 19l1 1 3-3m3 2h9',
  play:'M7 4 20 12 7 20Z',mic:'M9 6a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0zM5 11v1a7 7 0 0 0 14 0v-1M12 19v3',
  repeat:'M20 10a8 8 0 0 0-14-4L3 9M3 4v5h5m-4 5a8 8 0 0 0 14 4l3-3m0 5v-5h-5',
  check:'M5 12l4 4 10-10',close:'M6 6l12 12M6 18 18 6',clock:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2',
  flag:'M5 21V4q3-2 7 0t7 0v9q-3 2-7 0t-7 0',code:'M7 6l-6 6 6 6m10 0 6-6-6-6M14 4l-4 16',
  star:'M6 3h12v18l-6-4-6 4z',bolt:'M14 2 4 14h7l-1 8 10-12h-7z',date:'M3 6h18v15H3zM3 11h18M7 3v5m10-5v5'
}
const icon=(name,size=18)=>`<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="${name==='play'?'currentColor':'none'}" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[name]}"/></svg>`
const pad=n=>String(n).padStart(2,'0')
const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const makeLink=(title,url)=>`<a class="ref" href="${esc(url)}" target="_blank" rel="noreferrer">${esc(title)} ${icon('up',14)}</a>`
const btn=(action,label,cls='link')=>`<button class="${cls}" data-do="${action}">${label}</button>`
// The lecture format keeps prose and TeX independent of presentation.
function typeset(tex,block=false){
 return katex.renderToString(tex,{displayMode:block,strict:'ignore',throwOnError:true,trust:false})
}
function paragraph(src){
 return src.split('$').map((part,i)=>i%2?typeset(part):esc(part)).join('')
}
function labMath(tex){
 return `<div class="equation" tabindex="0">${typeset(tex,true)}</div>`
}
function labBars(rows,digits=2){
 const max=Math.max(...rows.map(row=>row[1]),1e-12)
 return `<div class="meter-list">${rows.map(([label,value])=>`<div><span>${esc(label)}</span><div><i style="width:${100*value/max}%"></i></div><b>${value.toLocaleString('zh-CN',{maximumFractionDigits:digits,minimumFractionDigits:digits})}</b></div>`).join('')}</div>`
}
function updateLab(panel,reset=false){
 const lab=window.labsByChapter[panel.dataset.lab]
 const values=Array.from(panel.querySelectorAll('input'),(input,i)=>{
  if(reset)input.value=lab.inputs[i][4]
  input.parentNode.querySelector('output').value=input.value
  return input.valueAsNumber
 })
 panel.querySelector('.labresult').innerHTML=lab.render(values)
}
// Draw smooth, orthogonal routes. The grid keeps ports on the perimeter of each block.
function elbow(points){
 const clean=points.filter((p,i)=>!i||p[0]!==points[i-1][0]||p[1]!==points[i-1][1])
 let d='M'+clean[0].join(' ')
 for(let i=1;i<clean.length-1;i++){
  const a=clean[i-1],b=clean[i],c=clean[i+1]
  const towards=other=>{
   const f=Math.min(.45,7/Math.hypot(other[0]-b[0],other[1]-b[1]))
   return b.map((v,j)=>v+(other[j]-v)*f).join(' ')
  }
  d+=' L'+towards(a)+' Q'+b.join(' ')+' '+towards(c)
 }
 return d+' L'+clean.at(-1).join(' ')
}
function diagramPath(nodes,[from,to,...via]){
 const [x,y]=nodes[from],[X,Y]=nodes[to]
 let points=[[x,y],...via,[X,Y]]
 if(!via.length&&x!==X&&y!==Y){
  // Offset input and output ports on forks so arrows never share a shaft.
  const dir=Math.sign(X-x),dy=Math.sign(Y-y),mid=(x+X)/2
  const sy=y+16*dy,ey=Y-16*dy
  return elbow([[x+77*dir,sy],[mid,sy],[mid,ey],[X-77*dir,ey]])
 }
 const toEdge=([a,b],[u,v])=>a===u?[a,b+32*Math.sign(v-b)]:[a+77*Math.sign(u-a),b]
 points[0]=toEdge(points[0],points[1])
 points[points.length-1]=toEdge(points.at(-1),points.at(-2))
 return elbow(points)
}
function diagram(id,step=0,big=false){
 const [title,data,edges,steps]=window.figures[id]
 const nodes=data.map(([col,row,...rest])=>[94+186*col,Math.round(56+row*108),...rest])
 const height=Math.max(...nodes.map(n=>n[1]),...edges.flatMap(e=>e.slice(2).map(p=>p[1])))+54
 const key=big?'focus':'normal'
 const chosen=steps[step][1]
 const marker=(name,col)=>`<marker id="${name}${key}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto"><path d="M0 0 10 5 0 10Z" fill="${col}"/></marker>`
 const arrows=edges.map(e=>{
  const active=chosen.includes(e[1])
  return `<path d="${diagramPath(nodes,e)}" stroke="${active?'#245ae0':'#8095b4'}" stroke-width="2" fill="none" marker-end="url(#${active?'blue':'grey'}${key})"/>`
 }).join('')
 const blocks=nodes.map(([x,y,label,info],i)=>{
  const selected=chosen.includes(i)
  const belongs=steps.findIndex(s=>s[1].includes(i))
  return `<g transform="translate(${x} ${y})" class="block ${selected?'lit':''}" ${belongs>=0?'data-frame="'+belongs+'"':''}>
  <rect x="-76" y="-31" width="152" height="62" rx="8" />
  <text text-anchor="middle" y="-4">${esc(label)}</text>
  <text text-anchor="middle" class="tensor" y="17">${esc(info)}</text>
  </g>`
 }).join('')
 return `<figure class="diagram" data-figure="${id}" data-index="${step}" id="${big?'enlarged':'structure'}">
  <div class="row"><b>${esc(title)}</b>${big?btn('close',icon('close')+'关闭','quiet'):'<button class="quiet" data-enlarge>'+icon('up',16)+'放大</button>'}</div>
  <div class="drawing" tabindex="0"><svg role="img" aria-label="${esc(title)}" viewBox="0 0 748 ${height}"><defs>${marker('grey','#8095b4')}${marker('blue','#245ae0')}</defs>${arrows}${blocks}</svg></div>
  <figcaption><div class="frames">${steps.map(([t],i)=>`<button data-frame="${i}" aria-pressed="${step===i}">${i+1}　${esc(t)}</button>`).join('')}
  <button class="link" data-frame="${(step+1)%steps.length}">${step===steps.length-1?'重看':'下一步'} ${icon(step===steps.length-1?'repeat':'go',15)}</button></div>
  <p aria-live="polite">${esc(steps[step][2])}</p></figcaption></figure>`
}
function followFigure(fig){
 const pane=fig.querySelector('.drawing'),svg=pane.querySelector('svg')
 const centers=Array.from(svg.querySelectorAll('.lit'),g=>g.transform.baseVal[0].matrix.e)
 const x=(Math.min(...centers)+Math.max(...centers))/2
 pane.scrollLeft=x*svg.clientWidth/748-pane.clientWidth/2
}
// The offline build uses the same diagram, exercise and math renderers as the browser.
if (typeof document === 'undefined') {
 module.exports={icon,esc,pad,diagram,labMath,labBars,typeset}
} else {
 bindStudyControls()
}
function bindStudyControls(){
document.addEventListener('input',e=>{
 const experiment=e.target.closest('[data-lab]')
 if(experiment)updateLab(experiment)
})
document.addEventListener('click',e=>{
 const el=e.target.closest('[data-frame],[data-enlarge],[data-reset],[data-jump]')
 if(!el)return
 if(el.hasAttribute('data-reset'))return updateLab(el.closest('[data-lab]'),true)
 if(el.dataset.jump){
  document.getElementById(el.dataset.jump)?.scrollIntoView({block:'start'})
  return
 }
 const fig=el.closest('[data-figure]'),id=fig.dataset.figure
 if(el.hasAttribute('data-enlarge')){
  modal.classList.add('expanded')
  modal.innerHTML=diagram(id,Number(fig.dataset.index),true)
  modal.showModal()
  followFigure(document.getElementById('enlarged'))
  return
 }
 const big=fig.id==='enlarged'
 const keyFocus=e.detail===0
 const buttonIndex=Array.from(fig.querySelectorAll('button[data-frame]')).indexOf(el)
 fig.outerHTML=diagram(id,+el.dataset.frame,big)
 const next=document.getElementById(big?'enlarged':'structure')
 followFigure(next)
 if(keyFocus)next.querySelectorAll('button[data-frame]')[buttonIndex]?.focus({preventScroll:true})
})
function enableNotes(){
 $('#modal').addEventListener('close',()=>$('#modal').classList.remove('expanded'))
}

const modal=$('#modal')
document.addEventListener('click',e=>{if(e.target.closest('[data-do="close"]'))modal.close()})
enableNotes()
}

// coding-practice counterpart loader (managed by learning/link_code.py)
(() => {
  // study.js is also required by the offline Node lecture renderer.
  if (typeof document === 'undefined') return;
  const script = document.createElement('script');
  script.src = new URL('../code-links.js?v=d2a483e0d835b05f', document.currentScript.src).href;
  document.head.append(script);
})();
