'use strict'
// Run with node --test learning/test_research_labs.js.
const test = require('node:test')
const assert = require('node:assert/strict')
const {density, bands, rewriteView, panel} = require('./llm-interview/_assets/deep-dives/research-labs.js')
const close = (v,x,eps=1e-9) => assert.ok(Math.abs(v-x)<eps, `${v} differs from ${x}`)

test('DARS includes the sample itself, then normalizes by population sigma', () => {
  const y = [0,0,1,3], r = [1,1,1,1]
  const out = density(y,r,1)
  close(out.rho[2],1+2*Math.exp(-0.5)+Math.exp(-2))
  close(out.mu,.5134,.0001)
  close(out.a[2],-.4314,.0001)
  close(density(y,r,.5).a[2],.4703,.0001)
  for (const h of [.25,.5,1,2,3]) {
    const {a} = density([0,0,0,3],r,h)
    close(a[3],Math.sqrt(3))
    a.slice(0,3).forEach(x=>close(x,-1/Math.sqrt(3)))
  }
  assert.deepEqual(density(y,[0,0,0,0],1).a,[0,0,0,0])
  assert.deepEqual(density([0,0,0,0],r,1).a,[0,0,0,0])
  close(density([0,0,0,3],[1,1,1,0],1).a[3],-Math.sqrt(3))
})

test('Online curriculum uses overlapping bands and charges for all draws', () => {
  const v = bands(.25)
  close(v[0].chance,1-.25**8-.75**8)
  close(v[3].chance,.317230224609375)
  close(v[4].chance,.605621337890625)
  assert.deepEqual(v.slice(1).map(t=>Math.round(t.draws)),[29323,7053,2522,1321,1018])
  for (const p of [0,1]) assert.ok(bands(p).every(t=>t.draws===null && t.chance===0))
  for (let i=1;i<100;i++) {
    const p=i/100, lines=bands(p)
    close(lines[1].chance,bands(1-p)[5].chance)
    assert.ok(lines.every(t=>t.chance<=lines[0].chance+1e-9))
  }
})

test('ArtRL separates the signal from admission of a new task', () => {
  for (let wins=0;wins<=12;wins++) for (const reference of [true,false]) for (const blank of [true,false]) {
    const view = rewriteView({wins,reference,blank})
    const mixed = wins>0 && wins<12
    assert.equal(view.includes('发布 v2'),!mixed && reference && !blank)
    assert.equal(view.includes('关闭待处理信号'),mixed)
    assert.equal(view.includes('提高难度'),wins===12)
    assert.equal(view.includes('降难'),wins===0)
    assert.doesNotMatch(view,/NaN|undefined|Infinity/)
  }
})

test('Each default result is printable and isolated from the chapter controls', () => {
  for (const key of ['density','curriculum','rewrite']) {
    const view = panel(key,'示例','example.html#lab-'+key)
    assert.match(view,/class="lab-state"[^>]*><div>/)
    assert.doesNotMatch(view,/data-lab=|NaN|undefined|Infinity/)
  }
})
