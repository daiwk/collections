window.labsByChapter={}; window.addLabs=x=>Object.assign(window.labsByChapter,x);
// All seven experiments use deterministic toy inputs so that each result is reproducible by hand.
;(() => {
  const blue = '#245ae0', ink = '#142f66', muted = '#53698c', pale = '#e8f0ff'
  const range = n => Array.from({length:n}, (_,i) => i)
  const svg = (title, h, body) => `<svg role="img" aria-label="${title}" viewBox="0 0 520 ${h}" width="100%" style="display:block;max-width:720px;margin:12px auto;font-family:inherit">
    <title>${title}</title>${body}</svg>`
  const label = (x,y,txt,fill=muted,anchor='middle',size=15) =>
    `<text x="${x}" y="${y}" font-size="${size}" fill="${fill}" text-anchor="${anchor}">${txt}</text>`
  const line = (x1,y1,x2,y2,stroke='#c7d7f7',w=1,dash='') =>
    `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${w}" stroke-dasharray="${dash || 'none'}"/>`
  const rect = (x,y,w,h,fill,r=4) =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" rx="${r}"/>`
  const dot = (x,y,fill,r=4) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`
  const curve = (points,color,w=2.8) =>
    `<polyline points="${points.map(p=>p.join(',')).join(' ')}" fill="none" stroke="${color}" stroke-width="${w}" stroke-linejoin="round"/>`

  window.addLabs({
    b1:{
      title:'缓存前缀以后，因果掩码该从哪一列开始？',
      intro:'每个新查询都偏好第 0 列。改变缓存长度，观察真实可见范围、概率和错误掩码漏掉的位置。格内数字是百分比。',
      inputs:[['已缓存的位置数 C',0,5,1,3],['新查询数 T',1,5,1,3],['第 0 列的缩放后分数',0,4,0.5,1.5]],
      render:([c,t,s])=>{
        const width = Math.min(68,448/(c+t)), x = j => 57+width*j
        const p = i => Math.exp(s)/(Math.exp(s)+c+i)
        let body = label(12,24,'Q / K',muted,'start',14)
        for (const j of range(c+t)) body+=label(x(j)+width/2,24,j,c>j?ink:blue)
        for (const i of range(t)) {
          const y=36+i*37
          body+=label(28,y+22,c+i,blue)
          for (const j of range(c+t)) {
            const seen = j<=i+c
            const prob = j===0 ? p(i) : 1/(Math.exp(s)+c+i)
            const col = prob>0.48 ? blue : prob>0.2 ? '#a6c1fb' : '#d4e3ff'
            body+=rect(x(j)+2,y,width-4,33,seen?col:'#f1f4f9')+
              label(x(j)+width/2,y+22,seen?(100*prob).toFixed(1):'×',!seen?'#9ba8bf':prob>0.48?'#fff':ink)
          }
        }
        if(c) body+=line(x(c),30,x(c),t*37+38,ink,1.4,'4 4')
        const actual=c*t+t*(t+1)/2
        return svg('行是查询的真实位置，列是键位置。蓝色可见，灰色屏蔽。',t*37+44,body)+
          `<p>每行只看当前位置及过去，其他可见列的分数为 0。${c?'虚线左侧是缓存。':''}首行能读 <strong>${c+1} 个键</strong>，第 0 列获得 ${(p(0)*100).toFixed(2)}% 的权重。</p>
          <p>正确掩码共放行 <strong>${actual}</strong> 对。直接在新矩阵左上角取下三角会放行 ${t*(t+1)/2} 对，${c?'漏掉 '+c*t+' 对。':'无缓存时恰好正确。'} 数值独立四舍五入。</p>`
      }
    },
    b2:{
      title:'把两个位置一起向右移动',
      intro:'固定内容向量 Q=K=(1,0)，旋转维度 8，基数 10000。比较原位置与平移后的向量。改变通道对，观察同一距离产生的相位差。',
      inputs:[['查询相对键晚多少步',0,32,1,3],['一起右移的步数',0,64,1,7],['通道对编号 i',0,3,1,0]],
      render:([gap,shift,i])=>{
        const omega=10000**(-2*i/8)
        function plane(cx,n,title) {
          const cy=110, radius=73
          let body = label(cx,20,title,ink)+
            `<circle cx="${cx}" cy="${cy}" r="${radius}" stroke="#d3e1fc" fill="#f7faff"/>`+
            line(cx-85,cy,cx+85,cy)+line(cx,cy-85,cx,cy+85)
          for (const [pos,color,weight] of [[n,ink,5],[n+gap,blue,2.5]]) {
            const a=pos*omega, x=cx+radius*Math.cos(a), y=cy-radius*Math.sin(a)
            body+=line(cx,cy,x,y,color,weight)+dot(x,y,color,weight+1.5)
          }
          return body+label(cx-10,211,'K 在 '+n,ink,'end')+label(cx+10,211,'Q 在 '+(n+gap),blue,'start')
        }
        const score=Math.cos(gap*omega)
        return svg('两个单位向量同步旋转后内积保持不变',224,plane(130,0,'平移前')+plane(390,shift,'平移后'))+
          `<p>每步旋转 <strong>${omega.toFixed(3)} 弧度</strong>，两图的夹角对应同一相位差 ${(gap*omega).toFixed(3)} 弧度。内积都是 <strong>${score.toFixed(5)}</strong>。两条线接近重合时，改动距离或切到低编号的通道对。</p>
          <p>试把通道对编号调为 0，逐步拉开距离。内积会来回振荡。仅凭这一对通道，不能把分数大小当成距离顺序。</p>`
      }
    },
    b3:{
      title:'同样的训练预算，多放参数还是多读数据？',
      intro:'用一条教学用的损失曲线寻找最小值。预算单位为 6×10²⁰ FLOPs，参数和数据都以十亿为单位。拟合系数仅为演示，不用于预测真实模型。',
      inputs:[['预算倍数 C',1,8,1,2],['参数量 N（十亿）',0.5,12,0.25,2],['模型项系数 A',0.5,3,0.25,1]],
      render:([c,n,a])=>{
        // E + A/sqrt(N) + 10/sqrt(D) with N*D = 100*C.
        const data=x=>100*c/x, loss=x=>1+a/Math.sqrt(x)+10/Math.sqrt(data(x))
        const best=a*Math.sqrt(c), floor=loss(best), top=Math.max(loss(0.5),loss(12))
        const X=x=>53+435*(x-0.5)/11.5, Y=y=>159-122*(y-floor)/(top-floor)
        let body=label(8,18,'拟合损失',muted,'start')+line(53,26,53,174)+line(53,174,490,174)
        for (const x of [0.5,3,6,9,12]) body+=label(X(x),195,x)
        body+=label(265,219,'参数量 N（十亿）')+label(45,42,top.toFixed(2),muted,'end',13)+label(45,164,floor.toFixed(2),muted,'end',13)
        body+=curve(range(231).map(i=>{const x=.5+i*.05;return [X(x),Y(loss(x))]}),blue)
        for(const [x,color,r] of [[best,ink,7],[n,'#679eff',4.5]]) body+=line(X(x),Y(loss(x)),X(x),174,color,1.5,'3 3')+dot(X(x),Y(loss(x)),color,r)
        return labMath(String.raw`D=100C/N,\quad \widehat L=1+\frac{A}{\sqrt{N}}+\frac{10}{\sqrt{D}}`)+
          svg('固定预算下参数量与拟合损失关系',225,body)+
          `<p>浅蓝点用 ${n.toFixed(2)}B 参数读 <strong>${data(n).toFixed(2)}B token</strong>，拟合损失为 ${loss(n).toFixed(3)}。深蓝点对应连续最优解 N = A√C ≈ <strong>${best.toFixed(2)}B</strong>，损失为 ${floor.toFixed(3)}。</p>
          <p>试把预算从 1 调到 4。这里两个幂指数相同，所以最优参数量和数据量都翻倍。滑块按离散步长移动，可能无法恰好落在最低点。</p>`
      }
    },
    b4:{
      title:'相同初始梯度，第一步竟能走向相反方向',
      intro:'固定初始参数 2，Adam 的两个矩从零开始，ε=10⁻⁸。比较把 λθ 加进梯度与直接衰减权重。扫描梯度时留意穿过零点的变化。',
      inputs:[['任务梯度 g',-0.5,0.5,0.01,-0.1],['权重衰减 λ',0,0.25,0.01,0.1],['学习率 η',0.01,0.2,0.01,0.05]],
      render:([g,decay,lr])=>{
        const unit=x=>x/(Math.abs(x)+1e-8)
        const joint=Number((g+2*decay).toFixed(8))
        const l2=-lr*unit(joint), dw=-lr*(unit(g)+2*decay)
        let body=label(148,20,'参数减小')+label(406,20,'参数增大')+line(278,28,278,138,ink,1.4)
        for(const [name,y,v,color] of [['Adam + L2',51,l2,ink],['AdamW',107,dw,blue]]){
          const w=v*600
          body+=label(6,y+5,name,color,'start',14)+rect(278+Math.min(0,w),y-10,Math.abs(w),20,color)+dot(278+w,y,color,3)
        }
        body+=label(98,153,'−0.30')+label(278,153,'0')+label(458,153,'+0.30')
        return svg('相对于初始参数的有符号更新量',165,body)+
          `<p>Adam + L2 把 <strong>${joint.toFixed(3)}</strong> 送入矩估计，更新后 θ = <strong>${(2+l2).toFixed(5)}</strong>。AdamW 对任务梯度单独归一化，再减去 ${(lr*decay*2).toFixed(5)}，得到 θ = <strong>${(2+dw).toFixed(5)}</strong>。</p>
          <p>${l2*dw<0?'两种更新方向相反。':'试选 λ = 0.1、任务梯度 = −0.1。'} 首步偏差校正后，归一化更新是 x/(|x|+ε)。以后矩里已有历史，不宜照搬首步结论。</p>`
      }
    },
    b5:{
      title:'把权重、梯度和优化器状态逐项切开',
      intro:'沿数据并行组均匀切分。只计算常驻状态，单位用十进制 GB。每参数包括 BF16 权重与梯度各 2 字节、FP32 主权重和两个矩共 12 字节。',
      inputs:[['模型参数量（十亿）',1,32,1,7],['数据并行卡数',1,16,1,8],['每卡容量（GB）',8,128,4,24]],
      render:([n,p,cap])=>{
        const rows=[['普通 DP',2,2,12],['ZeRO-1',2,2,12/p],['ZeRO-2',2,2/p,12/p],['ZeRO-3',2/p,2/p,12/p]]
        const colors=[ink,blue,'#95b8ff'], start=84, unit=334/Math.max(n*16,cap)
        let body=''
        for(const [i,name] of ['权重','梯度','主权重与矩'].entries()) {
          const x=22+i*144
          body+=rect(x,7,14,14,colors[i],2)+label(x+21,20,name,muted,'start')
        }
        for(const [i,[name,...parts]] of rows.entries()){
          const y=41+i*40
          body+=label(4,y+18,name,ink,'start')
          let x=start, total=0
          for(const [j,bytes] of parts.entries()){
            const gb=bytes*n
            body+=rect(x,y,gb*unit,25,colors[j],0)
            x+=gb*unit
            total+=gb
          }
          body+=label(511,y+18,total.toFixed(2)+' GB',total<=cap?blue:ink,'end',14)
        }
        const limit=start+cap*unit
        body+=line(limit,31,limit,196,'#fff',4)+line(limit,31,limit,196,ink,1.75,'4 3')+
          label(Math.max(80,limit),215,'容量 '+cap+' GB',ink)
        const spare=cap-n*16/p
        return svg('各方案每卡常驻显存与容量线',225,body)+
          `<p>ZeRO-3 把三项都分成 ${p} 份，每卡 <strong>${(n*16/p).toFixed(2)} GB</strong>。${spare>0?'账面还剩 '+spare.toFixed(2)+' GB，须再扣掉激活、临时收集的参数、通信桶与碎片。':spare<0?'仅常驻状态就超过容量 '+(-spare).toFixed(2)+' GB。':'已占满整张卡，没有给激活留空间。'}</p>
          <p>把卡数调成 1，各条应该等长。增加卡数时观察哪几段保持不动，这些仍然在每卡完整复制。</p>`
      }
    },
    b6:{
      title:'总容量足够，为什么仍有专家溢出？',
      intro:'128 个 token 路由到 8 个专家。第一个专家收下指定数量，其余分配尽量均匀。虚线为单专家容量，深色部分表示超过容量的分配。',
      inputs:[['每个 token 选几个专家 k',1,4,1,2],['专家 1 收到的分配数',0,128,1,88],['容量系数',1,2,0.05,1.25]],
      render:([k,first,factor])=>{
        const total=128*k, rest=total-first
        const loads=[first,...range(7).map(i=>Math.floor(rest/7)+(i<rest%7?1:0))]
        const cap=Math.ceil(factor*total/8-1e-10)
        const excess=loads.reduce((s,x)=>s+Math.max(0,x-cap),0)
        const peak=Math.max(...loads), base=177, unit=1.12
        let body=''
        for(const [i,load] of loads.entries()){
          const x=47+i*57, kept=Math.min(cap,load)
          body+=rect(x,base-unit*kept,34,unit*kept,'#8fb6ff',0)+
            rect(x,base-unit*load,34,unit*(load-kept),ink,0)+label(x+17,base+19,'E'+(i+1))+
            label(x+17,base+41,load,ink)
        }
        const y=base-unit*cap
        body+=line(35,base,498,base)+line(35,y,498,y,blue,1.8,'4 3')+label(31,y+5,cap,blue,'end',13)
        return svg('八个专家的分配数与单专家容量',226,body)+
          `<p>共 ${total} 份，均值 ${total/8}，单专家容量 <strong>${cap}</strong>。总容量 ${cap*8} 份，仍有 <strong>${excess} 份分配溢出</strong>。最忙专家的工作量为平均值的 ${(8*peak/total).toFixed(2)} 倍。</p>
          <p>${excess?'这些分配可以丢弃、改派，或允许动态增容。':'当前没有溢出，也要留意最慢专家的等待时间。'} 一个 token 可被分到多个专家，溢出份数不等于被丢弃的 token 数。</p>`
      }
    },
    b7:{
      title:'同样的缓存预算，能同时服务多少条历史？',
      intro:'32 层，32 个查询头，头维 128，均按 BF16 缓存。改变在途请求和上下文长度，对比三种键值共享方案与一组假设的 MLA 配置。',
      inputs:[['每条历史长度（1024 token 为单位）',1,64,1,8],['同时在途的请求数',1,64,1,8],['可用于 KV 的预算（GiB）',1,96,1,24]],
      render:([length,batch,budget])=>{
        const types=[['MHA · 32 组',2*32*128],['GQA · 8 组',2*8*128],['MQA · 1 组',2*128],['MLA · 512+64',512+64]]
        const usage=types.map(([name,count])=>{
          const one=count*2*32*length*1024/2**30
          return {name,one,all:one*batch,limit:Math.floor(budget/one)}
        })
        const rows=usage.map(({name,one,all,limit})=>
          `<tr><td>${name}</td><td>${one.toFixed(4)}</td><td>${all.toFixed(3)}</td><td>${limit}</td></tr>`).join('')
        const feasible=usage.filter(x=>x.all<=budget)
        return labBars(usage.map(x=>[x.name,x.all]),3)+
          `<p>每条 ${length*1024} 个位置。图中为合计 KV 占用，表内容量单位均为 GiB。最后一列是只受 KV 预算限制的最大整数请求数。</p>
          <table><thead><tr><th>配置</th><th>单条</th><th>合计</th><th>上限</th></tr></thead><tbody>${rows}</tbody></table>
          <p>按 <strong>${budget} GiB</strong> 预算，${feasible.length?'能容纳当前请求量的方案有 '+feasible.map(x=>x.name.split(' ')[0]).join('、'):'四种配置都放不下当前请求量'}。MLA 存一份 512 维潜向量和 64 维位置键，不能再额外乘 2 份键值。</p>
          <p>假设没有并行复制、前缀共享、滑窗、分页碎片或输出增长。这里只比较缓存量，不推断不同架构的质量与速度。</p>`
      }
    }
  })
})()

;
// Numeric teaching examples. Only the lab registry is shared with the rest of the site.
(() => {
  const fmt = (x, n = 2) => (Math.abs(x) < 0.5 * 10 ** -n ? 0 : x).toFixed(n);
  const pct = (x, n = 1) => fmt(x * 100, n) + '%';
  const table = (labels, rows) =>
    '<table><thead><tr>' + labels.map(t => '<th>' + t + '</th>').join('') +
    '</tr></thead><tbody>' + rows.map(row => '<tr>' + row.map(t => '<td>' + t + '</td>').join('') +
    '</tr>').join('') + '</tbody></table>';

  // A dashed comparison curve and a solid primary curve. Keep the current value visible on both.
  function chart({axis, domain, range, x, curves, samples = 160, formatY = x => fmt(x, 1)}) {
    const [lo, hi] = domain, [low, high] = range;
    const X = t => 57 + 395 * (t - lo) / (hi - lo);
    const Y = y => 158 - 135 * (y - low) / (high - low);
    const colors = ['var(--orange)', 'var(--blue)'];
    const grid = [low, (low + high) / 2, high].map(y => `
      <path d="M57 ${Y(y)} H452" stroke="var(--line)"/>
      <text x="50" y="${Y(y) + 4}" text-anchor="end">${formatY(y)}</text>`).join('');
    const ticks = [lo, (lo + hi) / 2, hi].map(t => `
      <text x="${X(t)}" y="179" text-anchor="middle">${Number(fmt(t))}</text>`).join('');
    const lines = curves.map(([name, fn], i) => {
      const pts = Array.from({length:samples+1}, (_, j) => {
        const t = lo + j * (hi - lo) / samples;
        return fmt(X(t)) + ',' + fmt(Y(fn(t)));
      });
      return `<polyline fill="none" stroke="${colors[i]}" stroke-width="${i ? 3 : 2.5}"
        ${i ? '' : 'stroke-dasharray="6 5"'} points="${pts.join(' ')}"/>
        <circle cx="${X(x)}" cy="${Y(fn(x))}" r="${i ? 4 : 6}" fill="${colors[i]}" stroke="white"/>
        <text x="${58 + 207 * i}" y="15" fill="${colors[i]}">${i ? '实线' : '虚线'} · ${name}</text>`;
    }).join('');
    return `<svg viewBox="0 0 478 207" role="img" aria-label="${axis}与${curves.map(c => c[0]).join('、')}的关系"
      style="width:100%;height:auto;display:block;max-width:640px;margin:10px auto;font-size:13px;fill:var(--muted)">
      ${grid}${ticks}<path d="M${X(x)} 23 V158" stroke="var(--muted)" stroke-dasharray="2 3"/>
      ${lines}<text x="254" y="201" text-anchor="middle">${axis}</text></svg>`;
  }

  window.addLabs({
    p1: {
      title: '同一批回答，换个分母会怎样',
      intro: '把两条回答分别放在两张卡上。短回答固定为 10 个有效词元，调整长回答长度和两条回答的平均损失。观察每张卡先取均值再做平均，会给哪条回答更大影响。',
      inputs: [
        ['长回答的有效词元数', 10, 500, 10, 100],
        ['短回答每词平均损失', 0, 4, 0.1, 2],
        ['长回答每词平均损失', 0, 4, 0.1, 0.2]
      ],
      render([n, a, b]) {
        const token = (10 * a + n * b) / (10 + n);
        const answer = (a + b) / 2;
        const weight = n / (10 + n);
        return `<p>按词元平均得到 <strong>${fmt(token, 4)}</strong>，按回答平均得到 <strong>${fmt(answer, 4)}</strong>。</p>` +
          labMath(String.raw`L_{\rm token}=\frac{10\times ${fmt(a,1)}+${n}\times ${fmt(b,1)}}{${10+n}}`) +
          chart({
            axis: '长回答的有效词元数', domain:[10, 500], range:[0, Math.max(a, b, 0.2)], x:n, formatY:y=>fmt(y,2),
            curves:[['按回答平均', () => answer], ['按词元平均', t => (10*a+t*b)/(10+t)]]
          }) +
          table(['平均方式','短回答权重','长回答权重'], [
            ['全批有效词元',pct(1-weight),pct(weight)],
            ['各卡先取均值','50.0%','50.0%']
          ]) +
          `<p>${n === 10 ? '两条一样长，逐词与逐条平均完全相同。' : a === b ?
            '两个损失恰好相等，但梯度方向可能不同，两种平均的权重依然有区别。' :
            '长回答的平均损失' + (b > a ? '更高' : '更低') + '，逐词平均的结果更靠近它。'}
          权重只反映归约系数，不能据此判断梯度范数。把长回答长度调回 10，检查两条曲线的交点。</p>`;
      }
    },
    p2: {
      title: '多采几个候选，为什么反而选得更差',
      intro: '假设候选独立，评分器把一类错误答案排在所有正确答案之前。其余候选中正确答案总能胜过普通错答。改变采样预算，分清“候选里有正确答案”和“最高分答案正确”。',
      inputs: [
        ['每题采样数 N', 1, 65, 1, 16],
        ['单条触发虚高分错误的概率（%）', 0, 20, 0.5, 3],
        ['未触发时答对的条件概率（%）', 0, 100, 1, 20]
      ],
      render([n, error, success]) {
        const p = error/100, q = success/100;
        const cover = k => 1 - (1 - (1-p)*q)**k;
        const picked = k => (1-p)**k * (1-(1-q)**k);
        let best = 1;
        for (let i = 2; i <= 65; i++) if (picked(i) > picked(best)) best = i;
        const optimal = q === 0 ? '没有正确候选，扩大采样无效。' :
          p === 0 ? '没有虚高分错答，两条曲线重合。' :
          `在 1 到 65 次内，选后成功率最高的采样数为 <strong>${best}</strong>，约 ${pct(picked(best),2)}。`;
        return `<p>候选覆盖率为 <strong>${pct(cover(n),2)}</strong>，选后成功率为 <strong>${pct(picked(n),2)}</strong>。</p>` +
          chart({
            axis:'候选数量 N', domain:[1,65], range:[0,1], x:n, samples:64,
            curves:[['候选中至少一条正确',cover],['最高分答案正确',picked]], formatY:y=>pct(y,0)
          }) +
          labMath(String.raw`P_{\rm pick}=(1-p)^N[1-(1-q)^N]`) +
          `<p>p 是虚高分错误的概率，q 是避开这类错误后答对的概率。本次至少遇到一次虚高分错答的概率为 ${pct(1-(1-p)**n,2)}。在本实验的极端评分规则下，只要遇到就会选错。</p>
          <p>${optimal} 真实裁判未必总把错误置顶，因此需要独立标注核验高分候选的正确率。</p>`;
      }
    },
    p3: {
      title: '负优势时，究竟截掉哪边',
      intro: '固定旧动作概率为 0.4，拖动概率比与优势。先观察负优势在右侧的斜率，再把优势调成正数。图中画的是要最大化的单动作目标。',
      inputs: [
        ['新旧动作概率比 ρ', 0.05, 1.95, 0.05, 1.4],
        ['动作优势 A', -3, 3, 0.25, -2],
        ['裁剪宽度 ε', 0.05, 0.5, 0.05, 0.2]
      ],
      render([ratio, a, eps]) {
        const left = 1 - eps, right = 1 + eps;
        const raw = r => r * a;
        const bounded = r => Math.max(left,Math.min(right,r)) * a;
        const clipped = r => Math.min(raw(r),bounded(r));
        const limit = a > 0 ? right : left;
        const flat = a > 0 ? ratio > limit : ratio < limit;
        const why = a === 0 ? '优势为零，整个目标恒为零。' :
          Math.abs(ratio-limit) < 1e-8 ? '当前位于折点，左右导数不同。' :
          flat ? '当前进入平台区，继续沿有利方向改变比值也没有额外收益，局部斜率为零。' :
          `当前保留原项，对概率比的斜率为 ${fmt(a)}。即使比值出界，只要变化方向损害目标，仍会保留纠正梯度。`;
        return `<p>新动作概率为 ${fmt(0.4*ratio,3)}，裁剪区间为 [${fmt(left)}, ${fmt(right)}]。实际目标为 <strong>${fmt(clipped(ratio),3)}</strong>。</p>` +
          chart({
            axis:'概率比 ρ',domain:[0,2],range:a === 0 ? [-1,1] : [Math.min(0,2*a),Math.max(0,2*a)],formatY:y=>fmt(y,2),
            x:ratio, curves:[['原始目标 ρA',raw],['PPO 取较小项',clipped]]
          }) +
          labMath(String.raw`C=\min\left(${fmt(raw(ratio),4)},\,${fmt(bounded(ratio),4)}\right)`) +
          `<p>${why} 换成最小化损失时取相反数。本图只看一个动作，没有加入价值损失或参考模型约束。</p>`;
      }
    },
    p4: {
      title: '胜者更难生成，偏好损失还能下降吗',
      intro: '固定参考模型对两条回答的序列 logprob 均为 −9。先把当前策略调成胜者 −8、负者 −10，再换成 −9、−13。两种情况下，分别看绝对概率和相对差距。',
      inputs: [
        ['策略对胜者的 logprob', -14, -4, 0.5, -8],
        ['策略对负者的 logprob', -14, -4, 0.5, -10],
        ['偏好系数 β', 0.1, 2, 0.1, 0.5]
      ],
      render([w,l,beta]) {
        const d = (w+9)-(l+9);
        const prob = (x,b) => 1/(1+Math.exp(-b*x));
        const p = prob(d,beta);
        const loss = Math.log1p(Math.exp(-beta*d));
        const grad = -beta/(1+Math.exp(beta*d));
        const hint = w < -9 && d > 0 ?
          '胜者本身相对参考变得更难生成，但负者下降得更多，偏好损失依然低于 log 2。' :
          d === 0 ? '两条回答相对参考发生同样变化，偏好概率为一半，与 β 无关。' :
          '两条 logprob 同时平移相同距离，分差不变。把 β 调大，观察正负分差下梯度的变化。';
        return `<p>分差 Δ 为 <strong>${fmt(d,1)}</strong>，偏好概率为 <strong>${pct(p,3)}</strong>，DPO 损失为 <strong>${loss.toPrecision(5)}</strong>。</p>` +
          chart({
            axis:'策略与参考的偏好分差 Δ',domain:[-10,10],range:[0,1],x:d,
            curves:[['β = 1',t=>prob(t,1)],['当前 β = '+fmt(beta,1),t=>prob(t,beta)]],formatY:y=>pct(y,0)
          }) +
          table(['序列','相对参考的 logprob 变化','概率倍数'],[
            ['胜者',fmt(w+9,1),Math.exp(w+9).toPrecision(4)],
            ['负者',fmt(l+9,1),Math.exp(l+9).toPrecision(4)]
          ]) +
          labMath(String.raw`\frac{\partial L}{\partial\Delta}=-\beta\sigma(-\beta\Delta)`) +
          `<p>当前分差梯度为 ${grad.toPrecision(4)}。${hint} 图中的偏好概率描述成对比较，不能直接当作胜者这条文字被生成的概率。</p>`;
      }
    },
    p5: {
      title: '把长错答拉到 100 个词元，谁的梯度会变小',
      intro: '同一题固定生成四条，第一条较短，后三条等长。按编号从前往后判对，其余判错。比较三种实现每个位置获得的系数，先固定正确数为 1，再试全对或全错。',
      inputs: [
        ['第一条回答的词元数', 5, 30, 5, 10],
        ['其余每条回答的词元数', 30, 100, 5, 60],
        ['四条中的正确数', 0, 4, 1, 1]
      ],
      render([short,long,c]) {
        const mean = c/4, std = Math.sqrt(mean*(1-mean)), total = short+3*long;
        const items = [short,long,long,long].map((len,i)=>{
          const reward = +(i<c);
          const delta = reward-mean;
          const a = std ? delta/std : 0;
          return {len,reward,a,grpo:a/(4*len),dapo:a/total,dr:delta/(4*100)};
        });
        const values = items.map((row,i)=>[
          '#' + (i+1) + ' · ' + row.len + ' 词',
          row.reward,fmt(row.a,3),fmt(row.grpo,5),fmt(row.dapo,5),fmt(row.dr,5)
        ]);
        const first = items[0], last = items[3];
        const reason = !std ?
          '组内标准差为零，约定所有结果优势置零。DAPO 的动态采样会跳过这种组。若另有 KL 正则，仍可能出现正则梯度。' :
          `单看长度归约，第一条每个词的系数是第四条的 ${fmt(long/short)} 倍。还要乘对应的优势，才能得到上表的有符号系数。`;
        return `<p>结果均值 <strong>${fmt(mean)}</strong>，总体标准差 <strong>${fmt(std,4)}</strong>，有效词元总数 <strong>${total}</strong>。</p>` +
          table(['回答','奖励','优势','GRPO','DAPO','Dr. GRPO'],values) +
          `<p>后三列为未裁剪时，单个位置对概率比的目标导数。GRPO 每条先除以自身长度再除以 4，DAPO 除以全组有效词元数，Dr. GRPO 用未标准化的奖励差除以固定的 4 × 100。</p>` +
          (std ? labBars([
            ['GRPO · 第 1 条',Math.abs(first.grpo)],['GRPO · 第 4 条',Math.abs(last.grpo)],
            ['DAPO · 第 1 条',Math.abs(first.dapo)],['DAPO · 第 4 条',Math.abs(last.dapo)]
          ],5) : '') +
          `<p>${std ? '图中比较绝对值。' : ''}${reason} 这里只看策略项，忽略小常数和正则项。真实参数梯度还取决于各位置的概率导数。</p>`;
      }
    },
    p6: {
      title: '总概率比回到 1，就能排除训推错位吗',
      intro: '固定相同前缀、同一个被采动作。第一张表来自生成引擎，第二张来自训练引擎的旧权重回放，第三张来自当前训练权重。把第一个和第三个数调成相等，再移动中间的值。',
      inputs: [
        ['采样端 μᵥ（%）', 1, 90, 0.5, 20],
        ['同权重训练端 pᵥ（%）', 1, 90, 0.5, 22],
        ['当前训练端 pᵤ（%）', 1, 90, 0.5, 27.5]
      ],
      render([sample,old,current]) {
        const engine = old/sample;
        const lag = current/old;
        const total = current/sample;
        const counter = (old-sample)*(current-old)<0;
        const what = engine === 1 && lag === 1 ? '三端在这个动作上完全一致。仍需检查其他前缀和低概率动作。' :
          counter ? '两项变化方向相反，部分或完全抵消。总概率比接近 1 仍可能掩盖明显差异。' :
          engine === 1 ? '固定旧权重时两端一致，当前偏差随权重版本产生。优先检查版本年龄与同步间隔。' :
          lag === 1 ? '训练端两次概率相同。先检查采样温度、截断支持集和同权重回放，不要先归因于队列过长。' :
          '两项变化同向叠加。先对齐同权重下的计算与采样规则，再单独比较不同版本。';
        return `<p>同权重比值 <strong>${fmt(engine,4)}</strong> × 版本比值 <strong>${fmt(lag,4)}</strong>，得到总比值 <strong>${fmt(total,4)}</strong>。</p>` +
          labBars([['生成引擎 · v',sample],['训练回放 · v',old],['当前训练 · u',current]],1) +
          `<p>上图按百分数比较三端的动作概率。相乘的是概率比，对应的对数差应当相加。</p>` +
          labMath(String.raw`\log\frac{p_u}{\mu_v}=\log\frac{p_v}{\mu_v}+\log\frac{p_u}{p_v}`) +
          table(['来源','概率比','自然对数差'],[
            ['同权重差异',fmt(engine,4),fmt(Math.log(engine),5)],
            ['版本变化',fmt(lag,4),fmt(Math.log(lag),5)],
            ['合计',fmt(total,4),fmt(Math.log(total),5)]
          ]) +
          `<p>${what} 这里只检查一个已选动作。没有历史快照或旧训练概率，只能观察总差值，无法唯一恢复两项。</p>`;
      }
    }
  });
})();

;
// 所有实验均为合成场景。公式与口径见同章讲义。
(() => {
  const fmt = n => n.toLocaleString('zh-CN')
  const pct = (r, digits = 1) => (100 * r).toFixed(digits) + '%'
  const table = (heads, rows) => `<table><thead><tr>${heads.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(row => `<tr>${row.map(v => `<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table>`
  const blocks = (segments, label) => {
    // 使用同一坐标系和同一分母。段宽等于该类占比，文字在下面表格中提供。
    let offset = 0
    const rects = segments.map(([name, fraction, color]) => {
      const width = Math.max(0, fraction * 1000)
      const rect = `<rect x="${offset}" y="0" width="${width}" height="26" fill="${color}"><title>${name} · ${pct(fraction)}</title></rect>`
      offset += width
      return rect
    })
    return `<svg viewBox="0 0 1000 26" preserveAspectRatio="none" width="100%" height="22" role="img" aria-label="${label}">${rects.join('')}</svg>`
  }

  window.addLabs({
    a1: {
      title: '让两路检索争夺有限的重排名额',
      intro: '要回答“X7 Pro 拆封能退吗”，假定必须同时查到甲和丙。给型号检索与语义检索设置不同权重，观察重排器实际能看到哪些材料。',
      inputs: [['词项检索权重（%）', 0, 100, 5, 50], ['RRF 平滑常数 c', 0, 80, 1, 10], ['送入重排的篇数 K', 1, 4, 1, 2]],
      render([weight, c, k]) {
        const w = weight / 100
        // 缺席通路贡献 0，名次从 1 开始。同分按原文档顺序处理。
        const docs = [
          ['甲 · 型号分类', 1, 4, true],
          ['乙 · 通用政策', 2, 2, false],
          ['丙 · 启封例外', 3, 1, true],
          ['丁 · 配件说明', 4, 0, false],
          ['戊 · 退款流程', 0, 3, false]
        ]
        const sorted = docs.map(([name, a, b, needed], id) => ({
          name, a, b, needed, id,
          score: (a ? w / (c + a) : 0) + (b ? (1 - w) / (c + b) : 0)
        })).sort((a, b) => Math.abs(a.score - b.score) < 1e-12 ? a.id - b.id : b.score - a.score)
        const hits = sorted.slice(0, k).filter(d => d.needed).length
        const rows = sorted.map(({name, a, b, score}, i) => [
          i < k ? `<strong>${name}</strong>` : name, a || '—', b || '—', score.toFixed(6), i < k ? '入围' : '淘汰'
        ])
        return `<p><strong>证据召回率 ${pct(hits / 2, 0)}</strong>，Hit@${k} = ${Number(hits > 0)}，两条证据${hits === 2 ? '均在候选内' : '尚未集齐'}。</p>
          ${table(['候选', '词项名次', '语义名次', '融合分', '重排'], rows)}
          ${labMath(String.raw`F(d)=\sum_{r:\,d\in L_r}\frac{w_r}{${c}+\mathrm{rank}_r(d)}`)}
          <p>词项权重 ${pct(w, 0)}，语义权重 ${pct(1 - w, 0)}。缺席一路贡献零，同分按甲至戊的顺序决定先后。${hits === 2 ? '下一步考察重排是否仍保留两条材料。试试把 K 减一。' : '重排无法找回未入围的证据。先保持 K 不变调权重，再观察扩大 K 的效果。'}</p>
          <p>将两路权重各设 50%、K 设为 2，比较 c 取 0 与 60 时的第二名。增大 c 会缩小同一路不同名次的相对差距。</p>`
      }
    },
    a2: {
      title: '同一窗口，为什么删掉一段反而能答全',
      intro: '本题需要期限、启封例外、适用版本三类证据。保持检索名次不动，比较按名次装入与先去掉重复段。所有数字都是 token 数，只有完整段能入选。',
      inputs: [['可用证据预算', 180, 750, 10, 450], ['重复 FAQ 长度', 30, 240, 10, 150], ['例外条款长度', 60, 260, 10, 140]],
      render([budget, duplicate, exception]) {
        // name, evidence type, size, color
        const docs = [
          ['期限', 0, 180, '#245ae0'], ['重复 FAQ', 0, duplicate, '#aec5fa'],
          ['例外', 1, exception, '#497dec'], ['版本', 2, 100, '#7ca7fc']
        ]
        const pack = dedup => {
          let used = 0
          const seen = new Set(), selected = []
          for (const [name, type, length, color] of docs) {
            if ((dedup && seen.has(type)) || used + length > budget) continue
            selected.push([name, length, color])
            seen.add(type)
            used += length
          }
          const label = dedup ? '先去重复' : '按名次装入'
          const segments = [...selected.map(([name, len, color]) => [name, len / budget, color]), ['剩余', (budget - used) / budget, '#e9effb']]
          const missing = ['期限', '例外', '版本'].filter((_, i) => !seen.has(i))
          const description = selected.map(([name, len]) => name + ' ' + len).join(' ＋ ')
          return `<p><strong>${label} · ${seen.size}/3 类</strong>　${used}/${budget} token</p>
            ${blocks(segments, label + '，' + description)}
            <p>${description}，剩余 ${budget - used}。${missing.length ? '还缺' + missing.join('、') + '。' : '已集齐必要证据。'}</p>`
        }
        const minBudget = Math.min(180, duplicate) + exception + 100
        return `<p>检索顺序为期限 180、重复 FAQ ${duplicate}、例外 ${exception}、版本 100。放不下就跳过，继续检查下一段。浅灰色为空余空间。</p>
          ${pack(false)}${pack(true)}
          <p>若能在两份等价期限材料中选较短一份，集齐三类最少要 <strong>${minBudget} token</strong>。${budget < minBudget ? '当前预算没有完整解，需要压缩材料或扩大窗口。' : budget < 280 + exception ? '此时有完整解，但贪心保留第一份期限材料会错失它。' : '试着改变重复段的长度，观察两条路径何时出现差异。'}</p>
          <p>这里假定 FAQ 与期限完全等价。线上应核实条款版本和适用条件，再决定能否去重。材料齐全也不保证模型会正确使用。</p>`
      }
    },
    a3: {
      title: '一个任务连跑五次，稳定性还剩多少',
      intro: '一次任务依次经过选对工具、填对参数、执行成功。后两项都是到达相应步骤后的条件成功率。先定位单次失败最集中的环节，再比较“至少一次成功”和“每次都成功”。',
      inputs: [['选对工具（%）', 0, 100, 1, 90], ['参数正确（%）', 0, 100, 1, 95], ['执行成功（%）', 0, 100, 1, 94], ['独立重置次数 k', 1, 10, 1, 5]],
      render([a, b, c, k]) {
        const tool = a / 100, args = tool * b / 100, p = args * c / 100
        const least = 1 - (1 - p) ** k, all = p ** k
        const parts = [
          ['选错工具', 1 - tool, '#c0d2fa'], ['参数错误', tool - args, '#8aaff9'],
          ['执行失败', args - p, '#5988eb'], ['任务成功', p, '#245ae0']
        ]
        const format = x => x > 0 && x < 0.0001 ? '低于 0.01%' : x < 1 && x > 0.9999 ? '高于 99.99%' : pct(x, 2)
        return `<p><strong>单次成功率 ${format(p)}</strong>。浅到深依次为首次失败的三个环节与成功。</p>
          ${blocks(parts, '单次任务结果构成')}
          ${table(parts.map(([label]) => label), [parts.map(([, value]) => format(value))])}
          ${labBars([['单次成功（%）', p * 100], ['至少一次（%）', least * 100], ['每次成功（%）', all * 100]], 2)}
          ${labMath(String.raw`p=${tool.toFixed(2)}\times ${(b / 100).toFixed(2)}\times ${(c / 100).toFixed(2)}`)}
          <p>独立重置 ${k} 次，至少一次成功为 <strong>${format(least)}</strong>，每次成功为 <strong>${format(all)}</strong>。${k === 1 ? '此时两个指标重合。' : '前者用 1 减去全部失败的概率，后者将单次成功率连乘。'}</p>
          <p>三个环节的乘法来自条件概率。重复试验的幂次公式另要求试验独立、任务难度相同、环境已重置。涉及提交的任务应在隔离环境中回放。</p>`
      }
    },
    a4: {
      title: '实验能不能在下一个迭代前跑完',
      intro: '两组等比分流，每人只贡献一个二元结果。双侧显著性水平 5%，功效 80%。用小效应下的正态近似，比较普通实验和利用实验前信息降方差的理想情形。',
      inputs: [['基线完成率（%）', 10, 85, 1, 20], ['最小可检测提升（百分点）', 0.1, 2, 0.1, 1], ['实验前后指标相关系数', 0, 0.9, 0.05, 0.6], ['两组每天新增用户合计', 1000, 50000, 1000, 5000]],
      render([base, delta, corr, daily]) {
        const p = base / 100, d = delta / 100
        const n = 2 * p * (1 - p) * (1.96 + 0.84) ** 2 / (d * d)
        // 十进制滑块传入浮点数，整数边界上的微小误差不应让天数多一天。
        const ceil = x => Math.ceil(x - 1e-8)
        const n0 = ceil(n), n1 = ceil(n * (1 - corr ** 2))
        const days = count => ceil(2 * count / daily)
        return `<p>从 ${base}% 升到 ${(base + delta).toFixed(1)}%，绝对提升 <strong>${delta.toFixed(1)} 个百分点</strong>，相对提升 ${pct(d / p)}。</p>
          ${labBars([['普通实验每组人数', n0], ['CUPED 每组人数', n1]], 0)}
          ${table(['方案', '每组人数', '两组合计', '最短整天数'], [
            ['普通实验', fmt(n0), fmt(2 * n0), days(n0)],
            ['理想 CUPED', fmt(n1), fmt(2 * n1), days(n1)]
          ])}
          ${labMath(String.raw`n\approx\frac{2\times ${p.toFixed(2)}\times ${(1 - p).toFixed(2)}\times 2.8^2}{${d.toFixed(3)}^2}`)}
          <p>相关系数为 ${corr.toFixed(2)} 时，最优线性调整的理想方差比例为 <strong>${pct(1 - corr ** 2, 2)}</strong>。试着将目标提升减半，观察所需人数如何变化。</p>
          <p>这里只按新增独立用户估算，不计业务周期、流失和指标回收延迟。实验前协变量不得被策略影响。真实新用户缺少历史时，应重新估计可实现的方差收益。</p>`
      }
    },
    a5: {
      title: '前缀只算一次，节省量为何有两个答案',
      intro: '同一请求含多条候选。各候选独立读取相同历史，再读取自身前缀。比较需要做投影的 token 数和单层单头的有效注意力配对数。所有候选等长，逻辑位置与因果关系保持不变。',
      inputs: [['公共历史 P（token）', 0, 8192, 64, 512], ['候选数 n', 1, 64, 1, 8], ['每个候选 s（token）', 8, 1024, 8, 128]],
      render([p, n, s]) {
        const tri = x => x * (x + 1) / 2
        const full = n * (p + s), shared = p + n * s
        const fullPairs = n * tri(p + s), sharedPairs = tri(p) + n * (p * s + tri(s))
        // 32 层、8 个 KV 头、头维 128、BF16 时每个 token 为 1/8 MiB。
        const row = (label, a, b) => [label, fmt(a), fmt(b), pct(1 - b / a)]
        const retained = [
          ['公共历史内部', tri(p) / sharedPairs, '#245ae0'],
          ['候选读取历史', n * p * s / sharedPairs, '#6b96f0'],
          ['候选内部', n * tri(s) / sharedPairs, '#bacffb']
        ]
        return `<p>减少 <strong>${fmt(full - shared)}</strong> 个投影位置，减少 <strong>${fmt(fullPairs - sharedPairs)}</strong> 对有效注意力。</p>
          ${table(['计数', '独立', '共享', '节省'], [
            row('每层投影位置', full, shared),
            row('每层每头配对', fullPairs, sharedPairs),
            row('理想 KV（MiB）', full / 8, shared / 8)
          ])}
          <p>共享后仍需计算的注意力配对，依次为历史内部、候选读取历史、候选内部。</p>
          ${blocks(retained, '共享后注意力的构成')}
          <p>${retained.map(([label, value]) => label + ' ' + pct(value)).join('，')}。</p>
          ${labMath(String.raw`\Delta C=(${n}-1)\times\frac{${p}(${p}+1)}{2}=${fullPairs - sharedPairs}`)}
          <p>${p === 0 || n === 1 ? '没有公共历史或只有一条候选，复用收益为零。' : '候选对历史的访问仍需保留，只能消去重复的历史内部配对。试试增大候选长度。'}</p>
          <p>KV 总量假设 32 层、8 个 KV 头、头维 128、BF16，所有候选同时保留，公共块实际共享。这里忽略分块、复制和读写带宽，计数的降幅不能直接换算成 GPU 加速比。</p>`
      }
    },
    a6: {
      title: '一棵两层语义 ID 树，束宽能救回哪个物品',
      intro: '第一层在 A、B 两个语义前缀间分配概率。每个前缀下恰有两个有效物品。改变分支概率，比较只留最优前缀和穷举四个物品的结果。',
      inputs: [['首步选 A（%）', 1, 99, 1, 60], ['A 下选 A1（%）', 1, 99, 1, 50], ['B 下选 B1（%）', 1, 99, 1, 90], ['束宽', 1, 2, 1, 1]],
      render([a, x, y, width]) {
        // 用万分数作整数比较，避免数学上相同的路径因浮点舍入被当成严格不同。
        const branches = [['A', a, x], ['B', 100 - a, y]]
        const paths = branches.flatMap(([prefix, prob, first], i) => {
          const kept = width === 2 || (a >= 50 ? i === 0 : i === 1)
          return [first, 100 - first].map((conditional, j) => ({
            name: prefix + (j + 1), prob, conditional, mass: prob * conditional, kept
          }))
        })
        const ordered = paths.slice().sort((a, b) => b.mass - a.mass)
        const best = ordered[0], found = ordered.find(p => p.kept)
        const gap = best.mass - found.mass
        const rows = paths.map(p => [p.name, p.prob + '%', p.conditional + '%', pct(p.mass / 10000, 2),
          !p.kept ? '首步剪枝' : p === found ? '最终首选' : '进入比较'])
        return `<p>束搜索选 <strong>${found.name}（${pct(found.mass / 10000, 2)}）</strong>，穷举最优为 ${best.name}（${pct(best.mass / 10000, 2)}）。</p>
          ${labBars(paths.map(p => [p.name + (p.kept ? '（%）' : ' 剪枝（%）'), p.mass / 100]), 2)}
          ${table(['物品', '首步', '条件概率', '路径概率', '状态'], rows)}
          ${labMath(String.raw`P(${found.name})=\frac{${found.prob}}{100}\times\frac{${found.conditional}}{100}=${(found.mass / 10000).toFixed(4)}`)}
          <p>${gap > 0 ? `最优路径在首步已丢失，差距为 <strong>${(gap / 100).toFixed(2)} 个百分点</strong>。将束宽调到 2 可以恢复。` : '当前搜索已达到最大路径概率。试试把首步 A 设为 60%，A1 设为 50%，B1 设为 90%，再把束宽改为 1。'}</p>
          <p>首步同分先取 A，末步同分按表中顺序取首项。被剪枝的分支仅为展示穷举基准而计算。束宽为 2 能遍历本例的全部前缀，更深的树未必成立。路径概率也不能直接解释为点击率。</p>`
      }
    }
  })
})()

;
window.addLabs({
 s1:{title:'共享历史和隔离后缀能同时成立吗？',intro:'矩阵按三个候选绘制缩小示意。蓝色表示可见，灰色表示被屏蔽，橙色是错误泄漏。打开错误掩码，对照下方账本。',
 inputs:[['前缀长度 P',0,1000,10,300],['候选数 K',3,60,1,20],['每段长度 s',1,80,1,15],['错误的全局下三角（0 关 / 1 开）',0,1,1,0]],
 render:([p,k,s,leak])=>{
  const tri=x=>x*(x+1)/2,seg=p?['P','P','P','A','A','B','B','C','C']:['A','A','B','B','C','C']
  const cells=seg.map((q,i)=>seg.map((key,j)=>{
    const allowed=j<=i&&(key==='P'||q===key)
    return `<rect x="${32+j*17}" y="${24+i*17}" width="15" height="15" rx="2" fill="${allowed?'#245ae0':leak&&j<=i?'#e77b35':'#e5ebf6'}"/>`
  }).join('')+`<text x="${40+i*17}" y="17">${q}</text><text x="19" y="${36+i*17}">${q}</text>`).join('')
  const total=k*tri(p+s),shared=tri(p)+k*(p*s+tri(s)),wrong=tri(p+k*s)
  return `<svg viewBox="0 0 202 ${31+17*seg.length}" role="img" aria-label="示意矩阵，行是查询，列是可读键" style="max-width:250px;display:block;margin:auto" font-size="11" text-anchor="middle">${cells}</svg>`+
    labBars([['逐条注意力对',total],['共享且隔离',shared],...(leak?[['错误的全局掩码',wrong]]:[])],0)+
    `<p>正确共享后，新算位置从 ${k*(p+s)} 降到 ${p+k*s}。位置比 ${(k*(p+s)/(p+k*s)).toFixed(2)}，有效注意力对之比 ${(total/shared).toFixed(2)}。${leak?'错误版多读了 '+(wrong-shared)+' 对跨候选位置。':'两者都不能替代端到端计时。'}</p>`
 }},
 s2:{title:'没有一次超时，证据有多强？',intro:'假设各次请求独立且同分布，观测到零次超时。比较 95% 单侧上界与目标阈值。真实高峰通常还需要按时段分层。',
 inputs:[['已观察请求数',100,60000,100,1000],['允许超时率（万分之几）',1,50,1,3]],
 render:([n,target])=>{
  const upper=-Math.expm1(Math.log(.05)/n)*10000
  return labBars([['上界（万分之）',upper],['目标（万分之）',target]],3)+
    `<p>至少需要 <strong>${Math.ceil(Math.log(.05)/Math.log1p(-target/10000))}</strong> 次独立且零超时的观测，才能把这个上界压到目标以内。${upper>target?'当前证据还不够。':'在这些假设下达到统计门槛，仍须单独验证业务增量。'}</p>`
 }}
})

window.addLabs({
  p7: {
    title: '验证器放行的答案中，多少是真的？',
    intro: '固定 10,000 次尝试。分别改变模型真实成功率和验证器的两种错误，观察通过率能否代表正确率。',
    inputs: [['真实成功率 (%)',0,100,1,1],['错误答案误放率 (%)',0,10,0.1,2],['正确答案漏判率 (%)',0,100,1,0]],
    render: ([success,fp,fn]) => {
      const good = success * (100-fn), bad = (100-success)*fp, total = good + bad
      const fmt = n => n.toFixed(2)+'%'
      return labBars([['正确且放行',good],['错误却放行',bad]],1) +
        `<p>预期通过率为 <strong>${fmt(total/100)}</strong>。${total ? `放行队列中的正确率为 <strong>${fmt(100*good/total)}</strong>，错误占 ${fmt(100*bad/total)}。` : '没有放行样本，无法定义队列精确率。'}</p>` +
        '<p>这里显示期望数量。被放行的样本还会经过选择和训练，真实训练收益需要另行评估。</p>'
    }
  },
  p8: {
    title: '梯度每步都非零，BF16 何时才看得见？',
    intro: '起点 0.02001953125 正好在 BF16 格点上。每步加相同的正增量，对比保留 FP32 主权重与每步直接写回 BF16 两条路径。',
    inputs: [['单步增量（百万分之一）',1,40,1,10],['累积步数',1,120,1,7]],
    render: ([micro,n]) => {
      // All slider values keep the experiment in [2^-6, 2^-5).
      const ulp = 2**-13, start = 164*ulp, step = Math.fround(micro/1e6)
      const bf = x => {
        const lower = Math.floor(x/ulp), rest = x/ulp-lower
        return (lower + Number(rest > 0.5 || (rest === 0.5 && lower%2 === 1))) * ulp
      }
      let master = start, direct = start, first = null
      for (let i = 1; i <= n; i++) {
        master = Math.fround(master + step)
        direct = bf(Math.fround(direct + step))
        if (first === null && bf(master) !== start) first = i
      }
      return labBars([['主权重位移',(master-start)/ulp],['前向副本位移',(bf(master)-start)/ulp],['直接写回位移',(direct-start)/ulp]],3) +
        `<p>单位为格，一格约为 0.00012207。${first ? `前向副本在第 <strong>${first}</strong> 步首次改变。` : '主权重已有变化，前向副本仍在初始格点。'}直接写回路径每步都会丢掉格点之间的余量。</p>` +
        '<p>恒定同向步长只用于隔离舍入。改动学习率、方向和动量会改变首次跨格的时刻。</p>'
    }
  },
  a7: {
    title: '答对以后，漏掉证据会扣多少分？',
    intro: '固定 10 条私有事实和两次压缩。每次按当时可获得却未写入新笔记的事实计数。将答案改为错误，观察门控如何改变奖励。',
    inputs: [['最终正确（0 否，1 是）',0,1,1,1],['报告遗漏条数',0,10,1,2],['首次压缩丢失条数',0,10,1,1],['再次压缩丢失条数',0,10,1,3]],
    render: ([ok,miss,one,two]) => {
      const q = miss/10, l = (one+two)/20, r = ok*(1-0.2*q-0.1*l)
      return labBars([['报告扣分项',0.2*q],['压缩扣分项',0.1*l],['门控后奖励',r]],3) +
        `<p>缺失率 Q = ${q.toFixed(2)}，平均压缩损失 L = ${l.toFixed(2)}。奖励 = ${ok} × (1 − 0.2 × ${q.toFixed(2)} − 0.1 × ${l.toFixed(2)}) = <strong>${r.toFixed(3)}</strong>。</p>` +
        `<p>${ok ? '任意答对轨迹在此设置下至少有 0.7 分。答对组内部仍可按证据质量区分。' : '答错时，写再详细的报告也无法得到辅助分。整组答错就没有组内奖励差。'}</p>`
    }
  }
})
