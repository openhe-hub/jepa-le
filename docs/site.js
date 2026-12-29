/* Quiz, charts and coverage. Every result is read from data.facts, which holds the paper's values. */
const byId = id => document.getElementById(id);
const fact = key => { if (!(key in data.facts)) throw Error('Unknown value '+key); return data.facts[key]; };
const num = key => Number(fact(key));
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const DOMAINS = {science:'Storms', physics:'Physics', robot:'Robots', navigation:'Indoor', game:'Games', traffic:'Driving'};
const QUESTIONS = {A:'State', B:'History', C:'Actions', D:'Reuse', E:'Goals', F:'Risk'};
const BLUE = '#2a5d9f', RED = '#c2255c', INK = '#1b1b1f', SOFT = '#5c5c66', GREY = '#85858f', LINE = '#dcdce2';
const MODELS = {v1l:'V-JEPA L', v2l:'V-JEPA 2 L', v2g:'V-JEPA 2 g', v21g:'V-JEPA 2.1 g', vj21_2b:'V-JEPA 2.1 G',
  mae_k400:'VideoMAE K400', mae_ssv2:'VideoMAE SSv2', dinof:'DINO-Foresight', latentf:'Latent-Foresight', dfot_k600:'DFoT'};

function node(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in el && k !== 'list' ? el[k] = v : el.setAttribute(k, v);
  el.append(...children.filter(c => c != null));
  return el;
}
/* Keep model names such as V-JEPA 2 g on one line. */
const NAME = /(V-JEPA(?: 2(?:\.1)?)?(?: [gGL]\b)?)/;
function glue(root) {
  const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT), found = [];
  while (walk.nextNode()) if (NAME.test(walk.currentNode.data) && !walk.currentNode.parentElement.closest('.nb,script,pre,svg,option,#tip,.legend,.tile,.bubble,.files,.modalbar')) found.push(walk.currentNode);
  found.forEach(t => t.replaceWith(...t.data.split(NAME).filter(Boolean).map(x => NAME.test(x) ? Object.assign(document.createElement('span'), {className:'nb', textContent:x}) : x)));
}
glue(document.body);
new MutationObserver(list => list.forEach(m => m.addedNodes.forEach(n => n.nodeType === 1 && glue(n)))).observe(document.body, {childList:true, subtree:true});
const minus = x => String(x).replace('-', '\u2212');
const signed = x => (x > 0 ? '+' : '') + minus(x);

/* Answer bubbles, shared by the quiz and the gallery. */
function bubbles(box, options, pick) {
  box.replaceChildren(...options.map((text, i) => {
    const b = node('button', {type:'button', className:'bubble'}, node('i', {ariaHidden:'true'}, 'ABCD'[i]), node('span', {}, text));
    b.onclick = () => pick(i);
    return b;
  }));
}
function mark(box, chosen, correct) {
  [...box.children].forEach((b, i) => {
    b.disabled = true;
    b.classList.toggle('chosen', i === chosen);
    b.classList.toggle('right', i === correct);
    b.classList.toggle('wrong', i === chosen && i !== correct);
    const note = i === correct ? 'Right answer' : i === chosen ? 'Your answer' : '';
    if (note) b.append(node('em', {}, note));
  });
}

/* Small SVG toolkit. */
const svgNode = (tag, attrs = {}, ...children) => {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  el.append(...children);
  return el;
};

/* One frame, two futures. Positions are measured in the simulator frames of one Rails table and redrawn here. */
{
  const views = [...document.querySelectorAll('#rails .table')], pick = byId('railsPick'), after = byId('railsAfter');
  const PATH = {
    slow:[45.9,48.2,50.5,52.8,55.1,57.4,59.7,62,64.3,66.6,68.9,71.2],
    fast:[18.2,24.5,30.7,37,43.2,49.5,55.7,62,68.2,65.2,59.1,52.8],
    fastWide:[18.2,24.5,30.7,37,43.2,49.5,55.7,62,68.2,74.5,80.7,87]};
  let wide = false, run = 0, answered = false;
  const show = t => views.forEach((svg, i) => {
    const xs = PATH[i ? wide ? 'fastWide' : 'fast' : 'slow'], n = Math.min(11, Math.floor(t)), part = t-n, y = f => 157-13*f;
    const x = xs[n]+(n < 11 ? part*(xs[n+1]-xs[n]) : 0);
    svg.replaceChildren(svgNode('rect', {x:0, y:0, width:126, height:140, fill:'#e6ecf7'}),
      svgNode('line', {x1:62, x2:62, y1:0, y2:140, stroke:'#c4cee2', 'stroke-width':.7, 'stroke-dasharray':'1.5 4'}),
      ...(wide ? [24, 100] : [45, 79]).map(cx => svgNode('rect', {x:cx-2, y:40, width:4, height:24, rx:1.6, fill:INK})),
      ...xs.slice(0, Math.ceil(t)).map((v, f) => svgNode('circle', {cx:v, cy:y(f), r:2.1, fill:'#5b49b3', opacity:.2+.4*f/11})),
      svgNode('circle', {cx:x, cy:y(t), r:7.4, fill:'#5b49b3'}));
  });
  const play = (from, to) => {
    const id = ++run, length = (to-from)*170;
    if (calm.matches) return show(to);
    let start;
    const step = now => {
      if (id !== run) return;
      start ??= now;
      const t = Math.min(1, (now-start)/length);
      show(from+(to-from)*t);
      if (t < 1) requestAnimationFrame(step);
    };
    show(from);
    requestAnimationFrame(step);
    setTimeout(() => { if (id === run) { run++; show(to); } }, length+400);
  };
  const rows = [['v2g','V-JEPA 2 g'],['v1l','V-JEPA L'],['L','V-JEPA 2 L'],['g','V-JEPA 2.1 g'],['G','V-JEPA 2.1 G'],
    ['dinof','DINO-Foresight'],['mae_k400','VideoMAE K400'],['mae_ssv2','VideoMAE SSv2']];
  function results() {
    const cols = wide ? [['wide','All four decisions']] : [['slow','Slow disk'],['fast','Fast disk'],['both','Both']];
    const bar = v => node('td', {}, node('span', {className:'meter'}, node('i', {style:`width:${100*v/num('rail.n')}%`})), node('b', {}, String(v)));
    const table = node('table', {className:'meters'},
      node('caption', {}, `Tables solved by each predictor, out of ${fact('rail.n')}`),
      node('thead', {}, node('tr', {}, node('th', {scope:'col'}, 'Predictor'), ...cols.map(c => node('th', {scope:'col'}, c[1])))),
      node('tbody', {}, ...rows.map(([k, name]) => node('tr', {}, node('th', {scope:'row'}, name), ...cols.map(c => bar(num(`rail.${k}.${c[0]}`)))))));
    return table;
  }
  function answer(i) {
    if (answered) return;
    answered = true;
    const right = wide ? 2 : 1;
    mark(pick, i, right);
    play(7, 11);
    const verdict = (i === right ? 'Right. ' : 'Not quite. ') + (wide
      ? 'With wide rails both disks pass between them.'
      : 'The fast disk drifts further sideways, hits the rail and turns back. The slow one slips through.');
    const lesson = wide
      ? `Free motion is easier. V-JEPA 2 g solves ${fact('rail.v2g.wide')} of ${fact('rail.n')} wide tables. Four of the eight predictors still solve none.`
      : `No model gets both disks right on any of the ${fact('rail.n')} tables. V-JEPA 2 g follows the slow disk on ${fact('rail.v2g.slow')} and the bouncing one on ${fact('rail.v2g.fast')}.`;
    const again = node('button', {type:'button', className:'button'}, wide ? 'Back to narrow rails' : 'Try wider rails');
    again.onclick = () => { wide = !wide; reset(); byId('railsAsk').scrollIntoView({block:'center', behavior: calm.matches ? 'auto' : 'smooth'}); pick.firstChild.focus({preventScroll:true}); };
    after.replaceChildren(node('p', {className:'verdict'}, verdict), node('p', {className:'lesson'}, lesson), results(),
      node('p', {className:'note'}, wide ? 'The four decisions are both disks, each approaching from both sides.' : 'A disk counts as solved when the model picks the right end position for both directions of approach.'), again);
    after.hidden = false;
    after.focus({preventScroll:true});
  }
  function reset() {
    answered = false;
    after.hidden = true;
    byId('railsAsk').textContent = wide
      ? 'The same two disks, with more room between the rails. Which one hits a rail now?'
      : 'Both disks arrive at the same spot, one slowly and one fast. Which one hits a rail next?';
    bubbles(pick, ['Only the slow disk','Only the fast disk','Neither'], answer);
    play(0, 7);
  }
  byId('replay').onclick = () => answered ? play(0, 11) : play(0, 7);
  reset();
  new IntersectionObserver((seen, io) => { if (seen.some(e => e.isIntersecting)) { io.disconnect(); if (!answered) play(0, 7); } }, {threshold:.6}).observe(views[0]);
}

/* Storm question. The knots are the wind estimates of the source data for this trial. */
{
  const item = data.gallery.find(g => g.id === 'A-science-2'), knots = ['143 knots','141 knots','110 knots'];
  const order = [0, 1+item.correct, 2-item.correct];
  const labels = ['Hurricane','Storm A','Storm B'], box = byId('stormShots'), pick = byId('stormPick'), after = byId('stormAfter');
  item.shots.forEach(([m], i) => box.append(node('figure', {}, node('img', {src:m.src, width:m.w, height:m.h, alt:`${labels[i]}, infrared satellite image`, style:`background:${m.c}`}),
    node('figcaption', {}, node('span', {}, labels[i]), node('b', {}, i ? '' : knots[0])))));
  bubbles(pick, ['Storm A','Storm B'], i => {
    mark(pick, i, item.correct);
    [1, 2].forEach(k => box.children[k].querySelector('b').textContent = knots[order.indexOf(k)]);
    const names = Object.entries(item.scores), fooled = names.filter(([, ok]) => !ok).map(([n]) => n);
    if (fooled.length !== names.length) throw Error('The storm text assumes that every model misses');
    after.replaceChildren(
      node('p', {className:'verdict'}, (i === item.correct ? 'Right. ' : 'Not quite. ') + 'Storm A looks different and is almost as strong.'),
      node('p', {className:'lesson'}, 'All four models choose Storm B. It looks more like the first hurricane, but its winds are 33 knots weaker.'),
      node('ul', {className:'chosen-by'}, ...names.map(([n]) => node('li', {}, node('i', {}, 'B'), n))),
      node('p', {className:'note'}, `Nobody told the models to match wind. They pick the image with the closest features. Over all storm conflicts between wind speed and distance to land, V-JEPA 2.1 g follows wind in ${fact('pref.science.v21g')}% of cases. This is one pilot trial.`));
    after.hidden = false;
    after.focus({preventScroll:true});
  });
}

/* Charts are drawn at the size they are shown, so text keeps its size on a phone. */
const say = (x, y, text, attrs = {}) => svgNode('text', {x, y, 'font-size':14, fill:INK, ...attrs}, text);
const tip = byId('tip');
function hint(el, title, lines) {
  el.setAttribute('tabindex', 0);
  el.setAttribute('role', 'img');
  el.setAttribute('aria-label', title+'. '+lines.map(l => l[1]+' '+l[0]).join('. '));
  const open = () => {
    tip.replaceChildren(node('strong', {}, title), ...lines.map(([value, name, color]) =>
      node('span', {}, node('i', {style:`background:${color ?? GREY}`}), node('b', {}, value), ' '+name)));
    tip.hidden = false;
    const r = el.getBoundingClientRect(), t = tip.getBoundingClientRect();
    tip.style.left = Math.max(8, Math.min(innerWidth-t.width-8, r.left+r.width/2-t.width/2))+'px';
    tip.style.top = (r.top-t.height-8 > 8 ? r.top-t.height-8 : r.bottom+8)+'px';
  };
  const shut = () => { tip.hidden = true; };
  el.addEventListener('pointerenter', open);
  el.addEventListener('pointerleave', shut);
  el.addEventListener('focus', open);
  el.addEventListener('blur', shut);
}
addEventListener('scroll', () => { tip.hidden = true; }, {passive:true});
function chart(box, draw) {
  let last = 0;
  const run = force => { const w = Math.round(box.clientWidth); if (w && (force || w !== last)) { last = w; box.replaceChildren(draw(w)); } };
  new ResizeObserver(() => run()).observe(box);
  run();
  return () => run(true);
}
const frameSvg = (w, h, label) => svgNode('svg', {viewBox:`0 0 ${w} ${h}`, width:w, height:h, role:'group', 'aria-label':label});
const dot = (x, y, color, r = 6) => svgNode('circle', {cx:x, cy:y, r, fill:color, stroke:'#fff', 'stroke-width':2});

/* Opening figure: the two lines cross. */
chart(byId('cross'), w => {
  const small = w < 520, h = small ? 340 : 430, L = small ? 62 : 96, R = w-(small ? 62 : 96), top = 74, base = h-26;
  const y = v => base-(base-top)*v/60, s = frameSvg(w, h, 'V-JEPA 2 g and 2.1 g swap order between cadence and location');
  const size = small ? 24 : 34, stroke = small ? 7 : 10;
  const head = (x, anchor, name, text) => s.append(say(x, 22, name, {'text-anchor':anchor, 'font-size':small ? 19 : 22, 'font-weight':700}),
    say(x, 44, text, {'text-anchor':anchor, 'font-size':small ? 13 : 15, fill:SOFT}));
  head(small ? 0 : L-70, 'start', 'Cadence', small ? 'Which future keeps pace?' : 'Which future keeps the pace?');
  head(small ? w : R+70, 'end', 'Location', small ? 'Where will it change?' : 'Where will the image change?');
  for (const x of [L, R]) s.append(svgNode('line', {x1:x, x2:x, y1:top-8, y2:base+12, stroke:LINE, 'stroke-width':1.5}));
  for (const [key, name, color, a, b] of [['v2g','V-JEPA 2 g',BLUE,'main.rate2','main.space2'],['v21g','V-JEPA 2.1 g',RED,'main.rate21','main.space21']]) {
    const p = [y(num(a)), y(num(b))], len = Math.hypot(R-L, p[1]-p[0]);
    if (key === 'v21g') s.append(svgNode('line', {x1:L, y1:p[0], x2:R, y2:p[1], stroke:'#fff', 'stroke-width':stroke+8, class:'draw', style:`--len:${len}`}));
    const line = svgNode('line', {x1:L, y1:p[0], x2:R, y2:p[1], stroke:color, 'stroke-width':stroke, 'stroke-linecap':'round', class:'draw', style:`--len:${len}`});
    s.append(line, dot(L, p[0], color, small ? 9 : 12), dot(R, p[1], color, small ? 9 : 12));
    hint(line, name, [[fact(a)+'%','on cadence',color],[fact(b)+'%','on location',color]]);
    s.append(say(L-(small ? 15 : 22), p[0]+size*.35, fact(a), {'text-anchor':'end','font-size':size,'font-weight':700}),
      say(R+(small ? 15 : 22), p[1]+size*.35, fact(b), {'font-size':size,'font-weight':700}));
    /* Both names sit right of the crossing, where there is room above each line. */
    const t = .96, at = [L+(R-L)*t, p[0]+(p[1]-p[0])*t];
    const angle = Math.atan2(p[1]-p[0], R-L)*180/Math.PI;
    s.append(say(at[0]-10, at[1]-(small ? 13 : 17), name, {'text-anchor':'end', 'font-size':small ? 16 : 19, 'font-weight':700, transform:`rotate(${angle} ${at[0]} ${at[1]})`}));
  }
  /* The lines are complete without the animation, so a missed frame never leaves the figure empty. */
  setTimeout(() => s.querySelectorAll('.draw').forEach(l => l.classList.remove('draw')), 900);
  return s;
});

/* Six small crossings with the RGB control. */
{
  const box = byId('domains');
  for (const [d, name] of Object.entries(DOMAINS)) {
    const cell = node('div', {className:'plot'});
    box.append(node('div', {}, node('h5', {}, name), cell));
    const series = [['pixel','RGB change',GREY,'dom.last_step'],['v2g','V-JEPA 2 g',BLUE,'dom.v2g'],['v21g','V-JEPA 2.1 g',RED,'dom.v21g']];
    chart(cell, w => {
      const h = 164, L = 26, R = w-44, y = v => 140-128*v/100, s = frameSvg(w, h, name);
      for (const v of [0, 50, 100]) s.append(svgNode('line', {x1:L, x2:R, y1:y(v), y2:y(v), stroke:LINE}), say(L-6, y(v)+4, v, {'text-anchor':'end','font-size':12,fill:SOFT}));
      const ends = series.map(q => num(`cell.loc.${q[0]}.${d}`)), shift = ends.map(v => y(v)+4.5);
      [...shift.keys()].sort((a, b) => shift[a]-shift[b]).forEach((k, i, all) => { if (i) shift[k] = Math.max(shift[k], shift[all[i-1]]+13); });
      series.forEach(([key, , color, a], i) => {
        const p = [y(num(`${a}.${d}`)), y(ends[i])];
        s.append(svgNode('line', {x1:L, x2:R, y1:p[0], y2:p[1], stroke:color, 'stroke-width':key === 'pixel' ? 2 : 3, ...(key === 'pixel' ? {'stroke-dasharray':'5 4'} : {})}));
        s.append(dot(L, p[0], color, 5), dot(R, p[1], color, 5), say(R+9, shift[i], fact(`cell.loc.${key}.${d}`), {'font-size':13,'font-weight':key === 'pixel' ? 400 : 700, fill:key === 'pixel' ? SOFT : INK}));
      });
      s.append(say(w < 200 ? 0 : L, 160, 'Cadence', {'font-size':12, fill:SOFT}), say(w < 200 ? R+12 : R, 160, 'Location', {'text-anchor':'end','font-size':12, fill:SOFT}));
      const hit = svgNode('rect', {x:0, y:0, width:w, height:h, fill:'transparent'});
      hint(hit, name, series.slice().reverse().map(([key, label, color, a]) => [`${fact(`${a}.${d}`)} to ${fact(`cell.loc.${key}.${d}`)}`, label, color]));
      s.append(hit);
      return s;
    });
  }
}

/* What the location score uses in place of the forecast. */
const SOURCES = [['last','Last frame, repeated'],['shuf','History, shuffled'],['pred','History in order'],['truth','The real future']];
const scale = (s, x, h, ticks) => ticks.forEach(v => s.append(svgNode('line', {x1:x(v), x2:x(v), y1:6, y2:h-24, stroke:LINE}), say(x(v), h-6, minus(v), {'text-anchor':'middle','font-size':12, fill:SOFT})));
chart(byId('source'), w => {
  const small = w < 480, L = small ? 0 : 168, step = small ? 52 : 40, h = 30+step*4+24, x = v => L+8+(w-L-34)*v/100, s = frameSvg(w, h, 'Location success by source of the predicted map');
  scale(s, x, h, [0, 25, 50, 75, 100]);
  const r = x(num('loc.rgb.m'));
  s.append(svgNode('line', {x1:r, x2:r, y1:20, y2:h-24, stroke:SOFT, 'stroke-width':1.5, 'stroke-dasharray':'6 4'}), say(r+(small ? 24 : 0), 14, 'RGB change '+fact('loc.rgb.m'), {'text-anchor':small ? 'end' : 'middle','font-size':12, fill:SOFT}));
  SOURCES.forEach(([key, name], i) => {
    const y = 30+step*(i+.5)+(small ? 9 : 0), a = num(`loc.v2g.m.${key}`), b = num(`loc.v21g.m.${key}`);
    s.append(small ? say(0, y-16, name, {'font-size':13}) : say(L-10, y+5, name, {'text-anchor':'end'}));
    s.append(svgNode('line', {x1:x(a), x2:x(b), y1:y, y2:y, stroke:'#cfcfd6', 'stroke-width':2}), dot(x(a), y, BLUE, 7), dot(x(b), y, RED, 7));
    s.append(say(x(a)-11 < L+34 ? x(a)+12 : x(a)-11, y+4.5, fact(`loc.v2g.m.${key}`), {'text-anchor':x(a)-11 < L+34 ? 'start' : 'end','font-size':13}),
      say(b > 70 ? x(b)-12 : x(b)+12, y+4.5, fact(`loc.v21g.m.${key}`), {'text-anchor':b > 70 ? 'end' : 'start','font-size':13,'font-weight':700}));
    const hit = svgNode('rect', {x:L, y:y-14, width:w-L, height:28, fill:'transparent'});
    hint(hit, name, [[fact(`loc.v21g.m.${key}`)+'%','V-JEPA 2.1 g',RED],[fact(`loc.v2g.m.${key}`)+'%','V-JEPA 2 g',BLUE],[fact('loc.rgb.m')+'%','RGB change']]);
    s.append(hit);
  });
  return s;
});

function sheet(box, caption, head, rows) {
  box.append(node('table', {className:'numbers'}, node('caption', {}, caption), node('thead', {}, node('tr', {}, ...head.map(h => node('th', {scope:'col'}, h)))),
    node('tbody', {}, ...rows.map(r => node('tr', {}, ...r.map((v, i) => node(i ? 'td' : 'th', i ? {} : {scope:'row'}, v)))))));
}
const domainKeys = Object.keys(DOMAINS);
sheet(byId('retainTable'), 'Location on the main panel. Share of recordings with both matches correct (%). The RGB control is '+fact('loc.rgb.m')+'.',
  ['Predictor', ...SOURCES.map(v => v[1])], ['v2l','v2g','v21g'].map(k => [MODELS[k], ...SOURCES.map(v => fact(`loc.${k}.m.${v[0]}`))]));
sheet(byId('retainTable'), 'Location by domain (%).', ['Score', ...Object.values(DOMAINS)],
  [['v2g','V-JEPA 2 g'],['v21g','V-JEPA 2.1 g'],['pixel','RGB change']].map(([k, n]) => [n, ...domainKeys.map(d => fact(`cell.loc.${k}.${d}`))]));

/* Cadence: response against paired success, controls always shown. */
{
  const scope = byId('scope'), CONTROLS = [['last_step','RGB change'],['magnitude','Optical flow']];
  scope.add(new Option('Average of all six', 'macro'));
  for (const [k, n] of Object.entries(DOMAINS)) scope.add(new Option(n, k));
  const redraw = chart(byId('cadence'), w => {
    const d = scope.value, avg = d === 'macro', small = w < 480;
    const rows = Object.keys(MODELS).sort((a, b) => num(`dom.${b}.${d}`)-num(`dom.${a}.${d}`));
    const step = 28, L = small ? 122 : 148, top = 26, gap = 34, h = top+step*(rows.length+2)+gap+26, x = v => L+6+(w-L-46)*v/100;
    const s = frameSvg(w, h, 'Cadence results for ten predictors and two controls');
    scale(s, x, h, [0, 25, 50, 75, 100]);
    s.append(svgNode('line', {x1:x(25), x2:x(25), y1:18, y2:h-24, stroke:SOFT, 'stroke-width':1.5, 'stroke-dasharray':'6 4'}), say(x(25), 12, 'Guessing 25', {'text-anchor':'middle','font-size':12, fill:SOFT}));
    const bar = (y, key, name, color) => {
      const v = num(`dom.${key}.${d}`);
      s.append(say(L-6, y+5, name, {'text-anchor':'end','font-size':small ? 13 : 14}));
      s.append(svgNode('path', {d:`M${x(0)} ${y-7}H${Math.max(x(0), x(v)-4)}q4 0 4 4v6q0 4 -4 4H${x(0)}Z`, fill:color}));
      const lines = [[fact(`dom.${key}.${d}`)+'%', 'both answers right', color]];
      if (avg && MODELS[key]) {
        const r = num(`dom.${key}.resp`);
        s.append(svgNode('line', {x1:x(v)+44, x2:x(r)-6, y1:y, y2:y, stroke:'#cfcfd6', 'stroke-width':1.5}), svgNode('circle', {cx:x(r), cy:y, r:5, fill:'#fff', stroke:INK, 'stroke-width':2}));
        lines.push([fact(`dom.${key}.resp`)+'%', 'responds correctly', '#fff']);
      }
      s.append(svgNode('rect', {x:x(v)+3, y:y-9, width:36, height:18, fill:'#fff'}), say(x(v)+7, y+5, fact(`dom.${key}.${d}`), {'font-size':13,'font-weight':700}));
      const hit = svgNode('rect', {x:0, y:y-13, width:w, height:26, fill:'transparent'});
      hint(hit, name, lines);
      s.append(hit);
    };
    rows.forEach((k, i) => bar(top+step*(i+.5), k, MODELS[k], INK));
    const base = top+step*rows.length+gap;
    s.append(svgNode('rect', {x:0, y:base-24, width:w, height:22, fill:'#fff'}), say(small ? 0 : L-6, base-8, 'Controls, no learning', {'text-anchor':small ? 'start' : 'end','font-size':13, fill:SOFT}));
    CONTROLS.forEach(([k, n], i) => bar(base+step*(i+.5), k, n, GREY));
    return s;
  });
  const title = byId('cadenceTitle').textContent;
  const key = () => byId('cadenceKey').replaceChildren(node('span', {className:'kink'}, 'Both answers right'),
    ...(scope.value === 'macro' ? [node('span', {className:'kring'}, 'Responds in the right direction')] : []), node('span', {className:'kgrey'}, 'Control, both answers right'));
  scope.onchange = () => { redraw(); key(); byId('cadenceTitle').textContent = scope.value === 'macro' ? title : `Cadence, ${DOMAINS[scope.value]} (%)`; };
  key();

  const total = num('main.anchors'), hit = num('rate.G.hit'), same = num('rate.G.bias'), rest = total-hit-same;
  const cells = node('div', {className:'cells', role:'img', ariaLabel:`${hit} pairs with both answers right, ${same} with the slower-changing continuation chosen twice, ${rest} other`});
  cells.innerHTML = '<i class="hit"></i>'.repeat(hit)+'<i class="same"></i>'.repeat(same)+'<i class="rest"></i>'.repeat(rest);
  byId('pairs').append(cells, node('div', {className:'legend'}, node('span', {className:'khit'}, `Both right: ${hit}`), node('span', {className:'ksame'}, `Same choice twice, the slower one: ${same}`), node('span', {className:'krest'}, `Other: ${rest}`)));
  sheet(byId('useTable'), 'Cadence paired success (%). Response is the share of pairs whose score moves in the right direction. It is not reported for the controls here.',
    ['Predictor', ...Object.values(DOMAINS), 'Average', 'Response'], [...Object.entries(MODELS), ...CONTROLS].map(([k, n]) => [n, ...domainKeys.map(d => fact(`dom.${k}.${d}`)), fact(`dom.${k}.macro`), MODELS[k] ? fact(`dom.${k}.resp`) : '\u2013']));
}

/* Correction, grouped by what the interval allows us to say. */
{
  const rows = Object.keys(MODELS).map(k => {
    const has = `fix.${k}.gain` in data.facts, ci = has ? fact(`fix.${k}.gainci`).match(/-?[\d.]+/g).map(Number) : null;
    return {k, has, gain:has ? num(`fix.${k}.gain`) : 0, ci, group:!has ? 'Kept its raw score' : ci[0] > 0 ? 'Helped' : ci[1] < 0 ? 'Harmed' : 'No clear change'};
  }).sort((a, b) => b.gain-a.gain);
  const groups = ['Helped','No clear change','Kept its raw score','Harmed'].map(g => [g, rows.filter(r => r.group === g)]);
  if (groups[0][1].length !== 5 || groups[3][1].length !== 2) throw Error('The text says five helped and two harmed');
  chart(byId('fix'), w => {
    const small = w < 480, step = 28, L = small ? 122 : 148, h = 10+groups.reduce((t, g) => t+26+step*g[1].length, 0)+30, x = v => L+10+(w-L-56)*(v+8)/32;
    const s = frameSvg(w, h, 'Change in paired success after correction');
    scale(s, x, h, [0, 10, 20]);
    s.append(svgNode('line', {x1:x(0), x2:x(0), y1:6, y2:h-24, stroke:INK, 'stroke-width':1.5}));
    let y = 10;
    for (const [name, list] of groups) {
      s.append(say(0, y+15, name, {'font-size':13, fill:SOFT}));
      y += 26;
      for (const r of list) {
        const m = y+step/2-4, solid = ['Helped','Harmed'].includes(r.group), color = solid ? INK : GREY;
        s.append(say(L-6, m+5, MODELS[r.k], {'text-anchor':'end','font-size':small ? 13 : 14}));
        if (r.has) {
          s.append(svgNode('line', {x1:x(r.ci[0]), x2:x(r.ci[1]), y1:m, y2:m, stroke:color, 'stroke-width':2}), dot(x(r.gain), m, color, small ? 5 : 7),
            say(x(Math.max(0, r.ci[1]))+9, m+5, signed(r.gain.toFixed(1)), {'font-size':13,'font-weight':solid ? 700 : 400}));
          const hit = svgNode('rect', {x:0, y:m-13, width:w, height:26, fill:'transparent'});
          hint(hit, MODELS[r.k], [[signed(r.gain.toFixed(1))+' points','change',color],[minus(r.ci[0])+' to '+minus(r.ci[1]),'95% interval',color],[`${fact(`fix.${r.k}.raw`)} to ${fact(`fix.${r.k}.new`)}%`,'raw to corrected',color]]);
          s.append(hit);
        } else s.append(say(x(0)+9, m+5, 'no correction selected', {'font-size':13, fill:SOFT}));
        y += step;
      }
    }
    return s;
  });
  sheet(byId('fixTable'), `Cadence paired success on ${fact('fix.n')} later records (%), with the change in points.`, ['Predictor','Raw','Corrected','Change','95% interval'],
    rows.map(r => [MODELS[r.k], fact(`fix.${r.k}.raw`), fact(`fix.${r.k}.new`), r.has ? signed(r.gain.toFixed(1)) : '\u2013', r.has ? minus(r.ci[0])+' to '+minus(r.ci[1]) : '\u2013']));
}

/* Coverage. */
{
  const ASK = {A:'Does a distance match the same state across camera views or competing measurements?', B:'Do two histories that end in the same image lead to different choices of future?',
    C:'Does a different control change the predicted outcome?', D:'Does a predicted intermediate state help predict a later one?', E:'When the goal changes, does the preferred plan or view change with it?',
    F:'When some controls are hidden, what does the forecast say about the probability of an event?'};
  const HOW = {'competing coordinates':'Two measurements disagree about which frame is nearest. The test shows which one the distance follows.', 'camera swap':'Two synchronized cameras see the same states.',
    'wood vs position':'Craftax maps where a tree was cut or not, seen from two positions.', 'rate pair':'Two histories with different sampling intervals end on the same frame.',
    'ramp settings':'Ramp experiments with different settings, matched by direction of change.', 'factorial endpoints':'PushT plans that cross two block outcomes with two pusher positions.',
    'layout flip':'TwoRoom plans stay fixed while the doorway moves.', 'operation analogy':'Logged transitions with the same operation in a different place.', 'two-step feedback':'A direct jump is compared with a forecast fed back into the model.',
    'goal swap':'The candidates stay fixed while the goal is exchanged.', 'separate disk goals':'Two simulated disks, each with its own goal.', 'depth overlap comparisons':'Depth and camera pose measure which view shares more of the scene.',
    'crossed wood and exit goals':'Craftax goals that cross a cut tree with the final position.', 'probability readout':'Past features predict whether an event follows in the log.', 'repeated starts risk':'Many recorded PushT command sequences share one start. The model sees only the first commands.',
    'hidden branch count':'Craftax branches that share a history and then differ.'};
  const LEVEL = {direct:'Direct test', proxy:'Observational proxy', unavailable:'Not tested'};
  const table = node('table', {className:'cover'}, node('caption', {}, node('span', {className:'direct'}, 'Direct test'), node('span', {className:'proxy'}, 'Observational proxy'), node('span', {}, '\u2013 No defensible test')),
    node('thead', {}, node('tr', {}, node('th', {scope:'col'}, 'Question'), ...Object.values(DOMAINS).map(d => node('th', {scope:'col'}, d)))));
  const body = node('tbody'), detail = byId('detail');
  const buttons = [];
  for (const axis of 'ABCDEF') {
    const row = node('tr', {}, node('th', {scope:'row'}, node('b', {}, axis), ' '+QUESTIONS[axis]));
    for (const c of data.coverage.filter(c => c.axis === axis)) {
      const b = node('button', {type:'button', className:c.evidence, ariaPressed:'false'}, c.groups || '\u2013');
      b.setAttribute('aria-label', `${QUESTIONS[axis]}, ${DOMAINS[c.domain]}: ${c.groups ? c.groups+' groups, ' : ''}${LEVEL[c.evidence]}`);
      b.onclick = () => {
        buttons.forEach(o => o.setAttribute('aria-pressed', String(o === b)));
        const go = node('button', {type:'button', className:'button'}, 'See examples in the gallery');
        go.onclick = () => window.showGallery(c.domain, axis);
        detail.replaceChildren(node('h3', {}, `${QUESTIONS[axis]} in ${DOMAINS[c.domain]}`), node('p', {}, ASK[axis]),
          node('p', {}, c.measure ? HOW[c.measure] : 'Nobody can intervene on a storm, so this cell stays empty. The gallery shows an observational pilot example.'),
          node('p', {className:'note'}, c.groups ? `${LEVEL[c.evidence]}, ${c.groups} source groups` : LEVEL[c.evidence]), go);
      };
      buttons.push(b);
      row.append(node('td', {}, b));
    }
    body.append(row);
  }
  table.append(body);
  byId('grid').append(table);
  buttons[8].click();
}

byId('copy').onclick = async e => {
  const text = byId('bibtex').textContent, button = e.currentTarget;
  let ok = true;
  try { await navigator.clipboard.writeText(text); }
  catch {
    const range = document.createRange(), sel = getSelection();
    range.selectNodeContents(byId('bibtex')); sel.removeAllRanges(); sel.addRange(range);
    ok = document.execCommand('copy');
  }
  button.textContent = ok ? 'Copied' : 'Selected. Press Ctrl or Cmd and C';
  setTimeout(() => { button.textContent = 'Copy BibTeX'; }, 2200);
};
