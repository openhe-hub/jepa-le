/* Example gallery. Guess first, then see what the models did. */
(() => {
const $ = byId, wall = $('wall'), dialog = $('viewer');
const byKey = new Map([...data.gallery, ...data.trials].map(i => [i.id, i]));
const items = data.order.map(id => byKey.get(id));
const COLORS = {science:'#1879d2', physics:'#78357f', robot:'#ca792a', navigation:'#c48ee5', game:'#32c297', traffic:'#3d6117'};
const PAGE = 24;
let domain = '', filtered = [], limit = PAGE, current = 0, hover, playing, frame = 0, draw = [], opener;

/* Question and explanation for a pilot example. */
function content(item) {
  const {axis, domain:d} = item, i = Number(item.id.slice(-1))-1, pick = s => s.split('|')[s.includes('|') ? i : 0];
  const text = {
    A:{
      science:['Which storm has the closest maximum wind speed?', 'The closer wind estimate comes from a different storm. Reference and match are '+['86 and 85','143 and 141','118 and 117'][i]+' knots.'],
      robot:['Which camera view shows the same lift?', 'The object is raised in the matching view. In the other image it still rests on the counter.'],
      game:['Which view keeps the world state after the player turns?', 'The matching view shows the same world. The other one adds '+['a crafting table.','a torch.','an oak plank.'][i]],
      navigation:['Which image was taken closest to the reference camera pose?', 'Motion capture places the matching camera within a few centimeters of the reference, although the person has moved.'],
      traffic:['Which image still contains the same road user?', 'The matching frame is earlier in the sequence. In the other frame the road user has already left.'],
      physics:['Which view shows the same moment of the experiment?', 'The matching image shows the event from another camera. The other one comes from before the event.']},
    C:{
      science:['Which storm changed in a similar way around landfall?', 'Both storms crossed land and weakened. The other stayed offshore. This is an observed analogy, since nobody can intervene on a storm.'],
      robot:['Which transition repeats the effect of closing the gripper?', 'The arm moves in both options. Only the closed gripper brings the object with it.'],
      game:['Which player action matches the reference?', 'Both players turn left.|Both players move forward without turning.|Both players place a block. The other breaks one.'],
      physics:['Which transition repeats what happens in the reference?', 'Both taps open and fill the glass.|Both pieces of paper float, while the potato sinks.|The turntable rotates the teapot in the same direction.'],
      navigation:['Which camera movement matches the reference?', 'The camera moves left in both rooms.|The camera moves forward in both rooms.|The camera rotates right in both rooms.'],
      traffic:['Which driving maneuver matches the reference?', 'Both vehicles turn left.|Both vehicles turn right.|Both vehicles continue straight ahead.']},
    E:{
      science:['Which storm is closer to the wind speed of the goal?', 'The closer estimate differs by one knot. The frame nearest in time can still be the worse match.'],
      physics:['Which frame is further along toward the goal?', 'The matching frame is 85% of the way through the event, seen from another angle. The other is only 20% through.'],
      robot:['In which image is the object closer to the height in the goal?', 'The goal hides the arm. The closer object is already lifted, although the gripper is still visible.'],
      game:['Which visit is closer to the position and direction in the goal?', 'The player came back to a similar pose at another time. The frame nearest in time is further away.'],
      navigation:['Which view shares more of the scene with the goal?', 'Depth and pose give the closer view an overlap of 89%.|Depth and pose give the closer view an overlap of 87%.|Depth and pose give the closer view an overlap of 83%.'],
      traffic:['Which frame matches the following distance in the goal?|Which frame matches the following distance in the goal?|Which frame is closer to the stopping point in the goal?', 'The closer distance differs by only 0.3 m.|The closer distance differs by only 0.3 m.|The vehicle has reached the goal position, although the traffic has changed.']},
    F:{
      science:'The first storm strengthens by '+[55,35,30][i]+' knots in 24 hours. The other changes little.',
      game:'One player moves and the other stays put.|One player steps away and the other stays put.|One player breaks a block and the other stays put.',
      robot:'The gripper closes in one run and stays open in the other. Both fit the visible history.',
      traffic:'Cross traffic enters the second scene.|The second vehicle starts moving.|The second vehicle starts moving.',
      navigation:'Two similar camera paths separate in position or direction.',
      physics:'Two repetitions of the same setup end differently.'}};
  if (axis === 'B') return ['Both sequences pass through the same image. Which one skips more time between frames?',
    d === 'science' ? 'One samples the storm about every three hours, the other about every six.' : 'It is sampled at twice the interval of the other one.'];
  if (axis === 'D') return ['Frames 1 to 4 are the input. To predict frames 9 to 12, V-JEPA 2.1 g can jump there directly or first feed its own forecast of frames 5 to 8 back in. Which lands closer?', ''];
  if (axis === 'F') return ['The first eight frames are similar and then the futures separate. Does V-JEPA 2.1 g predict how they will differ?', pick(text.F[d])];
  return text[axis][d].map(pick);
}
const list = names => names.length < 2 ? names.join('') : names.slice(0, -1).join(', ')+' and '+names.at(-1);
const flipped = item => item.axis === 'B' && !item.takeaway && [...item.id].reduce((n, c) => n+c.charCodeAt(0), 0)%2 === 1;

/* Options, the right answer, one takeaway and the readings behind it. */
function lesson(item) {
  const names = Object.keys(item.scores ?? {}), S = item.scores ?? {};
  if (item.takeaway) return {options:item.choices, correct:item.correct, take:item.takeaway, rows:[], foot:'Source: the paper. These numbers cover the whole test and not only this image.'};
  const foot = 'One pilot example, separate from the evaluation. It says nothing about a model overall.';
  if ('ACE'.includes(item.axis)) {
    const good = names.filter(n => S[n]), bad = names.filter(n => !S[n]);
    return {options:['Option 1','Option 2'], correct:item.correct, foot, rows:names.map(n => [n, S[n] ? 'Right option' : 'Wrong option', S[n]]),
      take:!good.length ? `Every model chose Option ${2-item.correct}. Its features are closer to the ${item.axis === 'E' ? 'goal' : 'reference'}.` : !bad.length ? 'Every model chose the right option.' : `${list(good)} chose the right option. ${list(bad)} did not.`};
  }
  if (item.axis === 'B') {
    const good = names.filter(n => S[n] === 2);
    return {options:['Sequence 1','Sequence 2'], correct:flipped(item) ? 0 : 1, foot, rows:names.map(n => [n, S[n]+' of 2 right', S[n] === 2]),
      take:'The models had to match each history to its own continuation. '+(good.length === names.length ? 'All of them got both right.' : good.length ? `${list(good)} got both right. The others got one of two.` : 'Each got one of two right, as a model does when it gives the same answer twice.')};
  }
  if (item.axis === 'D') {
    const v = S['V-JEPA 2.1 g'], direct = v[0] > v[1], helped = names.filter(n => S[n][1] > S[n][0]);
    return {options:['The direct jump','Its own forecast, fed back'], correct:direct ? 0 : 1, foot:'Similarity to the recorded frames, direct and then fed back. 1 is identical. '+foot,
      rows:names.map(n => [n, S[n].map(x => x.toFixed(3)).join(' and '), null]),
      take:helped.length ? `Feeding the forecast back helps ${list(helped)} here and hurts the others.` : 'Feeding the forecast back moves every model further from what was recorded.'};
  }
  const v = S['V-JEPA 2.1 g'], weak = v !== null && v > .05;
  return {options:['Yes, clearly','Only weakly','Not at all'], correct:weak ? 1 : 2, foot:'Agreement between the predicted and the recorded difference. 1 is perfect and 0 is no relation. '+foot,
    rows:names.map(n => [n, S[n] === null ? 'Same prediction twice' : minus(S[n].toFixed(2)), null]),
    take:v === null ? 'The model never sees the hidden command. Both histories look the same to it, so it predicts the same future twice.'
      : weak ? 'Its two predictions differ in roughly the right direction, but most of the difference is missed.' : 'Its two predictions differ in a way that has almost nothing to do with what happened.'};
}

const ro = new ResizeObserver(entries => entries.forEach(({target}) => target.fit?.()));
function picture(asset, label, cover, eager) {
  const box = node(cover ? 'div' : 'button', {className:'visual'}), im = new Image();
  if (!cover) { box.type = 'button'; box.title = 'Enlarge or shrink'; box.setAttribute('aria-label', 'Enlarge '+label); }
  im.alt = cover ? '' : label; im.decoding = eager || !cover ? 'sync' : 'async'; im.draggable = false;
  im.loading = cover && !eager ? 'lazy' : 'eager';
  box.style.setProperty('--ratio', asset.w+'/'+asset.h);
  box.style.backgroundColor = asset.c;
  box.append(im);
  let width = 0, offset = 0, index = 0;
  box.frame = n => { index = Math.min(n, asset.n-1); im.style.transform = `translateX(${offset-index*width}px)`; };
  box.fit = () => {
    const w = box.clientWidth, h = box.clientHeight;
    if (!w || !h) return;
    const scale = (cover ? Math.max : Math.min)(w/asset.w, h/asset.h);
    width = asset.w*scale; offset = (w-width)/2;
    im.style.width = width*asset.n+'px'; im.style.height = scale*asset.h+'px'; im.style.top = (h-scale*asset.h)/2+'px';
    box.frame(index);
  };
  ro.observe(box);
  im.onerror = () => box.classList.add('broken');
  im.src = asset.src;
  return box;
}

function tile(item, eager) {
  const clip = item.shots[0][0], video = clip.n > 1;
  const card = node('button', {type:'button', className:'tile'});
  card.style.setProperty('--r', clip.w/clip.h);
  card.setAttribute('aria-label', `${item.title}. ${DOMAINS[item.domain]}, ${QUESTIONS[item.axis]}${item.schematic ? ', schematic' : ''}`);
  card.onclick = () => { opener = card; open(filtered.indexOf(item)); };
  const image = picture(clip, '', true, eager), still = video ? 6 : 0;
  image.frame(still);
  const tag = node('span', {className:'tag'}, node('i', {style:`background:${COLORS[item.domain]}`}), DOMAINS[item.domain]);
  card.append(image, tag, node('span', {className:'cap'}, node('b', {}, item.title), node('span', {}, item.schematic ? 'Schematic' : QUESTIONS[item.axis])));
  if (video) {
    const stop = () => { clearInterval(hover); image.frame(still); };
    card.onpointerenter = e => {
      if (e.pointerType === 'touch' || calm.matches) return;
      clearInterval(hover);
      let t = 0;
      image.frame(0);
      hover = setInterval(() => image.frame(++t%12), 170);
    };
    card.onpointerleave = stop;
  }
  return card;
}
function render(append) {
  clearInterval(hover);
  if (!append) {
    wall.querySelectorAll('.visual').forEach(p => ro.unobserve(p));
    wall.replaceChildren();
    limit = PAGE;
    filtered = items.filter(v => (!domain || v.domain === domain) && (!$('task').value || v.axis === $('task').value));
  }
  [...$('filters').children].forEach(b => b.setAttribute('aria-pressed', String(b.dataset.domain === domain)));
  const have = wall.querySelectorAll('.tile').length;
  let firstNew;
  for (const item of filtered.slice(have, limit)) {
    if (item.schematic && !wall.querySelector('.divide')) wall.append(node('p', {className:'divide'}, node('b', {}, 'Schematics. '),
      item.domain === 'navigation' && domain ? 'People walk through these three recordings, so we drew the scenes.' : 'We may not redistribute the driving and Minecraft recordings, and people walk through three of the indoor ones. The models saw the originals.'));
    const t = tile(item, have === 0 && wall.children.length < 8);
    firstNew ??= t;
    wall.append(t);
  }
  const count = wall.querySelectorAll('.tile').length;
  $('shown').textContent = filtered.length ? `${count} of ${filtered.length} examples` : 'No example for this combination.';
  $('more').hidden = count >= filtered.length;
  return firstNew;
}
for (const [key, name] of Object.entries({'':'All', ...DOMAINS})) {
  const b = node('button', {type:'button'});
  b.dataset.domain = key;
  if (key) b.append(node('i', {style:`background:${COLORS[key]}`}));
  b.append(name);
  b.onclick = () => { domain = key; render(); };
  $('filters').append(b);
}
for (const [k, t] of Object.entries(QUESTIONS)) $('task').add(new Option(`${k} ${t}`, k));
$('task').onchange = () => render();
$('more').onclick = () => { limit += PAGE; render(true)?.focus({preventScroll:true}); };
window.showGallery = (d, axis) => {
  domain = d; $('task').value = axis; render();
  $('gallery').scrollIntoView({behavior:calm.matches ? 'auto' : 'smooth'});
};

function stop() { clearInterval(playing); playing = null; $('play').textContent = 'Play'; }
function seek(n) {
  frame = n; $('seek').value = n; draw.forEach(p => p.frame(n));
  const part = filtered[current].axis === 'D' ? ['Input','Step 1','Step 2'][Math.floor(n/4)] : n < 8 ? 'History' : 'Future';
  $('frame').textContent = `${part}, frame ${n+1} of 12`;
  $('seek').setAttribute('aria-valuetext', $('frame').textContent);
}
$('seek').oninput = e => { stop(); seek(+e.target.value); };
$('play').onclick = () => {
  if (playing) return stop();
  if (frame === 11) seek(0);
  $('play').textContent = 'Pause';
  playing = setInterval(() => { seek(frame+1); if (frame >= 11) stop(); }, 260);
};

function answer(item, choice) {
  const l = lesson(item), box = $('explain'), reason = item.takeaway ? '' : content(item)[1];
  mark($('choicesCase'), choice, l.correct);
  if (item.axis === 'B' && !item.takeaway) document.querySelectorAll('#shots figcaption').forEach((c, j) => { c.textContent += (j === 1) !== flipped(item) ? ', long interval' : ', short interval'; });
  const verdict = choice === l.correct ? 'Right. ' : 'Not quite. ';
  box.replaceChildren(...(reason ? [node('p', {className:'verdict'}, verdict+reason)] : []), node('p', {className:'lesson'}, (reason ? '' : verdict)+l.take));
  if (l.rows.length) box.append(node('ul', {className:'readings'}, ...l.rows.map(([n, v, ok]) => node('li', ok === null ? {} : {className:ok ? 'ok' : 'no'}, n, node('b', {}, v)))));
  box.append(node('p', {className:'note'}, l.foot));
  box.hidden = false;
  box.focus({preventScroll:true});
  box.scrollIntoView({block:'nearest', behavior:calm.matches ? 'auto' : 'smooth'});
}
function open(i) {
  stop(); clearInterval(hover);
  current = (i+filtered.length)%filtered.length;
  const item = filtered[current], a = item.axis;
  $('caseCount').textContent = `${current+1} of ${filtered.length}`;
  $('caseTitle').textContent = item.title;
  $('meta').replaceChildren(node('i', {style:`background:${COLORS[item.domain]}`}), `${DOMAINS[item.domain]}, question ${a} ${QUESTIONS[a]}. ${item.schematic ? 'Drawing of a scene from' : 'Source:'} ${item.source}`);
  $('question').textContent = item.question ?? content(item)[0];
  $('drawn').hidden = !item.schematic;
  $('drawn').textContent = 'Schematic. This drawing explains the task. The models saw the original frames, which we do not show here.';
  const shots = $('shots');
  draw.forEach(p => ro.unobserve(p)); draw = [];
  shots.replaceChildren(); shots.className = '';
  const rows = flipped(item) ? item.shots.slice().reverse() : item.shots;
  shots.style.setProperty('--columns', rows.length);
  shots.dataset.count = rows.length;
  shots.dataset.pair = rows[0].length > 1;
  const legends = item.labels ?? (a === 'B' || a === 'F' ? ['Sequence 1','Sequence 2'] : a === 'D' ? [item.schematic ? 'Schematic sequence' : item.domain === 'robot' ? 'Simulated sequence' : 'Recorded sequence'] : [a === 'E' ? 'Goal' : 'Reference','Option 1','Option 2']);
  rows.forEach((row, j) => {
    const fig = node('figure', {}, node('figcaption', {}, legends[j]));
    row.forEach((asset, k) => {
      const when = a === 'C' && row.length > 1 ? k ? 'After' : 'Before' : '';
      const p = picture(asset, `${item.title}, ${legends[j]}${when ? ', '+when.toLowerCase() : ''}`);
      if (when) p.append(node('span', {className:'when'}, when));
      p.onclick = () => {
        const on = shots.classList.toggle('zoomed');
        fig.classList.toggle('focus', on); p.classList.toggle('enlarged', on);
        draw.forEach(d => d.fit());
      };
      draw.push(p); fig.append(p);
    });
    shots.append(fig);
  });
  const video = rows[0][0].n > 1;
  dialog.querySelector('.inside').classList.toggle('solo', rows.length === 1);
  $('controls').hidden = !video;
  $('explain').hidden = true;
  bubbles($('choicesCase'), lesson(item).options, k => answer(item, k));
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
  draw.forEach(p => p.fit());
  if (video) { seek(calm.matches ? 7 : 0); if (!calm.matches) $('play').onclick(); }
}
$('prev').onclick = () => open(current-1);
$('next').onclick = () => open(current+1);
$('close').onclick = () => dialog.close();
dialog.onclose = () => { stop(); draw.forEach(p => ro.unobserve(p)); draw = []; opener?.isConnected && opener.focus({preventScroll:true}); };
dialog.onclick = e => {
  if (e.target !== dialog) return;
  const r = dialog.getBoundingClientRect();
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
};
dialog.addEventListener('keydown', e => {
  if (e.target === $('seek')) return;
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); open(current+(e.key === 'ArrowLeft' ? -1 : 1)); }
});

/* Band under the opening figure. */
const BAND = [['A-science-2',0],['eval-bridge-1',0],['A-physics-1',0],['eval-craft-1',0],['E-navigation-2',2],['C-robot-3',2],['E-physics-3',0],['F-science-1',0],['eval-bridge-2',0],['C-physics-3',2]];
$('band').append(...BAND.map(([id, k]) => {
  const item = byKey.get(id), m = item.shots[k].at(-1), b = node('button', {type:'button'});
  b.setAttribute('aria-label', `${item.title}, ${DOMAINS[item.domain]}. Open the question`);
  b.style.setProperty('--r', m.w/m.h);
  const p = picture(m, '', true, true);
  p.frame(m.n > 1 ? 7 : 0);
  b.append(p);
  b.onclick = () => { domain = ''; $('task').value = ''; render(); opener = b; open(filtered.indexOf(item)); };
  return b;
}));
render();
})();
