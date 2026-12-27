(() => {
const items=data.gallery;
const names={robot:'Robotics',physics:'Physics',science:'Storms',traffic:'Driving',navigation:'Indoor',game:'Games'};
const colors={robot:'#bfaaff',physics:'#ffb16e',science:'#77d6ff',traffic:'#ffe488',navigation:'#ff9eae',game:'#88e0ab'};
const tasks={A:'State discrimination',B:'History',C:'Action consequences',D:'Prediction reuse',E:'Goal choice',F:'Diverging futures'};
const $=id=>document.getElementById(id), wall=$('wall'), dialog=$('viewer');
const widths=[4,4,3,5,4,4,5,3,5,3,5,4,3,4,4,5,3,5,4,3];
const motion=matchMedia('(prefers-reduced-motion: reduce)');
let domain='', order=items.slice(), filtered=[], limit=20, current=0, hover, playing, frame=0, draw=[];
function content(item){
 const {axis:a,domain:d}=item,i=Number(item.id.slice(-1))-1;
 const hints={
 A:{
 science:['Which storm has the closest maximum wind speed?','The closer wind estimate comes from a different storm. Reference and match are '+['86 and 85','143 and 141','118 and 117'][i]+' knots.'],
 robot:['Which camera view shows the same lift?','The object is raised in the matching view. In the other image it is still resting on the counter.'],
 game:['Which view preserves the world state after the player turns?','The matching view preserves the same world. The alternative adds '+['a crafting table.','a torch.','an oak plank.'][i]],
 navigation:['Which image was captured closest to the reference camera pose?','Motion capture places the matching camera within a few centimeters of the reference, even though the person has moved.'],
 traffic:['Which image still contains the same road user?','The matching frame is earlier in the sequence. The road user has already left the scene in the other frame.'],
 physics:['Which view captures the same moment in the experiment?','The matching image shows the event from another camera. The distractor comes from before the event.']},
 C:{
 science:['Which storm underwent a similar change around landfall?','Both storms crossed land and weakened. The other stayed offshore. This observational analogy is a pilot example. There is no controlled action test for storms.'],
 robot:['Which transition repeats the effect of closing the gripper?','The arm moves in both alternatives. Only the closed gripper brings the object with it.'],
 game:['Which player action matches the reference?','Both players turn left.|Both players move forward without turning.|Both players place a block instead of breaking one.'],
 physics:['Which transition repeats the operation in the reference?','Both taps open and fill the glass.|Both pieces of paper float, while the potato sinks.|The turntable rotates the teapot in the same direction.'],
 navigation:['Which camera movement matches the reference?','The camera translates left in both rooms.|The camera moves forward in both rooms.|The camera rotates right in both rooms.'],
 traffic:['Which driving maneuver matches the reference?','Both vehicles turn left.|Both vehicles turn right.|Both vehicles continue straight ahead.']},
 E:{
 science:['Which observation is closer to the target wind speed?','The closer estimate differs by just one knot. A nearer timestamp can still give a worse match.'],
 physics:['Which frame shows more progress toward the final state?','The matching frame is 85% of the way through the event, seen from another angle. The other is only 20% through.'],
 robot:['Which object is closer to the target height?','The goal hides the arm. The closer object is already lifted even though the gripper is still visible.'],
 game:['Which visit is closer to the target position and orientation?','The player returned to a similar pose later or earlier in the recording. The nearby timestamp puts the player further away.'],
 navigation:['Which view overlaps more with the goal?','Depth and pose measurements give the closer view an overlap of 89%.|Depth and pose measurements give the closer view an overlap of 87%.|Depth and pose measurements give the closer view an overlap of 83%.'],
 traffic:['Which frame better matches the target following distance?|Which frame better matches the target following distance?|Which frame is closer to the target stopping point?','The closer distance differs by only 0.3 m.|The closer distance differs by only 0.3 m.|The vehicle has reached the target position, even though traffic has changed.']},
 F:{
 science:'The first storm strengthens by '+[55,35,30][i]+' knots in 24 hours. The other changes comparatively little.',
 game:'One player moves and the other stays put.|One player steps away and the other stays put.|One player breaks a block and the other stays put.',
 robot:'The gripper closes in one rollout and stays open in the other. Both actions are compatible with the visible history.',
 traffic:'Cross traffic enters the second scene.|The second vehicle starts moving.|The second vehicle starts moving.',
 navigation:'Similar camera paths separate in position or orientation. The recording provides two observed trajectories.',
 physics:'Two repetitions of the same physical setup produce different outcomes. Both are recorded observations.'}
};
 const pick=s=>s.includes('|')?s.split('|')[i]:s;
 if(a==='B')return ['Can you see the difference in cadence when both histories end on the same image?',d==='science'?'The first sequence samples the storm at roughly three-hour intervals. The second uses roughly six-hour intervals.':'The first history continues at the shorter sampling interval. The second uses twice the sampling interval.'];
 if(a==='D')return ['How well does a prediction survive a second step?','Frames 1–4 are the input. Frames 5–8 and 9–12 are the two recorded targets. The numbers compare a direct jump to step two with feeding the first prediction back into the model.'];
 if(a==='F')return ['How can similar histories lead to different outcomes?',pick(hints.F[d])];
 const [q,r]=hints[a][d];
 return [pick(q),pick(r)];
}
function button(label,action){
 const node=document.createElement('button');node.type='button';node.textContent=label;node.onclick=action;return node;
}
function element(tag,cls,text){
 const el=document.createElement(tag);el.className=cls;if(text!=null)el.textContent=text;return el;
}
const ro=new ResizeObserver(entries=>entries.forEach(({target})=>target.fit?.()));
function picture(asset,label,cover=false){
 const box=element(cover?'div':'button','visual'),im=new Image();
 if(!cover){box.type='button';box.title='Enlarge or restore image';box.setAttribute('aria-label','Enlarge or restore '+label)}
 im.alt=label;im.decoding='async';im.draggable=false;
 if(cover)im.loading='lazy';
 box.style.setProperty('--ratio',asset.w+'/'+asset.h);
 box.append(im);
 let width=0, offset=0, index=0;
 box.frame=n=>{index=Math.min(n,asset.n-1);im.style.transform='translateX('+(offset-index*width)+'px)'};
 box.fit=()=>{
  const w=box.clientWidth,h=box.clientHeight;
  if(!w||!h)return;
  const scale=(cover?Math.max:Math.min)(w/asset.w,h/asset.h);
  width=asset.w*scale;offset=(w-width)/2;
  im.style.width=width*asset.n+'px';im.style.height=scale*asset.h+'px';
  im.style.top=(h-scale*asset.h)/2+'px';im.style.left='0px';
  box.frame(index);
 };
 // Clip the neighboring frames if the container is wider than the source.
 if(asset.n>1&&!cover) {
   const fit=box.fit;box.fit=()=>{fit();box.style.clipPath='inset(0 '+Math.max(0,offset-.1)+'px)'};
 }
 ro.observe(box);im.src=asset.src;return box;
}
const svg=(video)=>'<svg viewBox="0 0 16 16" aria-hidden="true">'+(video?'<path d="M3 1.7 14 8 3 14.3Z" fill="currentColor"/>':'<g fill="none" stroke="currentColor" stroke-width="1.5"><rect x="4.5" y="2" width="10" height="10" rx="2"/><path d="M1.5 5v8q0 2 2 2H11"/></g>')+'</svg>';
function tile(item,i){
 const clip=item.shots[0][0],video=clip.n>1;
 const card=button('',()=>open(i));
 card.className='tile';card.dataset.id=item.id;
 card.setAttribute('aria-label',item.title+' · '+names[item.domain]+' · '+tasks[item.axis]);
 card.style.setProperty('--dot',colors[item.domain]);card.style.setProperty('--span',widths[i%20]);
 const image=picture(clip,'',true);
 const start=video?6:0;image.frame(start);
 const caption=element('span','description'),meta=element('span','cardMeta');
 meta.append(document.createElement('i'),names[item.domain]+(item.schematic?' · Diagram':''));caption.append(meta,element('b','',item.title));
 const icon=element('span','corner');
 icon.innerHTML=svg(video)+(video?'12':item.shots.flat().length);
 icon.title=video?'12 frames':'Comparison images';
 card.append(image,caption,icon);
 if(video){
   const stop=()=>{clearInterval(hover);image.frame(start)};
   card.onpointerenter=e=>{
      if(e.pointerType==='touch'||motion.matches)return;
      clearInterval(hover);let t=0;image.frame(0);
      hover=setInterval(()=>image.frame(++t%12),170);
   };
   card.onpointerleave=stop;
 }
 return card;
}
function render(append=false){
 clearInterval(hover);
 if(!append){
   wall.querySelectorAll('.visual').forEach(p=>ro.unobserve(p));wall.replaceChildren();
   limit=20;
   filtered=order.filter(v=>(!domain||v.domain===domain)&&(!$('task').value||v.axis===$('task').value));
 }
 [...$('filters').children].forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.domain===domain)));
 for(let i=wall.children.length;i<Math.min(limit,filtered.length);i++)wall.append(tile(filtered[i],i));
 $('shown').textContent=wall.children.length+' of '+filtered.length+' examples';
 $('more').hidden=wall.children.length===filtered.length;
}
for(const [key,name] of Object.entries({'':'All',...names})){
 const b=button('',()=>{domain=key;render()});b.dataset.domain=key;
 if(key){b.style.setProperty('--dot',colors[key]);b.append(document.createElement('i'))}
 b.append(name);if(!key)b.append(element('span','',items.length));
 $('filters').append(b);
}
for(const [k,t] of Object.entries(tasks))$('task').add(new Option(k+' · '+t,k));
$('task').onchange=()=>render();
$('more').onclick=()=>{limit+=20;render(true)};
$('shuffle').onclick=()=>{
 for(let i=order.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
 render();
};
function stop(){clearInterval(playing);playing=null;$('play').textContent='Play'}
function seek(n){
 frame=n;$('seek').value=n;draw.forEach(p=>p.frame(n));
 const d=filtered[current].axis==='D';
 const state=d?['Input','Step 1','Step 2'][Math.floor(n/4)]:n<8?'History':'Future';
 $('frame').textContent=state+' · '+(n+1)+' / 12';
}
function toggle(){
 if(playing){stop();return}
 if(frame===11)seek(0);
 $('play').textContent='Pause';
 playing=setInterval(()=>{seek(frame+1);if(frame>=11)stop()},260);
}
$('seek').oninput=e=>{stop();seek(+e.target.value)};
$('play').onclick=toggle;
function reveal(item,reason,choice){

 const a=item.axis;
 if(item.correct!==null){
   const correct='Option '+(item.correct+1);
   $('verdict').textContent=choice===null?correct:choice===item.correct?'Correct · '+correct:'The match is '+correct;
 }else $('verdict').textContent=a==='F'?'Both futures were observed':a==='D'?'Two-step comparison':'Matching the sampling interval';
 $('reason').textContent=reason;
 $('readings').replaceChildren();
 for(const [name,score] of Object.entries(item.scores)){
   const tag=element('div','',name);
   const result=a==='D'?score.map(x=>x.toFixed(3)).join(' → '):a==='B'?score+' / 2 correct':a==='F'?(score==null?'No direction':score.toFixed(3)):score?'Match':'Miss';
   tag.append(element('b','',result));$('readings').append(tag);
 }
 $('measure').textContent=({
 A:'Choice by pooled feature distance across images.',
 B:'Correct continuations out of two choices. A paired pass requires both.',
 C:'Match between changes in pooled features. Logged transitions alone cannot establish causality.',
 D:'Cosine to the second target, direct → recursive. Higher is closer.',
 E:'Choice by spatially aligned feature distance to the goal.',
 F:'Cosine between predicted and observed difference vectors. Identical predictions have no direction. This is a diagnostic of separation, not a probability estimate.'
 })[a]+' These readings apply to this pilot trial only.';
 $('explain').hidden=false;
 $('choicesCase').replaceChildren();
 if(dialog.scrollHeight>dialog.clientHeight)dialog.scrollTo({top:dialog.scrollHeight,behavior:motion.matches?'instant':'smooth'});
}
function open(i){
 stop();clearInterval(hover);current=(i+filtered.length)%filtered.length;
 const item=filtered[current],a=item.axis;
 const [q,r]=content(item);
 $('caseCount').textContent='Pilot example  '+(current+1)+' / '+filtered.length;
 $('caseTitle').textContent=item.title;
 $('meta').replaceChildren(element('i',''),names[item.domain]+'  ·  '+item.source+'  /  '+a+'  '+tasks[a]);
 $('meta').style.setProperty('--dot',colors[item.domain]);$('question').textContent=q;
 const shots=$('shots');
 draw.forEach(p=>ro.unobserve(p));draw=[];shots.replaceChildren();shots.className='';
 shots.dataset.type=a;shots.dataset.domain=item.domain;shots.style.setProperty('--columns',item.shots.length);
 const legends=a==='B'?['Short interval','Long interval']:a==='D'?['Recorded sequence']:a==='F'?['Sequence 1','Sequence 2']:[a==='E'?'Goal':'Reference','Option 1','Option 2'];
 item.shots.forEach((row,j)=>{
   const fig=document.createElement('figure');fig.append(element('figcaption','',legends[j]));
   row.forEach((asset,k)=>{
     const tag=k?'After':'Before';
     const p=picture(asset,item.title+' — '+legends[j]+(a==='C'?' '+tag:''));
     if(a==='C')p.append(element('span','tag',tag));
     p.onclick=()=>{
       const enlarged=shots.classList.toggle('zoomed');
       fig.classList.toggle('zoomFocus',enlarged);p.classList.toggle('enlarged',enlarged);
       draw.forEach(d=>d.fit());
     };
     draw.push(p);fig.append(p);
   });shots.append(fig);
 });
 const video=item.shots[0][0].n>1;
 $('controls').hidden=!video;
 $('explain').hidden=true;
 const buttons=$('choicesCase');buttons.replaceChildren();
 if(!video)for(const v of [0,1])buttons.append(button('Option '+(v+1),()=>reveal(item,r,v)));
 buttons.append(button(video?'Show interpretation & scores':'Reveal answer',()=>reveal(item,r,null)));
 if(!dialog.open)dialog.showModal();
 dialog.scrollTop=0;
 draw.forEach(p=>p.fit());
 if(video){seek(motion.matches?7:0);if(!motion.matches)toggle()}
}
$('prev').onclick=()=>open(current-1);
$('next').onclick=()=>open(current+1);
$('close').onclick=()=>dialog.close();
dialog.onclose=()=>{stop();draw.forEach(p=>ro.unobserve(p));draw=[]};
dialog.onclick=e=>{
 if(e.target!==dialog)return;
 const rect=dialog.getBoundingClientRect();
 if(e.clientX<rect.left||e.clientX>rect.right||e.clientY<rect.top||e.clientY>rect.bottom)dialog.close();
};
dialog.addEventListener('keydown',e=>{
 if(e.target===$('seek'))return;
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();open(current+(e.key==='ArrowLeft'?-1:1))}
});
render();
})();
