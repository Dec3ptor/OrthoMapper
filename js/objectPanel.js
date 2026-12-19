import {newGroups,grow,bounds,objectStyle,encodeGroups,decodeGroups} from './objects.js';
import {snapIndex} from './splatMeasure.js';
import {modelScale} from './measurePanel.js';
import {writeDotSplat} from './splatfile.js';

import {detectSurfaces,outline,terrain,obj} from './siteGeometry.js';

const saved=new WeakMap();
function download(blob,name) {
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}

export function objectPanel(root,scene) {
  const start=document.createElement('button'),panel=document.createElement('section');
  start.hidden=panel.hidden=true;
  start.className='btn small sm-start';start.textContent='Surfaces & objects';
  root.querySelector('.v3-bar').prepend(start);
  panel.className='sm-panel om-objects';
  panel.innerHTML=`
    <div class="sm-row"><select aria-label="Saved objects" data-list></select>
    <button data-new>New</button><button data-name>Rename</button><button data-close>Done</button></div>
    <div class="sm-row"><select aria-label="Selection tool" data-mode>
      <option value="pick">Pick surface</option><option value="grow">Tap to grow</option><option value="paint">Brush</option>
      <option value="lasso">Lasso</option><option value="erase">Erase</option><option value="orbit">Orbit</option></select>
      <label>Size <input type="range" min="4" max="25" value="10" aria-label="Selection size"></label>
      <button data-undo>Undo</button><button data-clear>Clear</button></div>
    <div class="sm-row"><button data-detect>Detect surfaces</button><button data-hull>Outline</button><button data-json hidden>Save outline</button>
    <select data-mesh aria-label="Estimated mesh"><option value="low">Lower terrain</option><option value="high">Upper surface</option></select><button data-obj>Save OBJ</button></div>
    <output aria-live="polite"></output>
    <div class="sm-row"><button data-hide>Hide</button><button data-solo>Isolate</button>
      <button data-mark>Highlight</button><input type="color" value="#eb8d46" aria-label="Object colour">
      <button data-reset>Original colour</button></div>
    <div class="sm-row"><button data-save>Save groups</button><button data-load>Load groups</button>
      <input type="file" accept=".omsemantic" hidden><button data-export>Export object</button></div>
    <small></small>`;
  const ink=document.createElement('canvas');
  ink.className='om-ink';ink.hidden=true;
  root.append(ink,panel);
  const $=key=>panel.querySelector('[data-'+key+']'),list=$('list'),mode=$('mode');
  const output=panel.querySelector('output'),colour=panel.querySelector('[type=color]');
  const file=panel.querySelector('[type=file]'),size=panel.querySelector('[type=range]');
  let state,source,previous,stroke,solo=false,mark=true;
  const active=()=>!panel.hidden;
  const id=()=>Number(list.value);
  const current=()=>state.groups[id()];
  function select(i){
    list.replaceChildren(...state.groups.slice(1).map((g,j)=>new Option(g.name,j+1)));
    list.value=String(i);
    previous=null;solo=false;mark=true;
    refresh();
  }
  function guide(){
    panel.querySelector('small').textContent=(mode.value==='pick'?'Tap a detected patch. Angles are approximate. Mesh exports use visible heights, including obstacles. ':mode.value==='grow'?'Tap a surface, drag to orbit. Size adjusts growth. ':
      mode.value==='orbit'?'Drag to inspect the group. ':'Paint through all depths. Use Orbit to check the back. ')+
      'Save groups before leaving. Done restores the original view.';
  }
  let hull;
  function showHull(){
    const s=scene();
    if(!s||!hull)return;
    ink.width=root.clientWidth;ink.height=root.clientHeight;ink.hidden=false;
    ctx.beginPath();ctx.strokeStyle='#ffdc76';ctx.lineWidth=2;
    const p=[];
    for(const v of hull.points){
      if(!s.project(...v,p)){ink.hidden=true;return;}
      ctx.lineTo(p[0],p[1]);
    }
    ctx.closePath();ctx.stroke();
  }
  $('detect').onclick=async()=>{
    const s=scene();if(!s)return;
    if(state.labels.some(Boolean)&&!confirm('Replace current groups with detected surfaces? Save any edits first.'))return;
    s.paint(null);
    output.textContent='Fitting planes…';
    await new Promise(r=>setTimeout(r,45));
    if(source!==s.S||!active())return;
    try{
      const next=detectSurfaces(s,Number(size.value)/10);
      if(next.groups.length<2)throw Error('No connected planes. Try a smaller Size.');
      state=next;saved.set(source,state);mode.value='pick';select(1);
      output.textContent=(state.groups.length-1)+' surfaces · '+output.textContent;
    }catch(e){refresh();output.textContent=e.message;}
  };
  $('hull').onclick=()=>{
    const s=scene(),scale=modelScale(source)||1;
    hull=outline(source,state.labels,id());
    if(!hull){output.textContent='Select a larger, flatter patch for an outline.';return;}
    $('json').hidden=false;showHull();
    const unit=s.metric||modelScale(source)?'m':'u';
    output.textContent='Convex outline ≈ '+(hull.area*scale*scale).toFixed(2)+' '+unit+'² · Includes gaps and recesses';
  };
  $('json').onclick=()=>{
    const scale=modelScale(source)||1;
    download(new Blob([JSON.stringify({name:current().name,frame:'local Z up',unit:scene().metric||modelScale(source)?'m':'u',
      convexArea:hull.area*scale*scale,outline:hull.points.map(p=>p.map(x=>x*scale))})]),'outline.json');
  };
  $('obj').onclick=()=>{
    try{
      const mesh=terrain(scene(),$('mesh').value==='low');
      if(!mesh.faces.length)throw Error('Too few neighbouring samples for a mesh.');
      download(obj(mesh,modelScale(source)||1),$('mesh').value+'-estimate.obj');
      output.textContent=mesh.faces.length+' triangles · Visible heights only. Obstructed ground is unknown.';
    }catch(e){output.textContent=e.message;}
  };
  function refresh(){
    hull=null;ink.hidden=$('json').hidden=true;
    const s=scene(); if(!s||s.S!==source)return close();
    const scale=modelScale(source), u=s.metric||scale?'m':'u';
    const {count,dimensions}=bounds(source,state.labels,id(),scale||1);
    output.textContent=count.toLocaleString()+' splats'+(count?' · XYZ bounds '+dimensions.map(v=>+v.toFixed(3)).join(' × ')+' '+u:'');
    $('export').disabled=!count;$('undo').disabled=!previous;
    $('hide').textContent=current().hidden?'Show':'Hide';
    $('solo').textContent=solo?'Show all':'Isolate';
    $('mark').setAttribute('aria-pressed',String(mark));
    colour.value=current().colour||'#eb8d46';
    guide();
    s.paint(objectStyle(state,id(),solo,mark));
  }
  function close(){
    if(!active())return;
    panel.hidden=ink.hidden=true;hull=null;root.classList.remove('sm-open');
    const s=scene(),same=s?.S===source;
    state=previous=source=stroke=null;
    if(same)s.paint(null);
  }
  function draw(){
    const s=scene();
    start.hidden=!s;
    if(active()&&s?.S!==source)close();else if(active()&&hull&&!stroke)showHull();
  }
  start.onclick=()=>{
    const s=scene();if(!s)return;
    source=s.S;state=saved.get(source)||newGroups(s.n);saved.set(source,state);
    root.classList.add('sm-open');panel.hidden=false;mode.value=state.groups.length>2?'pick':'grow';select(1);
  };
  list.onchange=()=>select(id());
  $('new').onclick=()=>{
    if(state.groups.length>=1024)return;
    const name=prompt('Object name or class','Object '+state.groups.length)?.trim();
    if(name){state.groups.push({name:name.slice(0,80)});select(state.groups.length-1);}
  };
  $('name').onclick=()=>{
    const name=prompt('Object name or class',current().name)?.trim();
    if(name){current().name=name.slice(0,80);select(id());}
  };
  mode.onchange=refresh;
  $('close').onclick=close;
  $('undo').onclick=()=>{if(previous){state.labels=previous;previous=null;refresh();}};
  $('clear').onclick=()=>{
    previous=state.labels.slice();
    for(let i=0;i<state.labels.length;i++)if(state.labels[i]===id())state.labels[i]=0;
    refresh();
  };
  $('hide').onclick=()=>{current().hidden=!current().hidden;solo=false;refresh();};
  $('solo').onclick=()=>{solo=!solo;current().hidden=false;refresh();};
  $('mark').onclick=()=>{mark=!mark;refresh();};
  colour.onchange=()=>{current().colour=colour.value;mark=false;refresh();};
  $('reset').onclick=()=>{delete current().colour;mark=false;refresh();};
  $('save').onclick=()=>download(encodeGroups(source,state),'objects.omsemantic');
  $('load').onclick=()=>file.click();
  file.onchange=async()=>{
    const f=file.files[0],s=scene();file.value='';
    if(!f||!s)return;
    try{
      const next=await decodeGroups(f,s.S,s.n);
      if(source!==s.S||!confirm('Replace the current groups with this saved set?'))return;
      state=next;saved.set(source,state);select(1);
    }catch(e){output.textContent=e.message;}
  };
  $('export').onclick=()=>{
    const {count}=bounds(source,state.labels,id());
    if(!count)return;
    try{
      const indices=new Uint32Array(count);
      let j=0;
      for(let i=0;i<state.labels.length;i++)if(state.labels[i]===id())indices[j++]=i;
      const tint=current().colour ? [1,3,5].map(k=>parseInt(current().colour.slice(k,k+2),16)/255) : null;
      download(writeDotSplat(source,count,indices,tint),current().name.replace(/[^a-z0-9_-]/gi,'_')+'.splat');
    }catch(e){output.textContent=e.message;}
  };
  function point(e){
    const box=scene().canvas.getBoundingClientRect();
    return [e.clientX-box.left,e.clientY-box.top];
  }
  const ctx=ink.getContext('2d',{willReadFrequently:true});
  root.addEventListener('pointerdown',e=>{
    if(!active()||e.target!==scene()?.canvas||mode.value==='orbit'||e.button!==0)return;
    if(!e.isPrimary){stroke=null;ink.hidden=true;if(!['grow','pick'].includes(mode.value))e.stopPropagation();return;}
    const [x,y]=point(e);
    stroke={x,y,pointer:e.pointerId};
    if(['grow','pick'].includes(mode.value))return;
    e.stopPropagation();e.target.setPointerCapture(e.pointerId);
    ink.width=root.clientWidth;ink.height=root.clientHeight;ink.hidden=false;
    ctx.lineWidth=mode.value==='lasso'?2:Number(size.value)*3;
    ctx.lineJoin=ctx.lineCap='round';ctx.fillStyle=ctx.strokeStyle='#4bf5d4';
    ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+.01,y);ctx.stroke();
  },true);
  root.addEventListener('pointermove',e=>{
    if(!stroke||stroke.pointer!==e.pointerId||!scene())return;
    const [x,y]=point(e);
    if(['grow','pick'].includes(mode.value)){
      if(Math.hypot(x-stroke.x,y-stroke.y)>6)stroke=null;
    }else{e.stopPropagation();ctx.lineTo(x,y);ctx.stroke();}
  },true);
  root.addEventListener('pointercancel',()=>{stroke=null;ink.hidden=true;},true);
  root.addEventListener('pointerup',e=>{
    if(!stroke||stroke.pointer!==e.pointerId)return;
    const s=scene(),{x,y}=stroke;stroke=null;ink.hidden=true;
    if(!s||s.S!==source)return;
    const labels=state.labels,group=id();
    if(['grow','pick'].includes(mode.value)){
      const seed=snapIndex(s,x,y,15);
      if(mode.value==='pick'){
        if(seed>=0&&labels[seed])select(labels[seed]);else output.textContent='No detected patch at that point.';
        return;
      }
      if(seed<0 || (labels[seed]&&labels[seed]!==group)){
        output.textContent='Tap an unassigned surface or this object.';return;
      }
      previous=labels.slice();
      grow(s,seed,labels,group,Number(size.value)/10);
    }else{
      if(mode.value==='lasso'){ctx.closePath();ctx.fill();}
      const w=ink.width,h=ink.height,mask=ctx.getImageData(0,0,w,h).data,p=[];
      previous=labels.slice();
      for(let i=0;i<s.n;i++){
        const o=i*16;
        if(mode.value==='erase'?labels[i]!==group:labels[i]||!s.visible(i)||source[o+3]<-2)continue;
        if(!s.project(source[o],source[o+1],source[o+2],p))continue;
        const a=Math.floor(p[0]),b=Math.floor(p[1]);
        if(a>=0&&a<w&&b>=0&&b<h&&mask[4*(b*w+a)+3])labels[i]=mode.value==='erase'?0:group;
      }
      ink.width=ink.height=1;
    }
    current().hidden=false;solo=false;mark=true;refresh();
  },true);
  return {active,close,draw};
}
