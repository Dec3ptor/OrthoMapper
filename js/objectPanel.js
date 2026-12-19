import {newGroups,grow,bounds,objectStyle,encodeGroups,decodeGroups} from './objects.js';
import {snapIndex} from './splatMeasure.js';
import {modelScale} from './measurePanel.js';
import {writeDotSplat} from './splatfile.js';

const saved=new WeakMap();
function download(blob,name) {
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}

export function objectPanel(root,scene) {
  const start=document.createElement('button'),panel=document.createElement('section');
  start.hidden=panel.hidden=true;
  start.className='btn small sm-start';start.textContent='Objects';
  root.querySelector('.v3-bar').prepend(start);
  panel.className='sm-panel om-objects';
  panel.innerHTML=`
    <div class="sm-row"><select aria-label="Saved objects" data-list></select>
    <button data-new>New</button><button data-name>Rename</button><button data-close>Done</button></div>
    <div class="sm-row"><select aria-label="Selection tool" data-mode>
      <option value="grow">Tap to grow</option><option value="paint">Brush</option>
      <option value="lasso">Lasso</option><option value="erase">Erase</option><option value="orbit">Orbit</option></select>
      <label>Size <input type="range" min="4" max="25" value="10" aria-label="Selection size"></label>
      <button data-undo>Undo</button><button data-clear>Clear</button></div>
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
    panel.querySelector('small').textContent=(mode.value==='grow'?'Tap a surface, drag to orbit. Size adjusts growth. ':
      mode.value==='orbit'?'Drag to inspect the group. ':'Paint through all depths. Use Orbit to check the back. ')+
      'Save groups before leaving. Done restores the original view.';
  }
  function refresh(){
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
    panel.hidden=ink.hidden=true;root.classList.remove('sm-open');
    const s=scene(),same=s?.S===source;
    state=previous=source=stroke=null;
    if(same)s.paint(null);
  }
  function draw(){
    const s=scene();
    start.hidden=!s;
    if(active()&&s?.S!==source)close();
  }
  start.onclick=()=>{
    const s=scene();if(!s)return;
    source=s.S;state=saved.get(source)||newGroups(s.n);saved.set(source,state);
    root.classList.add('sm-open');panel.hidden=false;mode.value='grow';select(1);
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
  mode.onchange=guide;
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
    if(!e.isPrimary){stroke=null;ink.hidden=true;if(mode.value!=='grow')e.stopPropagation();return;}
    const [x,y]=point(e);
    stroke={x,y,pointer:e.pointerId};
    if(mode.value==='grow')return;
    e.stopPropagation();e.target.setPointerCapture(e.pointerId);
    ink.width=root.clientWidth;ink.height=root.clientHeight;ink.hidden=false;
    ctx.lineWidth=mode.value==='lasso'?2:Number(size.value)*3;
    ctx.lineJoin=ctx.lineCap='round';ctx.fillStyle=ctx.strokeStyle='#4bf5d4';
    ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+.01,y);ctx.stroke();
  },true);
  root.addEventListener('pointermove',e=>{
    if(!stroke||stroke.pointer!==e.pointerId||!scene())return;
    const [x,y]=point(e);
    if(mode.value==='grow'){
      if(Math.hypot(x-stroke.x,y-stroke.y)>6)stroke=null;
    }else{e.stopPropagation();ctx.lineTo(x,y);ctx.stroke();}
  },true);
  root.addEventListener('pointercancel',()=>{stroke=null;ink.hidden=true;},true);
  root.addEventListener('pointerup',e=>{
    if(!stroke||stroke.pointer!==e.pointerId)return;
    const s=scene(),{x,y}=stroke;stroke=null;ink.hidden=true;
    if(!s||s.S!==source)return;
    const labels=state.labels,group=id();
    if(mode.value==='grow'){
      const seed=snapIndex(s,x,y,15);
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
