import {segment,calibrate,footprint,section,volume,snap} from './splatMeasure.js';

const fmt=n=>n.toLocaleString(undefined,{maximumFractionDigits:3});
const scales=new WeakMap();
export const modelScale=S=>scales.get(S);
export function measurePanel(root,getScene) {
  const start=document.createElement('button');
  start.className='btn small sm-start';
  start.hidden=true;
  start.textContent='Measure';
  root.querySelector('.v3-bar').prepend(start);
  const panel=document.createElement('section');
  panel.className='sm-panel';
  panel.hidden=true;
  panel.innerHTML=`
    <div class="sm-row">
      <select aria-label="Measurement">
        <option value="line">Distance &amp; slope</option><option value="area">Area</option>
        <option value="volume">Volume</option><option value="profile">Profile</option>
        <option value="scale">Set scale</option>
      </select>
      <button data-undo>Undo</button><button data-clear>Clear</button><button data-close>Done</button>
    </div>
    <div class="sm-row" data-settings hidden><label></label>
      <input type="number" id="smValue" step="any" inputmode="decimal">
      <button data-apply>Apply</button>
    </div>
    <output aria-live="polite"></output>
    <svg viewBox="0 0 320 54" hidden aria-label="Relative height profile"></svg>
    <div class="sm-row"><small></small><button data-export disabled>JSON</button></div>`;
  const overlay=document.createElementNS('http://www.w3.org/2000/svg','svg');
  overlay.classList.add('sm-overlay');
  root.append(overlay,panel);
  const $=q=>panel.querySelector(q), tool=$('select'), value=$('input'), result=$('output');
  $('label').htmlFor=value.id;
  let points=[],record,source,down;
  const active=()=>!panel.hidden;
  const polygon=()=>['area','volume'].includes(tool.value);
  function close(){
    panel.hidden=true; root.classList.remove('sm-open'); overlay.replaceChildren();
    source=record=down=null; points=[];
    start.hidden=!getScene();
  }
  function draw(){
    const scene=getScene();
    start.hidden=!scene;
    if(!active())return;
    if(scene?.S!==source){close();return;}
    const coords=points.map(p=>{
      const xy=[];
      return scene.project(...p,xy)?xy:null;
    });
    const lines=coords.every(Boolean) && coords.length>1 ?
      '<polyline points="'+coords.map(p=>p.slice(0,2).join(',')).join(' ')+(polygon()?' '+coords[0].slice(0,2).join(','):'')+
      '" stroke="#46f3d2" stroke-width="2.5" fill="'+(polygon()?'#46f3d22a':'none')+'"/>' : '';
    overlay.innerHTML=lines+coords.map((p,i)=>p?
      `<g transform="translate(${p[0]} ${p[1]})"><circle r="6" stroke="#102532" stroke-width="2" fill="#46f3d2"/><text x="8" y="-7" stroke="#102532" paint-order="stroke" stroke-width="3" fill="white">${i+1}</text></g>`:'').join('');
  }
  function update(compute=false) {
    const scene=getScene();
    if(!scene || scene.S!==source)return close();
    const custom=scales.get(source), k=custom||1, u=custom||scene.metric?'m':'u';
    const mode=tool.value, chart=$('svg');
    const scale=custom?'Calibrated':scene.metric?'Model metres':'Unknown scale · u = model units';
    $('small').textContent=scale+' · Check upright axis and scale. Visible surface estimates only.';
    $('[data-settings]').hidden=mode!=='scale' && mode!=='volume';
    $('label').textContent=mode==='scale'?'Known length (m)':'Level above point 1 ('+u+')';
    $('[data-apply]').textContent=mode==='scale'?'Calibrate':'Calculate';
    $('[data-undo]').disabled=!points.length;
    $('[data-export]').disabled=true;
    record=null;
    chart.setAttribute('hidden','');
    draw();
    const needed=polygon()?3:2;
    const guide=polygon()?'Tap corners in order. The outline closes automatically.':'Tap two points. Drag to orbit.';
    result.textContent=points.length+' selected · '+guide;
    if(points.length<needed)return;
    try {
      let data;
      if(mode==='scale'){
        if(!compute){result.textContent='Enter the real 3D distance between the two markers.';return;}
        scales.set(source,calibrate(...points,value.valueAsNumber));
        tool.value='line'; update(); return;
      }
      if(mode==='line'){
        data=segment(...points,k);
        result.textContent=`3D ${fmt(data.length)} ${u} · Horizontal ${fmt(data.horizontal)} ${u} · Δ height ${fmt(data.rise)} ${u} · ${fmt(data.degrees)}°`+
          (data.grade===null?'':' ('+fmt(data.grade)+'%)');
      } else if(mode==='area' || mode==='volume'){
        data=footprint(points,k);
        result.textContent=`Footprint ${fmt(data.area)} ${u}² · Perimeter ${fmt(data.perimeter)} ${u}`;
        if(mode==='volume'){
          $('small').textContent=scale+' · Horizontal level through point 1 plus offset. Gaps excluded. Cannot see under water or trees.';
          if(!compute){result.textContent+=' · Tap Calculate';return;}
          if(!Number.isFinite(value.valueAsNumber))throw Error('Enter a level offset, or 0 for point 1.');
          data=volume(scene,points,k,value.valueAsNumber);
          result.textContent=`${fmt(100*data.coverage)}% sampled · ${data.coverage<1?'Partial volumes · ':''}Below ${fmt(data.below)} ${u}³ · Above ${fmt(data.above)} ${u}³`;
        }
      } else {
        data=section(scene,points,k);
        const zs=data.relativeHeights.filter(z=>z!==null);
        if(!zs.length)throw Error('Not enough samples along this line.');
        const lo=Math.min(...zs), hi=Math.max(...zs);
        chart.removeAttribute('hidden');
        chart.innerHTML=data.relativeHeights.map((z,i)=>z===null?'':`<circle cx="${2.5+5*i}" cy="${hi===lo?27:50-46*(z-lo)/(hi-lo)}" r="2" fill="#46f3d2"/>`).join('');
        result.textContent=`Run ${fmt(data.length)} ${u} · Relative to point 1: ${fmt(lo)} to ${fmt(hi)} ${u} · ${zs.length}/64 bins`;
      }
      record={mode,unit:u,scale,unitsPerModelUnit:k,points:points.map(p=>p.map(x=>x*k)),data};
      $('[data-export]').disabled=false;
    }catch(e){result.textContent=e.message;}
  }
  function reset(){
    points=[]; value.value=tool.value==='volume'?'0':'';
    update();
  }
  start.onclick=()=>{
    const scene=getScene(); if(!scene)return;
    source=scene.S; root.classList.add('sm-open'); panel.hidden=false;reset();
  };
  tool.onchange=reset;
  $('[data-close]').onclick=close;
  $('[data-undo]').onclick=()=>{points.pop();update();};
  $('[data-clear]').onclick=reset;
  $('[data-apply]').onclick=()=>update(true);
  value.oninput=()=>update();
  $('[data-export]').onclick=()=>{
    if(!record)return;
    const a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([JSON.stringify(record,null,2)],{type:'application/json'}));
    a.download='measurement-'+record.mode+'.json';a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  };
  root.addEventListener('pointerdown',e=>{
    if(!active() || e.target!==getScene()?.canvas || !e.isPrimary || e.button!==0){down=null;return;}
    down={id:e.pointerId,x:e.clientX,y:e.clientY};
  },true);
  root.addEventListener('pointermove',e=>{
    if(down && Math.hypot(e.clientX-down.x,e.clientY-down.y)>5)down=null;
  },true);
  root.addEventListener('pointercancel',()=>down=null,true);
  root.addEventListener('pointerup',e=>{
    const tap=down; down=null;
    if(!tap || tap.id!==e.pointerId || !active())return;
    const scene=getScene(); if(!scene || scene.S!==source)return close();
    const box=scene.canvas.getBoundingClientRect();
    const p=snap(scene,e.clientX-box.left,e.clientY-box.top,e.pointerType==='touch'?18:10);
    if(!p){$('[data-export]').disabled=true;result.textContent='No splat nearby. Zoom in and tap the surface.';return;}
    if(!polygon() && points.length===2)points=[];
    if(points.length>=128){result.textContent='Maximum 128 corners.';return;}
    if(points.at(-1) && !segment(points.at(-1),p).length)return;
    points.push(p);update();
  },true);
  return {active,draw,close};
}
