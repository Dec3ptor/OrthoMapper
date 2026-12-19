import {trainRegion} from './model3d.js';
import {owned,gather,combine,quadrant} from './regions.js';
import {writeDotSplat} from './splatfile.js';
import {fingerprint} from './objects.js';
import {envelope} from './siteGeometry.js';

const names=['SW','SE','NW','NE'];
export function regionPanel(root,context){
  const button=document.createElement('button'),panel=document.createElement('section');
  button.className='btn small sm-start';button.textContent='Refine';button.hidden=true;
  root.querySelector('.v3-bar').prepend(button);
  panel.className='sm-panel om-objects';panel.hidden=true;
  panel.innerHTML=`<div class="sm-row"><strong>Regional detail</strong><select aria-label="Region"></select>
    <button data-aim>Use view centre</button><button data-done>Done</button></div>
    <small>Four overlapping photo crops in local XY. Each region trains separately and stays in this browser for this exact model. Save your original project first.</small>
    <output aria-live="polite"></output>
    <div class="sm-row"><button data-one>Train region</button><button data-all>Train remaining</button><button data-stop hidden>Stop after region</button></div>
    <div class="sm-row"><button data-preview>Preview region</button><button data-auto>Follow centre</button>
    <button data-save>Save combined .splat</button><button data-clear>Clear tiles</button></div>
    <small>Experimental · seams possible. Preview streams one detailed region over the original. Done restores the original. Compact export loses georeferencing.</small>`;
  root.append(panel);
  const $=k=>panel.querySelector('[data-'+k+']'),list=panel.querySelector('select'),out=panel.querySelector('output');
  let job,busy=false,stop=false,follow=false,timer;
  const active=()=>!panel.hidden;
  const selected=()=>Number(list.value);
  function controls(){
    for(const el of panel.querySelectorAll('select,button'))el.disabled=busy;
    if(!busy&&!job?.have){
      for(const el of panel.querySelectorAll('select,button'))el.disabled=true;
      $('done').disabled=false;
    }
    $('stop').hidden=!busy;$('stop').disabled=false;
    $('auto').textContent=follow?'Stop following':'Follow centre';
  }
  function close(){
    if(!active())return;
    if(busy){stop=true;out.textContent='Stopping after this region…';return;}
    clearTimeout(timer);follow=false;
    panel.hidden=true;root.classList.remove('sm-open','om-training');
    const old=job;job=null;old?.restore();
  }
  function draw(){
    const c=context();
    button.hidden=!c;
    if(!active()||!job||!follow||busy||!c)return;
    const id=quadrant(...c.target,job.centre);
    clearTimeout(timer);
    if(id===job.focus)return;
    timer=setTimeout(()=>{if(active()&&follow&&!busy){list.value=String(id);preview(id);}},350);
  }
  async function run(fn){
    if(busy)return;
    busy=true;stop=false;controls();root.classList.add('om-training');
    try{await fn();}catch(e){out.textContent=e.message||String(e);}
    finally{busy=false;root.classList.remove('om-training');controls();}
  }
  async function refresh(id){
    job.have=await Promise.all(names.map(async(_,i)=>!!await job.cache.match(job.url(i))));
    list.replaceChildren(...names.map((name,i)=>new Option(name+(job.have[i]?' ✓':''),i)));
    list.value=String(id);
  }
  button.onclick=()=>run(async()=>{
    const c=context();if(!c)return;
    panel.hidden=false;root.classList.add('sm-open');
    out.textContent='Checking completed regions…';
    const {lo,hi,span}=envelope(c.S,c.n),centre=[0,1].map(i=>(lo[i]+hi[i])/2);
    const prefix=new URL('./regions-v1/'+fingerprint(c.S,c.n)+'/',location.href).href;
    if(!globalThis.caches)throw Error('Local browser storage is unavailable.');
    job={...c,cache:await caches.open('om-refined-v1'),centre,span,url:id=>prefix+id};
    await refresh(quadrant(...c.target,centre));
    out.textContent=job.have.filter(Boolean).length+' of 4 saved · ✓ ready';
  });
  $('done').onclick=close;
  $('stop').onclick=()=>{stop=true;out.textContent='Finishing current region…';};
  $('aim').onclick=()=>{if(job)list.value=String(quadrant(...context().target,job.centre));};
  async function read(id){
    const res=await job.cache.match(job.url(id));
    if(!res)throw Error('No saved tile here. Train this region first.');
    const data=new Float32Array(await res.arrayBuffer());
    if(!data.length||data.length%16)throw Error('Incomplete tile. Retrain this region.');
    return data;
  }
  function preview(id){
    return run(async()=>{
      job.focus=id;
      if(!job.have[id]){job.restore();out.textContent=names[id]+' · original detail';return;}
      const region=await read(id);
      job.show(combine(job,region,job.centre,id));
      out.textContent=names[id]+' · '+(region.length/16).toLocaleString()+' refined splats';
    });
  }
  $('preview').onclick=()=>{follow=false;preview(selected());};
  $('auto').onclick=()=>{follow=!follow;if(job)job.focus=-1;controls();draw();};
  function train(all){
    if(!job?.have)return;
    follow=false;
    const ids=all?[0,1,2,3].filter(i=>!job.have[i]):[selected()];
    if(!ids.length){out.textContent='All four regions are ready.';return;}
    run(async()=>{
      job.release();
      try{
        for(const id of ids){
          if(stop)break;
          list.value=String(id);
          const r=await trainRegion(job.project,{centre:job.centre,span:job.span,id},(what,p)=>{
            if(!stop)out.textContent=names[id]+' · '+what+' '+Math.round(p*100)+'%';
          });
          const indices=owned(r.S,r.n,job.centre,id);
          if(indices.length<32)throw Error('Too few trained points to replace this region.');
          const data=gather(r.S,indices);
          await job.cache.put(job.url(id),new Response(new Blob([data])));
          await refresh(id);
          out.textContent=names[id]+' saved · '+indices.length.toLocaleString()+' splats · '+job.have.filter(Boolean).length+'/4';
        }
      }finally{job.restore();}
    });
  }
  $('one').onclick=()=>train(false);$('all').onclick=()=>train(true);
  $('save').onclick=()=>run(async()=>{
    if(!job?.have.some(Boolean))throw Error('Train at least one region first.');
    const parts=[];let total=0;
    for(let i=0;i<4;i++){
      if(job.have[i]){
        const a=await read(i);parts.push(writeDotSplat(a,a.length/16));total+=a.length/16;
      }else{
        const ids=owned(job.S,job.n,job.centre,i);
        parts.push(writeDotSplat(job.S,ids.length,ids));total+=ids.length;
      }
    }
    const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(parts));
    a.download='refined.splat';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),60000);
    out.textContent=total.toLocaleString()+' splats · '+job.have.filter(Boolean).length+' refined regions';
  });
  $('clear').onclick=()=>run(async()=>{
    if(!job||!confirm('Delete the refined regions for this model from this browser?'))return;
    follow=false;job.restore();
    for(let i=0;i<4;i++)await job.cache.delete(job.url(i));
    await refresh(0);out.textContent='Saved regions cleared.';
  });
  return {active,close,draw,busy:()=>busy};
}
