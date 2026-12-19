import { LocalFrame } from './geo.js';

// A common local ENU frame keeps cell boundaries fixed across repeat visits.
export function snapshot(project, baseline) {
  const sf = project.splatFile, top = sf?.placed?.top;
  const points = project.recon?.points, frame = sf ? sf.frame : project.ds?.frame;
  if (!frame || !(top || points?.xyz)) throw Error('Place a model or reconstruct photos first.');
  const source = LocalFrame.fromJSON(frame);
  const target = baseline ? LocalFrame.fromJSON(baseline.frame) : source;
  const kind = top ? 'surface' : 'sparse points';
  if (baseline && kind !== baseline.kind) throw Error('Use the same type of reconstruction for this site.');
  const bins = new Map();
  const count = top ? top.z.length : points.n;
  for (let i = 0; i < count; i += Math.ceil(count / 250000)) {
    let x,y,z;
    if (top) {
      x = top.x0 + i % top.w * top.cell;
      y = top.y1 - Math.floor(i / top.w) * top.cell;
      z = top.z[i];
    } else {
      x = points.xyz[3*i]; y = points.xyz[3*i+1]; z = points.xyz[3*i+2];
    }
    if (!Number.isFinite(x+y+z)) continue;
    if (baseline) [x,y,z] = target.toENU(...source.toGeodetic(x,y,z));
    const a = Math.floor(x/5), b = Math.floor(y/5), key = a+','+b;
    if (!bins.has(key)) bins.set(key,[a,b,0,0,0]);
    const cell = bins.get(key);
    cell[2] += z;
    cell[3]++;
    if (!top && points.nobs?.[i] < 3) cell[4]++;
    if (bins.size > 5000) throw Error('Use a smaller area (maximum 5,000 cells).');
  }
  if (!bins.size) throw Error('No usable heights.');
  const cells = [...bins.values()];
  for (const c of cells) c[2] = +(c[2]/c[3]).toFixed(3);
  const check = project.recon?.gcp?.check;
  return {frame:target.toJSON(), kind, cells, notes:[], check:check?.n ? {n:check.n,xy:check.xy,z:check.z} : null};
}

export function differences(current, previous) {
  const old = new Map(previous.cells.map(c=>[c[0]+','+c[1],c]));
  return current.cells.flatMap(c=>{
    const p = old.get(c[0]+','+c[1]);
    return p && Math.min(c[3],p[3]) >= 3 ? [{cell:c, delta:c[2]-p[2]}] : [];
  });
}

export function initReview(map,L,parent,getProject,plan) {
  const panel = document.getElementById('siteReview');
  panel.insertAdjacentHTML('beforeend',`
    <p class="small">Local summaries only. Use the same site name, alignment and height datum each visit. Manually placed models can have arbitrary heights. Back up before clearing browser data.</p>
    <label class="field">Site <input id="rvSite" maxlength="60"></label>
    <label class="field">Survey date <input id="rvDate" type="date"></label>
    <button class="btn" id="rvSave">Record current survey</button>
    <label class="field">History <select id="rvHistory"></select></label>
    <p class="small" id="rvStatus" role="status"></p>
    <p class="small">Tap a marker to attach a note at its 5 m cell centre and mean height. Orange marks sparse points mostly seen in fewer than three views. Compare shows up to 300 largest changes, red higher and blue lower. Vegetation, sampling and alignment affect results. Indicative only.</p>
    <div class="row wrap"><button class="btn" id="rvShow">Map</button><button class="btn" id="rvDiff">Compare with previous</button>
    <button class="btn" id="rvPlan">Plan weak area</button><button class="btn" id="rvExport">Export JSON</button>
    <button class="btn" id="rvDelete">Remove survey</button></div>`);
  const el = name=>document.getElementById('rv'+name);
  const layer = L.layerGroup().addTo(parent), key='om.survey.v1';
  let rows=[];
  try { rows=JSON.parse(localStorage.getItem(key)||'[]'); } catch { el('Status').textContent='History unavailable'; }
  const selected=()=>rows[el('History').value];
  const message=s=>el('Status').textContent=s;
  function refresh(index=0) {
    layer.clearLayers();
    el('History').replaceChildren(...rows.map((r,i)=>new Option(r.date+' · '+r.site,i)));
    el('History').value=String(index);
    const r=selected(), c=r?.check;
    message(!r?'No survey selected':r.cells.length+' cells · '+r.kind+' · '+r.notes.length+' notes · '+(c ? c.n+' check points, XY / Z error '+c.xy.toFixed(3)+' / '+c.z.toFixed(3)+' m':'No independent check points'));
  }
  function save(next,index) {
    try { localStorage.setItem(key,JSON.stringify(next)); }
    catch { message('Storage unavailable or full. Export and remove older summaries.'); return; }
    rows=next; refresh(index);
  }
  el('History').onchange=()=>refresh(el('History').selectedIndex);
  el('Save').onclick=()=>{
    const site=el('Site').value.trim(), date=el('Date').value;
    if (!site || !date) return message('Enter a site and date.');
    const same=rows.filter(r=>r.site===site);
    if (same.some(r=>r.date===date)) return message('This site already has a survey for that date.');
    try {
      const r={site,date,...snapshot(getProject(),same[0])};
      const next=[r,...rows].sort((a,b)=>b.date.localeCompare(a.date));
      save(next,next.indexOf(r));
    } catch(e) { message(e.message); }
  };
  function coords(r,c,dx=0,dy=0) {
    return LocalFrame.fromJSON(r.frame).toGeodetic(c[0]*5+2.5+dx,c[1]*5+2.5+dy,c[2]);
  }
  const weak=c=>c[4]>c[3]/2;
  function display(compare) {
    const r=selected(); if (!r) return;
    layer.clearLayers();
    let items=r.cells.map(cell=>({cell}));
    if (compare) {
      const prev=rows.find(p=>p.site===r.site && p.date<r.date);
      if (!prev) return message('Select a survey with an earlier visit.');
      items=differences(r,prev).sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta));
      message(items.length+' matching cells with at least three samples each since '+prev.date);
    } else {
      items.sort((a,b)=>Number(weak(b.cell))-Number(weak(a.cell)));
      message('Showing up to 300 sample cells. Tap to add a note.');
    }
    const bounds=[];
    for (const {cell,delta} of items.slice(0,300)) {
      const xyz=coords(r,cell), pos=xyz.slice(0,2);
      bounds.push(pos);
      const color=compare ? (delta>0?'#ce3434':delta<0?'#266adb':'#777') : weak(cell)?'#dd7400':'#008275';
      const label=compare?'Change '+delta.toFixed(2)+' m':'Local height '+cell[2].toFixed(2)+' m';
      L.circleMarker(pos,{radius:6,color,bubblingMouseEvents:false}).bindTooltip(label).on('click',()=>{
        const text=prompt(label+' · field note');
        if (text?.trim()) {
          const next=rows.slice(), i=rows.indexOf(r);
          if(i<0)return;
          next[i]={...r,notes:[...r.notes,{latLonHeight:xyz,text:text.trim().slice(0,500)}]};
          save(next,i); display(compare);
        }
      }).addTo(layer);
    }
    for(const note of r.notes) {
      const span=document.createElement('span'); span.textContent=note.text;
      L.marker(note.latLonHeight.slice(0,2)).bindPopup(span).addTo(layer);
    }
    if(bounds.length)map.fitBounds(bounds,{maxZoom:20});
  }
  el('Show').onclick=()=>display(false);
  el('Diff').onclick=()=>display(true);
  el('Plan').onclick=()=>{
    const r=selected(), c=r?.cells.filter(weak).sort((a,b)=>b[4]-a[4])[0];
    if(!c)return message('No weak multi-view cell identified. Requires reconstructed photos.');
    plan([[-20,-20],[20,-20],[20,20],[-20,20]].map(([x,y])=>coords(r,c,x,y).slice(0,2)));
  };
  el('Delete').onclick=()=>{
    const r=selected();
    if(r && confirm('Remove '+r.site+' '+r.date+' and its notes?'))save(rows.filter(v=>v!==r),0);
  };
  el('Export').onclick=()=>{
    const a=document.createElement('a');
    a.download='survey-history.json';
    a.href=URL.createObjectURL(new Blob([JSON.stringify({cellSizeMetres:5,columns:['eastIndex','northIndex','meanUp','samples','weakSamples'],surveys:rows})],{type:'application/json'}));
    a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  };
  panel.ontoggle=()=>{if(!panel.open)layer.clearLayers()};
  refresh();
}
